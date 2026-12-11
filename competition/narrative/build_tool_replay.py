"""Self-distilled tool-use replay rows for retrain G, so the narrow fine-tune keeps the base model's tool calling.

  prompts  read ToolACE, Hermes function calling v1, When2Call (train) and xLAM irrelevance, normalise each item to
           OpenAI tool schemas plus a reference (the calls, or no call), drop items close to any BFCL v3 question or sharing a BFCL function name,
           and write the prompts the base model answers.
  rows     parse the base model's answers (Qwen3.5 XML tool calls) and keep the ones that match the reference: the
           same calls with the same arguments, or no call where none is due. Writes SFT rows with `tool_calls`.
  mix      the retrain D rows plus the kept rows, conversations and tools as JSON text so the columns share a type.

Only prompts and references come from the datasets; every kept answer is the base model's own.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter
from pathlib import Path

MATH_HINT = re.compile(r"calculat|compute|solve|area|volume|average|convert|interest|factorial|prime|sqrt|"
                       r"distance|percent|probabilit|equation|derivative|integral|gcd|lcm|fibonacci|bmi", re.I)
TYPE_MAP = {"dict": "object", "str": "string", "int": "integer", "float": "number", "bool": "boolean",
            "list": "array", "tuple": "array", "any": "string", "object": "object", "string": "string",
            "integer": "integer", "number": "number", "boolean": "boolean", "array": "array"}
# "release" built the released model's rows; "strict" closes the gaps a review found in it (see README, "Tool-use
# replay") and built the control model's rows.
RULES = ("release", "strict")
TOOL_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def read_json_any(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines()]


def _schema(node):
    """A parameter schema with Python-style type names mapped to JSON Schema."""
    if isinstance(node, dict):
        out = {k: _schema(v) for k, v in node.items()}
        if isinstance(out.get("type"), str):
            base = out["type"].split(",")[0].split("[")[0].strip().lower()
            out["type"] = TYPE_MAP.get(base, "string")
        return out
    if isinstance(node, list):
        return [_schema(v) for v in node]
    return node


def tool_schema(spec: dict) -> dict:
    """One function spec, in any of the four datasets' shapes, as an OpenAI tool."""
    spec = spec.get("function", spec)
    if not TOOL_NAME.fullmatch(spec["name"]):
        raise ValueError(f"tool name {spec['name']!r} is not an API identifier")
    params = spec.get("parameters") or {}
    if "properties" not in params:  # xLAM shape: the parameters mapping is the properties
        params = {"type": "object", "properties": params}
    params = _schema(params)
    params["type"] = "object"
    if isinstance(spec.get("required"), list) and "required" not in params:
        params["required"] = spec["required"]
    return {"type": "function", "function": {"name": spec["name"], "description": spec.get("description", ""),
                                             "parameters": params}}


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return ast.unparse(node)


def parse_python_calls(text: str) -> list[dict] | None:
    """ToolACE's `[name(a=1, b="x"), other(...)]`; names may hold spaces. None when the text is not a call list."""
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    names: dict[str, str] = {}

    def alias(m):
        key = f"f{len(names)}"
        names[key] = m.group(2).strip()
        return f"{m.group(1)}{key}("

    body = re.sub(r"(^|,)\s*([^(),=\"'\[\]]+?)\(", alias, text[1:-1])
    try:
        tree = ast.parse(f"[{body}]", mode="eval")
    except SyntaxError:
        return None
    calls = []
    for node in tree.body.elts:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
            return None
        calls.append({"name": names.get(node.func.id, node.func.id),
                      "arguments": {k.arg: _literal(k.value) for k in node.keywords}})
    return calls


def parse_hermes_calls(text: str) -> list[dict] | None:
    found = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not found:
        return None
    calls = []
    for blob in found:
        try:
            call = json.loads(blob)
        except json.JSONDecodeError:
            try:
                call = ast.literal_eval(blob)
            except (ValueError, SyntaxError):
                return None
        calls.append({"name": call["name"], "arguments": call.get("arguments") or {}})
    return calls


def parse_qwen_calls(text: str) -> tuple[list[dict], str]:
    """The tool calls in a Qwen3.5 reply and the text outside them."""
    calls = []
    for name, body in CALL_RE.findall(text):
        args = {}
        for key, raw in PARAM_RE.findall(body):
            raw = raw.strip()
            try:
                args[key.strip()] = json.loads(raw)
            except json.JSONDecodeError:
                args[key.strip()] = raw
        calls.append({"name": name.strip(), "arguments": args})
    return calls, CALL_RE.sub("", text).strip()


def _norm(v, strict: bool = True):
    if isinstance(v, bool):
        return ("bool", v) if strict else v  # under strict rules True does not equal 1
    if v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        s = v.strip()
        try:
            return _norm(json.loads(s), strict) if s[:1] in "[{0123456789-" or s in ("true", "false") else s.lower()
        except json.JSONDecodeError:
            return s.lower()
    if isinstance(v, list):
        return [_norm(x, strict) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x, strict) for k, x in v.items()}
    return str(v).lower()


def calls_match(got: list[dict], want: list[dict], tools: list[dict], rules: str) -> bool:
    """Same multiset of calls: names equal and every reference argument equal after normalisation. An argument the
    reference lacks passes under the release rules when the tool declares it, and fails under the strict rules,
    since nothing checks its value."""
    if len(got) != len(want):
        return False
    strict = rules == "strict"
    props = {t["function"]["name"]: set(t["function"]["parameters"].get("properties", {})) for t in tools}
    left = list(got)
    for w in want:
        for i, g in enumerate(left):
            if g["name"] != w["name"]:
                continue
            ga, wa = g["arguments"], w["arguments"]
            extra = set(ga) - set(wa)
            if all(k in ga and _norm(ga[k], strict) == _norm(v, strict) for k, v in wa.items()) and \
                    (not extra if strict else extra <= props.get(g["name"], set())):
                left.pop(i)
                break
        else:
            return False
    return True


def shingles(text: str, rules: str) -> set[str]:
    """Word 3-grams; under the strict rules every number is masked, so a question that differs from another only in
    its numbers matches it."""
    if rules == "strict":
        text = re.sub(r"\d+(?:[.,]\d+)*", "0", text.lower())
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))}


def name_key(name: str, rules: str) -> str:
    """The key two function names are compared by: the name itself, or under the strict rules the name without case
    or separators, so `circle.area`, `circle_area` and `CircleArea` are one key."""
    return re.sub(r"[^a-z0-9]", "", name.lower()) if rules == "strict" else name


def near(a: set[str], b: set[str], rules: str) -> bool:
    shared = len(a & b)
    if not shared:
        return False
    jaccard = shared / len(a | b)
    if rules == "strict":
        return jaccard >= 0.3 or shared / min(len(a), len(b)) >= 0.5
    return jaccard >= 0.5


def _toolace(r: dict) -> dict | None:
    conv = r["conversations"]
    if conv[0]["from"] != "user" or len(conv) < 2 or conv[1]["from"] != "assistant":
        return None
    tools, _ = json.JSONDecoder().raw_decode(r["system"], r["system"].index("["))
    answer = conv[1]["value"].strip()
    calls = parse_python_calls(answer)
    if calls is None and answer.startswith("["):
        raise ValueError("a call list that does not parse")  # never relabel an unread call as no call
    return {"source": "toolace", "user": conv[0]["value"], "tools": [tool_schema(t) for t in tools],
            "kind": "call" if calls else "no_call", "calls": calls or []}


def _hermes(r: dict) -> dict | None:
    conv = {c["from"]: c["value"] for c in r["conversations"]}
    sysmsg = conv["system"]
    start = sysmsg.rindex("<tools>") + len("<tools>")  # the first pair is named in the instructions
    tools = json.loads(sysmsg[start:sysmsg.index("</tools>", start)].strip())
    calls = parse_hermes_calls(conv.get("gpt", ""))
    if not calls:
        return None
    return {"source": "hermes", "user": conv["human"], "tools": [tool_schema(t) for t in tools], "kind": "call",
            "calls": calls}


def _when2call(r: dict) -> dict | None:
    if not r["tools"]:
        return None
    return {"source": "when2call", "user": r["messages"][0]["content"],
            "tools": [tool_schema(json.loads(t)) for t in r["tools"]], "kind": "no_call", "calls": []}


def _irrelevance(r: dict) -> dict | None:
    return {"source": "xlam_irrelevance", "user": r["query"], "tools": [tool_schema(t) for t in json.loads(r["tools"])],
            "kind": "no_call", "calls": []}


SOURCES = {"Team-ACE--ToolACE/data.json": _toolace,
           "NousResearch--hermes-function-calling-v1/func-calling-singleturn.json": _hermes,
           "nvidia--When2Call/train/when2call_train_sft.jsonl": _when2call,
           "MadeAgents--xlam-irrelevance-7.5k/xlam-7.5k-irrelevancek.json": _irrelevance}


def load_items(src: Path) -> tuple[list[dict], Counter]:
    """Every usable item, and per file the count of items skipped as malformed (a spec without a name, broken JSON)."""
    items, skipped = [], Counter()
    for name, convert in SOURCES.items():
        for r in read_json_any(src / name):
            try:
                item = convert(r)
            except (KeyError, ValueError, TypeError, IndexError, AttributeError):
                skipped[name.split("/")[0]] += 1
                continue
            if item:
                items.append(item)
    return items, skipped


def build_prompts(a: argparse.Namespace) -> None:
    items, skipped = load_items(a.src)
    bfcl = [shingles(q, a.rules) for q in a.bfcl_questions.read_text(encoding="utf-8").splitlines() if q.strip()]
    bfcl_names = {name_key(n, a.rules) for n in a.bfcl_functions.read_text(encoding="utf-8").split()}
    kept, dropped = [], Counter()
    for it in items:
        if a.rules == "strict" and it["source"] == "toolace" and not it["tools"]:
            dropped["no_tools"] += 1  # plain chat, not tool use
            continue
        s = shingles(it["user"], a.rules)
        if any(near(s, b, a.rules) for b in bfcl):
            dropped["near_bfcl_question"] += 1
            continue
        if {name_key(t["function"]["name"], a.rules) for t in it["tools"]} & bfcl_names:
            dropped["bfcl_function_name"] += 1
            continue
        kept.append(it)
    rng = random.Random(a.seed)
    rng.shuffle(kept)
    quota = {"toolace": a.toolace, "hermes": a.hermes, "when2call": a.when2call, "xlam_irrelevance": a.irrelevance}
    math_first = sorted(kept, key=lambda it: not any(MATH_HINT.search(t["function"]["name"]) for t in it["tools"]))
    chosen, taken = [], Counter()
    for it in math_first:
        if taken[it["source"]] < quota[it["source"]]:
            taken[it["source"]] += 1
            chosen.append(it)
    out = [{"id": f"tool-{i:05d}", **it, "messages": [{"role": "user", "content": it["user"]}]}
           for i, it in enumerate(chosen)]
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(json.dumps({"items": len(items), "skipped_malformed": skipped, "dropped": dropped, "chosen": taken,
                      "math_like": sum(any(MATH_HINT.search(t["function"]["name"]) for t in r["tools"]) for r in out),
                      "kinds": Counter(r["kind"] for r in out)}, indent=1))


def build_rows(a: argparse.Namespace) -> None:
    prompts = {r["id"]: r for r in map(json.loads, a.prompts.read_text(encoding="utf-8").splitlines())}
    kept, why = [], Counter()
    for ans in map(json.loads, a.answers.read_text(encoding="utf-8").splitlines()):
        p = prompts[ans["id"]]
        if ans.get("finish_reason") != "stop":
            why["not_finished"] += 1
            continue
        calls, rest = parse_qwen_calls(ans["text"])
        if "<tool_call>" in ans["text"] and not calls:
            why["malformed"] += 1
            continue
        if p["kind"] == "call" and not calls_match(calls, p["calls"], p["tools"], a.rules):
            why["call_mismatch"] += 1
            continue
        if p["kind"] == "no_call" and (calls or not rest):
            why["called_when_none_due" if calls else "empty"] += 1
            continue
        reply = {"role": "assistant", "content": rest}
        if calls:
            reply["tool_calls"] = [{"type": "function", "function": c} for c in calls]
        kept.append({"id": p["id"], "source": f"tool_{p['source']}", "lang": "en", "gold": p["kind"],
                     "messages": p["messages"] + [reply], "tools": p["tools"]})
        why[f"kept_{p['kind']}"] += 1
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(json.dumps(why, indent=1))


def build_mix(a: argparse.Namespace) -> None:
    import pyarrow as pa  # noqa: PLC0415 - only the mix step writes parquet
    import pyarrow.parquet as pq  # noqa: PLC0415

    base = pq.read_table(a.base).to_pylist()
    tools = [json.loads(line) for line in a.rows.read_text(encoding="utf-8").splitlines()]
    rows = [{"id": r["id"], "source": r["source"], "lang": r["lang"], "gold": r["gold"],
             "messages": json.dumps(list(r["messages"]), ensure_ascii=False), "tools": None} for r in base]
    rows += [{"id": r["id"], "source": r["source"], "lang": r["lang"], "gold": r["gold"],
              "messages": json.dumps(r["messages"], ensure_ascii=False),
              "tools": json.dumps(r["tools"], ensure_ascii=False)} for r in tools]
    random.Random(a.seed).shuffle(rows)
    schema = pa.schema([(k, pa.large_string()) for k in ("id", "source", "lang", "gold", "messages", "tools")])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), a.out)
    print(f"{len(base)} retrain D rows + {len(tools)} tool rows = {len(rows)} -> {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--src", type=Path, required=True, help="folder holding the four downloaded datasets")
    p.add_argument("--bfcl-questions", type=Path, required=True, help="every BFCL v3 question, one per line")
    p.add_argument("--bfcl-functions", type=Path, required=True, help="every BFCL v3 function name")
    p.add_argument("--toolace", type=int, default=1800)
    p.add_argument("--hermes", type=int, default=800)
    p.add_argument("--when2call", type=int, default=400)
    p.add_argument("--irrelevance", type=int, default=600)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--rules", choices=RULES, default="release")
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rows")
    r.add_argument("--prompts", type=Path, required=True)
    r.add_argument("--answers", type=Path, required=True)
    r.add_argument("--rules", choices=RULES, default="release")
    r.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("mix")
    m.add_argument("--base", type=Path, required=True, help="retrain D parquet")
    m.add_argument("--rows", type=Path, required=True)
    m.add_argument("--seed", type=int, default=1234)
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"prompts": build_prompts, "rows": build_rows, "mix": build_mix}[a.cmd](a)


if __name__ == "__main__":
    main()
