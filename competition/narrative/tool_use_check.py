"""BFCL v3 (simple / multiple / irrelevance) tool-calling check of two local Ollama models.

Usage: python3 tool_use_check.py <bfcl_data_dir> <out_dir> [--base TAG --finetune TAG] [--n-simple 200 --n-multiple 200 --n-irrelevance 100]
Stdlib only. Talks to the local Ollama server only. Scoring re-implements the essentials of
BFCL's AST checker (simple_function_checker): name, required params, unknown params, type,
and value-in-possible-answers with BFCL's string standardisation.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
import urllib.request

OLLAMA = "http://localhost:11434/api/chat"
MODELS = {"base": "qwen35-4b-hf:int8", "finetune": "narrative-analyst"}  # Ollama tags; --base / --finetune override
SEED = 42
NUM_CTX = 8192
NUM_PREDICT = 512
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


# ---------- data ----------
def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def to_json_schema(node):
    """Map BFCL's Python-flavoured type names to JSON Schema, recursively."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                out[k] = TYPE_MAP.get(v, v)
            elif k in ("properties",) and isinstance(v, dict):
                out[k] = {pk: to_json_schema(pv) for pk, pv in v.items()}
            else:
                out[k] = to_json_schema(v)
        return out
    if isinstance(node, list):
        return [to_json_schema(x) for x in node]
    return node


def to_tools(functions):
    return [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                               "parameters": to_json_schema(f["parameters"])}} for f in functions]


# ---------- model call ----------
def chat(model, messages, tools):
    body = {"model": model, "messages": messages, "tools": tools, "stream": False, "think": False,
            "options": {"temperature": 0, "top_k": 1, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}}
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def extract_calls(resp):
    """Return (calls, status). status: ok | no_call | malformed."""
    msg = resp.get("message", {})
    tcs = msg.get("tool_calls") or []
    calls = []
    malformed = False
    for tc in tcs:
        fn = tc.get("function", {})
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                malformed = True
                continue
        if not isinstance(args, dict) or not fn.get("name"):
            malformed = True
            continue
        calls.append({fn["name"]: args})
    content = msg.get("content") or ""
    if not calls and ("<tool_call>" in content or "<function=" in content):
        malformed = True
    if malformed:
        return calls, "malformed"
    return calls, ("ok" if calls else "no_call")


# ---------- BFCL AST checker essentials ----------
def standardize_string(s):
    # BFCL: remove spaces, commas, periods, slashes, hyphens, underscores, asterisks, carets; lower; ' -> "
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')


def norm_name(name):
    return re.sub(r"\.", "_", name)


PY_TYPES = {"string": str, "integer": int, "float": float, "boolean": bool, "array": list, "tuple": list,
            "dict": dict, "any": object}


def type_ok(value, expected):
    if expected == "any":
        return True
    if expected == "float" and type(value) is int:  # BFCL: int accepted where float expected
        return True
    if expected == "integer":
        return type(value) is int
    if expected == "float":
        return type(value) is float
    return isinstance(value, PY_TYPES.get(expected, object)) and not (expected != "boolean" and type(value) is bool)


def std_value(v):
    if isinstance(v, str):
        return standardize_string(v)
    if isinstance(v, list):
        return [std_value(x) for x in v]
    if isinstance(v, dict):
        return {k: std_value(x) for k, x in v.items()}
    return v


def values_equal(model_v, allowed_v):
    if isinstance(model_v, bool) or isinstance(allowed_v, bool):
        return type(model_v) is type(allowed_v) and model_v == allowed_v
    if isinstance(model_v, (int, float)) and isinstance(allowed_v, (int, float)):
        return float(model_v) == float(allowed_v)
    if isinstance(model_v, list) and isinstance(allowed_v, list):
        return len(model_v) == len(allowed_v) and all(values_equal(a, b) for a, b in zip(model_v, allowed_v))
    if isinstance(model_v, dict) and isinstance(allowed_v, dict):
        return dict_match(model_v, allowed_v)
    return model_v == allowed_v


def dict_match(model_d, allowed_d):
    """BFCL dict checker: each key of the possible-answer dict maps to a list of allowed values ("" = optional)."""
    for k, v in model_d.items():
        if k not in allowed_d:
            return False
        allowed = allowed_d[k] if isinstance(allowed_d[k], list) else [allowed_d[k]]
        if not any(values_equal(std_value(v), std_value(a)) for a in allowed):
            return False
    for k, allowed in allowed_d.items():
        if k not in model_d and not (isinstance(allowed, list) and "" in allowed):
            return False
    return True


def check_one(call, func_doc, answer):
    """BFCL simple_function_checker. Returns (pass, reason)."""
    (name, args), = call.items()
    (gt_name, gt_params), = answer.items()
    if norm_name(name) != norm_name(gt_name):
        return False, "wrong_function_name"
    props = func_doc["parameters"].get("properties", {})
    for req in func_doc["parameters"].get("required", []):
        if req not in args:
            return False, "missing_required:" + req
    for p, v in args.items():
        if p not in gt_params or p not in props:
            return False, "unexpected_param:" + p
        expected = props[p].get("type", "any")
        if not type_ok(v, expected):
            return False, "type_error:" + p
        allowed = gt_params[p]
        sv = std_value(v)
        if expected == "dict":
            ok = any(isinstance(a, dict) and dict_match(v, a) for a in allowed)
        else:
            ok = any(values_equal(sv, std_value(a)) for a in allowed if a != "" or v == "")
        if not ok:
            return False, "value_error:" + p
    for p, allowed in gt_params.items():
        if p not in args and "" not in allowed:
            return False, "missing_optional_without_default:" + p
    return True, "ok"


def score(category, calls, status, item, gt):
    if category == "irrelevance":
        return (not calls), ("ok" if not calls else "called_tool")
    if status == "no_call" or not calls:
        return False, status
    if len(calls) != 1:
        return False, "wrong_number_of_calls"
    answer = gt["ground_truth"][0]
    gt_name = next(iter(answer))
    called = next(iter(calls[0]))
    docs = {norm_name(f["name"]): f for f in item["function"]}
    doc = docs.get(norm_name(called))
    if doc is None:
        return False, "unknown_function"
    if norm_name(called) != norm_name(gt_name):
        return False, "wrong_function_name"
    return check_one(calls[0], doc, answer)


# ---------- stats ----------
def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def paired_bootstrap(a, b, reps=10000, seed=1234):
    rng = random.Random(seed)
    n = len(a)
    diffs = [b[i] - a[i] for i in range(n)]
    stats = []
    for _ in range(reps):
        stats.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    stats.sort()
    return sum(diffs) / n, (stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1])


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--n-simple", type=int, default=200)
    ap.add_argument("--n-multiple", type=int, default=200)
    ap.add_argument("--n-irrelevance", type=int, default=100)
    ap.add_argument("--base", help="Ollama tag of the base model")
    ap.add_argument("--finetune", help="Ollama tag of the fine-tune")
    a = ap.parse_args()
    for side in ("base", "finetune"):
        if getattr(a, side):
            MODELS[side] = getattr(a, side)
    cats = {"simple": a.n_simple, "multiple": a.n_multiple, "irrelevance": a.n_irrelevance}
    items, gts = {}, {}
    for c, n in cats.items():
        items[c] = read_jsonl(os.path.join(a.data_dir, "BFCL_v3_%s.json" % c))[:n]
        if c != "irrelevance":
            g = {x["id"]: x for x in read_jsonl(os.path.join(a.data_dir, "possible_answer", "BFCL_v3_%s.json" % c))}
            gts[c] = g
    os.makedirs(a.out_dir, exist_ok=True)
    res_path = os.path.join(a.out_dir, "results.jsonl")
    done = {}
    if os.path.exists(res_path):
        for r in read_jsonl(res_path):
            done[(r["id"], r["model"])] = r
    t0 = time.time()
    with open(res_path, "a") as out:
        for label, model in MODELS.items():  # one model at a time: no swapping between requests
            for c in cats:
                for it in items[c]:
                    if (it["id"], label) in done:
                        continue
                    messages = it["question"][0]
                    resp = chat(model, messages, to_tools(it["function"]))
                    calls, status = extract_calls(resp)
                    ok, reason = score(c, calls, status, it, gts.get(c, {}).get(it["id"]))
                    r = {"id": it["id"], "category": c, "model": label, "model_tag": model, "pass": bool(ok),
                         "reason": reason, "status": status, "tool_calls": calls,
                         "raw_tool_calls": resp.get("message", {}).get("tool_calls"),
                         "content": resp.get("message", {}).get("content", ""),
                         "prompt_eval_count": resp.get("prompt_eval_count"), "eval_count": resp.get("eval_count"),
                         "done_reason": resp.get("done_reason")}
                    out.write(json.dumps(r) + "\n")
                    out.flush()
                    done[(it["id"], label)] = r
                print("%s %s done (%.0fs)" % (label, c, time.time() - t0), flush=True)

    summary = {"models": MODELS, "options": {"think": False, "temperature": 0, "top_k": 1, "seed": SEED,
                                              "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
               "categories": {}}
    for c in cats:
        ids = [it["id"] for it in items[c]]
        row = {"n": len(ids)}
        vec = {}
        for label in MODELS:
            rs = [done[(i, label)] for i in ids]
            k = sum(r["pass"] for r in rs)
            lo, hi = wilson(k, len(ids))
            vec[label] = [int(r["pass"]) for r in rs]
            reasons = {}
            for r in rs:
                if not r["pass"]:
                    key = r["reason"].split(":")[0]
                    reasons[key] = reasons.get(key, 0) + 1
            row[label] = {"pass": k, "acc": k / len(ids), "wilson95": [lo, hi],
                          "no_call": sum(r["status"] == "no_call" for r in rs),
                          "malformed": sum(r["status"] == "malformed" for r in rs),
                          "multi_call": sum(len(r["tool_calls"]) > 1 for r in rs),
                          "truncated": sum(r.get("done_reason") == "length" for r in rs),
                          "max_prompt_tokens": max(r.get("prompt_eval_count") or 0 for r in rs),
                          "fail_reasons": reasons}
        d, (lo, hi) = paired_bootstrap(vec["base"], vec["finetune"])
        row["diff_finetune_minus_base"] = {"diff": d, "bootstrap95": [lo, hi],
                                           "base_only_pass": sum(x == 1 and y == 0 for x, y in zip(vec["base"], vec["finetune"])),
                                           "finetune_only_pass": sum(x == 0 and y == 1 for x, y in zip(vec["base"], vec["finetune"]))}
        summary["categories"][c] = row
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
