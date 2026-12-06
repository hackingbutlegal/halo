"""Self-distilled general replay: prompts from permissively licensed sets, answered by the base model (think off).

pick: sample prompts per source at the revisions in SOURCES, skipping the old replay's UltraChat prompts and any
prompt that matches a general-eval item (exact after normalisation, or MinHash char-5-gram Jaccard >= 0.5).
inputs: add the RU/UK translations (translate_prompts.py) and write gen_inputs.jsonl for sample_answers.py.
filter: drop truncated, looping, empty, wrong-language and wrong answers, cap per source and language, drop rows
over --max-row-tokens, and write replay.jsonl ({"id", "source", "lang", "messages"}) and replay.source.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from datasketch import MinHash, MinHashLSH
from huggingface_hub import hf_hub_download

from build_general_set import LETTERS, MC_INSTRUCTION, mc_messages
from build_sft import load_tokenizer, row_tokens
from textclean import cyrillic_share

SOURCES = {  # name: (dataset, revision, file, licence)
    "ultrachat": (
        "HuggingFaceH4/ultrachat_200k",
        "8049631c405ae6576f93f445c6b8166f76f5505a",
        "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
        "MIT",
    ),
    "tulu_if": (
        "allenai/tulu-3-sft-personas-instruction-following",
        "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e",
        "data/train-00000-of-00001.parquet",
        "ODC-BY-1.0",
    ),
    "csqa": (
        "tau/commonsense_qa",
        "94630fe30dad47192a8546eb75f094926d47e155",
        "data/train-00000-of-00001.parquet",
        "MIT",
    ),
    "aqua": (
        "deepmind/aqua_rat",
        "33301c6a050c96af81f63cad5562cb5363e88971",
        "raw/train-00000-of-00001.parquet",
        "Apache-2.0",
    ),
    "medmcqa": (
        "openlifescienceai/medmcqa",
        "91c6572c454088bf71b679ad90aa8dffcd0d5868",
        "data/train-00000-of-00001.parquet",
        "Apache-2.0",
    ),
    "qasc": (
        "allenai/qasc",
        "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070",
        "data/train-00000-of-00001.parquet",
        "CC-BY-4.0",
    ),
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main/train-00000-of-00001.parquet",
        "MIT",
    ),
    "aya": (
        "CohereLabs/aya_dataset",
        "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
        "data/train-00000-of-00001.parquet",
        "Apache-2.0",
    ),
}
# Prompts picked per source and language, more than the caps so the filter has room; CAPS are the final counts.
PICK_EN = {"ultrachat": 1850, "tulu_if": 1650, "csqa": 450, "aqua": 520, "medmcqa": 480, "qasc": 400, "gsm8k": 1000}
PICK_XL = {"ultrachat": 560, "tulu_if": 460, "mc": 480, "gsm8k": 240}  # per target language (ru, uk), translated
CAPS = {
    "en": {"ultrachat": 1700, "tulu_if": 1500, "mc": 1300, "gsm8k": 900},
    "ru": {"aya": 400, "ultrachat": 520, "tulu_if": 420, "mc": 330, "gsm8k": 200},
    "uk": {"aya": 450, "ultrachat": 470, "tulu_if": 400, "mc": 320, "gsm8k": 200},
}
MC_SOURCES = ("csqa", "aqua", "medmcqa", "qasc")
MAX_TOKENS = {"mc": 3584, "gsm8k": 3584, "other": 2048}
NON_LATIN = re.compile(r"[^\x00-\x7F‘-”–—… -ÿ]")
LANGUAGE_CONSTRAINT = re.compile(r"english|language|lowercase|capital", re.I)
MC_ANSWER = re.compile(r"answer is \(?([A-J])\)?", re.I)
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def shingles(text: str, k: int = 5) -> set[str]:
    t = norm(text)
    return {t[i : i + k] for i in range(max(len(t) - k + 1, 1))}


def minhash(text: str) -> MinHash:
    m = MinHash(num_perm=128, seed=1)
    for s in shingles(text):
        m.update(s.encode("utf-8"))
    return m


class EvalGuard:
    """Exact and near (Jaccard >= 0.5) matches against every general-eval item's question text."""

    def __init__(self, items_path: Path) -> None:
        self.lsh = MinHashLSH(threshold=0.5, num_perm=128)
        self.exact, self.sh = set(), {}
        for line in items_path.open(encoding="utf-8"):
            it = json.loads(line)
            text = it["messages"][-1]["content"].replace(MC_INSTRUCTION, "")
            self.exact.add(norm(text))
            self.sh[it["id"]] = shingles(text)
            self.lsh.insert(it["id"], minhash(text))
        self.hits: list[tuple[str, str, float]] = []

    def clean(self, pid: str, text: str) -> bool:
        body = text.replace(MC_INSTRUCTION, "")
        if norm(body) in self.exact:
            self.hits.append((pid, "exact", 1.0))
            return False
        sh = shingles(body)
        for cand in self.lsh.query(minhash(body)):
            j = len(sh & self.sh[cand]) / max(len(sh | self.sh[cand]), 1)
            if j >= 0.5:
                self.hits.append((pid, cand, round(j, 3)))
                return False
        return True


def download(name: str, root: Path) -> Path:
    repo, rev, file, _ = SOURCES[name]
    return Path(hf_hub_download(repo, file, repo_type="dataset", revision=rev, local_dir=str(root / "dl" / name)))


def english(text: str) -> bool:
    return len(NON_LATIN.findall(text)) <= 0.01 * max(len(text), 1)


def mc_items(name: str, frame: pd.DataFrame) -> list[dict]:
    out = []
    for r in frame.itertuples():
        if name in ("csqa", "qasc"):
            q, opts, ans, pid = r.question, list(r.choices["text"]), r.answerKey, r.id
        elif name == "medmcqa":
            if r.choice_type != "single":
                continue
            q, opts, ans, pid = r.question, [r.opa, r.opb, r.opc, r.opd], LETTERS[int(r.cop)], r.id
        else:  # aqua: options like "A)21"
            opts = [re.sub(r"^[A-E]\)\s*", "", o) for o in r.options]
            q, ans = r.question, r.correct
            pid = hashlib.sha256(r.question.encode()).hexdigest()[:16]
        if not q or len(q) > 1500 or any(not str(o).strip() for o in opts):
            continue
        out.append(
            {
                "pid": f"{name}:{pid}",
                "source": name,
                "kind": "mc",
                "question": q.strip(),
                "options": [str(o).strip() for o in opts],
                "gold": ans,
            }
        )
    return out


def no_language_constraint(it: dict) -> bool:
    """A prompt whose constraints do not tie the answer to English or to letter case, so it can be translated."""
    return not any(LANGUAGE_CONSTRAINT.search(c) for c in it.get("constraints", []))


def pick(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    guard = EvalGuard(a.items)
    old_replay = {json.loads(line)["prompt_id"] for line in a.old_replay.open(encoding="utf-8")}
    pools: dict[str, list[dict]] = {}

    uc = pd.read_parquet(download("ultrachat", a.dir), columns=["prompt_id", "prompt"])
    uc = uc[~uc.prompt_id.isin(old_replay)]
    pools["ultrachat"] = [
        {"pid": f"ultrachat:{r.prompt_id}", "source": "ultrachat", "kind": "chat", "text": r.prompt.strip()}
        for r in uc.itertuples()
        if 20 <= len(r.prompt) <= 2000 and english(r.prompt)
    ]
    tif = pd.read_parquet(download("tulu_if", a.dir), columns=["id", "prompt", "constraints"])
    pools["tulu_if"] = [
        {
            "pid": f"tulu_if:{r.id}",
            "source": "tulu_if",
            "kind": "chat",
            "text": r.prompt.strip(),
            "constraints": list(r.constraints),
        }
        for r in tif.itertuples()
        if len(r.prompt) <= 1500
    ]
    for name in MC_SOURCES:
        pools[name] = mc_items(name, pd.read_parquet(download(name, a.dir)))
    gsm = pd.read_parquet(download("gsm8k", a.dir))
    pools["gsm8k"] = [
        {
            "pid": "gsm8k:" + hashlib.sha256(r.question.encode()).hexdigest()[:16],
            "source": "gsm8k",
            "kind": "gsm8k",
            "text": r.question.strip(),
            "gold": r.answer.split("####")[-1].strip(),
        }
        for r in gsm.itertuples()
    ]
    for pool in pools.values():
        rng.shuffle(pool)

    def text_of(it: dict) -> str:
        return it["question"] + " " + " ".join(it["options"]) if it["kind"] == "mc" else it["text"]

    def take(pool: list[dict], n: int, ok=lambda it: True) -> list[dict]:
        out = []
        while pool and len(out) < n:
            it = pool.pop()
            if ok(it) and guard.clean(it["pid"], text_of(it)):
                out.append(it)
        return out

    en, xl = [], []
    for name, n in PICK_EN.items():
        en += [it | {"lang": "en"} for it in take(pools[name], n)]
    mc_pool = [it for group in zip(*(pools[name] for name in MC_SOURCES), strict=False) for it in group][::-1]
    for lang in ("ru", "uk"):
        xl += [it | {"lang": lang} for it in take(pools["ultrachat"], PICK_XL["ultrachat"])]
        xl += [it | {"lang": lang} for it in take(pools["tulu_if"], PICK_XL["tulu_if"], no_language_constraint)]
        xl += [it | {"lang": lang} for it in take(mc_pool, PICK_XL["mc"])]
        xl += [it | {"lang": lang} for it in take(pools["gsm8k"], PICK_XL["gsm8k"])]
    aya = pd.read_parquet(download("aya", a.dir))
    aya_rows = []
    for lang, code in (("Russian", "ru"), ("Ukrainian", "uk")):
        for r in aya[aya.language == lang].itertuples():
            pid = "aya:" + hashlib.sha256(r.inputs.encode()).hexdigest()[:16]
            if 10 <= len(r.inputs) <= 2000 and guard.clean(pid, r.inputs):
                aya_rows.append({"pid": pid, "source": "aya", "kind": "chat", "text": r.inputs.strip(), "lang": code})

    d = a.dir
    d.mkdir(parents=True, exist_ok=True)
    (d / "en_prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in en + aya_rows))
    (d / "to_translate.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in xl))
    (d / "eval_overlap_hits.json").write_text(json.dumps(guard.hits, indent=0))
    summary = {
        "en_and_aya": Counter((r["lang"], r["source"]) for r in en + aya_rows).most_common(),
        "to_translate": Counter((r["lang"], r["source"]) for r in xl).most_common(),
        "eval_overlap_dropped": len(guard.hits),
    }
    print(json.dumps(summary, default=str))


def messages_for(it: dict, translated: dict | None) -> list[dict]:
    if it["kind"] == "mc":
        q, opts = (translated["question"], translated["options"]) if translated else (it["question"], it["options"])
        return mc_messages(q, opts)
    return [{"role": "user", "content": translated["text"] if translated else it["text"]}]


def inputs(a: argparse.Namespace) -> None:
    d = a.dir
    rows = [json.loads(line) for line in (d / "en_prompts.jsonl").open(encoding="utf-8")]
    xl = {}
    if (d / "translated.jsonl").exists():
        for line in (d / "translated.jsonl").open(encoding="utf-8"):
            t = json.loads(line)
            if t.get("ok"):
                xl[(t["pid"], t["lang"])] = t
    for line in (d / "to_translate.jsonl").open(encoding="utf-8"):
        it = json.loads(line)
        if (it["pid"], it["lang"]) in xl:
            rows.append(it | {"translated": xl[(it["pid"], it["lang"])]["out"]})
    guard = EvalGuard(a.items)
    out, dropped = [], 0
    for it in rows:
        msgs = messages_for(it, it.get("translated"))
        if it.get("translated") and not guard.clean(it["pid"], msgs[-1]["content"]):
            dropped += 1
            continue
        group = "mc" if it["kind"] == "mc" else ("gsm8k" if it["kind"] == "gsm8k" else "other")
        out.append(
            {
                "id": f"sd-{it['lang']}-{it['pid'].replace(':', '-')}",
                "messages": msgs,
                "max_tokens": MAX_TOKENS[group],
                "source": it["source"],
                "kind": it["kind"],
                "lang": it["lang"],
                "gold": it.get("gold"),
                "pid": it["pid"],
            }
        )
    (d / "gen_inputs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    summary = {
        "rows": len(out),
        "translated_eval_overlap_dropped": dropped,
        "by": Counter((r["lang"], r["kind"]) for r in out).most_common(),
    }
    print(json.dumps(summary, default=str))


def looping(text: str) -> bool:
    """A repeated chunk: some ~120-character window that occurs 3+ times, or a line repeated 4+ times."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 15]
    if lines and Counter(lines).most_common(1)[0][1] >= 4:
        return True
    return any(text.count(text[start : start + 120]) >= 3 for start in range(0, max(len(text) - 120, 0), 60))


def script_ok(text: str, lang: str) -> bool:
    cyr = cyrillic_share(text)
    return cyr < 0.2 if lang == "en" else cyr > 0.5


def correct(row: dict, text: str) -> bool | None:
    """Whether the answer matches the gold letter or number; None when the row has no gold answer."""
    if not row.get("gold"):
        return None
    if row["kind"] == "mc":
        found = MC_ANSWER.findall(text)
        return bool(found) and found[-1].upper() == row["gold"].upper()
    nums = NUM.findall(text.replace("$", ""))
    gold = row["gold"].replace(",", "")
    return bool(nums) and nums[-1].replace(",", "").rstrip(".") == gold


def filter_answers(a: argparse.Namespace) -> None:
    d = a.dir
    rows = {json.loads(line)["id"]: json.loads(line) for line in (d / "gen_inputs.jsonl").open(encoding="utf-8")}
    answers = [json.loads(line) for line in a.answers.open(encoding="utf-8")]
    why, kept = Counter(), []
    for ans in answers:
        row, text, finish = rows[ans["id"]], ans["samples"][0].strip(), ans["finish_reasons"][0]
        lang_check = row["lang"] if row["kind"] != "mc" or row["lang"] == "en" else None
        if finish != "stop":
            why["truncated"] += 1
        elif not text or "<think>" in text:
            why["empty"] += 1
        elif looping(text):
            why["looping"] += 1
        elif lang_check and row["kind"] != "mc" and not script_ok(text, lang_check):
            why["language"] += 1
        elif correct(row, text) is False:
            why["wrong"] += 1
        else:
            kept.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "group": "mc" if row["kind"] == "mc" else row["source"],
                    "lang": row["lang"],
                    "pid": row["pid"],
                    "messages": row["messages"] + [{"role": "assistant", "content": text}],
                }
            )
    rng = random.Random(a.seed)
    rng.shuffle(kept)
    final, taken = [], Counter()
    for r in kept:
        cap = CAPS[r["lang"]].get(r["group"], 0)
        if taken[(r["lang"], r["group"])] < cap:
            taken[(r["lang"], r["group"])] += 1
            final.append({k: r[k] for k in ("id", "source", "lang", "messages")})
    too_long = []
    if a.max_row_tokens:
        tok = load_tokenizer(a.tokenizer)
        too_long = [r["id"] for r in final if row_tokens(tok, r) > a.max_row_tokens]
        final = [r for r in final if r["id"] not in too_long]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final)
    (d / "replay.jsonl").write_text(text, encoding="utf-8")
    source = {
        "generator": "Qwen/Qwen3.5-4B (think off, greedy, vLLM 0.32.0, seed 1234)",
        "sources": {k: {"dataset": v[0], "revision": v[1], "file": v[2], "licence": v[3]} for k, v in SOURCES.items()},
        "translation": "RU/UK versions of EN prompts translated with z-ai/glm-5.3-flash (OpenRouter)",
        "answers": len(answers),
        "dropped": dict(why),
        "kept_before_caps": len(kept),
        "rows": len(final),
        "by_lang_group": {f"{k[0]}/{k[1]}": v for k, v in sorted(taken.items())},
        "out_sha256": hashlib.sha256(text.encode()).hexdigest(),
        f"dropped_over_{a.max_row_tokens}_tokens": too_long,
        "ids": [r["id"] for r in final],
    }
    (d / "replay.source.json").write_text(json.dumps(source, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in source.items() if k != "ids"}, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pick", "inputs", "filter"])
    ap.add_argument("--dir", type=Path, required=True, help="working folder of every stage (downloads go to dl/)")
    ap.add_argument("--items", type=Path, help="pick, inputs: general_items.jsonl (build_general_set.py)")
    ap.add_argument("--old-replay", type=Path, help="pick: build_replay.py's replay.jsonl, whose prompts are skipped")
    ap.add_argument("--answers", type=Path, help="filter: sample_answers.py output for gen_inputs.jsonl")
    ap.add_argument("--max-row-tokens", type=int, default=3000, help="filter: drop longer rows (0 keeps every row)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="filter: counts --max-row-tokens")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    needed = {"pick": ("items", "old_replay"), "inputs": ("items",), "filter": ("answers",)}[a.stage]
    missing = [f"--{name.replace('_', '-')}" for name in needed if getattr(a, name) is None]
    if missing:
        ap.error(f"{a.stage} needs {', '.join(missing)}")
    {"pick": pick, "inputs": inputs, "filter": filter_answers}[a.stage](a)


if __name__ == "__main__":
    main()
