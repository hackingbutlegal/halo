"""Retrain C rows and mix: news_more.py output as SFT rows, then the retrain A file plus those rows, reshuffled.

rows: a row is kept when its rewrite has no flags, it passes build_sft.post_ok, its teacher TEXT B target has no
problem, the screen says it repeats a narrative and the target names no outlet EUvsDisinfo recorded; kept rows are
capped at --n by family round-robin. mix: the --base file byte for byte plus the rows minus --drop-ids, shuffled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from build_sft import answer, outlet_pattern, post_ok, read, token_counts
from prompts import messages


def build_rows(a: argparse.Namespace) -> None:
    cases = pd.read_parquet(a.cases).set_index("case_id")
    outlets = outlet_pattern(cases.reset_index())
    kept, dropped = [], Counter()
    for r in read(a.news):
        t = r.get("teacher") or {}
        if r["flags"] or not r["input"]:
            dropped["rewrite:flags"] += 1
        elif not post_ok(r):
            dropped["style-check"] += 1
        elif not t or any(p.startswith("b:") for p in t["problems"]) or "why_b" not in t["out"]:
            dropped["teacher"] += 1
        elif (r.get("screen") or {}).get("repeats") is not True:
            dropped["screen:not-repeating"] += 1
        else:
            c = cases.loc[r["case_id"]]
            target = answer(c.label, list(c.valid_set)[1:], t["out"]["why_b"], t["out"]["verify"])
            body = json.loads(target)
            if outlets.search(" ".join([body["why"], *body["verify"]])):
                dropped["outlet-in-target"] += 1
                continue
            kept.append(
                {
                    "id": r["id"],
                    "source": "news",
                    "lang": r["style"]["lang"],
                    "gold": c.label,
                    "format": r["format"],
                    "group": r["group"],
                    "messages": messages(r["input"]) + [{"role": "assistant", "content": target}],
                }
            )
    # news_more.py appends in completion order: order each family by id hash before the round-robin cap.
    order = {}
    for r in kept:
        order.setdefault(r["gold"], []).append(r)
    for rows in order.values():
        rows.sort(key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest())
    capped = []
    while len(capped) < a.n and any(order.values()):
        for k in sorted(order):
            if order[k] and len(capped) < a.n:
                capped.append(order[k].pop(0))
    dropped["cap"] = len(kept) - len(capped)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in capped), encoding="utf-8")
    report = {
        "kept": len(capped),
        "dropped": dict(dropped),
        "by_lang": dict(Counter(r["lang"] for r in capped)),
        "by_format": dict(Counter(r["format"] for r in capped)),
        "by_gold": dict(sorted(Counter(r["gold"] for r in capped).items())),
    }
    Path(f"{a.out}.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def build_mix(a: argparse.Namespace) -> None:
    base_text = a.base.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in base_text.splitlines() if line.strip()]
    drop = set(json.loads(a.drop_ids.read_text())) if a.drop_ids else set()
    news = [r for r in read(a.news_rows) if r["id"] not in drop]
    news = [{k: r[k] for k in ("id", "source", "lang", "gold", "messages")} for r in news]
    mixed = rows + news
    random.Random(a.seed).shuffle(mixed)
    a.out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed)
    (a.out / "narr_sft.jsonl").write_text(text, encoding="utf-8")
    pd.DataFrame(mixed).to_parquet(a.out / "narr_sft.parquet")
    manifest = {
        "rows": len(mixed),
        "base_rows": len(rows),
        "news_rows": len(news),
        "overlap_dropped": len(drop),
        "base_sha256": hashlib.sha256(base_text.encode()).hexdigest(),
        "by_source": dict(Counter(r["source"] for r in mixed)),
        "by_lang": dict(Counter(r["lang"] for r in mixed)),
        "by_gold": dict(sorted(Counter(r["gold"] for r in mixed if r["gold"]).items())),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    if a.tokenizer:
        manifest["tokens"] = token_counts(mixed, a.tokenizer)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("rows", help="news_more.py output -> SFT rows")
    r.add_argument("--news", type=Path, required=True, help="news_more.py output")
    r.add_argument("--cases", type=Path, required=True, help="cases_v2.parquet")
    r.add_argument("--n", type=int, default=1500)
    r.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("mix", help="base SFT file + news rows -> the training set")
    m.add_argument("--base", type=Path, required=True, help="build_sft.py's narr_sft.jsonl (retrain A)")
    m.add_argument("--news-rows", type=Path, required=True)
    m.add_argument("--drop-ids", type=Path, help="train_overlap.py output")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--seed", type=int, default=1234)
    m.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="for token counts ('' skips)")
    a = ap.parse_args()
    {"rows": build_rows, "mix": build_mix}[a.stage](a)


if __name__ == "__main__":
    main()
