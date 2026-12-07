"""Lay out the two public Hub datasets from a built data folder: the SFT rows, and the eval repo in hub.EVAL_FILES's
layout (the deduplicated eval sets, the analyst's posts, the kremlin.ru set, the sealed fresh pool, the mirror's case
ids, the general items, the real-text pointers and the labelled cases). It copies and checks; uploading is
`hf upload <repo> <folder> --repo-type dataset`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.parse
from pathlib import Path

import pandas as pd

import fresh_items
from hub import EVAL_FILES

EVAL_SOURCES = {
    "summaries": "eval/overlap/eval_summaries.dedup.jsonl",
    "posts_a": "eval/overlap/eval_posts_A.dedup.jsonl",
    "posts_b": "eval/overlap/eval_posts_B.dedup.jsonl",
    "none_a": "eval/overlap/eval_none_A.dedup.jsonl",
    "none_b": "eval/overlap/eval_none_B.dedup.jsonl",
    "never_accuse": "eval/overlap/never_accuse_eval.dedup.jsonl",
    "analyst_posts": "eval/analyst_posts.jsonl",
    "kremlin_statements": "real/kremlin_statements.jsonl",
    "overlap_report": "eval/overlap/overlap_report.json",
    "general": "general/general_items.jsonl",
    "general_sha256": "general/general_items.sha256",
    "real_pointers": "real/real_pointers.jsonl",
    "cases": "cases_v2.parquet",
}
POINTERS = Path(__file__).resolve().parent / "pointers"
POINTER_FILES = ("doppel_pointers", "mid_pointers", "rt_pointers")


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="the builders' data folder")
    ap.add_argument("--sft", type=Path, help="build_sft.py's output folder that was trained on (default: DATA/sft)")
    ap.add_argument("--mirror", type=Path, required=True, help="the EUvsDisinfo mirror parquet")
    ap.add_argument("--fresh-pool", type=Path, required=True, help="the sealed pool's cases.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="gets train/ and eval/")
    a = ap.parse_args()

    sft = a.sft or a.data / "sft"
    _copy(sft / "narr_sft.parquet", a.out / "train" / "data" / "train-00000-of-00001.parquet")
    _copy(sft / "manifest.json", a.out / "train" / "manifest.json")

    eval_dir = a.out / "eval"
    for name, source in EVAL_SOURCES.items():
        _copy(a.data / source, eval_dir / EVAL_FILES[name])
    for name in POINTER_FILES:
        _copy(POINTERS / f"{name}.jsonl", eval_dir / EVAL_FILES[name])
    for name in ("real_pointers", *POINTER_FILES):
        pointers = [json.loads(line) for line in (eval_dir / EVAL_FILES[name]).open(encoding="utf-8")]
        if any("input" in row or "text" in row for row in pointers):
            raise SystemExit(f"{EVAL_FILES[name]} holds source text; publish the pointers only")
    fresh_items.load_pool(a.fresh_pool)
    _copy(a.fresh_pool, eval_dir / EVAL_FILES["fresh_pool"])
    links = pd.read_parquet(a.mirror, columns=["link"]).link.str.extract(r"/report/([^/?#]+)/?")[0].dropna()
    known = sorted({urllib.parse.unquote(slug).lower() for slug in links})
    (eval_dir / EVAL_FILES["known_case_ids"]).write_text("".join(f"{slug}\n" for slug in known))
    print(json.dumps({"train": str(a.out / "train"), "eval": str(eval_dir), "known_case_ids": len(known)}))


if __name__ == "__main__":
    main()
