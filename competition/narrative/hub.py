"""Where the public eval data lives on the Hugging Face Hub, and a standard-library downloader.

The public repo needs no token; HF_TOKEN, when set, is sent so a private copy of the same layout can be read too.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

EVAL_REPO = "andywu86/narrative-analyst-eval"
# The revision every reported score was measured on; later commits to the repo changed its README only.
EVAL_REVISION = "44ede03d6d7ceab1f994befcb597ad985d810b05"
EVAL_FILES = {
    "summaries": "eval/summaries.jsonl",
    "posts_a": "eval/posts_A.jsonl",
    "posts_b": "eval/posts_B.jsonl",
    "none_a": "eval/none_A.jsonl",
    "none_b": "eval/none_B.jsonl",
    "analyst_posts": "eval/analyst_posts.jsonl",
    "kremlin_statements": "eval/kremlin_statements.jsonl",
    "never_accuse": "eval/never_accuse.jsonl",
    "overlap_report": "eval/overlap_report.json",
    "fresh_pool": "fresh/cases.jsonl",
    "known_case_ids": "fresh/known_case_ids.txt",
    "general": "general/general_items.jsonl",
    "general_sha256": "general/general_items.sha256",
    "real_pointers": "real/real_pointers.jsonl",
    "doppel_pointers": "pointers/doppel_pointers.jsonl",
    "mid_pointers": "pointers/mid_pointers.jsonl",
    "rt_pointers": "pointers/rt_pointers.jsonl",
    "cases": "source/cases_v2.parquet",
}


def default_cache() -> Path:
    return Path(tempfile.gettempdir()) / "narrative-analyst" / "hub"


def fetch(name: str, repo: str = EVAL_REPO, revision: str = EVAL_REVISION, cache: Path | None = None) -> Path:
    """Local path of EVAL_FILES[name] from a public dataset repo, downloaded once per revision."""
    target = (cache or default_cache()) / repo.replace("/", "--") / revision / EVAL_FILES[name]
    if not target.exists():
        url = (
            f"https://huggingface.co/datasets/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/"
            f"{EVAL_FILES[name]}"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        token = os.environ.get("HF_TOKEN")
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as sink:
            shutil.copyfileobj(response, sink)
        partial.replace(target)
    return target
