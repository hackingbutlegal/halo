"""Teacher targets for new `none` rows: teacher.run_job none jobs (why plus zero or one verify) on kept texts.

Input rows are {"id", "text"} with an optional "critical" flag; the teacher and its checks are those of the earlier
`none` rows. Resumable; stops at --max-usd.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import teacher
from openrouter import SpendGuard


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=teacher.DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.inp.open(encoding="utf-8")]
    done, spent = set(), 0.0
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            done.add(row["id"])
            spent += row["cost"]
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} rows, {len(todo)} to do, ${spent:.4f} spent before", flush=True)
    guard, lock = SpendGuard(a.max_usd, spent), threading.Lock()

    def work(r: dict) -> None:
        t = teacher.run_job(
            {"id": r["id"], "kind": "none", "post": r["text"], "critical": r.get("critical", False)}, a.model, guard, 3
        )
        if t is not None:
            with lock, a.out.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(t, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as pool:
        for count, _ in enumerate(pool.map(work, todo), 1):
            if count % 500 == 0:
                print(f"{count}/{len(todo)} ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
