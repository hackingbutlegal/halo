"""Rebuild the real-text passages from real_pointers.jsonl, fetching each archive snapshot and checking its sha256.

The output holds third-party copyrighted text: keep it local, and never publish or train on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from archive_text import document_text, fetch_html, sha256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pointers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    a = ap.parse_args()
    if a.cache:
        a.cache.mkdir(parents=True, exist_ok=True)
    ok = bad = 0
    with a.out.open("w", encoding="utf-8") as sink:
        for line in a.pointers.open(encoding="utf-8"):
            row = json.loads(line)
            html = fetch_html(row["archive_url"], a.cache)
            passage = document_text(html)[row["char_start"] : row["char_end"]] if html else ""
            if not passage or sha256(passage) != row["passage_sha256"]:
                bad += 1
                print("mismatch", row["id"], file=sys.stderr)
                continue
            sink.write(json.dumps(row | {"input": passage}, ensure_ascii=False) + "\n")
            ok += 1
    print(json.dumps({"rebuilt": ok, "missing_or_changed": bad}))


if __name__ == "__main__":
    main()
