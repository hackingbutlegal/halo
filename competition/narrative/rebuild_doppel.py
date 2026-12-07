"""Rebuild the Doppelganger / Overload / Matryoshka items from pointers/doppel_pointers.jsonl, checking each sha256.

A text-layer item is the n_words words on the cited PDF page whose first anchor_words words hash to anchor_sha256; a
screenshot item has no text layer and comes from --transcripts (JSONL {id, text}). The output is operation text
inside third-party reports: keep it local, and never publish or train on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pymupdf
import requests

from archive_text import UA, sha256
from textclean import clean_input

QUOTES = "„“”\"'‚‘’«»"


def normalize(text: str) -> str:
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("­", "")
    text = re.sub(r"(?<=[a-zäöüß])-\n(?=[a-zäöüß])", "", text)  # line-break hyphenation
    return re.sub(r"\s+", " ", text).strip()


def fetch_pdf(url: str, digest: str, cache: Path) -> Path:
    path = cache / digest
    if not path.exists():
        path.write_bytes(requests.get(url, headers=UA, timeout=120).content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(
            f"{url}: sha256 differs from the pointer's source_sha256; pass the archived copy with --local-pdf"
        )
    return path


def anchored_words(doc: pymupdf.Document, page: int | None, pointer: dict) -> str | None:
    """The n_words words that start where the pointer's anchor hash matches, searching the cited page first."""
    near = [page - 1, page - 2, page] if page else []
    order = [p for p in near if 0 <= p < len(doc)] + [p for p in range(len(doc)) if p not in near]
    width = pointer["anchor_words"]
    for p in order:
        words = normalize(doc[p].get_text()).split(" ")
        keys = [w.strip(QUOTES) for w in words]
        for i in range(len(words) - width + 1):
            if sha256(" ".join(keys[i : i + width])) == pointer["anchor_sha256"]:
                window = words[i : i + pointer["n_words"]]
                window[0], window[-1] = window[0].lstrip(QUOTES), window[-1].rstrip(QUOTES)
                return " ".join(window)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pointers", type=Path, required=True)
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="items.jsonl (each pointer row plus input), as eval.py --fresh-dir reads",
    )
    ap.add_argument("--cache", type=Path, required=True, help="downloaded reports, named by their sha256")
    ap.add_argument("--transcripts", type=Path, help="JSONL {id, text}: hand transcriptions of screenshot items")
    ap.add_argument("--local-pdf", action="append", default=[], help="source_id=path of a local copy of a report")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    local = dict(x.split("=", 1) for x in a.local_pdf)
    manual = {}
    if a.transcripts:
        manual = {r["id"]: r["text"] for r in map(json.loads, a.transcripts.open(encoding="utf-8"))}
    docs: dict[str, pymupdf.Document] = {}
    ok = bad = missing = 0
    with a.out.open("w", encoding="utf-8") as sink:
        for pointer in map(json.loads, a.pointers.open(encoding="utf-8")):
            text = manual.get(pointer["id"])
            if text is None and pointer.get("anchor_sha256"):
                source = pointer["source_id"]
                if source not in docs:
                    path = Path(local[source]) if source in local else None
                    path = path or fetch_pdf(pointer["source_url"], pointer["source_sha256"], a.cache)
                    docs[source] = pymupdf.open(path)
                page = pointer["page"] if isinstance(pointer["page"], int) else None
                text = anchored_words(docs[source], page, pointer)
            if text is None:
                missing += 1
                continue
            text = clean_input(text)
            if sha256(text) != pointer["text_sha256"]:
                bad += 1
                continue
            ok += 1
            sink.write(json.dumps(pointer | {"input": text}, ensure_ascii=False) + "\n")
    print(json.dumps({"rebuilt": ok, "hash_mismatch": bad, "needs_transcription": missing}))


if __name__ == "__main__":
    main()
