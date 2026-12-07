"""Rebuild the RT news items from pointers/rt_pointers.jsonl (Wayback capture + paragraph offsets), checking each sha256.

An item is the article body's <p> paragraphs par_first..par_last joined by spaces. RT is copyrighted and under EU
sanctions: keep the output on your machine, send it to no remote service, and never publish or train on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import bs4
import requests

UA = {"User-Agent": "narrative-research/0.1 (research prototype)"}
BODY_SELECTORS = ("div.article__text", "div.article__text-wrapper", "div.article-body", "div.text", "article")


def body_paragraphs(html: str) -> list[str]:
    soup = bs4.BeautifulSoup(html, "html.parser")
    for selector in BODY_SELECTORS:
        body = soup.select_one(selector)
        if body:
            pars = [re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip() for p in body.find_all("p")]
            pars = [p for p in pars if p]
            if len(pars) >= 2:
                return pars
    return []


def fetch_capture(pointer: dict, cache: Path) -> str | None:
    """The raw archived HTML of the pointer's capture, cached; at most one request per 4 seconds."""
    url = f"https://web.archive.org/web/{pointer['timestamp']}id_/{pointer['original_url']}"
    path = cache / (hashlib.sha1(url.encode()).hexdigest() + ".html")
    if path.exists():
        return path.read_text(encoding="utf-8")
    time.sleep(4)
    try:
        response = requests.get(url, headers=UA, timeout=90)
    except requests.RequestException:
        return None
    if response.status_code != 200:
        return None
    path.write_text(response.text, encoding="utf-8")
    return response.text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pointers", type=Path, required=True)
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="items.jsonl (each pointer row plus input), as eval.py --fresh-dir reads",
    )
    ap.add_argument("--cache", type=Path, required=True, help="downloaded captures")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    ok = bad = 0
    with a.out.open("w", encoding="utf-8") as sink:
        for pointer in map(json.loads, a.pointers.open(encoding="utf-8")):
            html = fetch_capture(pointer, a.cache)
            text = " ".join(body_paragraphs(html)[pointer["par_first"] : pointer["par_last"] + 1]) if html else ""
            if not text or hashlib.sha256(text.encode()).hexdigest() != pointer["sha256"]:
                bad += 1
                continue
            ok += 1
            sink.write(json.dumps(pointer | {"input": text}, ensure_ascii=False) + "\n")
    print(json.dumps({"rebuilt": ok, "missing_or_changed": bad}))


if __name__ == "__main__":
    main()
