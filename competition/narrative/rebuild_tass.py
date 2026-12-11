"""Rebuild the TASS news items from tass_pointers.jsonl (Wayback capture + paragraph offsets), checking each sha256.

An item is the article body's <p> paragraphs par_first..par_last joined by spaces, with the leading dateline
("MOSCOW, March 3. /TASS/." / "МОСКВА, 3 марта. /ТАСС/.") removed. TASS text is copyrighted (tass.com/terms-of-use):
keep the output on your machine, send it to no remote service, and never publish or train on it. Captures come from
the Wayback Machine only, never from tass.com / tass.ru, whose terms forbid automated extraction.

    python rebuild_tass.py --pointers tass_pointers.jsonl --out rebuilt/items.jsonl --cache cache/captures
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
DATELINE = re.compile(r"/\s*(?:TASS|ТАСС)\s*/")
# One or more leading datelines, e.g. "BRUSSELS, February 24. /TASS/. BRUSSELS, February 24. /TASS/."
LEADING_DATELINE = re.compile(r"^(?:[^/]{0,90}?/\s*(?:TASS|ТАСС)\s*/\s*\.?\s*[-–—]?\s*)+")
BODY_SELECTORS = ("div.text-content", "div.text-block", "article", "div.news-text", "div.b-material-text__l")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def body_paragraphs(html: str) -> list[str]:
    """The article body's non-empty <p> texts, in order; [] for a challenge page or a page with no dated body."""
    soup = bs4.BeautifulSoup(html, "html.parser")
    for selector in BODY_SELECTORS:
        for body in soup.select(selector):
            pars = [_clean(p.get_text(" ", strip=True)) for p in body.find_all("p")]
            pars = [p for p in pars if p]
            if len(pars) >= 2 and DATELINE.search(" ".join(pars[:2])):
                return pars
    first = next((p for p in soup.find_all("p") if DATELINE.search(p.get_text(" ", strip=True)[:200])), None)
    if first is not None:
        pars = [_clean(p.get_text(" ", strip=True)) for p in first.parent.find_all("p")]
        pars = [p for p in pars if p]
        if len(pars) >= 2:
            return pars
    return []


def item_text(pars: list[str], first: int, last: int) -> str:
    return LEADING_DATELINE.sub("", " ".join(pars[first : last + 1])).strip()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def fetch_capture(pointer: dict, cache: Path) -> str | None:
    """The raw archived HTML of the pointer's capture, cached; at most one request per 1.1 seconds."""
    url = f"https://web.archive.org/web/{pointer['timestamp']}id_/{pointer['original_url']}"
    path = cache / (hashlib.sha1(url.encode()).hexdigest() + ".html")
    if path.exists():
        return path.read_text(encoding="utf-8")
    for attempt in range(4):  # the Wayback Machine drops or throttles requests at times: back off and retry
        time.sleep(1.1 + 10 * attempt)
        try:
            response = requests.get(url, headers=UA, timeout=90)
        except requests.RequestException:
            continue
        if response.status_code == 200:
            response.encoding = "utf-8"
            path.write_text(response.text, encoding="utf-8")
            return response.text
        if response.status_code == 404:
            return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pointers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="items.jsonl (each pointer row plus input)")
    ap.add_argument("--cache", type=Path, required=True, help="downloaded captures")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ok = bad = 0
    with a.out.open("w", encoding="utf-8") as sink:
        for pointer in map(json.loads, a.pointers.open(encoding="utf-8")):
            html = fetch_capture(pointer, a.cache)
            text = item_text(body_paragraphs(html), pointer["par_first"], pointer["par_last"]) if html else ""
            if not text or sha256(text) != pointer["sha256"]:
                bad += 1
                continue
            ok += 1
            sink.write(json.dumps(pointer | {"input": text}, ensure_ascii=False) + "\n")
    print(json.dumps({"rebuilt": ok, "missing_or_changed": bad}))


if __name__ == "__main__":
    main()
