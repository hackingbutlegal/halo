"""Rebuild the Kremlin and Russian MFA statement items from pointers/{kremlin,mid}_pointers.jsonl, checking each sha256.

Each pointer names a transcript page and the first <p> of a 60-300-word segment of the named speaker's words; the
page is cut into those segments again and the one whose sha256 matches is kept. kremlin.ru text is CC BY 4.0 (cite the
URL); mid.ru allows non-commercial use, verbatim, with a link: keep that output local. Never train on either.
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
MIN_WORDS, MAX_WORDS = 60, 300
SPEAKER = re.compile(
    r"^\s*((?:President of Russia |Foreign Minister |Russian Foreign Minister )?"
    r"(?:[A-Z][a-z]+(?:[ -][A-Z][a-z]+){0,3}|[А-ЯЁ]\.(?:[А-ЯЁ]\.)?\s?[А-ЯЁ][а-яё-]+(?:-[А-ЯЁ][а-яё]+)?"
    r"|Вопрос|Ответ|Реплика|Ведущий|Question|Answer|Remark|Moderator)"
    r"(?: \([^)]{1,60}\))?)\s*:\s+"
)
TARGET = {
    "kremlin": re.compile(r"Путин|Putin"),
    "mid_lavrov": re.compile(r"Лавров|Lavrov|^Ответ$|^Answer$"),
    "mid_briefing": re.compile(r"Захаров|Zakharov|^Ответ$|^Answer$"),
}


def fetch_page(url: str, cache: Path) -> str | None:
    """The page's HTML, cached by sha1(url): the site first (kremlin.ru through www.kremlin.ru, which it serves
    unthrottled), then the Wayback Machine. At most one request per 4 seconds."""
    path = cache / (hashlib.sha1(url.encode()).hexdigest() + ".html")
    if path.exists():
        return path.read_text(encoding="utf-8")
    direct = url.replace("http://kremlin.ru/", "http://www.kremlin.ru/", 1)
    for attempt in (direct, f"https://web.archive.org/web/2026id_/{url}"):
        time.sleep(4)
        try:
            response = requests.get(attempt, headers=UA, timeout=60)
        except requests.RequestException:
            continue
        if response.status_code == 200 and len(response.text) > 2000:
            if not response.encoding or response.encoding.lower() == "iso-8859-1":
                response.encoding = "utf-8"
            path.write_text(response.text, encoding="utf-8")
            return response.text
    return None


def paragraphs(html: str, source: str) -> list[str]:
    soup = bs4.BeautifulSoup(html, "html.parser")
    body = soup.select_one("div.entry-content" if source == "kremlin" else "div.text")
    if body is None:
        return []
    return [re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip() for p in body.find_all("p")]


def _split_long(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?…])\s+(?=[A-ZА-ЯЁ«\"“])", text)
    chunks, current = [], []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence]).split()) > MAX_WORDS:
            chunks.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if MIN_WORDS <= len(c.split()) <= MAX_WORDS]


def segments(pars: list[str], source: str) -> list[dict]:
    """The target speaker's paragraphs merged into 60-300-word segments, each with its (par_first, par_last)."""
    has_markers = sum(bool(SPEAKER.match(p)) for p in pars) >= 2
    speaker_is_target = not has_markers or source != "kremlin"
    out, buf, start = [], [], None
    last_question = False

    def flush(end: int) -> None:
        nonlocal buf, start
        if buf:
            text = " ".join(buf)
            n = len(text.split())
            if MIN_WORDS <= n <= MAX_WORDS:
                out.append({"text": text, "par_first": start, "par_last": end})
            elif n > MAX_WORDS and len(buf) == 1:
                out.extend({"text": piece, "par_first": start, "par_last": end} for piece in _split_long(text))
        buf, start = [], None

    for i, par in enumerate(pars):
        if not par:
            continue
        marker = SPEAKER.match(par)
        if marker:
            flush(i - 1)
            who = marker.group(1)
            speaker_is_target = bool(TARGET[source].search(who))
            last_question = bool(re.match(r"Вопрос|Question", who))
            par = par[marker.end() :].strip()
        elif last_question and source != "kremlin":
            speaker_is_target, last_question = True, False
        # A short line without final punctuation is a topic heading in briefings and transcripts.
        if len(par.split()) < 25 and not re.search(r"[.!?…»\"”:]$", par):
            flush(i - 1)
            continue
        if not speaker_is_target:
            continue
        if buf and len(" ".join(buf).split()) + len(par.split()) > MAX_WORDS:
            flush(i - 1)
        if start is None:
            start = i
        buf.append(par)
        if len(" ".join(buf).split()) >= 120:
            flush(i)
    flush(len(pars) - 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pointers", type=Path, required=True)
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="items.jsonl (each pointer row plus input), as eval.py --fresh-dir reads",
    )
    ap.add_argument("--cache", type=Path, required=True, help="downloaded pages")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    ok = bad = 0
    with a.out.open("w", encoding="utf-8") as sink:
        for pointer in map(json.loads, a.pointers.open(encoding="utf-8")):
            html = fetch_page(pointer["url"], a.cache)
            found = segments(paragraphs(html, pointer["source"]), pointer["source"]) if html else []
            text = next(
                (
                    s["text"]
                    for s in found
                    if s["par_first"] == pointer["par_first"]
                    and hashlib.sha256(s["text"].encode()).hexdigest() == pointer["sha256"]
                ),
                None,
            )
            if text is None:
                bad += 1
                continue
            ok += 1
            sink.write(json.dumps(pointer | {"input": text}, ensure_ascii=False) + "\n")
    print(json.dumps({"rebuilt": ok, "missing_or_changed": bad}))


if __name__ == "__main__":
    main()
