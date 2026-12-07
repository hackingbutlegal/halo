"""EUvsDisinfo analysis paragraphs (EN, RU, UK) for `none` rows, read from the Wayback Machine's archived copies.

The site refuses automated clients, so articles come from the CDX index. The /report/ case pages the eval sets are
built from are skipped, and so are paragraphs that quote an official: a government statement is not a clean negative.
The text is reused with acknowledgement of EUvsDisinfo (EEAS East StratCom Task Force).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

import requests

USER_AGENT = "narrative-dataset/0.2 (research)"
SKIP_SLUG = re.compile(
    r"\.(xml|php|txt|json)$|^(feed|page|tag|category|author|search|about|contact|report|"
    r"disinfo-database|disinformation-cases|wp-|figure-of-the-week|quiz|events?|newsletter)"
)
OFFICIAL = re.compile(
    r"\b(said|stated|told reporters|according to (the )?(ministry|government|kremlin|spokes)|"
    r"spokesperson|spokesman|minister|president \w+ (said|stated))\b|заяви|сообщил|повідомив|"
    r"заявил|міністр|министр|пресс-секретар|прес-секретар",
    re.I,
)
LANG_PREFIX = {"en": "", "ru": "ru", "uk": "ua"}


class Paragraphs(HTMLParser):
    """Text of <p> elements inside the page body."""

    def __init__(self) -> None:
        super().__init__()
        self.depth, self.buf, self.out = 0, [], []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "p":
            self.depth += 1
            self.buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "p" and self.depth:
            self.depth -= 1
            self.out.append(re.sub(r"\s+", " ", html.unescape("".join(self.buf))).strip())

    def handle_data(self, data: str) -> None:
        if self.depth:
            self.buf.append(data)


def article_urls(cdx: Path, lang: str) -> list[tuple[str, str]]:
    """(timestamp, url) of article pages for one language, the latest capture per URL."""
    latest: dict[str, str] = {}
    for line in cdx.read_text().splitlines():
        if " " not in line:
            continue
        ts, url = line.split(" ", 1)
        seg = [s for s in urllib.parse.urlparse(url).path.split("/") if s]
        prefix = LANG_PREFIX[lang]
        slug = seg[1:] if prefix and seg[:1] == [prefix] else (seg if not prefix else [])
        if len(slug) != 1 or SKIP_SLUG.search(slug[0]) or "?" in url:
            continue
        if not prefix and seg[0] in {p for p in LANG_PREFIX.values() if p} | {"de", "fr", "es", "it", "pl", "ro"}:
            continue
        latest[url] = max(ts, latest.get(url, ""))
    return sorted((ts, url) for url, ts in latest.items())


def fetch(ts: str, url: str) -> str:
    for attempt in range(3):
        try:
            r = requests.get(
                f"https://web.archive.org/web/{ts}id_/{url}", headers={"User-Agent": USER_AGENT}, timeout=60
            )
            if r.status_code == 200:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    return ""


def paragraphs(page: str, lang: str, lo: int, hi: int) -> list[str]:
    parser = Paragraphs()
    parser.feed(page)
    out = []
    for p in parser.out:
        cyr = len(re.findall(r"[Ѐ-ӿ]", p)) / max(len(re.findall(r"\w", p)), 1)
        if not lo <= len(p) <= hi or OFFICIAL.search(p) or re.search(r"https?://|www\.|@\w|©|cookie", p, re.I):
            continue
        if (lang == "en") == (cyr > 0.3):
            continue
        if lang == "uk" and not re.search(r"[іїєґ]", p, re.I):
            continue
        out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cdx", type=Path, required=True, help="CDX lines 'timestamp url' for euvsdisinfo.eu/")
    ap.add_argument("--n-en", type=int, default=260)
    ap.add_argument("--n-ru", type=int, default=110)
    ap.add_argument("--n-uk", type=int, default=90)
    ap.add_argument("--per-article", type=int, default=4)
    ap.add_argument("--min-chars", type=int, default=150)
    ap.add_argument("--max-chars", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=4, help="parallel Wayback requests")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    done = {json.loads(line)["url"] for line in a.out.open(encoding="utf-8")} if a.out.exists() else set()
    rng = random.Random(a.seed)
    for lang, n in (("en", a.n_en), ("ru", a.n_ru), ("uk", a.n_uk)):
        urls = article_urls(a.cdx, lang)
        rng.shuffle(urls)
        picked = urls[:n]
        print(f"{lang}: {len(urls)} articles, fetching {len(picked)}", flush=True)
        todo = [(ts, url) for ts, url in picked if url not in done]
        with a.out.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(a.workers) as pool:
            pages = pool.map(lambda tu: (tu, fetch(*tu)), todo)
            for count, ((ts, url), page) in enumerate(pages, 1):
                paras = paragraphs(page, lang, a.min_chars, a.max_chars)
                for k, p in enumerate(rng.sample(paras, min(a.per_article, len(paras)))):
                    pid = hashlib.sha256(f"{url}#{p}".encode()).hexdigest()[:12]
                    sink.write(
                        json.dumps(
                            {"id": f"euvd-{lang}-{pid}", "url": url, "capture": ts, "lang": lang, "text": p, "k": k},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                if not paras:
                    sink.write(json.dumps({"id": None, "url": url, "capture": ts, "lang": lang, "text": ""}) + "\n")
                sink.flush()
                if count % 25 == 0:
                    print(f"{lang} {count}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
