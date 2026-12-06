"""Fetch an archived article (archive.euvsd.info or web.archive.org) and reduce it to its paragraph text.

``document_text`` is the one canonical text real-text pointers index into: the article's block paragraphs (>= 8
words, de-duplicated) joined by blank lines. A pointer's char offsets and sha256 are taken over this string, so the
rebuild script recovers the identical passage from the same snapshot.
"""

from __future__ import annotations

import hashlib
import re
import time
from html.parser import HTMLParser
from pathlib import Path

import requests

UA = {"User-Agent": "Mozilla/5.0 (research; narrative-dataset)"}


class _Paragraphs(HTMLParser):
    BLOCK = {"p", "h1", "h2", "h3", "li", "blockquote"}
    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form"}

    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self.buf: list[str] = []
        self.depth_block = 0
        self.depth_skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth_skip += 1
        if tag in self.BLOCK:
            self.depth_block += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth_skip:
            self.depth_skip -= 1
        if tag in self.BLOCK and self.depth_block:
            self.depth_block -= 1
            if not self.depth_block:
                text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
                if len(text.split()) >= 8:
                    self.out.append(text)
                self.buf = []

    def handle_data(self, data):
        if self.depth_block and not self.depth_skip:
            self.buf.append(data)


def paragraphs(html: str) -> list[str]:
    parser = _Paragraphs()
    parser.feed(html)
    return list(dict.fromkeys(parser.out))


def document_text(html: str) -> str:
    return "\n\n".join(paragraphs(html))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _decode(response: requests.Response) -> str:
    try:
        return response.content.decode("utf-8")
    except UnicodeDecodeError:
        return response.content.decode(response.apparent_encoding or "utf-8", errors="replace")


def _repair(text: str) -> str:
    """Undo UTF-8 read as Latin-1 in a cached page."""
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def raw_snapshot_url(url: str) -> str | None:
    """The URL whose body is the archived HTML itself (resolving archive.euvsd.info's viewer page)."""
    if "archive.euvsd.info/snapshots/" in url:
        page = requests.get(url, headers=UA, timeout=30).text
        match = re.search(r'kind:"html",fileUrl:"([^"]+)"', page)
        return match.group(1) if match else None
    if url.startswith(("https://web.archive.org/web/", "http://web.archive.org/web/")):
        return re.sub(r"/web/(\d+)[a-z_]*/", r"/web/\1id_/", url)
    return None


def snapshot_timestamp(url: str) -> str | None:
    match = re.search(r"/web/(\d{8,14})", url)
    return match.group(1) if match else None


def fetch_html(url: str, cache_dir: Path | None = None, pause: float = 1.0) -> str | None:
    """HTML of an archived article, cached under cache_dir by sha1(url); None when unavailable."""
    cache = cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".html") if cache_dir else None
    if cache and cache.exists():
        return _repair(cache.read_text(errors="replace"))
    try:
        raw = raw_snapshot_url(url)
        if not raw:
            return None
        html = _decode(requests.get(raw, headers=UA, timeout=60))
    except requests.RequestException:
        return None
    if cache:
        cache.write_text(html)
    time.sleep(pause)
    return html
