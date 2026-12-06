"""Neutral Wikinews articles (EN/RU/UK) on the narratives' topics, the second source of the "none" class.

Keeps articles of 400-6000 characters as plain text, each with its URL, last-revision date and licence (CC BY 2.5
for older articles, CC BY 4.0 under the current site licence; attribution by URL), split by a hash of wiki and page
id (about 15% eval). Requests are serial and honour 429 Retry-After.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
from pathlib import Path

import requests

UA = {"User-Agent": "narrative-dataset/0.2 (research; serial requests)"}
QUERIES = {
    "en": [
        "NATO",
        "Ukraine Russia",
        "sanctions Russia",
        "election fraud",
        "COVID-19 vaccine",
        "Crimea",
        "Syria war",
        "European Union summit",
        "gas prices Europe",
        "refugees Europe",
        "nuclear weapons",
        "MH17",
        "chemical weapons",
        "Navalny",
        "Georgia protests",
        "Moldova",
        "Belarus protests",
        "Donbas",
        "Zelensky",
        "Baltic states Russia",
        "LGBT rights Europe",
        "World War II memorial",
        "biological laboratory",
        "press freedom",
        "Kosovo Serbia",
    ],
    "ru": [
        "НАТО",
        "Украина",
        "санкции",
        "выборы",
        "вакцина",
        "Крым",
        "Сирия",
        "Евросоюз",
        "газ Европа",
        "беженцы",
        "ядерное оружие",
        "Белоруссия протесты",
        "Грузия",
        "Молдавия",
        "Донбасс",
    ],
    "uk": ["НАТО", "Україна", "санкції", "вибори", "вакцина", "Крим", "Євросоюз", "Росія", "Донбас", "біженці"],
}
LICENCE = {
    "en": "CC BY 2.5 (pre-2023 articles) / CC BY 4.0 (site licence)",
    "ru": "CC BY 2.5 / CC BY 4.0",
    "uk": "CC BY 2.5 / CC BY 4.0",
}


def api(wiki: str, **params) -> dict:
    """One API call, serial, honouring 429 Retry-After (Wikimedia's API etiquette)."""
    params |= {"format": "json", "formatversion": 2, "maxlag": 5}
    for attempt in range(6):
        try:
            r = requests.get(f"https://{wiki}.wikinews.org/w/api.php", params=params, headers=UA, timeout=60)
            if r.status_code == 429 or "maxlag" in r.text[:200]:
                time.sleep(float(r.headers.get("Retry-After", 30 * (attempt + 1))))
                continue
            time.sleep(1.0)
            return r.json()
        except (requests.RequestException, ValueError):
            time.sleep(10 * (attempt + 1))
    return {}


def search(wiki: str, query: str, limit: int) -> list[int]:
    data = api(wiki, action="query", list="search", srsearch=query, srnamespace=0, srlimit=limit)
    return [hit["pageid"] for hit in data.get("query", {}).get("search", [])]


def wikitext_to_text(wikitext: str) -> str:
    """Plain text from article wikitext: drop templates, refs, files, categories, tables; keep link labels."""
    text = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>|<!--.*?-->", "", wikitext, flags=re.S)
    text = re.sub(r"\{\{(?:w|wp|Wikipedia)\|(?:[^|}]*\|)?([^|}]*)\}\}", r"\1", text, flags=re.I)
    for _ in range(4):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\{\|.*?\|\}", "", text, flags=re.S)
    text = re.sub(
        r"\[\[(?:File|Image|Category|Файл|Изображение|Категория|Категорія|Зображення):[^\]]*\]\]", "", text, flags=re.I
    )
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+ ([^\]]*)\]|\[https?://\S+\]", r"\1", text)
    text = re.sub(r"'{2,}|<[^>]+>", "", text)
    text = re.split(
        r"\n=+ ?(Sources|Related news|External links|See also|Источники|Ссылки|Джерела|Посилання|"
        r"Примечания|Примітки)",
        text,
    )[0]
    lines = [ln.strip() for ln in text.split("\n") if ln.strip() and not ln.strip().startswith(("=", "*", "|", "!"))]
    return html.unescape("\n".join(lines)).strip()


def fetch(wiki: str, pageids: list[int]) -> list[dict]:
    out = []
    for i in range(0, len(pageids), 50):
        chunk = pageids[i : i + 50]
        data = api(
            wiki,
            action="query",
            prop="revisions|info",
            rvprop="content|timestamp",
            rvslots="main",
            inprop="url",
            pageids="|".join(map(str, chunk)),
        )
        for page in data.get("query", {}).get("pages", []):
            rev = (page.get("revisions") or [{}])[0]
            content = ((rev.get("slots") or {}).get("main") or {}).get("content", "")
            out.append(
                {
                    "wiki": wiki,
                    "pageid": page["pageid"],
                    "title": page.get("title", ""),
                    "url": page.get("fullurl", ""),
                    "text": wikitext_to_text(content),
                    "last_revision": rev.get("timestamp"),
                }
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-query", type=int, default=12)
    ap.add_argument("--eval-share", type=float, default=0.15)
    a = ap.parse_args()
    rows, seen = [], set()
    for wiki, queries in QUERIES.items():
        ids = []
        for q in queries:
            ids += [p for p in search(wiki, q, a.per_query) if (wiki, p) not in seen]
            seen |= {(wiki, p) for p in ids}
        for art in fetch(wiki, list(dict.fromkeys(ids))):
            if not 400 <= len(art["text"]) <= 6000:
                continue
            h = int(hashlib.sha256(f"{wiki}:{art['pageid']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            rows.append(art | {"licence": LICENCE[wiki], "split": "eval" if h < a.eval_share else "train"})
        print(wiki, len(rows), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "articles": len(rows),
                "eval": sum(r["split"] == "eval" for r in rows),
                "by_wiki": {w: sum(r["wiki"] == w for r in rows) for w in QUERIES},
            }
        )
    )


if __name__ == "__main__":
    main()
