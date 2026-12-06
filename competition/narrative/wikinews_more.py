"""More Wikinews articles (EN/RU/UK) for the extra `none` rows: wider topic queries, wikinews.py's filters and split.

An article whose hash falls in the eval share is written with split "eval" and never trained on; articles already in
--existing are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wikinews import LICENCE, fetch, search

QUERIES = {
    "en": [
        "Russia",
        "Kremlin",
        "Putin",
        "Ukraine war",
        "Kyiv",
        "European Parliament",
        "European Commission",
        "NATO summit",
        "election results",
        "general election",
        "United States Congress",
        "White House",
        "Supreme Court United States",
        "Republican Party",
        "Democratic Party",
        "vaccination",
        "World Health Organization",
        "pandemic",
        "hospital",
        "journalist arrested",
        "censorship",
        "protest",
        "corruption",
        "Poland",
        "Germany chancellor",
        "France president",
        "Hungary",
        "Romania",
        "Armenia",
        "Serbia",
        "Lithuania",
        "Finland",
        "refugees",
        "inflation",
        "energy prices",
        "military aid",
        "United Nations Security Council",
    ],
    "ru": [
        "Россия",
        "Путин",
        "Кремль",
        "выборы президента",
        "Государственная дума",
        "Европейский союз",
        "саммит НАТО",
        "журналист",
        "цензура",
        "протест",
        "коррупция",
        "здравоохранение",
        "пандемия",
        "США",
        "Конгресс США",
        "Польша",
        "Германия",
        "Франция",
        "война",
        "Киев",
        "ООН",
        "инфляция",
        "мигранты",
    ],
    "uk": [
        "Росія",
        "Київ",
        "Зеленський",
        "Верховна Рада",
        "вибори",
        "Європейський Союз",
        "журналіст",
        "корупція",
        "пандемія",
        "США",
        "Польща",
        "війна",
        "Німеччина",
        "ООН",
        "протест",
        "Путін",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--existing", type=Path, required=True, help="wikinews.py output")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-query", type=int, default=40)
    ap.add_argument("--eval-share", type=float, default=0.15)
    a = ap.parse_args()
    known = {(r["wiki"], r["pageid"]) for r in map(json.loads, a.existing.open(encoding="utf-8"))}
    rows, seen = [], set(known)
    for wiki, queries in QUERIES.items():
        ids = []
        for q in queries:
            new = [p for p in search(wiki, q, a.per_query) if (wiki, p) not in seen]
            seen |= {(wiki, p) for p in new}
            ids += new
        for art in fetch(wiki, ids):
            if not 400 <= len(art["text"]) <= 6000:
                continue
            h = int(hashlib.sha256(f"{wiki}:{art['pageid']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            rows.append(art | {"licence": LICENCE[wiki], "split": "eval" if h < a.eval_share else "train"})
        print(wiki, len(rows), flush=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {
        "articles": len(rows),
        "train": sum(r["split"] == "train" for r in rows),
        "by_wiki": {w: sum(r["wiki"] == w for r in rows) for w in QUERIES},
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
