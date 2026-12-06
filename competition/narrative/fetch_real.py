"""Local-only real-text check set, published as pointers only (never the text, never trained on).

For held-out cases, fetch the archived article EUvsDisinfo recorded, keep EN/RU/UK ones, and ask the rewriter model
which contiguous paragraphs state the claim. Writes real_pointers.jsonl (URL, snapshot, offsets, sha256, label;
publishable), real_local.jsonl and raw/ (the text itself: keep local). rebuild_real.py restores the passages.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from archive_text import document_text, fetch_html, paragraphs, sha256, snapshot_timestamp
from openrouter import SpendGuard, chat
from textclean import language

MODEL = "z-ai/glm-5.3-flash"
MAX_WORDS = 260
SIDE_PRIORITY = {"eval": 0, "eval_group": 0, "eval_reserve": 1, "real_candidate": 2}


def pick_span(paras: list[str], title: str, guard: SpendGuard) -> tuple[int, int] | None:
    numbered = "\n".join(f"[{i}] {p[:700]}" for i, p in enumerate(paras[:60]))[:14000]
    prompt = (
        f"Below are the numbered paragraphs of an article. Which contiguous paragraphs (about 100-200 words in "
        f'total) state this claim most directly: "{title}"? If the article does not state it, answer '
        f'{{"start": -1, "end": -1}}.\nReply with JSON only: {{"start": <i>, "end": <j>}}\n\n{numbered}'
    )
    reply, _ = chat(MODEL, [{"role": "user", "content": prompt}], guard, json_mode=True)
    try:
        span = json.loads(re.search(r"\{.*\}", reply, re.S).group(0))
        i, j = int(span["start"]), int(span["end"])
    except (TypeError, ValueError, AttributeError, KeyError):
        return None
    if i < 0 or j < i or j >= len(paras):
        return None
    while sum(len(p.split()) for p in paras[i : j + 1]) < 80 and j + 1 < len(paras):
        j += 1
    return i, j


def char_span(paras: list[str], i: int, j: int) -> tuple[int, int]:
    """Offsets of paragraphs i..j in document_text, the end cut at MAX_WORDS words."""
    start = sum(len(p) + 2 for p in paras[:i])
    end = start + len("\n\n".join(paras[i : j + 1]))
    text = "\n\n".join(paras)[start:end]
    words = list(re.finditer(r"\S+", text))
    if len(words) > MAX_WORDS:
        end = start + words[MAX_WORDS - 1].end()
    return start, end


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--mirror", type=Path, required=True, help="EUvsDisinfo mirror parquet (link, link_archive)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--per-label", type=int, default=14)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    guard = SpendGuard(a.max_usd)
    cases = pd.read_parquet(a.cases)
    mirror = pd.read_parquet(a.mirror, columns=["link", "link_archive"])
    mirror["case_id"] = mirror.link.str.extract(r"/report/([^/]+)/?")[0]
    cases = cases.merge(mirror[["case_id", "link_archive"]].drop_duplicates("case_id"), on="case_id")
    cand = cases[cases.split_v2.isin(list(SIDE_PRIORITY)) & (cases.link_archive.map(len) > 0)].copy()
    cand = cand[
        cand.article_language.map(
            lambda x: x is None or not len(x) or bool(set(x) & {"English", "Russian", "Ukrainian"})
        )
    ]
    cand["lang_tier"] = cand.article_language.map(
        lambda x: 0 if x is not None and "Ukrainian" in x else 1 if x is not None and "Russian" in x else 2
    )
    cand["side"] = cand.split_v2.map(SIDE_PRIORITY)
    cand = cand.sample(frac=1, random_state=a.seed).sort_values(["lang_tier", "side"], kind="stable")
    cand = cand.drop_duplicates("group")
    raw_dir = a.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    kept, per, tried = [], Counter(), 0
    for row in cand.itertuples():
        if len(kept) >= a.n or guard.exhausted:
            break
        if per[row.label] >= a.per_label:
            continue
        for url in list(row.link_archive)[:2]:
            url = url.strip()
            tried += 1
            html = fetch_html(url, raw_dir)
            paras = paragraphs(html) if html else []
            if sum(len(p.split()) for p in paras) < 120:
                continue
            lang = language(" ".join(paras[:20]))
            if lang == "other":
                break
            span = pick_span(paras, row.title, guard)
            if not span:
                continue
            doc = document_text(html)
            start, end = char_span(paras, *span)
            passage = doc[start:end]
            if len(passage.split()) < 60:
                continue
            pointer = {
                "id": f"real-{row.case_id}",
                "case_id": row.case_id,
                "kind": "narrative",
                "gold": row.label,
                "gold_all": list(row.valid_set),
                "lang": lang,
                "split_v2": row.split_v2,
                "archive_url": url,
                "snapshot_timestamp": snapshot_timestamp(url),
                "char_start": start,
                "char_end": end,
                "passage_sha256": sha256(passage),
                "document_sha256": sha256(doc),
            }
            kept.append(pointer | {"input": passage})
            per[row.label] += 1
            print(
                len(kept),
                row.label,
                lang,
                row.split_v2,
                len(passage.split()),
                "words",
                f"${guard.spent:.4f}",
                flush=True,
            )
            break
    with (
        (a.out_dir / "real_pointers.jsonl").open("w", encoding="utf-8") as pointers,
        (a.out_dir / "real_local.jsonl").open("w", encoding="utf-8") as local,
    ):
        for row in kept:
            local.write(json.dumps(row, ensure_ascii=False) + "\n")
            pointers.write(json.dumps({k: v for k, v in row.items() if k != "input"}, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "kept": len(kept),
                "urls_tried": tried,
                "per_label": dict(per),
                "langs": dict(Counter(r["lang"] for r in kept)),
                "sides": dict(Counter(r["split_v2"] for r in kept)),
                "spent": round(guard.spent, 4),
            }
        )
    )


if __name__ == "__main__":
    main()
