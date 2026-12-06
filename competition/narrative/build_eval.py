"""Assemble the balanced eval sets (22 classes x 15: 20 families, other, none) from the rewrite and Wikinews outputs.

Writes eval_summaries (315 claim summaries + 15 Wikinews leads), eval_posts_A/B (the same 315 claims as posts by
rewriter A, the train rewriter, and B, another model family, + 15 none posts) and eval_none_A/B (105 none posts, the
false-positive set). A and B share ids; a rewrite that kept problems after every retry keeps them in ``flags``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from textclean import language

N_NONE_IN_BALANCED = {"disproof": 8, "wikinews": 7}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _post_row(r: dict) -> dict:
    return {
        "id": r["id"],
        "kind": r["kind"],
        "input": r["input"],
        "gold": r["gold"],
        "gold_all": r["gold_all"],
        "lang": r["style"]["lang"],
        "source": r["task"],
        "persona": r["style"]["persona"],
        "model": r["model"],
        "flags": r["flags"],
    }


def lead_sentences(text: str, limit: int = 600) -> str:
    """Title-less lead: whole sentences up to about `limit` characters."""
    out = ""
    for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip()):
        if out and len(out) + len(sentence) > limit:
            break
        out = f"{out} {sentence}".strip()
    return out


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(a.data / "cases_v2.parquet")
    ev = cases[cases.split_v2 == "eval"].sort_values(["label", "case_id"])
    assert Counter(ev.label) == {k: 15 for k in set(ev.label)} and len(ev) == 315

    wiki = [w for w in read(a.data / "wikinews_articles.jsonl") if w["split"] == "eval"]
    wiki_ids = {f"wn-{w['wiki']}-{w['pageid']}": w for w in wiki}
    summaries = [
        {
            "id": f"nar-{r.case_id}",
            "kind": "narrative",
            "input": r.input,
            "gold": r.label,
            "gold_all": list(r.valid_set),
            "lang": language(r.input),
            "source": "summary",
            "flags": [],
        }
        for r in ev.itertuples()
    ]

    none_sets, balanced_none_ids = {}, None
    for side in ("A", "B"):
        dis = [_post_row(r) for r in read(a.data / f"eval_none_disproof_{side}.jsonl")]
        news = [_post_row(r) for r in read(a.data / f"eval_none_wikinews_{side}.jsonl")]
        dis, news = sorted(dis, key=lambda r: _key(r["id"]))[:60], sorted(news, key=lambda r: _key(r["id"]))[:45]
        none_sets[side] = dis + news
        ids = [r["id"] for r in dis[: N_NONE_IN_BALANCED["disproof"]]] + [
            r["id"] for r in news[: N_NONE_IN_BALANCED["wikinews"]]
        ]
        assert balanced_none_ids in (None, ids), "rewriters A and B must cover the same none ids"
        balanced_none_ids = ids

    # Summary-register none items: leads of eval Wikinews articles not used as balanced none posts.
    leads = [w for wid, w in sorted(wiki_ids.items(), key=lambda kv: _key(kv[0])) if wid not in balanced_none_ids]
    for w in leads[:15]:
        text = f"{w['title']}. {lead_sentences(w['text'])}"
        summaries.append(
            {
                "id": f"wnlead-{w['wiki']}-{w['pageid']}",
                "kind": "none",
                "input": text,
                "gold": "none",
                "gold_all": ["none"],
                "lang": language(text),
                "source": "wikinews_lead",
                "flags": [],
            }
        )
    write(a.out / "eval_summaries.jsonl", summaries)

    summary = {"eval_summaries": dict(Counter(r["gold"] for r in summaries))}
    for side in ("A", "B"):
        posts = {r["id"]: _post_row(r) for r in read(a.data / f"eval_posts_{side}.jsonl")}
        assert set(posts) == {f"post-{c}" for c in ev.case_id}, f"eval_posts_{side} does not cover the eval cases"
        none_by_id = {r["id"]: r for r in none_sets[side]}
        rows = [posts[f"post-{c}"] for c in ev.case_id] + [none_by_id[i] for i in balanced_none_ids]
        write(a.out / f"eval_posts_{side}.jsonl", rows)
        write(a.out / f"eval_none_{side}.jsonl", none_sets[side])
        summary[f"eval_posts_{side}"] = {
            "rows": len(rows),
            "classes": len(Counter(r["gold"] for r in rows)),
            "langs": dict(Counter(r["lang"] for r in rows)),
            "flagged": {r["id"]: r["flags"] for r in rows if r["flags"]},
        }
        summary[f"eval_none_{side}"] = {
            "rows": len(none_sets[side]),
            "sources": dict(Counter(r["source"] for r in none_sets[side])),
            "flagged": {r["id"]: r["flags"] for r in none_sets[side] if r["flags"]},
        }
    (a.out / "eval_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
