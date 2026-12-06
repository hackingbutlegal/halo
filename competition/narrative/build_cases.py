"""Label the EUvsDisinfo mirror's cases, group near-duplicates and make the first eval/train cut by group.

Groups: union-find over TF-IDF cosine >= 0.5 among each case's 10 nearest neighbours (title + summary). Labels come
from labeller.label. split: "eval" (one case per group, at most 15 per class, 300 in all), "eval_group" (the rest of
an eval case's group) or "train_pool"; splits.py turns it into the final split_v2.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from labeller import label
from taxonomy import KEYS

COLUMNS = [
    "case_id",
    "link",
    "title",
    "summary",
    "response",
    "tags",
    "label",
    "valid_set",
    "outlet",
    "article_language",
    "publication_date",
    "group",
    "split",
    "input",
]


def _clean(text) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def near_duplicate_groups(texts: pd.Series, neighbours: int = 10, min_cosine: float = 0.5) -> list[int]:
    matrix = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    dist, idx = NearestNeighbors(n_neighbors=neighbours, metric="cosine").fit(matrix).kneighbors(matrix)
    parent = list(range(len(texts)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(texts)):
        for d, j in zip(dist[i], idx[i], strict=True):
            if j != i and 1 - d >= min_cosine:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(texts))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mirror", type=Path, required=True, help="the mirror's data/train-00000-of-00001.parquet")
    ap.add_argument("--out", type=Path, required=True, help="cases_labelled.parquet")
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--per-class", type=int, default=15)
    ap.add_argument("--max-group", type=int, default=30, help="largest group an eval case may come from")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    df = pd.read_parquet(a.mirror)
    df["tags"] = df.tags.map(list)
    df["outlet"] = df.outlet.map(lambda x: sorted(set(x)))
    df["article_language"] = df.article_language.map(lambda x: sorted({s.capitalize() for s in x if s}))
    df["case_id"] = df.link.str.extract(r"/report/([^/]+)/?")[0]
    df = df.dropna(subset=["case_id"]).drop_duplicates("case_id").reset_index(drop=True)
    df["input"] = (df.title.map(_clean) + ". " + df.summary.map(_clean)).str.slice(0, 2500)
    df = df[df.summary.str.len() >= 60].reset_index(drop=True)
    labels = [label(r) for r in df[["title", "summary", "response", "tags"]].to_dict("records")]
    df["label"] = [x["primary"] for x in labels]
    df["valid_set"] = [x["valid_set"] for x in labels]
    df["group"] = near_duplicate_groups(df.input)
    sizes = df.group.value_counts()

    order = list(df.index)
    rng.shuffle(order)
    per_class, eval_idx, used_groups = Counter(), [], set()
    for i in order:
        r = df.loc[i]
        if r.group in used_groups or per_class[r.label] >= a.per_class or sizes[r.group] > a.max_group:
            continue
        eval_idx.append(i)
        used_groups.add(r.group)
        per_class[r.label] += 1
        if len(eval_idx) == a.n_eval:
            break
    if len(eval_idx) < a.n_eval:
        raise SystemExit(f"only {len(eval_idx)} eval cases fit {a.per_class} per class over {len(KEYS)} classes")
    df["split"] = np.where(df.group.isin(used_groups), "eval_group", "train_pool")
    df.loc[eval_idx, "split"] = "eval"

    a.out.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_parquet(a.out)
    print(
        json.dumps(
            {
                "cases": len(df),
                "groups": len(sizes),
                "largest_group": int(sizes.max()),
                "split": dict(Counter(df.split)),
                "labels": dict(Counter(df.label).most_common()),
                "other_share": round(float((df.label == "other").mean()), 4),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
