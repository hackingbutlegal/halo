"""Cut split_v2 of the labelled cases; a near-duplicate group never straddles a split.

eval: one case per group, --per-family per family and "other"; eval_group: the rest of an eval case's group;
eval_reserve: first-cut eval groups left unused (never trained); real_candidate: train groups reserved for the
real-text check (fetch_real.py holds out the groups it uses); train: everything else.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from taxonomy import KEYS
from textclean import clean_input

REAL_LANGS = {"Russian", "Ukrainian", "English"}


def _input(row) -> str:
    title = re.sub(r"\s+", " ", str(row.title)).strip()
    summary = re.sub(r"\s+", " ", str(row.summary)).strip()
    outlets = list(row.outlet) if row.outlet is not None else []
    return clean_input(f"{title}. {summary}", outlets)[:2500]


def _archived_ids(mirror: Path) -> list[str]:
    """Case ids that carry at least one archive link."""
    m = pd.read_parquet(mirror, columns=["link", "link_archive"])
    m = m[m.link_archive.map(len) > 0]
    return m.link.str.extract(r"/report/([^/]+)/?")[0].dropna().tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, required=True, help="cases_labelled.parquet (build_cases.py)")
    ap.add_argument("--mirror", type=Path, required=True, help="the EUvsDisinfo mirror parquet (archive links)")
    ap.add_argument("--previous-real", type=Path, help="earlier real-text rows whose groups stay out of training")
    ap.add_argument("--per-family", type=int, default=15)
    ap.add_argument("--max-group", type=int, default=5, help="largest train-pool group a short family may borrow")
    ap.add_argument("--real-candidates", type=int, default=900, help="train-pool groups reserved for real-text")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--out", type=Path, required=True, help="cases_v2.parquet; splits_summary.json goes beside it")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    df = pd.read_parquet(a.cases).reset_index(drop=True)
    df["input"] = [_input(r) for r in df.itertuples()]
    group_size = df.group.value_counts()
    eval_side = set(df[df.split.isin(["eval", "eval_group"])].group)

    # Balanced eval: fill the scarcest family first; each group serves one family through one of its cases.
    by_family: dict[str, list[int]] = {k: [] for k in KEYS}
    for g in sorted(eval_side):
        members = df[df.group == g]
        for fam in sorted(set(members.label)):
            by_family[fam].append(g)
    chosen: dict[int, str] = {}
    borrowed: dict[str, int] = {}
    for fam in sorted(KEYS, key=lambda k: (len(by_family[k]), k)):
        pool = [g for g in by_family[fam] if g not in chosen]
        rng.shuffle(pool)
        take = pool[: a.per_family]
        if len(take) < a.per_family:
            train_groups = sorted(set(df[(df.split == "train_pool") & (df.label == fam)].group))
            train_groups = [g for g in train_groups if group_size[g] <= a.max_group and g not in chosen]
            rng.shuffle(train_groups)
            extra = train_groups[: a.per_family - len(take)]
            borrowed[fam] = len(extra)
            take += extra
        for g in take:
            chosen[g] = fam
    assert Counter(chosen.values()) == {k: a.per_family for k in KEYS}, Counter(chosen.values())

    df["split_v2"] = "train"
    df.loc[df.group.isin(eval_side), "split_v2"] = "eval_reserve"
    df.loc[df.group.isin(set(chosen)), "split_v2"] = "eval_group"
    for g, fam in chosen.items():
        idx = sorted(df.index[(df.group == g) & (df.label == fam)])
        prefer = [i for i in idx if df.at[i, "split"] == "eval"]  # keep the probe's eval case where it still fits
        df.at[(prefer or [rng.choice(idx)])[0], "split_v2"] = "eval"

    previous_real = set()
    if a.previous_real and a.previous_real.exists():
        ids = {json.loads(line)["case_id"] for line in a.previous_real.open()}
        previous_real = set(df[df.case_id.isin(ids)].group)
    train = df[df.split_v2 == "train"]
    langs = train.article_language.map(lambda x: set(x) if x is not None else set())
    has_archive = train.case_id.isin(set(_archived_ids(a.mirror)))
    candidates = train[langs.map(lambda s: bool(s & REAL_LANGS)) & has_archive]
    # Ukrainian first, then Russian, then English, groups shuffled within a tier.
    tiers = candidates.article_language.map(lambda x: 0 if "Ukrainian" in x else 1 if "Russian" in x else 2)
    order = candidates.assign(tier=tiers, r=[rng.random() for _ in range(len(candidates))]).sort_values(["tier", "r"])
    reserve = list(dict.fromkeys(list(previous_real & set(train.group)) + list(order.group)))[: a.real_candidates]
    df.loc[df.group.isin(set(reserve)) & (df.split_v2 == "train"), "split_v2"] = "real_candidate"

    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out)
    summary = {
        "cases": len(df),
        "split_v2": dict(Counter(df.split_v2)),
        "eval_per_family": dict(Counter(df[df.split_v2 == "eval"].label)),
        "eval_kept_from_probe_eval": int(((df.split_v2 == "eval") & (df.split == "eval")).sum()),
        "borrowed_train_groups": borrowed,
        "eval_side_groups_unused": int(df[df.split_v2 == "eval_reserve"].group.nunique()),
        "real_candidate_groups": len(reserve),
        "previous_real_groups": len(previous_real),
        "train_groups": int(df[df.split_v2 == "train"].group.nunique()),
    }
    (a.out.parent / "splits_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
