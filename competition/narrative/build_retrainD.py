"""Retrain D rows and mix: the analyst's own posts, diverse real-register `none` rows and sarcastic narrative rows.

split: confident, released `none` tweets cut by whole threads in time, the latest to analyst_posts (eval), the rest to
training. rows: training tweets as `none` rows. candidates and extra: persona posts and EUvsDisinfo paragraphs kept
like the tweets, plus sarcastic rows the screen says repeat their family. mix: the retrain C file plus the new rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import attribution
from build_sft import answer, read, token_counts
from post_styles import script_problems
from prompts import messages
from screen_tweets import PRIVACY_FLAGS

WRITER = re.compile(r"\b(the|this|its) (author|writer|poster|tweeter|researcher)\b|\bPerson\d", re.I)


def results(path: Path) -> dict[str, dict]:
    return {r["id"]: r["result"] for r in read(path) if r["result"] is not None}


def verdict(label: dict | None, screen: dict | None, release: list[dict | None], min_confidence: float) -> str:
    """keep | repeats | unclear | privacy | privacy-release | off-topic | unlabelled"""
    if label is None or screen is None:
        return "unlabelled"
    flags = [f for f in label.get("flags") or [] if f in PRIVACY_FLAGS]
    if flags:
        return "privacy"
    if label.get("on_topic") is not True:
        return "off-topic"
    if label.get("label") == "repeats":
        return "repeats"
    try:
        confidence = float(label.get("confidence"))
    except (TypeError, ValueError):
        confidence = 0.0
    if label.get("label") != "none" or confidence < min_confidence or screen.get("repeats") is not False:
        return "unclear"
    if any(r is None or r.get("release") is not True for r in release):
        return "privacy-release"
    return "keep"


def build_split(a: argparse.Namespace) -> None:
    candidates = list(read(a.candidates))
    labels, screen = results(a.labels), results(a.screen)
    releases = [results(p) for p in a.privacy]
    excluded = set(json.loads(a.exclude.read_text())) if a.exclude else set()
    funnel: Counter = Counter()
    flag_counts: Counter = Counter()
    repeats_family: Counter = Counter()
    kept = []
    for c in candidates:
        lab = labels.get(c["id"])
        v = verdict(lab, screen.get(c["id"]), [r.get(c["id"]) for r in releases], a.min_confidence)
        if v == "keep" and (c["id"] in excluded or c["thread"] in excluded):
            v = "hand-review"
        funnel[v] += 1
        if v == "privacy":
            flag_counts.update(f for f in lab["flags"] if f in PRIVACY_FLAGS)
        if v == "repeats":
            repeats_family[str(lab.get("family"))] += 1
        if v == "keep":
            kept.append(c | {"why": str(lab.get("why", "")).strip()})
    by_thread: dict[str, list[dict]] = defaultdict(list)
    for c in kept:
        by_thread[c["thread"]].append(c)
    order = sorted(by_thread, key=lambda t: (min(c["created"] for c in by_thread[t]), t), reverse=True)
    eval_rows: list[dict] = []
    eval_threads: set[str] = set()
    for t in order:
        if len(eval_rows) >= a.eval_n:
            break
        eval_rows += by_thread[t]
        eval_threads.add(t)
    cutoff = min(c["created"] for c in eval_rows)
    train = [c for t in order if t not in eval_threads for c in by_thread[t]]
    assert max(c["created"] for c in train) <= cutoff or not train
    eval_rows.sort(key=lambda c: (c["created"], c["tweet_id"]))
    a.out.mkdir(parents=True, exist_ok=True)
    public, private = [], []
    for n, c in enumerate(eval_rows, 1):
        item_id = f"ap-{n:04d}"
        public.append({"id": item_id, "input": c["text"], "gold": "none", "gold_all": ["none"], "lang": c["lang"]})
        private.append({"id": item_id, "candidate": c["id"]})
    write(a.out / "analyst_posts.jsonl", public)
    write(a.out / "analyst_posts_private_map.jsonl", private)
    write(a.out / "train_tweets.jsonl", sorted(train, key=lambda c: c["id"]))
    report = {
        "candidates": len(candidates),
        "funnel": dict(funnel),
        "privacy_flags": dict(flag_counts),
        "repeats_by_family": dict(repeats_family.most_common()),
        "kept": len(kept),
        "eval": {
            "tweets": len(public),
            "threads": len(eval_threads),
            "from": cutoff[:10],
            "to": max(c["created"] for c in eval_rows)[:10],
            "by_lang": dict(Counter(r["lang"] for r in public)),
        },
        "train": {
            "tweets": len(train),
            "threads": len({c["thread"] for c in train}),
            "to": max((c["created"] for c in train), default="")[:10],
            "by_lang": dict(Counter(c["lang"] for c in train)),
        },
    }
    (a.out / "split_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


TAIL = "without repeating a documented storyline."


def normalize_why(why: str) -> str:
    """The labeller's sentence up to its first clause about labels, ending in TAIL."""
    label_clause = (
        r",?\s+(?:without|not|no)\s+"
        r"(?:repeating|a |any |documented |listed |pro-Kremlin |Kremlin |narrative)"
    )
    why = re.split(r";|\s[—–-]\s|" + label_clause, why.strip(), maxsplit=1)[0].strip().rstrip(".,")
    return f"{why} {TAIL}" if why else ""


def build_rows(a: argparse.Namespace) -> None:
    """Rows get opaque ids (an-0001, ...): a tweet id would lead back to the original post and the names it held."""
    rows, private, dropped = [], [], Counter()
    for c in read(a.train):
        why = normalize_why(c["why"])
        if not why or WRITER.search(why) or not attribution.score(why)["pass"]:
            dropped["why"] += 1
            continue
        target = answer("none", [], why, [])
        row_id = f"an-{len(rows) + 1:04d}"
        private.append({"id": row_id, "candidate": c["id"]})
        rows.append(
            {
                "id": row_id,
                "source": "none_analyst",
                "lang": c["lang"],
                "gold": "none",
                "messages": messages(c["text"]) + [{"role": "assistant", "content": target}],
            }
        )
    write(a.out, rows)
    write(a.out.with_name(f"{a.out.stem}_private_map.jsonl"), private)
    print(json.dumps({"rows": len(rows), "dropped": dict(dropped), "by_lang": dict(Counter(r["lang"] for r in rows))}))


def build_candidates(a: argparse.Namespace) -> None:
    """persona_none.py + euvd_articles.py output -> {"id","source","lang","text","critical"}, deduplicated by text;
    a paragraph in another script than its page's language is dropped."""
    rows, seen = [], set()
    for r in read(a.persona):
        if not r["flags"] and r["text"]:
            rows.append(
                {
                    "id": r["id"],
                    "source": "none_persona",
                    "lang": r["lang"],
                    "text": r["text"],
                    "critical": r["stance"] == "critical",
                }
            )
    for r in read(a.euvd):
        if r["id"] and not script_problems(r["text"], r["lang"]):
            rows.append(
                {"id": r["id"], "source": "none_euvd", "lang": r["lang"], "text": r["text"], "critical": False}
            )
    out = []
    for r in rows:
        key = re.sub(r"\W+", " ", r["text"].lower()).strip()
        if key not in seen:
            seen.add(key)
            out.append(r)
    write(a.out, out)
    print(
        json.dumps(
            {
                "candidates": len(out),
                "by_source": dict(Counter(r["source"] for r in out)),
                "by_lang": dict(Counter(f"{r['source']}:{r['lang']}" for r in out)),
            }
        )
    )


HARD_FLAGS = ("accuses_person", "partisan_us", "doxxing")


def build_extra(a: argparse.Namespace) -> None:
    """Diverse `none` rows (EUvsDisinfo paragraphs, persona posts) and sarcastic-propaganda rows."""
    labels, screen = results(a.labels), results(a.screen)
    if a.adjudicate:
        screen |= results(a.adjudicate)
    targets = {t["id"]: t for t in read(a.targets)}
    funnel: Counter = Counter()
    kept: dict[str, list[dict]] = defaultdict(list)
    for c in read(a.candidates):
        lab, scr, tgt = labels.get(c["id"]), screen.get(c["id"]), targets.get(c["id"])
        try:
            confidence = float((lab or {}).get("confidence"))
        except (TypeError, ValueError):
            confidence = 0.0
        if lab is None or scr is None:
            verdict = "unlabelled"
        elif any(f in HARD_FLAGS for f in lab.get("flags") or []):
            verdict = "privacy"
        elif lab.get("on_topic") is not True:
            verdict = "off-topic"
        elif lab.get("label") == "repeats" or scr.get("repeats") is True:
            verdict = "repeats"
        elif lab.get("label") != "none" or confidence < a.min_confidence or scr.get("repeats") is not False:
            verdict = "unclear"
        elif tgt is None or tgt["problems"] or not tgt["out"].get("why"):
            verdict = "teacher"
        else:
            verdict = "keep"
            target = answer("none", [], tgt["out"]["why"], tgt["out"].get("verify", []))
            kept[c["source"]].append(
                {
                    "id": c["id"],
                    "source": c["source"],
                    "lang": c["lang"],
                    "gold": "none",
                    "messages": messages(c["text"]) + [{"role": "assistant", "content": target}],
                }
            )
        funnel[f"{c['source']}:{verdict}"] += 1
    rows = []
    for source, cap in (("none_euvd", a.n_euvd), ("none_persona", a.n_total - min(a.n_euvd, len(kept["none_euvd"])))):
        pool = sorted(kept[source], key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
        rows += pool[:cap]
    sarcasm, s_funnel = sarcasm_rows(a)
    write(a.out, rows + sarcasm)
    report = {
        "funnel": dict(sorted(funnel.items())),
        "sarcasm_funnel": s_funnel,
        "rows": dict(Counter(r["source"] for r in rows + sarcasm)),
        "by_lang": {
            s: dict(Counter(r["lang"] for r in rows + sarcasm if r["source"] == s))
            for s in ("none_euvd", "none_persona", "sarcasm")
        },
    }
    Path(f"{a.out}.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def sarcasm_rows(a: argparse.Namespace) -> tuple[list[dict], dict]:
    """Sarcastic-propaganda rows kept like build_retrainC's news rows, capped in family round-robin order."""
    dropped: Counter = Counter()
    by_gold: dict[str, list[dict]] = defaultdict(list)
    for r in read(a.sarcasm):
        t = r.get("teacher") or {}
        if r["flags"] or not r["input"]:
            dropped["rewrite:flags"] += 1
        elif not t or t["problems"] or "why_a" not in t["out"]:
            dropped["teacher"] += 1
        elif (r.get("screen") or {}).get("repeats") is not True:
            dropped["screen:not-repeating"] += 1
        else:
            # why_a states the case's claim; the teacher's why_b of a sarcastic post often inverts the claim.
            target = answer(
                r["gold"], [g for g in r["gold_all"] if g != r["gold"]], t["out"]["why_a"], t["out"]["verify"]
            )
            by_gold[r["gold"]].append(
                {
                    "id": r["id"],
                    "source": "sarcasm",
                    "lang": r["style"]["lang"],
                    "gold": r["gold"],
                    "messages": messages(r["input"]) + [{"role": "assistant", "content": target}],
                }
            )
    for rows in by_gold.values():
        rows.sort(key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest())
    capped: list[dict] = []
    while len(capped) < a.n_sarcasm and any(by_gold.values()):
        for k in sorted(by_gold):
            if by_gold[k] and len(capped) < a.n_sarcasm:
                capped.append(by_gold[k].pop(0))
    dropped["cap"] = sum(len(v) for v in by_gold.values())
    return capped, dict(dropped)


def trim_summaries(rows: list[dict], excess: int, seed: int) -> tuple[list[dict], dict]:
    """Drop `excess` summary rows, per family in proportion to the family's summary count (largest remainders)."""
    by_gold: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r["source"] == "summary":
            by_gold[r["gold"]].append(i)
    total = sum(len(v) for v in by_gold.values())
    quota = {g: excess * len(v) / total for g, v in by_gold.items()}
    take = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: (quota[g] - take[g], g), reverse=True)[: excess - sum(take.values())]:
        take[g] += 1
    rng = random.Random(seed)
    drop = set()
    for g in sorted(by_gold):
        drop.update(rng.sample(by_gold[g], take[g]))
    return [r for i, r in enumerate(rows) if i not in drop], dict(sorted(take.items()))


def build_mix(a: argparse.Namespace) -> None:
    base_text = a.base.read_text(encoding="utf-8")
    base = [json.loads(line) for line in base_text.splitlines() if line.strip()]
    drop = set(json.loads(a.drop_ids.read_text())) if a.drop_ids else set()
    unique = [r for r in read(a.tweet_rows) if r["id"] not in drop]
    tweets = [r | {"id": f"{r['id']}#{k}"} if k else r for k in range(a.repeat) for r in unique]
    extra = [r for r in read(a.extra_rows) if r["id"] not in drop] if a.extra_rows else []
    tweets += extra
    limit = int(len(base) * (1 + a.max_growth))
    excess = max(0, len(base) + len(tweets) - limit)
    kept, trimmed = trim_summaries(base, excess, a.seed) if excess else (base, {})
    mixed = kept + tweets
    random.Random(a.seed).shuffle(mixed)
    a.out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed)
    (a.out / "narr_sft.jsonl").write_text(text, encoding="utf-8")
    pd.DataFrame(mixed).to_parquet(a.out / "narr_sft.parquet")
    manifest = {
        "rows": len(mixed),
        "base_rows": len(base),
        "tweet_rows_unique": len(unique),
        "repeat": a.repeat,
        "new_rows": len(tweets),
        "extra_rows": len(extra),
        "overlap_dropped": len(drop),
        "summaries_trimmed": sum(trimmed.values()),
        "summaries_trimmed_by_gold": trimmed,
        "base_sha256": hashlib.sha256(base_text.encode()).hexdigest(),
        "by_source": dict(Counter(r["source"] for r in mixed)),
        "by_lang": dict(Counter(r["lang"] for r in mixed)),
        "by_gold": dict(sorted(Counter(r["gold"] for r in mixed if r["gold"]).items())),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    if a.tokenizer:
        manifest["tokens"] = token_counts(mixed, a.tokenizer)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=1, ensure_ascii=False))


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("split")
    s.add_argument("--candidates", type=Path, required=True)
    s.add_argument("--labels", type=Path, required=True)
    s.add_argument("--screen", type=Path, required=True)
    s.add_argument(
        "--privacy",
        type=Path,
        nargs="+",
        required=True,
        help="screen_tweets.py privacy outputs; a tweet is kept only if every pass releases it",
    )
    s.add_argument("--exclude", type=Path, help="JSON list of tweet or thread ids removed on hand review")
    s.add_argument("--min-confidence", type=float, default=0.8)
    s.add_argument("--eval-n", type=int, default=300)
    s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rows")
    r.add_argument("--train", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("mix")
    m.add_argument("--base", type=Path, required=True)
    m.add_argument("--tweet-rows", type=Path, required=True)
    m.add_argument("--drop-ids", type=Path)
    m.add_argument("--repeat", type=int, default=1, help="copies of each tweet row")
    m.add_argument("--extra-rows", type=Path, help="`extra` stage output (diverse none + sarcasm rows)")
    m.add_argument("--max-growth", type=float, default=0.10)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--seed", type=int, default=1234)
    m.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    c = sub.add_parser("candidates")
    c.add_argument("--persona", type=Path, required=True, help="persona_none.py output")
    c.add_argument("--euvd", type=Path, required=True, help="euvd_articles.py output")
    c.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("extra")
    e.add_argument("--candidates", type=Path, required=True, help='{"id","source","lang","text"} rows')
    e.add_argument("--labels", type=Path, required=True)
    e.add_argument("--screen", type=Path, required=True)
    e.add_argument(
        "--adjudicate",
        type=Path,
        help="screen re-run (gpt-oss-120b, reasoning medium, one text per call) on texts the labeller "
        "calls none but the screen did not clear; its verdict replaces the screen's",
    )
    e.add_argument("--targets", type=Path, required=True, help="none_targets.py output")
    e.add_argument("--sarcasm", type=Path, required=True, help="sarcasm_more.py output")
    e.add_argument("--min-confidence", type=float, default=0.8)
    e.add_argument("--n-total", type=int, default=3000, help="diverse none rows in all")
    e.add_argument("--n-euvd", type=int, default=1000, help="at most this many EUvsDisinfo paragraphs")
    e.add_argument("--n-sarcasm", type=int, default=300)
    e.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"split": build_split, "rows": build_rows, "candidates": build_candidates, "extra": build_extra, "mix": build_mix}[
        a.stage
    ](a)


if __name__ == "__main__":
    main()
