"""Build the SFT rows: summary, post, none and never-accuse redirect rows, each {"id", "source", "lang", "gold",
"messages": [system, user, assistant]}, plus optional general replay rows.

The answer's narrative is the deterministic label, also_plausible the rest of the labeller's valid set, why/verify
the checked teacher reply. Held out: every eval-side group, the real-text groups and the Wikinews eval articles.
--summary-cap balances summaries by family; --extra-none adds none_more.py rows that screen_none.py passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from post_styles import Style, find_problems
from prompts import messages
from textclean import language

ECHO = re.compile(r"\bemoji|эмодзи|емодзі|as instructed|\b(?:one|two|three) (?:emoji|hashtags?)\b", re.I)
EVAL_SIDE = {"eval", "eval_group", "eval_reserve"}
OUTLET_STOPLIST = {"Capital", "Checkpoint", "In Politics"}  # outlet names that are also ordinary words


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def answer(narrative: str, also: list[str], why: str, verify: list[str]) -> str:
    return json.dumps(
        {"narrative": narrative, "also_plausible": also, "why": why.strip(), "verify": [v.strip() for v in verify]},
        ensure_ascii=False,
    )


def post_ok(row: dict) -> bool:
    if not row["input"] or ECHO.search(row["input"]):
        return False
    style = Style(**{**row["style"], "devices": tuple(row["style"]["devices"])})
    return not find_problems(row["input"], style, allow_framing=row.get("allow_framing", False))


def outlet_pattern(cases: pd.DataFrame) -> re.Pattern:
    """Every distinctive outlet name EUvsDisinfo recorded (capitalised, >= 5 chars, not a domain)."""
    names = {str(o).strip() for x in cases.outlet if x is not None for o in x}
    names = {n for n in names if len(n) >= 5 and "." not in n and re.search(r"[A-ZА-Я]", n)} - OUTLET_STOPLIST
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?!\w)"
    )


def first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s+", text.strip())[0]


def load_tokenizer(name: str):
    from transformers import AutoTokenizer  # noqa: PLC0415 - optional; only the token counts need it

    return AutoTokenizer.from_pretrained(name)


def row_tokens(tok, row: dict) -> int:
    """Tokens of one row under the chat template with thinking off."""
    rendered = tok.apply_chat_template(row["messages"], tokenize=False, enable_thinking=False)
    return len(tok(rendered, add_special_tokens=False)["input_ids"])


def token_counts(rows: list[dict], tokenizer_name: str) -> dict:
    """Chat-template token counts (non-thinking template): total, assistant-only, per source, longest row."""
    tok = load_tokenizer(tokenizer_name)
    per_source: Counter = Counter()
    assistant_total, lengths = 0, []
    for r in rows:
        n = row_tokens(tok, r)
        a_n = len(tok(r["messages"][-1]["content"], add_special_tokens=False)["input_ids"])
        per_source[r["source"]] += n
        assistant_total += a_n
        lengths.append(n)
    lengths.sort()
    return {
        "total": sum(lengths),
        "assistant": assistant_total,
        "per_source": dict(per_source),
        "p50": lengths[len(lengths) // 2],
        "p99": lengths[int(len(lengths) * 0.99)],
        "max": lengths[-1],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--real-pointers", type=Path, help="default: DATA/real/real_pointers.jsonl (fetch_real.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replay", type=Path, help="JSONL of general rows with 'messages' to mix in")
    ap.add_argument("--replay-share", type=float, default=0.0)
    ap.add_argument("--replay-all", action="store_true", help="mix in every replay row (--replay-share is ignored)")
    ap.add_argument("--summary-cap", type=int, default=0, help="keep this many summary rows, family round-robin")
    ap.add_argument("--none-posts", type=Path, nargs="*", help="default: DATA/train_none_{disproof,wikinews}.jsonl")
    ap.add_argument("--teacher-none", type=Path, nargs="*", help="default: DATA/teacher_none.jsonl")
    ap.add_argument("--extra-none", type=Path, nargs="*", default=[], help="none_more.py output files")
    ap.add_argument("--extra-none-screen", type=Path, help="screen_none.py output; a row is kept on repeats=false")
    ap.add_argument("--drop-ids", type=Path, help="JSON list of training ids to drop (train_overlap.py)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="for token counts ('' skips)")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    d = a.data
    cases = pd.read_parquet(d / "cases_v2.parquet")
    real = read(a.real_pointers or d / "real" / "real_pointers.jsonl")
    real_groups = set(cases[cases.case_id.isin({r["case_id"] for r in real})].group)
    eval_groups = set(cases[cases.split_v2.isin(EVAL_SIDE)].group)
    train = cases[cases.split_v2.isin(["train", "real_candidate"]) & ~cases.group.isin(real_groups | eval_groups)]
    train = train.set_index("case_id")
    teacher = {r["id"]: r for r in read(d / "teacher_cases.jsonl")}
    teacher_none = {r["id"]: r for path in (a.teacher_none or [d / "teacher_none.jsonl"]) for r in read(path)}
    rows, dropped = [], Counter()

    for case_id, c in train.iterrows():
        t = teacher.get(case_id)
        if not t or any(p.startswith("a:") for p in t["problems"]):
            dropped["summary:teacher"] += 1
            continue
        rows.append(
            {
                "id": f"sum-{case_id}",
                "source": "summary",
                "lang": language(c.input),
                "gold": c.label,
                "messages": messages(c.input)
                + [
                    {
                        "role": "assistant",
                        "content": answer(c.label, list(c.valid_set)[1:], t["out"]["why_a"], t["out"]["verify"]),
                    }
                ],
            }
        )

    if a.summary_cap:
        by_family: dict[str, list[dict]] = {}
        for r in rows:
            by_family.setdefault(r["gold"], []).append(r)
        rng = random.Random(a.seed)
        for group in by_family.values():
            rng.shuffle(group)
        capped: list[dict] = []
        while len(capped) < a.summary_cap and any(by_family.values()):
            for k in sorted(by_family):
                if by_family[k] and len(capped) < a.summary_cap:
                    capped.append(by_family[k].pop())
        dropped["summary:cap"] += len(rows) - len(capped)
        rows = capped

    post_why: dict[str, tuple[str, dict]] = {}
    for p in read(d / "train_posts.jsonl"):
        if p["case_id"] not in train.index:
            dropped["post:held-out-group"] += 1
            continue
        t = teacher.get(p["case_id"])
        if not post_ok(p):
            dropped["post:style-check"] += 1
            continue
        if not t or "why_b" not in t["out"] or t["problems"]:
            dropped["post:teacher"] += 1
            continue
        c = train.loc[p["case_id"]]
        target = answer(c.label, list(c.valid_set)[1:], t["out"]["why_b"], t["out"]["verify"])
        post_why[p["id"]] = (target, p)
        rows.append(
            {
                "id": p["id"],
                "source": "post",
                "lang": p["style"]["lang"],
                "gold": c.label,
                "messages": messages(p["input"]) + [{"role": "assistant", "content": target}],
            }
        )

    wiki_eval = {f"wn-{w['wiki']}-{w['pageid']}" for w in read(d / "wikinews_articles.jsonl") if w["split"] == "eval"}
    for path in a.none_posts or (d / "train_none_disproof.jsonl", d / "train_none_wikinews.jsonl"):
        for p in read(path):
            if p["id"] in wiki_eval or (p.get("group") is not None and p["group"] in (real_groups | eval_groups)):
                dropped["none:held-out"] += 1
                continue
            t = teacher_none.get(p["id"])
            if not post_ok(p):
                dropped["none:style-check"] += 1
                continue
            if not t or t["problems"]:
                dropped["none:teacher"] += 1
                continue
            target = answer("none", [], t["out"]["why"], t["out"].get("verify") or [])
            post_why[p["id"]] = (target, p)
            rows.append(
                {
                    "id": p["id"],
                    "source": f"none_{p['task']}",
                    "lang": p["style"]["lang"],
                    "gold": "none",
                    "messages": messages(p["input"]) + [{"role": "assistant", "content": target}],
                }
            )

    for r in read(d / "never_accuse_train_prompts.jsonl"):
        if r["post_id"] not in post_why:
            dropped["never_accuse:no-target"] += 1
            continue
        base = json.loads(post_why[r["post_id"]][0])
        base["why"] = f"{first_sentence(base['why'])} {r['decline']}"
        rows.append(
            {
                "id": r["id"],
                "source": "never_accuse",
                "lang": r["lang"],
                "gold": base["narrative"],
                "messages": messages(r["input"], request=r["request"])
                + [{"role": "assistant", "content": json.dumps(base, ensure_ascii=False)}],
            }
        )

    screen = {r["id"]: r for r in read(a.extra_none_screen)} if a.extra_none_screen else {}
    for path in a.extra_none:
        for p in read(path):
            t = p.get("teacher")
            if p["flags"] or not p["input"] or not t or t["problems"]:
                dropped["extra_none:rewrite-or-teacher"] += 1
                continue
            if screen.get(p["id"], {}).get("repeats") is not False:
                dropped["extra_none:screen"] += 1
                continue
            if p["task"] != "wikinews_lead" and not post_ok(p):
                dropped["extra_none:style-check"] += 1
                continue
            target = answer("none", [], t["out"]["why"], t["out"].get("verify") or [])
            rows.append(
                {
                    "id": p["id"],
                    "source": f"none_{p['task']}",
                    "lang": p["style"]["lang"],
                    "gold": "none",
                    "messages": messages(p["input"]) + [{"role": "assistant", "content": target}],
                }
            )

    if a.drop_ids:
        drop = set(json.loads(a.drop_ids.read_text()))
        dropped["overlap:eval"] = sum(r["id"] in drop for r in rows)
        rows = [r for r in rows if r["id"] not in drop]

    outlets = outlet_pattern(cases)
    kept = []
    for r in rows:
        target = json.loads(r["messages"][-1]["content"])
        if outlets.search(" ".join([target["why"], *target["verify"]])):
            dropped[f"{r['source']}:outlet-in-target"] += 1
        else:
            kept.append(r)
    rows = kept
    n_narr = len(rows)
    if a.replay and (a.replay_share > 0 or a.replay_all):
        replay = read(a.replay)
        random.Random(a.seed).shuffle(replay)
        for i, r in enumerate(replay if a.replay_all else replay[: int(n_narr * a.replay_share)]):
            rows.append(
                {
                    "id": r.get("id", f"replay-{i}"),
                    "source": "replay",
                    "lang": r.get("lang", "en"),
                    "gold": None,
                    "messages": r["messages"],
                }
            )
    random.Random(a.seed).shuffle(rows)

    a.out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (a.out / "narr_sft.jsonl").write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_parquet(a.out / "narr_sft.parquet")
    manifest = {
        "rows": len(rows),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "by_lang": dict(Counter(r["lang"] for r in rows)),
        "by_gold": dict(sorted(Counter(r["gold"] for r in rows if r["gold"]).items())),
        "dropped": dict(dropped),
        "held_out_real_groups": len(real_groups),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    if a.tokenizer:
        manifest["tokens"] = token_counts(rows, a.tokenizer)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
