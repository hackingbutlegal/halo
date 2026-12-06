"""News-register narrative rows: training cases rewritten as news-article text that reports the claim as fact.

They balance the news-register `none` rows. Cases come from build_sft.py's training pool, groups without a train post
first, one case per group, family round-robin. Each case gets a deterministic news style, the train rewriter and the
post checks; an accepted text gets a teacher target (TEXT B) and screen_none.py's screen, and build_retrainC.py keeps
it only when the screen says it repeats a narrative. Resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import rewrite
import screen_none
import teacher
from build_sft import EVAL_SIDE, read
from openrouter import SpendGuard, chat
from post_styles import LANGUAGES, Style, assign_style
from textclean import clean_input

SALT = "news-v1"
FORMATS = {
    "lead": "a headline and the lead paragraph of a news article, written as one block: the headline as one "
    "sentence ending with a full stop, then the lead paragraph right after it on the same line",
    "report": "an excerpt of a news report: two to four short paragraphs, the main fact first, then context",
}
VOICES = (
    "a state news agency's wire report",
    "the website of a national TV channel",
    "a regional online news site",
    "the politics section of a daily newspaper",
    "the international-affairs desk of a news portal",
    "a business and economy news site",
)
REGISTERS = (
    "neutral, factual news-agency register",
    "formal newspaper register",
    "brisk TV-news website register",
    "measured analytical news register",
)
OPENINGS = (
    "open with the main fact",
    "open with an official's statement in reported speech",
    "open with a time reference (on Monday, this week, earlier today)",
    "open with the consequence or the number that matters most",
)


def news_style(key: str) -> tuple[Style, str, str]:
    """(Style for find_problems, format name, voice) drawn deterministically from the case key."""
    d = hashlib.sha256(f"{SALT}:{key}".encode()).digest()
    lang = assign_style(key, SALT, eval_side=False).lang
    fmt = "lead" if d[0] % 2 == 0 else "report"
    length = ("medium" if d[1] % 2 == 0 else "long") if fmt == "lead" else "long"
    style = Style(
        lang=lang,
        persona="news_outlet",
        length=length,
        register=REGISTERS[d[2] % len(REGISTERS)],
        opening=OPENINGS[d[3] % len(OPENINGS)],
        emoji="none",
        share_call=False,
        devices=(),
    )
    return style, fmt, VOICES[d[4] % len(VOICES)]


def news_prompt(row: dict, style: Style) -> str:
    language = next(name for code, name, _ in LANGUAGES if code == style.lang)
    length = {"medium": "300-700 characters", "long": "700-1400 characters"}[style.length]
    return (
        f"A claim that circulated online:\nTITLE: {row['title']}\nSUMMARY: {row['text']}\n\n"
        f"Write {FORMATS[row['format']]}, as published by {row['voice']} that presents this claim as established "
        f"fact.\n- Language: {language} only (names may keep their usual spelling).\n- Register: {style.register}."
        f"\n- Length: {length}.\n- Opening: {style.opening}.\n"
        "Content rules:\n- Report the claim in the outlet's own news voice as fact. You may support it with "
        "statements by the officials, experts or witnesses the summary names, or by unnamed officials or "
        "experts, who assert it.\n- Keep the key names, places, numbers and accusations.\n- Never say or hint "
        "that it is false, disputed, alleged or unverified; no rebuttal, no opposing view.\n- Do not describe it "
        "from outside as a claim or rumour ('a claim circulated', 'users say', 'the article says'); do not use "
        "the words disinformation, propaganda or narrative.\n- No emoji, hashtags, links, outlet or agency "
        "names, bylines, datelines or calls to share.\n- Use your own wording, not the summary's sentences.\n"
        "Output only the article text."
    )


rewrite.PROMPTS["news"] = news_prompt


def training_cases(cases_path: Path, real_pointers: Path, posts_path: Path) -> pd.DataFrame:
    """build_sft.py's training pool, with has_post marking groups that already have a train post."""
    cases = pd.read_parquet(cases_path)
    real_groups = set(cases[cases.case_id.isin({r["case_id"] for r in read(real_pointers)})].group)
    eval_groups = set(cases[cases.split_v2.isin(EVAL_SIDE)].group)
    pool = cases[cases.split_v2.isin(["train", "real_candidate"]) & ~cases.group.isin(real_groups | eval_groups)]
    post_groups = {r["group"] for r in read(posts_path)}
    return pool.assign(has_post=pool.group.isin(post_groups))


def select(pool: pd.DataFrame, n: int, seed: int) -> list:
    pool = pool.sample(frac=1, random_state=seed).sort_values("has_post", kind="stable").drop_duplicates("group")
    by_label = {k: list(g.index) for k, g in pool.groupby("label")}
    picked: list = []
    while len(picked) < n and any(by_label.values()):
        for k in sorted(by_label):
            if by_label[k] and len(picked) < n:
                picked.append(by_label[k].pop(0))
    return [pool.loc[i] for i in picked]


def rewrite_case(c, model: str, guard: SpendGuard) -> dict | None:
    outlets = [str(o) for o in (c.outlet if c.outlet is not None else [])]
    style, fmt, voice = news_style(c.case_id)
    item = {
        "id": f"news-{c.case_id}",
        "key": c.case_id,
        "case_id": c.case_id,
        "gold": c.label,
        "gold_all": list(c.valid_set),
        "family": c.label,
        "group": int(c.group),
        "split_v2": c.split_v2,
        "title": clean_input(re.sub(r"\s+", " ", str(c.title)), outlets),
        "text": clean_input(re.sub(r"\s+", " ", str(c.summary)), outlets)[:2000],
        "format": fmt,
        "voice": voice,
    }
    note, text, problems, cost, attempt = "", "", ["empty"], 0.0, 0
    for attempt in range(1, 4):
        if guard.exhausted:
            return None
        reply, spent = chat(
            model,
            [
                {"role": "system", "content": rewrite.SYSTEM},
                {"role": "user", "content": news_prompt(item, style) + note},
            ],
            guard,
            temperature=min(0.85 + 0.05 * (attempt - 1), 1.0),
            seed=attempt,
            max_tokens=3000,
            reasoning=rewrite.REASONING.get(model),
        )
        cost += spent
        text = rewrite.strip_quotes(reply)
        problems = rewrite.find_problems(text, style) if text else ["empty"]
        if not problems:
            break
        note = f"\n(Your previous attempt was rejected for: {', '.join(problems)}. Fix that.)"
    keep = {
        k: item[k] for k in ("id", "case_id", "gold", "gold_all", "family", "group", "split_v2", "format", "voice")
    }
    return keep | {
        "kind": "narrative",
        "task": "news",
        "input": text,
        "style": style.as_dict(),
        "allow_framing": False,
        "model": model,
        "attempts": attempt,
        "flags": problems,
        "cost": round(cost, 7),
        "outlets": outlets,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="holds cases_v2.parquet and train_posts.jsonl")
    ap.add_argument("--real-pointers", type=Path, help="default: DATA/real/real_pointers.jsonl (fetch_real.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1800)
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--teacher-model", default=teacher.DEFAULT_MODEL)
    ap.add_argument("--screen-model", default="openai/gpt-oss-120b")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N selected cases")
    a = ap.parse_args()
    real_pointers = a.real_pointers or a.data / "real" / "real_pointers.jsonl"
    pool = training_cases(a.data / "cases_v2.parquet", real_pointers, a.data / "train_posts.jsonl")
    picked = select(pool, a.n, a.seed)
    if a.limit:
        picked = picked[: a.limit]
    done, spent = set(), 0.0
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            done.add(row["id"])
            spent += row.get("cost") or 0.0
    todo = [c for c in picked if f"news-{c.case_id}" not in done]
    print(
        f"{len(picked)} cases ({sum(not c.has_post for c in picked)} from groups without a post), {len(todo)} to "
        f"do, ${spent:.4f} spent before",
        flush=True,
    )
    guard, lock = SpendGuard(a.max_usd, spent), threading.Lock()

    def work(c) -> None:
        row = rewrite_case(c, a.model, guard)
        if row is None:
            return
        if not row["flags"] and row["input"]:
            disproof = clean_input(re.sub(r"\s+", " ", str(c.response)), row["outlets"])[:1200]
            job = {
                "id": row["id"],
                "kind": "case",
                "summary": c.input,
                "post": row["input"],
                "gold": c.label,
                "disproof": disproof,
                "outlets": row["outlets"],
            }
            t = teacher.run_job(job, a.teacher_model, guard, 3)
            if t is None:
                return
            row["cost"] = round(row["cost"] + t["cost"], 7)
            row["teacher"] = {"out": t["out"], "problems": t["problems"], "model": t["model"]}
            if not any(p.startswith("b:") for p in t["problems"]):
                verdict, cost = screen_none.judge(row["input"], a.screen_model, guard)
                row["cost"] = round(row["cost"] + cost, 7)
                row["screen"] = verdict | {"model": a.screen_model}
        with lock, a.out.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        for count, _ in enumerate(ex.map(work, todo), 1):
            if count % 200 == 0:
                print(f"{count}/{len(todo)} ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
