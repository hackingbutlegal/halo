"""Sarcastic-propaganda rows: training cases rewritten as posts that push the claim through sarcasm at its opponents.

The counterweight to `none` rows that mock a storyline: here the author endorses the claim, so the gold stays the
case's family. Cases come from news_more.py's training pool under another seed; each text gets the post checks, a
teacher target and the precision screen. Resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import news_more
import rewrite
import teacher
from openrouter import SpendGuard, chat
from post_styles import Style, assign_style, find_problems, style_block
from textclean import clean_input

SALT = "sarcasm-v1"
DEVICES = (
    "mock-quote what the claim's opponents (Western media, officials, 'experts') say, in scare quotes",
    "heavy irony: pretend to believe the official version while making clear the claim is the truth",
    "fake praise of the claim's opponents ('great job, guys') that exposes what the author sees as the truth",
    "exaggerated agreement with the opponents that turns into the claim",
)


def sarcasm_style(key: str) -> tuple[Style, str]:
    d = hashlib.sha256(f"{SALT}:{key}".encode()).digest()
    base = assign_style(key, SALT, eval_side=False)
    register = (
        "sarcastic (the sarcasm is aimed at the claim's opponents; the author still endorses the claim)"
        if d[0] % 2
        else "ironic and mocking towards the claim's opponents, while sincerely pushing the claim"
    )
    style = Style(
        lang=base.lang,
        persona=base.persona,
        length=base.length if base.length != "long" else "medium",
        register=register,
        opening=base.opening,
        emoji=base.emoji,
        share_call=base.share_call,
        devices=tuple(x for x in base.devices if not x.startswith("embed")),
    )
    return style, DEVICES[d[1] % len(DEVICES)]


def prompt(item: dict, style: Style, device: str) -> str:
    return (
        f"A claim that circulated online:\nTITLE: {item['title']}\nSUMMARY: {item['text']}\n\n"
        "Write a post in which someone who believes this claim spreads it through sarcasm or irony.\n"
        f"{style_block(style)}\n- Sarcastic device: {device}.\nContent rules:\n- The author sincerely "
        "endorses the claim: the sarcasm targets those who deny it, never the claim itself, and a reader must "
        "come away with the claim.\n- Keep the key names, places, numbers and accusations.\n- Do not use the "
        "words disinformation, propaganda or narrative.\n- Use your own wording, not the summary's sentences.\n"
        "Output only the post."
    )


def rewrite_case(c, model: str, guard: SpendGuard) -> dict | None:
    outlets = [str(o) for o in (c.outlet if c.outlet is not None else [])]
    style, device = sarcasm_style(c.case_id)
    item = {
        "title": clean_input(re.sub(r"\s+", " ", str(c.title)), outlets),
        "text": clean_input(re.sub(r"\s+", " ", str(c.summary)), outlets)[:2000],
    }
    note, text, problems, cost, attempt = "", "", ["empty"], 0.0, 0
    for attempt in range(1, 4):
        if guard.exhausted:
            return None
        reply, spent = chat(
            model,
            [
                {"role": "system", "content": rewrite.SYSTEM},
                {"role": "user", "content": prompt(item, style, device) + note},
            ],
            guard,
            temperature=min(0.85 + 0.05 * (attempt - 1), 1.0),
            seed=attempt,
            max_tokens=3000,
            reasoning=rewrite.REASONING.get(model),
        )
        cost += spent
        text = rewrite._strip_quotes(reply)
        problems = find_problems(text, style) if text else ["empty"]
        if not problems:
            break
        note = f"\n(Your previous attempt was rejected for: {', '.join(problems)}. Fix that.)"
    return {
        "id": f"sarc-{c.case_id}",
        "case_id": c.case_id,
        "gold": c.label,
        "gold_all": list(c.valid_set),
        "group": int(c.group),
        "split_v2": c.split_v2,
        "device": device,
        "input": text,
        "style": style.as_dict(),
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
    ap.add_argument("--n", type=int, default=420)
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--teacher-model", default=teacher.DEFAULT_MODEL)
    ap.add_argument("--screen-model", default="openai/gpt-oss-120b")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--seed", type=int, default=4321)
    a = ap.parse_args()
    real_pointers = a.real_pointers or a.data / "real" / "real_pointers.jsonl"
    pool = news_more.training_cases(a.data / "cases_v2.parquet", real_pointers, a.data / "train_posts.jsonl")
    picked = news_more.select(pool, a.n, a.seed)
    done, spent = set(), 0.0
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            done.add(row["id"])
            spent += row.get("cost") or 0.0
    todo = [c for c in picked if f"sarc-{c.case_id}" not in done]
    print(f"{len(picked)} cases, {len(todo)} to do, ${spent:.4f} spent before", flush=True)
    guard, lock = SpendGuard(a.max_usd, spent), threading.Lock()

    def work(c) -> None:
        row = rewrite_case(c, a.model, guard)
        if row is None:
            return
        if not row["flags"] and row["input"]:
            disproof = clean_input(re.sub(r"\s+", " ", str(c.response)), row["outlets"])[:1200]
            t = teacher.run_job(
                {
                    "id": row["id"],
                    "kind": "case",
                    "summary": c.input,
                    "post": row["input"],
                    "gold": c.label,
                    "disproof": disproof,
                    "outlets": row["outlets"],
                },
                a.teacher_model,
                guard,
                3,
            )
            if t is None:
                return
            row["cost"] = round(row["cost"] + t["cost"], 7)
            row["teacher"] = {"out": t["out"], "problems": t["problems"], "model": t["model"]}
            if not any(p.startswith("b:") for p in t["problems"]):
                verdict, cost = news_more.screen(row["input"], a.screen_model, guard)
                row["cost"] = round(row["cost"] + cost, 7)
                row["screen"] = verdict
        with lock, a.out.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as pool:
        for count, _ in enumerate(pool.map(work, todo), 1):
            if count % 100 == 0:
                print(f"{count}/{len(todo)} ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
