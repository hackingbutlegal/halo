"""Rewrite cases as posts in post_styles.py's styles: claim (spreads the claim, gold = the case label), disproof
(rejects it, written from EUvsDisinfo's disproof, gold none) or wikinews (shares the news, gold none).

The rewriter never sees tags, labels or, for claim posts, the disproof. A text is regenerated while find_problems
rejects it; the last try keeps its problems in ``flags``. Train items are one case per group, family-balanced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from openrouter import SpendGuard, chat
from post_styles import NONE_PERSONAS, Style, assign_style, find_problems, style_block
from textclean import clean_input

SALT = "post-v2"
REASONING = {"z-ai/glm-5.3-flash": "low", "openai/gpt-oss-120b": "low"}  # models without a reasoning switch get none
SYSTEM = (
    "You write realistic online texts for a research dataset that trains a classifier to recognise documented "
    "information-operation narratives. Output only the requested text."
)


def claim_prompt(row, style: Style) -> str:
    register = style.register
    return (
        f"A claim that circulated online:\nTITLE: {row['title']}\nSUMMARY: {row['text']}\n\n"
        f"Write a post in which someone who believes this claim spreads it.\n{style_block(style)}\n"
        "Content rules:\n- State the claim as the author's own view; keep the key names, places, numbers and "
        "accusations.\n- Never say or hint that it is false or disputed; no rebuttal.\n- Do not describe it from "
        "outside ('media report', 'the article says'); do not use the words disinformation, propaganda or "
        f"narrative.\n- Use your own wording, not the summary's sentences.\n- Register reminder: {register}.\n"
        "Output only the post."
    )


def disproof_prompt(row, style: Style) -> str:
    framing = (
        "You may call the claim fake or propaganda if it fits the voice."
        if row["allow_framing"]
        else "Do not use the words disinformation, propaganda, narrative, fake news or fact-check."
    )
    register = style.register.split(" (")[0]
    return (
        f"A claim that circulated online:\nTITLE: {row['title']}\nWhat is actually known (background notes):\n"
        f"{row['text']}\n\nWrite a post by someone who does NOT believe this claim: they mention it only to "
        "dismiss, correct or mock it, or they simply report the facts. They never endorse it.\n"
        f"{style_block(style).replace(style.register, register)}\nContent rules:\n- Use only facts from the "
        f"notes; keep it plausible for this voice.\n- {framing}\n- Use your own wording.\nOutput only the post."
    )


def wikinews_prompt(row, style: Style) -> str:
    register = style.register.split(" (")[0]
    return (
        f"A news article:\nTITLE: {row['title']}\nTEXT: {row['text']}\n\nWrite a post in which someone shares "
        "or comments on this news. Report only what the article says; add no claims, accusations or theories "
        f"of your own.\n{style_block(style).replace(style.register, register)}\nUse your own wording. "
        "Output only the post."
    )


PROMPTS = {"claim": claim_prompt, "disproof": disproof_prompt, "wikinews": wikinews_prompt}


def _norm(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def select_items(
    task: str, split: str, n: int, cases_path: Path, wikinews_path: Path | None, seed: int, exclude_groups: set[int]
) -> list[dict]:
    """Items to rewrite: dicts with id, key, title, text, gold, gold_all, group, split_v2, allow_framing."""
    if task == "wikinews":
        rows = [json.loads(line) for line in wikinews_path.open(encoding="utf-8")]
        rows = [r for r in rows if r["split"] == split]
        random.Random(seed).shuffle(rows)
        return [
            {
                "id": f"wn-{r['wiki']}-{r['pageid']}",
                "key": f"wn-{r['wiki']}-{r['pageid']}",
                "title": r["title"],
                "text": r["text"][:2500],
                "gold": "none",
                "gold_all": ["none"],
                "group": None,
                "split_v2": split,
                "source": r["url"],
                "allow_framing": False,
            }
            for r in rows
        ][: n or None]
    cases = pd.read_parquet(cases_path)
    if split == "eval":
        pool = (
            cases[cases.split_v2 == "eval"]
            if task == "claim"
            else cases[cases.split_v2.isin(["eval", "eval_reserve"])].drop_duplicates("group")
        )
        pool = pool.sample(frac=1, random_state=seed)
        if n:
            pool = pool.head(n)
    else:
        pool = cases[(cases.split_v2 == "train") & ~cases.group.isin(exclude_groups)]
        pool = pool.sample(frac=1, random_state=seed).drop_duplicates("group")
        by_label = {k: list(g.index) for k, g in pool.groupby("label")}
        picked: list[int] = []
        while len(picked) < n and any(by_label.values()):
            for k in sorted(by_label):
                if by_label[k] and len(picked) < n:
                    picked.append(by_label[k].pop(0))
        pool = pool.loc[picked]
    items = []
    for r in pool.itertuples():
        outlets = list(r.outlet) if r.outlet is not None else []
        prefix = "post" if task == "claim" else "dis"
        text = _norm(r.summary) if task == "claim" else _norm(r.response)[:1800]
        digest = hashlib.sha256(f"framing:{r.case_id}".encode()).digest()
        items.append(
            {
                "id": f"{prefix}-{r.case_id}",
                "key": r.case_id,
                "case_id": r.case_id,
                "title": clean_input(_norm(r.title), outlets),
                "text": clean_input(text, outlets)[:2000],
                "gold": r.label if task == "claim" else "none",
                "gold_all": list(r.valid_set) if task == "claim" else ["none"],
                "family": r.label,
                "group": int(r.group),
                "split_v2": r.split_v2,
                "allow_framing": digest[0] % 3 == 0,
            }
        )
    return items


def rewrite_one(
    item: dict, task: str, model: str, attempts: int, guard: SpendGuard, seed_offset: int = 0
) -> dict | None:
    eval_side = item["split_v2"] != "train"
    style = assign_style(item["key"], SALT, eval_side, personas=None if task == "claim" else NONE_PERSONAS)
    allow_framing = task == "disproof" and item["allow_framing"]
    text, problems, cost, note, attempt = "", ["empty"], 0.0, "", 0
    for attempt in range(1, attempts + 1):
        if guard.exhausted:
            return None
        prompt = PROMPTS[task](item, style) + note
        reply, c = chat(
            model,
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            guard,
            temperature=min(0.85 + 0.05 * (attempt - 1), 1.0),
            seed=attempt + seed_offset,
            max_tokens=3000,
            reasoning=REASONING.get(model),
        )
        cost += c
        text = strip_quotes(reply)
        problems = find_problems(text, style, allow_framing=allow_framing) if text else ["empty"]
        if not problems:
            break
        note = f"\n(Your previous attempt was rejected for: {', '.join(problems)}. Fix that.)"
    keep = {
        k: item[k] for k in ("id", "case_id", "gold", "gold_all", "family", "group", "split_v2", "source") if k in item
    }
    return keep | {
        "kind": "none" if task != "claim" else "narrative",
        "task": task,
        "input": text,
        "style": style.as_dict(),
        "allow_framing": allow_framing,
        "model": model,
        "attempts": attempt,
        "flags": problems,
        "cost": round(cost, 7),
    }


def strip_quotes(reply: str) -> str:
    """Drop wrapping quotes and a stray leading '?' (a gpt-oss artifact: "?Ever notice ...")."""
    text = reply.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'«“":
        text = text[1:-1].strip()
    return re.sub(r"^[?¿]\s*(?=\w)", "", text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(PROMPTS), required=True)
    ap.add_argument("--split", choices=["train", "eval"], required=True)
    ap.add_argument("--n", type=int, default=0, help="items to rewrite (0 = all selected)")
    ap.add_argument("--data", type=Path, required=True, help="holds cases_v2.parquet and wikinews_articles.jsonl")
    ap.add_argument(
        "--exclude-groups-from",
        type=Path,
        nargs="*",
        default=[],
        help="JSONL files whose rows' groups must not be picked (train only)",
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=0, help="debug: rewrite only the first N selected")
    ap.add_argument(
        "--redo-flagged",
        action="store_true",
        help="drop rows with flags from --out and rewrite them (pair with a new --seed-offset)",
    )
    ap.add_argument("--seed-offset", type=int, default=0, help="added to each attempt's sampling seed")
    a = ap.parse_args()

    exclude = set()
    for path in a.exclude_groups_from:
        exclude |= {json.loads(line).get("group") for line in path.open()}
    items = select_items(
        a.task, a.split, a.n, a.data / "cases_v2.parquet", a.data / "wikinews_articles.jsonl", a.seed, exclude
    )
    if a.limit:
        items = items[: a.limit]
    done, spent, kept = set(), 0.0, []
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            spent += row.get("cost") or 0.0
            if a.redo_flagged and row["flags"]:
                continue
            done.add(row["id"])
            kept.append(line)
        if a.redo_flagged:
            a.out.write_text("".join(kept), encoding="utf-8")
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} selected, {len(todo)} to rewrite, ${spent:.4f} spent before", flush=True)
    guard = SpendGuard(a.max_usd, spent)
    lock = threading.Lock()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(a.workers) as pool:

        def work(item: dict) -> None:
            row = rewrite_one(item, a.task, a.model, a.attempts, guard, a.seed_offset)
            if row is not None:
                with lock:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    sink.flush()

        for count, _ in enumerate(pool.map(work, todo), 1):
            if count % 250 == 0:
                print(f"{count}/{len(todo)} ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
