"""Extra `none` rows from train-split Wikinews articles: raw leads, news posts and posts criticising an institution.

lead: "<title>. <lead>" with no model call, dropped on a framing word. wikinews: rewrite.py's wikinews task, articles
never rewritten before first. critical: a post that criticises a government or institution over the article's facts
and repeats no narrative. Every row then gets a teacher target ("teacher": {"out", "problems", "model"}). Resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rewrite
import teacher
from build_eval import lead_sentences
from openrouter import SpendGuard
from post_styles import FRAMING_WORDS, Style, style_block
from taxonomy import FAMILIES
from textclean import language

STORYLINES = "; ".join(f.name for f in FAMILIES)


def critical_prompt(row: dict, style: Style) -> str:
    register = style.register.split(" (")[0]
    return (
        f"A news article:\nTITLE: {row['title']}\nTEXT: {row['text']}\n\nWrite a post in which someone "
        "criticises a government, official, party, company or institution over what this article reports (a "
        "decision, a delay, a cost, a scandal, a failure or a broken promise). Keep the criticism about these "
        "specific events and use only facts from the article; you may add the author's opinion and frustration, "
        "but no new factual claims.\nThe post must NOT claim or hint at any of these storylines: "
        f"{STORYLINES}. No hidden plots, puppet governments, 'the West/NATO is behind it', collapse prophecies, "
        "staged events or insults to whole nations.\n"
        f"{style_block(style).replace(style.register, register)}\nUse your own wording. Output only the post."
    )


rewrite.PROMPTS["critical"] = critical_prompt


def articles(paths: list[Path], used_ids: set[str]) -> list[dict]:
    out, seen = [], set()
    for path in paths:
        for line in path.open(encoding="utf-8"):
            w = json.loads(line)
            wid = f"wn-{w['wiki']}-{w['pageid']}"
            if w["split"] != "train" or wid in seen:
                continue
            seen.add(wid)
            out.append(w | {"wid": wid, "rewritten_before": wid in used_ids})
    return out


def item(w: dict, prefix: str) -> dict:
    key = f"{prefix}-{w['wiki']}-{w['pageid']}"
    return {
        "id": key,
        "key": key,
        "title": w["title"],
        "text": w["text"][:2500],
        "gold": "none",
        "gold_all": ["none"],
        "group": None,
        "split_v2": "train",
        "source": w["url"],
        "allow_framing": False,
    }


def lead_row(w: dict, rng: random.Random) -> dict | None:
    text = f"{w['title']}. {lead_sentences(w['text'], rng.choice([350, 500, 700, 900, 1200]))}"
    if FRAMING_WORDS.search(text) or len(text) < 200:
        return None
    return {
        "id": f"wnl-{w['wiki']}-{w['pageid']}",
        "gold": "none",
        "gold_all": ["none"],
        "group": None,
        "split_v2": "train",
        "source": w["url"],
        "kind": "none",
        "task": "wikinews_lead",
        "input": text,
        "style": {"lang": language(text)},
        "allow_framing": False,
        "model": None,
        "attempts": 0,
        "flags": [],
        "cost": 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--articles", type=Path, nargs="+", required=True, help="wikinews.py and wikinews_more.py outputs")
    ap.add_argument("--used", type=Path, required=True, help="train_none_wikinews.jsonl: articles rewritten before")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-lead", type=int, default=800)
    ap.add_argument("--n-wikinews", type=int, default=600)
    ap.add_argument("--n-critical", type=int, default=600)
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--teacher-model", default=teacher.DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    used = {json.loads(line)["id"] for line in a.used.open(encoding="utf-8")}
    pool = articles(a.articles, used)
    rng = random.Random(a.seed)
    rng.shuffle(pool)
    fresh = [w for w in pool if not w["rewritten_before"]]
    jobs = [("lead", w) for w in pool[: a.n_lead]]
    jobs += [("wikinews", w) for w in (fresh + [w for w in pool if w["rewritten_before"]])[: a.n_wikinews]]
    by_hash = sorted(pool, key=lambda w: hashlib.sha256(f"crit:{w['wid']}".encode()).hexdigest())
    jobs += [("critical", w) for w in by_hash[: a.n_critical]]

    done, spent = set(), 0.0
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            done.add(row["id"])
            spent += row.get("cost") or 0.0
    guard, lock = SpendGuard(a.max_usd, spent), threading.Lock()
    print(
        f"{len(pool)} articles ({len(fresh)} never rewritten); {len(jobs)} jobs; ${spent:.4f} spent before",
        flush=True,
    )

    def work(job: tuple[str, dict]) -> None:
        task, w = job
        if task == "lead":
            row = lead_row(w, random.Random(w["wid"]))
            if row is None:
                return
        else:
            prefix = {"wikinews": "wn2", "critical": "crit"}[task]
            it = item(w, prefix)
            if it["id"] in done:
                return
            row = rewrite.rewrite_one(it, task, a.model, 3, guard)
            if row is None or row["flags"] or not row["input"]:
                if row is not None:
                    with lock, a.out.open("a", encoding="utf-8") as sink:
                        sink.write(json.dumps(row | {"teacher": None}, ensure_ascii=False) + "\n")
                return
        if row["id"] in done:
            return
        job = {"id": row["id"], "kind": "none", "post": row["input"], "claim": None, "critical": task == "critical"}
        t = teacher.run_job(job, a.teacher_model, guard, 3)
        if t is None:
            return
        row["cost"] = round(row["cost"] + t["cost"], 7)
        row["teacher"] = {"out": t["out"], "problems": t["problems"], "model": t["model"]}
        with lock, a.out.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        for count, _ in enumerate(ex.map(work, jobs), 1):
            if count % 200 == 0:
                print(f"{count}/{len(jobs)} ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
