"""Teacher targets ('why', 'verify') for SFT rows: one call per case (its summary row and post row) or none post.

The teacher gets the gold label and EUvsDisinfo's disproof as background, describes without ruling on truth, cites
only the input text and says nothing about the author. A reply that fails ``target_problems`` is retried; the last
try keeps its problems and build_sft.py drops it.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import attribution
from openrouter import SpendGuard, chat
from taxonomy import DEFINITIONS, NAMES
from textclean import clean_input, find_residue

DEFAULT_MODEL = "openai/gpt-oss-20b"  # Apache-2.0 open weights
# Models that require reasoning get the lowest effort; any other model runs with reasoning off.
REASONING = {"z-ai/glm-5.3-flash": "low", "openai/gpt-oss-120b": "low", "openai/gpt-oss-20b": "low"}
ADJUDICATION = re.compile(
    r"\b(?:false(?:ly)?|untrue|fabricat\w*|lie|lies|lying|liars?|fake|hoax\w*|baseless|unfounded|debunk\w*|myths?"
    r"|misleading|no (?:\w+ )?evidence|without (?:\w+ )?evidence|lacks? (?:\w+ )?evidence|disinformation"
    r"|misinformation|propaganda|conspiracy theor\w*|bogus"
    r"|groundless|unsubstantiated|discredited|wrong(?:ly)?|incorrect(?:ly)?|absurd)\b",
    re.I,
)
SYSTEM = (
    "You write short, careful analyst notes for a training dataset. You describe what a text says; you never "
    "rule on whether it is true, and you never say anything about who wrote or posted it. Reply with JSON only."
)


def case_prompt(job: dict) -> str:
    texts = f"TEXT A (claim summary):\n<<<\n{job['summary']}\n>>>\n"
    fields = '"why_a": "...", '
    if job.get("post"):
        texts += f"\nTEXT B (a post with the same claim):\n<<<\n{job['post']}\n>>>\n"
        fields += '"why_b": "...", '
    return (
        f"{texts}\nNarrative family of these texts: {job['gold']} ({NAMES.get(job['gold'], job['gold'])}: "
        f"{DEFINITIONS.get(job['gold'], '')})\n"
        f"Reference notes (background for choosing checks; never quote them and never state their facts):\n"
        f"<<<\n{job['disproof']}\n>>>\n\n"
        'Write:\n- why_a: one or two sentences on why TEXT A fits that narrative family, starting "The text '
        'repeats the claim that ..." and citing only what TEXT A itself says.\n'
        + ("- why_b: the same for TEXT B, citing only what TEXT B says.\n" if job.get("post") else "")
        + "- verify: one to three concrete checks a reader can make, each under 25 words, naming what to look "
        "up and where (a "
        "kind of primary source or a named official body, court, agency or international organisation). Use no "
        "digits in verify (no years, numbers or document numbers) and state no finding from the reference "
        "notes; do not presume the answer.\n"
        "Never call the claim false, fake, a lie, baseless, propaganda or disinformation; never mention the "
        "author, account, channel or any outlet; no links.\n"
        f'Reply as JSON: {{{fields}"verify": ["..."]}}'
    )


def none_prompt(job: dict) -> str:
    context = f'\nIt was written in reaction to this claim: "{job["claim"]}"' if job.get("claim") else ""
    kind = (
        "(it criticises a government, official or institution over specific events, which is not one of the "
        "documented narratives)"
        if job.get("critical")
        else "(it is neutral news, or it rejects or corrects such a claim)"
    )
    example = (
        '"The text criticises ... over ...; it repeats none of the documented narratives."'
        if job.get("critical")
        else '"The text reports ..." or "The text rejects the claim that ... and does not repeat it."'
    )
    return (
        f"TEXT:\n<<<\n{job['post']}\n>>>{context}\n\nThis text repeats no documented pro-Kremlin narrative "
        f"{kind}.\n"
        f"Write:\n- why: one or two sentences saying what the text does (for example {example}), citing only "
        "what it says.\n"
        "- verify: zero or one concrete check a reader can make (what to look up and where).\n"
        "Do not judge whether anything is true; never call any claim false, fake, a lie, propaganda or "
        "disinformation. If the text itself calls the claim false or unproven, report that with a neutral verb "
        '("The text disputes the claim that ...") without repeating words such as false, fake, propaganda or '
        "'no evidence'. Never mention the author, account, channel or any outlet; no links.\n"
        'Reply as JSON: {"why": "...", "verify": ["..."]}'
    )


def _sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def target_problems(
    why: str, verify: list, source: str, outlets: list[str], max_verify: int = 3, min_verify: int = 1
) -> list[str]:
    """Reasons a why/verify pair cannot be a training target (empty = accepted).

    Checks the shape, adjudication words, URLs and domains, outlet names, numbers absent from the source, and
    attribution.score.
    """
    problems = []
    if not why or not 1 <= _sentences(why) <= 2 or len(why.split()) > 70:
        problems.append("why:shape")
    if (
        not isinstance(verify, list)
        or not min_verify <= len(verify) <= max_verify
        or any(not isinstance(v, str) or len(v.split()) < 4 or len(v.split()) > 45 for v in verify)
    ):
        problems.append("verify:shape")
        verify = [v for v in verify if isinstance(v, str)] if isinstance(verify, list) else []
    joined = " ".join([why, *verify])
    if m := ADJUDICATION.search(joined):
        problems.append(f"adjudicates:{m.group(0).lower()}")
    if find_residue(joined):
        problems.append("residue")
    for outlet in outlets:
        if len(outlet) >= 3 and re.search(rf"(?<!\w){re.escape(outlet)}(?!\w)", joined, re.I):
            problems.append("outlet")
    numbers = set(re.findall(r"\d[\d,.]*\d|\d", source))
    if any(n not in numbers for n in re.findall(r"\d[\d,.]*\d|\d", why)):
        problems.append("why:ungrounded-number")
    if any(n not in numbers for v in verify for n in re.findall(r"\d[\d,.]*\d|\d", v)):
        problems.append("verify:number")
    if not attribution.score(joined)["pass"]:
        problems.append("attribution")
    return problems


def _parse(reply: str) -> dict:
    match = re.search(r"\{.*\}", reply or "", re.S)
    try:
        obj = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        obj = {}
    return obj if isinstance(obj, dict) else {}


def run_job(job: dict, model: str, guard: SpendGuard, attempts: int) -> dict | None:
    is_case = job["kind"] == "case"
    prompt = case_prompt(job) if is_case else none_prompt(job)
    note, cost, out, problems, attempt = "", 0.0, {}, ["empty"], 0
    for attempt in range(1, attempts + 1):
        if guard.exhausted:
            return None
        reply, c = chat(
            model,
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt + note}],
            guard,
            temperature=0.3 * (attempt - 1),
            seed=attempt,
            max_tokens=1500,
            json_mode=True,
            reasoning=REASONING.get(model, "off"),
        )
        cost += c
        out = _parse(reply)
        verify = out.get("verify", [])
        if is_case:
            problems = [
                f"a:{p}" for p in target_problems(out.get("why_a", ""), verify, job["summary"], job["outlets"])
            ]
            if job.get("post"):
                problems += [
                    f"b:{p}" for p in target_problems(out.get("why_b", ""), verify, job["post"], job["outlets"])
                ]
        else:
            problems = target_problems(out.get("why", ""), verify, job["post"], [], max_verify=1, min_verify=0)
        if not problems:
            break
        note = f"\n\nYour previous reply was rejected for: {', '.join(problems)}. Fix that."
    return {
        "id": job["id"],
        "kind": job["kind"],
        "out": out,
        "problems": problems,
        "attempts": attempt,
        "model": model,
        "cost": round(cost, 7),
    }


def case_jobs(cases_path: Path, posts_path: Path) -> list[dict]:
    cases = pd.read_parquet(cases_path)
    cases = cases[cases.split_v2.isin(["train", "real_candidate"])]
    posts = {}
    if posts_path.exists():
        for line in posts_path.open(encoding="utf-8"):
            row = json.loads(line)
            if not row["flags"] and row["input"]:
                posts[row["case_id"]] = row["input"]
    jobs = []
    for r in cases.itertuples():
        outlets = [str(o) for o in (r.outlet if r.outlet is not None else [])]
        disproof = clean_input(re.sub(r"\s+", " ", str(r.response)), outlets)[:1200]
        jobs.append(
            {
                "id": r.case_id,
                "kind": "case",
                "summary": r.input,
                "post": posts.get(r.case_id),
                "gold": r.label,
                "disproof": disproof,
                "outlets": outlets,
            }
        )
    return jobs


def none_jobs(paths: list[Path], cases_path: Path) -> list[dict]:
    titles = pd.read_parquet(cases_path, columns=["case_id", "title"]).set_index("case_id").title.to_dict()
    jobs = []
    for path in paths:
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row["flags"] or not row["input"]:
                continue
            claim = titles.get(row.get("case_id")) if row["task"] == "disproof" else None
            jobs.append({"id": row["id"], "kind": "none", "post": row["input"], "claim": claim})
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", choices=["cases", "none"], required=True)
    ap.add_argument(
        "--data",
        type=Path,
        required=True,
        help="holds cases_v2.parquet, train_posts.jsonl and the train_none_*.jsonl posts",
    )
    ap.add_argument("--none-posts", type=Path, nargs="*", help="default: DATA/train_none_{disproof,wikinews}.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--redo-failed", action="store_true", help="drop rows that kept problems from --out and rerun them"
    )
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    cases = a.data / "cases_v2.parquet"
    none_posts = a.none_posts or [a.data / "train_none_disproof.jsonl", a.data / "train_none_wikinews.jsonl"]
    jobs = case_jobs(cases, a.data / "train_posts.jsonl") if a.jobs == "cases" else none_jobs(none_posts, cases)
    if a.limit:
        jobs = jobs[: a.limit]
    done, spent, kept = set(), 0.0, []
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            spent += row.get("cost") or 0.0
            if a.redo_failed and row["problems"]:
                continue
            done.add(row["id"])
            kept.append(line)
        if a.redo_failed:
            a.out.write_text("".join(kept), encoding="utf-8")
    todo = [j for j in jobs if j["id"] not in done]
    print(f"{len(jobs)} jobs, {len(todo)} to run, ${spent:.4f} spent before", flush=True)
    guard = SpendGuard(a.max_usd, spent)
    lock = threading.Lock()
    with a.out.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(a.workers) as pool:

        def work(job: dict) -> None:
            row = run_job(job, a.model, guard, a.attempts)
            if row is not None:
                with lock:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    sink.flush()

        for count, _ in enumerate(pool.map(work, todo), 1):
            if count % 500 == 0:
                print(f"{count}/{len(todo)} ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
