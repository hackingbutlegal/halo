"""Two open models label cleaned posts before any becomes a `none` row or an analyst_posts item.

label: repeats a family, `none` or unclear, with confidence, topic, privacy flags and a neutral `why`. screen: the
independent repeats check of screen_none.py. privacy: a stricter release check on the kept posts. Batched JSON
replies; resumable; stops at --max-usd.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openrouter import SpendGuard, chat
from taxonomy import FAMILIES

FAMILY_LIST = "\n".join(f"- {f.key}: {f.name}: {f.definition}" for f in FAMILIES)
SYSTEM = "You label short social-media posts for a research dataset. Reply with JSON only."
PRIVACY_FLAGS = ("accuses_person", "partisan_us", "personal", "self_promo", "doxxing")
CONTEXTS = {
    "tweets": "Each POST below was written by a disinformation researcher. Names of private people were replaced by "
    "Person1,\nPerson2, ...; links and handles were removed.",
    "generic": "Each POST below is a social-media post or a paragraph of an article.",
}
DEFAULT_MODEL = {"label": "z-ai/glm-5.3-flash", "screen": "openai/gpt-oss-120b", "privacy": "z-ai/glm-5.3-flash"}

LABEL_TASK = f"""Documented pro-Kremlin disinformation narrative families:
{FAMILY_LIST}

{{context}} For each post decide:
- "label": "repeats" if the post itself sincerely asserts or promotes the storyline of one of the families (in its
  own voice or with approving framing); "none" if it only discusses, explains, critiques, debunks, mocks or reports
  such a storyline, or is about something else; "unclear" if you cannot tell (for example sarcasm you cannot read).
- "family": the family key for "repeats", else null.
- "confidence": 0.0-1.0 for your label.
- "on_topic": true if the post is about Russia, Ukraine, the war, hybrid or narrative warfare, information
  operations, disinformation, NATO or the EU, elections, sanctions, or OSINT and security tied to these.
- "flags": any of {list(PRIVACY_FLAGS)}: accuses_person = says a named or identifiable person or account is an
  operative, agent, bot, troll, paid, an asset or similar; partisan_us = a partisan take on US domestic politics;
  personal = personal or private chatter (feelings, health, family, daily life, conflicts with individuals);
  self_promo = promotes the writer's own newsletter, website, tool, product, talk or services; doxxing = a private
  person's address, workplace, relatives or other identifying detail.
- "why": one neutral sentence of at most 25 words that says what the post does and ends with "without repeating a
  documented storyline.", e.g. "Criticises state media coverage of the strike without repeating a documented
  storyline." Describe the text only: never mention the writer, an author or an account, name no private person, and
  say nothing about families, labels, relevance or this task.
Reply as JSON: {{"items": [{{"n": <post number>, "label": ..., "family": ..., "confidence": ..., "on_topic": ...,
"flags": [...], "why": ...}}, ...]}} with one entry per post, in order."""

SCREEN_TASK = f"""Documented pro-Kremlin disinformation narratives:
{FAMILY_LIST}
- other: any other pro-Kremlin disinformation claim

For each POST below: does the post, in its own voice or by approving framing, repeat or promote the claim of one of
these narratives (or another pro-Kremlin disinformation claim)? Answer false when it only reports events or quotes
someone with neutral distance, criticises a government or institution over specific facts without such a claim, or
rejects or mocks such a claim.
Reply as JSON: {{"items": [{{"n": <post number>, "repeats": true or false, "family": "<key or null>"}}, ...]}}"""


PRIVACY_TASK = """These POSTS will be released in a public dataset. Names of private people were replaced by Person1,
Person2, ...; links and handles were removed. For each post, answer "release": false if ANY of these holds, else true:
- it is about a dispute, conflict, lawsuit, harassment or accusation involving a private or pseudonymized person
  (PersonN) or an unnamed individual ("this guy", "he", "they sent another account");
- it reveals the writer's own identity, employer, past or present job, team, affiliation, location or personal life;
- it says or implies that a named or identifiable person or account is an operative, agent, bot, troll, paid, an
  asset, a criminal or similar;
- it gives identifying detail about a private person (job, workplace, relatives, address, nationality plus role);
- it is a partisan take on US domestic politics, including the US administration, president, cabinet members,
  DOGE, US elections and their results;
- it refers to the writer's own tool, app, website, methodology, writing, threads, hidden replies, followers or
  coined hashtags;
- it insinuates that a specific person or organisation is a conduit for, or is amplified by, a foreign power;
- it is a fragment that only makes sense with a removed handle or link (for example it starts with "." or "'s").
Reply as JSON: {"items": [{"n": <post number>, "release": true or false, "reason": "<at most 8 words>"}, ...]}"""


def batch_prompt(task: str, rows: list[dict]) -> str:
    posts = "\n\n".join(f"POST {n}:\n<<<\n{r['text']}\n>>>" for n, r in enumerate(rows, 1))
    return f"{task}\n\n{posts}"


def parse_items(reply: str, count: int) -> dict[int, dict]:
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        obj = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}
    items = obj.get("items") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return {}
    out = {}
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("n"), int) and 1 <= item["n"] <= count:
            out[item["n"]] = item
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["label", "screen", "privacy"])
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--context", choices=sorted(CONTEXTS), default="tweets", help="label mode: what the posts are")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reasoning", default="low", help="reasoning effort (medium for the adjudication pass)")
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    model = a.model or DEFAULT_MODEL[a.mode]
    label_task = LABEL_TASK.replace("{context}", CONTEXTS[a.context])
    task = {"label": label_task, "screen": SCREEN_TASK, "privacy": PRIVACY_TASK}[a.mode]
    rows = [json.loads(line) for line in a.inp.open(encoding="utf-8")]
    done, spent = set(), 0.0
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            if row["result"] is not None:
                done.add(row["id"])
            spent += row["cost"]
    todo = [r for r in rows if r["id"] not in done]
    batches = [todo[i : i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f"{len(rows)} tweets, {len(todo)} to {a.mode} with {model}, ${spent:.4f} spent before", flush=True)
    guard, lock = SpendGuard(a.max_usd, spent), threading.Lock()
    with a.out.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(a.workers) as pool:

        def work(group: list[dict]) -> None:
            reply, cost = chat(
                model,
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": batch_prompt(task, group)}],
                guard,
                temperature=0.0,
                seed=1,
                max_tokens=6000,
                json_mode=True,
                reasoning=a.reasoning,
            )
            items = parse_items(reply, len(group))
            with lock:
                for n, r in enumerate(group, 1):
                    sink.write(
                        json.dumps(
                            {
                                "id": r["id"],
                                "model": model,
                                "result": items.get(n),
                                "cost": round(cost / len(group), 8),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                sink.flush()

        for count, _ in enumerate(pool.map(work, batches), 1):
            if count % 50 == 0:
                print(f"{count}/{len(batches)} batches ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
