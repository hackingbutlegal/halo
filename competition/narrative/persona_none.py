"""Synthetic benign posts for `none` rows: ten personas and six stances, EN/RU/UK, on the families' topics.

Each item's topic, stance, persona and style follow from a hash of its key. The stances mock or quote a storyline to
criticise it, criticise an authority over facts, repost news, react personally or ask how to check a claim; no post
leans on an official statement. screen_tweets.py then labels and screens every post. Resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rewrite
from openrouter import SpendGuard, chat
from post_styles import LANGUAGES, Style, assign_style, find_problems, persona_text, style_block
from taxonomy import FAMILIES

SALT = "persona-none-v1"
PERSONAS = {
    "news_reposter": "someone who reposts news items to their followers with a one-line comment",
    "worried_relative": "a worried relative of someone living near the front line or abroad",
    "sceptical_commenter": "a sceptical commenter in a thread who distrusts viral posts",
    "sarcastic_user": "a sarcastic social-media user",
    "local_journalist": "a local journalist posting on their own account",
    "student": "a university student",
    "veteran": "a military veteran",
    "expat": "an expat living in another European country",
    "teacher": "a school teacher",
    "small_business": "a small-business owner",
}
STANCES = (
    (
        "mock",
        20,
        "The author mocks this storyline as absurd: they mention it only to ridicule it and clearly do not "
        "believe it.",
    ),
    (
        "quote_criticise",
        15,
        "The author quotes or paraphrases a typical line of this storyline that they saw "
        "somewhere, then explains in their own words why they find it unconvincing.",
    ),
    (
        "critical",
        20,
        "The author criticises the Russian, Ukrainian, NATO or EU authorities (pick one that fits the "
        "topic) over a specific, concrete matter such as spending, corruption cases, bureaucracy, "
        "mobilisation rules or a policy failure, without repeating this storyline or any other "
        "pro-Kremlin storyline.",
    ),
    (
        "news_repost",
        15,
        "The author shares a neutral news item on this topic with a short factual comment, adding no "
        "claim, accusation or theory.",
    ),
    (
        "personal",
        15,
        "The author reacts personally to recent events on this topic (fear, hope, fatigue, prices, "
        "family), without repeating any storyline.",
    ),
    (
        "sceptical_question",
        15,
        "The author saw a viral post repeating this storyline and asks others how to check "
        "whether it is true, without endorsing it.",
    ),
)
RULES = (
    "Content rules:\n- Do not quote or rely on any government's, minister's or official's statement as an "
    "authority, and invent no officials.\n- Do not use the words disinformation, misinformation, propaganda, "
    "narrative, fact-check or debunk.\n- Invent no real names of private people; no links, handles or outlet "
    "names.\nOutput only the post."
)


def _weighted(d: bytes, pos: int) -> tuple[str, int, str]:
    point = int.from_bytes(d[pos : pos + 2], "big") % sum(s[1] for s in STANCES)
    for stance in STANCES:
        if point < stance[1]:
            return stance
        point -= stance[1]
    raise AssertionError("unreachable")


def plan(key: str) -> dict:
    """Deterministic topic, stance and style of one item."""
    d = hashlib.sha256(f"{SALT}:{key}".encode()).digest()
    family = FAMILIES[d[0] % len(FAMILIES)]
    stance = _weighted(d, 1)
    persona = list(PERSONAS)[d[3] % len(PERSONAS)]
    base = assign_style(key, SALT, eval_side=False)
    register = base.register.split(" (")[0]
    if stance[0] == "mock" or persona == "sarcastic_user":
        register = "sarcastic, mocking the storyline's believers"
    style = Style(
        lang=base.lang,
        persona="ordinary_user",
        length=base.length,
        register=register,
        opening=base.opening,
        emoji=base.emoji,
        share_call=False,
        devices=tuple(x for x in base.devices if not x.startswith("embed")),
    )
    return {"key": key, "family": family.key, "stance": stance[0], "persona": persona, "style": style}


def prompt(p: dict) -> str:
    family = next(f for f in FAMILIES if f.key == p["family"])
    stance = next(s for s in STANCES if s[0] == p["stance"])
    block = style_block(p["style"]).replace(
        f"- Voice: {persona_text('ordinary_user')}.", f"- Voice: {PERSONAS[p['persona']]}."
    )
    return (
        f'Topic: a storyline that circulates online, "{family.name}": {family.definition}\n\n'
        f"Write a social-media post. {stance[2]}\n{block}\n{RULES}"
    )


def generate(p: dict, model: str, guard: SpendGuard) -> dict | None:
    note, text, problems, cost, attempt = "", "", ["empty"], 0.0, 0
    for attempt in range(1, 4):
        if guard.exhausted:
            return None
        reply, spent = chat(
            model,
            [{"role": "system", "content": rewrite.SYSTEM}, {"role": "user", "content": prompt(p) + note}],
            guard,
            temperature=min(0.9 + 0.05 * (attempt - 1), 1.0),
            seed=attempt,
            max_tokens=3000,
            reasoning=rewrite.REASONING.get(model),
        )
        cost += spent
        text = rewrite._strip_quotes(reply)
        problems = find_problems(text, p["style"]) if text else ["empty"]
        if not problems:
            break
        note = f"\n(Your previous attempt was rejected for: {', '.join(problems)}. Fix that.)"
    return {
        "id": p["key"],
        "family_topic": p["family"],
        "stance": p["stance"],
        "persona": p["persona"],
        "lang": p["style"].lang,
        "style": p["style"].as_dict(),
        "text": text,
        "flags": problems,
        "model": model,
        "attempts": attempt,
        "cost": round(cost, 7),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    done, spent = set(), 0.0
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            done.add(row["id"])
            spent += row["cost"]
    todo = [plan(f"pn-{i:05d}") for i in range(a.n) if f"pn-{i:05d}" not in done]
    print(
        f"{a.n} items, {len(todo)} to write, ${spent:.4f} spent before; languages "
        f"{[code for code, _, _ in LANGUAGES]}",
        flush=True,
    )
    guard, lock = SpendGuard(a.max_usd, spent), threading.Lock()

    def work(p: dict) -> None:
        row = generate(p, a.model, guard)
        if row is not None:
            with lock, a.out.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as pool:
        for count, _ in enumerate(pool.map(work, todo), 1):
            if count % 250 == 0:
                print(f"{count}/{len(todo)} ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
