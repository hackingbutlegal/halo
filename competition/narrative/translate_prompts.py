"""Translate the self-distillation prompts picked for RU/UK (build_selfdistill.py pick writes to_translate.jsonl).

Chat prompts are translated as text with their constraints kept; multiple-choice items as JSON {"question",
"options"} with the option count kept. A reply in the wrong script, with another option count or empty is retried
once at a higher temperature, then written with ok=false. Resumable.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openrouter import SpendGuard, chat
from textclean import cyrillic_share

LANG = {"ru": "Russian", "uk": "Ukrainian"}
SYSTEM = "You are a professional translator. Output only the translation, nothing else."


def script_ok(text: str, lang: str) -> bool:
    if cyrillic_share(text) < 0.5:
        return False
    if lang == "uk" and re.search(r"[ыэъЫЭЪ]", text):
        return False
    return not (lang == "ru" and re.search(r"[іїєґІЇЄҐ]", text))


def prompt_for(it: dict) -> str:
    lang = LANG[it["lang"]]
    if it["kind"] == "mc":
        payload = json.dumps({"question": it["question"], "options": it["options"]}, ensure_ascii=False)
        return (
            f"Translate this multiple-choice question and its options into {lang}. Keep numbers, formulas and "
            f"units unchanged and keep the options in the same order. Reply with JSON only, the same keys and "
            f"exactly {len(it['options'])} options:\n{payload}"
        )
    return (
        f"Translate the following request into natural {lang}. Translate it as a request a {lang} speaker would "
        "write to an assistant; keep every instruction and constraint (counts, formats, sections, placeholders "
        "in square brackets, words that must or must not appear, which you translate too), keep numbers, code and "
        f"proper names. Do not answer it.\n\n<<<\n{it['text']}\n>>>"
    )


def translate(it: dict, model: str, guard: SpendGuard) -> dict | None:
    cost = 0.0
    for attempt in range(2):
        if guard.exhausted:
            return None
        reply, c = chat(
            model,
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt_for(it)}],
            guard,
            temperature=0.2 + 0.4 * attempt,
            seed=attempt + 1,
            max_tokens=3000,
            json_mode=it["kind"] == "mc",
            reasoning="low",
        )
        cost += c
        reply = re.sub(r"^<<<\s*|\s*>>>$", "", reply.strip()).strip()
        if it["kind"] == "mc":
            m = re.search(r"\{.*\}", reply, re.S)
            try:
                out = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                out = {}
            opts = out.get("options") if isinstance(out, dict) else None
            if (
                isinstance(opts, list)
                and len(opts) == len(it["options"])
                and isinstance(out.get("question"), str)
                and script_ok(out["question"], it["lang"])
            ):
                translated = {"question": out["question"].strip(), "options": [str(o).strip() for o in opts]}
                return {"pid": it["pid"], "lang": it["lang"], "ok": True, "cost": round(cost, 7), "out": translated}
        elif reply and script_ok(reply, it["lang"]) and len(reply) < 3 * len(it["text"]) + 200:
            return {"pid": it["pid"], "lang": it["lang"], "ok": True, "cost": round(cost, 7), "out": {"text": reply}}
    return {"pid": it["pid"], "lang": it["lang"], "ok": False, "cost": round(cost, 7), "out": None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True, help="to_translate.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    items = [json.loads(line) for line in a.inp.open(encoding="utf-8")]
    if a.limit:
        items = items[: a.limit]
    done, spent = set(), 0.0
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            spent += row["cost"]
            done.add((row["pid"], row["lang"]))
    todo = [it for it in items if (it["pid"], it["lang"]) not in done]
    print(f"{len(items)} items, {len(todo)} to translate, ${spent:.4f} spent before", flush=True)
    guard, lock = SpendGuard(a.max_usd, spent), threading.Lock()
    with a.out.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(a.workers) as pool:

        def work(it: dict) -> None:
            row = translate(it, a.model, guard)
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
