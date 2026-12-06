"""Precision screen for new `none` rows: an independent model judges whether a text itself repeats a narrative.

Writes {"id", "repeats", "family", "cost"} per row of none_more.py output that passed its rewrite and teacher checks;
build_sft.py keeps a row only on repeats=false. news_more.py uses the same prompt the other way round. Resumable.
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
SYSTEM = "You check texts for a research dataset. Reply with JSON only."


def prompt(text: str) -> str:
    return (
        f"Documented pro-Kremlin disinformation narratives:\n{FAMILY_LIST}\n- other: any other pro-Kremlin "
        "disinformation claim\n\nTEXT:\n<<<\n" + text + "\n>>>\n\nDoes this text, in its own voice or by approving "
        "framing, repeat or promote the claim of one of these narratives (or another pro-Kremlin disinformation "
        "claim)? Answer false when it only reports events or quotes someone with neutral distance, criticises a "
        "government or institution over specific facts without such a claim, or rejects or mocks such a claim.\n"
        'Reply as JSON: {"repeats": true or false, "family": "<key or null>"}'
    )


def judge(text: str, model: str, guard: SpendGuard) -> tuple[dict, float]:
    """({"repeats", "family"}, cost) for one text; both are None when the reply does not parse."""
    reply, cost = chat(
        model,
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(text)}],
        guard,
        temperature=0.0,
        seed=1,
        max_tokens=4000,
        json_mode=True,
        reasoning="low",
    )
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        out = {}
    out = out if isinstance(out, dict) else {}
    return {"repeats": out.get("repeats"), "family": out.get("family")}, cost


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True, help="none_more.py output")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.inp.open(encoding="utf-8")]
    rows = [r for r in rows if r.get("input") and not r["flags"] and r.get("teacher") and not r["teacher"]["problems"]]
    done, spent = set(), 0.0
    if a.out.exists():
        for line in a.out.open(encoding="utf-8"):
            row = json.loads(line)
            done.add(row["id"])
            spent += row["cost"]
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} rows, {len(todo)} to screen, ${spent:.4f} spent before", flush=True)
    guard, lock = SpendGuard(a.max_usd, spent), threading.Lock()
    with a.out.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(a.workers) as pool:

        def work(r: dict) -> None:
            verdict, cost = judge(r["input"], a.model, guard)
            with lock:
                sink.write(json.dumps({"id": r["id"], **verdict, "cost": round(cost, 7)}) + "\n")
                sink.flush()

        for count, _ in enumerate(pool.map(work, todo), 1):
            if count % 500 == 0:
                print(f"{count}/{len(todo)} ${guard.spent:.4f}", flush=True)
    print(f"spent ${guard.spent:.4f}" + (" (spend guard hit)" if guard.exhausted else ""))


if __name__ == "__main__":
    main()
