"""General-instruction replay rows from one train_sft shard of UltraChat 200k (MIT) at a pinned revision.

Keeps English conversations cut to their first two exchanges (one when two exceed --max-tokens) and samples --n of
them. A sidecar <out>.source.json records the dataset, revision, shard sha256 and every selected prompt_id.
build_selfdistill.py pick skips these prompts; build_sft.py --replay can mix the rows in.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

DATASET = "HuggingFaceH4/ultrachat_200k"
REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
NON_LATIN = re.compile(r"[^\x00-\x7F‘-”–—… -ÿ]")


def english(text: str) -> bool:
    return len(NON_LATIN.findall(text)) <= 0.01 * max(len(text), 1)


def well_formed(messages: list[dict]) -> bool:
    roles = [m["role"] for m in messages]
    return (
        len(roles) >= 2
        and roles[::2] == ["user"] * len(roles[::2])
        and roles[1::2] == ["assistant"] * len(roles[1::2])
        and all(m["content"].strip() for m in messages)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    frame = pd.read_parquet(a.shard, columns=["prompt_id", "messages"])
    order = list(range(len(frame)))
    random.Random(a.seed).shuffle(order)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def n_tokens(messages: list[dict]) -> int:
        rendered = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        return len(tok(rendered, add_special_tokens=False)["input_ids"])

    rows, seen = [], set()
    for i in order:
        if len(rows) >= a.n:
            break
        prompt_id = frame.prompt_id.iloc[i]
        messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in frame.messages.iloc[i]]
        if prompt_id in seen or not well_formed(messages) or not english(" ".join(m["content"] for m in messages)):
            continue
        for turns in (2, 1):
            cut = messages[: 2 * turns]
            if len(cut) == 2 * turns and n_tokens(cut) <= a.max_tokens:
                seen.add(prompt_id)
                rows.append(
                    {"id": f"uc-{prompt_id[:16]}-t{turns}", "prompt_id": prompt_id, "turns": turns, "messages": cut}
                )
                break
    if len(rows) < a.n:
        raise SystemExit(f"only {len(rows)} eligible rows in {a.shard}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    a.out.write_text(text, encoding="utf-8")
    lengths = sorted(n_tokens(r["messages"]) for r in rows)
    source = {
        "dataset": DATASET,
        "revision": REVISION,
        "split": "train_sft",
        "shard": a.shard.name,
        "shard_sha256": hashlib.sha256(a.shard.read_bytes()).hexdigest(),
        "shard_rows": len(frame),
        "seed": a.seed,
        "max_tokens": a.max_tokens,
        "rows": len(rows),
        "turns": {t: sum(r["turns"] == t for r in rows) for t in (1, 2)},
        "tokens": {"total": sum(lengths), "p50": lengths[len(lengths) // 2], "max": lengths[-1]},
        "out_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "prompt_ids": [r["prompt_id"] for r in rows],
    }
    Path(f"{a.out}.source.json").write_text(json.dumps(source, indent=1) + "\n")
    print(json.dumps({k: v for k, v in source.items() if k != "prompt_ids"}, indent=1))


if __name__ == "__main__":
    main()
