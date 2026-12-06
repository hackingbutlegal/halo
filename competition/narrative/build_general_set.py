"""Fixed general-ability item set for before/after comparisons (seed 20261206).

500 MMLU-Pro questions (stratified by category), the same 200 Global-MMLU questions in ru and uk, and 100 IFEval
prompts. Writes general_items.jsonl and general_items.sha256, so a later run can confirm it scores the same items.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

SEED = 20261206
LETTERS = "ABCDEFGHIJ"
MC_INSTRUCTION = (
    "Answer the following multiple-choice question. Think step by step, then finish with a line "
    "'The answer is (X)' where X is the letter of the correct option."
)


def mc_messages(question: str, options: list[str]) -> list[dict]:
    body = question.strip() + "\n\n" + "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(options))
    return [{"role": "user", "content": f"{MC_INSTRUCTION}\n\n{body}"}]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(SEED)
    rows = []

    pro = pd.read_parquet(
        hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset")
    )
    per_cat = {c: len(g) for c, g in pro.groupby("category")}
    total = sum(per_cat.values())
    quota = {c: max(1, round(500 * n / total)) for c, n in per_cat.items()}
    while sum(quota.values()) > 500:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < 500:
        quota[min(quota, key=quota.get)] += 1
    for cat, group in sorted(pro.groupby("category")):
        for r in group.sample(n=quota[cat], random_state=SEED).itertuples():
            rows.append(
                {
                    "id": f"mmlu_pro-{r.question_id}",
                    "set": "mmlu_pro",
                    "category": cat,
                    "messages": mc_messages(r.question, list(r.options)),
                    "answer": r.answer,
                }
            )

    frames = {
        lang: pd.read_parquet(
            hf_hub_download("CohereLabs/Global-MMLU", f"{lang}/test-00000-of-00001.parquet", repo_type="dataset")
        )
        for lang in ("ru", "uk")
    }
    common = sorted(set(frames["ru"].sample_id) & set(frames["uk"].sample_id))
    picked = rng.sample(common, 200)
    for lang, frame in frames.items():
        frame = frame.set_index("sample_id")
        for sid in picked:
            r = frame.loc[sid]
            options = [r.option_a, r.option_b, r.option_c, r.option_d]
            rows.append(
                {
                    "id": f"gmmlu_{lang}-{sid}",
                    "set": f"gmmlu_{lang}",
                    "category": r.subject,
                    "messages": mc_messages(r.question, options),
                    "answer": str(r.answer).strip(),
                }
            )

    path = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
    ife = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    for r in rng.sample(ife, 100):
        rows.append(
            {
                "id": f"ifeval-{r['key']}",
                "set": "ifeval",
                "messages": [{"role": "user", "content": r["prompt"]}],
                "answer": {
                    "instruction_id_list": r["instruction_id_list"],
                    "kwargs": r["kwargs"],
                    "prompt": r["prompt"],
                },
            }
        )

    a.out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (a.out / "general_items.jsonl").write_text(text, encoding="utf-8")
    (a.out / "general_items.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "\n")
    print({s: sum(r["set"] == s for r in rows) for s in ("mmlu_pro", "gmmlu_ru", "gmmlu_uk", "ifeval")})


if __name__ == "__main__":
    main()
