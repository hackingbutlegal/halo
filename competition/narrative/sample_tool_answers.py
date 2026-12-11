"""Greedy base-model answers to tool prompts with vLLM: each row rendered by the model's own chat template with its
tools and thinking off, so the answers are in the model's native tool-call format.

  python sample_tool_answers.py --model Qwen/Qwen3.5-4B --input tool_prompts.jsonl --out answers.jsonl
Output rows: {"id", "text", "finish_reason", "prompt_tokens"}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.input.open(encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = [tok.apply_chat_template(r["messages"], tools=r["tools"], add_generation_prompt=True,
                                       enable_thinking=False, tokenize=False) for r in rows]
    llm = LLM(model=a.model, max_model_len=8192, limit_mm_per_prompt={"image": 0, "video": 0},
              gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=a.seed)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=a.seed), use_tqdm=False)
    with a.out.open("w", encoding="utf-8") as f:
        for r, o in zip(rows, outs, strict=True):
            c = o.outputs[0]
            f.write(json.dumps({"id": r["id"], "text": c.text, "finish_reason": c.finish_reason,
                                "prompt_tokens": len(o.prompt_token_ids)}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} answers -> {a.out}")


if __name__ == "__main__":
    main()
