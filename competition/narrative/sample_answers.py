"""Greedy answers with thinking off from one model through vLLM, for build_selfdistill.py filter.

Reads JSONL rows {"id", "messages", "max_tokens"?} (a trailing assistant turn is dropped) and writes one line per row
{"id", "samples": [text], "finish_reasons": [reason], "prompt_tokens"}. A row's max_tokens overrides --max-tokens.
Runs where vLLM imports, such as Halo's vLLM image.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", type=Path, required=True, help="build_selfdistill.py's gen_inputs.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=2048, help="budget of a row without its own max_tokens")
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - optional; only this sampler needs vLLM

    rows = []
    for line in a.input.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            msgs = r["messages"][:-1] if r["messages"][-1]["role"] == "assistant" else r["messages"]
            rows.append({"id": r["id"], "prompt": msgs, "max_tokens": r.get("max_tokens") or a.max_tokens})
    llm = LLM(
        model=a.model,
        max_model_len=a.max_model_len,
        limit_mm_per_prompt={"image": 0, "video": 0},
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=a.seed,
    )
    params = [SamplingParams(temperature=0.0, max_tokens=r["max_tokens"], seed=a.seed) for r in rows]
    outs = llm.chat(
        [r["prompt"] for r in rows], params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as sink:
        for r, o in zip(rows, outs, strict=True):
            record = {
                "id": r["id"],
                "samples": [s.text for s in o.outputs],
                "finish_reasons": [s.finish_reason for s in o.outputs],
                "prompt_tokens": len(o.prompt_token_ids),
            }
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
