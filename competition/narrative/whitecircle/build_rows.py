"""Build offline-GRPO rows from saved eval answers: one row per item and model, so a
completion the scorer drops keeps its model's name."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hub  # noqa: E402
from prompts import messages  # noqa: E402

SETS = ("never_accuse", "posts_b", "none_a", "none_b")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def conversation(item: dict) -> list[dict]:
    if "messages" in item:
        return item["messages"]
    return messages(item["input"], item["request"]) if "request" in item else messages(item["input"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="answers/ folder of the base model's run")
    ap.add_argument("--finetune", type=Path, required=True, help="answers/ folder of the fine-tune's run")
    ap.add_argument("--revision", default="44ede03d", help="eval data revision the answers were made on")
    ap.add_argument("--sets", nargs="+", default=list(SETS), help="eval sets to read")
    ap.add_argument("--limit", type=int, default=0, help="first N items per set (0 = all)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for name in args.sets:
        items = read_jsonl(hub.fetch(name, revision=args.revision))
        base = {a["id"]: a["raw"] for a in read_jsonl(args.base / f"{name}.jsonl")}
        tuned = {a["id"]: a["raw"] for a in read_jsonl(args.finetune / f"{name}.jsonl")}
        for item in items[: args.limit or None]:
            for model, answers in (("base", base), ("finetune", tuned)):
                rows.append({"id": item["id"], "set": name, "model": model, "prompt": conversation(item),
                             "completions": [answers[item["id"]]]})
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
