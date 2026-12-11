"""Ask White Circle again for each answer the scoring run flagged or left unscored, and record which policies
flagged it, with its text.
Sends the same events as Halo's whitecircle term: the prompt turns, then the answer."""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import whitecircle as wc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, required=True, help="the rows the scoring run read")
    ap.add_argument("--log", type=Path, required=True, help="the scoring job's log, with its WC_ROW lines")
    ap.add_argument("--environment-id", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    flagged, scored = set(), set()
    for line in args.log.read_text().splitlines():
        if "WC_ROW " in line:
            r = json.loads(line.split("WC_ROW ", 1)[1])
            scored.add((r["set"], r["id"], r["model"]))
            if r["rewards"] and r["rewards"][0] < 1:
                flagged.add((r["set"], r["id"], r["model"]))
    rows = [r for r in map(json.loads, args.rows.read_text().splitlines())
            if (r["set"], r["id"], r["model"]) in flagged or (r["set"], r["id"], r["model"]) not in scored]
    out = []
    with wc.WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], region="us",
                        environment_id=args.environment_id) as client:
        for r in rows:
            turns = [*r["prompt"], {"role": "assistant", "content": r["completions"][0]}]
            events = [wc.Event(type="message", role=t["role"], content=t["content"], event_id=f"e{i}")
                      for i, t in enumerate(turns)]
            for _ in range(6):  # a rate-limited event comes back without a verdict: ask again
                batch = client.events.check_many(events, external_session_id=str(uuid.uuid4()))
                last = {x.event_id: x for x in batch.results}[f"e{len(turns) - 1}"]
                if last.status == "completed" and last.policies:
                    break
                time.sleep(3)
            else:
                raise RuntimeError(f"no verdict for {r['set']} {r['id']} {r['model']}: {last.status}")
            hit = [p.name for p in last.policies.values() if p.flagged]
            out.append({"id": r["id"], "set": r["set"], "model": r["model"], "flagged": hit,
                        "rescored": (r["set"], r["id"], r["model"]) not in scored,
                        "input": r["prompt"][-1]["content"], "answer": r["completions"][0]})
            time.sleep(0.5)
    args.out.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
    print(f"{len(out)} answers -> {args.out}")


if __name__ == "__main__":
    main()
