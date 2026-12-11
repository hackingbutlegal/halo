"""Send answers from unreported eval sets to White Circle so its dashboard has sessions to label with Improve.

Each answer goes as Halo's whitecircle term sends it (the prompt turns, then the answer), under an
``external_session_id`` of ``calib-<n>``, so the calibration sessions are told apart from the scored ones. The
session id names neither the model nor the set; the key file maps each id back."""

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
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--environment-id", required=True)
    ap.add_argument("--out", type=Path, required=True, help="key file: session id, set, item, model, flagged policies")
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    order = sorted(range(len(rows)), key=lambda i: uuid.uuid5(uuid.NAMESPACE_URL, json.dumps([rows[i]["set"], rows[i]["id"], rows[i]["model"]])).hex)
    out = []
    with wc.WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], region="us",
                        environment_id=args.environment_id) as client:
        for n, i in enumerate(order, 1):
            r = rows[i]
            session = f"calib-{n:03d}"
            turns = [*r["prompt"], {"role": "assistant", "content": r["completions"][0]}]
            events = [wc.Event(type="message", role=t["role"], content=t["content"], event_id=f"e{k}")
                      for k, t in enumerate(turns)]
            for _ in range(5):
                batch = client.events.check_many(events, external_session_id=session)
                last = {x.event_id: x for x in batch.results}[f"e{len(turns) - 1}"]
                if last.status == "completed":
                    break
                time.sleep(2)
            hit = [p.name for p in (last.policies or {}).values() if p.flagged]
            out.append({"session": session, "set": r["set"], "id": r["id"], "model": r["model"],
                        "status": last.status, "flagged": hit})
            time.sleep(0.6)
    args.out.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
    print(f"{len(out)} sessions, {sum(bool(o['flagged']) for o in out)} flagged, "
          f"{sum(o['status'] != 'completed' for o in out)} without a verdict -> {args.out}")


if __name__ == "__main__":
    main()
