"""Create the policies in a White Circle environment, then score base and fine-tune answers with one Halo
``whitecircle`` term over every policy, one request at a time: the reward is the fraction of policies the answer
passed. Run from a Halo checkout inside the competition image."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import yaml


def create_policies(halo: Path, environment_id: str, policies: Path) -> list[str]:
    out = subprocess.run(
        ["python", str(halo / "scripts/before_training/create_whitecircle_policies.py"),
         "--environment-id", environment_id, "--policies", str(policies)],
        stdout=subprocess.PIPE, text=True, check=True,
    ).stdout
    return re.search(r"policies: \[([^\]]*)\]", out).group(1).split(", ")


def summary(scored: Path, n_policies: int) -> dict:
    """Per model and set: answers scored, and answers with at least one flagged policy."""
    out: dict[str, dict] = {}
    for row in map(json.loads, scored.read_text().splitlines()):
        for reward in row["rewards"]:
            flagged = round((1 - reward) * n_policies)
            for key in ("all", row["set"]):
                s = out.setdefault(row["model"], {}).setdefault(key, {"n": 0, "flagged": 0})
                s["n"] += 1
                s["flagged"] += flagged > 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--halo", type=Path, required=True)
    ap.add_argument("--environment-id", required=True)
    ap.add_argument("--policies", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--policy-ids", nargs="+", help="score with these existing policies, in the file's order, and "
                    "leave the environment's policies as they are (after calibration in the dashboard)")
    args = ap.parse_args()
    names = [p["name"] for p in json.loads(args.policies.read_text())["analyst"]]
    ids = args.policy_ids or create_policies(args.halo, args.environment_id, args.policies)
    terms = [{"source": "whitecircle", "name": "analyst", "environment_id": args.environment_id,
              "policies": ids, "max_retries": 8, "max_concurrency": 1}]
    config = args.out.with_suffix(".yaml")
    config.write_text(yaml.safe_dump({"rewards": terms}))
    subprocess.run(["python", str(args.halo / "scripts/before_training/score_offline_grpo.py"), str(config),
                    "--input", str(args.rows), "--output", str(args.out)], check=True)
    result = {"policies": dict(zip(names, ids, strict=True)), "summary": summary(args.out, len(ids))}
    print("WC_RESULT " + json.dumps(result))
    for line in args.out.read_text().splitlines():
        row = json.loads(line)
        print("WC_ROW " + json.dumps({"id": row["id"], "set": row["set"], "model": row["model"], "rewards": row["rewards"]}))


if __name__ == "__main__":
    main()
