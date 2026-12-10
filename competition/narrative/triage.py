"""Balanced triage accuracy of finished eval runs, recomputed from each run's scores.json and saved answers.

Writes RUN/balanced_triage.json. The value comes from scores.json (posts_b accuracy, none_ab none_false_positive);
where RUN/answers holds posts_b, none_a and none_b, the answers are rescored against the eval data of the run's
revision, checked against scores.json and given an interval, and --baseline adds the paired-bootstrap gain over it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval import TRIAGE_SETS, balanced_triage, load_set, read_jsonl, triage_flags
from metrics import mean, stratified_bootstrap_ci


def from_scores(scores: dict) -> dict:
    posts_b = scores["sets"]["posts_b"]["accuracy"]["value"]
    none_pass = round(1 - scores["sets"]["none_ab"]["none_false_positive"]["value"], 4)
    return {"value": round((posts_b + none_pass) / 2, 4), "posts_b_accuracy": posts_b, "none_ab_pass": none_pass}


def rescore(run: Path, scores: dict, data_dir: Path | None) -> tuple[list[bool], list[bool]] | None:
    """Per-item flags from RUN/answers, or None when a triage set's answers were not saved."""
    if not all((run / "answers" / f"{name}.jsonl").exists() for name in TRIAGE_SETS):
        return None
    args = argparse.Namespace(data_dir=data_dir, data_repo=scores["data_repo"], revision=scores["revision"])
    scored = {}
    for name in TRIAGE_SETS:
        answers = {row["id"]: row["raw"] for row in read_jsonl(run / "answers" / f"{name}.jsonl")}
        scored[name] = (load_set(name, args), answers)
    return triage_flags(scored)


def paired_gain(base: tuple[list[bool], list[bool]], tuned: tuple[list[bool], list[bool]]) -> dict:
    """Tuned minus base balanced triage accuracy; both runs share each resample of the item indices."""

    def gain(idx: list[list[int]]) -> float:
        return sum((mean([tuned[s][k] for k in idx[s]]) - mean([base[s][k] for k in idx[s]])) / 2 for s in range(2))

    return {
        "value": round(gain([list(range(len(base[0]))), list(range(len(base[1])))]), 4),
        "ci95": stratified_bootstrap_ci([len(base[0]), len(base[1])], gain),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="eval.py output folders (each holds scores.json)")
    ap.add_argument("--baseline", type=Path, help="run folder the paired gain of every other run is measured against")
    ap.add_argument("--data-dir", type=Path, help="a local folder in the Hub repo's layout, instead of downloading")
    args = ap.parse_args()
    base_flags = None
    if args.baseline:
        base_scores = json.loads((args.baseline / "scores.json").read_text())
        base_flags = rescore(args.baseline, base_scores, args.data_dir)
    for run in args.runs:
        scores = json.loads((run / "scores.json").read_text())
        result = {"model": scores["model"], "seed": scores["seed"], "revision": scores["revision"]}
        result |= from_scores(scores)
        flags = rescore(run, scores, args.data_dir)
        if flags is not None:
            exact = balanced_triage(*flags)
            for key in ("posts_b_accuracy", "none_ab_pass"):
                if abs(exact[key] - result[key]) > 1e-4:
                    raise SystemExit(f"{run}: rescored {key} {exact[key]} differs from scores.json's {result[key]}")
            result |= exact
            if base_flags is not None and run.resolve() != args.baseline.resolve():
                result["gain_vs_baseline"] = {"baseline": str(args.baseline)} | paired_gain(base_flags, flags)
        (run / "balanced_triage.json").write_text(json.dumps(result, indent=1) + "\n")
        print(f"{run}: {json.dumps(result)}")


if __name__ == "__main__":
    main()
