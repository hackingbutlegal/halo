"""Reverse overlap filter: list the new training rows whose input is near any eval input, so the eval sets stay fixed.

Same measures and thresholds as overlap.py (MinHash char-5-gram Jaccard, multilingual-e5-small cosine). Writes the
JSON list of dropped training ids (build_sft.py and build_retrainC.py --drop-ids) and <out>.report.json, which holds
training ids and scores only, never eval text, so local-only eval files can be checked too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datasketch import MinHashLSH

from overlap import build_encoder, minhash, shingles, train_inputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True, help="SFT rows (build_sft.py or build_retrainC.py rows)")
    ap.add_argument("--only-ids", type=Path, help="JSON list: check only these training ids")
    ap.add_argument(
        "--only-rows-of", type=Path, nargs="+", help="JSONL files: check only training ids that appear in them"
    )
    ap.add_argument("--eval", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jaccard", type=float, default=0.5)
    ap.add_argument("--cosine", type=float, default=0.95)
    a = ap.parse_args()
    only = set(json.loads(a.only_ids.read_text())) if a.only_ids else None
    if a.only_rows_of:
        listed = {json.loads(line)["id"] for path in a.only_rows_of for line in path.open(encoding="utf-8")}
        only = listed if only is None else only & listed
    train = [(i, t) for i, t in train_inputs(a.train) if only is None or i in only]
    evals = []
    for path in a.eval:
        for line in path.open(encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                evals.append(row.get("input") or row.get("text") or "")
    evals = [t for t in dict.fromkeys(evals) if t]
    ev_sh = [shingles(t) for t in evals]
    lsh = MinHashLSH(threshold=0.3, num_perm=128)
    for idx, sh in enumerate(ev_sh):
        lsh.insert(str(idx), minhash(sh, 128))
    encode = build_encoder()
    ev_emb, tr_emb = encode(evals), encode([t for _, t in train])
    best_cos = (tr_emb @ ev_emb.T).max(axis=1)
    drop, jac_all = [], []
    for (rid, text), cos in zip(train, best_cos, strict=True):
        sh = shingles(text)
        cands = [int(c) for c in lsh.query(minhash(sh, 128))]
        jac = max((len(sh & ev_sh[c]) / max(len(sh | ev_sh[c]), 1) for c in cands), default=0.0)
        jac_all.append(jac)
        if jac >= a.jaccard or cos >= a.cosine:
            drop.append({"id": rid, "jaccard": round(jac, 3), "cosine": round(float(cos), 4)})
    a.out.write_text(json.dumps([d["id"] for d in drop]) + "\n")
    report = {
        "checked": len(train),
        "eval_texts": len(evals),
        "dropped": drop,
        "cosine_p50_p99_max": [round(float(np.percentile(best_cos, q)), 4) for q in (50, 99, 100)],
        "jaccard_p99_max": [round(float(np.percentile(jac_all, q)), 4) for q in (99, 100)],
    }
    Path(f"{a.out}.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"checked": len(train), "eval_texts": len(evals), "dropped": len(drop)}))


if __name__ == "__main__":
    main()
