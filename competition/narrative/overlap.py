"""Train/eval overlap report: MinHash over character 5-gram shingles and multilingual-e5-small cosine.

An eval item is dropped when its best Jaccard to any training input reaches --jaccard or its best embedding cosine
reaches --cosine; a drop covers the whole case (its summary, posts and never-accuse items). Writes
overlap_report.json and, per eval file, <name>.dedup.jsonl without the dropped cases.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from datasketch import MinHash, MinHashLSH
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-small"
_INPUT = re.compile(r"<<<\n(.*)\n>>>", re.S)
_PREFIX = re.compile(r"^(?:na-[a-z_]+-)?(?:nar|post|dis|fresh|real|wnlead|sum)-")


def case_key(item_id: str) -> str:
    """The case an eval item was built from (shared by its summary, posts and never-accuse wrappers)."""
    return _PREFIX.sub("", item_id)


def train_inputs(path: Path) -> list[tuple[str, str]]:
    out = []
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        match = _INPUT.search(user)
        if row["source"] != "replay" and match:
            out.append((row["id"], match.group(1)))
    return out


def shingles(text: str, k: int = 5) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return {t[i : i + k] for i in range(max(len(t) - k + 1, 1))}


def minhash(sh: set[str], perms: int) -> MinHash:
    m = MinHash(num_perm=perms, seed=1)
    for s in sh:
        m.update(s.encode("utf-8"))
    return m


def percentiles(values) -> dict[int, float]:
    return {q: round(float(np.percentile(values, q)), 4) for q in (50, 90, 99, 100)}


def build_encoder() -> Callable[[list[str]], np.ndarray]:
    """The e5 encoder: L2-normalised embeddings of texts with the "query: " prefix, on MPS when available."""
    model = SentenceTransformer(MODEL, device="mps" if torch.backends.mps.is_available() else "cpu")

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(
            [f"query: {t}" for t in texts],
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    return encode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--eval", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jaccard", type=float, default=0.5)
    ap.add_argument("--cosine", type=float, default=0.95)
    ap.add_argument("--perms", type=int, default=128)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    train = train_inputs(a.train)
    train_ids = [i for i, _ in train]
    train_sh = [shingles(t) for _, t in train]
    lsh = MinHashLSH(threshold=0.3, num_perm=a.perms)
    for idx, sh in enumerate(train_sh):
        lsh.insert(str(idx), minhash(sh, a.perms))
    encode = build_encoder()
    train_emb = encode([t for _, t in train])

    report = {
        "train_rows": len(train),
        "model": MODEL,
        "jaccard_threshold": a.jaccard,
        "cosine_threshold": a.cosine,
        "sets": {},
    }
    all_rows = {}
    for path in a.eval:
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        texts = [r["input"] for r in rows]
        emb = encode(texts)
        sims = emb @ train_emb.T
        best_cos, best_cos_idx = sims.max(axis=1), sims.argmax(axis=1)
        jac, jac_idx = [], []
        for t in texts:
            sh = shingles(t)
            cands = [int(c) for c in lsh.query(minhash(sh, a.perms))]
            scores = [(len(sh & train_sh[c]) / max(len(sh | train_sh[c]), 1), c) for c in cands]
            best = max(scores, default=(0.0, -1))
            jac.append(best[0])
            jac_idx.append(best[1])
        dropped = []
        for r, j, ji, c, ci in zip(rows, jac, jac_idx, best_cos, best_cos_idx, strict=True):
            if j >= a.jaccard or c >= a.cosine:
                dropped.append(
                    {
                        "id": r["id"],
                        "gold": r.get("gold"),
                        "jaccard": round(j, 3),
                        "cosine": round(float(c), 4),
                        "nearest_by_jaccard": train_ids[ji] if ji >= 0 else None,
                        "nearest_by_cosine": train_ids[int(ci)],
                    }
                )
        report["sets"][path.name] = {
            "n": len(rows),
            "dropped": len(dropped),
            "jaccard_pct": percentiles(jac),
            "cosine_pct": percentiles(best_cos),
            "cosine_ge_0.90": int((best_cos >= 0.90).sum()),
            "dropped_items": dropped,
        }
        all_rows[path] = rows
        print(
            path.name,
            len(rows),
            "dropped",
            len(dropped),
            "cos p50/p99",
            percentiles(best_cos)[50],
            percentiles(best_cos)[99],
            "jac p99",
            percentiles(jac)[99],
            flush=True,
        )
    dropped_cases = {case_key(d["id"]) for s in report["sets"].values() for d in s["dropped_items"]}
    report["dropped_cases"] = sorted(dropped_cases)
    for path, rows in all_rows.items():
        kept = [r for r in rows if case_key(r["id"]) not in dropped_cases]
        report["sets"][path.name]["kept_after_case_propagation"] = len(kept)
        (a.out / f"{path.name.removesuffix('.jsonl')}.dedup.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8"
        )
    (a.out / "overlap_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
