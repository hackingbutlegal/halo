"""Copy a Qwen3.5 checkpoint (a folder or a Hub id) without its ``mtp.*`` tensors, for merge_models.py --method linear.

The Hub checkpoint of Qwen/Qwen3.5-4B stores a multi-token-prediction head that a fine-tune saved by Halo does not,
and merge_models.py refuses a --models entry whose keys differ from the others'. transformers drops the head at load,
so removing it changes no weight the model uses. Every other tensor and file is copied unchanged.

  python competition/narrative/strip_mtp.py --model Qwen/Qwen3.5-4B \
    --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --out /tmp/qwen3.5-4b-without-mtp
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "mtp."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint folder with *.safetensors, or a Hub model id")
    ap.add_argument("--revision", help="Hub revision when --model is a Hub id")
    ap.add_argument("--out", type=Path, required=True, help="new folder; must not exist")
    a = ap.parse_args()
    model = Path(a.model) if Path(a.model).is_dir() else Path(snapshot_download(a.model, revision=a.revision))
    shards = sorted(model.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no *.safetensors in {model}")
    a.out.mkdir(parents=True, exist_ok=False)
    tensors, dropped = {}, []
    for shard in shards:
        with safe_open(str(shard), framework="pt") as handle:
            names = handle.keys()
            dropped += [key for key in names if key.startswith(PREFIX)]
            tensors |= {key: handle.get_tensor(key) for key in names if not key.startswith(PREFIX)}
    if not dropped:
        raise SystemExit(f"{model} holds no {PREFIX}* tensor; merge it as it is")
    save_file(tensors, str(a.out / "model.safetensors"), metadata={"format": "pt"})
    for entry in model.iterdir():
        if entry.is_file() and entry.suffix != ".safetensors" and entry.name != "model.safetensors.index.json":
            shutil.copy2(entry, a.out / entry.name)
    print(json.dumps({"out": str(a.out), "kept": len(tensors), "dropped": len(dropped)}))


if __name__ == "__main__":
    main()
