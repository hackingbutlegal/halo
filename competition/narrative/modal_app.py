"""Optional Modal launcher: Halo SFT in Halo's public image and eval.py in its vLLM image, on rented GPUs.

Jobs write to the Modal Volume ``narrative-analyst`` (/vol): runs/<run>/ (config, train.log, summary.json, output/),
evals/<name>-s<seed>/ (eval.py's answers and scores) and hf/ (the Hugging Face cache). Each launch prints the GPU's
list price and the cost of its wall time. NARRATIVE_HALO_CHECKOUT, when set, mounts that checkout over the image's Halo.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

APP_NAME = "narrative-analyst"
HALO_TAG = "1.3.0"
HALO_IMAGES = {
    "blackwell": f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_TAG}",
    "hopper": f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}",
}
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_TAG}"
# Modal list prices, USD per GPU-hour (modal.com/pricing, 2026-12-03), before CPU and memory (~$0.05/core-h,
# ~$0.008/GiB-h) and before the region (1.15-1.75x) or non-preemptible (3x) multipliers, which these jobs do not set.
GPU_PRICE_PER_HOUR = {
    "B300": 8.99,
    "B200": 7.49,
    "H200": 4.99,
    "H100": 4.29,
    "RTX-PRO-6000": 3.39,
    "A100-80GB": 2.69,
    "L40S": 1.99,
}
HOPPER_GPUS = {"H100", "H200"}
VLLM_PYTHON = "/usr/bin/python3"
VLLM_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"  # the image's own PYTHONPATH (Dockerfile.vllm)
VOLUME_ROOT = "/vol"
HALO_SRC = "/halo-src"
WORKSPACE = "/workspace"
PACKAGE_SRC = "/narrative"
CHECKOUT_IGNORE = [
    ".git",
    "**/__pycache__",
    "**/*.pyc",
    "**/.ruff_cache",
    "checkpoints",
    "outputs",
    "wandb",
    "**/*.safetensors",
    "**/*.parquet",
    "**/*.arrow",
    "**/*.log",
]
PACKAGE_IGNORE = ["**/__pycache__", "**/.ruff_cache"]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True, version=2)

_JOB_ENV = {
    "HF_HOME": f"{VOLUME_ROOT}/hf",
    "HF_HUB_ENABLE_HF_TRANSFER": "0",
    "HF_DATASETS_CACHE": "/tmp/hf-datasets",
    "TMPDIR": "/tmp",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "CAUSAL_CONV1D_DETERMINISTIC": "1",
    "HALO_IN_CONTAINER": "1",
}


def _halo_image(arch: str) -> modal.Image:
    image = (
        modal.Image.from_registry(HALO_IMAGES[arch]).entrypoint([]).env({**_JOB_ENV, "HALO_DATA_ROOT": "/tmp/halo"})
    )
    if modal.is_local():
        checkout = os.environ.get("NARRATIVE_HALO_CHECKOUT")
        if checkout:
            image = image.add_local_dir(Path(checkout).expanduser().resolve(), HALO_SRC, ignore=CHECKOUT_IGNORE)
        image = image.add_local_dir(Path(__file__).resolve().parent, PACKAGE_SRC, ignore=PACKAGE_IGNORE)
    return image


def _vllm_image() -> modal.Image:
    # Modal's runtime gets its own interpreter, and the image's PYTHONPATH (vLLM patches) is cleared for it: set, it
    # hides Modal's dependencies. eval.py runs on the image's interpreter with that path restored.
    image = modal.Image.from_registry(VLLM_IMAGE, add_python="3.12").entrypoint([]).env({**_JOB_ENV, "PYTHONPATH": ""})
    if modal.is_local():
        image = image.add_local_dir(Path(__file__).resolve().parent, PACKAGE_SRC, ignore=PACKAGE_IGNORE)
    return image


blackwell_image = _halo_image("blackwell")
hopper_image = _halo_image("hopper")
vllm_image = _vllm_image()


class _GpuMemoryPeak:
    """Polls nvidia-smi; ``peak_mib`` is the highest memory.used seen on any GPU (allocator reserve included)."""

    def __init__(self, interval: float = 2.0) -> None:
        self.peak_mib = 0
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def __enter__(self) -> _GpuMemoryPeak:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def _poll(self) -> None:
        while not self._stop.is_set():
            query = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            )
            values = [int(v) for v in query.stdout.split() if v.strip().isdigit()]
            if values:
                self.peak_mib = max(self.peak_mib, *values)
            self._stop.wait(self._interval)


def _run_logged(command: list[str], log_path: Path, cwd: str, env: dict[str, str]) -> int:
    """Runs ``command``, streaming its output to the job log and to ``log_path`` on the Volume."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("$", shlex.join(command), flush=True)
    environment = {**os.environ, **env}
    with log_path.open("w") as log:  # one `with` per context: the launching machine may run Python 3.9
        log.write(f"$ {shlex.join(command)}\n")
        with subprocess.Popen(
            command, cwd=cwd, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            return process.wait()


def _gpu_name() -> str:
    query = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    return query.stdout.strip().splitlines()[0] if query.stdout.strip() else "unknown"


def _install_checkout() -> None:
    """Copies the mounted checkout over the image's /workspace: the image installs halo editable from there through a
    finder that outranks PYTHONPATH."""
    for entry in Path(HALO_SRC).iterdir():
        target = Path(WORKSPACE) / entry.name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()
        if entry.is_dir() and not entry.is_symlink():
            shutil.copytree(entry, target, symlinks=True)
        else:
            shutil.copy2(entry, target, follow_symlinks=False)


def _train_body(run: str, config: str, dataset: str, nproc: int, overrides: str, halo_commit: str, gpu: str) -> dict:
    import yaml  # noqa: PLC0415 - job-image dependency, absent on the launching machine

    out_dir = Path(VOLUME_ROOT) / "runs" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load((Path(PACKAGE_SRC) / config).read_text())
    if dataset:  # `dataset` is a container field the CLI cannot override, so the run gets its own copy of the config
        settings["dataset"] = [str(Path(VOLUME_ROOT) / "data" / dataset)]
    # Halo refuses a non-empty output_dir, so the run's own files sit beside it.
    settings["output_dir"] = str(out_dir / "output")
    run_config = out_dir / "config.yaml"
    run_config.write_text(yaml.safe_dump(settings, sort_keys=False))

    if Path(HALO_SRC, "halo").is_dir():
        _install_checkout()
    package = subprocess.run(["python", "-c", "import halo; print(halo.__file__)"], capture_output=True, text=True)
    if package.stdout.strip() != f"{WORKSPACE}/halo/__init__.py":
        raise RuntimeError(f"halo resolves to {package.stdout.strip() or package.stderr[-500:]}")
    print(f"halo package: {package.stdout.strip()}; checkout: {halo_commit}; GPU: {_gpu_name()} x{nproc}", flush=True)
    launcher = ["python"] if nproc == 1 else ["torchrun", f"--nproc_per_node={nproc}"]
    command = [*launcher, f"{WORKSPACE}/scripts/training/sft.py", str(run_config), *shlex.split(overrides)]

    started = time.time()
    with _GpuMemoryPeak() as memory:
        returncode = _run_logged(command, out_dir / "train.log", cwd=WORKSPACE, env={})
    elapsed = time.time() - started
    summary = {
        "run": run,
        "returncode": returncode,
        "gpu": f"{gpu} x{nproc} ({_gpu_name()})",
        "halo_package": package.stdout.strip(),
        "halo_commit": halo_commit,
        "wall_seconds": round(elapsed, 1),
        "peak_gpu_memory_mib": memory.peak_mib,
        "est_gpu_cost_usd": round(elapsed / 3600 * GPU_PRICE_PER_HOUR.get(gpu, 0.0) * nproc, 3),
        "checkpoints": sorted(p.name for p in (out_dir / "output").glob("checkpoint-*")),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


_TRAIN_KW = {"volumes": {VOLUME_ROOT: volume}, "timeout": 4 * 3600, "cpu": 4, "memory": 32768}


@app.function(image=blackwell_image, gpu="B200", **_TRAIN_KW)
def train_blackwell(**kwargs) -> dict:
    return _train_body(**kwargs)


@app.function(image=hopper_image, gpu="H100", **_TRAIN_KW)
def train_hopper(**kwargs) -> dict:
    return _train_body(**kwargs)


def _eval_body(python: str, env: dict[str, str], model: str, seed: int, name: str, sets: str) -> dict:
    volume.reload()
    out = Path(VOLUME_ROOT) / "evals" / f"{name}-s{seed}"
    command = [python, f"{PACKAGE_SRC}/eval.py", "--model", model, "--seed", str(seed), "--out", str(out)]
    if sets:
        command += ["--sets", sets]
    started = time.time()
    with _GpuMemoryPeak() as memory:
        returncode = _run_logged(command, out / "eval.log", cwd="/tmp", env=env)
    volume.commit()
    scores = json.loads((out / "scores.json").read_text()) if (out / "scores.json").exists() else {}
    return {
        "returncode": returncode,
        "wall_seconds": round(time.time() - started, 1),
        "peak_gpu_memory_mib": memory.peak_mib,
        "gpu": _gpu_name(),
        "scores": scores,
    }


_EVAL_KW = {"gpu": "RTX-PRO-6000", "volumes": {VOLUME_ROOT: volume}, "timeout": 2 * 3600, "cpu": 4, "memory": 32768}


@app.function(image=vllm_image, **_EVAL_KW)
def eval_vllm(**kwargs) -> dict:
    return _eval_body(VLLM_PYTHON, {"PYTHONPATH": VLLM_PYTHONPATH}, **kwargs)


@app.function(image=blackwell_image, **_EVAL_KW)
def eval_halo(**kwargs) -> dict:
    """eval.py in the Halo image itself, where it falls back to transformers: the setting of a rerun there."""
    return _eval_body("python", {}, **kwargs)


def _price_line(gpu: str, count: int, timeout_h: float) -> str:
    price = GPU_PRICE_PER_HOUR.get(gpu)
    if price is None:
        return f"{gpu}: no list price on file"
    return f"{gpu} x{count}: ${price * count:.2f}/h; the timeout caps this job at ${price * count * timeout_h:.2f}"


def _checkout_commit(checkout: str) -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", checkout, *args], capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "HEAD") + (" (dirty)" if git("status", "--porcelain") else "")


@app.local_entrypoint()
def upload(local_path: str, remote_name: str = "") -> None:
    """Copy a local file into /vol/data/ (default name: the file's own)."""
    source = Path(local_path)
    target = f"/data/{remote_name or source.name}"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(source), target)
    print(f"uploaded {source} ({source.stat().st_size / 1e6:.1f} MB) -> {APP_NAME}:{target}")


@app.local_entrypoint()
def train(
    run: str,
    config: str = "sft-qwen3.5-4b-narrative.yaml",
    dataset: str = "",
    gpu: str = "RTX-PRO-6000",
    nproc: int = 1,
    overrides: str = "",
    timeout_hours: float = 4.0,
) -> None:
    """Halo SFT on ``nproc`` GPUs of type ``gpu``; ``dataset`` names an uploaded file instead of the config's Hub id."""
    checkout = os.environ.get("NARRATIVE_HALO_CHECKOUT")
    function = train_hopper if gpu in HOPPER_GPUS else train_blackwell
    print(_price_line(gpu, nproc, timeout_hours))
    summary = function.with_options(gpu=f"{gpu}:{nproc}", timeout=int(timeout_hours * 3600)).remote(
        run=run,
        config=config,
        dataset=dataset,
        nproc=nproc,
        overrides=overrides,
        halo_commit=_checkout_commit(checkout) if checkout else f"image {HALO_TAG}",
        gpu=gpu,
    )
    print(json.dumps(summary, indent=2))
    if summary["returncode"] != 0:
        raise SystemExit(summary["returncode"])


@app.local_entrypoint()
def evaluate(
    model: str,
    name: str,
    seeds: str = "1234,1235,1236",
    sets: str = "",
    image: str = "halo",
    gpu: str = "RTX-PRO-6000",
    out_dir: str = "",
) -> None:
    """eval.py once per seed in the Halo image (transformers) or the vLLM image; ``model`` is a Hub id or
    /vol/runs/<run>/output/checkpoint-N."""
    function = {"halo": eval_halo, "vllm": eval_vllm}[image]
    for seed in (int(s) for s in seeds.split(",")):
        print(_price_line(gpu, 1, 2.0))
        result = function.with_options(gpu=gpu).remote(model=model, seed=seed, name=name, sets=sets)
        result["est_gpu_cost_usd"] = round(result["wall_seconds"] / 3600 * GPU_PRICE_PER_HOUR.get(gpu, 0.0), 3)
        print(json.dumps(result, indent=1))
        if out_dir:
            target = Path(out_dir) / f"{name}-s{seed}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result, indent=1) + "\n")
        if result["returncode"] != 0:
            raise SystemExit(result["returncode"])


@app.local_entrypoint()
def pull(remote: str, local_dir: str = ".") -> None:
    """Download a file or folder of the Volume (path relative to /vol) into ``local_dir``."""
    destination = Path(local_dir)
    entries = [e for e in volume.listdir(remote, recursive=True) if e.type == modal.volume.FileEntryType.FILE]
    root = Path(remote).parent if len(entries) == 1 and entries[0].path == remote.strip("/") else Path(remote)
    for entry in entries:
        target = destination / Path(entry.path).relative_to(root.as_posix().strip("/") or ".")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            volume.read_file_into_fileobj(entry.path, handle)
        print(f"{entry.path} -> {target} ({target.stat().st_size / 1e6:.1f} MB)")
