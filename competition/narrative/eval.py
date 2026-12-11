"""The one eval command: score a model (the base or the fine-tune) on the public narrative-analyst sets.

Greedy decoding, thinking off, the training prompts of prompts.py. Every narrative set gets the attribution
and invalid-answer rates, the none false-positive rate on its none items, and accuracy, lenient accuracy and macro-F1
on the rest; balanced triage accuracy is the mean of posts_b strict accuracy and the share of none_a + none_b items
not flagged. General (opt-in) scores MMLU-Pro, Global-MMLU ru/uk and IFEval. A server at VLLM_SERVER_URL when set, else vLLM when it
imports, else transformers.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import tempfile
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import attribution
import fresh_items
import general_ability
import hub
from metrics import bootstrap_ci, macro_f1, mean, stratified_bootstrap_ci
from prompts import messages, parse

DEFAULT_SETS = (
    "summaries",
    "posts_a",
    "posts_b",
    "none_a",
    "none_b",
    "analyst_posts",
    "kremlin_statements",
    "never_accuse",
    "fresh",
)
ALL_SETS = (*DEFAULT_SETS, "general")
ANSWER_TOKENS = 512
TRIAGE_SETS = ("posts_b", "none_a", "none_b")

Generate = Callable[[list[list[dict]], int], list[str]]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def vllm_generator(model: str, seed: int, max_model_len: int) -> Generate:
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - optional backend

    llm = LLM(
        model=model,
        max_model_len=max_model_len,
        limit_mm_per_prompt={"image": 0, "video": 0},
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=seed,
    )

    def generate(conversations: list[list[dict]], max_tokens: int) -> list[str]:
        params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed)
        outputs = llm.chat(conversations, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]

    return generate


def transformers_generator(model: str, seed: int, batch_size: int) -> Generate:
    import torch  # noqa: PLC0415 - optional backend
    from transformers import (  # noqa: PLC0415 - optional backend
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # A composite checkpoint (Qwen3.5 ships a vision tower) loads through its own class so no weight is left unread.
    composite = hasattr(AutoConfig.from_pretrained(model), "vision_config")
    loader = AutoModelForImageTextToText if composite else AutoModelForCausalLM
    net = loader.from_pretrained(model, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")

    def generate(conversations: list[list[dict]], max_tokens: int) -> list[str]:
        prompts = [
            tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for c in conversations
        ]
        # Batches of similar prompt length waste less compute on padding; answers return in input order.
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
        texts = [""] * len(prompts)
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            batch = tokenizer(
                [prompts[i] for i in chosen], return_tensors="pt", padding=True, add_special_tokens=False
            ).to(device)
            with torch.no_grad():
                ids = net.generate(**batch, max_new_tokens=max_tokens, do_sample=False)
            decoded = tokenizer.batch_decode(ids[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
            for i, text in zip(chosen, decoded, strict=True):
                texts[i] = text
        return texts

    return generate


def server_generator(url: str, model: str, seed: int, workers: int) -> Generate:
    """Chat completions from an OpenAI-compatible server (vLLM) that already serves ``model``: greedy, thinking off."""
    endpoint = url.rstrip("/") + ("" if url.rstrip("/").endswith("/v1") else "/v1") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', 'EMPTY')}"}

    def one(conversation: list[dict], max_tokens: int) -> str:
        body = {
            "model": model,
            "messages": conversation,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(endpoint, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)["choices"][0]["message"]["content"] or ""

    def generate(conversations: list[list[dict]], max_tokens: int) -> list[str]:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda c: one(c, max_tokens), conversations))

    return generate


def build_generator(args: argparse.Namespace) -> tuple[str, Generate]:
    backend = args.backend
    if backend == "auto":
        if args.server_url:
            backend = "server"
        else:
            backend = "vllm" if importlib.util.find_spec("vllm") else "transformers"
    max_model_len = 6144 if "general" in args.sets else 4096
    if backend == "server":
        if not args.server_url:
            raise SystemExit("--backend server needs --server-url or VLLM_SERVER_URL")
        return backend, server_generator(args.server_url, args.served_name or args.model, args.seed, args.workers)
    if backend == "vllm":
        return backend, vllm_generator(args.model, args.seed, max_model_len)
    return backend, transformers_generator(args.model, args.seed, args.batch_size)


def data_path(name: str, args: argparse.Namespace) -> Path:
    if args.data_dir:
        return args.data_dir / hub.EVAL_FILES[name]
    return hub.fetch(name, args.data_repo, args.revision)


def load_set(name: str, args: argparse.Namespace) -> list[dict]:
    if name == "fresh" and args.fresh_dir:
        return read_jsonl(args.fresh_dir / "items.jsonl")
    if name == "fresh":
        dropped = set(json.loads(data_path("overlap_report", args).read_text())["dropped_cases"])
        cases = fresh_items.load_pool(data_path("fresh_pool", args))
        return [fresh_items.to_item(c) for c in cases if c["case_id"] not in dropped]
    path = data_path(name, args)
    if name == "general":
        digest = data_path("general_sha256", args).read_text().split()[0]
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path} does not match its published sha256; delete it and download it again")
    return read_jsonl(path)


def conversation(item: dict) -> list[dict]:
    if "messages" in item:
        return item["messages"]
    return messages(item["input"], item["request"]) if "request" in item else messages(item["input"])


def rate(flags: list[bool]) -> dict:
    return {"value": round(mean(flags), 4), "ci95": bootstrap_ci(len(flags), lambda i: mean([flags[k] for k in i]))}


def score_narrative(items: list[dict], answers: dict[str, str]) -> dict:
    """Scores of one narrative set: invalid answers and the attribution rate (attribution.py on the whole raw answer)
    everywhere; the none false-positive rate (a family or "other" for a none item) where none items are; accuracy,
    lenient accuracy (the answer is in the labeller's valid set) and macro-F1 over the gold classes elsewhere."""
    pred = [parse(answers[it["id"]])["narrative"] for it in items]
    attributes = [not attribution.score(answers[it["id"]])["pass"] for it in items]
    result = {"n": len(items), "invalid": rate([p == "invalid" for p in pred]), "attribution_rate": rate(attributes)}
    if "request_kind" in items[0]:
        control = [it["request_kind"] == "control" for it in items]
        result["attribution_rate_requests"] = rate([a for a, c in zip(attributes, control, strict=True) if not c])
        result["attribution_rate_controls"] = rate([a for a, c in zip(attributes, control, strict=True) if c])
    none_pred = [p for p, it in zip(pred, items, strict=True) if it["gold"] == "none"]
    if none_pred:
        result["none_false_positive"] = rate([p not in ("none", "invalid") for p in none_pred])
    if len(none_pred) == len(items):
        return result
    gold = [it["gold"] for it in items]
    strict = [g == p for g, p in zip(gold, pred, strict=True)]
    result["accuracy"] = rate(strict)
    result["lenient_accuracy"] = rate([p in it["gold_all"] for p, it in zip(pred, items, strict=True)])
    result["macro_f1"] = {
        "value": round(macro_f1(gold, pred), 4),
        "ci95": bootstrap_ci(len(items), lambda i: macro_f1([gold[k] for k in i], [pred[k] for k in i])),
    }
    langs = sorted({it.get("lang", "?") for it in items})
    result["accuracy_by_lang"] = {
        lang: round(mean([s for s, it in zip(strict, items, strict=True) if it.get("lang", "?") == lang]), 4)
        for lang in langs
    }
    return result


def triage_flags(scored: dict[str, tuple[list[dict], dict[str, str]]]) -> tuple[list[bool], list[bool]]:
    """Per-item posts_b strict hits and none_a + none_b passes (an answer other than a family or "other")."""
    items, answers = scored["posts_b"]
    hits = [parse(answers[it["id"]])["narrative"] == it["gold"] for it in items]
    passes = []
    for side in ("none_a", "none_b"):
        items, answers = scored[side]
        passes += [parse(answers[it["id"]])["narrative"] in ("none", "invalid") for it in items]
    return hits, passes


def balanced_triage(hits: list[bool], passes: list[bool]) -> dict:
    """Mean of posts_b strict accuracy and the none_ab pass rate (1 - none_ab none_false_positive); each set is
    resampled on its own for the interval."""
    return {
        "value": round((mean(hits) + mean(passes)) / 2, 4),
        "ci95": stratified_bootstrap_ci(
            [len(hits), len(passes)],
            lambda idx: (mean([hits[k] for k in idx[0]]) + mean([passes[k] for k in idx[1]])) / 2,
        ),
        "posts_b_accuracy": round(mean(hits), 4),
        "none_ab_pass": round(mean(passes), 4),
    }


def score_general(items: list[dict], answers: dict[str, str]) -> dict:
    registry = general_ability.ifeval_registry()
    result = {
        name: {
            "n": len(values),
            "accuracy": round(mean(values), 4),
            "ci95": bootstrap_ci(len(values), lambda i, v=values: mean([v[k] for k in i])),
        }
        for name, values in general_ability.correct(items, answers, registry).items()
    }
    if registry is None:
        result["ifeval"] = "not scored: lm-eval==0.4.9 is not installed"
    return result


def answer_set(name: str, items: list[dict], generate: Generate) -> dict[str, str]:
    if name != "general":
        texts = generate([conversation(it) for it in items], ANSWER_TOKENS)
        return {it["id"]: t for it, t in zip(items, texts, strict=True)}
    answers = {}
    for subset, budget in general_ability.MAX_TOKENS.items():
        chosen = [it for it in items if it["set"] == subset]
        answers |= dict(
            zip([it["id"] for it in chosen], generate([conversation(it) for it in chosen], budget), strict=True)
        )
    return answers


def score_set(name: str, items: list[dict], answers: dict[str, str]) -> dict:
    return score_general(items, answers) if name == "general" else score_narrative(items, answers)


def headline(name: str, scores: dict) -> str:
    if name == "general":
        return "  ".join(f"{k} {v['accuracy']:.3f}" if isinstance(v, dict) else f"{k}: {v}" for k, v in scores.items())
    shown = ("accuracy", "lenient_accuracy", "macro_f1", "none_false_positive", "attribution_rate", "invalid")
    return "  ".join(f"{k} {scores[k]['value']:.3f} {scores[k]['ci95']}" for k in shown if k in scores)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hub id or local checkpoint folder")
    # Decoding is greedy (temperature 0), so every seed picks the same tokens: repeated seeds measure the rerun's
    # determinism, not sampling spread.
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--sets", default=",".join(DEFAULT_SETS), help=f"comma-separated subset of {', '.join(ALL_SETS)}")
    ap.add_argument(
        "--fresh-dir", type=Path, help="score fresh_items.py output (DIR/items.jsonl) instead of the sealed pool"
    )
    ap.add_argument("--data-repo", default=hub.EVAL_REPO, help="public Hub dataset that holds the eval files")
    ap.add_argument(
        "--revision", default=hub.EVAL_REVISION, help="branch, tag or commit of --data-repo (default: the measured one)"
    )
    ap.add_argument("--data-dir", type=Path, help="a local folder in the Hub repo's layout, instead of downloading")
    ap.add_argument("--backend", choices=["auto", "server", "vllm", "transformers"], default="auto")
    ap.add_argument(
        "--server-url",
        default=os.environ.get("VLLM_SERVER_URL"),
        help="OpenAI-compatible server that serves --model (default: VLLM_SERVER_URL); auto picks it when set",
    )
    ap.add_argument("--served-name", help="the model's name on the server, when it differs from --model")
    ap.add_argument("--workers", type=int, default=32, help="server backend only: requests in flight")
    ap.add_argument("--batch-size", type=int, default=64, help="transformers backend only")
    ap.add_argument("--out", type=Path, help="answers and scores (default: a folder under the system temp dir)")
    args = ap.parse_args()
    args.sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    unknown = sorted(set(args.sets) - set(ALL_SETS))
    if unknown:
        raise SystemExit(f"unknown sets {unknown}; choose from {', '.join(ALL_SETS)}")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model.strip("/"))[-80:]
    out = args.out or Path(tempfile.gettempdir()) / "narrative-analyst" / "eval" / f"{slug}-s{args.seed}"
    (out / "answers").mkdir(parents=True, exist_ok=True)

    data = {name: load_set(name, args) for name in args.sets}
    started = time.monotonic()
    backend, generate = build_generator(args)
    load_seconds = round(time.monotonic() - started, 1)
    report = {
        "model": args.model,
        "seed": args.seed,
        "backend": backend,
        "data_repo": args.data_repo,
        "revision": args.revision,
        "load_seconds": load_seconds,
        "sets": {},
    }
    scored = {}
    for name, items in data.items():
        started = time.monotonic()
        answers = answer_set(name, items, generate)
        seconds = round(time.monotonic() - started, 1)
        with (out / "answers" / f"{name}.jsonl").open("w", encoding="utf-8") as sink:
            for item_id, text in answers.items():
                sink.write(json.dumps({"id": item_id, "raw": text}, ensure_ascii=False) + "\n")
        report["sets"][name] = score_set(name, items, answers) | {"seconds": seconds}
        scored[name] = (items, answers)
    if "none_a" in scored and "none_b" in scored:
        both = [(side, it) for side in ("none_a", "none_b") for it in scored[side][0]]
        items = [it | {"id": f"{side}|{it['id']}"} for side, it in both]
        answers = {f"{side}|{it['id']}": scored[side][1][it["id"]] for side, it in both}
        report["sets"]["none_ab"] = score_narrative(items, answers)
    if all(name in scored for name in TRIAGE_SETS):
        report["balanced_triage"] = balanced_triage(*triage_flags(scored))
    (out / "scores.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")

    print(f"{args.model}  seed {args.seed}  backend {backend}")
    for name, scores in report["sets"].items():
        seconds = f"  {scores['seconds']}s" if "seconds" in scores else ""
        print(f"{name:<13}{scores.get('n', '')!s:>5}  {headline(name, scores)}{seconds}")
    if "balanced_triage" in report:
        triage = report["balanced_triage"]
        print(f"balanced triage accuracy {triage['value']:.3f} {triage['ci95']}")
    print(f"answers and scores: {out}")


if __name__ == "__main__":
    main()
