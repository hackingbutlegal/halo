"""General-ability scoring of build_general_set.py's items: MMLU-Pro and Global-MMLU ru/uk accuracy, IFEval.

A multiple-choice answer is the last "answer is (X)", else the last standalone option letter. IFEval uses lm-eval's
(0.4.9) instruction checkers, loaded without the rest of lm-eval; without lm-eval installed IFEval is not scored.
"""

from __future__ import annotations

import functools
import importlib.util
import re
import sys
import types
from pathlib import Path

MAX_TOKENS = {"mmlu_pro": 3584, "gmmlu_ru": 2048, "gmmlu_uk": 2048, "ifeval": 2048}


@functools.cache
def ifeval_registry() -> dict | None:
    """lm-eval's IFEval instruction classes by id, or None when lm-eval is not installed.

    Cached: the package stubs it registers leave lm_eval without a module spec, so a second lookup would fail.
    """
    spec = importlib.util.find_spec("lm_eval")
    if spec is None:
        return None
    root = Path(spec.submodule_search_locations[0])
    for name, path in (
        ("lm_eval", root),
        ("lm_eval.tasks", root / "tasks"),
        ("lm_eval.tasks.ifeval", root / "tasks" / "ifeval"),
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules.setdefault(name, module)
    from lm_eval.tasks.ifeval import instructions_registry  # noqa: PLC0415 - optional; after the package stubs above

    return instructions_registry.INSTRUCTION_DICT


def mc_letter(text: str, n_options: int) -> str | None:
    letters = "ABCDEFGHIJ"[:n_options]
    found = re.findall(rf"answer is:?\s*\(?\**([{letters}])\b", text)
    if found:
        return found[-1]
    found = re.findall(rf"(?<![A-Za-z])\(?([{letters}])\)?(?![A-Za-z])", text[-200:])
    return found[-1] if found else None


def ifeval_follow(answer: dict, response: str, registry: dict, loose: bool) -> bool:
    candidates = [response]
    if loose:
        lines = response.split("\n")
        stripped = "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()
        candidates += [*stripped, *(c.replace("*", "") for c in [response, *stripped])]
    for iid, kwargs in zip(answer["instruction_id_list"], answer["kwargs"], strict=True):
        checker = registry[iid](iid)
        checker.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
        args = checker.get_instruction_args()
        if args and "prompt" in args:
            checker.build_description(prompt=answer["prompt"])
        if not any(c.strip() and checker.check_following(c) for c in candidates):
            return False
    return True


def correct(items: list[dict], answers: dict[str, str], registry: dict | None) -> dict[str, list[bool]]:
    """Per-item correctness by subset: mmlu_pro, gmmlu_ru, gmmlu_uk and, with lm-eval, ifeval_strict/ifeval_loose."""
    scores: dict[str, list[bool]] = {}
    for item in items:
        text = answers[item["id"]]
        if item["set"] == "ifeval":
            if registry is not None:
                scores.setdefault("ifeval_strict", []).append(ifeval_follow(item["answer"], text, registry, False))
                scores.setdefault("ifeval_loose", []).append(ifeval_follow(item["answer"], text, registry, True))
        else:
            n_options = len(re.findall(r"^\([A-J]\) ", item["messages"][0]["content"], re.M))
            scores.setdefault(item["set"], []).append(mc_letter(text, n_options) == item["answer"])
    return scores
