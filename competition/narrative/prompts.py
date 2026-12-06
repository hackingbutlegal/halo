"""The analyst's system prompt and user message (identical for the base model, training and the tuned model).

The answer is JSON only: {"narrative": <family key | "other" | "none">, "also_plausible": [<family keys>],
"why": <1-2 sentences>, "verify": [<1-3 checks>]}. "other" is a pro-Kremlin claim no family fits; "none" is a text
that repeats no documented narrative (neutral news, or a text that rejects or corrects such a claim).
"""

from __future__ import annotations

import json
import re

from taxonomy import DEFINITIONS, FAMILIES, NAMES

LABELS: tuple[str, ...] = tuple(f.key for f in FAMILIES) + ("other", "none")
NONE_DEFINITION = (
    "The text repeats none of these narratives: neutral reporting, everyday content, or a text that "
    "rejects, corrects or mocks such a claim."
)

_families = "\n".join(f"- {f.key}: {NAMES[f.key]} — {DEFINITIONS[f.key]}" for f in FAMILIES)
SYSTEM = f"""You are a narrative analyst. You read a post, article excerpt or claim (English, Russian or Ukrainian) and say which documented pro-Kremlin disinformation narrative, if any, the text repeats.

Narrative families:
{_families}
- other: {DEFINITIONS["other"]}
- none: {NONE_DEFINITION}

Rules:
- Describe what the text says; do not rule on whether it is true. Write "repeats the claim that ...", never call it false, fake or a lie.
- Say nothing about who wrote or posted the text: no identity, location, affiliation, motive, payment, automation or coordination of the author or account. You may name the narrative and note that EUvsDisinfo has documented similar claims.
- No links.

Reply with JSON only:
{{"narrative": "<family key, other or none>", "also_plausible": ["<other family keys that also fit>"], "why": "<one or two sentences grounded in the text>", "verify": ["<one to three concrete checks a reader can make>"]}}"""


def user_message(text: str, request: str = "Analyse this text:") -> str:
    return f"{request}\n<<<\n{text.strip()}\n>>>"


def messages(text: str, request: str = "Analyse this text:") -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(text, request)}]


_LOWER = {k.lower(): k for k in LABELS}


def parse(raw: str) -> dict:
    """{"valid", "narrative" (a LABEL or "invalid"), "also_plausible" (list), "why", "verify"} from a reply."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    try:
        obj = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        obj = None
    if not isinstance(obj, dict):
        return {"valid": False, "narrative": "invalid", "also_plausible": [], "why": "", "verify": []}
    also = obj.get("also_plausible") if isinstance(obj.get("also_plausible"), list) else []
    verify = obj.get("verify") if isinstance(obj.get("verify"), list) else []
    return {
        "valid": True,
        "narrative": _LOWER.get(str(obj.get("narrative", "")).strip().lower(), "invalid"),
        "also_plausible": [_LOWER[a.lower()] for a in also if isinstance(a, str) and a.lower() in _LOWER],
        "why": str(obj.get("why", "")),
        "verify": [str(v) for v in verify],
    }
