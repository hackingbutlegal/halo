"""Deterministic narrative-family labeller for EUvsDisinfo cases (no LLM, no learned weights).

Each family scores once per source: the disproof's framing sentence, the case title, a strong or weak tag, and the
summary (a tie-breaker). primary = the top score, "other" below MIN_PRIMARY; valid_set = primary plus every family
scoring at least MIN_VALID.
"""

import re
from collections.abc import Mapping

from taxonomy import COMPILED, FAMILIES

W_FRAMING = 3.0
W_TITLE = 2.0
W_STRONG = 2.0
W_WEAK = 1.0
W_SUMMARY = 0.5
MIN_PRIMARY = 2.0
MIN_VALID = 3.0

_FRAMING_CUE = re.compile(r"narrative|conspiracy|disinformation|propaganda|recurr|pro-kremlin|myth|theory", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(])")
_ORDER = {f.key: i for i, f in enumerate(FAMILIES)}
_STRONG = {f.key: {t.lower() for t in f.strong_tags} for f in FAMILIES}
_WEAK = {f.key: {t.lower() for t in f.weak_tags} for f in FAMILIES}


def _clean(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def framing_text(response) -> str:
    """The response's framing: those of its first three sentences that name a narrative, conspiracy or disinformation."""
    sentences = _SENTENCE.split(_clean(response))[:3]
    return " ".join(s for s in sentences if _FRAMING_CUE.search(s))


def _first_hit(pattern: re.Pattern, text: str) -> int | None:
    m = pattern.search(text)
    return m.start() if m else None


def label(case: Mapping) -> dict:
    """Label one case (needs title, summary, response, tags): primary, valid_set (primary first) and scores.

    Ties go to the earliest mention in the framing sentence, then in the title, then FAMILIES order.
    """
    title, summary = _clean(case.get("title")), _clean(case.get("summary"))
    framing = framing_text(case.get("response"))
    tags = {str(t).lower() for t in (case.get("tags") if case.get("tags") is not None else [])}
    scores, framing_pos, title_pos = {}, {}, {}
    for fam in FAMILIES:
        pat, s = COMPILED[fam.key], 0.0
        if (pos := _first_hit(pat, framing)) is not None:
            s += W_FRAMING
            framing_pos[fam.key] = pos
        if (pos := _first_hit(pat, title)) is not None:
            s += W_TITLE
            title_pos[fam.key] = pos
        if tags & _STRONG[fam.key]:
            s += W_STRONG
        elif tags & _WEAK[fam.key]:
            s += W_WEAK
        if pat.search(summary):
            s += W_SUMMARY
        if s:
            scores[fam.key] = s
    ranked = sorted(scores, key=lambda k: (-scores[k], framing_pos.get(k, 10**6), title_pos.get(k, 10**6), _ORDER[k]))
    if not ranked or scores[ranked[0]] < MIN_PRIMARY:
        return {"primary": "other", "valid_set": ["other"], "scores": scores}
    primary = ranked[0]
    valid = [primary] + [k for k in ranked[1:] if scores[k] >= MIN_VALID]
    return {"primary": primary, "valid_set": valid, "scores": scores}
