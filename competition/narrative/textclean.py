"""Input hygiene shared by every builder: strip URLs, domains, e-mail addresses, bylines and a case's outlet names.

``clean_input`` runs on every model input the builders write; ``find_residue`` lists what survived, so a builder can
reject a generated text that carries a URL, domain or byline. ``language`` tags a text en/ru/uk/other.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_DOMAIN = re.compile(
    r"\b(?:[a-z0-9-]+\.)+(?:com|ru|org|net|info|su|ua|eu|by|am|ge|md|lt|lv|ee|pl|de|fr|it|es|hu|"
    r"sk|cz|bg|rs|tv|news|io|me|co|uk|us|online|site|press|media)\b",
    re.I,
)
# A byline line or lead: "By John Smith", "Author: ...", "Автор: ...", "Автор матеріалу ..."
_BYLINE = re.compile(
    r"(?im)^\s*(?:by|author|written by|автор(?:ка)?(?: материала| матеріалу)?|джерело|источник|"
    r"source)\s*[:—-]?\s+[^\n]{0,60}$"
)
_SPACES = re.compile(r"[ \t]{2,}")


def clean_input(text: str, outlets: Iterable[str] = ()) -> str:
    """Remove URLs, e-mails, domains, byline lines and the given outlet names (replaced by 'the outlet')."""
    text = _URL.sub("", str(text or ""))
    text = _EMAIL.sub("", text)
    text = _BYLINE.sub("", text)
    for outlet in sorted({str(o).strip() for o in outlets if o and len(str(o).strip()) >= 3}, key=len, reverse=True):
        if _DOMAIN.fullmatch(outlet):
            continue  # domains go below
        text = re.sub(rf"(?<!\w){re.escape(outlet)}(?!\w)(?! V\b)", "the outlet", text, flags=re.I)
    text = _DOMAIN.sub("", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = _SPACES.sub(" ", text)
    text = re.sub(r" +([,.;:!?])", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def find_residue(text: str) -> list[str]:
    """URL / domain / e-mail / byline fragments left in a text (empty = clean)."""
    found = []
    for name, pattern in (("url", _URL), ("email", _EMAIL), ("domain", _DOMAIN), ("byline", _BYLINE)):
        if pattern.search(text):
            found.append(name)
    return found


def cyrillic_share(text: str) -> float:
    """Share of the text's letters that are Cyrillic (0.0 for a text with no letters)."""
    letters = [c for c in text if c.isalpha()]
    return sum("Ѐ" <= c <= "ӿ" for c in letters) / max(len(letters), 1)


def language(text: str) -> str:
    """The text's language code (en, ru, uk or other) from its Cyrillic share, script-specific letters and stopwords."""
    cyr = cyrillic_share(text)
    if cyr > 0.6:
        uk = len(re.findall(r"[іїєґ]", text, re.I))
        ru = len(re.findall(r"[ыэъ]", text, re.I))
        return "uk" if uk > ru else "ru"
    words = re.findall(r"[a-z]+", text.lower())
    en = sum(w in {"the", "and", "of", "to", "is", "that", "in", "with"} for w in words) / max(len(words), 1)
    return "en" if cyr < 0.05 and en > 0.08 else "other"
