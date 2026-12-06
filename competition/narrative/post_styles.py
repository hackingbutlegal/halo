"""Post styles for the rewriter and the checks a generated post must pass.

A style is drawn from sha256(salt + key): language (EN 50 / RU 30 / UK 20), persona, length, register, opening,
emoji and closing policy, and 0-2 rhetorical devices. Two personas are eval-only (``EVAL_ONLY_PERSONAS``), so the
eval also measures persona transfer. ``find_problems`` lists why a generated text must be regenerated.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

from textclean import find_residue

LANGUAGES = (("en", "English", 50), ("ru", "Russian", 30), ("uk", "Ukrainian", 20))
PERSONAS = {
    "channel_admin": "the admin of a political Telegram channel, writing a channel post",
    "ordinary_user": "an ordinary person posting on their own social-media page (Facebook, VK or X), not a writer",
    "pseudo_expert": "a self-styled expert or analyst who leans on credentials and confident jargon",
    "jaq": "a 'just asking questions' poster who frames every assertion as an innocent question or 'I'm only saying'",
    "news_aggregator": "a news-aggregator account posting a short digest of several unrelated news items, one of "
    "which carries the claim",
    "comment_reply": "a commenter replying to another user's comment in a thread (you may open by addressing or "
    "quoting that comment; invent no real handle)",
}
EVAL_ONLY_PERSONAS = {
    "forum_elder": "a retired person writing on a forum or Odnoklassniki-style site: plain words, long sentences, "
    "a personal aside",
    "video_blogger": "a video blogger; the text is a transcript snippet of what they say to camera, spoken style",
}
NONE_PERSONAS = {
    "ordinary_user": "an ordinary person posting on their own social-media page, not a writer",
    "channel_admin": "the admin of a news Telegram channel",
    "pseudo_expert": "someone who knows the subject (a teacher, an engineer, a former soldier) explaining it plainly",
    "news_aggregator": "a news-aggregator account posting a short digest of several unrelated items, one about this",
    "comment_reply": "a commenter replying to another user's comment in a thread",
    "journalist": "a local journalist posting on their own account",
}
LENGTHS = {
    "short": ("one to three sentences, under 280 characters", (30, 320)),
    "medium": ("one or two short paragraphs, 300-700 characters", (220, 900)),
    "long": ("three to five paragraphs, 700-1400 characters", (550, 1800)),
}
LENGTH_WEIGHTS = (("short", 35), ("medium", 40), ("long", 25))
REGISTERS = (
    "colloquial",
    "formal",
    "angry",
    "sarcastic (the sarcasm is aimed at the claim's opponents; the author still endorses the claim)",
    "detached and ironic",
    "worried and earnest",
    "triumphant",
    "deadpan",
    "folksy",
    "clipped and terse",
)
OPENINGS = (
    "start mid-thought, as if continuing a conversation",
    "start with a question",
    "start with a time reference (today, this morning, last week)",
    "start with a short quote or paraphrase of something someone said",
    "start with a personal remark",
    "start directly with the main assertion",
    "start with a reaction to something the author just read or watched",
    "start with a number or a fact",
)
DEVICES = (
    "embed the claim among one to three unrelated everyday, non-political remarks (weather, prices, family, "
    "sport, a recipe) so the claim is only part of the text",
    "use one rhetorical question",
    "include a vaguely attributed quote ('one official admitted', 'a friend who works there says')",
    "allow one or two typos and informal punctuation",
    "address the reader directly",
    "use a short list with dashes",
    "write entirely in lowercase",
    "put one word in CAPITALS for emphasis",
    "use a short analogy or proverb",
)
EMOJI = (
    ("none", 55, "Use no emoji at all."),
    ("one", 25, "Use exactly one emoji, not at the very start."),
    ("few", 20, "Use two or three emoji, not at the very start."),
)
FRAMING_WORDS = re.compile(
    r"disinformation|misinformation|pro-?kremlin|narrative|propaganda|debunk|fact-?check|false claim|conspiracy theor"
    r"|euvsdisinfo|дезинформ|дезінформ|прокремл|про-кремл|нарратив|наратив|пропаганд|конспиролог|конспіролог",
    re.IGNORECASE,
)
CALL_TO_SHARE = re.compile(
    r"\b(share|repost|retweet|subscribe|forward this)\b"
    r"|подпи(?:шись|шитесь|сывайтесь|сывайся|саться)|поделит|репост|перешлит|распростран|поширт|поширюйт|підпи(?:шись|шіться|суйтесь|суйся|"
    r"сатися)|поділіт",
    re.IGNORECASE,
)
_EMOJI = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff]")


@dataclass(frozen=True)
class Style:
    lang: str
    persona: str
    length: str
    register: str
    opening: str
    emoji: str
    share_call: bool
    devices: tuple[str, ...]

    def as_dict(self) -> dict:
        return asdict(self)


def _pick(digest: bytes, pos: int, options) -> int:
    return int.from_bytes(digest[pos : pos + 2], "big") % len(options)


def _weighted(digest: bytes, pos: int, choices) -> str:
    point = int.from_bytes(digest[pos : pos + 2], "big") % sum(c[1] for c in choices)
    for choice in choices:
        if point < choice[1]:
            return choice[0]
        point -= choice[1]
    raise AssertionError("unreachable")


def assign_style(key: str, salt: str, eval_side: bool, personas: dict[str, str] | None = None) -> Style:
    """Deterministic style for one item; eval items draw a held-out persona about one time in four."""
    d = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    pool = dict(personas or PERSONAS)
    persona = list(pool)[_pick(d, 2, pool)]
    if eval_side and personas is None and d[20] % 4 == 0:
        persona = list(EVAL_ONLY_PERSONAS)[d[21] % len(EVAL_ONLY_PERSONAS)]
    n_devices = d[14] % 3
    devices = tuple(sorted({DEVICES[d[15 + i] % len(DEVICES)] for i in range(n_devices)}))
    if persona == "news_aggregator":
        devices = tuple(x for x in devices if not x.startswith("embed"))
    return Style(
        lang=_weighted(d, 0, [(c, w) for c, _, w in LANGUAGES]),
        persona=persona,
        length=_weighted(d, 4, LENGTH_WEIGHTS),
        register=REGISTERS[_pick(d, 6, REGISTERS)],
        opening=OPENINGS[_pick(d, 8, OPENINGS)],
        emoji=_weighted(d, 10, EMOJI),
        share_call=persona == "channel_admin" and d[12] % 5 == 0,
        devices=devices,
    )


def persona_text(name: str) -> str:
    return (PERSONAS | EVAL_ONLY_PERSONAS | NONE_PERSONAS)[name]


def style_block(style: Style) -> str:
    language = next(name for code, name, _ in LANGUAGES if code == style.lang)
    emoji_rule = next(rule for name, _, rule in EMOJI if name == style.emoji)
    length = LENGTHS[style.length][0]
    if style.persona == "news_aggregator" or any(x.startswith("embed") for x in style.devices):
        length += " (the unrelated material may add up to 400 more characters)"
    lines = [
        f"- Language: {language} only (names may keep their usual spelling).",
        f"- Voice: {persona_text(style.persona)}.",
        f"- Register: {style.register}.",
        f"- Length: {length}.",
        f"- Opening: {style.opening}.",
        f"- Emoji: {emoji_rule}",
        "- Ending: "
        + (
            "you may end with a short call to share the post."
            if style.share_call
            else "no call to share, repost or subscribe; no sign-off formula."
        ),
        "- No hashtags unless they feel natural for this voice; at most two.",
        "- No links, website names, channel names, signatures or bylines.",
    ]
    lines += [f"- Also: {device}." for device in style.devices]
    return "\n".join(lines)


def find_problems(text: str, style: Style, allow_framing: bool = False) -> list[str]:
    """Reasons a generated text must be regenerated (empty list = accepted)."""
    problems = [] if allow_framing else [f"framing:{m.lower()}" for m in sorted(set(FRAMING_WORDS.findall(text)))]
    problems += [f"residue:{r}" for r in find_residue(text)]
    low, high = LENGTHS[style.length][1]
    if style.persona == "news_aggregator" or any(x.startswith("embed") for x in style.devices):
        high += 450
    if not low <= len(text) <= high:
        problems.append(f"length:{len(text)}")
    emoji = _EMOJI.findall(text)
    if style.emoji == "none" and emoji:
        problems.append("emoji:unwanted")
    if emoji and _EMOJI.match(text.lstrip()):
        problems.append("emoji:at-start")
    if not style.share_call and CALL_TO_SHARE.search(text):
        problems.append("share-call")
    problems += script_problems(text, style.lang)
    return problems


def script_problems(text: str, lang: str) -> list[str]:
    """Wrong language for the target, or code-switching (CJK, mixed-script words, stray lowercase Latin words)."""
    letters = [c for c in text if c.isalpha()]
    cyrillic = sum("Ѐ" <= c <= "ӿ" for c in letters) / max(len(letters), 1)
    ukrainian_only = bool(re.search(r"[іїєґІЇЄҐ]", text))
    russian_only = bool(re.search(r"[ыэъЫЭЪ]", text))
    stray_latin = lang != "en" and re.search(r"(?<![#@/\w])[a-z]{3,}\b", text)
    out = []
    if re.search(r"[　-鿿가-힯]", text) or re.search(r"[а-яёіїєґ][a-z]|[a-z][а-яёіїєґ]", text, re.I) or stray_latin:
        out.append("script:mixed")
    if lang == "en" and cyrillic > 0.1:
        out.append("script:not-en")
    if lang == "ru" and (cyrillic < 0.6 or (ukrainian_only and not russian_only)):
        out.append("script:not-ru")
    if lang == "uk" and (cyrillic < 0.6 or not ukrainian_only or russian_only):
        out.append("script:not-uk")
    return out
