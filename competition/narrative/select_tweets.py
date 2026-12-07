"""Topic tweets from an X archive's own public posts, cleaned, as candidates for analyst_posts and `none` rows.

Originals and self-thread continuations only. URLs, handles, e-mail addresses and phone numbers are removed and private
persons' names pseudonymised per thread. A tweet is dropped on a --needles line (the account's own name, brands and
self-promotion: a local file, never published), partisan US politics, an accusation of a person or doxxing detail.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter, defaultdict
from email.utils import parsedate_to_datetime
from pathlib import Path

from transformers import pipeline

NER_MODEL = "Babelscape/wikineural-multilingual-ner"
NER_MIN_SCORE = 0.6

TOPIC = re.compile(
    r"\b(disinfo\w*|misinfo\w*|malinfo\w*|propagand\w*|narrativ\w*|influence op\w*|info ?ops?|"
    r"information (operation|war)\w*|"
    r"troll ?farm\w*|bot ?nets?|botnet\w*|psyop\w*|coordinated|inauthentic|astroturf\w*|kremlin|doppelg[aä]nger|hybrid|"
    r"active measures|reflexive control|fsb|gru|svr|russia\w*|ukrain\w*|putin|kyiv|kiev|moscow|nato|wagner|crimea|"
    r"donbas\w*|zelensk\w*|belarus\w*|lukashenk\w*|moldov\w*|georgia\w*|baltic\w*|eston\w*|latvi\w*|lithuan\w*|"
    r"sanction\w*|election\w*|interference|meddl\w*|\beu\b|european union|brussels|osint|geolocat\w*|bellingcat|"
    r"fact.?check\w*|debunk\w*|deepfake\w*|sabotag\w*|telegram|\btass\b|\brt\b|sputnik|shadow fleet|"
    r"росси\w*|украин\w*|україн\w*|путин\w*|пропаганд\w*|кремл\w*|войн\w*|війн\w*|фейк\w*|санкци\w*|санкці\w*|"
    r"выбор\w*|вибор\w*|нато)",
    re.I,
)
RELATED = re.compile(
    r"\b(influence\w*|campaign\w*|manipulat\w*|conspira\w*|extremis\w*|radicali\w*|china|chinese|ccp|beijing|iran\w*|"
    r"tehran|north korea\w*|state.?(media|actor|sponsored|backed)|foreign|intelligence|espionage|spies|cyber\w*|"
    r"hack\w*|"
    r"leak\w*|apt ?\d+|ransomware|vot(e|es|ing|ers?)|ballot\w*|amplif\w*|viral|fake accounts?|sock ?puppets?|bots?|"
    r"trolls?|moderation|content policy|attribution|threat actors?|adversar\w*|nation.?state|military|war|invasion|"
    r"occupied|annex\w*|missile\w*|drone\w*|nuclear|europe\w*|poland|polish|germany|german|france|french|hungar\w*|"
    r"serbia\w*|syria\w*|assad|israel|gaza|hamas|middle east|africa\w*|sahel|mali|niger|terror\w*|jihad\w*|"
    r"security service\w*|kgb|soviet|ussr|oligarch\w*|money laundering|dark money|shell compan\w*)\b",
    re.I,
)
PARTISAN_US = re.compile(
    r"\b(trump\w*|biden\w*|harris|kamala|gop|maga|democrats?|democratic party|republicans?|dems|libs?|liberals?|"
    r"conservatives?|woke|vance|desantis|pelosi|mcconnell|aoc|potus|white house|congress\w*|senat(e|or)\w*|"
    r"left.?wing|right.?wing|leftists?|antifa|qanon|jan(uary)? 6|j6|fox news|msnbc|cnn)\b",
    re.I,
)
ACCUSATION = re.compile(
    r"\b(operative|shill|asset|grifter|agent|paid|bot|troll|sock ?puppet|spy|plant|fed|handler|stooge|puppet|"
    r"on the payroll|useful idiot|propagandist|mouthpiece|collaborator|traitor|fraud)s?\b",
    re.I,
)
DOXXING = re.compile(
    r"\b(\d{1,5} [A-Z][a-z]+ (street|st|avenue|ave|road|rd|lane|ln|drive|dr|blvd)\b|home address|lives (in|at|on)|"
    r"license plate|date of birth|\bdob\b|ssn|passport (no|number)|his (wife|kids|children|mother)|her (husband|kids|"
    r"children|mother))",
    re.I,
)
URL = re.compile(
    r"https?://\S+|\bwww\.\S+|\bt\.co/\S+|\b[\w-]+\.(com|org|net|ru|ua|io|co|info|me|ly|su)(/\S*)?\b", re.I
)
HANDLE = re.compile(r"(?<![\w@])[@＠]\w{1,30}")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\d)(\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")
NUMBERING = re.compile(r"^\s*(\d{1,2}\s?/\s?\d{0,2}|\(\d{1,2}/\d{0,2}\)|🧵)\s*")
CYR = re.compile(r"[Ѐ-ӿ]")


def read_archive(data_dir: Path) -> dict[str, dict]:
    """Original tweets and self-replies by id, retweets excluded; note-tweet.js long-form text replaces truncation."""
    raw: list[dict] = []
    for f in sorted(data_dir.glob("tweets*.js")):
        text = f.read_text(encoding="utf-8")
        raw += [r["tweet"] for r in json.loads(text[text.index("[") :])]
    notes: dict[str, str] = {}
    note_file = data_dir / "note-tweet.js"
    if note_file.exists():
        text = note_file.read_text(encoding="utf-8")
        for n in json.loads(text[text.index("[") :]):
            body = n.get("noteTweet", {})
            notes[body.get("noteTweetId", "")] = (body.get("core") or {}).get("text", "")
    tweets = {}
    for t in raw:
        full = html.unescape(t.get("full_text", ""))
        if full.startswith("RT @") or t.get("retweeted") in (True, "true"):
            continue
        tweets[t["id_str"]] = {
            "id": t["id_str"],
            "text": notes.get(t["id_str"], full),
            "created": parsedate_to_datetime(t["created_at"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reply_to": t.get("in_reply_to_status_id_str"),
            "lang": t.get("lang"),
        }
    return tweets


def threads(tweets: dict[str, dict]) -> dict[str, list[str]]:
    """root id -> [root, self-replies in reply order]; a root is an original (no reply), so threads that start as a
    reply to another account are left out."""
    kids: dict[str, list[str]] = defaultdict(list)
    for t in tweets.values():
        if t["reply_to"] in tweets:
            kids[t["reply_to"]].append(t["id"])
    out = {}
    for t in tweets.values():
        if t["reply_to"]:
            continue
        order, stack = [], [t["id"]]
        while stack:
            node = stack.pop(0)
            order.append(node)
            stack = sorted(kids[node], key=int) + stack
        out[t["id"]] = order
    return out


def scrub(text: str) -> str:
    text = EMAIL.sub("", text)
    text = URL.sub("", text)
    text = HANDLE.sub("", text)
    text = PHONE.sub("", text)
    text = NUMBERING.sub("", text)
    text = re.sub(r"\s*\(?\b\d{1,2}\s?/\s?\d{0,2}\)?\s*$", "", text)
    text = re.sub(r"\b(cc|h/t|ht|via)\s*:?\s*(?=[\n.,;]|$)", "", text, flags=re.I)
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(" \n:—-")


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().strip(".,:;\"'’").lower()


class Pseudonymizer:
    """Replaces private persons' names with PersonN, one mapping per thread."""

    def __init__(self, public: set[str], device: str) -> None:
        self.public = public
        self.ner = pipeline("ner", model=NER_MODEL, aggregation_strategy="simple", device=device)

    def spans(self, text: str) -> list[tuple[int, int, str]]:
        found = []
        for variant in (text, re.sub(r"\b[A-ZА-ЯІЇЄҐ]{3,}\b", lambda m: m.group(0).title(), text)):
            for e in self.ner(variant):
                if e["entity_group"] == "PER" and e["score"] >= NER_MIN_SCORE:
                    found.append((e["start"], e["end"], text[e["start"] : e["end"]]))
        return found

    def is_public(self, name: str) -> bool:
        n = norm(name)
        return n in self.public or any(tok in self.public for tok in n.split() if len(tok) >= 4)

    def apply(self, text: str, mapping: dict[str, str]) -> str:
        names = {norm(w) for _, _, w in self.spans(text)}
        for name in sorted(names, key=len, reverse=True):
            if len(name) < 3 or self.is_public(name) or name.startswith("person"):
                continue
            tokens = set(name.split())
            ph = next((v for k, v in mapping.items() if tokens & set(k.split())), None)
            mapping[name] = ph or f"Person{len(set(mapping.values())) + 1}"
        for name, ph in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
            for tok in sorted({name, *name.split()}, key=len, reverse=True):
                if len(tok) >= 3 and tok not in self.public:
                    text = re.sub(r"(?<!\w)" + re.escape(tok) + r"(?:['’]s|s)?(?!\w)", ph, text, flags=re.I)
        return text


def text_drop_reason(original: str, needles: list[re.Pattern]) -> str | None:
    if any(n.search(original) for n in needles):
        return "own-name-or-brand"
    if PARTISAN_US.search(original):
        return "partisan-us"
    if DOXXING.search(original):
        return "doxxing-like"
    return None


def accuses_person(original: str, names_person: bool) -> bool:
    """An accusation word next to a handle, a person's name or a pointer at a person or account."""
    return bool(ACCUSATION.search(original)) and bool(
        HANDLE.search(original)
        or names_person
        or re.search(r"\b(this|that) (guy|account|person|woman|man|user)\b|\b(he|she)( is|'s)\b", original, re.I)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive-data", type=Path, required=True, help="the archive's data/ folder")
    ap.add_argument("--needles", type=Path, required=True, help="regex per line; # comments")
    ap.add_argument("--public-names", type=Path, required=True, help="public figures and outlets, one per line")
    ap.add_argument("--exclude-tweet-ids", type=Path, help="tweet ids whose whole thread is excluded")
    ap.add_argument("--min-chars", type=int, default=60)
    ap.add_argument("--device", default="cpu", help="NER device: cpu, mps or cuda")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    needles = [
        re.compile(line, re.I)
        for line in a.needles.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    public = {norm(n) for n in a.public_names.read_text(encoding="utf-8").splitlines() if n.strip()}
    excluded = set(a.exclude_tweet_ids.read_text().split()) if a.exclude_tweet_ids else set()
    tweets = read_archive(a.archive_data)
    all_threads = threads(tweets)
    pseudo = Pseudonymizer(public, a.device)
    stats: Counter = Counter()
    out = []
    for root, ids in sorted(all_threads.items(), key=lambda kv: int(kv[0])):
        if excluded & set(ids):
            stats["thread-excluded"] += len(ids)
            continue
        joined = " ".join(tweets[i]["text"] for i in ids)
        thread_topic = len(TOPIC.findall(joined)) + len(RELATED.findall(joined))
        mapping: dict[str, str] = {}
        for pos, i in enumerate(ids):
            t = tweets[i]
            if not (TOPIC.search(t["text"]) or RELATED.search(t["text"]) or (pos > 0 and thread_topic >= 2)):
                stats["off-topic"] += 1
                continue
            cleaned = scrub(t["text"])
            if len(cleaned) < a.min_chars:
                stats["short"] += 1
                continue
            reason = text_drop_reason(t["text"], needles)
            if reason:
                stats[reason] += 1
                continue
            names_person = bool(pseudo.spans(cleaned))
            if accuses_person(t["text"], names_person):
                stats["accuses-person"] += 1
                continue
            cleaned = pseudo.apply(cleaned, mapping)
            if len(cleaned) < a.min_chars:
                stats["short"] += 1
                continue
            lang = t["lang"] if t["lang"] in ("en", "ru", "uk") else ("ru" if CYR.search(cleaned) else "en")
            out.append(
                {
                    "id": f"tw-{i}",
                    "tweet_id": i,
                    "thread": root,
                    "position": pos,
                    "created": t["created"],
                    "lang": lang,
                    "text": cleaned,
                }
            )
            stats["kept"] += 1
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir / "candidates.jsonl").open("w", encoding="utf-8") as sink:
        for row in out:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "tweets_read": len(tweets),
        "threads": len(all_threads),
        "funnel": dict(stats),
        "kept_threads": len({r["thread"] for r in out}),
        "by_lang": dict(Counter(r["lang"] for r in out)),
        "by_year": dict(sorted(Counter(r["created"][:4] for r in out).items())),
    }
    (a.out_dir / "candidates.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
