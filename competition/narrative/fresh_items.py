"""Fresh eval items from EUvsDisinfo cases the training mirror does not hold (standard library only).

--source live reads case pages captured by the Wayback Machine since --since (euvsdisinfo.eu refuses automated
clients) and drops the mirror's case ids; --source pool samples the sealed pool, checking every case against
fresh_pool.sha256. Both label with labeller.py and write items.jsonl (the summaries' schema) and manifest.json.
"""

import argparse
import gzip
import hashlib
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path

import hub
from labeller import label
from textclean import clean_input, language

SEAL = Path(__file__).resolve().with_name("fresh_pool.sha256")
USER_AGENT = "narrative-research/0.1 (research prototype)"
CDX = "http://web.archive.org/cdx/search/cdx"
SNAPSHOT = "http://web.archive.org/web/{ts}id_/{url}"
MIN_REQUEST_INTERVAL_S = 1.0
REAL_PAGE_MIN_BYTES = 15000  # smaller 200 captures are the site's bot-challenge page, not a case
MAX_INPUT_CHARS = 2500
TIMEOUT_S = 60
RETRIES = 3

OFFLINE_HINT = (
    "the Wayback Machine is unreachable ({err}). Sample the sealed pool instead:\n"
    "  python fresh_items.py --source pool --n N --seed S --out DIR"
)


class Fetcher:
    """HTTP GET with a generic User-Agent, at most one request per MIN_REQUEST_INTERVAL_S, retrying 5xx/429."""

    def __init__(self):
        self.last = 0.0
        self.requests = 0

    def get(self, url: str) -> bytes:
        for attempt in range(RETRIES):
            wait = self.last + MIN_REQUEST_INTERVAL_S - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            self.requests += 1
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                    body = r.read()
                return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == RETRIES - 1:
                    raise
                time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == RETRIES - 1:
                    raise ConnectionError(str(getattr(e, "reason", e))) from e
                time.sleep(5 * (attempt + 1))
        raise AssertionError("unreachable")


def list_captures(fetcher: Fetcher, since: date) -> dict[str, tuple[str, str]]:
    """case_id -> (timestamp, url) of its latest real capture since `since`."""
    query = urllib.parse.urlencode(
        {
            "url": "euvsdisinfo.eu/report/*",
            "from": since.strftime("%Y%m%d"),
            "output": "json",
            "fl": "timestamp,original,statuscode,length",
            "filter": "statuscode:200",
        }
    )
    rows = json.loads(fetcher.get(f"{CDX}?{query}"))[1:]
    best: dict[str, tuple[str, str]] = {}
    for ts, url, _, length in rows:
        m = re.search(r"/report/([^/?#]+)/?(?:\?.*)?$", url)
        if not m or not length.isdigit() or int(length) < REAL_PAGE_MIN_BYTES or m.group(1) == "tag":
            continue
        cid = urllib.parse.unquote(m.group(1)).lower()
        if cid not in best or ts > best[cid][0]:
            best[cid] = (ts, url)
    return best


def _text(fragment: str) -> str:
    fragment = re.sub(r"</p>\s*<p[^>]*>", " ", fragment)
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()
    return re.sub(r" ([,.;:!?)])", r"\1", text)


def _section(page: str, cls: str) -> str:
    m = re.search(rf'<div class="{cls}">.*?<div class="b-text">(.*?)</div>', page, re.S)
    return _text(m.group(1)) if m else ""


def _detail(page: str, name: str) -> str:
    m = re.search(rf"<li>\s*{name}:\s*<span>(.*?)</span>", page, re.S)
    return _text(m.group(1)) if m else ""


def parse_case(page: str, case_id: str, link: str) -> dict:
    """Fields of one EUvsDisinfo case page; raises ValueError when the page is not a parseable case."""
    title = re.search(r'<h1 class="b-report__title">\s*<span>DISINFO:</span>(.*?)</h1>', page, re.S)
    if not title:
        raise ValueError("no case title (challenge or error page)")
    tag_block = re.search(r'<h2 class="b-report__keywords-title">Tags:</h2>(.*?)</div>', page, re.S)
    outlets = re.findall(r'class="outlet-group">\s*<a [^>]*>([^<]+)</a>', page)
    pub = _detail(page, "Date of publication")
    case = {
        "case_id": case_id,
        "link": link,
        "title": _text(title.group(1)),
        "summary": _section(page, "b-report__summary"),
        "response": _section(page, "b-report__response"),
        "tags": re.findall(r"<span>([^<]+)</span>", tag_block.group(1)) if tag_block else [],
        "outlet": sorted(set(outlets)),
        "article_language": [s.strip() for s in _detail(page, r"Article language\(s\)").split(",") if s.strip()],
        "publication_date": datetime.strptime(pub, "%B %d, %Y").date().isoformat() if pub else "",
    }
    case["tags"] = [html.unescape(t).strip() for t in case["tags"]]
    missing = [
        k for k in ("title", "summary", "response", "publication_date") if not case[k]
    ]  # some cases carry no tags
    if missing:
        raise ValueError(f"missing {missing}")
    return case


def to_item(case: dict) -> dict:
    """An eval item cleaned and labelled exactly as the summaries set: title + summary through clean_input."""
    lab = label(case)
    title, summary = (re.sub(r"\s+", " ", case[k]).strip() for k in ("title", "summary"))
    text = clean_input(f"{title}. {summary}", case["outlet"])[:MAX_INPUT_CHARS]
    return {
        "id": f"fresh-{case['case_id']}",
        "kind": "narrative",
        "input": text,
        "gold": lab["primary"],
        "gold_all": lab["valid_set"],
        "lang": language(text),
        "source": "fresh",
        "meta": {
            "publication_date": case["publication_date"],
            "link": case["link"],
            "article_language": case["article_language"],
            "sha256": case_hash(case),
        },
    }


def case_hash(case: dict) -> str:
    keys = ("case_id", "title", "summary", "response", "tags", "publication_date")
    return hashlib.sha256(
        json.dumps({k: case[k] for k in keys}, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def load_pool(path: Path) -> list[dict]:
    """The sealed pool's cases; exits when any case differs from its own sha256 or from the seal file."""
    cases = [json.loads(line) for line in path.open(encoding="utf-8")]
    seal = {case_id: digest for digest, case_id in (line.split() for line in SEAL.read_text().splitlines() if line)}
    bad = [c["case_id"] for c in cases if not case_hash(c) == c.get("sha256") == seal.get(c["case_id"])]
    if bad or len(cases) != len(seal):
        sys.exit(
            f"error: the pool does not match {SEAL.name} ({len(bad)} cases differ, {len(cases)} cases for "
            f"{len(seal)} seals); it was altered or is another pool"
        )
    return cases


def harvest(since: date, n: int | None, seed: int, known: set[str], log=print) -> tuple[list[dict], dict]:
    """Live path: up to n parsed post-mirror cases (all of them when n is None) and harvest statistics."""
    fetcher, t0 = Fetcher(), time.monotonic()
    try:
        captures = list_captures(fetcher, since)
    except (ConnectionError, urllib.error.HTTPError, json.JSONDecodeError) as e:
        sys.exit("error: " + OFFLINE_HINT.format(err=e))
    fresh = sorted(cid for cid in captures if cid not in known)
    random.Random(seed).shuffle(fresh)
    log(f"{len(captures)} archived case pages since {since}, {len(fresh)} not in the training mirror")
    cases, failures = [], {}
    for i, cid in enumerate(fresh):
        if n is not None and len(cases) >= n:
            break
        ts, url = captures[cid]
        try:
            page = fetcher.get(SNAPSHOT.format(ts=ts, url=url)).decode("utf-8", "replace")
            cases.append(parse_case(page, cid, url))
        except (ValueError, urllib.error.HTTPError, ConnectionError) as e:
            failures[cid] = str(e)[:120]
        if (i + 1) % 25 == 0:
            log(f"  fetched {i + 1}, parsed {len(cases)}, {time.monotonic() - t0:.0f}s")
    stats = {
        "archived_case_pages": len(captures),
        "not_in_mirror": len(fresh),
        "attempted": len(cases) + len(failures),
        "parsed": len(cases),
        "failures": failures,
        "requests": fetcher.requests,
        "seconds": round(time.monotonic() - t0, 1),
    }
    if n is not None and len(cases) < n:
        log(f"warning: only {len(cases)} fresh cases available (asked for {n}); the archive holds no more")
    return cases, stats


def write_out(out: Path, items: list[dict], manifest: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "items.jsonl").open("w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    manifest["items_sha256"] = hashlib.sha256((out / "items.jsonl").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items to {out / 'items.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["live", "pool"], required=True)
    ap.add_argument(
        "--since",
        type=date.fromisoformat,
        default=date(2025, 7, 16),
        help="live: earliest Wayback capture date (default: the day after the mirror's cutoff)",
    )
    ap.add_argument("--pool", type=Path, help="pool: a local copy of the sealed pool (default: download it)")
    ap.add_argument("--known", type=Path, help="live: the mirror's case ids, one per line (default: download them)")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--build-pool",
        action="store_true",
        help="live: harvest every fresh case and write OUT/cases.jsonl + OUT/fresh_pool.sha256 (a sealed pool)",
    )
    a = ap.parse_args()

    if a.source == "pool":
        pool = a.pool or hub.fetch("fresh_pool")
        cases = load_pool(pool)
        picked = random.Random(a.seed).sample(cases, min(a.n, len(cases)))
        if len(picked) < a.n:
            print(f"warning: pool holds {len(cases)} cases, fewer than --n {a.n}; using all", file=sys.stderr)
        stats = {"pool": str(pool), "pool_size": len(cases)}
    else:
        known_path = a.known or hub.fetch("known_case_ids")
        known = {line.strip().lower() for line in known_path.open() if line.strip()}
        picked, stats = harvest(a.since, None if a.build_pool else a.n, a.seed, known)
        if a.build_pool:
            a.out.mkdir(parents=True, exist_ok=True)
            picked.sort(key=lambda c: (c["publication_date"], c["case_id"]))
            with (a.out / "cases.jsonl").open("w") as f:
                for c in picked:
                    f.write(json.dumps(c | {"sha256": case_hash(c)}, ensure_ascii=False) + "\n")
            (a.out / SEAL.name).write_text("".join(f"{case_hash(c)}  {c['case_id']}\n" for c in picked))
            (a.out / "harvest_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
            print(f"pool: {len(picked)} cases in {stats['seconds']}s ({stats['requests']} requests)")
            return
    items = [to_item(c) for c in picked]
    write_out(
        a.out,
        items,
        {
            "source": a.source,
            "since": str(a.since),
            "n": a.n,
            "seed": a.seed,
            "generated": datetime.now().isoformat(timespec="seconds"),
            **stats,
        },
    )


if __name__ == "__main__":
    main()
