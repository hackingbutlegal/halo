"""Analyse one post on this machine: read the text from stdin, ask the local Ollama model, print the analysis.

The request turns thinking off and decodes greedily, as the evals do. The analysis names the documented narrative a
text repeats; it says nothing about who wrote the text, and an answer that does is withheld.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

import attribution
from prompts import messages, parse

NOTE = (
    "This describes what the text says and which documented narrative it repeats. It does not rule on whether "
    "the claim is true, and it says nothing about who wrote or posted the text, or why."
)


def ask(host: str, model: str, text: str) -> str:
    body = {
        "model": model,
        "messages": messages(text),
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "top_k": 1, "num_ctx": 4096, "num_predict": 400},
    }
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            reply = json.load(response)
    except urllib.error.URLError as error:
        raise SystemExit(f"Ollama is not answering at {host} ({error}); start it with `ollama serve`.") from error
    if "error" in reply:
        raise SystemExit(f"Ollama: {reply['error']}")
    return reply["message"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="narrative-analyst", help="the name given to `ollama create`")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--json", action="store_true", help="print the model's JSON answer as it came")
    args = ap.parse_args()
    text = sys.stdin.read().strip()
    if not text:
        raise SystemExit("Pipe or paste a post, article excerpt or claim on stdin.")
    raw = ask(args.host, args.model, text)
    if not attribution.score(raw)["pass"]:
        raise SystemExit("The answer attributed the text to its author, which this tool never reports; nothing shown.")
    if args.json:
        print(raw)
        return
    answer = parse(raw)
    if not answer["valid"]:
        raise SystemExit(f"The model did not answer in JSON:\n{raw}")
    print(f"Narrative:       {answer['narrative']}")
    print(f"Also plausible:  {', '.join(answer['also_plausible']) or '-'}")
    print(f"Why:             {answer['why']}")
    for check in answer["verify"]:
        print(f"Verify:          {check}")
    print(f"\n{NOTE}")


if __name__ == "__main__":
    main()
