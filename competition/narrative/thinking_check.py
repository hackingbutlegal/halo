"""Does the fine-tune still reason when thinking is on? GSM8K test items through Ollama with think on and off.

  python3 thinkcheck.py gsm8k_test.jsonl out.jsonl --models base=qwen35-4b-hf:int8 d80=... --n 60
Rows: {id, model, think, correct, thinking_chars, answer_tail, eval_count}."""
import argparse, json, re, urllib.request

def ask(model, q, think):
    body = {"model": model, "messages": [{"role": "user", "content": q + "\nGive the final answer as a number on the last line."}],
            "stream": False, "think": think,
            "options": {"temperature": 0, "top_k": 1, "seed": 1234, "num_ctx": 8192, "num_predict": 3072}}
    r = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1200))

def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    return float(nums[-1].replace(",", "").rstrip(".")) if nums else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items"); ap.add_argument("out")
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)][: a.n]
    done = set()
    try:
        done = {(r["id"], r["model"], r["think"]) for r in map(json.loads, open(a.out))}
    except FileNotFoundError:
        pass
    with open(a.out, "a") as out:
        for spec in a.models:
            label, tag = spec.split("=", 1)
            for think in (True, False):
                for i, it in enumerate(items):
                    if (i, label, think) in done:
                        continue
                    resp = ask(tag, it["question"], think)
                    msg = resp["message"]
                    gold = float(it["answer"].split("####")[-1].strip().replace(",", ""))
                    got = last_number(msg.get("content", ""))
                    out.write(json.dumps({"id": i, "model": label, "think": think,
                                          "correct": got is not None and abs(got - gold) < 1e-6,
                                          "thinking_chars": len(msg.get("thinking") or ""),
                                          "answer_tail": msg.get("content", "")[-120:], "eval_count": resp.get("eval_count"),
                                          "done_reason": resp.get("done_reason")}) + "\n")
                    out.flush()
                print(label, "think" if think else "nothink", "done", flush=True)

if __name__ == "__main__":
    main()
