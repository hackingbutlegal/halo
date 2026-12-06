"""Minimal OpenRouter chat client with a process-local spend guard read from each reply's returned usage.

The key comes from OPENROUTER_API_KEY; nothing here writes it anywhere. ``SpendGuard`` stops new calls once the
summed returned cost reaches its cap; callers persist per-row cost so a resumed run starts from what it spent.
"""

from __future__ import annotations

import os
import re
import threading
import time

import requests

API_URL = "https://openrouter.ai/api/v1/chat/completions"
USER_AGENT = "narrative-dataset/0.2 (research)"


class SpendGuard:
    def __init__(self, max_usd: float, spent: float = 0.0) -> None:
        self.max_usd, self.spent = max_usd, spent
        self._lock = threading.Lock()

    def add(self, cost: float) -> None:
        with self._lock:
            self.spent += cost

    @property
    def exhausted(self) -> bool:
        return self.spent >= self.max_usd


def chat(
    model: str,
    messages: list[dict],
    guard: SpendGuard,
    *,
    temperature: float = 0.0,
    seed: int = 0,
    max_tokens: int = 2000,
    json_mode: bool = False,
    reasoning: str | None = "low",
    retries: int = 4,
    timeout: int = 300,
) -> tuple[str, float]:
    """One completion: (text with any <think> block removed, returned cost in USD). Empty text on failure.

    reasoning: None leaves the provider default, "off" disables it, otherwise an effort level (reasoning excluded).
    """
    if guard.exhausted:
        return "", 0.0
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if reasoning == "off":
        body["reasoning"] = {"enabled": False}
    elif reasoning:
        body["reasoning"] = {"effort": reasoning, "exclude": True}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "User-Agent": USER_AGENT}
    reply: dict = {}
    for attempt in range(retries):
        try:
            reply = requests.post(API_URL, json=body, headers=headers, timeout=timeout).json()
            if reply.get("choices"):
                break
        except (requests.RequestException, ValueError) as error:
            reply = {"error": str(error)}
        time.sleep(3 * (attempt + 1))
    cost = float((reply.get("usage") or {}).get("cost") or 0.0)
    guard.add(cost)
    content = (reply["choices"][0]["message"].get("content") or "") if reply.get("choices") else ""
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip(), cost
