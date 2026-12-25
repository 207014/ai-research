#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Warm the last known DSH system/tool prefix into llama-server's KV cache."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request


PREFIX = os.path.join(r"C:\aimx", "runtime", "dsh-prefix.json")
UPSTREAM = "http://127.0.0.1:8083"


def request(path: str, body: bytes | None = None, timeout: int = 15) -> bytes:
    req = urllib.request.Request(
        UPSTREAM + path,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def main() -> int:
    try:
        with open(PREFIX, "r", encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError, UnicodeError):
        return 0
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return 0
    # A warmup is useful only for a recent prefix. This avoids surprising work
    # after a profile has changed completely.
    if time.time() - float(record.get("saved_at", 0)) > 14 * 86400:
        return 0
    for _ in range(40):
        try:
            if b'"status":"ok"' not in request("/health"):
                time.sleep(1)
                continue
            break
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    else:
        return 0
    body = dict(record.get("request_template") or {})
    body["model"] = record.get("model", body.get("model", "nex-n2.5-mini"))
    body["messages"] = messages + [{"role": "user", "content": "AIMX prefix warmup. Reply with one token."}]
    body.pop("max_tokens", None)
    body.pop("max_completion_tokens", None)
    body.pop("stream_options", None)
    # Match whichever OpenAI-compatible limit field the provider used while
    # making the warmup itself strictly one token.
    body["max_completion_tokens"] = 1
    body["temperature"] = 0
    body["stream"] = False
    if isinstance(record.get("tools"), list):
        body["tools"] = record["tools"]
    if record.get("system") is not None:
        body["system"] = record["system"]
    try:
        request("/v1/chat/completions", json.dumps(body, ensure_ascii=False).encode("utf-8"), timeout=900)
    except (OSError, urllib.error.URLError):
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
