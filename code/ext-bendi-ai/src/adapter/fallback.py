# -*- coding: utf-8 -*-
"""Fallback 规则（D9 §5 唯一定义）。
失败 → 同一 Brain 最多试 4 次（初次 + 重试 3 次），按 backoff 睡眠 → 切 fallback_to → 全挂则 BrainUnavailableError。
"""
import time

from brain import BrainUnavailableError

RETRY_BACKOFF = (1.0, 2.0, 4.0)
MAX_ATTEMPTS = 4


def generate_with_fallback(request, primary, registry=None,
                           backoff=None, sleep=time.sleep):
    if backoff is None:
        backoff = RETRY_BACKOFF
    registry = registry or {}
    trail = []
    seen = set()
    current = primary
    while current is not None:
        name = getattr(getattr(current, "manifest", None), "name", "?")
        if name in seen:
            trail.append((name, "环路"))
            break
        seen.add(name)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return current.generate(request)
            except BrainUnavailableError as e:
                trail.append((name, attempt, str(e)[:160]))
                if attempt < MAX_ATTEMPTS:
                    delay = backoff[attempt - 1] if attempt - 1 < len(backoff) else backoff[-1]
                    sleep(delay)
        nxt = getattr(getattr(current, "manifest", None), "fallback_to", None)
        current = registry.get(nxt) if nxt else None
        if current is None and nxt:
            trail.append((nxt, "未注册"))
    raise BrainUnavailableError("全部 Brain 不可用: " + str(trail)[:500], trail=trail)
