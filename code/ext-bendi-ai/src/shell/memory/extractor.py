# -*- coding: utf-8 -*-
"""事实抽取（D3 §3）：主路径调 Brain（接口，可单测）；离线规则 v1（明确标记，Brain 就位后主用）。
输出事实自带 verdict（FAILED 记录同样入库当负样本）与来源追溯。
"""
import re

KINDS = ("number", "path", "api", "error", "url", "brain")

_PATTERNS = [
    ("url", re.compile(r"https?://[^\s)>\]]+")),
    ("path", re.compile(r"(?:[A-Za-z]:\\[^\s\"']+|/(?:[-\w./]+)(?:\.[A-Za-z0-9]+)?)")),
    ("api", re.compile(r"\b[A-Za-z_][\w.]*\([^()\n]{0,80}\)|\b(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+\/[-\w./{}]+")),
    ("number", re.compile(r"\b\d[\d,.]*\b")),
    ("error", re.compile(r"(?i)(?:error|exception|failed|fail|报错|异常|panic|traceback)[^\n]{0,120}")),
]

EXTRACT_MAX = 200  # S9-v1 上限（防病态输入淹库；顺序确定，不静默偏好）

EXTRACT_PROMPT = (
    "从下面的验证记录原文中抽取精确事实（数字/路径/API/报错/踩坑），"
    "每行一条，格式为 KIND: 内容（KIND 取 number/path/api/error/url/fact 之一），"
    "只输出事实行，不要解释：\n\n{text}\n"
)


def _parse_brain_lines(text):
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", line).strip()
        if not line:
            continue
        m = re.match(r"^(number|path|api|error|url|fact)\s*[:：]\s*(.+)$", line, re.IGNORECASE)
        if m:
            out.append({"kind": m.group(1).lower(), "text": m.group(2).strip()})
        else:
            out.append({"kind": "brain", "text": line})
    return out


def extract_with_brain(record_text, brain):
    raw = brain.generate(EXTRACT_PROMPT.format(text=record_text or ""))
    if isinstance(raw, dict):
        raw = raw.get("text", "")
    return _parse_brain_lines(raw if isinstance(raw, str) else str(raw))


def extract_rules(record_text):
    seen = set()
    out = []
    for kind, rx in _PATTERNS:
        for m in rx.finditer(record_text or ""):
            t = m.group(0).strip()
            if not t or (kind, t) in seen:
                continue
            seen.add((kind, t))
            out.append({"kind": kind, "text": t})
            if len(out) >= EXTRACT_MAX:
                return out
    return out


def extract_from_record(rec, brain=None):
    """D2 记录 → 待入库事实（含 verdict 与来源追溯）。brain 为空走规则 v1。"""
    text = rec.get("raw_output", "") or ""
    if brain is None:
        facts = extract_rules(text)
    else:
        facts = extract_with_brain(text, brain)
    verdict = rec.get("verdict", "VERIFIED")
    return [{"kind": f["kind"], "text": f["text"], "verdict": verdict,
             "source_record_id": rec.get("record_id"),
             "task_id": rec.get("task_id")} for f in facts]
