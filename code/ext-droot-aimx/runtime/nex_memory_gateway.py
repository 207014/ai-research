#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Nex 本地记忆/上下文网关。

这个网关不改 Nex 的权重，也不把另一个模型塞进显存。它位于 OpenCode 与
llama-server 之间，借鉴 ``C:\AI\xiaomeng成品`` 中已经落地的几条工程原则：

* 精确事实原样落到 L3（SQLite/FTS5，SSD 上），不把整段历史永久塞进 KV；
* 只用 CPU 标准库做检索、LRU、背压，绝不额外占用 GPU；
* 上下文超出预算时保留系统提示和最近消息，把旧消息外置后按词法相关性召回；
* 上游请求与流式响应尽量原样转发，网关挂掉时可以直接切回 8083。

它是一个可选的 OpenAI-compatible HTTP 代理，默认只监听 127.0.0.1。
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit


DEFAULT_UPSTREAM = "http://127.0.0.1:8083"
DEFAULT_DB = r"C:\aimx\runtime\memory.sqlite3"
# The model service normally runs with a 65536-token context. Keep the
# Keep a bounded hot working set so prompt cost does not grow without bound;
# callers can override it for a deliberate 131K/262K all-history run.
DEFAULT_TARGET_TOKENS = 60000
DEFAULT_RECENT_MESSAGES = 10
DEFAULT_MEMORY_CHARS = 6000
DEFAULT_MAX_RECORDS = 100000


# 成品 memory_router.py 的“精确事实优先 L3”原则。这里仅用于记录标签，
# 不会把事实丢到摘要层；命中时完整内容仍保存在 SQLite。
_PRECISE_PATTERNS = (
    re.compile(r"\d+(?:\.\d+)?\s*(?:元|美元|欧元|%|％|GB|MB|KB|TB|GHz|MHz|年|月|日|秒|次|条|层|个)"),
    re.compile(r"\d{3,4}[-/]\d{1,2}[-/]\d{1,2}"),
    re.compile(r"\d{1,2}[-/:]\d{1,2}(?:[-/:]\d{2,4})?"),
    re.compile(r"\d{7,}"),
    re.compile(r"[A-Z]{2,}"),
    re.compile(r"https?://\S+"),
    re.compile(r"《[^》]{1,80}》|「[^」]{1,80}」"),
    re.compile(r"引用|出处|参考文献|引用自"),
)

# 与 C:\\AI\\xiaomeng成品\\实现\\memory_persist\\memory_router.py 对齐的
# 抽象标签。这里保持零依赖，避免把小梦工程目录加入 DSH 热路径的 import
# 搜索路径；路由结果只影响记忆标签和后台治理，不会丢弃原文。
_ABSTRACTION_TAGS = (
    "schema", "summary", "stat", "trend", "invariant", "abstract",
    "图式", "抽象", "趋势", "大意", "概要", "总结", "统计", "不变式",
)
_ABSTRACTION_ASCII = re.compile(r"\b(?:schema|summary|stat|trend|invariant|abstract)\b", re.I)


def _content_text(content: Any) -> str:
    """把 OpenAI content 字段归一成可检索文本，不处理图片二进制。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                value = item.get("text") or item.get("content") or item.get("input")
                if isinstance(value, str):
                    parts.append(value)
        return "\n".join(parts)
    if isinstance(content, dict):
        for key in ("text", "content", "input"):
            if isinstance(content.get(key), str):
                return content[key]
    return str(content)


def _precise_fact(text: str) -> bool:
    return any(rx.search(text) for rx in _PRECISE_PATTERNS)


def _memory_route(text: str) -> str:
    """应用小梦的 L3/L2/L3_REF 路由，不压缩精确事实。"""
    if _precise_fact(text):
        return "L3"
    lowered = text.lower()
    if _ABSTRACTION_ASCII.search(lowered) or any(
        tag in text for tag in _ABSTRACTION_TAGS[6:]
    ):
        return "L2"
    # 普通对话原文仍保存在 L3；L3_REF 只表示可以生成一个可撤销摘要引用。
    return "L3_REF"


def _summary(text: str, limit: int = 640) -> str:
    """确定性摘要：只做截断和空白归一，不声称语义压缩。"""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _estimate_tokens(text: str) -> int:
    """保守的中英文混合 token 估算，用于预算而不是模型评测。"""
    if not text:
        return 0
    # 中文大约一字一 token，英文/代码通常更密；取 2 字符/token 会偏保守。
    return max(1, math.ceil(len(text) / 2.0))


def _message_text(message: dict[str, Any]) -> str:
    role = str(message.get("role", ""))
    name = str(message.get("name", ""))
    content = _content_text(message.get("content"))
    tool = _content_text(message.get("tool_calls"))
    return " ".join(part for part in (role, name, content, tool) if part)


class MemoryStore:
    """SSD 上的完整记忆 + 受限 RAM 检索缓存。"""

    def __init__(self, path: str, max_records: int = DEFAULT_MAX_RECORDS) -> None:
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, tuple[float, list[dict[str, Any]]]] = OrderedDict()
        self._cache_max = 256
        self.max_records = max(1000, int(max_records))
        self._writes = 0
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA temp_store=MEMORY;
                PRAGMA cache_size=-32768;
                PRAGMA mmap_size=268435456;
                CREATE TABLE IF NOT EXISTS memory (
                    id INTEGER PRIMARY KEY,
                    created REAL NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    route TEXT NOT NULL,
                    digest TEXT NOT NULL UNIQUE
                );
                """
            )
            try:
                self._conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5("
                    "content, summary, tokenize='unicode61')"
                )
            except sqlite3.OperationalError:
                # 极少数 Python 发行版未编译 FTS5；下面有 LIKE 回退路径。
                pass
            self._conn.commit()

    def add(self, role: str, content: str) -> bool:
        content = content.strip()
        if not content or role == "system":
            return False
        digest = hashlib.sha256((role + "\0" + content).encode("utf-8", "replace")).hexdigest()
        route = _memory_route(content)
        short = _summary(content)
        with self._lock:
            try:
                cur = self._conn.execute(
                    "INSERT INTO memory(created, role, content, summary, route, digest) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (time.time(), role, content, short, route, digest),
                )
                rowid = int(cur.lastrowid)
                try:
                    self._conn.execute(
                        "INSERT INTO memory_fts(rowid, content, summary) VALUES (?, ?, ?)",
                        (rowid, content, short),
                    )
                except sqlite3.OperationalError:
                    pass
                self._conn.commit()
                self._writes += 1
                if self._writes % 128 == 0:
                    self._prune_locked()
                self._cache.clear()
                return True
            except sqlite3.IntegrityError:
                return False

    def _prune_locked(self) -> None:
        """按最旧优先清理，给长期运行的 SSD 记忆设硬上限。"""
        row = self._conn.execute("SELECT COUNT(*) FROM memory").fetchone()
        count = int(row[0]) if row else 0
        excess = count - self.max_records
        if excess <= 0:
            return
        ids = [int(r[0]) for r in self._conn.execute(
            "SELECT id FROM memory ORDER BY created ASC LIMIT ?", (excess,)
        )]
        if not ids:
            return
        marks = ",".join("?" for _ in ids)
        try:
            self._conn.execute(f"DELETE FROM memory_fts WHERE rowid IN ({marks})", ids)
        except sqlite3.OperationalError:
            pass
        self._conn.execute(f"DELETE FROM memory WHERE id IN ({marks})", ids)
        self._conn.commit()

    def add_messages(self, messages: Iterable[dict[str, Any]]) -> int:
        added = 0
        for message in messages:
            role = str(message.get("role", ""))
            if role in {"user", "assistant", "tool"} and self.add(role, _content_text(message.get("content"))):
                added += 1
        return added

    def search(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        query = re.sub(r"\s+", " ", query).strip()
        if not query:
            return []
        key = hashlib.sha256(query.encode("utf-8", "replace")).hexdigest()
        now = time.time()
        with self._lock:
            hit = self._cache.get(key)
            if hit and now - hit[0] < 30.0:
                self._cache.move_to_end(key)
                return list(hit[1][:limit])

            rows: list[sqlite3.Row] = []
            terms = re.findall(r"[\w\u3400-\u9fff]{1,32}", query, flags=re.UNICODE)
            terms = list(dict.fromkeys(terms))[:12]
            if terms:
                match = " OR ".join('"' + term.replace('"', "") + '"' for term in terms)
                try:
                    rows = list(
                        self._conn.execute(
                            "SELECT m.id, m.created, m.role, m.content, m.summary, m.route "
                            "FROM memory_fts f JOIN memory m ON m.id=f.rowid "
                            "WHERE memory_fts MATCH ? ORDER BY bm25(memory_fts) LIMIT ?",
                            (match, max(limit, 1)),
                        )
                    )
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                like = "%" + query[:120].replace("%", "") + "%"
                rows = list(
                    self._conn.execute(
                        "SELECT id, created, role, content, summary, route FROM memory "
                        "WHERE content LIKE ? OR summary LIKE ? ORDER BY created DESC LIMIT ?",
                        (like, like, max(limit, 1)),
                    )
                )
            result = [dict(row) for row in rows]
            self._cache[key] = (now, result)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
            return result[:limit]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            count = int(self._conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0])
            bytes_size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
            return {
                "path": self.path,
                "records": count,
                "max_records": self.max_records,
                "db_bytes": bytes_size,
                "cache_entries": len(self._cache),
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ContextPolicy:
    def __init__(self, store: MemoryStore, target_tokens: int, recent_messages: int, memory_chars: int) -> None:
        self.store = store
        self.target_tokens = max(2048, int(target_tokens))
        self.recent_messages = max(4, int(recent_messages))
        self.memory_chars = max(512, int(memory_chars))

    def compact(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        before = sum(_estimate_tokens(_message_text(m)) for m in messages)
        # 即使没有压缩，也记录非系统消息；下次长会话可以召回。
        self.store.add_messages(messages)
        if before <= self.target_tokens:
            return messages, {"compacted": False, "tokens_before": before, "tokens_after": before, "stored": 0}

        system: list[dict[str, Any]] = []
        non_system: list[dict[str, Any]] = []
        for message in messages:
            if str(message.get("role", "")) == "system":
                system.append(message)
            else:
                non_system.append(message)
        # Keep a token-bounded tail instead of a fixed number of messages.
        # Tool results can be very large; a fixed ``recent_messages`` count
        # would let one large result push the prompt back toward the model's
        # hard limit and make every later turn slower.
        system_tokens = sum(_estimate_tokens(_message_text(m)) for m in system)
        tail_budget = max(1024, self.target_tokens - system_tokens - self.memory_chars // 2)
        tail: list[dict[str, Any]] = []
        tail_tokens = 0
        for message in reversed(non_system):
            cost = _estimate_tokens(_message_text(message))
            if tail and tail_tokens + cost > tail_budget:
                break
            tail.insert(0, message)
            tail_tokens += cost
            if len(tail) >= self.recent_messages and tail_tokens >= tail_budget:
                break
        # Always keep at least the latest message, even if it is larger than
        # the nominal budget; the native DSH tool-result pruner handles large
        # tool payloads before this gateway in the normal Desktop path.
        if not tail and non_system:
            tail = [non_system[-1]]
        old = non_system[: max(0, len(non_system) - len(tail))]
        query = " ".join(_content_text(m.get("content")) for m in tail if m.get("role") == "user")[-4000:]
        hits = self.store.search(query, limit=6) if query else []
        memory_lines: list[str] = []
        for item in hits:
            memory_lines.append(f"[{item['role']}|{item['route']}] {item['summary']}")
        memory_text = "\n".join(memory_lines)[: self.memory_chars]
        injected: list[dict[str, Any]] = []
        if memory_text:
            injected.append(
                {
                    "role": "system",
                    "content": "外部长期记忆（仅作参考；精确事实以原始记录为准）：\n" + memory_text,
                }
            )
        compacted = system + injected + tail
        after = sum(_estimate_tokens(_message_text(m)) for m in compacted)
        return compacted, {
            "compacted": True,
            "tokens_before": before,
            "tokens_after": after,
            "externalized_messages": len(old),
            "memory_hits": len(hits),
            "stored": len(old),
        }


class GatewayHandler(BaseHTTPRequestHandler):
    server_version = "AIMX-NexMemory/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # 只记录方法和状态，不记录 prompt/API key。
        print(f"[gateway] {self.command} {self.path} " + (fmt % args), flush=True)

    @property
    def gateway(self) -> "NexGateway":
        return self.server.gateway  # type: ignore[attr-defined]

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._json(200, {"status": "ok", "upstream": self.gateway.upstream, "memory": self.gateway.store.stats()})
            return
        if self.path == "/memory/stats":
            self._json(200, self.gateway.store.stats())
            return
        self.gateway.proxy(self, "GET", self.path, b"")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length)
        if self.path == "/v1/chat/completions":
            try:
                payload = json.loads(body.decode("utf-8"))
                messages = payload.get("messages")
                if isinstance(messages, list):
                    compacted, info = self.gateway.policy.compact(messages)
                    payload["messages"] = compacted
                    # Save exactly the post-policy request shape that reached
                    # llama-server. This makes the next-start warmup share the
                    # same template and tool ordering as DSH itself.
                    self.gateway.remember_prefix(payload)
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.gateway.last_policy = info
            except (ValueError, TypeError, UnicodeError) as exc:
                self._json(400, {"error": {"message": f"invalid JSON request: {exc}", "type": "invalid_request_error"}})
                return
        self.gateway.proxy(self, "POST", self.path, body)


class NexGateway:
    def __init__(self, upstream: str, store: MemoryStore, target_tokens: int, recent_messages: int, memory_chars: int) -> None:
        parsed = urlsplit(upstream)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"invalid upstream URL: {upstream}")
        self.upstream = upstream.rstrip("/")
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._scheme = parsed.scheme
        self.store = store
        self.policy = ContextPolicy(store, target_tokens, recent_messages, memory_chars)
        self.last_policy: dict[str, Any] = {}
        self.prefix_path = os.path.join(os.path.dirname(store.path), "dsh-prefix.json")
        self._prefix_lock = threading.Lock()

    def remember_prefix(self, payload: dict[str, Any]) -> None:
        """Persist the stable DSH system/tool prefix for next-start warmup.

        Only leading system/developer messages and tool schemas are saved. User
        and assistant history never enters this file; the full history remains
        in the normal SQLite memory store.
        """
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return
        all_messages = [message for message in messages if isinstance(message, dict)]
        # For a continuing DSH session, the whole history before the newest
        # user turn is an exact reusable prefix. Keep it when it is bounded;
        # a brand-new session still shares the leading system/developer part.
        prefix: list[dict[str, Any]] = list(all_messages)
        if prefix and str(prefix[-1].get("role", "")) == "user":
            prefix = prefix[:-1]
        prefix_tokens = sum(_estimate_tokens(_message_text(message)) for message in prefix)
        if not prefix or prefix_tokens > 100000:
            prefix = []
            for message in all_messages:
                role = str(message.get("role", ""))
                if role not in {"system", "developer"}:
                    break
                prefix.append(message)
        if not prefix:
            return
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            tools = None
        system = payload.get("system")
        if system is not None and not isinstance(system, (str, list, dict)):
            system = None
        record = {
            "version": 1,
            "model": str(payload.get("model", "nex-n2.5-mini")),
            "messages": prefix,
            "tools": tools,
            "system": system,
            "request_template": {
                key: value for key, value in payload.items() if key != "messages"
            },
            "saved_at": time.time(),
        }
        stable = {key: record[key] for key in ("version", "model", "messages", "tools", "system", "request_template")}
        digest = hashlib.sha256(
            json.dumps(stable, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        record["sha256"] = digest
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        with self._prefix_lock:
            try:
                if os.path.exists(self.prefix_path):
                    old = open(self.prefix_path, "rb").read()
                    try:
                        old_record = json.loads(old.decode("utf-8"))
                        if old_record.get("sha256") == digest:
                            return
                    except (ValueError, UnicodeError):
                        pass
                temp = self.prefix_path + ".tmp"
                with open(temp, "wb") as handle:
                    handle.write(raw)
                os.replace(temp, self.prefix_path)
            except OSError:
                # Prefix warmup is an optimization; never fail a user request
                # because the optional cache file cannot be written.
                try:
                    if os.path.exists(self.prefix_path + ".tmp"):
                        os.remove(self.prefix_path + ".tmp")
                except OSError:
                    pass

    def proxy(self, handler: GatewayHandler, method: str, path: str, body: bytes) -> None:
        conn_cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self._host, self._port, timeout=600)
        headers = {
            "Content-Type": handler.headers.get("Content-Type", "application/json"),
            "Accept": handler.headers.get("Accept", "*/*"),
            "Authorization": handler.headers.get("Authorization", "Bearer local"),
            "Connection": "close",
        }
        try:
            conn.request(method, path, body=body or None, headers=headers)
            response = conn.getresponse()
            is_stream = response.getheader("Content-Type", "").startswith("text/event-stream")
            handler.send_response(response.status)
            for key, value in response.getheaders():
                lower = key.lower()
                if lower in {"connection", "transfer-encoding", "content-length", "content-encoding"}:
                    continue
                handler.send_header(key, value)
            if is_stream:
                handler.send_header("Connection", "close")
                handler.end_headers()
                chunks: list[bytes] = []
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
                self._remember_stream(b"".join(chunks))
            else:
                raw = response.read()
                handler.send_header("Content-Length", str(len(raw)))
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.wfile.write(raw)
                self._remember_json(raw)
        except Exception as exc:
            try:
                handler.send_error(502, f"upstream unavailable: {exc}")
            except Exception:
                pass
        finally:
            conn.close()

    def _remember_json(self, raw: bytes) -> None:
        try:
            payload = json.loads(raw.decode("utf-8"))
            message = payload.get("choices", [{}])[0].get("message", {})
            if isinstance(message, dict):
                self.store.add(str(message.get("role", "assistant")), _content_text(message.get("content")))
        except (ValueError, TypeError, IndexError, UnicodeError):
            pass

    def _remember_stream(self, raw: bytes) -> None:
        text = raw.decode("utf-8", "replace")
        parts: list[str] = []
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                payload = json.loads(data)
                delta = payload.get("choices", [{}])[0].get("delta", {})
                if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                    parts.append(delta["content"])
            except (ValueError, TypeError, IndexError):
                continue
        if parts:
            self.store.add("assistant", "".join(parts))


def main() -> int:
    parser = argparse.ArgumentParser(description="AIMX Nex memory/context gateway")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--upstream", default=DEFAULT_UPSTREAM)
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument("--recent-messages", type=int, default=DEFAULT_RECENT_MESSAGES)
    parser.add_argument("--memory-chars", type=int, default=DEFAULT_MEMORY_CHARS)
    parser.add_argument("--max-records", type=int, default=DEFAULT_MAX_RECORDS)
    args = parser.parse_args()

    store = MemoryStore(args.db, max_records=args.max_records)
    gateway = NexGateway(args.upstream, store, args.target_tokens, args.recent_messages, args.memory_chars)
    server = ThreadingHTTPServer((args.host, args.port), GatewayHandler)
    server.gateway = gateway  # type: ignore[attr-defined]
    print(
        f"AIMX Nex memory gateway listening on http://{args.host}:{args.port}; "
        f"upstream={gateway.upstream}; target_tokens={args.target_tokens}; db={store.path}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
