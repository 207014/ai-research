# -*- coding: utf-8 -*-
"""
panel_ws_api.py — 控制面板外挂·传输层（S8，施工图纸 §1/§7）

纯标准库实现（无 websockets 依赖——已实测 dm_venv 无该库）：
  - WS 服务端：手写 RFC6455 握手 + 文本帧编解码（J45 token 鉴权 + J46 ≤1Hz 推送）
  - HTTP API：ThreadingHTTPServer + BaseHTTPRequestHandler，端点 /api/v1/*
  - 可插拔：PANEL_ENABLED=0 / 未调用 start() → 零启动、零推送（模型零依赖）

设计（图纸 §1.1/§1.2/§7）：
  J45：每 WS 连接握手前校验 Authorization: Bearer <token>（复用 PanelWsAuth）
  J46：后台线程 ≤1Hz 聚合状态推给已连接 WS 客户端；无客户端零推送
  API：/api/v1/chat|ask|memory/query|state|action|session，J45 鉴权；
       /action 过 input_occupancy 仲裁（本地用户占用则拒绝/让位，优先级 本地用户>API）

本模块只做传输层：业务状态来自 ControlPanel.aggregator，仲裁来自 InputOccupancy。
"""
import base64
import hashlib
import hmac
import json
import os
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

# ---------------------------------------------------------------- 常量
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
DEFAULT_HOST = "127.0.0.1"     # 仅 localhost（图纸 §1.1 红线：不对外网开放）
DEFAULT_PORT = 8765             # 面板 WS/HTTP 端口
PUSH_INTERVAL_S = 1.0           # J46 ≤1Hz 聚合推送
MAX_PAYLOAD = 1 << 20           # 1MB 帧上限（防滥用）

PANEL_ENABLED = os.environ.get("PANEL_ENABLED", "1") not in ("0", "false", "False")


# ---------------------------------------------------------------- 工具
def _sha1_b64(data: bytes) -> str:
    return base64.b64encode(hashlib.sha1(data).digest()).decode()


def encode_frame(payload: bytes) -> bytes:
    """服务端→客户端文本帧（无掩码）。"""
    header = bytearray()
    n = len(payload)
    if n < 126:
        header.append(0x81 | 0x80)      # FIN + text + (服务端无掩码位在长度字节)
        header.append(n)
    elif n < 65536:
        header.append(0x81 | 0x80)
        header.append(126)
        header += struct.pack(">H", n)
    else:
        header.append(0x81 | 0x80)
        header.append(127)
        header += struct.pack(">Q", n)
    return bytes(header) + payload


def decode_frame(raw: bytes) -> Optional[bytes]:
    """解析客户端帧（最小实现：单帧 FIN、text/binary，支持掩码）。返回 payload。"""
    if len(raw) < 2:
        return None
    b0, b1 = raw[0], raw[1]
    fin = (b0 >> 7) & 1
    opcode = b0 & 0x0F
    masked = (b1 >> 7) & 1
    n = b1 & 0x7F
    off = 2
    if n == 126:
        if len(raw) < 4:
            return None
        n = struct.unpack(">H", raw[2:4])[0]
        off = 4
    elif n == 127:
        if len(raw) < 10:
            return None
        n = struct.unpack(">Q", raw[2:10])[0]
        off = 10
    if n > MAX_PAYLOAD:
        return None
    mask_key = b""
    if masked:
        mask_key = raw[off:off + 4]
        off += 4
    payload = raw[off:off + n]
    if masked and len(mask_key) == 4:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    if opcode == 0x8:      # close
        return b"__CLOSE__"
    if not fin:
        return None        # 分片不处理（面板指令单帧足够）
    return payload


# ---------------------------------------------------------------- 客户端会话
class WsClient:
    """一个已连接 WS 客户端（鉴权后进入推送列表）。"""

    def __init__(self, sock: socket.socket, session_id: str, peer: str):
        self.sock = sock
        self.session_id = session_id
        self.peer = peer
        self.closed = False
        self.lock = threading.Lock()

    def send_text(self, text: str) -> bool:
        if self.closed:
            return False
        try:
            with self.lock:
                self.sock.sendall(encode_frame(text.encode("utf-8")))
            return True
        except OSError:
            self.closed = True
            return False

    def close(self):
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------- WS 服务
class PanelWsServer:
    """面板 WS 服务端（J45 鉴权 + J46 推送通道建立）。"""

    def __init__(self, auth, aggregator, occupancy, host=DEFAULT_HOST,
                 port=DEFAULT_PORT, push_interval_s=PUSH_INTERVAL_S,
                 allowed_origins=None):
        self.auth = auth
        self.aggregator = aggregator
        self.occupancy = occupancy
        self.host = host
        self.port = port
        self.push_interval_s = max(push_interval_s, 0.95)   # ≤1Hz 硬约束（J46 铁律）
        self.allowed_origins = allowed_origins or [
            "http://127.0.0.1:60568", "http://localhost:60568",
        ]
        self.clients: list[WsClient] = []
        self.clients_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._push_thread: Optional[threading.Thread] = None
        self._accept_sock: Optional[socket.socket] = None

    # ---------- 生命周期 ----------
    def start(self):
        """启动接受线程 + 推送线程（后台，不占主环）。"""
        if not PANEL_ENABLED:
            return False
        self._stop.clear()
        self._accept_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._accept_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._accept_sock.bind((self.host, self.port))
        self._accept_sock.listen(8)
        self._accept_sock.settimeout(0.5)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        self._push_thread = threading.Thread(target=self._push_loop, daemon=True)
        self._push_thread.start()
        return True

    def stop(self):
        self._stop.set()
        try:
            if self._accept_sock:
                self._accept_sock.close()
        except OSError:
            pass
        with self.clients_lock:
            for c in self.clients:
                c.close()
            self.clients.clear()
        # 等接受线程退出（最多 1.5s：accept 超时 0.5s 内应退出）
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._push_thread is not None:
            self._push_thread.join(timeout=1.5)

    @property
    def is_running(self) -> bool:
        return (self._thread is not None and self._thread.is_alive()
                and not self._stop.is_set())

    # ---------- 接受连接（握手 + J45 鉴权） ----------
    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                conn, addr = self._accept_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.5)
            t = threading.Thread(target=self._handle_conn, args=(conn, addr),
                                 daemon=True)
            t.start()

    def _handle_conn(self, conn, addr):
        try:
            req = self._read_http_head(conn)
            if not req:
                conn.close()
                return
            if not self._ws_handshake(conn, req, addr):
                # 非 WS 升级请求（HTTP 探测）→ 简单拒绝
                conn.close()
                return
        except OSError:
            conn.close()

    def _read_http_head(self, conn, max_bytes=8192) -> Optional[dict]:
        data = b""
        while b"\r\n\r\n" not in data and len(data) < max_bytes:
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                return None
            except OSError:
                return None
            if not chunk:
                return None
            data += chunk
        head = data.split(b"\r\n\r\n", 1)[0].decode("utf-8", "replace")
        lines = head.split("\r\n")
        if not lines:
            return None
        headers = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        return {"method": lines[0].split(" ")[0] if lines[0] else "",
                "headers": headers}

    def _ws_handshake(self, conn, req, addr=None) -> bool:
        headers = req["headers"]
        # J45 鉴权：Authorization: Bearer <token>
        auth_hdr = headers.get("authorization", headers.get("sec-websocket-protocol", ""))
        token = ""
        if auth_hdr.startswith("Bearer "):
            token = auth_hdr[7:]
        if not token or self.auth.authenticate(token, "ws") is None:
            self._send_http(conn, 401, "Unauthorized: bad token")
            return False
        # Origin 校验
        origin = headers.get("origin", "")
        if origin and not self.auth.check_origin(origin):
            self._send_http(conn, 403, "Forbidden: origin")
            return False
        key = headers.get("sec-websocket-key", "")
        if not key:
            self._send_http(conn, 400, "Bad Request")
            return False
        accept = _sha1_b64((key + WS_GUID).encode())
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        )
        conn.sendall(resp.encode())
        session_id = self.auth.authenticate(token, "ws")
        client = WsClient(conn, session_id or "", str(addr))
        with self.clients_lock:
            self.clients.append(client)
        # 会话建立后推一帧初始状态（J46），然后进入推送线程循环
        self._push_to(client)
        self._read_loop(client)
        with self.clients_lock:
            if client in self.clients:
                self.clients.remove(client)
        client.close()

    def _read_loop(self, client: WsClient):
        """读客户端指令帧（J46 指令通道；保活/close 处理）。"""
        client.sock.settimeout(1.0)
        buf = b""
        while not self._stop.is_set() and not client.closed:
            try:
                chunk = client.sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            payload = decode_frame(buf)
            if payload is None:
                # 不完整帧，留待下次；若超限则断开
                if len(buf) > MAX_PAYLOAD:
                    break
                continue
            buf = b""
            if payload == b"__CLOSE__":
                break
            # 客户端指令（ping/文本）——本版仅响应 ping 帧保活
            if payload.startswith(b"ping"):
                try:
                    client.sock.sendall(encode_frame(b"pong"))
                except OSError:
                    break

    # ---------- J46 推送（≤1Hz 聚合，后台线程） ----------
    def _push_loop(self):
        last_push = 0.0
        while not self._stop.is_set():
            now = time.time()
            with self.clients_lock:
                n = len(self.clients)
            if n > 0 and (now - last_push) >= self.push_interval_s:
                last_push = now
                self._push_all()
            time.sleep(0.05)

    def _push_all(self):
        state = self.build_push_payload()
        with self.clients_lock:
            for c in list(self.clients):
                c.send_text(state)

    def _push_to(self, client: WsClient):
        client.send_text(self.build_push_payload())

    def build_push_payload(self) -> str:
        """J46 聚合状态 JSON（含 J70 主动度量/主环耗时/记忆计数/仲裁快照）。"""
        s = self.aggregator.aggregate()
        occ = self.occupancy.occupancy_report() if self.occupancy else {}
        d = {
            "type": "J46_state",
            "ts_ms": int(time.time() * 1000),
            "panel": {
                "F": s.F,
                "mood": s.mood,
                "confidence": s.confidence,
                "drive_bars": s.drive_bars,
                "state_rep": s.state_rep_thumb,
            },
            "J70": self.aggregator.get_j70_snapshot(),      # 主动度量（存在时）
            "main_loop_ms": self.aggregator.get_main_loop_ms(),
            "memory_counts": self.aggregator.get_memory_counts(),
            "occupancy": occ,
        }
        return json.dumps(d, ensure_ascii=False)

    def _send_http(self, conn, code: int, text: str):
        reason = {200: "OK", 400: "Bad Request", 401: "Unauthorized",
                  403: "Forbidden"}.get(code, "Error")
        body = text.encode()
        resp = (
            f"HTTP/1.1 {code} {reason}\r\n"
            "Content-Type: text/plain; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n"
            "\r\n"
        )
        try:
            conn.sendall(resp.encode() + body)
        except OSError:
            pass


# ---------------------------------------------------------------- HTTP API
def make_api_handler(auth, aggregator, occupancy, panel):
    """构造 /api/v1/* HTTP 处理器（闭包注入依赖，便于测试）。"""

    class PanelApiHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass                       # 静默访问日志（后台服务）

        # ---- J45 鉴权 ----
        def _check_auth(self) -> bool:
            hdr = self.headers.get("Authorization", "")
            token = hdr[7:] if hdr.startswith("Bearer ") else ""
            if not token or auth.authenticate(token, "api") is None:
                self._json(401, {"error": "unauthorized"})
                return False
            return True

        def _json(self, code: int, data: dict):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0 or n > MAX_PAYLOAD:
                    return {}
                raw = self.rfile.read(n)
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        # ---- 端点 ----
        def do_GET(self):
            if self.path.rstrip("/") == "/api/v1/state":
                if not self._check_auth():
                    return
                s = aggregator.aggregate()
                self._json(200, {
                    "state": {
                        "F": s.F, "mood": s.mood, "confidence": s.confidence,
                        "drive_bars": s.drive_bars,
                        "state_rep": s.state_rep_thumb,
                    },
                    "J70": aggregator.get_j70_snapshot(),
                    "main_loop_ms": aggregator.get_main_loop_ms(),
                    "memory_counts": aggregator.get_memory_counts(),
                    "occupancy": occupancy.occupancy_report()
                    if occupancy else {},
                })
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._check_auth():
                return
            data = self._read_json()
            path = self.path.rstrip("/")
            if path == "/api/v1/chat" or path == "/api/v1/ask":
                self._json(200, {"reply": "[stub] 对话/问答已入队（J39 收件箱）",
                                 "queued": True})
            elif path == "/api/v1/memory/query":
                self._json(200, {"hits": [], "note": "[stub] J58 三路检索就绪"})
            elif path == "/api/v1/action":
                self._handle_action(data)
            elif path == "/api/v1/session":
                self._json(200, {"session": "stub-session", "ok": True})
            else:
                self._json(404, {"error": "not found"})

        def do_DELETE(self):
            if self.path.rstrip("/") == "/api/v1/session":
                if not self._check_auth():
                    return
                self._json(200, {"session": "closed", "ok": True})
            else:
                self._json(404, {"error": "not found"})

        def _handle_action(self, data: dict):
            """/action 受仲裁约束：本地用户占用 → 拒绝/让位（本地用户 > API）。"""
            if occupancy is None:
                self._json(200, {"action": data.get("action", ""),
                                 "status": "acknowledged",
                                 "arbitration": "no-occupancy-module"})
                return
            rep = occupancy.occupancy_report()
            if rep["occupied"]:
                # 本地用户占用 → 让位（优先级 本地用户 > API）
                self._json(409, {
                    "error": "user_occupied",
                    "action": data.get("action", ""),
                    "status": "yielded",          # 让位
                    "arbitration": rep,
                })
            elif rep["mode"] == "disabled":
                self._json(403, {
                    "error": "action_disabled",
                    "status": "rejected",
                    "arbitration": rep,
                })
            else:
                self._json(200, {
                    "action": data.get("action", ""),
                    "status": "acknowledged",
                    "arbitration": rep,
                })

    return PanelApiHandler


class PanelApiServer:
    """HTTP API 服务（独立外挂，不依赖面板 WS；PANEL_ENABLED=0 不启动）。"""

    def __init__(self, auth, aggregator, occupancy, port=DEFAULT_PORT + 1):
        self.auth = auth
        self.aggregator = aggregator
        self.occupancy = occupancy
        self.port = port
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if not PANEL_ENABLED:
            return False
        handler = make_api_handler(self.auth, self.aggregator,
                                   self.occupancy, None)
        self._httpd = ThreadingHTTPServer(
            (DEFAULT_HOST, self.port), handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True)
        self._thread.start()
        return True

    def stop(self):
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()


def start_services(auth, aggregator, occupancy,
                   host=DEFAULT_HOST, ws_port=DEFAULT_PORT,
                   api_port=DEFAULT_PORT + 1) -> dict:
    """启动 WS + API 外挂服务。返回 {ws_server, api_server}。
    PANEL_ENABLED=0 时两者都不启动（可插拔）。
    """
    ws = PanelWsServer(auth, aggregator, occupancy, host=host, port=ws_port)
    api = PanelApiServer(auth, aggregator, occupancy, port=api_port)
    ws_ok = ws.start()
    api_ok = api.start()
    return {"ws_server": ws, "api_server": api,
            "ws_running": ws_ok, "api_running": api_ok}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("[TEST] panel_ws_api 传输层自测（最小冒烟）")
    print("  PANEL_ENABLED =", PANEL_ENABLED)
    print("  工具自测: encode/decode frame")
    txt = "hello 面板"
    frame = encode_frame(txt.encode())
    back = decode_frame(frame)
    print("  encode→decode:", back.decode() if back else None)
    assert back and back.decode() == txt
    print("[PASS] 帧编解码 OK")
    print("DONE")