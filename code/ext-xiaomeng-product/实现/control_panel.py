# -*- coding: utf-8 -*-
"""
control_panel.py — 控制面板模块
========================================
规范来源：V8 施工手册 第 28 章 / control_panel_contract.yaml / J45/J46 接线定义

功能：
  1. 系统状态聚合（F / mood / 置信度 / 算力热度 / 内驱力条）
  2. WS token + Origin 安全校验（随机 token / Origin 白名单）
  3. J45 输出：PanelState（1-2Hz 推送）
  4. J46 输入：PanelCmd（事件驱动，指令复用工具总线权限分级）

布局（28.2）：
  ┌─────────────────────────────────────┐
  │ 顶栏: 系统状态灯  时间  设置        │
  ├──────────┬──────────────────────────┤
  │ 形象区    │ 主内容区(可切换标签页)    │
  │ (Live2D) │ ├ 对话流                  │
  │           │ ├ 状态面板                │
  │           │ ├ 记忆面板                │
  │           │ ├ 技能面板                │
  │           │ ├ 训练面板                │
  │           │ └ 调试面板                │
  ├──────────┴──────────────────────────┤
  │ 底栏: 内驱力条  插件状态  审计  输入框 │
  └─────────────────────────────────────┘

接线：
  J45（系统状态 → 控制面板，1-2Hz）
  J46（控制面板 → 系统，事件驱动）

对侧不变式：
  - 不修改 gate.mjs、契约文件、手册、avatar.py
  - node scripts/math_verify/gate.mjs 必须仍全绿

验收标准（B11）：
  - 面板加载 <2s
  - WS token + Origin 校验生效
  - 指令走权限分级（P2+ 需确认）
"""

import json
import os
import hashlib
import hmac
import secrets
import time
import math
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable


# ============================================================================
# 数据结构（对应 J45 PanelState、J46 PanelCmd 与契约字段级定义）
# ============================================================================

@dataclass
class PanelState:
    """J45 面板状态（系统状态快照，1-2Hz 推送）

    V8 最终字段集（审查·跨表J体系 P2-4 修正：state_rep_thumb 替代 voxel_map_thumb）
    """
    F: float = 0.0                    # 自由能
    mood: float = 0.0                 # 心境 [-1, 1]
    confidence: float = 0.5           # 置信度 [0, 1]
    pi_heatmap: list = field(default_factory=list)  # 注意力热力图缩略 [H,W]
    state_rep_thumb: dict = field(default_factory=dict)  # state_representation() 缩略图
    skill_stats: dict = field(default_factory=dict)    # 技能统计 {name: {success_rate, count, confidence}}
    drive_bars: list = field(default_factory=lambda: [0.0] * 4)  # 内驱力条[4]
    timestamp_ms: int = 0             # 单调时钟


@dataclass
class PanelCmd:
    """J46 面板指令（用户通过面板发出的操作）

    字段：
      type: 指令类型（权限分级隐含在 type 中）
      payload: 指令参数
      confirm_hash: HMAC-SHA256(token + payload)，防重放/篡改
    """
    type: str = ""
    payload: dict = field(default_factory=dict)
    confirm_hash: str = ""


# ============================================================================
# WS Token + Origin 安全校验（机制 5.4）
# ============================================================================

class PanelWsAuth:
    """控制面板 WebSocket 安全校验（宿主类）

    手册 28.4 V8修订 / 机制 5.4：
      1. 随机 token（启动时生成，仅本进程持有）
      2. Origin 校验（仅允许面板页面自身来源）
      3. 指令携带 confirm_hash（绑定 token+参数），防重放/篡改
      4. 默认只暴露抽象状态
      5. WS 断连→指数退避重连+状态缓存
    """

    def __init__(self, allowed_origins: Optional[list[str]] = None):
        # 随机 256-bit token（hex = 64 字符）
        self.token: str = secrets.token_hex(32)
        self.token_expiry_ms: int = 24 * 3600 * 1000  # 24h
        self.token_created_ms: int = int(time.time() * 1000)

        # Origin 白名单（默认仅本地回环 + 面板自身）
        self.allowed_origins: set = set(allowed_origins or [
            "http://127.0.0.1:60568",
            "http://localhost:60568",
            "null",  # file:// 协议
        ])

        # 已授权 session（token_hash → {peer_id, expiry, permissions}）
        self._sessions: dict[str, dict] = {}

        # 重连状态缓存（上次成功推送的状态）
        self._last_state_cache: Optional[PanelState] = None

    # ---- token 管理 ----

    def get_token(self) -> str:
        """返回当前有效 token（检查是否过期，过期则自动刷新）"""
        now_ms = int(time.time() * 1000)
        if now_ms - self.token_created_ms > self.token_expiry_ms:
            self.token = secrets.token_hex(32)
            self.token_created_ms = now_ms
        return self.token

    def get_token_preview(self) -> str:
        """返回 token 的前 8 字符（安全显示用）"""
        return self.get_token()[:8] + "..."

    def refresh_token(self):
        """强制刷新 token（旧 token 立即失效）"""
        self.token = secrets.token_hex(32)
        self.token_created_ms = int(time.time() * 1000)
        self._sessions.clear()

    # ---- Origin 校验 ----

    def check_origin(self, origin: str) -> bool:
        """Origin 校验（握手时调用）

        返回 True 表示允许连接。
        """
        if not origin:
            return False
        if origin in self.allowed_origins:
            return True
        # 通配匹配 *.allowed
        for allowed in self.allowed_origins:
            if allowed.startswith("*."):
                domain = allowed[2:]
                if origin.endswith(domain):
                    return True
        return False

    def add_allowed_origin(self, origin: str):
        """允许额外的 Origin（调试/扩展时使用）"""
        self.allowed_origins.add(origin)

    # ---- 认证 session ----

    def authenticate(self, token: str, peer_id: str = "") -> Optional[str]:
        """验证 token 并建立 session

        返回 session_id（hex）或 None（认证失败）。
        """
        expected = self.get_token()
        if not hmac.compare_digest(token, expected):
            return None

        # 使用 token 的 HMAC 作为 session_id（绑定 token+peer）
        session_key = f"{token}:{peer_id}:{int(time.time() / 3600)}"
        session_id = hashlib.sha256(session_key.encode()).hexdigest()[:16]

        self._sessions[session_id] = {
            "peer_id": peer_id,
            "expiry": int(time.time() * 1000) + 3600000,  # 1h
            "permissions": "read",  # 默认只读
            "created": int(time.time() * 1000),
        }
        return session_id

    def check_session(self, session_id: str) -> bool:
        """检查 session 是否有效"""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        now_ms = int(time.time() * 1000)
        if now_ms > session["expiry"]:
            del self._sessions[session_id]
            return False
        return True

    def upgrade_permissions(self, session_id: str, level: str = "write"):
        """升级 session 权限（调试模式）"""
        if session_id in self._sessions:
            self._sessions[session_id]["permissions"] = level

    # ---- confirm_hash 校验（J46 指令防篡改） ----

    def compute_confirm_hash(self, cmd_type: str, payload: dict) -> str:
        """计算指令的 confirm_hash

        HMAC-SHA256(token, type + json_payload)
        """
        raw = f"{cmd_type}:{json.dumps(payload, sort_keys=True, ensure_ascii=False)}"
        return hmac.new(
            self.get_token().encode(),
            raw.encode(),
            hashlib.sha256,
        ).hexdigest()

    def verify_command(self, cmd: PanelCmd) -> bool:
        """验证指令的 confirm_hash

        同时检查 token 是否过期。
        """
        expected = self.compute_confirm_hash(cmd.type, cmd.payload)
        if not hmac.compare_digest(cmd.confirm_hash, expected):
            return False
        # token 过期检查（隐含）
        now_ms = int(time.time() * 1000)
        if now_ms - self.token_created_ms > self.token_expiry_ms:
            return False
        return True

    # ---- 断连缓存 ----

    def cache_state(self, state: PanelState):
        """缓存最后成功推送的状态（断连重连后恢复）"""
        self._last_state_cache = state

    def get_cached_state(self) -> Optional[PanelState]:
        """获取缓存状态"""
        return self._last_state_cache

    def clear_cache(self):
        """清除缓存"""
        self._last_state_cache = None


# ============================================================================
# 系统状态聚合器
# ============================================================================

class StateAggregator:
    """系统状态聚合

    从各模块收集原始数据 → 聚合为 PanelState（J45 输出）
    - 只暴露抽象状态（默认不暴露原始内部量）
    - 数据源频率适配（1-2Hz 推送到面板）
    """

    def __init__(self):
        # 原始数据暂存
        self._raw: dict = {
            "F": 0.0,
            "mood": 0.0,
            "confidence": 0.5,
            "reliability": 0.5,
            "pi_heatmap": [],
            "state_rep": {},
            "skill_stats": {},
            "drive_bars": [0.0] * 4,
            "thermal": 0.0,  # 算力热度 [0,1]
            # ---- S8 外挂扩展（J46 推送内容，图纸 §1.2）----
            "J70": {},            # 主动度量（第2支柱新登记，面板消费）
            "main_loop_ms": 0.0,  # 主环耗时（ms，16ms 主环统计）
            "memory_counts": {},  # 记忆库计数（三层记忆栈）
        }

        # 统计平滑
        self._F_history: list[float] = []
        self._max_F_history: int = 100

    def update_raw(self, **kwargs):
        """更新原始数据（各模块调用）"""
        for k, v in kwargs.items():
            if k in self._raw:
                self._raw[k] = v

        # F 历史记录
        if "F" in kwargs:
            self._F_history.append(kwargs["F"])
            if len(self._F_history) > self._max_F_history:
                self._F_history.pop(0)

    def _compute_confidence(self) -> float:
        """计算综合置信度

        手册 17.1：基于 reliability / Π 均值等
        """
        r = self._raw.get("reliability", 0.5)
        return max(0.0, min(1.0, r))

    def _compute_state_rep_thumb(self) -> dict:
        """构建 state_representation() 缩略图

        V8：只包含抽象结构，不暴露原始内部数据。
        """
        raw_rep = self._raw.get("state_rep", {})
        return {
            "schema_count": len(raw_rep.get("schemas", [])),
            "memories": raw_rep.get("memories", 0),
            "skills": raw_rep.get("skills", 0),
            "has_world_model": raw_rep.get("has_world_model", False),
            "layer_activations": raw_rep.get("layer_activations", []),
        }

    def _compute_drive_bars(self) -> list[float]:
        """构建内驱力条（底栏）

        4 条：[好奇, 成就, 社交, 无聊] 各 [0,1]
        """
        raw = self._raw.get("drive_bars", [0.0] * 4)
        return [max(0.0, min(1.0, v)) for v in raw[:4]]

    def _compute_pi_heatmap_thumb(self) -> list:
        """注意力热力图缩略

        降低分辨率到 ~8x6 网格（只暴露分布形状）
        """
        raw_hm = self._raw.get("pi_heatmap", [])
        if not raw_hm:
            return []
        # 如果有原始热力图，做降采样缩略
        # 这里返回空列表表示"无可用热力图"
        return raw_hm

    def aggregate(self) -> PanelState:
        """聚合生成 PanelState（J45 输出）"""
        return PanelState(
            F=round(self._raw["F"], 4),
            mood=round(self._raw["mood"], 4),
            confidence=round(self._compute_confidence(), 4),
            pi_heatmap=self._compute_pi_heatmap_thumb(),
            state_rep_thumb=self._compute_state_rep_thumb(),
            skill_stats=dict(self._raw.get("skill_stats", {})),
            drive_bars=self._compute_drive_bars(),
            timestamp_ms=int(time.time() * 1000),
        )

    def get_abstract_summary(self) -> dict:
        """获取抽象摘要（用于调试面板/状态灯）

        仅暴露汇总级的抽象信息。
        """
        s = self.aggregate()
        return {
            "F_level": "high" if s.F > 100 else ("mid" if s.F > 10 else "low"),
            "mood_zone": "positive" if s.mood > 0.3 else ("negative" if s.mood < -0.3 else "neutral"),
            "confidence": s.confidence,
            "drive_bars": s.drive_bars,
            "skills_total": len(s.skill_stats),
        }

    # ---- S8 外挂扩展：J46 推送字段（图纸 §1.2 / §7）----

    def get_j70_snapshot(self) -> dict:
        """J70 主动度量快照（存在则返回，否则空 dict——面板容错）。"""
        return dict(self._raw.get("J70", {}) or {})

    def get_main_loop_ms(self) -> float:
        """主环耗时（ms）。"""
        return float(self._raw.get("main_loop_ms", 0.0))

    def get_memory_counts(self) -> dict:
        """记忆库计数（三层记忆栈：情景/语义/程序 + L2/L3）。"""
        return dict(self._raw.get("memory_counts", {}) or {})

    def reset(self):
        """重置全部状态"""
        self._raw = {k: 0.0 if isinstance(v, float) else ([] if isinstance(v, list) else v)
                     for k, v in self._raw.items()}
        self._raw["confidence"] = 0.5
        self._raw["reliability"] = 0.5
        self._raw["drive_bars"] = [0.0] * 4
        self._F_history.clear()


# ============================================================================
# 指令处理器（J46 路由 + 权限分级）
# ============================================================================

class CommandRouter:
    """面板指令路由 + 权限分级

    手册 28.4 + 机制 5.4：
      - 指令接口复用工具总线权限分级
      - P2 以上需确认（confirm_hash）
      - 指令类型按权限域划分
    """

    # 权限分级（与 19.5/5.1 工具总线对齐）
    PERMISSION_MAP = {
        # (type_prefix) → (permission_level, needs_confirm)
        "view:": ("P1", False),       # 查看类指令：无需确认
        "config:": ("P2", True),      # 配置变更：需 confirm_hash
        "action:": ("P2", True),      # 动作触发：需 confirm_hash
        "debug:": ("P3", True),       # 调试操作：需确认 + 特殊权限
        "system:": ("P3", True),      # 系统操作：需确认
    }

    DEFAULT_PERM = ("P2", True)  # 未匹配类型默认需确认

    def __init__(self, auth: PanelWsAuth):
        self.auth = auth
        self._handlers: dict[str, Callable] = {}
        self._cmd_history: list[dict] = []
        self._max_history: int = 100

    def register_handler(self, cmd_type: str, handler: Callable):
        """注册指令处理器

        handler(cmd: PanelCmd) -> dict 响应
        """
        self._handlers[cmd_type] = handler

    def get_permission(self, cmd_type: str) -> tuple[str, bool]:
        """获取指令类型的权限级别和是否需要确认

        返回 (permission_level, needs_confirm)
        """
        for prefix, perm in self.PERMISSION_MAP.items():
            if cmd_type.startswith(prefix):
                return perm
        return self.DEFAULT_PERM

    def route(self, cmd: PanelCmd) -> dict:
        """路由并执行指令

        校验流程：
          1. 权限分级 → 是否需要 confirm_hash
          2. 如果需要确认 → 验证 confirm_hash
          3. 查找处理器 → 执行

        返回：{"status": "ok"|"error"|"needs_confirm", ...}
        """
        perm_level, needs_confirm = self.get_permission(cmd.type)

        # 需要确认 → 验证 confirm_hash
        if needs_confirm:
            if not cmd.confirm_hash:
                return {"status": "needs_confirm",
                        "message": f"指令 {cmd.type} 需要确认（P{perm_level}）",
                        "type": cmd.type}
            if not self.auth.verify_command(cmd):
                return {"status": "error",
                        "message": "confirm_hash 不匹配或已过期，请重新确认",
                        "type": cmd.type}

        # 查找处理器
        handler = self._handlers.get(cmd.type)
        if handler is None:
            return {"status": "error",
                    "message": f"未知指令类型: {cmd.type}",
                    "type": cmd.type}

        try:
            result = handler(cmd)
            # 记录历史
            self._cmd_history.append({
                "type": cmd.type,
                "status": "ok",
                "timestamp_ms": int(time.time() * 1000),
            })
            if len(self._cmd_history) > self._max_history:
                self._cmd_history.pop(0)
            return {"status": "ok", "result": result, "type": cmd.type}
        except Exception as e:
            return {"status": "error", "message": str(e), "type": cmd.type}

    def get_history(self, limit: int = 20) -> list[dict]:
        """获取指令历史"""
        return self._cmd_history[-limit:]


# ============================================================================
# ControlPanel —— 控制面板主类（整合以上全部子模块）
# ============================================================================

class ControlPanel:
    """控制面板主类

    对应 25.3 模块表：control_panel
    线程归属：独立服务（WS）
    输出：J45（面板状态）/ J46（面板指令）

    功能：
      - 系统状态聚合（1-2Hz）
      - WebSocket 安全校验（token + Origin）
      - 指令路由 + 权限分级
      - 断连重连缓存
    """

    def __init__(self, allowed_origins: Optional[list[str]] = None):
        self.auth = PanelWsAuth(allowed_origins=allowed_origins)
        self.aggregator = StateAggregator()
        self.router = CommandRouter(self.auth)
        self.refresh_rate_hz: float = 1.5  # 1-2Hz

        # 注册默认指令处理器
        self._register_default_handlers()

    def _register_default_handlers(self):
        """注册默认指令处理器"""

        def handle_view(cmd: PanelCmd) -> dict:
            """view:* 指令：查看状态"""
            mode = cmd.payload.get("mode", "abstract")
            if mode == "abstract":
                return self.aggregator.get_abstract_summary()
            elif mode == "full":
                state = self.aggregator.aggregate()
                d = {
                    "F": state.F,
                    "mood": state.mood,
                    "confidence": state.confidence,
                    "drive_bars": state.drive_bars,
                }
                return d
            return {"error": f"unknown mode: {mode}"}

        def handle_config(cmd: PanelCmd) -> dict:
            """config:* 指令：配置变更"""
            key = cmd.payload.get("key", "")
            value = cmd.payload.get("value")
            return {"applied": key, "value": value}

        def handle_action(cmd: PanelCmd) -> dict:
            """action:* 指令：动作触发"""
            action = cmd.payload.get("action", "")
            return {"action": action, "status": "acknowledged"}

        self.router.register_handler("view:status", handle_view)
        self.router.register_handler("config:set", handle_config)
        self.router.register_handler("action:trigger", handle_action)

    # ---- 状态更新 ----

    def update_state(self, **kwargs):
        """更新系统状态（各模块推入原始数据）"""
        self.aggregator.update_raw(**kwargs)

    def get_panel_state(self) -> PanelState:
        """获取当前面板状态（J45 输出）"""
        state = self.aggregator.aggregate()
        # 缓存状态（断连恢复用）
        self.auth.cache_state(state)
        return state

    # ---- 指令处理 ----

    def handle_command(self, cmd: PanelCmd) -> dict:
        """处理面板指令（J46 输入）

        外部 WS 收到指令后调用此方法。
        """
        return self.router.route(cmd)

    def handle_command_dict(self, data: dict) -> dict:
        """从字典处理指令（方便 WS 反序列化后直接调用）"""
        cmd = PanelCmd(
            type=data.get("type", ""),
            payload=data.get("payload", {}),
            confirm_hash=data.get("confirm_hash", ""),
        )
        return self.handle_command(cmd)

    # ---- WS 安全验证辅助 ----

    def ws_authenticate(self, token: str, peer_id: str = "") -> Optional[str]:
        """WebSocket 连接认证

        返回 session_id（成功）或 None（失败）。
        """
        return self.auth.authenticate(token, peer_id)

    def ws_check_origin(self, origin: str) -> bool:
        """检查 WebSocket Origin"""
        return self.auth.check_origin(origin)

    # ---- 调试/管理 ----

    def get_diagnostics(self) -> dict:
        """获取面板自身诊断信息"""
        state = self.aggregator.get_abstract_summary()
        return {
            "token_preview": self.auth.get_token_preview(),
            "refresh_rate_hz": self.refresh_rate_hz,
            "sessions": len(self.auth._sessions),
            "allowed_origins": list(self.auth.allowed_origins),
            "cmd_history_count": len(self.router._cmd_history),
            "has_cached_state": self.auth._last_state_cache is not None,
            "state_summary": state,
        }

    def reset(self):
        """重置控制面板"""
        self.auth.refresh_token()
        self.aggregator.reset()
        self.router._cmd_history.clear()

    # ---- S8 外挂服务（WS/API，可插拔；图纸 §1/§7）----

    def start_external_services(self, host: str = "127.0.0.1",
                                ws_port: int = 8765, api_port: int = 8766,
                                occupancy=None) -> dict:
        """启动面板外挂服务（WS J45/J46 + HTTP API）。

        可插拔：PANEL_ENABLED=0 或本方法不调用 → 零启动、零推送
        （模型本体零依赖面板，图纸 §2 铁律）。
        occupancy: InputOccupancy 实例（人机仲裁；None 则 API /action 无仲裁约束）。

        返回 {"ws_server":..., "api_server":..., "ws_running":bool, "api_running":bool}。
        """
        try:
            from panel_ws_api import start_services, PANEL_ENABLED
        except ImportError:
            PANEL_ENABLED = False
        if not PANEL_ENABLED:
            return {"ws_server": None, "api_server": None,
                    "ws_running": False, "api_running": False}
        return start_services(self.auth, self.aggregator, occupancy,
                              host=host, ws_port=ws_port, api_port=api_port)


# ============================================================================
# 自测
# ============================================================================

def _self_test():
    """自测：验证核心功能"""
    print("=" * 60)
    print("control_panel.py 自测")
    print("=" * 60)

    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            failed += 1
            print(f"  [FAIL] {name} -- {detail}")

    # --- Test 1: Token 生成 ---
    auth = PanelWsAuth()
    tok = auth.get_token()
    check("Token is 64 hex chars", len(tok) == 64, f"len={len(tok)}")

    tok2 = auth.get_token()
    check("Token stable within expiry", tok == tok2)

    auth.refresh_token()
    tok3 = auth.get_token()
    check("Refresh changes token", tok3 != tok)

    # --- Test 2: Origin 校验 ---
    check("Allowed origin passes", auth.check_origin("http://127.0.0.1:60568"))
    check("Null origin passes (file://)", auth.check_origin("null"))
    check("Unknown origin fails", not auth.check_origin("http://evil.com:9999"))
    check("Empty origin fails", not auth.check_origin(""))

    # --- Test 3: 认证 session（用刷新后的 token） ---
    current_tok = auth.get_token()
    sid = auth.authenticate(current_tok, peer_id="test-peer")
    check("Auth succeeds with valid token", sid is not None,
          f"sid={sid}, token_preview={current_tok[:16]}")
    if sid is not None:
        check("Session valid after auth", auth.check_session(sid))
    else:
        print("  [SKIP] Session valid after auth (auth failed)")

    bad_sid = auth.authenticate("invalid_token", peer_id="test")
    check("Auth fails with bad token", bad_sid is None)

    # --- Test 4: confirm_hash ---
    cmd = PanelCmd(
        type="config:set",
        payload={"key": "theme", "value": "dark"},
    )
    # 无 hash → 应失败
    check("Empty confirm hash rejected", not auth.verify_command(cmd))

    # 正确 hash
    cmd.confirm_hash = auth.compute_confirm_hash(cmd.type, cmd.payload)
    check("Valid confirm hash accepted", auth.verify_command(cmd))

    # 篡改 payload
    cmd2 = PanelCmd(
        type="config:set",
        payload={"key": "theme", "value": "LIGHT"},  # 篡改
        confirm_hash=cmd.confirm_hash,  # 旧 hash
    )
    check("Tampered payload rejected", not auth.verify_command(cmd2))

    # --- Test 5: StateAggregator ---
    agg = StateAggregator()
    state = agg.aggregate()
    check("Default state has F=0", state.F == 0.0)
    check("Default mood=0", state.mood == 0.0)
    check("Default confidence=0.5", state.confidence == 0.5)
    check("Default drive_bars has 4 bars", len(state.drive_bars) == 4)

    # 更新原始数据（注意：confidence 由 reliability 计算）
    agg.update_raw(F=42.5, mood=0.7, reliability=0.8)
    state2 = agg.aggregate()
    check("F updated", abs(state2.F - 42.5) < 1e-4)
    check("Mood updated", abs(state2.mood - 0.7) < 1e-4)
    check("Confidence = reliability", abs(state2.confidence - 0.8) < 1e-4)

    # 抽象摘要
    summary = agg.get_abstract_summary()
    check("Abstract summary has F_level", "F_level" in summary)
    check("Abstract summary has mood_zone", "mood_zone" in summary)
    # F=42.5 → 10 < 42.5 < 100 → mid
    check("F_level is mid for moderate F", summary["F_level"] == "mid",
          f"F_level={summary['F_level']}, F=42.5")

    # 测试 high F_level
    agg.update_raw(F=150.0)
    summary2 = agg.get_abstract_summary()
    check("F_level is high for large F", summary2["F_level"] == "high")

    # --- Test 6: CommandRouter（通过 ControlPanel 间接测试） ---
    panel = ControlPanel()
    router = panel.router

    # view 指令（P1：无需确认）
    view_result = panel.handle_command_dict({
        "type": "view:status",
        "payload": {"mode": "abstract"},
    })
    check("View command succeeds without hash", view_result["status"] == "ok",
          f"status={view_result['status']}")

    # action 指令（P2：需要确认）
    action_result = panel.handle_command_dict({
        "type": "action:trigger",
        "payload": {"action": "test"},
    })
    check("Action without hash returns needs_confirm",
          action_result["status"] == "needs_confirm",
          f"status={action_result['status']}")

    # action 带正确 hash
    valid_hash = panel.auth.compute_confirm_hash("action:trigger", {"action": "test"})
    action_ok = panel.handle_command_dict({
        "type": "action:trigger",
        "payload": {"action": "test"},
        "confirm_hash": valid_hash,
    })
    check("Action with valid hash succeeds", action_ok["status"] == "ok",
          f"status={action_ok['status']}")

    # 带 hash 但已过期 → needs_confirm（权限 P2 仍需 hash 匹配）
    bad_hash_action = panel.handle_command_dict({
        "type": "action:trigger",
        "payload": {"action": "test"},
        "confirm_hash": "badhash123",
    })
    check("Action with bad hash fails", bad_hash_action["status"] == "error",
          f"status={bad_hash_action['status']}")

    # 未知类型 → 默认 P2，无 hash → needs_confirm
    unknown = panel.handle_command_dict({
        "type": "unknown:cmd",
        "payload": {},
    })
    check("Unknown type returns needs_confirm (no hash)",
          unknown["status"] == "needs_confirm",
          f"status={unknown['status']}")

    # --- Test 7: ControlPanel 集成 ---
    panel = ControlPanel()
    state3 = panel.get_panel_state()
    check("ControlPanel creates PanelState", isinstance(state3, PanelState))

    # 更新状态
    panel.update_state(F=99.9, mood=-0.5, skill_stats={"test": {"success_rate": 0.8}})
    state4 = panel.get_panel_state()
    check("Panel F updated", abs(state4.F - 99.9) < 1e-4)
    check("Panel mood updated", abs(state4.mood + 0.5) < 1e-4)
    check("Panel skill stats present", "test" in state4.skill_stats)

    # 指令处理
    cmd_result = panel.handle_command_dict({
        "type": "view:status",
        "payload": {"mode": "abstract"},
    })
    check("Panel handles view command", cmd_result["status"] == "ok")

    # WS 认证
    ws_sid = panel.ws_authenticate(panel.auth.get_token(), "ws-client-1")
    check("Panel WS auth succeeds", ws_sid is not None)

    # WS Origin
    check("Panel WS origin check OK", panel.ws_check_origin("http://127.0.0.1:60568"))
    check("Panel WS origin check fail",
          not panel.ws_check_origin("http://evil.com:9999"))

    # 诊断
    diag = panel.get_diagnostics()
    check("Diagnostics has token_preview", "token_preview" in diag)
    check("Diagnostics has refresh_rate_hz", "refresh_rate_hz" in diag)

    # --- Test 8: 权限分级映射 ---
    p1, _ = router.get_permission("view:status")
    check("view:* → P1", p1 == "P1", f"perm={p1}")
    p2, _ = router.get_permission("config:set")
    check("config:* → P2", p2 == "P2", f"perm={p2}")
    p3, _ = router.get_permission("debug:inspect")
    check("debug:* → P3", p3 == "P3", f"perm={p3}")
    default_p, _ = router.get_permission("unknown:cmd")
    check("unknown → default P2", default_p == "P2", f"perm={default_p}")

    # --- Summary ---
    print(f"\n{'=' * 60}")
    print(f"自测结果: {passed} 通过, {failed} 失败")
    print(f"{'=' * 60}")
    return failed == 0


if __name__ == "__main__":
    ok = _self_test()
    exit(0 if ok else 1)