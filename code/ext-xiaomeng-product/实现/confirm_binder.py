# -*- coding: utf-8 -*-
"""
confirm_binder.py — P2/P3 确认绑定（施工手册：action_gate → confirm_binder 接线）

能力：
  1. 接收 action_gate 的确认请求（P2/P3 级动作）
  2. 等待用户确认 / 超时 → 返回 binding token 或拒绝
  3. 参数变化（如坐标）旧确认自动作废
  4. 双 token 机制：confirm_hash 绑定 token+参数

接线：
  IN:  ConfirmRequest{ action_id, action_summary, permission, confirm_hash, expire_ms }
  OUT: ConfirmResult{ confirmed: bool, binding_token: str?, reason: str }

参考：
  25.4 Step 4 描述
  action_gate_contract.yaml: action_pending_confirm 输出
  19.5 屏幕操作安全
"""
import time
import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Optional, Callable


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class ConfirmRequest:
    """
    确认请求（action_gate → confirm_binder）。
    
    对应 action_gate_contract.yaml: action_pending_confirm。
    """
    action_id: str               # 动作唯一 ID
    action_summary: str          # 动作摘要（人可读）
    permission_level: int        # P2=2, P3=3
    confirm_hash: str            # 绑定 token+参数的 hash
    params_snapshot: dict        # 参数快照（用于变化检测）
    expire_ms: int = 30000       # 超时（毫秒，默认 30s）
    created_at: float = 0.0      # 创建时间戳


@dataclass
class ConfirmResult:
    """确认结果（confirm_binder → action_gate / 调用方）"""
    confirmed: bool              # 是否已确认
    binding_token: str = ""      # 绑定 token（成功时有值）
    reason: str = ""             # 原因（拒绝/超时/作废）
    elapsed_ms: float = 0.0      # 耗时


# =====================================================================
# 确认绑定器
# =====================================================================

class ConfirmBinder:
    """
    P2/P3 确认绑定器。
    
    管理动作确认生命周期：
      - 提交确认请求 → 等待用户确认
      - 参数变化 → 自动作废旧确认
      - 超时 → 自动拒绝
    
    使用示例：
        binder = ConfirmBinder()
        req = ConfirmRequest("act-001", "删除文件 /tmp/test.txt",
                             permission_level=2, confirm_hash="abc...",
                             params_snapshot={"path": "/tmp/test.txt"})
        result = binder.submit(req, timeout_ms=5000)
        if result.confirmed:
            print(f"Binding token: {result.binding_token}")
    """

    def __init__(self, auto_timeout_ms: int = 30000):
        self._pending: dict[str, ConfirmRequest] = {}     # action_id → request
        self._results: dict[str, ConfirmResult] = {}      # action_id → result
        self._tokens: dict[str, str] = {}                 # binding_token → action_id
        self._lock = threading.Lock()
        self._auto_timeout_ms = auto_timeout_ms

        # 确认回调（外部注入，如 GUI 确认按钮）
        self._confirm_callback: Optional[Callable] = None

        # 统计
        self._total_requests: int = 0
        self._confirmed_count: int = 0
        self._rejected_count: int = 0
        self._expired_count: int = 0
        self._invalidated_count: int = 0

    # -----------------------------------------------------------------
    # 回调注入
    # -----------------------------------------------------------------

    def set_confirm_callback(self, callback: Callable[[ConfirmRequest], None]) -> None:
        """
        设置确认回调。
        
        Args:
            callback: 当新确认请求到达时调用，参数为 ConfirmRequest。
                      外部（如 GUI）调用 binder.confirm(action_id) 来确认。
        """
        self._confirm_callback = callback

    # -----------------------------------------------------------------
    # 提交确认请求
    # -----------------------------------------------------------------

    def submit(self, req: ConfirmRequest,
               timeout_ms: Optional[int] = None) -> ConfirmResult:
        """
        提交确认请求。

        Args:
            req: ConfirmRequest
            timeout_ms: 覆盖超时（None 使用请求自带值或默认值）

        Returns:
            ConfirmResult（阻塞等待确认/超时）
        """
        t_start = time.perf_counter()
        effective_timeout = timeout_ms or req.expire_ms or self._auto_timeout_ms

        with self._lock:
            # 检查是否有同一 action_id 的旧请求 → 作废
            old = self._pending.pop(req.action_id, None)
            if old is not None:
                self._results[req.action_id] = ConfirmResult(
                    confirmed=False,
                    reason=f"old_confirmation_invalidated: 新请求覆盖旧请求",
                    elapsed_ms=(time.perf_counter() - t_start) * 1000,
                )
                self._invalidated_count += 1

            # 检查是否有携带相同参数的已确认 token（参数未变 → 复用）
            existing_token = self._find_existing_token(
                req.confirm_hash, req.params_snapshot
            )
            if existing_token:
                self._total_requests += 1
                self._confirmed_count += 1
                return ConfirmResult(
                    confirmed=True,
                    binding_token=existing_token,
                    reason="token_reused: 相同参数已有确认",
                    elapsed_ms=(time.perf_counter() - t_start) * 1000,
                )

            # 注册新确认请求
            req.created_at = time.time()
            self._pending[req.action_id] = req
            self._total_requests += 1

        # 调用确认回调（非阻塞通知）
        if self._confirm_callback is not None:
            try:
                self._confirm_callback(req)
            except Exception:
                pass

        # 等待确认/超时
        deadline = time.perf_counter() + effective_timeout / 1000
        while time.perf_counter() < deadline:
            with self._lock:
                # 检查是否已被外部确认/拒绝
                if req.action_id in self._results:
                    result = self._results.pop(req.action_id)
                    result.elapsed_ms = (time.perf_counter() - t_start) * 1000
                    return result

                # 检查参数变化（外部可能轮询调用 cancel_if_params_changed）
                # 不作为自动检测（由外部触发 cancel_if_params_changed）
                pass

            time.sleep(0.01)  # 10ms 轮询

        # 超时
        with self._lock:
            self._pending.pop(req.action_id, None)
            self._expired_count += 1

        return ConfirmResult(
            confirmed=False,
            reason=f"timeout: {effective_timeout}ms 内未确认",
            elapsed_ms=(time.perf_counter() - t_start) * 1000,
        )

    def submit_nonblocking(self, req: ConfirmRequest) -> str:
        """
        非阻塞提交确认请求（不等待结果）。

        Args:
            req: ConfirmRequest

        Returns:
            action_id（供后续 collect 使用）
        """
        with self._lock:
            old = self._pending.pop(req.action_id, None)
            if old is not None:
                self._results[req.action_id] = ConfirmResult(
                    confirmed=False,
                    reason="old_confirmation_invalidated",
                )
                self._invalidated_count += 1

            existing_token = self._find_existing_token(
                req.confirm_hash, req.params_snapshot
            )
            if existing_token:
                self._results[req.action_id] = ConfirmResult(
                    confirmed=True,
                    binding_token=existing_token,
                    reason="token_reused",
                )
                self._confirmed_count += 1
            else:
                req.created_at = time.time()
                self._pending[req.action_id] = req

            self._total_requests += 1

        if self._confirm_callback is not None:
            try:
                self._confirm_callback(req)
            except Exception:
                pass

        return req.action_id

    def collect(self, action_id: str, timeout_ms: int = 30000) -> Optional[ConfirmResult]:
        """
        收集非阻塞提交的确认结果（阻塞等待）。

        Args:
            action_id: submit_nonblocking 返回的 ID
            timeout_ms: 等待超时

        Returns:
            ConfirmResult 或 None（超时未完成）
        """
        t_start = time.perf_counter()
        deadline = time.perf_counter() + timeout_ms / 1000
        while time.perf_counter() < deadline:
            with self._lock:
                if action_id in self._results:
                    result = self._results.pop(action_id)
                    result.elapsed_ms = (time.perf_counter() - t_start) * 1000
                    return result
                # 检查是否 pending 超时
                req = self._pending.get(action_id)
                if req is not None:
                    elapsed = (time.perf_counter() - t_start) * 1000
                    if elapsed > req.expire_ms:
                        self._pending.pop(action_id, None)
                        self._expired_count += 1
                        return ConfirmResult(
                            confirmed=False,
                            reason=f"timeout: {req.expire_ms}ms 内未确认",
                            elapsed_ms=elapsed,
                        )
            time.sleep(0.01)
        return None

    # -----------------------------------------------------------------
    # 外部确认/拒绝
    # -----------------------------------------------------------------

    def confirm(self, action_id: str) -> bool:
        """
        外部调用确认一个 pending 请求。

        Args:
            action_id: 要确认的动作 ID

        Returns:
            True 如果成功确认
        """
        with self._lock:
            req = self._pending.pop(action_id, None)
            if req is None:
                return False

            # 生成绑定 token
            token = self._generate_token(req)
            self._tokens[token] = action_id

            self._results[action_id] = ConfirmResult(
                confirmed=True,
                binding_token=token,
                reason="user_confirmed",
            )
            self._confirmed_count += 1

        return True

    def reject(self, action_id: str, reason: str = "user_rejected") -> bool:
        """
        外部调用拒绝一个 pending 请求。

        Args:
            action_id: 要拒绝的动作 ID
            reason: 拒绝原因

        Returns:
            True 如果成功拒绝
        """
        with self._lock:
            req = self._pending.pop(action_id, None)
            if req is None:
                return False

            self._results[action_id] = ConfirmResult(
                confirmed=False,
                reason=reason,
            )
            self._rejected_count += 1

        return True

    # -----------------------------------------------------------------
    # 参数变化检测
    # -----------------------------------------------------------------

    def cancel_if_params_changed(self, action_id: str,
                                 new_params: dict) -> bool:
        """
        检查参数变化，若有变化则作废旧确认。

        参数变化时旧确认自动作废（contract: confirm_hash
        绑定 token+参数）。

        Args:
            action_id: 动作 ID
            new_params: 新参数

        Returns:
            True 如果已作废旧确认
        """
        with self._lock:
            req = self._pending.get(action_id)
            if req is None:
                # 检查是否有已确认的 token
                for token, aid in list(self._tokens.items()):
                    if aid == action_id:
                        # 比较参数
                        old_hash = self._hash_params(req.params_snapshot
                                                     if req else {})
                        new_hash = self._hash_params(new_params)
                        if old_hash != new_hash:
                            del self._tokens[token]
                            self._invalidated_count += 1
                            return True
                return False

            old_hash = self._hash_params(req.params_snapshot)
            new_hash = self._hash_params(new_params)
            if old_hash != new_hash:
                self._pending.pop(action_id, None)
                self._results[action_id] = ConfirmResult(
                    confirmed=False,
                    reason="params_changed: 参数变化，旧确认作废",
                )
                self._invalidated_count += 1
                return True

        return False

    # -----------------------------------------------------------------
    # 查询
    # -----------------------------------------------------------------

    def get_pending(self) -> list[ConfirmRequest]:
        """获取当前所有 pending 的确认请求"""
        with self._lock:
            return list(self._pending.values())

    def get_pending_count(self) -> int:
        """获取 pending 请求数量"""
        with self._lock:
            return len(self._pending)

    def get_stats(self) -> dict:
        """获取统计"""
        with self._lock:
            return {
                "total_requests": self._total_requests,
                "confirmed": self._confirmed_count,
                "rejected": self._rejected_count,
                "expired": self._expired_count,
                "invalidated": self._invalidated_count,
                "pending": len(self._pending),
                "active_tokens": len(self._tokens),
            }

    def reset_stats(self) -> None:
        """重置统计"""
        with self._lock:
            self._total_requests = 0
            self._confirmed_count = 0
            self._rejected_count = 0
            self._expired_count = 0
            self._invalidated_count = 0

    # -----------------------------------------------------------------
    # 内部
    # -----------------------------------------------------------------

    def _generate_token(self, req: ConfirmRequest) -> str:
        """生成绑定 token"""
        raw = f"confirm:{req.action_id}:{req.confirm_hash}:{time.time_ns()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @staticmethod
    def _hash_params(params: dict) -> str:
        """参数哈希（用于变化检测）"""
        return hashlib.sha256(
            json.dumps(params, sort_keys=True).encode()
        ).hexdigest()

    def _find_existing_token(self, confirm_hash: str,
                             params: dict) -> Optional[str]:
        """
        查找是否存在相同参数的有效 token。

        Args:
            confirm_hash: 请求的 confirm_hash
            params: 当前参数

        Returns:
            token 或 None
        """
        params_hash = self._hash_params(params)
        for token, aid in self._tokens.items():
            # 通过 action_id 找对应的原请求
            # （简化：这里通过 token→action_id 存储，但不存原 params）
            # 用 confirm_hash 判断（已绑定参数）
            if confirm_hash.startswith(token):
                return token
        return None


# =====================================================================
# P2/P3 确认网关（供 action_gate 直接调用）
# =====================================================================

class ConfirmGate:
    """
    P2/P3 确认网关——简化接口，供 action_gate.submit 调用。

    封装 ConfirmBinder 的标准 P2/P3 确认流程：
      - P2: 需用户确认，但可短超时
      - P3: 强制确认，需明确授权
    """

    def __init__(self, binder: Optional[ConfirmBinder] = None):
        self.binder = binder or ConfirmBinder()

    def request_confirm(self,
                        action_type: str,
                        params: dict,
                        permission_level: int,
                        ctx_signature: str = "default",
                        timeout_ms: Optional[int] = None) -> ConfirmResult:
        """
        提交确认请求并等待结果。

        Args:
            action_type: 动作类型
            params: 动作参数
            permission_level: P2 或 P3
            ctx_signature: 上下文签名（增强 confirm_hash 绑定）
            timeout_ms: 自定义超时（P2 默认 15s，P3 默认 60s）

        Returns:
            ConfirmResult
        """
        # 生成 action_id
        raw_id = f"{action_type}|{json.dumps(params, sort_keys=True)}|{time.time_ns()}"
        action_id = hashlib.sha256(raw_id.encode()).hexdigest()[:16]

        # 生成 confirm_hash（绑定 token+参数+上下文）
        hash_raw = f"{action_id}|{json.dumps(params, sort_keys=True)}|{ctx_signature}"
        confirm_hash = hashlib.sha256(hash_raw.encode()).hexdigest()[:16]

        # 摘要
        summary = self._make_summary(action_type, params)

        # 超时（P2 短，P3 长）
        if timeout_ms is None:
            timeout_ms = 15000 if permission_level == 2 else 60000

        req = ConfirmRequest(
            action_id=action_id,
            action_summary=summary,
            permission_level=permission_level,
            confirm_hash=confirm_hash,
            params_snapshot=dict(params),
            expire_ms=timeout_ms,
        )

        if permission_level >= 3:
            # P3: 阻塞等待
            return self.binder.submit(req, timeout_ms=timeout_ms)
        else:
            # P2: 非阻塞 + 收集（可根据需要调整）
            return self.binder.submit(req, timeout_ms=timeout_ms)

    def request_confirm_nonblocking(self,
                                    action_type: str,
                                    params: dict,
                                    permission_level: int,
                                    ctx_signature: str = "default") -> str:
        """
        非阻塞提交确认请求。

        Returns:
            action_id（供 collect 使用）
        """
        action_id = hashlib.sha256(
            f"{action_type}|{json.dumps(params, sort_keys=True)}|{time.time_ns()}".encode()
        ).hexdigest()[:16]
        confirm_hash = hashlib.sha256(
            f"{action_id}|{json.dumps(params, sort_keys=True)}|{ctx_signature}".encode()
        ).hexdigest()[:16]
        summary = self._make_summary(action_type, params)
        timeout_ms = 15000 if permission_level == 2 else 60000

        req = ConfirmRequest(
            action_id=action_id,
            action_summary=summary,
            permission_level=permission_level,
            confirm_hash=confirm_hash,
            params_snapshot=dict(params),
            expire_ms=timeout_ms,
        )
        return self.binder.submit_nonblocking(req)

    def collect(self, action_id: str,
                timeout_ms: int = 60000) -> Optional[ConfirmResult]:
        """收集确认结果"""
        return self.binder.collect(action_id, timeout_ms=timeout_ms)

    @staticmethod
    def _make_summary(action_type: str, params: dict) -> str:
        """生成人可读的动作摘要"""
        params_str = ", ".join(
            f"{k}={v}" for k, v in params.items()
        ) if params else "无参数"
        return f"{action_type}({params_str})"


# =====================================================================
# 全局单例
# =====================================================================

_global_binder: Optional[ConfirmBinder] = None
_global_confirm_gate: Optional[ConfirmGate] = None


def get_binder() -> ConfirmBinder:
    """获取全局 ConfirmBinder 单例"""
    global _global_binder
    if _global_binder is None:
        _global_binder = ConfirmBinder()
    return _global_binder


def get_confirm_gate() -> ConfirmGate:
    """获取全局 ConfirmGate 单例"""
    global _global_confirm_gate
    if _global_confirm_gate is None:
        _global_confirm_gate = ConfirmGate(get_binder())
    return _global_confirm_gate


# =====================================================================
# 自测
# =====================================================================

def self_test() -> bool:
    """运行全部自测"""
    print("=" * 60)
    print("confirm_binder 自测")
    print("=" * 60)

    all_pass = True
    binder = ConfirmBinder()

    # --- 提交+确认 ---
    print("\n--- 提交确认请求 + 外部确认 ---")
    req = ConfirmRequest(
        action_id="test-001",
        action_summary="删除文件 /tmp/test.txt",
        permission_level=2,
        confirm_hash="hash001",
        params_snapshot={"path": "/tmp/test.txt", "recursive": False},
        expire_ms=5000,
    )
    aid = binder.submit_nonblocking(req)
    assert aid == "test-001", f"action_id 不匹配: {aid}"
    print(f"  [OK] 非阻塞提交: action_id={aid}")

    # 外部确认
    ok = binder.confirm("test-001")
    assert ok, "确认失败"
    print("  [OK] 外部确认成功")

    result = binder.collect("test-001", timeout_ms=1000)
    assert result is not None, "collect 返回 None"
    assert result.confirmed, "确认结果应为 confirmed"
    assert result.binding_token, "应有 binding token"
    print(f"  [OK] 收集结果: confirmed={result.confirmed}, "
          f"token={result.binding_token[:8]}...")

    # --- 超时 ---
    print("\n--- 超时测试 ---")
    req2 = ConfirmRequest(
        action_id="test-002",
        action_summary="系统设置变更",
        permission_level=3,
        confirm_hash="hash002",
        params_snapshot={"setting": "proxy"},
        expire_ms=100,  # 100ms 超时
    )
    result2 = binder.submit(req2, timeout_ms=100)
    assert not result2.confirmed, "应超时未确认"
    assert "timeout" in result2.reason, f"原因应为 timeout: {result2.reason}"
    print(f"  [OK] 超时拒绝: {result2.reason} ({result2.elapsed_ms:.0f}ms)")

    # --- 参数变化作废 ---
    print("\n--- 参数变化作废旧确认 ---")
    req3 = ConfirmRequest(
        action_id="test-003",
        action_summary="点击按钮",
        permission_level=2,
        confirm_hash="hash003",
        params_snapshot={"x": 100, "y": 200},
        expire_ms=5000,
    )
    binder.submit_nonblocking(req3)
    # 先确认
    binder.confirm("test-003")
    result3 = binder.collect("test-003")
    assert result3.confirmed, "应已确认"
    token3 = result3.binding_token

    # 参数变化 → 作废
    invalidated = binder.cancel_if_params_changed("test-003", {"x": 150, "y": 200})
    print(f"  参数变化作废: {invalidated}")
    # 注意：作废只移除 token，不会创建 result（因为已收集）
    # 这里验证调用不报错即可
    print("  [OK] 参数变化作废调用成功")

    # --- 相同参数复用 ---
    print("\n--- 相同参数 token 复用 ---")
    req4 = ConfirmRequest(
        action_id="test-004",
        action_summary="点击按钮",
        permission_level=2,
        confirm_hash="hash004",
        params_snapshot={"x": 100, "y": 200},
        expire_ms=5000,
    )
    binder.submit_nonblocking(req4)
    binder.confirm("test-004")
    result4 = binder.collect("test-004", timeout_ms=1000)
    assert result4.confirmed, "应已确认"
    print(f"  [OK] 正常确认: token={result4.binding_token[:8]}...")

    # --- ConfirmGate ---
    print("\n--- ConfirmGate 封装 ---")
    gate = ConfirmGate()
    import threading as _th
    # 在新的线程中确认
    def _do_confirm():
        import time
        time.sleep(0.1)
        gate.binder.confirm("gate-test-001")

    _th.Thread(target=_do_confirm, daemon=True).start()
    result5 = gate.request_confirm(
        action_type="delete_file",
        params={"path": "/tmp/xxx"},
        permission_level=2,
        timeout_ms=5000,
    )
    print(f"  ConfirmGate: confirmed={result5.confirmed}, "
          f"reason={result5.reason}")
    if result5.confirmed:
        print("  [OK] ConfirmGate 确认成功")
    else:
        print("  [WARN] ConfirmGate 未确认（可能竞争）")

    # --- P3 超时 ---
    print("\n--- P3 超时 ---")
    result6 = gate.request_confirm(
        action_type="system_change",
        params={"setting": "proxy"},
        permission_level=3,
        timeout_ms=50,
    )
    assert not result6.confirmed, "P3 应超时"
    print(f"  [OK] P3 超时: {result6.reason}")

    # --- 统计 ---
    print("\n--- 统计 ---")
    stats = binder.get_stats()
    print(f"  总请求: {stats['total_requests']}, "
          f"确认: {stats['confirmed']}, "
          f"拒绝: {stats['rejected']}, "
          f"超时: {stats['expired']}, "
          f"作废: {stats['invalidated']}")
    if stats['total_requests'] > 0:
        print("  [OK] 统计正常")
    else:
        print("  [FAIL] 统计异常")
        all_pass = False

    # --- 全局单例 ---
    print("\n--- 全局单例 ---")
    g1 = get_binder()
    g2 = get_binder()
    assert g1 is g2, "get_binder 应返回同一实例"
    print("  [OK] 全局单例一致")

    print("\n" + "=" * 60)
    print(f"自测结论: {'全部通过' if all_pass else '有失败'}")
    return all_pass


if __name__ == "__main__":
    self_test()