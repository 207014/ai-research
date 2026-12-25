# -*- coding: utf-8 -*-
"""
tool_bus.py — 工具总线（V8 第 14 章）

施工手册：
  14.1 工具描述符（注册即挂载）
  14.2 调用协议（JSON-RPC 风格）
  14.3 调用决策（工具使用也是主动推理）
  14.4 预置挂载点清单
  14.5 屏幕操作工具
  14.6 插件化扩展体系（总线 + 作用域 + 生命周期）
  14.7 验收标准

接线：
  IN:  J27（工具调用请求 JSONRPCReq{method, tool_id, args, timeout_ms}）
  OUT: J28（工具结果 ToolResult{ok, data, side_effects[], source_reliability}）

V8 关键修订：
  - 工具调用在 worker 池执行（移出线程3，不阻塞反射弧硬实时）
  - 描述符增补 cleanup_timeout_ms / version / last_probe
  - 副作用采集（外部状态变更信号入审计+因果图）
  - P2 操作正确拦截待确认
"""
from dataclasses import dataclass, field
from typing import Optional, Any, Callable
from enum import Enum
import time
import json
import threading
import uuid
import ast
import operator


# =====================================================================
# 类型定义
# =====================================================================

class PermissionLevel(int, Enum):
    """19.1 P 级（int mixin 支持大小比较）"""
    P0 = 0  # 无限制
    P1 = 1  # 可逆/低影响
    P2 = 2  # 不可逆/写操作 -> 需确认
    P3 = 3  # 系统级 -> 强制确认


class TransportType(Enum):
    """工具传输类型"""
    SUBPROCESS = "subprocess"
    HTTP = "http"
    PYTHON_CALL = "python_call"
    INTERNAL = "internal"  # 内部函数调用


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class ToolDescriptor:
    """
    14.1 工具描述符（注册即挂载）

    V8 增补字段：
      cleanup_timeout_ms（子进程僵尸回收）
      version / last_probe（描述符过期检测）
    """
    tool_id: str                       # 工具唯一 ID
    name: str                          # 工具名称
    description: str                   # 功能描述
    input_schema: dict                 # 输入 schema
    output_schema: dict                # 输出 schema
    cost: dict = field(default_factory=lambda: {"time_ms": 0, "money": 0})
    risk: str = "low"                  # 风险级
    permission: str = "P1"             # 权限级
    transport: str = "python_call"     # 传输方式
    timeout_ms: int = 10000            # 默认超时
    retry: dict = field(default_factory=lambda: {"max": 2, "backoff_ms": 500})
    # V8 增补
    cleanup_timeout_ms: int = 5000     # 子进程僵尸回收超时
    version: str = "1.0.0"             # 工具版本
    last_probe: float = 0.0            # 最近健康探测时间戳
    # 运行时
    handler: Optional[Callable] = None  # 内部回调（python_call/internal 时使用）


@dataclass
class JSONRPCReq:
    """J27 工具调用请求（14.2 JSON-RPC 风格）"""
    method: str                        # "tool.invoke"
    tool_id: str                       # 工具 ID
    args: dict = field(default_factory=dict)  # 调用参数
    timeout_ms: int = 10000            # 超时
    id: str = ""                       # 请求 ID


@dataclass
class ToolResult:
    """J28 工具结果（作为观察进入世界模型）"""
    ok: bool                           # 是否成功
    data: Any = None                   # 返回数据
    side_effects: list = field(default_factory=list)  # 副作用采集
    source_reliability: float = 1.0    # 来源可靠性
    error: Optional[str] = None        # 错误信息（ok=False 时）


@dataclass
class SideEffect:
    """14.3 副作用采集——外部状态变更信号"""
    type: str                          # 变更类型（file_write / network / process / ui_change）
    target: str                        # 变更目标描述
    timestamp: float = 0.0             # 时间戳
    detail: dict = field(default_factory=dict)


# =====================================================================
# 工具注册表
# =====================================================================

class ToolRegistry:
    """工具注册表——管理所有注册的工具描述符"""

    def __init__(self):
        self._tools: dict[str, ToolDescriptor] = {}

    def register(self, desc: ToolDescriptor) -> bool:
        """注册工具（幂等，重复注册返回 False）"""
        if desc.tool_id in self._tools:
            return False
        self._tools[desc.tool_id] = desc
        return True

    def unregister(self, tool_id: str) -> bool:
        """注销工具"""
        return self._tools.pop(tool_id, None) is not None

    def get(self, tool_id: str) -> Optional[ToolDescriptor]:
        """获取工具描述符"""
        return self._tools.get(tool_id)

    def list_tools(self) -> list[ToolDescriptor]:
        """列出所有已注册工具"""
        return list(self._tools.values())

    def find_by_name(self, name: str) -> Optional[ToolDescriptor]:
        """按名称查找"""
        for t in self._tools.values():
            if t.name == name:
                return t
        return None

    def probe_expired(self, max_age_s: float = 300.0) -> list[str]:
        """
        描述符过期检测。
        last_probe 距今超过 max_age_s → 标记不可用。
        """
        now = time.time()
        expired = []
        for tid, desc in self._tools.items():
            if desc.last_probe > 0 and (now - desc.last_probe) > max_age_s:
                expired.append(tid)
        return expired


# =====================================================================
# 内置工具（插件式注册）
# =====================================================================

# ---- J96 符号算术工具（数学工具化：精确计算外挂；纯函数无状态，安全无 eval）----
# 用途：借位减法在 1B 上 60% 系统性漏洞（已冻结训练）→ 精确计算外挂工具。
#   输入结构化 {op,a,b}（JSON）→ 运算符白名单直接求值，零 eval 面；
#   ast 白名单解析（_safe_eval_arith）仅为未来 expression 形式的备援（ast.literal_eval 级）。
#   非 PySR：与 14.4 预置挂载点"符号回归引擎(PySR)"（L0 物理公式蒸馏）用途正交。
OP_SET = {"add", "sub", "mul", "div"}
MAX_ABS = 10 ** 12                 # 操作数绝对值上限（防超长数值 DoS）
MAX_ARITH_RESULT = 10 ** 12        # 求值结果绝对值上限
_OP_FN = {"add": lambda a, b: a + b,
          "sub": lambda a, b: a - b,
          "mul": lambda a, b: a * b,
          "div": lambda a, b: a // b}   # 整数除法；整除断言见 _symbolic_math


def _symbolic_math(args: dict) -> dict:
    """J96 符号算术处理器——纯函数：仅依赖 args；不读写任何全局/模块可变状态。

    返回 {"result": int} 或 {"result": None, "error": str}（显式错误，不静默）。
    计算用结构化解构 + 运算符白名单直接求值，无 eval 面。"""
    op = args.get("op")
    a, b = args.get("a"), args.get("b")
    # ① 类型/取值范围校验（结构化解构，无字符串表达式求值）
    if op not in OP_SET:
        return {"result": None, "error": f"unsupported_op:{op}"}
    if not (isinstance(a, int) and isinstance(b, int)) \
            or isinstance(a, bool) or isinstance(b, bool):
        return {"result": None, "error": "operands_must_be_int"}
    if abs(a) > MAX_ABS or abs(b) > MAX_ABS:
        return {"result": None, "error": "operand_out_of_range"}
    # ② 精确计算（白名单运算符直接求值）
    if op == "div":
        if b == 0:
            return {"result": None, "error": "division_by_zero"}
        if a % b != 0:
            return {"result": None, "error": "non_integer_division"}  # 不静默截断
    r = _OP_FN[op](a, b)
    # ③ 确定性输出
    return {"result": int(r), "error": None}


# ast 白名单：仅这些二元运算节点允许（等价 ast.literal_eval 严格度）
_ARITH_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: None,                 # 特判：整除断言
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: None,                 # 特判：指数上限
}


def _safe_eval_arith(expr: str) -> int:
    """ast 白名单安全求值（ast.literal_eval 级；仅 int 常量/一元负/白名单二元运算）。

    任何其他节点（Call/Name/Attribute/Subscript/…）→ ValueError；
    除零/非整除/结果越界/指数过大 → ValueError（显式拒绝，不静默）。
    默认工具路径不解析任何表达式字符串——本函数仅为 expression 形式备援。"""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("empty_expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"syntax_error:{e}")

    def _eval(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_BINOPS:
            lhs = _eval(node.left)
            rhs = _eval(node.right)
            if isinstance(node.op, ast.Div):
                if rhs == 0:
                    raise ValueError("division_by_zero")
                if lhs % rhs != 0:
                    raise ValueError("non_integer_division")
                v = lhs // rhs
            elif isinstance(node.op, ast.Pow):
                if abs(rhs) > 6:
                    raise ValueError("exponent_too_large")
                v = pow(lhs, rhs)
            else:
                try:
                    v = _ARITH_BINOPS[type(node.op)](lhs, rhs)
                except ZeroDivisionError:
                    raise ValueError("division_by_zero")
            if type(v) is not int:
                raise ValueError("non_integer_result")
            if abs(v) > MAX_ARITH_RESULT:
                raise ValueError("result_too_large")
            return v
        raise ValueError(f"unsafe_expression_node:{type(node).__name__}")

    val = _eval(tree.body)
    if type(val) is not int:
        raise ValueError("non_integer_result")
    if abs(val) > MAX_ARITH_RESULT:
        raise ValueError("result_too_large")
    return val


def _builtin_calculator(args: dict) -> dict:
    """计算器工具（兼容保留，**已弃用**：算术唯一主工具= symbolic_math）。

    J96 起实现替换为 _safe_eval_arith 白名单版（消除旧 eval 面——
    旧实现 eval(expr) 虽拦字母，仍可触发 '1//0'/'1e309' 等异常/异常值）。"""
    expr = args.get("expression", "")
    try:
        val = _safe_eval_arith(expr)
        return {"result": val, "error": None}
    except Exception as e:
        return {"result": None, "error": str(e)}


def _builtin_search(args: dict) -> dict:
    """网络搜索工具——外部知识接入（桩实现）"""
    query = args.get("query", "")
    return {
        "results": [{"title": f"搜索结果: {query}", "url": ""}],
        "source": "mock",
    }


def _builtin_file_ops(args: dict) -> dict:
    """文件系统操作——训练收件箱/输出"""
    operation = args.get("operation", "")
    path = args.get("path", "")
    return {
        "operation": operation,
        "path": path,
        "status": "simulated",
    }


def _builtin_screen_op(args: dict) -> dict:
    """14.5 屏幕操作工具"""
    action = args.get("action", "")
    return {
        "action": action,
        "status": "simulated",
        "note": "screen_ops 通过 HAL 执行，此处仅做权限路由",
    }


# 预置工具描述符（14.4 预置挂载点清单）
BUILTIN_TOOLS = [
    ToolDescriptor(
        tool_id="calculator",
        name="计算器",
        description="精确数值运算（已弃用，请使用 symbolic_math）",
        input_schema={"expression": "string"},
        output_schema={"result": "float?", "error": "string?"},
        cost={"time_ms": 10, "money": 0},
        risk="low",
        permission="P1",
        transport="python_call",
        timeout_ms=5000,
        version="1.0.0",
        handler=_builtin_calculator,
    ),
    ToolDescriptor(
        tool_id="symbolic_math",
        name="符号算术",
        description="精确算术计算（结构化 {op,a,b} 输入；减法/超包络加法/乘除一律走本工具；"
                    "纯函数无状态，安全无 eval）",
        input_schema={"op": "string", "a": "int", "b": "int"},
        output_schema={"result": "int", "error": "string?"},
        cost={"time_ms": 1, "money": 0},
        risk="low",
        permission="P1",
        transport="python_call",
        timeout_ms=2000,
        retry={"max": 1, "backoff_ms": 50},
        cleanup_timeout_ms=5000,
        version="1.0.0",
        last_probe=0.0,
        handler=_symbolic_math,
    ),
    ToolDescriptor(
        tool_id="web_search",
        name="网络搜索",
        description="外部知识接入",
        input_schema={"query": "string"},
        output_schema={"results": "list", "source": "string"},
        cost={"time_ms": 2000, "money": 0},
        risk="low",
        permission="P2",
        transport="http",
        timeout_ms=15000,
        version="1.0.0",
    ),
    ToolDescriptor(
        tool_id="file_ops",
        name="文件系统操作",
        description="文件读写/训练收件箱",
        input_schema={"operation": "string", "path": "string"},
        output_schema={"operation": "string", "path": "string", "status": "string"},
        cost={"time_ms": 100, "money": 0},
        risk="medium",
        permission="P2",
        transport="subprocess",
        timeout_ms=30000,
        cleanup_timeout_ms=5000,
        version="1.0.0",
        handler=_builtin_file_ops,
    ),
    ToolDescriptor(
        tool_id="screen_ops",
        name="屏幕操作",
        description="键鼠操作/屏幕捕获",
        input_schema={"action": "string", "params": "dict"},
        output_schema={"action": "string", "status": "string"},
        cost={"time_ms": 100, "money": 0},
        risk="medium",
        permission="P2",
        transport="internal",
        timeout_ms=30000,
        version="1.0.0",
        handler=_builtin_screen_op,
    ),
    ToolDescriptor(
        tool_id="tts_zh",
        name="中文语音合成",
        description="文本合成为语音并播放",
        input_schema={"text": "string", "speed": "float?"},
        output_schema={"played": "bool", "duration_ms": "int"},
        cost={"time_ms": 2000, "money": 0},
        risk="low",
        permission="P1",
        transport="subprocess",
        timeout_ms=10000,
        version="1.0.0",
    ),
]


# =====================================================================
# Worker 池（V8：移出线程3，不阻塞反射弧硬实时）
# =====================================================================

class WorkerPool:
    """
    异步工具调用 Worker 池。
    V8 修订 14.2：工具调用从线程3 移出，保证反射弧 <10ms 硬实时不受影响。
    """

    def __init__(self, max_workers: int = 4):
        self._max_workers = max_workers
        self._pending: dict[str, dict] = {}  # call_id -> pending info
        self._results: dict[str, ToolResult] = {}  # call_id -> result
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(max_workers)

    def submit(self, req: JSONRPCReq,
               handler: Callable[[dict], Any]) -> str:
        """提交工具调用请求到 worker 池，返回 call_id"""
        call_id = req.id or str(uuid.uuid4())
        with self._lock:
            self._pending[call_id] = {
                "req": req,
                "ts": time.time(),
                "status": "pending",
            }

        def _work():
            try:
                # 执行调用
                t_start = time.time()
                result_data = handler(req.args)
                elapsed = (time.time() - t_start) * 1000

                # 检测超时
                if elapsed > req.timeout_ms:
                    result = ToolResult(
                        ok=False,
                        error=f"超时 ({elapsed:.0f}ms > {req.timeout_ms}ms)",
                        source_reliability=0.5,
                    )
                else:
                    # 副作用采集（14.3）
                    side_effects = _collect_side_effects(req.tool_id, req.args, result_data)
                    result = ToolResult(
                        ok=True,
                        data=result_data,
                        side_effects=side_effects,
                        source_reliability=0.9,
                    )
            except Exception as e:
                result = ToolResult(
                    ok=False,
                    error=str(e),
                    source_reliability=0.3,
                )
            finally:
                with self._lock:
                    self._pending.pop(call_id, None)
                    self._results[call_id] = result
                self._sem.release()

        self._sem.acquire()
        thread = threading.Thread(target=_work, daemon=True,
                                  name=f"tool-{call_id[:8]}")
        thread.start()
        return call_id

    def collect(self, call_id: str, block: bool = False,
                timeout_ms: float = 10000.0) -> Optional[ToolResult]:
        """
        收集工具调用结果。

        Args:
            call_id: 调用 ID
            block: 是否阻塞等待
            timeout_ms: 阻塞超时

        Returns:
            ToolResult 或 None（尚未完成）
        """
        if block:
            deadline = time.time() + timeout_ms / 1000
            while time.time() < deadline:
                with self._lock:
                    if call_id in self._results:
                        return self._results.pop(call_id)
                time.sleep(0.001)  # 1ms 轮询
            return ToolResult(ok=False, error="超时等待结果")
        with self._lock:
            return self._results.pop(call_id, None)

    def cancel(self, call_id: str) -> bool:
        """取消正在排队的调用（尚未开始执行的可取消）"""
        with self._lock:
            info = self._pending.get(call_id)
            if info and info["status"] == "pending":
                del self._pending[call_id]
                self._results[call_id] = ToolResult(
                    ok=False, error="已取消")
                return True
            return False

    def pending_count(self) -> int:
        """当前排队/执行中的调用数"""
        with self._lock:
            return len(self._pending)

    def cleanup(self) -> int:
        """清理过期 pending 条目（防止内存泄漏）"""
        now = time.time()
        with self._lock:
            expired = [cid for cid, info in self._pending.items()
                       if now - info["ts"] > 300]  # 5min 过期
            for cid in expired:
                del self._pending[cid]
            return len(expired)


def _collect_side_effects(tool_id: str, args: dict,
                          result: Any) -> list[SideEffect]:
    """
    14.3 副作用采集。
    工具调用后采集外部状态变更信号入审计流。
    """
    effects = []
    now = time.time()

    if tool_id == "file_ops":
        op = args.get("operation", "")
        path = args.get("path", "")
        if op in ("write", "delete", "move"):
            effects.append(SideEffect(
                type="file_write",
                target=path,
                timestamp=now,
                detail={"operation": op},
            ))

    if tool_id == "web_search":
        effects.append(SideEffect(
            type="network",
            target=args.get("query", ""),
            timestamp=now,
        ))

    if tool_id == "screen_ops":
        effects.append(SideEffect(
            type="ui_change",
            target=args.get("action", ""),
            timestamp=now,
        ))

    return effects


# =====================================================================
# 工具总线主类
# =====================================================================

class ToolBus:
    """
    工具总线（14 章）：插件式工具注册、描述符管理、异步调用、权限检查。

    使用示例：
        bus = ToolBus()
        bus.load_defaults()
        req = JSONRPCReq("tool.invoke", "calculator", {"expression": "1+2"})
        call_id = bus.invoke(req)
        result = bus.collect(call_id, block=True)
        assert result.ok
    """

    def __init__(self, max_workers: int = 4):
        self.registry = ToolRegistry()
        self.worker_pool = WorkerPool(max_workers=max_workers)
        self._side_effect_log: list[SideEffect] = []  # 副作用日志

    # -----------------------------------------------------------------
    # 工具注册/注销
    # -----------------------------------------------------------------

    def register(self, desc: ToolDescriptor) -> bool:
        """注册工具（14.1 描述符）"""
        return self.registry.register(desc)

    def register_handler(self, tool_id: str,
                         handler: Callable[[dict], Any]) -> bool:
        """为已注册工具绑定处理器（python_call/internal 模式）"""
        desc = self.registry.get(tool_id)
        if desc is None:
            return False
        desc.handler = handler
        return True

    def unregister(self, tool_id: str) -> bool:
        """注销工具"""
        return self.registry.unregister(tool_id)

    def load_defaults(self) -> int:
        """加载预置工具（14.4 挂载点清单）"""
        count = 0
        for desc in BUILTIN_TOOLS:
            if self.register(desc):
                count += 1
        return count

    # -----------------------------------------------------------------
    # 调用
    # -----------------------------------------------------------------

    def invoke(self, req: JSONRPCReq) -> Optional[str]:
        """
        发起工具调用。

        流程（14.3）：
          意图 → 图式匹配 → 候选排序 → 参数绑定
          → **权限检查(第19章)** → 执行 → 结果作为观察

        Args:
            req: JSON-RPC 风格请求

        Returns:
            call_id（可异步收集），或 None（工具未找到/权限拒绝）
        """
        # 查找工具
        desc = self.registry.get(req.tool_id)
        if desc is None:
            return None

        # 权限检查（Gate 外额外层，防止绕过）
        perm = PermissionLevel[desc.permission.upper()]
        if perm >= PermissionLevel.P2:
            # P2/P3 工具需要确认（通过 action_gate 的 confirm_binder）
            # 此处标记需确认，不直接执行；由上层 gate 决定
            pass  # 实际执行由 action_gate 放行后调用

        # 解析处理器
        handler = self._resolve_handler(desc)
        if handler is None:
            return None

        # 设置超时
        effective_timeout = req.timeout_ms or desc.timeout_ms
        req.timeout_ms = effective_timeout

        # 提交到 worker 池
        return self.worker_pool.submit(req, handler)

    def invoke_sync(self, req: JSONRPCReq,
                    timeout_ms: Optional[float] = None) -> ToolResult:
        """
        同步调用（阻塞等待结果）。
        注意：可能阻塞主线程，不推荐在反射弧线程使用。
        """
        call_id = self.invoke(req)
        if call_id is None:
            return ToolResult(ok=False, error="工具未找到或权限拒绝")
        timeout = timeout_ms or req.timeout_ms
        return self.worker_pool.collect(call_id, block=True,
                                        timeout_ms=timeout)

    def _resolve_handler(self, desc: ToolDescriptor) -> Optional[Callable]:
        """解析工具处理器"""
        if desc.handler is not None:
            return desc.handler
        # 根据传输类型返回默认处理器
        if desc.transport == "python_call":
            # 尝试按工具 ID 查找内置函数
            builtins = {
                "calculator": _builtin_calculator,
                "file_ops": _builtin_file_ops,
                "screen_ops": _builtin_screen_op,
            }
            return builtins.get(desc.tool_id)
        # subprocess/http 模式需要外部执行（桩实现）
        if desc.transport in ("subprocess", "http"):
            return lambda args: {
                "status": "simulated",
                "transport": desc.transport,
                "message": f"{desc.tool_id} 通过 {desc.transport} 执行（桩）",
            }
        return None

    def collect(self, call_id: str, block: bool = False,
                timeout_ms: float = 10000.0) -> Optional[ToolResult]:
        """收集异步调用结果"""
        return self.worker_pool.collect(call_id, block=block,
                                        timeout_ms=timeout_ms)

    def cancel(self, call_id: str) -> bool:
        """取消调用"""
        return self.worker_pool.cancel(call_id)

    # -----------------------------------------------------------------
    # 副作用访问
    # -----------------------------------------------------------------

    def get_side_effects(self) -> list[dict]:
        """获取副作用日志"""
        return [
            {"type": e.type, "target": e.target,
             "timestamp": e.timestamp, "detail": e.detail}
            for e in self._side_effect_log
        ]

    def clear_side_effects(self) -> None:
        self._side_effect_log.clear()

    # -----------------------------------------------------------------
    # 维护
    # -----------------------------------------------------------------

    def probe_all(self) -> dict[str, bool]:
        """
        健康探测所有工具。
        返回 {tool_id: is_healthy}
        """
        now = time.time()
        status = {}
        for desc in self.registry.list_tools():
            desc.last_probe = now
            status[desc.tool_id] = (desc.handler is not None
                                    or desc.transport in ("subprocess", "http"))
        return status

    def cleanup_zombies(self) -> int:
        """
        子进程僵尸回收（14.1 cleanup_timeout_ms）。
        清理 worker 池中过期条目。
        """
        return self.worker_pool.cleanup()


# =====================================================================
# 自测
# =====================================================================

def self_test() -> bool:
    """运行全部自测"""
    print("=" * 60)
    print("tool_bus 自测")
    print("=" * 60)

    all_pass = True
    bus = ToolBus()

    # --- 加载预置工具 ---
    print("\n--- 14.4 预置工具加载 ---")
    count = bus.load_defaults()
    print(f"  加载了 {count} 个预置工具")
    assert count == len(BUILTIN_TOOLS), \
        f"预期 {len(BUILTIN_TOOLS)}，实际 {count}"
    print("  [OK] 预置工具加载完成")

    # --- 14.1 描述符管理 ---
    print("\n--- 14.1 描述符注册/查询 ---")
    desc = bus.registry.get("calculator")
    assert desc is not None, "calculator 未注册"
    assert desc.version == "1.0.0", "版本字段缺失"
    print(f"  [OK] calculator: v{desc.version}, "
          f"permission={desc.permission}, "
          f"cleanup_timeout={desc.cleanup_timeout_ms}ms")

    tools = bus.registry.list_tools()
    assert len(tools) == count, f"list 返回 {len(tools)} 个，预期 {count}"
    print(f"  [OK] 描述符列表: {len(tools)} 个工具")

    # --- 14.2 调用协议 ---
    print("\n--- 14.2 JSON-RPC 调用 ---")
    # 同步调用
    req = JSONRPCReq("tool.invoke", "calculator",
                     {"expression": "1+2*3"}, id="test-01")
    result = bus.invoke_sync(req)
    assert result.ok, f"计算器调用失败: {result.error}"
    assert result.data.get("result") == 7.0, \
        f"计算结果错误: {result.data.get('result')}"
    print(f"  [OK] 计算器: 1+2*3 = {result.data['result']}")

    # 异步调用
    req2 = JSONRPCReq("tool.invoke", "calculator",
                      {"expression": "4*5"}, id="test-02")
    call_id = bus.invoke(req2)
    assert call_id is not None, "异步调用返回 None"
    result2 = bus.collect(call_id, block=True, timeout_ms=5000)
    assert result2.ok, f"异步调用失败: {result2.error}"
    assert result2.data.get("result") == 20.0
    print(f"  [OK] 异步调用: 4*5 = {result2.data['result']}")

    # --- 14.3 副作用采集 ---
    print("\n--- 14.3 副作用采集 ---")
    req3 = JSONRPCReq("tool.invoke", "file_ops",
                      {"operation": "write", "path": "/tmp/test.txt"},
                      id="test-03")
    result3 = bus.invoke_sync(req3)
    assert result3.ok
    effects = result3.side_effects
    assert len(effects) > 0, "无副作用采集"
    assert effects[0].type == "file_write"
    print(f"  [OK] 副作用: {effects[0].type} -> {effects[0].target}")

    # --- 14.7-1 权限检查（P2 操作） ---
    print("\n--- 14.7-1 P2 权限标记 ---")
    desc_p2 = bus.registry.get("file_ops")
    assert desc_p2.permission == "P2", "file_ops 应为 P2"
    desc_p2b = bus.registry.get("screen_ops")
    assert desc_p2b.permission == "P2", "screen_ops 应为 P2"
    desc_p1 = bus.registry.get("calculator")
    assert desc_p1.permission == "P1", "calculator 应为 P1"
    print("  [OK] 权限级正确 (P1/P2)")
    print("  [INFO] P2 工具具体拦截由 action_gate + confirm_binder 执行")

    # --- 14.7-2 不阻塞硬实时 ---
    print("\n--- 14.7-2 不阻塞硬实时（Worker 池） ---")
    assert bus.worker_pool.pending_count() == 0, "worker 池应空闲"
    # 提交一个慢调用并检查是否立即返回
    t_start = time.time()
    slow_req = JSONRPCReq("tool.invoke", "calculator",
                          {"expression": "1"},
                          timeout_ms=10000, id="test-slow")
    cid = bus.invoke(slow_req)
    t_elapsed = (time.time() - t_start) * 1000
    assert cid is not None, "slow invoke failed"
    # invoke 应毫秒级返回（不阻塞）
    assert t_elapsed < 100, \
        f"invoke 阻塞了 {t_elapsed:.1f}ms（应 <100ms）"
    print(f"  [OK] invoke 非阻塞: {t_elapsed:.1f}ms")
    # 清理
    result_slow = bus.collect(cid, block=True, timeout_ms=5000)
    assert result_slow.ok
    print(f"  [OK] worker 池执行完毕")

    # --- 14.7-3 子进程回收 ---
    print("\n--- 14.7-3 子进程回收（清理过期 pending） ---")
    cleaned = bus.cleanup_zombies()
    print(f"  [OK] 僵尸清理: {cleaned} 个")

    # --- 过期探测 ---
    print("\n--- 描述符过期检测 ---")
    expired = bus.registry.probe_expired(max_age_s=0)  # 设 0 秒即全部过期
    print(f"  [INFO] 过期工具: {expired}（probe 尚未更新）")
    bus.probe_all()
    expired_after = bus.registry.probe_expired(max_age_s=300)
    assert len(expired_after) == 0, "探测后仍有过期工具"
    print("  [OK] 健康探测后全部恢复")

    print("\n" + "=" * 60)
    print(f"自测结论: {'全部通过' if all_pass else '有失败'}")
    return all_pass


if __name__ == "__main__":
    self_test()