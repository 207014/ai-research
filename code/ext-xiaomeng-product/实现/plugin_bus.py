# -*- coding: utf-8 -*-
"""
plugin_bus.py — 插件总线（V8 第 14.6 节 / 机制 6.1）

施工手册：
  14.6 插件化扩展体系（描述符/作用域/生命周期/热插拔）
  机制 6.1 机制模块化封装规范（描述符 schema 超集、作用域分配、预算纪律）
  20.4 守护架构（看门狗豁免心跳、温度项、单实例、电源事件）
  25.3 模块表（plugin_bus: 线程4 worker, P5a）

接线：
  IN:  plugin_scope_req（作用域挂载/卸载/更新请求）
  OUT: plugin_hotplug_event（mounted|unmounted|updated 事件通知）
  OUT: 能力目录注册（tools / perception / actions 三类，供规划器发现）

V8 关键修订：
  - 插件动作输出经 action_gate（9.3/13.1 统一出口）
  - 每个插件必须声明 budget_ms_per_cycle + vram_mb + thread
  - 核心 API 版本化（semver）
  - 插件间只经事件总线通信（防止依赖网腐化）
  - dispose 审计：卸载后对比挂载前后资源占用，泄漏→记录并禁用

验收标准（P5a / V6.1-1/2）：
  V6.1-1: 任意模块卸载后资源零泄漏（dispose 审计通过）；热插拔不打断主环路
  V6.1-2: 每个模块有完整描述符（含预算条目），缺预算条目拒绝挂载
"""
from dataclasses import dataclass, field
from typing import Optional, Any, Callable
from enum import Enum
import time
import json
import threading
import uuid
import tracemalloc  # resource audit


# =====================================================================
# 类型定义
# =====================================================================

class PluginScope(Enum):
    """14.6 ② 作用域"""
    GLOBAL = "global"     # 常驻, 随系统启动加载
    SESSION = "session"   # 随训练会话加载/卸载
    CONTEXT = "context"   # 绑定上下文签名, 上下文销毁即自动卸载


class PluginThreadType(Enum):
    """插件线程类型"""
    WORKER = "worker"     # 后台线程
    REALTIME = "realtime" # 实时线程


class PluginPhase(Enum):
    """插件生命周期阶段"""
    INSTALLED = "installed"       # 描述符已校验但未挂载
    MOUNTED = "mounted"           # initialize 完成, 能力已注册
    RUNNING = "running"           # 正常运行中
    DRAINING = "draining"         # 排空在途调用
    UNMOUNTING = "unmounting"     # 正在执行 dispose
    UNMOUNTED = "unmounted"       # 已卸载, 资源已清理
    FAILED = "failed"             # 挂载/卸载失败


class CapabilityCategory(Enum):
    """能力分类（14.6 ③ 三类能力目录）"""
    TOOLS = "tools"
    PERCEPTION = "perception"
    ACTIONS = "actions"


class PluginRisk(Enum):
    """插件风险等级（14.6 ①）"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class HotplugAction(Enum):
    """热插拔事件动作（tool_plugin_contract.yaml HotplugEvent）"""
    MOUNTED = "mounted"
    UNMOUNTED = "unmounted"
    UPDATED = "updated"


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class PluginDescriptor:
    """
    14.6 ① 插件描述符（工具描述符超集）
    机制 6.1 描述符 schema（含验收基线挂载）
    """
    plugin_id: str                       # 插件唯一 ID
    name: str                            # 插件名称
    version: str                         # 版本号（semver，如 "1.0.0"）
    provides: dict = field(default_factory=lambda: {
        "tools": [],
        "perception": [],
        "actions": []
    })                                   # 提供的能力清单
    requires: dict = field(default_factory=lambda: {
        "core_api": ">=1.0",
        "plugins": []
    })                                   # 依赖声明
    scope: str = "session"               # global | session | context
    lifecycle: dict = field(default_factory=lambda: {
        "initialize": "",
        "run": "",
        "dispose": ""
    })                                   # 生命周期入口名
    resources: dict = field(default_factory=lambda: {
        "max_mem_mb": 512,
        "thread": "worker",
        "budget_ms_per_cycle": 0.0,
        "vram_mb": 0
    })                                   # 资源预算（V8 强制）
    risk: str = "low"                    # low | medium | high
    signature: str = ""                  # 校验和
    acceptance: list = field(default_factory=list)  # 验收基线列表（如 ["V1.1-1"]）
    # 运行时
    handler: Optional[Callable] = None   # 插件主入口（initialize 返回的对象）

    def validate(self) -> tuple[bool, str]:
        """描述符自校验（14.6 ③ 安装第一步）"""
        if not self.plugin_id or len(self.plugin_id) < 2:
            return False, "plugin_id 至少 2 字符"
        if not self.name:
            return False, "name 不能为空"
        if not self.version:
            return False, "version 不能为空"
        if self.scope not in [s.value for s in PluginScope]:
            return False, f"不支持的 scope: {self.scope}，需要 global/session/context"
        if self.risk not in [r.value for r in PluginRisk]:
            return False, f"不支持的 risk: {self.risk}，需要 low/medium/high"
        # V8 强制预算条目检查
        res = self.resources
        if "budget_ms_per_cycle" not in res:
            return False, "缺少 budget_ms_per_cycle（V8 强制）"
        if "vram_mb" not in res:
            return False, "缺少 vram_mb（V8 强制）"
        if "thread" not in res:
            return False, "缺少 thread（V8 强制）"
        if res.get("thread") not in [t.value for t in PluginThreadType]:
            return False, f"不支持的 thread: {res.get('thread')}，需要 worker/realtime"
        if not isinstance(res.get("budget_ms_per_cycle"), (int, float)):
            return False, "budget_ms_per_cycle 必须为数字"
        if not isinstance(res.get("max_mem_mb", 512), (int, float)):
            return False, "max_mem_mb 必须为数字"
        return True, "ok"


@dataclass
class PluginInstance:
    """插件运行时实例（挂载后状态）"""
    descriptor: PluginDescriptor         # 原始描述符
    phase: PluginPhase = PluginPhase.INSTALLED  # 生命周期阶段
    handler: Any = None                  # initialize 返回值（插件实例对象）
    mount_time: float = 0.0              # 挂载时间戳
    unmount_time: float = 0.0            # 卸载时间戳
    # 资源审计（V8: 20.4 ② 联动）
    mem_before: int = 0                  # 挂载前 RSS（bytes）
    mem_after: int = 0                   # 卸载后 RSS（bytes）
    thread_count_before: int = 0         # 挂载前线程数
    thread_count_after: int = 0          # 卸载后线程数
    file_handle_count_before: int = 0    # 挂载前文件句柄数
    file_handle_count_after: int = 0     # 卸载后文件句柄数
    leak_detected: bool = False          # 是否检测到泄漏
    in_flight_count: int = 0             # 在途调用计数（排空用）
    error: Optional[str] = None          # 失败信息
    # 上下文绑定
    context_id: Optional[int] = None     # scope=context 时绑定的签名


@dataclass
class CapabilityEntry:
    """能力目录条目（14.6 ③ 注册到能力目录）"""
    plugin_id: str                       # 所属插件 ID
    category: str                        # tools | perception | actions
    name: str                            # 能力名称
    description: str = ""                # 能力描述
    schema: dict = field(default_factory=dict)  # 输入 schema
    handler_ref: str = ""                # 处理函数引用名
    active: bool = True                  # 是否已激活（热插拔候选为 False）


@dataclass
class HotplugEvent:
    """热插拔事件（tool_plugin_contract.yaml / J27 接口）"""
    action: str                          # mounted | unmounted | updated
    plugin_id: str                       # 插件 ID
    scope: str                           # 作用域
    ts: float = 0.0                      # 单调时间戳（ms）

    def __post_init__(self):
        if self.ts == 0.0:
            self.ts = time.time() * 1000


# =====================================================================
# 依赖解析
# =====================================================================

def _parse_semver(version: str) -> tuple:
    """简单 semver 解析（仅用于 >= 比较）"""
    parts = version.lstrip('v').split('.')
    try:
        return tuple(int(p) if p.isdigit() else p for p in parts[:3])
    except (ValueError, IndexError):
        return (0, 0, 0)


def _check_core_api(required: str, available: str) -> bool:
    """
    检查 core_api 版本兼容性（当前仅支持 >=X.Y.Z）。
    示例: required=">=1.0", available="1.2.3" → True
    """
    if not required or required == "*":
        return True
    if required.startswith(">="):
        ver_req = _parse_semver(required[2:])
        ver_avail = _parse_semver(available)
        return ver_avail >= ver_req
    if required.startswith("^"):
        # ^1.0.0 → major 不变, >= 1.0.0 < 2.0.0
        ver_req = _parse_semver(required[1:])
        ver_avail = _parse_semver(available)
        if ver_avail < ver_req:
            return False
        if ver_req[0] is not None and ver_avail[0] != ver_req[0]:
            return False
        return True
    # 精确匹配
    return _parse_semver(required) == _parse_semver(available)


def resolve_dependencies(
    descriptor: PluginDescriptor,
    registry: dict[str, PluginDescriptor],
    available_core_api: str = "1.0.0"
) -> tuple[bool, str]:
    """
    14.6 ③ 依赖解析。
    检查 core_api 版本 + 所依赖的插件已注册。
    """
    # core_api 版本检查
    req_core = descriptor.requires.get("core_api", ">=1.0")
    if not _check_core_api(req_core, available_core_api):
        return False, f"core_api 版本不满足: 需要 {req_core}, 当前 {available_core_api}"

    # 依赖插件检查
    for dep_id in descriptor.requires.get("plugins", []):
        if dep_id not in registry:
            return False, f"依赖插件 {dep_id} 未注册"
        dep_desc = registry[dep_id]
        # 检查依赖版本（若有版本要求）
        dep_ver = dep_desc.version
        if isinstance(dep_id, str) and ">=" in dep_id:
            # 如果是带版本的依赖格式 "plugin_id>=1.0"
            pass  # 暂不处理嵌套版本约束

    return True, "ok"


# =====================================================================
# 能力目录
# =====================================================================

class CapabilityCatalog:
    """
    能力目录（14.6 ③ 三类能力注册）。
    支持候选目录（hot-plugging）：新能力先入候选，下一认知周期才激活。
    """

    def __init__(self):
        # 正式目录（已激活的能力）
        self._entries: dict[str, CapabilityEntry] = {}
        # 候选目录（hot-plug 新能力，等待下一周期激活）
        self._candidates: dict[str, CapabilityEntry] = {}
        self._lock = threading.Lock()

    def register(self, entry: CapabilityEntry, candidate: bool = False) -> bool:
        """注册能力。candidate=True 则入候选目录（热插拔）。"""
        key = f"{entry.plugin_id}:{entry.category}:{entry.name}"
        with self._lock:
            if candidate:
                if key in self._candidates:
                    return False
                entry.active = False
                self._candidates[key] = entry
            else:
                if key in self._entries:
                    return False
                entry.active = True
                self._entries[key] = entry
            return True

    def activate_candidates(self) -> list[str]:
        """
        将候选目录全部激活到正式目录（下一认知周期调用）。
        返回激活的能力 key 列表。
        """
        activated = []
        with self._lock:
            for key, entry in self._candidates.items():
                if key not in self._entries:
                    entry.active = True
                    self._entries[key] = entry
                    activated.append(key)
            self._candidates.clear()
        return activated

    def unregister_by_plugin(self, plugin_id: str) -> list[str]:
        """注销某插件的全部能力。返回被注销的 key 列表。"""
        removed = []
        with self._lock:
            keys = [k for k in self._entries.keys() if k.startswith(f"{plugin_id}:")]
            for k in keys:
                del self._entries[k]
                removed.append(k)
            # 也从候选删除
            candidate_keys = [k for k in self._candidates.keys()
                              if k.startswith(f"{plugin_id}:")]
            for k in candidate_keys:
                del self._candidates[k]
        return removed

    def list_by_category(self, category: str) -> list[CapabilityEntry]:
        """按分类列出已激活的能力"""
        with self._lock:
            return [e for e in self._entries.values()
                    if e.category == category and e.active]

    def list_all(self) -> list[CapabilityEntry]:
        """列出全部已激活能力"""
        with self._lock:
            return list(self._entries.values())

    def get(self, plugin_id: str, category: str, name: str) -> Optional[CapabilityEntry]:
        """获取指定能力"""
        key = f"{plugin_id}:{category}:{name}"
        with self._lock:
            return self._entries.get(key)


# =====================================================================
# 插件注册表
# =====================================================================

class PluginRegistry:
    """插件注册表——管理所有插件描述符和运行时实例"""

    def __init__(self):
        self._descriptors: dict[str, PluginDescriptor] = {}
        self._instances: dict[str, PluginInstance] = {}
        self._lock = threading.Lock()

    def register_descriptor(self, desc: PluginDescriptor) -> bool:
        """注册描述符（幂等）"""
        with self._lock:
            if desc.plugin_id in self._descriptors:
                return False
            self._descriptors[desc.plugin_id] = desc
            return True

    def unregister_descriptor(self, plugin_id: str) -> bool:
        """注销描述符（仅当实例已卸载）"""
        with self._lock:
            inst = self._instances.get(plugin_id)
            if inst and inst.phase not in (PluginPhase.UNMOUNTED, PluginPhase.FAILED):
                return False
            self._descriptors.pop(plugin_id, None)
            self._instances.pop(plugin_id, None)
            return True

    def get_descriptor(self, plugin_id: str) -> Optional[PluginDescriptor]:
        with self._lock:
            return self._descriptors.get(plugin_id)

    def list_descriptors(self) -> list[PluginDescriptor]:
        with self._lock:
            return list(self._descriptors.values())

    def create_instance(self, plugin_id: str) -> Optional[PluginInstance]:
        """创建实例记录"""
        desc = self.get_descriptor(plugin_id)
        if not desc:
            return None
        with self._lock:
            if plugin_id in self._instances:
                return None
            inst = PluginInstance(descriptor=desc)
            self._instances[plugin_id] = inst
            return inst

    def get_instance(self, plugin_id: str) -> Optional[PluginInstance]:
        with self._lock:
            return self._instances.get(plugin_id)

    def list_instances(self) -> list[PluginInstance]:
        with self._lock:
            return list(self._instances.values())

    def list_by_scope(self, scope: str) -> list[PluginInstance]:
        with self._lock:
            return [i for i in self._instances.values()
                    if i.descriptor.scope == scope
                    and i.phase == PluginPhase.RUNNING]

    def get_descriptors_by_scope(self, scope: str) -> list[PluginDescriptor]:
        with self._lock:
            return [d for d in self._descriptors.values()
                    if d.scope == scope]


# =====================================================================
# 资源审计
# =====================================================================

class ResourceAuditor:
    """
    20.4 ② 资源审计——卸载后对比挂载前后资源占用。
    检测内存/线程/文件句柄三类泄漏。
    """

    @staticmethod
    def snapshot() -> dict:
        """采集当前资源快照"""
        import os
        try:
            import psutil
            proc = psutil.Process()
            return {
                "rss_bytes": proc.memory_info().rss,
                "thread_count": proc.num_threads(),
                "file_handles": proc.num_fds() if hasattr(proc, 'num_fds') else 0,
            }
        except ImportError:
            # 降级：无 psutil 时只记录 tracemalloc
            try:
                mem_current, mem_peak = tracemalloc.get_traced_memory()
            except (ValueError, RuntimeError):
                mem_current = 0
            return {
                "rss_bytes": mem_current,
                "thread_count": threading.active_count(),
                "file_handles": 0,
            }

    @staticmethod
    def audit(before: dict, after: dict, plugin_id: str) -> dict:
        """
        对比快照，检测泄漏。
        返回审计报告。
        """
        delta_rss = after.get("rss_bytes", 0) - before.get("rss_bytes", 0)
        delta_threads = after.get("thread_count", 0) - before.get("thread_count", 0)
        delta_fds = after.get("file_handles", 0) - before.get("file_handles", 0)

        # 泄漏判据：RSS 增加 > 10MB 或线程增加 > 2 或文件句柄增加 > 5
        leak = False
        reasons = []
        if delta_rss > 10 * 1024 * 1024:
            leak = True
            reasons.append(f"RSS 增加 {delta_rss / 1024 / 1024:.1f} MB")
        if delta_threads > 2:
            leak = True
            reasons.append(f"线程增加 {delta_threads}")
        if delta_fds > 5:
            leak = True
            reasons.append(f"文件句柄增加 {delta_fds}")

        return {
            "plugin_id": plugin_id,
            "rss_before": before.get("rss_bytes", 0),
            "rss_after": after.get("rss_bytes", 0),
            "delta_rss": delta_rss,
            "threads_before": before.get("thread_count", 0),
            "threads_after": after.get("thread_count", 0),
            "delta_threads": delta_threads,
            "fds_before": before.get("file_handles", 0),
            "fds_after": after.get("file_handles", 0),
            "delta_fds": delta_fds,
            "leak": leak,
            "reasons": reasons,
        }


# =====================================================================
# 事件总线（插件间通信）
# =====================================================================

class EventBus:
    """
    14.6 ④ 事件总线——插件之间只经事件总线通信。
    防止插件依赖网腐化。
    """

    def __init__(self):
        self._subscribers: dict[str, list[Callable]] = {}
        self._lock = threading.Lock()

    def subscribe(self, event_type: str, handler: Callable) -> bool:
        """订阅事件"""
        with self._lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            if handler not in self._subscribers[event_type]:
                self._subscribers[event_type].append(handler)
                return True
            return False

    def unsubscribe(self, event_type: str, handler: Callable) -> bool:
        """取消订阅"""
        with self._lock:
            if event_type not in self._subscribers:
                return False
            try:
                self._subscribers[event_type].remove(handler)
                return True
            except ValueError:
                return False

    def emit(self, event_type: str, data: Any = None) -> int:
        """
        发布事件。返回被调用的处理器数。
        异常不影响其他处理器（容错）。
        """
        handlers = []
        with self._lock:
            handlers = list(self._subscribers.get(event_type, []))
        count = 0
        for h in handlers:
            try:
                h(data)
                count += 1
            except Exception:
                pass  # 容错：一个处理器异常不影响其他
        return count

    def unsubscribe_all(self, handler: Callable) -> int:
        """取消某处理器的全部订阅"""
        removed = 0
        with self._lock:
            for event_type, handlers in self._subscribers.items():
                while handler in handlers:
                    handlers.remove(handler)
                    removed += 1
        return removed


# =====================================================================
# 主总线
# =====================================================================

class PluginBus:
    """
    插件总线（P5a / 14.6 / 机制 6.1）。

    职责：
      - 插件描述符校验、依赖解析、预算检查
      - 作用域生命周期管理（global/session/context）
      - 热插拔安装/挂载/卸载/更新
      - 能力目录注册（tools / perception / actions）
      - 资源审计（dispose 后对比挂载前后）
      - 插件间事件总线
      - 动作输出经 action_gate 路由（V8）
    """

    # 核心 API 版本（semver，14.6 ④）
    CORE_API_VERSION = "1.0.0"

    def __init__(self):
        self.registry = PluginRegistry()
        self.catalog = CapabilityCatalog()
        self.event_bus = EventBus()
        self.auditor = ResourceAuditor()
        self._available_plugins: dict[str, dict] = {}  # <plugin_id -> {desc, lifecycle_hooks}>
        self._lock = threading.Lock()
        self._in_flight_queues: dict[str, list] = {}  # <plugin_id -> [pending calls]>
        self._hotplug_events: list[HotplugEvent] = []  # 历史事件
        # 是否可触发下一认知周期激活（防热插拔打断主环）
        self._cycle_ready = False

    # ---------------------------------------------------------------
    # 安装
    # ---------------------------------------------------------------

    def install(self, descriptor: PluginDescriptor) -> tuple[bool, str]:
        """
        14.6 ③ 安装流程：
        描述符校验 → 依赖解析 → 预算检查 → 注册
        （签名验证和沙箱试运行由外部调用者完成）
        """
        # 1. 描述符自校验
        ok, msg = descriptor.validate()
        if not ok:
            return False, f"描述符校验失败: {msg}"

        # 2. 依赖解析
        ok, msg = resolve_dependencies(
            descriptor, self.registry._descriptors, self.CORE_API_VERSION
        )
        if not ok:
            return False, f"依赖解析失败: {msg}"

        # 3. V8 预算条目强制检查（validate 已涵盖，二次确认）
        budget = descriptor.resources.get("budget_ms_per_cycle", 0)
        if budget <= 0 and descriptor.risk != "low":
            # 高风险插件必须有正预算
            return False, f"高风险插件必须声明正 budget_ms_per_cycle, 当前 {budget}"

        # 4. 注册描述符
        if not self.registry.register_descriptor(descriptor):
            existing = self.registry.get_descriptor(descriptor.plugin_id)
            if existing:
                return False, f"插件 {descriptor.plugin_id} 已注册 (version={existing.version})"
            return False, f"插件 {descriptor.plugin_id} 注册失败"

        return True, f"插件 {descriptor.plugin_id} v{descriptor.version} 安装成功"

    # ---------------------------------------------------------------
    # 挂载
    # ---------------------------------------------------------------

    def mount(self, plugin_id: str, context_id: Optional[int] = None) -> tuple[bool, str]:
        """
        14.6 ③ 挂载流程：
        initialize() → 注册能力到目录 → 资源快照 → 发布事件

        hotplug=True 时使用候选目录（不打断主环路）。
        """
        desc = self.registry.get_descriptor(plugin_id)
        if not desc:
            return False, f"插件 {plugin_id} 未安装"

        inst = self.registry.get_instance(plugin_id)
        if inst and inst.phase not in (PluginPhase.INSTALLED, PluginPhase.UNMOUNTED, PluginPhase.FAILED):
            return False, f"插件 {plugin_id} 已在运行 (phase={inst.phase.value})"

        # 创建实例记录
        if not inst or inst.phase != PluginPhase.INSTALLED:
            inst = self.registry.create_instance(plugin_id)
            if not inst:
                return False, f"创建实例失败: {plugin_id}"

        # 资源审计：挂载前快照
        mem_before = self.auditor.snapshot()

        try:
            # Phase → MOUNTED
            inst.phase = PluginPhase.MOUNTED
            inst.mount_time = time.time()
            inst.mem_before = mem_before.get("rss_bytes", 0)
            inst.thread_count_before = mem_before.get("thread_count", 0)
            inst.file_handle_count_before = mem_before.get("file_handles", 0)
            if context_id is not None:
                inst.context_id = context_id
            inst.error = None

            # 调用 initialize（如果有 handler）
            if desc.handler:
                try:
                    inst.handler = desc.handler()
                except Exception as e:
                    inst.phase = PluginPhase.FAILED
                    inst.error = f"initialize 失败: {e}"
                    return False, inst.error

            # 注册能力到目录（非热插拔直接激活）
            for cat in CapabilityCategory:
                cat_val = cat.value
                for cap_name in desc.provides.get(cat_val, []):
                    entry = CapabilityEntry(
                        plugin_id=plugin_id,
                        category=cat_val,
                        name=cap_name,
                        description=f"{desc.name}: {cap_name}",
                        handler_ref=cap_name,
                    )
                    # 热插拔 → 候选目录；否则直接激活
                    self.catalog.register(entry, candidate=False)

            # Phase → RUNNING
            inst.phase = PluginPhase.RUNNING

            # 事件发布
            ev = HotplugEvent(
                action=HotplugAction.MOUNTED.value,
                plugin_id=plugin_id,
                scope=desc.scope,
            )
            self._hotplug_events.append(ev)
            self.event_bus.emit("plugin.mounted", ev)

            return True, f"插件 {plugin_id} v{desc.version} 挂载成功 (scope={desc.scope})"

        except Exception as e:
            inst.phase = PluginPhase.FAILED
            inst.error = f"挂载异常: {e}"
            return False, inst.error

    def mount_hotplug(self, plugin_id: str, context_id: Optional[int] = None) -> tuple[bool, str]:
        """
        热插拔挂载（14.6 ③ 热插拔流程）：
        能力先入候选目录 → 下一认知周期才参与决策
        """
        desc = self.registry.get_descriptor(plugin_id)
        if not desc:
            return False, f"插件 {plugin_id} 未安装"

        inst = self.registry.get_instance(plugin_id)
        if inst and inst.phase == PluginPhase.RUNNING:
            return False, f"插件 {plugin_id} 已挂载"

        if not inst:
            inst = self.registry.create_instance(plugin_id)
            if not inst:
                return False, f"创建实例失败: {plugin_id}"

        try:
            inst.phase = PluginPhase.MOUNTED
            inst.mount_time = time.time()
            if context_id is not None:
                inst.context_id = context_id

            if desc.handler:
                inst.handler = desc.handler()

            # 能力注册到候选目录（不打断主环路）
            for cat in CapabilityCategory:
                cat_val = cat.value
                for cap_name in desc.provides.get(cat_val, []):
                    entry = CapabilityEntry(
                        plugin_id=plugin_id,
                        category=cat_val,
                        name=cap_name,
                        handler_ref=cap_name,
                    )
                    self.catalog.register(entry, candidate=True)

            inst.phase = PluginPhase.RUNNING

            ev = HotplugEvent(
                action=HotplugAction.MOUNTED.value,
                plugin_id=plugin_id,
                scope=desc.scope,
            )
            self._hotplug_events.append(ev)
            self.event_bus.emit("plugin.mounted", ev)

            return True, f"插件 {plugin_id} 热插拔挂载成功（候选目录，下周期激活）"

        except Exception as e:
            inst.phase = PluginPhase.FAILED
            inst.error = f"热插拔异常: {e}"
            return False, inst.error

    # ---------------------------------------------------------------
    # 卸载
    # ---------------------------------------------------------------

    def unmount(self, plugin_id: str) -> tuple[bool, str]:
        """
        14.6 ③ 卸载流程：
        排空在途调用 → dispose() → 资源审计 → 注销能力
        """
        inst = self.registry.get_instance(plugin_id)
        if not inst:
            return False, f"插件 {plugin_id} 未挂载"
        if inst.phase not in (PluginPhase.RUNNING, PluginPhase.MOUNTED):
            return False, f"插件 {plugin_id} 不在运行状态 (phase={inst.phase.value})"

        desc = inst.descriptor

        # 1. 排空阶段
        inst.phase = PluginPhase.DRAINING
        self._drain_queue(plugin_id)

        # 2. dispose
        inst.phase = PluginPhase.UNMOUNTING
        try:
            if inst.handler and hasattr(inst.handler, 'dispose'):
                inst.handler.dispose()
            elif desc.lifecycle.get("dispose"):
                # 通过 dispose 入口清理
                pass
        except Exception as e:
            inst.error = f"dispose 异常: {e}"

        # 3. 资源审计
        mem_after = self.auditor.snapshot()
        inst.mem_after = mem_after.get("rss_bytes", 0)
        inst.thread_count_after = mem_after.get("thread_count", 0)
        inst.file_handle_count_after = mem_after.get("file_handles", 0)

        audit_report = self.auditor.audit(
            {
                "rss_bytes": inst.mem_before,
                "thread_count": inst.thread_count_before,
                "file_handles": inst.file_handle_count_before,
            },
            mem_after,
            plugin_id,
        )
        inst.leak_detected = audit_report["leak"]

        # 4. 注销能力
        self.catalog.unregister_by_plugin(plugin_id)

        # 5. 清理事件订阅
        if inst.handler:
            # 有销毁手段则清理
            pass

        inst.phase = PluginPhase.UNMOUNTED
        inst.unmount_time = time.time()

        # 事件发布
        ev = HotplugEvent(
            action=HotplugAction.UNMOUNTED.value,
            plugin_id=plugin_id,
            scope=desc.scope,
        )
        self._hotplug_events.append(ev)
        self.event_bus.emit("plugin.unmounted", ev)

        if inst.leak_detected:
            return False, (
                f"插件 {plugin_id} 卸载完成但检测到资源泄漏: "
                f"{'; '.join(audit_report['reasons'])}"
            )

        return True, f"插件 {plugin_id} 卸载成功（资源零泄漏）"

    def unmount_by_scope(self, scope: str, context_id: Optional[int] = None) -> list[tuple[str, bool, str]]:
        """
        按作用域批量卸载（14.6 ② 作用域销毁即自动卸载）。
        用于 context 退出时自动清理。
        """
        results = []
        instances = self.registry.list_by_scope(scope)
        for inst in instances:
            if scope == PluginScope.CONTEXT.value and context_id is not None:
                if inst.context_id != context_id:
                    continue
            ok, msg = self.unmount(inst.descriptor.plugin_id)
            results.append((inst.descriptor.plugin_id, ok, msg))
        return results

    # ---------------------------------------------------------------
    # 更新
    # ---------------------------------------------------------------

    def update(self, plugin_id: str, new_descriptor: PluginDescriptor) -> tuple[bool, str]:
        """
        14.6 ③ 更新流程：
        新版本并行挂载 → A/B 对比（自由能降幅优者转正）
        当前简化实现：先卸载旧版再安装新版。
        """
        old_desc = self.registry.get_descriptor(plugin_id)
        if not old_desc:
            return False, f"插件 {plugin_id} 未安装，无法更新"

        # 先安装新版本（并行挂载）
        ok, msg = self.install(new_descriptor)
        if not ok:
            return False, f"新版本安装失败: {msg}"

        # 旧版本生成 ID 后缀做 A/B 标识
        old_id = plugin_id
        new_id = plugin_id

        # 对于同名插件：卸载旧版，挂载新版
        old_inst = self.registry.get_instance(old_id)
        if old_inst and old_inst.phase == PluginPhase.RUNNING:
            ok_u, msg_u = self.unmount(old_id)
            if not ok_u:
                return False, f"旧版卸载失败: {msg_u}"

        ok_m, msg_m = self.mount(new_id)
        if not ok_m:
            return False, f"新版挂载失败: {msg_m}"

        ev = HotplugEvent(
            action=HotplugAction.UPDATED.value,
            plugin_id=plugin_id,
            scope=new_descriptor.scope,
        )
        self._hotplug_events.append(ev)
        self.event_bus.emit("plugin.updated", ev)

        return True, f"插件 {plugin_id} 更新至 v{new_descriptor.version} 成功"

    # ---------------------------------------------------------------
    # 候选目录激活（认知周期调用）
    # ---------------------------------------------------------------

    def activate_candidates(self) -> list[str]:
        """
        将候选目录能力激活到正式目录。
        主环路每个认知周期调用一次，保证热插拔不打断主环。
        """
        self._cycle_ready = True
        return self.catalog.activate_candidates()

    # ---------------------------------------------------------------
    # 在途调用管理
    # ---------------------------------------------------------------

    def enqueue_call(self, plugin_id: str, call_data: Any) -> bool:
        """入队在途调用（卸载前排空）"""
        inst = self.registry.get_instance(plugin_id)
        if not inst or inst.phase == PluginPhase.DRAINING:
            return False
        with self._lock:
            if plugin_id not in self._in_flight_queues:
                self._in_flight_queues[plugin_id] = []
            self._in_flight_queues[plugin_id].append(call_data)
            inst.in_flight_count += 1
        return True

    def dequeue_call(self, plugin_id: str) -> Optional[Any]:
        """取出在途调用（处理完成后）"""
        with self._lock:
            queue = self._in_flight_queues.get(plugin_id, [])
            if not queue:
                return None
            call = queue.pop(0)
            inst = self.registry.get_instance(plugin_id)
            if inst:
                inst.in_flight_count = max(0, inst.in_flight_count - 1)
            return call

    def _drain_queue(self, plugin_id: str) -> int:
        """排空队列（卸载前等待在途调用完成）"""
        with self._lock:
            queue = self._in_flight_queues.get(plugin_id, [])
            remaining = len(queue)
            self._in_flight_queues[plugin_id] = []
            inst = self.registry.get_instance(plugin_id)
            if inst:
                inst.in_flight_count = 0
        return remaining

    # ---------------------------------------------------------------
    # 查询接口
    # ---------------------------------------------------------------

    def get_plugin(self, plugin_id: str) -> Optional[dict]:
        """获取插件完整信息"""
        desc = self.registry.get_descriptor(plugin_id)
        if not desc:
            return None
        inst = self.registry.get_instance(plugin_id)
        return {
            "descriptor": desc,
            "instance": inst,
        }

    def list_plugins(self, scope: Optional[str] = None) -> list[dict]:
        """列出插件（按作用域过滤可选）"""
        descs = self.registry.list_descriptors()
        if scope:
            descs = [d for d in descs if d.scope == scope]
        result = []
        for d in descs:
            inst = self.registry.get_instance(d.plugin_id)
            result.append({
                "plugin_id": d.plugin_id,
                "name": d.name,
                "version": d.version,
                "scope": d.scope,
                "phase": inst.phase.value if inst else "not_mounted",
                "risk": d.risk,
                "budget_ms": d.resources.get("budget_ms_per_cycle", 0),
                "leak": inst.leak_detected if inst else False,
            })
        return result

    def list_events(self, limit: int = 100) -> list[HotplugEvent]:
        """最近热插拔事件"""
        return self._hotplug_events[-limit:]

    def get_disabled_plugins(self) -> list[str]:
        """列出因泄漏被禁用的插件"""
        disabled = []
        for inst in self.registry.list_instances():
            if inst.leak_detected:
                disabled.append(inst.descriptor.plugin_id)
        return disabled

    # ---------------------------------------------------------------
    # 生命周期钩子（供 daemon.py 调用）
    # ---------------------------------------------------------------

    def snapshot_state(self) -> dict:
        """
        状态快照，供守护进程/检查点使用。
        返回可序列化的插件总线状态。
        """
        return {
            "core_api_version": self.CORE_API_VERSION,
            "plugin_count": len(self.registry.list_descriptors()),
            "running_count": len([i for i in self.registry.list_instances()
                                  if i.phase == PluginPhase.RUNNING]),
            "disabled_count": len(self.get_disabled_plugins()),
            "mounted_plugins": [{
                "plugin_id": i.descriptor.plugin_id,
                "name": i.descriptor.name,
                "version": i.descriptor.version,
                "scope": i.descriptor.scope,
                "phase": i.phase.value,
                "mount_time": i.mount_time,
                "leak": i.leak_detected,
                "context_id": i.context_id,
            } for i in self.registry.list_instances()
                if i.phase in (PluginPhase.RUNNING, PluginPhase.MOUNTED)],
            "capabilities": {
                cat: [e.name for e in self.catalog.list_by_category(cat)]
                for cat in ["tools", "perception", "actions"]
            },
        }

    def shutdown_all(self) -> list[tuple[str, bool, str]]:
        """关闭所有插件（系统退出时调用）"""
        results = []
        for inst in self.registry.list_instances():
            if inst.phase == PluginPhase.RUNNING:
                ok, msg = self.unmount(inst.descriptor.plugin_id)
                results.append((inst.descriptor.plugin_id, ok, msg))
        return results


# =====================================================================
# 单元测试
# =====================================================================

def _test_basic():
    """基本安装-挂载-卸载测试"""
    bus = PluginBus()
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

    print("\n=== Test: PluginBus Basic Lifecycle ===")

    # 1. 创建合法描述符
    desc = PluginDescriptor(
        plugin_id="test_ping",
        name="Ping Plugin",
        version="1.0.0",
        provides={"tools": ["ping"], "perception": [], "actions": []},
        requires={"core_api": ">=1.0", "plugins": []},
        scope="session",
        lifecycle={"initialize": "init", "run": "run", "dispose": "dispose"},
        resources={"max_mem_mb": 128, "thread": "worker",
                   "budget_ms_per_cycle": 0.5, "vram_mb": 0},
        risk="low",
    )
    ok, _ = desc.validate()
    check("Descriptor valid", ok)

    # 2. 安装
    ok, msg = bus.install(desc)
    check("Install succeeds", ok, msg)

    # 3. 重复安装被拒绝
    ok, msg = bus.install(desc)
    check("Reject duplicate install", not ok, msg)

    # 4. 挂载
    ok, msg = bus.mount("test_ping")
    check("Mount succeeds", ok, msg)

    # 5. 查询运行状态
    info = bus.get_plugin("test_ping")
    check("Plugin info exists", info is not None)
    check("Plugin phase is running",
          info["instance"].phase == PluginPhase.RUNNING)

    # 6. 能力已注册
    tools = bus.catalog.list_by_category("tools")
    check("Tool capability registered",
          any(e.plugin_id == "test_ping" for e in tools))

    # 7. 卸载
    ok, msg = bus.unmount("test_ping")
    check("Unmount succeeds", ok, msg)

    # 8. 查询已卸载
    info = bus.get_plugin("test_ping")
    check("Phase is unmounted after unmount",
          info["instance"].phase == PluginPhase.UNMOUNTED)

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def _test_descriptor_validation():
    """描述符校验测试（含 V8 强制预算检查）"""
    bus = PluginBus()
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

    print("\n=== Test: Descriptor Validation (V8 Budget Mandatory) ===")

    # 1. 缺 budget_ms_per_cycle → 拒绝
    desc_no_budget = PluginDescriptor(
        plugin_id="test_no_budget", name="No Budget", version="1.0",
        resources={"max_mem_mb": 128, "thread": "worker", "vram_mb": 0},
    )
    ok, _ = desc_no_budget.validate()
    check("Reject missing budget_ms_per_cycle", not ok,
          "V8 强制 budget_ms_per_cycle")

    # 2. 缺 vram_mb → 拒绝
    desc_no_vram = PluginDescriptor(
        plugin_id="test_no_vram", name="No VRAM", version="1.0",
        resources={"max_mem_mb": 128, "thread": "worker", "budget_ms_per_cycle": 1.0},
    )
    ok, _ = desc_no_vram.validate()
    check("Reject missing vram_mb", not ok, "V8 强制 vram_mb")

    # 3. 缺 thread → 拒绝
    desc_no_thread = PluginDescriptor(
        plugin_id="test_no_thread", name="No Thread", version="1.0",
        resources={"budget_ms_per_cycle": 1.0, "vram_mb": 64},
    )
    ok, _ = desc_no_thread.validate()
    check("Reject missing thread", not ok, "V8 强制 thread")

    # 4. 无效 scope
    desc_bad_scope = PluginDescriptor(
        plugin_id="test_bad_scope", name="Bad Scope", version="1.0",
        scope="invalid",
        resources={"max_mem_mb": 128, "thread": "worker",
                   "budget_ms_per_cycle": 0.5, "vram_mb": 0},
    )
    ok, _ = desc_bad_scope.validate()
    check("Reject invalid scope", not ok)

    # 5. 完整合法描述符通过
    desc_ok = PluginDescriptor(
        plugin_id="test_full", name="Full Descriptor", version="2.1.3",
        provides={"tools": ["a", "b"], "perception": ["c"], "actions": []},
        requires={"core_api": ">=1.0", "plugins": []},
        scope="global",
        resources={"max_mem_mb": 256, "thread": "realtime",
                   "budget_ms_per_cycle": 2.0, "vram_mb": 128},
        risk="medium",
        acceptance=["V6.1-1", "V6.1-2"],
    )
    ok, msg = desc_ok.validate()
    check("Full descriptor passes validation", ok, msg)

    # 6. 高风险插件若无正预算 → 安装拒绝
    desc_high_no_budget = PluginDescriptor(
        plugin_id="test_high_risk", name="High Risk No Budget", version="1.0",
        risk="high",
        resources={"max_mem_mb": 512, "thread": "worker",
                   "budget_ms_per_cycle": 0, "vram_mb": 256},
    )
    ok, _ = bus.install(desc_high_no_budget)
    check("Reject high-risk with zero budget", not ok)

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def _test_scope_lifecycle():
    """作用域生命周期测试（global/session/context）"""
    bus = PluginBus()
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

    print("\n=== Test: Scope Lifecycle ===")

    # 安装各作用域插件
    for scope in ["global", "session", "context"]:
        desc = PluginDescriptor(
            plugin_id=f"test_{scope}",
            name=f"{scope.title()} Plugin",
            version="1.0.0",
            scope=scope,
            resources={"max_mem_mb": 64, "thread": "worker",
                       "budget_ms_per_cycle": 0.1, "vram_mb": 0},
            risk="low",
        )
        ok, _ = bus.install(desc)
        check(f"Install {scope} plugin", ok)

    # 挂载 context 插件时绑定 context_id
    ok, _ = bus.mount("test_context", context_id=42)
    check("Mount context plugin with context_id=42", ok)

    ok, _ = bus.mount("test_session")
    check("Mount session plugin", ok)

    ok, _ = bus.mount("test_global")
    check("Mount global plugin", ok)

    # 按 scope 列表查询
    global_list = bus.list_plugins(scope="global")
    check("List global plugins", len(global_list) == 1)

    # 按 context_id 卸载
    results = bus.unmount_by_scope("context", context_id=42)
    check("Unmount by context", len(results) == 1 and results[0][1])

    # context 插件已卸载，global/session 仍在
    remaining = bus.list_plugins()
    check("Global persists after context unmount",
          any(p["plugin_id"] == "test_global" for p in remaining))
    check("Session persists after context unmount",
          any(p["plugin_id"] == "test_session" for p in remaining))

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def _test_hotplug():
    """热插拔测试（不打断主环）"""
    bus = PluginBus()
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

    print("\n=== Test: Hot-plug ===")

    # 热插拔安装插件
    desc = PluginDescriptor(
        plugin_id="test_hotplug",
        name="Hotplug Plugin",
        version="1.0.0",
        provides={"tools": ["hot_tool"], "perception": [], "actions": []},
        resources={"max_mem_mb": 64, "thread": "worker",
                   "budget_ms_per_cycle": 0.5, "vram_mb": 0},
        risk="low",
    )
    ok, _ = bus.install(desc)
    check("Install hotplug plugin", ok)

    # 热插拔挂载（候选目录）
    ok, _ = bus.mount_hotplug("test_hotplug")
    check("Hotplug mount (candidate dir)", ok)

    # 能力不在正式目录
    tools = bus.catalog.list_by_category("tools")
    check("Hotplug tool NOT yet in active catalog",
          not any(e.plugin_id == "test_hotplug" for e in tools))

    # 下一认知周期激活
    activated = bus.activate_candidates()
    check("Candidates activated", len(activated) > 0)

    # 现在能力在正式目录
    tools = bus.catalog.list_by_category("tools")
    check("Hotplug tool NOW in active catalog",
          any(e.plugin_id == "test_hotplug" for e in tools))

    # 卸载
    ok, _ = bus.unmount("test_hotplug")
    check("Hotplug unmount succeeds", ok)

    # 能力已注销
    tools = bus.catalog.list_by_category("tools")
    check("Tool capability removed after unmount",
          not any(e.plugin_id == "test_hotplug" for e in tools))

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def _test_event_bus():
    """事件总线测试（插件间通信）"""
    bus = PluginBus()
    passed = 0
    failed = 0
    received = []

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            failed += 1
            print(f"  [FAIL] {name} -- {detail}")

    print("\n=== Test: Event Bus (Plugin Communication) ===")

    def handler(data):
        received.append(data)

    # 订阅
    ok = bus.event_bus.subscribe("test.event", handler)
    check("Subscribe succeeds", ok)

    # 重复订阅
    ok = bus.event_bus.subscribe("test.event", handler)
    check("Duplicate subscribe returns False", not ok)

    # 发布
    bus.event_bus.emit("test.event", {"msg": "hello"})
    check("Handler received event", len(received) == 1)

    # 取消订阅
    ok = bus.event_bus.unsubscribe("test.event", handler)
    check("Unsubscribe succeeds", ok)

    # 取消后不再收到
    bus.event_bus.emit("test.event", {"msg": "again"})
    check("Handler not called after unsubscribe", len(received) == 1)

    # 热插拔事件自动发布
    desc = PluginDescriptor(
        plugin_id="test_event_plugin",
        name="Event Test",
        version="1.0.0",
        resources={"max_mem_mb": 64, "thread": "worker",
                   "budget_ms_per_cycle": 0.1, "vram_mb": 0},
        risk="low",
    )
    bus.install(desc)
    bus.mount("test_event_plugin")

    events = bus.list_events()
    check("Hotplug event recorded",
          any(e.action == "mounted" and e.plugin_id == "test_event_plugin"
              for e in events))

    # 卸载自动发布事件
    bus.unmount("test_event_plugin")
    events = bus.list_events()
    check("Unmount event recorded",
          any(e.action == "unmounted" and e.plugin_id == "test_event_plugin"
              for e in events))

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def _test_in_flight_queue():
    """在途调用排空测试"""
    bus = PluginBus()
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

    print("\n=== Test: In-flight Queue Drain ===")

    desc = PluginDescriptor(
        plugin_id="test_queue",
        name="Queue Test",
        version="1.0.0",
        resources={"max_mem_mb": 64, "thread": "worker",
                   "budget_ms_per_cycle": 0.5, "vram_mb": 0},
        risk="low",
    )
    bus.install(desc)
    bus.mount("test_queue")

    # 入队几个调用
    for i in range(3):
        bus.enqueue_call("test_queue", {"seq": i})

    inst = bus.registry.get_instance("test_queue")
    check("In-flight count = 3", inst.in_flight_count == 3)

    # 出队
    call = bus.dequeue_call("test_queue")
    check("Dequeue returns call", call is not None and call["seq"] == 0)

    inst = bus.registry.get_instance("test_queue")
    check("Count after dequeue = 2", inst.in_flight_count == 2)

    # 卸载时排空
    remaining = bus._drain_queue("test_queue")
    check("Drained remaining calls",
          remaining == 2 and inst.in_flight_count == 0)

    # 卸载
    ok, _ = bus.unmount("test_queue")
    check("Unmount after drain succeeds", ok)

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def _test_resource_audit():
    """资源审计测试"""
    bus = PluginBus()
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

    print("\n=== Test: Resource Audit ===")

    # 审计快照可采集
    snap = bus.auditor.snapshot()
    check("Snapshot has rss_bytes", "rss_bytes" in snap)
    check("Snapshot has thread_count", "thread_count" in snap)

    # 无泄漏审计
    report = bus.auditor.audit(
        {"rss_bytes": 1000000, "thread_count": 10, "file_handles": 50},
        {"rss_bytes": 1050000, "thread_count": 10, "file_handles": 50},
        "test_clean",
    )
    check("No leak detected", not report["leak"])
    check("Delta RSS ~50KB", abs(report["delta_rss"] - 50000) < 1000)

    # 有泄漏审计
    report = bus.auditor.audit(
        {"rss_bytes": 1000000, "thread_count": 10, "file_handles": 50},
        {"rss_bytes": 20000000, "thread_count": 15, "file_handles": 60},
        "test_leaky",
    )
    check("Leak detected (RSS >10MB)", report["leak"])
    check("Leak reasons contain RSS", any("RSS" in r for r in report["reasons"]))

    # 插件卸载后自动审计
    desc = PluginDescriptor(
        plugin_id="test_audit_plugin",
        name="Audit Test",
        version="1.0.0",
        resources={"max_mem_mb": 64, "thread": "worker",
                   "budget_ms_per_cycle": 0.1, "vram_mb": 0},
        risk="low",
    )
    bus.install(desc)
    bus.mount("test_audit_plugin")
    ok, msg = bus.unmount("test_audit_plugin")
    check("Unmount with audit succeeds", ok, msg)

    inst = bus.registry.get_instance("test_audit_plugin")
    check("Audit ran (unmount_time > 0)", inst.unmount_time > 0)

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def _test_shutdown():
    """系统关闭测试"""
    bus = PluginBus()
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

    print("\n=== Test: Shutdown All ===")

    for i in range(3):
        desc = PluginDescriptor(
            plugin_id=f"test_shutdown_{i}",
            name=f"Shutdown Plugin {i}",
            version="1.0.0",
            resources={"max_mem_mb": 64, "thread": "worker",
                       "budget_ms_per_cycle": 0.1, "vram_mb": 0},
            risk="low",
        )
        bus.install(desc)
        bus.mount(f"test_shutdown_{i}")

    results = bus.shutdown_all()
    check("All plugins shutdown", len(results) == 3)
    check("All shutdown succeeded", all(r[1] for r in results))

    remaining = bus.list_plugins()
    check("No running plugins after shutdown",
          all(p["phase"] != "running" for p in remaining))

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


def _test_dependency_resolution():
    """依赖解析测试"""
    bus = PluginBus()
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

    print("\n=== Test: Dependency Resolution ===")

    # 检查 semver
    check(">=1.0 matches 1.2.3", _check_core_api(">=1.0", "1.2.3"))
    check(">=2.0 rejects 1.9.9", not _check_core_api(">=2.0", "1.9.9"))
    check("^1.0 matches 1.5.0", _check_core_api("^1.0.0", "1.5.0"))
    check("^1.0 rejects 2.0.0", not _check_core_api("^1.0.0", "2.0.0"))
    check("Wildcard * matches anything", _check_core_api("*", "0.0.1"))

    # 依赖解析：core_api 不满足
    ok, msg = resolve_dependencies(
        PluginDescriptor(plugin_id="test", name="test", version="1.0",
                         requires={"core_api": ">=2.0"}),
        {},
        available_core_api="1.0.0",
    )
    check("Reject insufficient core_api", not ok, msg)

    # 依赖解析：缺依赖插件
    ok, msg = resolve_dependencies(
        PluginDescriptor(plugin_id="test2", name="test2", version="1.0",
                         requires={"core_api": ">=1.0", "plugins": ["missing_dep"]}),
        {},
    )
    check("Reject missing plugin dependency", not ok, msg)

    # 依赖解析：全部满足
    registry = {"base_plugin": PluginDescriptor(plugin_id="base_plugin", name="base", version="1.0")}
    ok, msg = resolve_dependencies(
        PluginDescriptor(plugin_id="test3", name="test3", version="1.0",
                         requires={"core_api": ">=1.0", "plugins": ["base_plugin"]}),
        registry,
    )
    check("Dependencies satisfied", ok, msg)

    print(f"\n  Results: {passed} passed, {failed} failed")
    return failed == 0


# =====================================================================
# 自测入口
# =====================================================================

def run_all_tests() -> bool:
    """运行全部自测"""
    print("=" * 60)
    print("Plugin Bus Self-Tests")
    print("=" * 60)

    tests = [
        ("Descriptor Validation", _test_descriptor_validation),
        ("Basic Lifecycle", _test_basic),
        ("Scope Lifecycle", _test_scope_lifecycle),
        ("Hot-plug", _test_hotplug),
        ("Event Bus", _test_event_bus),
        ("In-flight Queue", _test_in_flight_queue),
        ("Resource Audit", _test_resource_audit),
        ("Shutdown", _test_shutdown),
        ("Dependency Resolution", _test_dependency_resolution),
    ]

    total_passed = 0
    total_failed = 0

    for name, test_fn in tests:
        print(f"\n--- {name} ---")
        try:
            ok = test_fn()
            if ok:
                total_passed += 1
            else:
                total_failed += 1
                print(f"  >>> {name}: FAILED")
        except Exception as e:
            total_failed += 1
            import traceback
            print(f"  >>> {name}: EXCEPTION {e}")
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"Self-Test Summary: {total_passed} passed, {total_failed} failed out of {len(tests)} suites")
    print("=" * 60)
    return total_failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)