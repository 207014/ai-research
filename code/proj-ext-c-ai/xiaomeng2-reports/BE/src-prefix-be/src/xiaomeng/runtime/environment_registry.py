"""环境适配器登记与发现（主体层，通用）。

**为什么主体层需要这个模块**

主体核心必须能"换环境不改主体核心"。唯一可行的形态是：**适配器自己登记自己**，
主体按 `environment_id` 取用。主体层因此只认识：

- 一个**通用约定**：环境包若声明 `production_body` 模块，导入它即完成登记；
- 一个**纯数据描述符**（`BodyDescriptor`）与一个身体工厂。

主体层里没有任何环境名。发现过程是"扫描 `xiaomeng.environments` 的每个子包，
看它有没有声明适配器模块"，不是"列出我知道的环境"。

**失败闭合**：请求的环境不存在、登记冲突、适配器导入失败，一律抛错并保留
诊断，绝不退回到另一个环境，也绝不静默跳过。
"""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable

from xiaomeng.runtime.body_boundary import BodyDescriptor

__all__ = [
    "AdapterRegistration",
    "available_environments",
    "discover_environment_adapters",
    "discovery_diagnostics",
    "register_environment_adapter",
    "reset_environment_registry",
    "resolve_environment",
    "unregister_environment_adapter",
]

# 通用约定：环境包内的适配器模块名。它不含任何环境名，因此主体层可以按约定
# 扫描，而不是维护一张环境清单。
ADAPTER_MODULE_NAME = "production_body"

_ENVIRONMENTS_PACKAGE = "xiaomeng.environments"


@dataclass(frozen=True)
class AdapterRegistration:
    """一个已登记的适配器：如何描述自己 + 如何造出身体。

    两个回调都接收同一组关键字选项（`data_root` / `seed` / `window_title` /
    `headless` / `environment_config` + 适配器自己的选项）。**主体核心从不读取
    这些选项**，只是原样转交；未知选项由适配器自己的签名拒绝（Python 的参数
    绑定即校验），因此不会静默吞掉拼写错误。

    `describe` 每次调用返回一份**纯数据描述符**：同一环境在不同配置下可能有
    不同的时间尺度，因此描述符按运行生成，而不是写死在登记表里。
    """

    environment_id: str
    describe: Callable[..., BodyDescriptor]
    build_body: Callable[..., Any]
    # 该适配器是否声明自己是"未显式指定环境时的默认环境"。这是**适配器自己**的
    # 声明（操作者可见的策略），不是主体核心里的环境清单；同时声明默认的适配器
    # 多于一个时，主体拒绝替操作者猜，直接失败闭合。
    default: bool = False
    # 可选的**声明校验**回调：入口（`cli`）在构造任何运行时/身体之前调用它，只
    # 传 `data_root` 与 `environment_config`；它抛出的任何异常都意味着"这份声明
    # 不成立"，入口据此拒绝启动，错误文本就是原因。校验逻辑完全属于适配器自己
    # （主体层不认识任何具体环境）；未登记校验器的适配器行为逐位不变。
    validate_declaration: Callable[..., None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.environment_id, str) or not self.environment_id.strip():
            raise ValueError("registration environment_id must be a non-empty string")
        if not callable(self.describe) or not callable(self.build_body):
            raise TypeError("registration describe/build_body must be callable")
        if not isinstance(self.default, bool):
            raise TypeError("registration default must be a bool")
        if self.validate_declaration is not None \
                and not callable(self.validate_declaration):
            raise TypeError(
                "registration validate_declaration must be callable or None")

    def descriptor_for(self, **options: Any) -> BodyDescriptor:
        """构造本次运行的描述符，并校验它自报的环境 id 与登记键一致。"""
        descriptor = self.describe(**options)
        if not isinstance(descriptor, BodyDescriptor):
            raise TypeError("adapter describe() must return a BodyDescriptor")
        if descriptor.environment_id != self.environment_id:
            raise ValueError(
                "adapter descriptor environment_id mismatch: "
                f"{descriptor.environment_id!r} != {self.environment_id!r}")
        return descriptor


_REGISTRY: dict[str, AdapterRegistration] = {}
_REGISTRY_LOCK = Lock()
_DISCOVERY_DIAGNOSTICS: dict[str, str] = {}
_DISCOVERED = False


def register_environment_adapter(registration: AdapterRegistration) -> None:
    """登记一个环境适配器（适配器在导入时调用；幂等，冲突即失败）。"""
    if not isinstance(registration, AdapterRegistration):
        raise TypeError("registration must be an AdapterRegistration")
    with _REGISTRY_LOCK:
        existing = _REGISTRY.get(registration.environment_id)
        if existing is not None and existing != registration:
            raise RuntimeError(
                "environment adapter conflict: "
                f"{registration.environment_id!r} is already registered by a different adapter")
        _REGISTRY[registration.environment_id] = registration


def discover_environment_adapters(*, force: bool = False) -> tuple[str, ...]:
    """按通用约定发现并导入环境适配器模块，返回已登记的环境 id。

    导入是幂等的（`sys.modules` 缓存）。单个适配器导入失败**不会**影响其它
    环境，失败原因记录在 `discovery_diagnostics()` 里；如果被请求的环境恰好
    就是失败的那个，`resolve_environment` 会带着诊断抛错。
    """
    global _DISCOVERED
    if _DISCOVERED and not force:
        return available_environments()
    package = importlib.import_module(_ENVIRONMENTS_PACKAGE)
    paths = list(getattr(package, "__path__", ()))
    for info in pkgutil.iter_modules(paths):
        if not info.ispkg:
            continue
        module_name = f"{_ENVIRONMENTS_PACKAGE}.{info.name}.{ADAPTER_MODULE_NAME}"
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, AttributeError, ValueError) as exc:
            _DISCOVERY_DIAGNOSTICS[info.name] = f"{type(exc).__name__}: {exc}"
            continue
        if spec is None:
            continue
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - 如实记录，不影响其它环境
            _DISCOVERY_DIAGNOSTICS[info.name] = f"{type(exc).__name__}: {exc}"
            continue
        _DISCOVERY_DIAGNOSTICS.pop(info.name, None)
    _DISCOVERED = True
    return available_environments()


def available_environments() -> tuple[str, ...]:
    with _REGISTRY_LOCK:
        return tuple(sorted(_REGISTRY))


def discovery_diagnostics() -> dict[str, str]:
    return dict(_DISCOVERY_DIAGNOSTICS)


def resolve_environment(environment_id: str | None) -> AdapterRegistration:
    """解析出本次运行使用的适配器。

    - 显式给出 `environment_id`：必须已登记（含调用方自己登记的适配器），
      否则抛错并附发现诊断；
    - 未给出：仅当**恰好一个**适配器可用时取它；零个或多个都抛错——主体绝不
      替操作者猜环境。
    """
    discover_environment_adapters()
    if environment_id is not None:
        if not isinstance(environment_id, str) or not environment_id.strip():
            raise ValueError("environment_id must be a non-empty string or None")
        with _REGISTRY_LOCK:
            registration = _REGISTRY.get(environment_id)
        if registration is None:
            diagnostic = _DISCOVERY_DIAGNOSTICS.get(environment_id)
            suffix = f"; discovery diagnostic: {diagnostic}" if diagnostic else ""
            raise RuntimeError(
                f"no environment adapter is registered for {environment_id!r}; "
                f"available: {list(available_environments())}{suffix}")
        return registration
    with _REGISTRY_LOCK:
        registrations = dict(_REGISTRY)
    if not registrations:
        raise RuntimeError(
            "no environment adapter is available; an adapter must register itself "
            f"before a production runtime can boot (diagnostics: {discovery_diagnostics()})")
    declared_default = sorted(
        name for name, item in registrations.items() if item.default)
    if len(declared_default) == 1:
        return registrations[declared_default[0]]
    if not declared_default and len(registrations) == 1:
        # 只有一个环境可用时无需声明默认值。
        return next(iter(registrations.values()))
    if not declared_default:
        raise RuntimeError(
            "no environment is declared as the default: "
            f"{sorted(registrations)} are registered; pass environment_id explicitly "
            "or have exactly one adapter declare default=True")
    raise RuntimeError(
        "ambiguous default environment: "
        f"{declared_default} all declare default=True; pass environment_id explicitly")


def reset_environment_registry() -> None:
    """清空登记表与发现缓存。

    **注意**：清空后已导入的适配器模块不会重新执行注册代码（`sys.modules`
    缓存），因此只应在"随后会显式重新登记"的场景使用（例如单元测试的隔离）。
    生产路径从不调用它。需要临时移除单个适配器时用
    `unregister_environment_adapter`。
    """
    global _DISCOVERED
    with _REGISTRY_LOCK:
        _REGISTRY.clear()
    _DISCOVERY_DIAGNOSTICS.clear()
    _DISCOVERED = False


def unregister_environment_adapter(environment_id: str) -> AdapterRegistration | None:
    """移除一个已登记适配器并返回它（不存在则返回 None）。

    仅供测试隔离：主体核心与生产入口从不调用它，也不依赖"环境可以消失"。
    """
    with _REGISTRY_LOCK:
        return _REGISTRY.pop(environment_id, None)
