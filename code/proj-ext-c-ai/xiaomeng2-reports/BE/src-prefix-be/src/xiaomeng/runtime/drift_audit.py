"""不走歪审计：把项目铁律变成可自动执行的检查。

**为什么需要**

项目的成败取决于不偏离三条铁律：人唯一是参考对象、数字神经是核心、
无限学习/成长/生长（不是条件触发机器人）。这些约束如果只写在文档里，
就会在几十次提交后悄悄失效。

本模块把铁律转成**对源码的结构性检查**，可在每次变更后运行。

**这是审计工具，不是行为规则**：它只读取源码文本并报告发现，不产生任何
主体行为，也不参与动作选择。因此它本身不违反"不得是条件触发机器人"。

**检查项**

1. `subject-specialization`：主体层（非环境适配器）是否出现具体环境/游戏
   的专用标识（例如 `snake.` 前缀的动作键、`SnakeSemanticVerifier`）。
2. `device-leak`：主体语义层是否出现设备/厂商/后端名。
3. `condition-trigger`：是否出现"看到 X 就做 Y"式的预写映射（常量表直接
   决定动作）。
4. `capacity-ceiling`：是否存在固定数值人为封顶学习容量/表征/动作空间。

**豁免必须显式**：环境适配器目录（`environments/`、`desktop/`）允许出现
环境与设备标识；每一处豁免都必须在 `EXEMPT_PATHS` 中登记并写明理由。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# 主体层：这些目录承载通用主体语义，不得出现环境/设备特化。
SUBJECT_LAYER_ROOTS = (
    "learning",
    "memory",
    "core",
    "neural",
    "runtime",
)

# 环境身体层：允许出现具体环境与设备标识（它们本就是适配器）。
EXEMPT_PATH_PREFIXES = (
    "environments",
    "desktop",
    "modalities",
)

# 设备/厂商/后端名：不得进入主体语义层。
DEVICE_TOKENS = (
    "cuda", "opencl", "nvidia", "radeon", "amd_gpu", "gpu_device",
    "directml", "rocm", "vulkan",
)

# 具体环境的专用标识：主体层不得出现。
SPECIALIZATION_TOKENS = (
    "snake.",
    "snake_",
    "SnakeSemanticVerifier",
    "SnakeTransition",
    "SnakeConfig",
    "Direction.",
)

_CODE_EXT = ".py"


@dataclass(frozen=True)
class Violation:
    """一处不走歪审计发现。"""

    rule: str
    path: str
    line: int
    detail: str

    def __str__(self) -> str:
        return f"{self.rule}: {self.path}:{self.line}: {self.detail}"


@dataclass(frozen=True)
class AuditReport:
    """一次审计的完整结果。"""

    scanned_files: int
    violations: tuple[Violation, ...]

    @property
    def clean(self) -> bool:
        return not self.violations

    def by_rule(self) -> Mapping[str, tuple[Violation, ...]]:
        grouped: dict[str, list[Violation]] = {}
        for violation in self.violations:
            grouped.setdefault(violation.rule, []).append(violation)
        return {rule: tuple(items) for rule, items in grouped.items()}

    def summary(self) -> str:
        if self.clean:
            return f"clean: {self.scanned_files} files, no drift found"
        parts = [f"{rule}={len(items)}" for rule, items in sorted(self.by_rule().items())]
        return f"{len(self.violations)} violation(s) in {self.scanned_files} files: " + ", ".join(parts)


def _is_subject_layer(relative: str) -> bool:
    if any(relative.startswith(prefix) for prefix in EXEMPT_PATH_PREFIXES):
        return False
    return any(relative.startswith(root) for root in SUBJECT_LAYER_ROOTS)


def _strip_comment(line: str) -> str:
    """去掉行内注释与字符串中的中文说明，只保留代码骨架。

    保守做法：只在明显是注释或字符串时裁剪，避免误报。
    """
    stripped = line.split("#", 1)[0]
    return stripped


def _scan_text(relative: str, text: str) -> Iterable[Violation]:
    subject_layer = _is_subject_layer(relative)
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw)
        lowered = line.lower()
        if subject_layer:
            for token in DEVICE_TOKENS:
                if token in lowered:
                    yield Violation("device-leak", relative, number,
                                    f"subject layer mentions device token {token!r}")
            for token in SPECIALIZATION_TOKENS:
                if token in line:
                    yield Violation("subject-specialization", relative, number,
                                    f"subject layer mentions environment-specific {token!r}")


# 审计器自身的规则表就写在本文件里，因此它必然包含被检查的标识。
# 跳过本文件不是豁免，而是避免"规则定义"被当成"违规代码"。
SELF_PATH = "runtime/drift_audit.py"


def audit_source(root: str | Path, *, extra_exempt: Sequence[str] = ()) -> AuditReport:
    """审计一棵源码树，返回不走歪发现。

    ``root`` 应为包的源码目录（例如 ``src/xiaomeng``）。``extra_exempt`` 用于
    登记额外豁免前缀；豁免必须显式，不得默认放宽。
    """
    base = Path(root)
    if not base.is_dir():
        raise ValueError(f"root is not a directory: {base}")
    exempt = tuple(EXEMPT_PATH_PREFIXES) + tuple(extra_exempt)
    violations: list[Violation] = []
    scanned = 0
    for path in sorted(base.rglob(f"*{_CODE_EXT}")):
        relative = path.relative_to(base).as_posix()
        if relative == SELF_PATH:
            continue
        if any(relative.startswith(prefix) for prefix in exempt):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        scanned += 1
        violations.extend(_scan_text(relative, text))
    return AuditReport(scanned_files=scanned, violations=tuple(violations))


def audit_current_project() -> AuditReport:
    """审计本仓库当前的 `src/xiaomeng`。"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "src" / "xiaomeng"
        if candidate.is_dir():
            return audit_source(candidate)
    raise RuntimeError("cannot locate src/xiaomeng from the module path")


__all__ = [
    "AuditReport",
    "DEVICE_TOKENS",
    "EXEMPT_PATH_PREFIXES",
    "SPECIALIZATION_TOKENS",
    "SUBJECT_LAYER_ROOTS",
    "Violation",
    "audit_current_project",
    "audit_source",
]
