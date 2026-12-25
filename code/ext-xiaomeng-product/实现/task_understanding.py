# -*- coding: utf-8 -*-
"""task_understanding.py — 任务理解模块（DN-Growth Phase 1）

把用户自然语言指令解析为结构化任务（Task），并分解为原子步骤（TaskStep）。

设计原则：
- 纯规则引擎（正则 + 内置模式），零外部依赖，确定性：相同输入 -> 相同输出
- 中英文双支持；解析失败返回 UNKNOWN + 原因，绝不抛异常
- 路径原样提取（是否越界由 file_executor 的安全层负责，本层不判安全）
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


# =====================================================================
# 类型定义
# =====================================================================

class TaskType(str, Enum):
    FILE_CREATE = "file_create"
    FILE_WRITE = "file_write"
    FILE_READ = "file_read"
    FILE_DELETE = "file_delete"
    LIST_DIR = "list_dir"
    UNKNOWN = "unknown"


class StepAction(str, Enum):
    STEP_WRITE = "write"
    STEP_READ = "read"
    STEP_DELETE = "delete"
    STEP_LIST = "list"


@dataclass(frozen=True)
class Task:
    """结构化任务表示。"""

    task_id: str                  # sha256(raw_intent)[:16]，确定性
    raw_intent: str
    task_type: TaskType
    target_path: Optional[str] = None
    content: Optional[str] = None                # 写入内容（可选）
    expected_effect: dict = field(default_factory=dict)   # 期望效果描述
    is_destructive: bool = False                 # 删除类任务
    parse_reason: str = ""                       # 解析依据 / 失败原因


@dataclass(frozen=True)
class TaskStep:
    """原子执行步骤。"""

    step_id: str                  # sha256(task_id + action + params)[:12]
    action: StepAction
    params: dict
    expected_outcome: str = ""
    verification_hint: str = ""   # 如何验证该步骤成功


# =====================================================================
# 解析器
# =====================================================================

_PATH_RE = r"[\w\u4e00-\u9fff.\-/\\:]+"          # 路径字符：中英文、点、斜杠、冒号
_FILE_RE = r"[^。，,；;\s]+\.\w+"                 # 带扩展名的文件名/路径


class TaskParser:
    """自然语言 -> Task。规则引擎实现。"""

    # 动词前缀（按顺序 try）
    _CREATE_PREFIX_CN = re.compile(r"^(?:创建|新建)(?:一个叫|一个名为|名为|一个|叫)?\s*")
    _CREATE_PREFIX_EN = re.compile(r"^(?:create|make|new)\s+(?:a\s+)?(?:file\s+)?(?:named|called|name\s+)?\s*", re.I)
    _WRITE_PREFIX_CN = re.compile(r"^写入\s+", re.I)
    _WRITE_BA_CN = re.compile(r"^把\s+", re.I)
    _WRITE_PREFIX_EN = re.compile(r"^write\s+", re.I)
    _READ_PREFIX_CN = re.compile(r"^(?:读取|查看|读一下)\s*")
    _READ_PREFIX_EN = re.compile(r"^(?:read|show\s+me)\s+", re.I)
    _DELETE_PREFIX_CN = re.compile(r"^(?:删除|删掉|移除)\s*")
    _DELETE_PREFIX_EN = re.compile(r"^(?:delete|remove)\s+", re.I)
    _LIST_PREFIX_CN = re.compile(r"^(?:列出|查看目录|列出目录)\s*")
    _LIST_PREFIX_EN = re.compile(r"^list\s+(?:directory|files\s+in)\s+", re.I)

    # 内容连接词
    _CONTENT_JOINERS = [
        re.compile(r"^(?:写入|内容为|内容[:：]|with\s+content|containing|content\s+is)\s*(.+)$", re.I),
    ]
    _KNOWN_SUFFIXES = ("文件", "文档", "目录")

    def _make_task(
        self,
        intent: str,
        ttype: TaskType,
        path: Optional[str],
        content: Optional[str],
        reason: str,
    ) -> Task:
        path = path.strip() if path else None
        content = content.strip() if content is not None else None
        if content == "":
            content = None
        task_id = hashlib.sha256(intent.encode("utf-8")).hexdigest()[:16]
        return Task(
            task_id=task_id,
            raw_intent=intent,
            task_type=ttype,
            target_path=path,
            content=content,
            expected_effect={
                "file_write": bool(path and ttype in (TaskType.FILE_CREATE, TaskType.FILE_WRITE)),
                "file_delete": ttype == TaskType.FILE_DELETE,
            },
            is_destructive=(ttype == TaskType.FILE_DELETE),
            parse_reason=reason,
        )

    @staticmethod
    def _strip_suffix(path: str) -> str:
        """去掉路径末尾的中文名词后缀（文件/文档/目录）。"""
        for suf in TaskParser._KNOWN_SUFFIXES:
            if path.endswith(suf):
                return path[: -len(suf)].strip()
        return path

    def _extract_first_token(self, rest: str) -> tuple[Optional[str], Optional[str]]:
        """把'动词后的剩余部分'拆成 [路径, 剩余文本]。"""
        rest = rest.strip()
        if not rest:
            return None, None
        parts = rest.split(None, 1)
        path = self._strip_suffix(parts[0])
        tail = parts[1] if len(parts) > 1 else None
        return path, tail

    def _extract_content(self, tail: Optional[str]) -> Optional[str]:
        """从剩余文本提取内容。"""
        if not tail:
            return None
        for joiner in self._CONTENT_JOINERS:
            m = joiner.match(tail.strip())
            if m and m.group(1).strip():
                return m.group(1).strip()
        return None

    def parse(self, raw_intent: str) -> Task:
        """解析用户指令。确定性；未知指令返回 UNKNOWN。"""
        intent = (raw_intent or "").strip()
        if not intent:
            return self._make_task(intent, TaskType.UNKNOWN, None, None, "empty_intent")

        # --- FILE_CREATE ---
        m = self._CREATE_PREFIX_CN.match(intent)
        if m:
            path, tail = self._extract_first_token(intent[m.end():])
            if path:
                return self._make_task(intent, TaskType.FILE_CREATE, path,
                                       self._extract_content(tail), "create_cn")
        m = self._CREATE_PREFIX_EN.match(intent)
        if m:
            path, tail = self._extract_first_token(intent[m.end():])
            if path:
                return self._make_task(intent, TaskType.FILE_CREATE, path,
                                       self._extract_content(tail), "create_en")

        # --- FILE_WRITE ---
        m = self._WRITE_PREFIX_CN.match(intent)
        if m:
            rest = intent[m.end():]
            if "到" in rest or "into" in rest.lower():
                parts = re.split(r"\s*(?:到|into)\s*", rest, maxsplit=1)
                if len(parts) == 2 and parts[1].strip():
                    return self._make_task(intent, TaskType.FILE_WRITE,
                                           self._strip_suffix(parts[1].strip()),
                                           parts[0].strip(), "write_to_cn")
        m = self._WRITE_BA_CN.match(intent)
        if m:
            parts = re.split(r"\s*写入\s*", intent[m.end():], maxsplit=1)
            if len(parts) == 2 and parts[1].strip():
                return self._make_task(intent, TaskType.FILE_WRITE,
                                       self._strip_suffix(parts[1].strip()),
                                       parts[0].strip(), "write_ba_cn")
        m = self._WRITE_PREFIX_EN.match(intent)
        if m:
            rest = intent[m.end():]
            if " to " in rest:
                parts = re.split(r"\s+to\s+", rest, maxsplit=1)
                if len(parts) == 2 and parts[1].strip():
                    return self._make_task(intent, TaskType.FILE_WRITE,
                                           self._strip_suffix(parts[1].strip()),
                                           parts[0].strip(), "write_to_en")
            # write <path> with <content>
            m2 = re.match(r"^(\S+?)\s*(?:file)?\s*with\s+(.+)$", rest, re.I)
            if m2:
                return self._make_task(intent, TaskType.FILE_WRITE,
                                       self._strip_suffix(m2.group(1)),
                                       m2.group(2).strip(), "write_with_en")

        # --- FILE_READ ---
        m = self._READ_PREFIX_CN.match(intent)
        if m:
            path, _ = self._extract_first_token(intent[m.end():])
            if path:
                return self._make_task(intent, TaskType.FILE_READ, path, None, "read_cn")
        m = self._READ_PREFIX_EN.match(intent)
        if m:
            path, _ = self._extract_first_token(intent[m.end():])
            if path:
                return self._make_task(intent, TaskType.FILE_READ, path, None, "read_en")

        # --- FILE_DELETE ---
        m = self._DELETE_PREFIX_CN.match(intent)
        if m:
            path, _ = self._extract_first_token(intent[m.end():])
            if path:
                return self._make_task(intent, TaskType.FILE_DELETE, path, None, "delete_cn")
        m = self._DELETE_PREFIX_EN.match(intent)
        if m:
            path, _ = self._extract_first_token(intent[m.end():])
            if path:
                return self._make_task(intent, TaskType.FILE_DELETE, path, None, "delete_en")

        # --- LIST_DIR ---
        m = self._LIST_PREFIX_CN.match(intent)
        if m:
            rest = intent[m.end():].strip()
            for suf in self._KNOWN_SUFFIXES:
                if rest.endswith(suf):
                    rest = rest[: -len(suf)].strip()
                    break
            return self._make_task(intent, TaskType.LIST_DIR, rest or ".", None, "list_cn")
        m = self._LIST_PREFIX_EN.match(intent)
        if m:
            path, _ = self._extract_first_token(intent[m.end():])
            if path:
                return self._make_task(intent, TaskType.LIST_DIR, path, None, "list_en")

        return self._make_task(intent, TaskType.UNKNOWN, None, None, "unrecognized_intent")


# =====================================================================
# 分解器
# =====================================================================

class TaskDecomposer:
    """Task -> List[TaskStep]。确定性。"""

    def decompose(self, task: Task) -> List[TaskStep]:
        if task.task_type in (TaskType.FILE_CREATE, TaskType.FILE_WRITE):
            return [self._step(task, StepAction.STEP_WRITE, {
                "path": task.target_path, "content": task.content or "",
            }, "file_created_with_content", "file_exists_and_content_matches")]
        if task.task_type == TaskType.FILE_READ:
            return [self._step(task, StepAction.STEP_READ, {
                "path": task.target_path,
            }, "file_read", "file_exists_and_readable")]
        if task.task_type == TaskType.FILE_DELETE:
            return [self._step(task, StepAction.STEP_DELETE, {
                "path": task.target_path,
            }, "file_deleted", "file_not_exists")]
        if task.task_type == TaskType.LIST_DIR:
            return [self._step(task, StepAction.STEP_LIST, {
                "path": task.target_path or ".",
            }, "dir_listed", "dir_exists_and_enumable")]
        return []

    def _step(self, task: Task, action: StepAction, params: dict,
              outcome: str, hint: str) -> TaskStep:
        raw = f"{task.task_id}|{action.value}|{params}"
        step_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return TaskStep(
            step_id=step_id,
            action=action,
            params=dict(params),
            expected_outcome=outcome,
            verification_hint=hint,
        )