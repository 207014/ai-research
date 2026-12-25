#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kb.py — D:\\知识库 的唯一投影与校验引擎（契约 v1.1）。

零第三方依赖：只用 Python 标准库。任何 agent 只要能跑 python 就能重建投影与校验；
没装 Python 时本库仍可降级使用（读 INDEX.md / graph.json / grep Markdown）。

子命令
------
  build     生成 index.json / graph.json / INDEX.md（三份都是可重建投影，手改无效）
  validate  硬校验；有任何硬错误则退出码非 0
  search    关键词检索：--query 必填，可叠加 --type / --tag / --limit
  show      看一个节点：frontmatter + 正文 + 出边 + 反向边
  trace     沿 caused_by / led_to / superseded_by 及其反向，双向走因果/取代链
  neighbors 看邻居（出边 + 反向边），可用 --type 过滤边类型
  new       从 _templates/<type>.md 复制一份脚手架。只新建，绝不覆盖既有文件
  stats     全库统计
  cleanup   列出 cleanup_candidate: true 的节点，供人工逐条复核（顺带看看）。
            【仅汇总建议，不执行删除】：本命令严格只读，不移动、不删除任何文件。
  readiness 按目录列出 deletion_readiness 分布（各档数量与占比），并逐条列出
            not-ready / partial 节点的 what_would_be_lost。**批删除时的主视图。**
            【仅汇总建议，不执行删除】：本命令严格只读，不移动、不删除任何文件。

契约纪律（SCHEMA.md v1.1 / AGENTS.md）
------------------------------------
* 真源是同目录下的 Markdown 节点；index.json / graph.json / INDEX.md 是生成物。
* 边类型是 10 种封闭集；反向边由 build 自动计算，节点作者不得手写反向边。
* 每条边必须有非空 evidence，或 inferred: true + 非空 note（且 confidence 不得高于 low）。
* 索引范围：库根下 *.md，跳过 `_`/`.` 开头的目录、assets/、code/、tools/；库根 4 份说明文件
  （AGENTS.md / SCHEMA.md / README.md / INDEX.md）不是节点，显式列入 skipped_reserved，
  不会静默跳过（见 validate --json 的 counts.reserved_root_md）。
* v1.1：`code/` 是从老项目**逐字抢救**下来的真实源码（不是节点，不被索引）；卡片必须能在
  原项目删除后自足，因此 `deletion_readiness` / `what_would_be_lost` / `salvaged_code`
  记录「删掉原项目会失去什么、已经救回了什么」，`salvaged_code` 里的路径必须真实存在。
* 读写一律显式 encoding='utf-8'；写出的文件 UTF-8 无 BOM、行尾 \\n。

限制（明确声明，不做静默降级）
------------------------------
* frontmatter 只支持本库会出现的 YAML 子集：标量（中文/含冒号/引号）、布尔、数字、
  日期字符串、行内列表 [a, b]、行内映射 {k, k2} / {k: v}、块状列表、对象列表、
  嵌套映射、块标量（| 与 >，逐行按 `#` 去注释）。遇到无法解析的形态直接报错并给出
  文件与行号，不猜。
* 本文件不是 YAML 解析器，不做锚点/别名/多文档/标签等高级特性。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import posixpath
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# 契约常量（SCHEMA.md v1）
# --------------------------------------------------------------------------- #

SCHEMA_VERSION = "v1.1"

#: 目录 → type（SCHEMA §1）
NODE_DIRS = {
    "inbox": "inbox",
    "projects": "project",
    "knowledge": "knowledge",
    "experience": "experience",
    "achievements": "achievement",
    "decisions": "decision",
    "archive": "archive",
}
TYPE_DIRS = {v: k for k, v in NODE_DIRS.items()}
TYPE_PREFIX = {
    "project": "proj",
    "knowledge": "know",
    "experience": "exp",
    "achievement": "ach",
    "decision": "dec",
    "archive": "arc",
    "inbox": "inb",
}
#: INDEX.md 的分组顺序（人读优先：项目在前，inbox 最后）
DIR_ORDER = ("projects", "knowledge", "experience", "achievements", "decisions", "archive", "inbox")

STATUSES = ("raw", "active", "paused", "done", "archived", "falsified", "superseded")
CONFIDENCES = ("high", "medium", "low")
#: deletion_readiness 枚举（契约 v1.1）：这张卡能不能支撑「删掉原项目」
DELETION_READINESS = ("ready", "partial", "not-ready", "keep")
READINESS_MEANING = {
    "ready": "卡片自足，原项目可以删",
    "partial": "核心已留，但仍有东西只存在于原项目",
    "not-ready": "尚未提取，不能删",
    "keep": "不该删（仍在用 / 是唯一副本）",
    "未标注": "未写 deletion_readiness，默认不能当作可删",
}
#: extraction.read_level 枚举（契约 v1.1 §8.2，四档）
READ_LEVELS = ("full", "partial", "scan-only", "not-applicable")
#: §8.2 提取深度决定「可以判到哪一档」；keep 是「不该删」而非「已自足」，与深度无关，不参与上限。
#: not-applicable = 对象本身不含需留存的自产知识（纯缓存/构建产物/可再下载），不限制就绪度。
READINESS_CAP = {
    "scan-only": ("not-ready", "keep"),
    "partial": ("partial", "not-ready", "keep"),
    "full": DELETION_READINESS,
    "not-applicable": DELETION_READINESS,
}
#: §8.2 闸1 的启发式关键词：正文里得能看到"重建方式"（只警告，不阻断——语义判断不交给工具）
REBUILD_KEYWORDS = ("重建", "重新下载", "重新生成", "可重建", "重新构建", "重放", "重新拉取",
                    "rebuild", "regenerate", "re-download", "redownload")
#: §9.3 已知高危对象：这些路径是唯一副本，标 ready = 阻断级误判
HIGH_RISK_PATHS = ("C:/data/unique-corpus",)
#: §9.2「必须具体」无法机器完备判定，只用长度启发式给警告（不阻断）
VAGUE_LOST_MIN_CHARS = 15
#: §8.6 `reproduce` 的指针启发式（只警告）：出现指针词、且看不到任何"可执行"证据时才报。
#: 保守优先——宁可漏报，不可误杀（`reproduce` 里出现路径是正常的，靠斜杠判断会立刻失效）。
POINTER_WORDS = ("见", "详见", "参考", "参见")
REPRODUCE_COMMAND_HINTS = ("python", "pip", "git", "curl", "wget", "powershell", "pwsh", "npm", "pnpm",
                           "node", "bash", "ffmpeg", "docker", "sqlite3", "tar", "7z", "--", ">", "|")
REPRODUCE_ACTION_HINTS = ("下载", "运行", "执行", "生成", "导出", "解压", "安装", "脚本", "命令",
                          "拉取", "克隆", "重跑", "复算")
#: §8.7 五面里第 2–5 面的正文落点标记（宽松同义词组）。
#: 判定刻意保守：**三类同时全缺**才报 `project_missing_facets`，任一命中即视为该面有落点。
FACET_MARKERS = {
    "原理": ("原理", "机制", "动机", "设计理由", "为什么这么", "思路"),
    "参考": ("参考", "引用", "出处", "依据", "来源", "论文", "文献"),
    "完成": ("完成", "成果", "结果", "交付", "产出", "验收", "读数", "里程碑"),
}
#: 目录 → 中文标签（readiness / INDEX.md 的人读输出用）
DIR_LABELS = {
    "projects": "项目",
    "knowledge": "知识",
    "experience": "经验",
    "achievements": "成果",
    "decisions": "决策",
    "archive": "处置台账",
    "inbox": "待分类",
}

#: 10 种边类型（SCHEMA §4.2，封闭集）
EDGE_TYPES = (
    "caused_by",
    "led_to",
    "depends_on",
    "reused_in",
    "derived_from",
    "supersedes",
    "superseded_by",
    "contradicts",
    "evidence_for",
    "part_of",
)
#: 反向边（SCHEMA §4.2「反向边」列）——由 build 计算，节点作者不要手写
REVERSE_EDGE = {
    "caused_by": "led_to",
    "led_to": "caused_by",
    "depends_on": "reused_in",
    "reused_in": "depends_on",
    "derived_from": "led_to",
    "supersedes": "superseded_by",
    "superseded_by": "supersedes",
    "contradicts": "contradicts",
    "evidence_for": "derived_from",
    "part_of": "led_to",
}
#: 反向边的「读作」（站在被指向方的视角，取自 SCHEMA §4.2 的读作列）
REVERSE_READ = {
    "caused_by": "本节点导致了 target",
    "led_to": "本节点之所以如此，是因为 target",
    "depends_on": "本节点被 target 复用了",
    "reused_in": "没有 target 就没有本节点",
    "derived_from": "本节点导致了 target",
    "supersedes": "本节点已被 target 取代，不要再用",
    "superseded_by": "本节点取代了 target",
    "contradicts": "本节点与 target 结论相反（对称关系）",
    "evidence_for": "本节点是从 target 衍生/拆分出来的",
    "part_of": "本节点导致了 target",
}

REQUIRED_FIELDS = ("id", "title", "type", "status", "created", "updated", "summary")
KNOWN_FIELDS = set(REQUIRED_FIELDS) | {
    "tags",
    "source_paths",
    "confidence",
    "unread",
    "aliases",
    "code_index",
    "cleanup_candidate",
    "cleanup_reason",
    "superseded_by",
    "relations",
    # v1.1 新增（自足性 / 代码抢救）
    "extraction",
    "deletion_readiness",
    "what_would_be_lost",
    "salvaged_code",
    # v1.1 追加（照库可还原 / 原料不进库，SCHEMA §8.1 / §8.6）
    "reproduce",
    "material_only",
    # 追加（参考了什么，SCHEMA §8.7 第 4 面）
    "references",
}

ID_RE = re.compile(r"^(proj|know|exp|ach|dec|arc|inb)-[a-z0-9]+(-[a-z0-9]+)*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SLUG_MAX = 64

#: 索引时跳过的目录名（下划线开头与点开头的目录另按规则跳过）
#: code/ = v1.1 的代码抢救区（真实源码逐字复制，不是节点）；assets/ = 二进制附件；tools/ = 工具本身
SKIP_DIR_NAMES = {"assets", "code", "tools"}
#: 库根的说明文件，不是节点（显式白名单，避免「根目录 .md 一律报错」与「静默跳过」两难）
RESERVED_ROOT_MD = ("AGENTS.md", "SCHEMA.md", "README.md", "INDEX.md")

PROJECTION_FILES = ("index.json", "graph.json", "INDEX.md")

#: trace 走的边类型（SCHEMA §4.5：caused_by / led_to / superseded_by，双向）
TRACE_EDGE_TYPES = ("caused_by", "led_to", "superseded_by")

DEFAULT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #


class KbError(Exception):
    """kb.py 的业务错误（用法、路径、节点不存在等）。"""


class KbParseError(KbError):
    """frontmatter 解析失败，必须带文件与行号。"""

    def __init__(self, message, lineno=None, path=None):
        super().__init__(message)
        self.message = message
        self.lineno = lineno
        self.path = path

    def __str__(self):
        loc = str(self.path) if self.path else ""
        if self.lineno:
            loc = (loc + ":" if loc else "") + str(self.lineno)
        return ("%s: %s" % (loc, self.message)) if loc else self.message


def _configure_stdout():
    """Windows 中文控制台：保证 stdout/stderr 能输出 UTF-8（否则可能 UnicodeEncodeError 或乱码）。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def read_text(path):
    """显式 UTF-8 读取；newline='' 关闭换行翻译，便于检测 CRLF。"""
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return fh.read()


def write_text(path, text):
    """显式 UTF-8 写入：无 BOM、行尾 \\n（newline='\\n' 关闭平台翻译）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def dumps(obj):
    """JSON 输出：中文不转义、缩进 2、末尾换行。"""
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n"


def clean(obj):
    """去掉解析器内部用的 __line__ 等私有键，供投影输出。"""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items() if not (isinstance(k, str) and k.startswith("__"))}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return obj


def rel_posix(path, root):
    return str(Path(path).relative_to(root)).replace("\\", "/")


def _is_date(value):
    if not isinstance(value, str) or not DATE_RE.match(value):
        return False
    try:
        _dt.datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _err(code, message, path=None, line=None, nid=None, **extra):
    item = {"code": code, "severity": "error", "path": path, "line": line, "id": nid, "message": message}
    item.update(extra)
    return item


def _warn(code, message, path=None, line=None, nid=None, **extra):
    item = {"code": code, "severity": "warning", "path": path, "line": line, "id": nid, "message": message}
    item.update(extra)
    return item


def sort_issues(items):
    return sorted(items, key=lambda e: (e.get("path") or "", e.get("line") or 0, e.get("code") or "", e.get("message") or ""))


# --------------------------------------------------------------------------- #
# frontmatter：够用的 YAML 子集解析器（零依赖）
# --------------------------------------------------------------------------- #

_KEY_RE = re.compile(r"^([^\s:#\[\]\{\},]+)\s*:(?:\s+(.*))?$")
_KEY_FLOW_RE = re.compile(r"^([^\s:#\[\]\{\},]+):(?=[\[\{\"'])")
_BLOCK_SCALAR_TOKENS = ("|", "|-", "|+", ">", ">-", ">+")


class _Line(object):
    __slots__ = ("indent", "text", "lineno", "is_item")

    def __init__(self, indent, text, lineno):
        self.indent = indent
        self.text = text
        self.lineno = lineno
        self.is_item = text == "-" or text.startswith("- ")


def _strip_comment(s):
    """引号感知的注释剥离：`evidence: "见 x#y"` 里的 # 不是注释。"""
    out = []
    quote = None
    i = 0
    while i < len(s):
        ch = s[i]
        if quote:
            out.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < len(s):
                out.append(s[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "#" and (i == 0 or s[i - 1] in " \t"):
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _unquote(s):
    quote = s[0]
    body = s[1:-1]
    if quote == "'":
        return body.replace("''", "'")
    escapes = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "/": "/", "'": "'"}
    out = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            out.append(escapes.get(body[i + 1], "\\" + body[i + 1]))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _scalar(s):
    """标量解析。注意：YYYY-MM-DD 一律保持字符串，绝不转成日期对象。"""
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return _unquote(s)
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _split_flow(s, lineno, path):
    """按顶层逗号切分行内列表/映射的内容（引号与嵌套括号内的逗号不算）。"""
    items = []
    cur = []
    depth = 0
    quote = None
    i = 0
    while i < len(s):
        ch = s[i]
        if quote:
            cur.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < len(s):
                cur.append(s[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            cur.append(ch)
            i += 1
            continue
        if ch in "[{":
            depth += 1
            cur.append(ch)
            i += 1
            continue
        if ch in "]}":
            depth -= 1
            if depth < 0:
                raise KbParseError("行内值括号不平衡：%r" % s, lineno, path)
            cur.append(ch)
            i += 1
            continue
        if ch == "," and depth == 0:
            items.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    if quote:
        raise KbParseError("行内值引号未闭合：%r" % s, lineno, path)
    if depth != 0:
        raise KbParseError("行内值括号不平衡：%r" % s, lineno, path)
    items.append("".join(cur))
    return [x for x in (it.strip() for it in items) if x != ""]


def _parse_inline(s, lineno, path):
    s = s.strip()
    if s.startswith("["):
        if not s.endswith("]"):
            raise KbParseError("行内列表未闭合：%r" % s, lineno, path)
        return [_parse_inline(part, lineno, path) for part in _split_flow(s[1:-1], lineno, path)]
    if s.startswith("{"):
        if not s.endswith("}"):
            raise KbParseError("行内映射未闭合：%r" % s, lineno, path)
        out = {}
        for part in _split_flow(s[1:-1], lineno, path):
            try:
                key, val = _split_kv(part, lineno, path)
            except KbParseError:
                out[part] = None  # {repo, project_id, indexed_at} 这种只有键名的形态
                continue
            out[key] = _parse_inline(val, lineno, path) if val != "" else None
        return out
    return _scalar(s)


def _split_kv(text, lineno, path):
    m = _KEY_RE.match(text)
    if m:
        return m.group(1), (m.group(2) or "").strip()
    m2 = _KEY_FLOW_RE.match(text)
    if m2:
        return m2.group(1), text[m2.end():].strip()
    raise KbParseError("不是合法的 'key: value' 行：%r" % text, lineno, path)


def _logical_lines(block_lines, first_lineno, path):
    out = []
    for offset, raw in enumerate(block_lines):
        lineno = first_lineno + offset
        line = raw[:-1] if raw.endswith("\r") else raw
        if line.startswith("\t"):
            raise KbParseError("缩进不得使用 Tab，请用空格", lineno, path)
        stripped = _strip_comment(line).rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        out.append(_Line(indent, stripped[indent:], lineno))
    return out


def _parse_block_scalar(lines, i, parent_indent, folded):
    if i >= len(lines) or lines[i].indent <= parent_indent:
        return "", i
    base = lines[i].indent
    parts = []
    while i < len(lines) and lines[i].indent > parent_indent:
        parts.append(" " * (lines[i].indent - base) + lines[i].text)
        i += 1
    text = " ".join(p.strip() for p in parts) if folded else "\n".join(parts)
    return text, i


def _parse_mapping(lines, i, indent, path):
    out = {}
    while i < len(lines):
        ln = lines[i]
        if ln.indent < indent:
            break
        if ln.indent > indent:
            raise KbParseError("缩进意外：期望 %d 个空格，实际 %d" % (indent, ln.indent), ln.lineno, path)
        if ln.is_item:
            break
        key, val = _split_kv(ln.text, ln.lineno, path)
        if val == "":
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            if nxt is not None and nxt.indent > indent:
                sub, i = _parse_block(lines, i + 1, path)
                out[key] = sub
            elif nxt is not None and nxt.indent == indent and nxt.is_item:
                sub, i = _parse_sequence(lines, i + 1, indent, path)
                out[key] = sub
            else:
                out[key] = None
                i += 1
        elif val in _BLOCK_SCALAR_TOKENS:
            sub, i = _parse_block_scalar(lines, i + 1, indent, val.startswith(">"))
            out[key] = sub
        else:
            out[key] = _parse_inline(val, ln.lineno, path)
            i += 1
    return out, i


def _parse_sequence(lines, i, indent, path):
    out = []
    while i < len(lines):
        ln = lines[i]
        if ln.indent < indent:
            break
        if ln.indent > indent:
            raise KbParseError("缩进意外：期望 %d 个空格，实际 %d" % (indent, ln.indent), ln.lineno, path)
        if not ln.is_item:
            break
        rest = ln.text[1:].strip()
        if rest == "":
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            if nxt is not None and nxt.indent > indent:
                sub, i = _parse_block(lines, i + 1, path)
                out.append(sub)
            else:
                out.append(None)
                i += 1
            continue
        try:
            key, val = _split_kv(rest, ln.lineno, path)
        except KbParseError:
            out.append(_parse_inline(rest, ln.lineno, path))
            i += 1
            continue
        item = {"__line__": ln.lineno}
        if val == "":
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            if nxt is not None and nxt.indent > indent:
                sub, i = _parse_block(lines, i + 1, path)
                item[key] = sub
            else:
                item[key] = None
                i += 1
        elif val in _BLOCK_SCALAR_TOKENS:
            sub, i = _parse_block_scalar(lines, i + 1, indent, val.startswith(">"))
            item[key] = sub
        else:
            item[key] = _parse_inline(val, ln.lineno, path)
            i += 1
        # 同一对象项的后续 key: value（缩进更深）
        while i < len(lines) and lines[i].indent > indent and not lines[i].is_item:
            cont, next_i = _parse_mapping(lines, i, lines[i].indent, path)
            if next_i == i:
                raise KbParseError("无法解析的内容：%r" % lines[i].text, lines[i].lineno, path)
            item.update(cont)
            i = next_i
        out.append(item)
    return out, i


def _parse_block(lines, i, path):
    ln = lines[i]
    if ln.is_item:
        return _parse_sequence(lines, i, ln.indent, path)
    return _parse_mapping(lines, i, ln.indent, path)


def parse_yaml_block(block_lines, first_lineno, path):
    lines = _logical_lines(block_lines, first_lineno, path)
    if not lines:
        return {}
    value, i = _parse_block(lines, 0, path)
    if i < len(lines):
        raise KbParseError("frontmatter 存在无法解析的内容：%r" % lines[i].text, lines[i].lineno, path)
    if not isinstance(value, dict):
        raise KbParseError("frontmatter 顶层必须是映射（key: value），实际是列表", lines[0].lineno, path)
    return value


def split_frontmatter(text, path):
    """返回 (frontmatter dict, body, frontmatter 起始行号, warnings)。"""
    warnings = []
    if text.startswith("\ufeff"):
        warnings.append(("file_has_bom", "文件带 UTF-8 BOM；契约要求 UTF-8 无 BOM"))
        text = text[1:]
    if "\r\n" in text:
        warnings.append(("file_has_crlf", "文件使用 CRLF 行尾；契约要求 \\n"))
    lines = text.split("\n")
    idx = 0
    while idx < len(lines) and lines[idx].strip() == "":
        idx += 1
    if idx >= len(lines) or lines[idx].strip() != "---":
        raise KbParseError("缺少 YAML frontmatter：首个非空行不是 '---'", idx + 1, path)
    start = idx
    end = None
    for j in range(start + 1, len(lines)):
        if lines[j].strip() in ("---", "..."):
            end = j
            break
    if end is None:
        raise KbParseError("frontmatter 的起始 '---' 之后没有闭合行", start + 1, path)
    fm = parse_yaml_block(lines[start + 1:end], start + 2, path)
    body = "\n".join(lines[end + 1:]).lstrip("\n")
    return fm, body, start + 1, warnings


# --------------------------------------------------------------------------- #
# 加载库
# --------------------------------------------------------------------------- #


class Doc(object):
    __slots__ = ("path", "rel", "fm", "body", "warnings")

    def __init__(self, path, rel, fm, body, warnings):
        self.path = path
        self.rel = rel
        self.fm = fm
        self.body = body
        self.warnings = warnings

    @property
    def id(self):
        value = self.fm.get("id")
        return value if isinstance(value, str) and value.strip() else None


class Library(object):
    def __init__(self, root):
        self.root = Path(root)
        self.docs = []
        self.parse_errors = []
        self.by_id = {}
        self.duplicates = []
        self.skipped_dirs = []
        self.reserved_root_md = []
        self.scanned_files = []

    @property
    def nodes(self):
        return self.by_id


def _skip_dir_name(name):
    return name.startswith("_") or name.startswith(".") or name in SKIP_DIR_NAMES


def scan_md_files(root):
    """索引范围：库根下 *.md；跳过 `_`/`.` 开头目录、assets/、tools/。"""
    files = []
    skipped = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        keep = []
        for name in dirnames:
            if _skip_dir_name(name):
                skipped.append(rel_posix(here / name, root))
            else:
                keep.append(name)
        dirnames[:] = sorted(keep)
        for name in sorted(filenames):
            if name.lower().endswith(".md"):
                files.append(here / name)
    return sorted(files), sorted(set(skipped))


def load_library(root):
    root = Path(root)
    if not root.is_dir():
        raise KbError("库根目录不存在或不是目录：%s" % root)
    lib = Library(root)
    files, skipped = scan_md_files(root)
    lib.skipped_dirs = skipped
    lib.scanned_files = [rel_posix(f, root) for f in files]
    for path in files:
        rel = rel_posix(path, root)
        if rel in RESERVED_ROOT_MD:
            lib.reserved_root_md.append(rel)
            continue
        try:
            text = read_text(path)
        except UnicodeDecodeError as exc:
            lib.parse_errors.append({"code": "decode_error", "path": rel, "line": None,
                                     "message": "文件不是合法 UTF-8：%s" % exc})
            continue
        except OSError as exc:
            lib.parse_errors.append({"code": "io_error", "path": rel, "line": None,
                                     "message": "读取失败：%s" % exc})
            continue
        try:
            fm, body, _start, warns = split_frontmatter(text, rel)
        except KbParseError as exc:
            lib.parse_errors.append({"code": "parse_error", "path": rel, "line": exc.lineno,
                                     "message": exc.message})
            continue
        lib.docs.append(Doc(path, rel, fm, body, list(warns)))
    id_map = {}
    for doc in lib.docs:
        if doc.id:
            id_map.setdefault(doc.id, []).append(doc)
    lib.by_id = {key: docs[0] for key, docs in id_map.items()}
    lib.duplicates = [{"id": key, "paths": [d.rel for d in docs]} for key, docs in id_map.items() if len(docs) > 1]
    return lib


# --------------------------------------------------------------------------- #
# 图（出边 + 反向索引）
# --------------------------------------------------------------------------- #


def build_graph(lib):
    out_edges = {}
    backlinks = {}
    broken = []
    for nid in lib.by_id:
        out_edges[nid] = []
        backlinks[nid] = []
    for nid, doc in lib.by_id.items():
        rels = doc.fm.get("relations")
        if not isinstance(rels, list):
            continue
        for rel in rels:
            if not isinstance(rel, dict):
                continue
            edge_type = rel.get("type")
            target = rel.get("target")
            if not isinstance(edge_type, str) or edge_type not in EDGE_TYPES:
                continue
            if not isinstance(target, str) or not target.strip() or target == nid:
                continue
            line = rel.get("__line__")
            if target not in lib.by_id:
                broken.append({"source": nid, "source_path": doc.rel, "type": edge_type,
                               "target": target, "line": line,
                               "message": "target 解析不到已存在节点：%s" % target})
                continue
            evidence = rel.get("evidence")
            note = rel.get("note")
            entry = {
                "source": nid,
                "type": edge_type,
                "target": target,
                "reverse_type": REVERSE_EDGE[edge_type],
                "reverse_read": REVERSE_READ[REVERSE_EDGE[edge_type]],
                "evidence": evidence if isinstance(evidence, str) else None,
                "inferred": rel.get("inferred") is True,
                "note": note if isinstance(note, str) else None,
                "line": line,
                "source_path": doc.rel,
            }
            out_edges[nid].append(entry)
            # backlinks 条目的字段口径：type / forward_type = 正向边类型（同值，显式别名防读反），
            # reverse_type = §4.2 映射后的反向类型；消费反向索引时请看 reverse_type（kb-audit 实测 184 条二者不同）。
            backlink_entry = dict(entry)
            backlink_entry["forward_type"] = edge_type
            backlinks[target].append(backlink_entry)
    broken.sort(key=lambda e: (e["source"], e["line"] or 0, e["target"]))
    return {"out_edges": out_edges, "backlinks": backlinks, "broken_edges": broken}


def _mentions_rebuild(text):
    """§8.2 闸1 的启发式：正文里是否写了重建方式（只用于给警告，不阻断）。"""
    low = (text or "").lower()
    return any(keyword.lower() in low for keyword in REBUILD_KEYWORDS)


def _missing_facets(body, references_present=False):
    """§8.7 五面里第 2–5 面的正文落点检测：返回**完全找不到**标记的那几面。

    刻意保守：每面都配同义词组，任一命中即算该面有落点；`references` 非空本身即满足「参考了什么」
    （§8.7 写的是「字段 + 节」，字段在就不该因为正文没出现"参考"二字而报）。
    """
    text = body or ""
    missing = []
    for facet, markers in FACET_MARKERS.items():
        if facet == "参考" and references_present:
            continue
        if not any(marker in text for marker in markers):
            missing.append(facet)
    return missing


def _reproduce_looks_like_pointer(text):
    """§8.6 启发式：`reproduce` 读起来像"见某文档"而不是可执行步骤。只用于警告。

    只有「出现指针词」**且**「看不到任何可执行证据（数字 / 反引号 / 命令名 / 动作动词）」时才判为指针，
    以免误杀正常写法（例如"见 docs/x.md:12"里有数字、"运行 python tools/a.py"里有命令）。
    """
    body = (text or "").strip()
    if not body or not any(word in body for word in POINTER_WORDS):
        return False
    if re.search(r"\d", body) or "`" in body:
        return False
    low = body.lower()
    if any(hint in low for hint in REPRODUCE_COMMAND_HINTS):
        return False
    if any(hint in body for hint in REPRODUCE_ACTION_HINTS):
        return False
    return True


def _read_level_counts(records):
    counts = {level: 0 for level in READ_LEVELS}
    unmarked = 0
    for record in records:
        level = record.get("read_level")
        if level in counts:
            counts[level] += 1
        else:
            unmarked += 1
    counts["未标注"] = unmarked
    return counts


def _salvage_entry_path(entry):
    """salvaged_code 的条目 → (路径字符串, 是否对象形态)。解析不出路径返回 (None, is_object)。

    §8.4：字符串形态（简写）与对象形态（全写 {path, source_path, source_sha256, copied_at}）都合法。
    """
    if isinstance(entry, str):
        text = entry.strip()
        return (text, False) if text else (None, False)
    if isinstance(entry, dict):
        path = entry.get("path")
        if isinstance(path, str) and path.strip():
            return path.strip(), True
        return None, True
    return None, False


def _salvage_paths(value):
    """把 salvaged_code（混合形态）归一化成路径字符串列表，供人读输出用。"""
    out = []
    if isinstance(value, list):
        for entry in value:
            text, _is_object = _salvage_entry_path(entry)
            if text:
                out.append(text)
    return out


def _salvage_manifest_issues(entry):
    """对象形态的清单字段校验（§8.4）。返回 [(code, message)]；全合法则空列表。

    注意：source_path 只做非空字符串检查，**不核对磁盘存在性**——原件很可能已被用户删掉，
    那正是本库存在的意义（§8.4:307 与 v1.1 首要原则）。
    """
    issues = []
    path = entry.get("path")
    if not (isinstance(path, str) and path.strip()):
        issues.append(("bad_salvage_manifest", "对象形态缺少非空 path"))
    sha = entry.get("source_sha256")
    if sha is not None and not (isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha)):
        issues.append(("bad_salvage_manifest", "source_sha256 必须是 64 位十六进制，实际为 %r" % (sha,)))
    copied_at = entry.get("copied_at")
    if copied_at is not None and not _is_date(copied_at):
        issues.append(("bad_salvage_manifest", "copied_at 必须是 YYYY-MM-DD，实际为 %r" % (copied_at,)))
    source_path = entry.get("source_path")
    if source_path is not None and not (isinstance(source_path, str) and source_path.strip()):
        issues.append(("bad_salvage_manifest", "source_path 若出现必须是非空字符串，实际为 %r" % (source_path,)))
    return issues


def _salvage_unknown_keys(entry):
    """对象形态里的未定义字段（解析器内部的 __line__ 等私有键不算）。"""
    return sorted(key for key in entry
                  if not (isinstance(key, str) and key.startswith("__"))
                  and key not in ("path", "source_path", "source_sha256", "copied_at"))


#: `salvage --verify` 的条目主状态（COPY_OK 与它们正交，单独计数）
SALVAGE_STATES = ("SOURCE_MATCH", "SOURCE_DRIFTED", "SOURCE_GONE", "NO_SOURCE_INFO", "MISSING")
SHA256_CHUNK = 1024 * 1024


def resolve_in_library(root, text):
    """全库统一的路径口径：绝对路径直接用，相对路径相对库根（§8.4:307）。"""
    candidate = Path(text)
    return candidate if candidate.is_absolute() else (Path(root) / candidate)


def sha256_file(path, chunk=SHA256_CHUNK):
    """流式分块算 sha256（不把大文件读进内存）。读失败返回 None，绝不假装算过。"""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                block = fh.read(chunk)
                if not block:
                    break
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def _file_facts(path):
    try:
        stat = path.stat()
        return {"exists": True, "kind": "dir" if path.is_dir() else "file", "bytes": stat.st_size,
                "mtime": _dt.datetime.fromtimestamp(stat.st_mtime).astimezone().replace(microsecond=0).isoformat()}
    except OSError:
        return {"exists": False, "kind": None, "bytes": None, "mtime": None}


def collect_salvage_report(lib):
    """逐条核查 salvaged_code：副本在不在、源还在不在、还是不是当初那份。严格只读。

    只与卡片里**显式写的** `source_path` 比较，绝不猜测源在哪里（lead 明令）。
    """
    entries = []
    for nid in sorted(lib.by_id):
        doc = lib.by_id[nid]
        value = doc.fm.get("salvaged_code")
        if not isinstance(value, list):
            continue
        for index, item in enumerate(value):
            path_text, is_object = _salvage_entry_path(item)
            record = {
                "node_id": nid,
                "node_path": doc.rel,
                "index": index,
                "path": path_text,
                "form": "object" if is_object else "shorthand",
                "copy_ok": False,
                "copy_readable": None,
                "copy_bytes": None,
                "copy_sha256": None,
                "source_path": None,
                "source_sha256": None,
                "source_current_sha256": None,
                "source_exists": None,
                "source_bytes": None,
                "source_mtime": None,
                "copied_at": None,
                "state": None,
                "detail": "",
            }
            entries.append(record)
            if path_text is None:
                record["state"] = "MISSING"
                record["detail"] = "salvaged_code 条目解析不出 path"
                continue
            copy_path = resolve_in_library(lib.root, path_text)
            copy_facts = _file_facts(copy_path)
            record["copy_ok"] = bool(copy_facts["exists"])
            record["copy_bytes"] = copy_facts["bytes"]
            if not copy_facts["exists"]:
                record["state"] = "MISSING"
                record["detail"] = "副本不在库里（解析为 %s）—— 与 validate 的 salvaged_code_missing 同源" % copy_path
                continue
            if copy_facts["kind"] != "file":
                record["copy_readable"] = False
                record["state"] = "NO_SOURCE_INFO"
                record["detail"] = "副本是目录，无法比对 hash"
                continue
            record["copy_sha256"] = sha256_file(copy_path)
            record["copy_readable"] = record["copy_sha256"] is not None
            if not is_object:
                record["state"] = "NO_SOURCE_INFO"
                record["detail"] = "简写形态：卡片没写 source_path/source_sha256，无法判定源（不猜测）"
                continue
            source_path = item.get("source_path")
            if not (isinstance(source_path, str) and source_path.strip()):
                record["state"] = "NO_SOURCE_INFO"
                record["detail"] = "对象形态未写 source_path，无法判定源（不猜测）"
                continue
            record["source_path"] = source_path.strip()
            declared_sha = item.get("source_sha256")
            record["source_sha256"] = declared_sha if isinstance(declared_sha, str) else None
            copied_at = item.get("copied_at")
            record["copied_at"] = copied_at if isinstance(copied_at, str) else None
            if not (isinstance(declared_sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", declared_sha)):
                record["state"] = "NO_SOURCE_INFO"
                record["detail"] = ("source_sha256 缺失或畸形（不是 64 位 hex，实际为 %r）：不比对，避免编造结论；"
                                    "validate 已按 bad_salvage_manifest 报错" % (declared_sha,))
                continue
            source_file = resolve_in_library(lib.root, record["source_path"])
            source_facts = _file_facts(source_file)
            record["source_exists"] = bool(source_facts["exists"])
            record["source_bytes"] = source_facts["bytes"]
            record["source_mtime"] = source_facts["mtime"]
            if not source_facts["exists"]:
                record["state"] = "SOURCE_GONE"
                record["detail"] = "原件已不存在（%s）：库内副本是唯一留存" % source_file
                continue
            if source_facts["kind"] != "file":
                record["state"] = "NO_SOURCE_INFO"
                record["detail"] = "source_path 是目录，无法比对 hash"
                continue
            current = sha256_file(source_file)
            if current is None:
                record["state"] = "NO_SOURCE_INFO"
                record["detail"] = "源文件存在但读取失败，无法比对"
                continue
            record["source_current_sha256"] = current
            if current.lower() == declared_sha.lower():
                record["state"] = "SOURCE_MATCH"
                record["detail"] = "源未变：当前 sha256 与复制时刻的记录一致（只证明源侧一致，不证明副本未被改动）"
            else:
                record["state"] = "SOURCE_DRIFTED"
                record["detail"] = "源在复制之后被改过：记录 %s…，当前 %s…" % (declared_sha[:16].lower(), current[:16].lower())
    states = {state: 0 for state in SALVAGE_STATES}
    for entry in entries:
        if entry["state"] in states:
            states[entry["state"]] += 1
    summary = {
        "total": len(entries),
        "copy_ok": len([e for e in entries if e["copy_ok"]]),
        "states": states,
        "copy_ok_note": "COPY_OK 与主状态正交：copy_ok = 副本在库的条目数（= total - MISSING）",
    }
    return entries, summary


def _readiness_buckets(records, unmarked_fallback="not-ready"):
    """(declared, effective, unmarked)。

    effective：未标注的卡按 `unmarked_fallback` 计入某一档，同时 unmarked 单列，
    这样统计不会把「没标注的卡」悄悄当成可删。`unmarked_fallback` 的两种口径来自契约：
      * `not-ready` —— `type: project` 是"项目能不能删"的唯一权威，缺字段按 §9.1 保守缺省；
      * `N/A`       —— 其余类型的卡不参与汇总、只作补充说明（§9.1.1），未标注不得落进 not-ready，
                       否则视图会报出"大规模未提取"，把 agent 推去做无意义的补字段工作。
    """
    declared = {key: 0 for key in DELETION_READINESS}
    effective = {key: 0 for key in DELETION_READINESS}
    effective["N/A"] = 0
    unmarked = 0
    for record in records:
        value = record.get("deletion_readiness")
        if value in declared:
            declared[value] += 1
            effective[value] += 1
        else:
            unmarked += 1
            effective[unmarked_fallback if unmarked_fallback in effective else "N/A"] += 1
    return declared, effective, unmarked


def _pcts(counts, total):
    return {key: (round(100.0 * value / total, 1) if total else 0.0) for key, value in counts.items()}


def _readiness_record(lib, nid):
    doc = lib.by_id[nid]
    fm = doc.fm
    declared = fm.get("deletion_readiness")
    declared = declared if isinstance(declared, str) and declared in DELETION_READINESS else None
    is_project = fm.get("type") == "project"
    lost = fm.get("what_would_be_lost")
    salvaged = fm.get("salvaged_code")
    return {
        "id": nid,
        "title": fm.get("title"),
        "type": fm.get("type"),
        "status": fm.get("status"),
        "dir": posixpath.dirname(doc.rel),
        "path": doc.rel,
        "deletion_readiness": declared,
        # 缺省口径分两类：project 卡按 §9.1 记 not-ready（保守）；非 project 卡记 N/A（§9.1.1 不参与汇总）
        "effective_readiness": declared or ("not-ready" if is_project else "N/A"),
        "participates_in_summary": is_project,
        "what_would_be_lost": lost if isinstance(lost, str) else None,
        "missing_what_would_be_lost": not (isinstance(lost, str) and lost.strip()),
        "extraction": clean(fm.get("extraction")),
        "read_level": (fm.get("extraction") or {}).get("read_level") if isinstance(fm.get("extraction"), dict) else None,
        "salvaged_code": _salvage_paths(salvaged),
        "salvaged_code_manifests": [clean(x) for x in (salvaged if isinstance(salvaged, list) else []) if isinstance(x, dict)],
        "cleanup_candidate": fm.get("cleanup_candidate") is True,
        "cleanup_reason": fm.get("cleanup_reason"),
        # §8.6：原料不进库——独立于 deletion_readiness 的另一个问题，不混进四档统计
        "material_only": fm.get("material_only") is True,
        "reproduce_present": bool(isinstance(fm.get("reproduce"), str) and fm.get("reproduce").strip()),
        "reproduce": fm.get("reproduce") if isinstance(fm.get("reproduce"), str) else None,
    }


def compute_stats(lib, graph, generated_at=None):
    out_edges = graph["out_edges"]
    backlinks = graph["backlinks"]
    by_type = {}
    by_dir = {}
    by_status = {}
    by_confidence = {}
    unread = 0
    cleanup = 0
    with_cleanup_reason = 0
    for nid, doc in lib.by_id.items():
        fm = doc.fm
        t = fm.get("type") or "(缺失)"
        by_type[t] = by_type.get(t, 0) + 1
        d = posixpath.dirname(doc.rel) or "(根目录)"
        by_dir[d] = by_dir.get(d, 0) + 1
        st = fm.get("status") or "(缺失)"
        by_status[st] = by_status.get(st, 0) + 1
        conf = fm.get("confidence") or "medium"
        by_confidence[conf] = by_confidence.get(conf, 0) + 1
        if fm.get("unread") is True:
            unread += 1
        if fm.get("cleanup_candidate") is True:
            cleanup += 1
            if isinstance(fm.get("cleanup_reason"), str) and fm.get("cleanup_reason").strip():
                with_cleanup_reason += 1
    edges_by_type = {}
    for edges in out_edges.values():
        for edge in edges:
            edges_by_type[edge["type"]] = edges_by_type.get(edge["type"], 0) + 1
    n_edges = sum(len(v) for v in out_edges.values())
    n_backlinks = sum(len(v) for v in backlinks.values())
    isolated = sorted(nid for nid in lib.by_id if not out_edges.get(nid) and not backlinks.get(nid))
    degree = {}
    for nid in lib.by_id:
        degree[nid] = len(out_edges.get(nid, [])) + len(backlinks.get(nid, []))
    hubs = sorted(degree.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    by_dir_detail = {}
    for dirname in NODE_DIRS:
        ids = [nid for nid, doc in lib.by_id.items() if posixpath.dirname(doc.rel) == dirname]
        by_dir_detail[dirname] = {
            "nodes": len(ids),
            "out_edges": sum(len(out_edges.get(nid, [])) for nid in ids),
            "in_edges": sum(len(backlinks.get(nid, [])) for nid in ids),
            "isolated": len([nid for nid in ids if not out_edges.get(nid) and not backlinks.get(nid)]),
        }
    total_bytes = 0
    for doc in lib.docs:
        try:
            total_bytes += doc.path.stat().st_size
        except OSError:
            pass
    readiness_records = [_readiness_record(lib, nid) for nid in lib.by_id]
    project_records = [r for r in readiness_records if r["type"] == "project"]
    other_records = [r for r in readiness_records if r["type"] != "project"]
    p_declared, p_effective, p_unmarked = _readiness_buckets(project_records)
    # 非 project 卡的未标注记 N/A（§9.1.1 不参与汇总），不得落进 not-ready
    o_declared, o_effective, o_unmarked = _readiness_buckets(other_records, unmarked_fallback="N/A")
    a_declared, a_effective, a_unmarked = _readiness_buckets(readiness_records, unmarked_fallback="N/A")
    readiness_payload = {
        "primary_scope": "type: project",
        "default_when_missing": "not-ready",
        "default_when_missing_other_types": "N/A（非 project 卡不参与汇总，只作补充显示；SCHEMA §9.1.1）",
        "meaning": READINESS_MEANING,
        "read_levels": _read_level_counts(readiness_records),
        "projects": {
            "total": len(project_records),
            "declared": p_declared,
            "effective": p_effective,
            "unmarked": p_unmarked,
            "pct_of_effective": _pcts(p_effective, len(project_records)),
        },
        "other_types": {
            "total": len(other_records),
            "declared": o_declared,
            "effective": o_effective,
            "unmarked": o_unmarked,
            "na": o_effective["N/A"],
            "participates_in_summary": False,
        },
        "all_nodes": {
            "total": len(readiness_records),
            "declared": a_declared,
            "effective": a_effective,
            "unmarked": a_unmarked,
            "pct_of_effective": _pcts(a_effective, len(readiness_records)),
        },
        "high_risk_paths": list(HIGH_RISK_PATHS),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at or _dt.datetime.now().astimezone().replace(microsecond=0).isoformat(),
        "readiness": readiness_payload,
        "nodes": len(lib.by_id),
        "edges": n_edges,
        "backlinks": n_backlinks,
        "broken_edges": len(graph["broken_edges"]),
        "parse_errors": len(lib.parse_errors),
        "duplicates": len(lib.duplicates),
        "by_type": dict(sorted(by_type.items())),
        "by_dir": dict(sorted(by_dir.items())),
        "by_dir_detail": by_dir_detail,
        "by_status": dict(sorted(by_status.items())),
        "by_confidence": dict(sorted(by_confidence.items())),
        "edges_by_type": dict(sorted(edges_by_type.items())),
        "unread": unread,
        "cleanup_candidates": cleanup,
        "cleanup_candidates_with_reason": with_cleanup_reason,
        "isolated": {"count": len(isolated), "ids": isolated},
        "hubs": [{"id": nid, "degree": deg} for nid, deg in hubs],
        "files_scanned": len(lib.scanned_files),
        "skipped_dirs": lib.skipped_dirs,
        "reserved_root_md": list(lib.reserved_root_md),
        "node_file_bytes": total_bytes,
    }


def node_index_record(lib, doc, graph):
    fm = clean(doc.fm)
    nid = doc.id
    record = {
        "id": nid,
        "title": fm.get("title"),
        "type": fm.get("type"),
        "status": fm.get("status"),
        "created": fm.get("created"),
        "updated": fm.get("updated"),
        "summary": fm.get("summary"),
        "tags": fm.get("tags") or [],
        "source_paths": fm.get("source_paths") or [],
        "confidence": fm.get("confidence"),
        "unread": fm.get("unread"),
        "aliases": fm.get("aliases") or [],
        "code_index": fm.get("code_index"),
        "cleanup_candidate": fm.get("cleanup_candidate"),
        "cleanup_reason": fm.get("cleanup_reason"),
        "superseded_by": fm.get("superseded_by"),
        # v1.1：自足性 / 代码抢救
        "extraction": fm.get("extraction"),
        "deletion_readiness": fm.get("deletion_readiness"),
        "effective_deletion_readiness": (
            fm.get("deletion_readiness")
            if isinstance(fm.get("deletion_readiness"), str) and fm.get("deletion_readiness") in DELETION_READINESS
            else "not-ready"
        ),
        "what_would_be_lost": fm.get("what_would_be_lost"),
        "salvaged_code": clean(fm.get("salvaged_code")) or [],
        "salvaged_code_paths": _salvage_paths(fm.get("salvaged_code")),
        "reproduce": fm.get("reproduce"),
        "material_only": fm.get("material_only") is True,
        "references": fm.get("references") or [],
        "facets_present": (
            {facet: any(marker in (doc.body or "") for marker in markers)
             for facet, markers in FACET_MARKERS.items()}
        ),
        "path": doc.rel,
        "out_edges": len(graph["out_edges"].get(nid, [])),
        "backlinks": len(graph["backlinks"].get(nid, [])),
    }
    return record


# --------------------------------------------------------------------------- #
# 校验（task-1 的 13 条硬校验 + SCHEMA §4.4 的边规则）
# --------------------------------------------------------------------------- #


def validate_library(lib, graph=None):
    graph = graph or build_graph(lib)
    errors = []
    warnings = []
    for pe in lib.parse_errors:
        errors.append(_err(pe["code"], pe["message"], pe.get("path"), pe.get("line")))

    for dup in lib.duplicates:
        for rel in dup["paths"]:
            others = ", ".join(x for x in dup["paths"] if x != rel)
            errors.append(_err("duplicate_id", "id 必须全局唯一：%s 也出现在 %s" % (dup["id"], others), rel, None, dup["id"]))

    for doc in lib.docs:
        fm = doc.fm
        rel = doc.rel
        nid = doc.id
        rel_dir = posixpath.dirname(rel)

        for code, message in doc.warnings:
            warnings.append(_warn(code, message, rel, None, nid))

        unknown = sorted(k for k in fm if not k.startswith("__") and k not in KNOWN_FIELDS)
        if unknown:
            warnings.append(_warn("unknown_field", "契约 v1 未定义的字段，已忽略：%s" % ", ".join(unknown), rel, None, nid))

        # 3. 必填字段
        for field in REQUIRED_FIELDS:
            value = fm.get(field)
            if value is None or (isinstance(value, str) and not value.strip()) or (isinstance(value, (list, dict)) and not value):
                errors.append(_err("missing_field", "缺少必填字段或该字段为空：%s" % field, rel, None, nid))
            elif not isinstance(value, str):
                errors.append(_err("bad_field_type", "必填字段必须是字符串：%s 实际为 %s" % (field, type(value).__name__), rel, None, nid))

        # 4. id 正则 + slug 长度
        if isinstance(nid, str):
            if not ID_RE.match(nid):
                errors.append(_err("bad_id", "id 不匹配 ^(proj|know|exp|ach|dec|arc|inb)-[a-z0-9]+(-[a-z0-9]+)*$：%r" % nid, rel, None, nid))
            else:
                slug = nid.split("-", 1)[1]
                if len(slug) > SLUG_MAX:
                    errors.append(_err("bad_id", "id 的 slug 部分长度 %d 超过 %d：%r" % (len(slug), SLUG_MAX, nid), rel, None, nid))

        # 5. type 与目录一致
        expected_type = NODE_DIRS.get(rel_dir)
        declared_type = fm.get("type")
        if expected_type is None:
            errors.append(_err("type_dir_mismatch",
                               "文件不在 SCHEMA §1 的 7 个节点目录之一（所在目录 %r）" % (rel_dir or "<库根>"), rel, None, nid))
        elif isinstance(declared_type, str) and declared_type != expected_type:
            errors.append(_err("type_dir_mismatch",
                               "type=%r 与所在目录 %s/ 不一致，应为 %r" % (declared_type, rel_dir, expected_type), rel, None, nid))

        # 6. status 枚举 + raw 仅限 inbox
        status = fm.get("status")
        if isinstance(status, str) and status:
            if status not in STATUSES:
                errors.append(_err("bad_status", "status=%r 不在枚举 %s 内" % (status, "|".join(STATUSES)), rel, None, nid))
            elif status == "raw" and rel_dir != "inbox":
                errors.append(_err("raw_outside_inbox", "status: raw 只允许出现在 inbox/，当前在 %s/" % rel_dir, rel, None, nid))

        # 7. 日期
        for field in ("created", "updated"):
            value = fm.get(field)
            if isinstance(value, str) and value.strip() and not _is_date(value):
                errors.append(_err("bad_date", "%s=%r 不是合法的 YYYY-MM-DD" % (field, value), rel, None, nid))
        if _is_date(fm.get("created")) and _is_date(fm.get("updated")) and fm["updated"] < fm["created"]:
            warnings.append(_warn("updated_before_created", "updated(%s) 早于 created(%s)" % (fm["updated"], fm["created"]), rel, None, nid))

        # confidence 枚举（§4.4.4 依赖它，故为硬校验）
        confidence = fm.get("confidence")
        if confidence is not None and confidence not in CONFIDENCES:
            errors.append(_err("bad_confidence", "confidence=%r 不在枚举 high|medium|low 内" % (confidence,), rel, None, nid))
        confidence_effective = confidence if isinstance(confidence, str) else "medium"

        # 8-11. relations
        rels = fm.get("relations")
        if rels is None:
            rels = []
        if not isinstance(rels, list):
            errors.append(_err("bad_relations", "relations 必须是列表，实际为 %s" % type(rels).__name__, rel, None, nid))
            rels = []
        for index, item in enumerate(rels):
            if not isinstance(item, dict):
                errors.append(_err("bad_relation_entry", "relations[%d] 必须是对象（含 type/target），实际为 %s" % (index, type(item).__name__), rel, None, nid))
                continue
            line = item.get("__line__")
            edge_type = item.get("type")
            target = item.get("target")
            where = "relations[%d]" % index
            if not isinstance(edge_type, str) or not edge_type.strip():
                errors.append(_err("bad_edge_type", "%s 缺少 type" % where, rel, line, nid))
            elif edge_type not in EDGE_TYPES:
                errors.append(_err("bad_edge_type", "%s 的 type=%r 不在 10 种封闭集内" % (where, edge_type), rel, line, nid))
            if not isinstance(target, str) or not target.strip():
                errors.append(_err("bad_edge_target", "%s 缺少 target（必须是非空字符串）" % where, rel, line, nid))
            else:
                if target == nid:
                    errors.append(_err("self_edge", "%s 是自指边（target == id == %r），契约禁止" % (where, nid), rel, line, nid,
                                       edge_type=edge_type, edge_target=target))
                elif target not in lib.by_id:
                    errors.append(_err("broken_edge", "%s 指向不存在的节点：%s --%s--> %s" % (where, nid, edge_type, target), rel, line, nid,
                                       edge_type=edge_type, edge_target=target))
            evidence = item.get("evidence")
            inferred = item.get("inferred")
            note = item.get("note")
            has_evidence = isinstance(evidence, str) and evidence.strip() != ""
            has_note = isinstance(note, str) and note.strip() != ""
            if not has_evidence and inferred is not True:
                errors.append(_err("edge_without_evidence",
                                   "%s 既没有非空 evidence，也没有 inferred: true（禁止编造因果关系）" % where, rel, line, nid,
                                   edge_type=edge_type, edge_target=target))
            if inferred is True and not has_note:
                errors.append(_err("edge_inferred_without_note",
                                   "%s 标了 inferred: true 却没有非空 note 说明为什么还没证据" % where, rel, line, nid,
                                   edge_type=edge_type, edge_target=target))
            if inferred is True and confidence_effective != "low":
                errors.append(_err("inferred_edge_confidence_not_low",
                                   "%s 标了 inferred: true，则本节点 confidence 必须为 low，当前为 %r（SCHEMA §4.4.4）"
                                   % (where, confidence_effective), rel, line, nid, edge_type=edge_type, edge_target=target))

        # 字段类型的宽松检查（非硬校验）
        tags = fm.get("tags")
        if tags is not None and not isinstance(tags, list):
            warnings.append(_warn("bad_field_type", "tags 应为列表，实际为 %s（已按空处理）" % type(tags).__name__, rel, None, nid))
        unread = fm.get("unread")
        if unread is not None and not isinstance(unread, bool):
            warnings.append(_warn("bad_field_type", "unread 应为布尔，实际为 %s" % type(unread).__name__, rel, None, nid))
        title = fm.get("title")
        if isinstance(title, str) and len(title) > 80:
            warnings.append(_warn("title_too_long", "title 长度 %d 超过 80 字" % len(title), rel, None, nid))
        summary = fm.get("summary")
        if isinstance(summary, str) and len(summary) > 200:
            warnings.append(_warn("summary_too_long", "summary 长度 %d 超过 200 字" % len(summary), rel, None, nid))
        superseded_by = fm.get("superseded_by")
        if isinstance(superseded_by, str) and superseded_by.strip() and superseded_by not in lib.by_id:
            warnings.append(_warn("superseded_by_unresolved",
                                  "便捷字段 superseded_by=%r 指向不存在的节点；建议改用一条 superseded_by 边" % superseded_by,
                                  rel, None, nid))

        # ---- v1.1：自足性（能不能删原项目）与代码抢救 ----

        extraction = fm.get("extraction")
        if extraction is not None:
            if not isinstance(extraction, dict):
                errors.append(_err("bad_extraction", "extraction 必须是对象 {read_level, files_read, notes}，实际为 %s"
                                   % type(extraction).__name__, rel, None, nid))
            else:
                read_level = extraction.get("read_level")
                if read_level is not None and read_level not in READ_LEVELS:
                    errors.append(_err("bad_extraction", "extraction.read_level=%r 不在枚举 %s 内"
                                       % (read_level, "|".join(READ_LEVELS)), rel, None, nid))
                files_read = extraction.get("files_read")
                if files_read is not None and not isinstance(files_read, int):
                    warnings.append(_warn("bad_field_type", "extraction.files_read 应为整数，实际为 %s"
                                          % type(files_read).__name__, rel, None, nid))
                notes = extraction.get("notes")
                if notes is not None and not isinstance(notes, str):
                    warnings.append(_warn("bad_field_type", "extraction.notes 应为字符串，实际为 %s"
                                          % type(notes).__name__, rel, None, nid))
                unknown_extraction = sorted(k for k in extraction if k not in ("read_level", "files_read", "notes"))
                if unknown_extraction:
                    warnings.append(_warn("unknown_field", "extraction 内未定义字段，已忽略：%s"
                                          % ", ".join(unknown_extraction), rel, None, nid))

        readiness = fm.get("deletion_readiness")
        if readiness is not None and (not isinstance(readiness, str) or readiness not in DELETION_READINESS):
            errors.append(_err("bad_deletion_readiness", "deletion_readiness=%r 不在枚举 %s 内"
                               % (readiness, "|".join(DELETION_READINESS)), rel, None, nid))

        lost = fm.get("what_would_be_lost")
        if lost is not None and not isinstance(lost, str):
            warnings.append(_warn("bad_field_type", "what_would_be_lost 应为字符串，实际为 %s"
                                  % type(lost).__name__, rel, None, nid))
        if isinstance(readiness, str) and readiness in ("not-ready", "partial") and not (isinstance(lost, str) and lost.strip()):
            warnings.append(_warn("missing_what_would_be_lost",
                                  "deletion_readiness=%s 却未写 what_would_be_lost：用户批删除时看不到会永久失去什么（v1.1 §8）"
                                  % readiness, rel, None, nid))
        if readiness == "ready" and fm.get("unread") is True:
            warnings.append(_warn("ready_but_unread",
                                  "deletion_readiness: ready 但 unread: true：卡片只有扫描事实层，删掉源文件后可能什么都不剩（v1.1）",
                                  rel, None, nid))

        # §9.1 / §9.1.1：project 卡是"这个项目能不能删"的唯一权威卡。
        # 缺字段时按 §9.1 保守缺省（not-ready）是对的，但**代价必须显式**：
        # 否则新 agent 照模板建卡、validate 得 0 错误、用户批删除时只看到"不能删"却不知原因。
        node_type_effective = declared_type if isinstance(declared_type, str) else expected_type
        if node_type_effective == "project":
            if readiness is None:
                warnings.append(_warn("project_missing_deletion_readiness",
                                      "project 卡未写 deletion_readiness：readiness 视图会按 §9.1 缺省算作 not-ready（保守），"
                                      "用户看到的只是「不能删」，真实原因却是字段没填；请显式声明 ready|partial|not-ready|keep",
                                      rel, None, nid))
            if not (isinstance(lost, str) and lost.strip()) and not (isinstance(readiness, str) and readiness in ("not-ready", "partial")):
                # 上面 missing_what_would_be_lost 已报过的不重复报，保证一卡一条
                warnings.append(_warn("project_missing_what_would_be_lost",
                                      "project 卡未写 what_would_be_lost：用户批删除时看不到会永久失去什么（§9.2）；"
                                      "即使确认没有损失，也应显式写「无知识损失，重建成本是…」", rel, None, nid))

        # §8.6：原料不进库（material_only）——它只回答"要不要存原料"，不回答"能不能删原料"。
        # 三条都是警告，不做硬错误（写作质量问题，且不想打断在途写作）。
        material_only = fm.get("material_only")
        if material_only is not None and not isinstance(material_only, bool):
            warnings.append(_warn("bad_field_type", "material_only 应为布尔，实际为 %s（已忽略）"
                                  % type(material_only).__name__, rel, None, nid))
        reproduce = fm.get("reproduce")
        has_reproduce = isinstance(reproduce, str) and reproduce.strip() != ""
        if reproduce is not None and not isinstance(reproduce, str):
            warnings.append(_warn("bad_field_type", "reproduce 应为字符串（可执行步骤），实际为 %s"
                                  % type(reproduce).__name__, rel, None, nid))
        elif isinstance(reproduce, str) and not has_reproduce:
            warnings.append(_warn("reproduce_empty",
                                  "reproduce 是空串/纯空白：它必须写清怎么把东西重新做出来 / 重新拿回来（§8.6）",
                                  rel, None, nid))
        if material_only is True and not has_reproduce:
            warnings.append(_warn("material_only_without_reproduce",
                                  "material_only: true 却没写可执行的 reproduce：原料不进库时，卡必须写清怎么把资料"
                                  "重新生成 / 重新拿到（动作 + 参数 + 判据，不是“见某文档”；§8.6）", rel, None, nid))
        if has_reproduce and _reproduce_looks_like_pointer(reproduce):
            warnings.append(_warn("reproduce_looks_like_pointer",
                                  "reproduce 读起来像指针（出现「见/详见/参考」，且看不到命令或数字）：它必须是能照着做的步骤，"
                                  "否则就成了第二个“指针字段”（§8.6）", rel, None, nid))

        # §8.7 第 4 面：references（参考了什么 = 被实现的东西当年参考了什么，区别于 source_paths）
        references = fm.get("references")
        references_present = False
        if references is not None:
            if not isinstance(references, list):
                warnings.append(_warn("bad_field_type",
                                      "references 应为字符串数组（URL 或 `文件:行`），实际为 %s（已忽略）"
                                      % type(references).__name__, rel, None, nid))
            else:
                bad_entries = [x for x in references if not isinstance(x, str) or not x.strip()]
                if bad_entries:
                    warnings.append(_warn("bad_field_type",
                                          "references 的元素必须是非空字符串，实际有 %d 个非法条目：%r"
                                          % (len(bad_entries), bad_entries[:3]), rel, None, nid))
                references_present = any(isinstance(x, str) and x.strip() for x in references)
                # 空数组 [] 合法：它正是 §8.7「参考来源未记录」的机器可读形态，不报

        # §8.7 五面：正文里「原理 / 参考 / 完成」三类标记同时全缺才提示（刻意保守，只警告）
        if node_type_effective == "project":
            missing_facets = _missing_facets(doc.body, references_present=references_present)
            if len(missing_facets) == len(FACET_MARKERS):
                warnings.append(_warn("project_missing_facets",
                                      "正文里看不到「原理」「参考了什么」「完成了什么」任一小节（§8.7 要求项目卡五个面都在）："
                                      "第 2–5 面可以写「未读／未明」「参考来源未记录」「无读数」，但必须显式写——留空白＝声称没有这一面，"
                                      "与「不许用没读过的卡冒充完整知识」是同一条纪律", rel, None, nid))

        salvaged = fm.get("salvaged_code")
        if salvaged is not None:
            if not isinstance(salvaged, list):
                errors.append(_err("bad_salvaged_code", "salvaged_code 必须是数组（元素为路径字符串，或含 path 的对象），实际为 %s"
                                   % type(salvaged).__name__, rel, None, nid))
            else:
                for entry in salvaged:
                    path_text, is_object = _salvage_entry_path(entry)
                    if is_object:
                        for code, message in _salvage_manifest_issues(entry):
                            errors.append(_err(code, "%s（对象形态清单不合法，path=%s）"
                                               % (message, path_text or "(缺失)"), rel, None, nid))
                        unknown_keys = _salvage_unknown_keys(entry)
                        if unknown_keys:
                            warnings.append(_warn("unknown_field", "salvaged_code 对象形态出现未定义字段：%s"
                                                  % ", ".join(unknown_keys), rel, None, nid))
                        if path_text is None:
                            continue  # 缺 path 已由 bad_salvage_manifest 报过
                    elif path_text is None:
                        errors.append(_err("bad_salvaged_code",
                                           "salvaged_code 的条目必须是非空路径字符串，或含非空 path 的对象；实际为 %r" % (entry,),
                                           rel, None, nid))
                        continue
                    declared = Path(path_text)
                    resolved = declared if declared.is_absolute() else (lib.root / declared)
                    if not resolved.exists():
                        errors.append(_err("salvaged_code_missing",
                                           "salvaged_code 声称抢救了 %s，但该路径不存在（解析为 %s）：卡片不能声称救了代码而实际没救"
                                           % (path_text, resolved), rel, None, nid))
                    elif not declared.is_absolute() and not path_text.replace("\\", "/").startswith("code/"):
                        warnings.append(_warn("salvaged_code_outside_code_dir",
                                              "salvaged_code 条目 %r 不在 code/ 下（v1.1 建议放 code/<节点id>/）" % path_text,
                                              rel, None, nid))

        # §8.2：提取深度决定可以判到哪一档（档位上限）
        read_level = extraction.get("read_level") if isinstance(extraction, dict) else None
        if (isinstance(extraction, dict) and isinstance(readiness, str) and readiness in DELETION_READINESS):
            if isinstance(read_level, str) and read_level in READINESS_CAP and readiness not in READINESS_CAP[read_level]:
                errors.append(_err("readiness_exceeds_read_level",
                                   "extraction.read_level=%s 最多只能判 %s，但 deletion_readiness=%r（§8.2 后果列）"
                                   % (read_level, "/".join(READINESS_CAP[read_level]), readiness), rel, None, nid))

        # §8.2 三道闸：not-applicable 防滥用（闸2/闸3 硬错误，闸1 启发式警告）
        if read_level == "not-applicable":
            if not (isinstance(fm.get("cleanup_reason"), str) and fm["cleanup_reason"].strip()):
                errors.append(_err("not_applicable_missing_reason",
                                   "extraction.read_level=not-applicable 时 cleanup_reason 必须非空，并说明为什么它可重建"
                                   "（§8.2 闸2）", rel, None, nid))
            if not (isinstance(lost, str) and lost.strip()):
                errors.append(_err("not_applicable_missing_loss",
                                   "extraction.read_level=not-applicable 时 what_would_be_lost 必须显式写明，且只能写重建成本"
                                   "（§8.2 闸3）", rel, None, nid))
            if not _mentions_rebuild(doc.body):
                warnings.append(_warn("not_applicable_without_rebuild_note",
                                      "read_level=not-applicable 但正文里找不到重建方式字样（%s）：§8.2 闸1 要求正文写明重建方式"
                                      % "/".join(REBUILD_KEYWORDS[:6]), rel, None, nid))

        # §9.2：what_would_be_lost 必须具体（长度启发式，警告不阻断）
        if isinstance(lost, str) and lost.strip() and len(lost.strip()) < VAGUE_LOST_MIN_CHARS:
            warnings.append(_warn("what_would_be_lost_too_vague",
                                  "what_would_be_lost 只有 %d 个字符，太笼统（§9.2 要求具体到读数/口径/脚本）"
                                  % len(lost.strip()), rel, None, nid))

        # §9.3：高危路径标成 ready = 阻断级误判
        if readiness == "ready":
            candidates = []
            source_paths = fm.get("source_paths")
            if isinstance(source_paths, list):
                candidates.extend(x for x in source_paths if isinstance(x, str))
            if isinstance(salvaged, list):
                candidates.extend(x for x in _salvage_paths(salvaged) if Path(x).is_absolute())
            for text in candidates:
                norm = text.replace("\\", "/").rstrip("/").lower()
                for risky in HIGH_RISK_PATHS:
                    risky_norm = risky.replace("\\", "/").rstrip("/").lower()
                    if norm == risky_norm or norm.startswith(risky_norm + "/"):
                        errors.append(_err("ready_on_high_risk_path",
                                           "deletion_readiness: ready，但 %s 属于 §9.3 已知高危对象（唯一副本，应为 keep）："
                                           "这是阻断级误判" % text, rel, None, nid, high_risk_path=risky))
                        break

    errors = sort_issues(errors)
    warnings = sort_issues(warnings)
    return errors, warnings


def broken_edges_from_errors(errors):
    out = []
    for item in errors:
        if item.get("code") == "broken_edge":
            out.append({
                "source": item.get("id"),
                "source_path": item.get("path"),
                "type": item.get("edge_type"),
                "target": item.get("edge_target"),
                "line": item.get("line"),
                "message": item.get("message"),
            })
    return out


# --------------------------------------------------------------------------- #
# index.json / graph.json / INDEX.md
# --------------------------------------------------------------------------- #


def render_index_md(lib, graph, stats):
    out = []
    out.append("# 知识库总目录（INDEX.md）")
    out.append("")
    out.append("> 本文件由 `python tools\\kb.py build` 生成，**手改无效**；真源是同目录下的 Markdown 节点。")
    out.append("> 契约版本：%s ｜ 生成时间：%s" % (SCHEMA_VERSION, stats["generated_at"]))
    out.append("> 节点 %d ｜ 边 %d ｜ 反向索引 %d ｜ 孤立节点 %d ｜ 断开边 %d ｜ 解析错误 %d"
               % (stats["nodes"], stats["edges"], stats["backlinks"], stats["isolated"]["count"],
                  stats["broken_edges"], stats["parse_errors"]))
    out.append("")
    out.append("## 全库统计")
    out.append("")
    out.append("| 目录 | type | 节点数 | 出边数 | 入边数 | 孤立节点数 |")
    out.append("|---|---|---|---|---|---|")
    for dirname in DIR_ORDER:
        detail = stats["by_dir_detail"][dirname]
        out.append("| `%s/` | `%s` | %d | %d | %d | %d |"
                   % (dirname, NODE_DIRS[dirname], detail["nodes"], detail["out_edges"], detail["in_edges"], detail["isolated"]))
    out.append("| **合计** | — | %d | %d | %d | %d |"
               % (stats["nodes"], stats["edges"], stats["backlinks"], stats["isolated"]["count"]))
    out.append("")
    out.append("- 未读（`unread: true`）：%d ｜ 清理候选（`cleanup_candidate: true`）：%d ｜ 节点文件体量：%d 字节"
               % (stats["unread"], stats["cleanup_candidates"], stats["node_file_bytes"]))
    material_only_ids = sorted(nid for nid in lib.by_id if lib.by_id[nid].fm.get("material_only") is True)
    out.append("- 原料型卡（`material_only: true`，原料本体不进库、只存做法）：%d 张%s"
               % (len(material_only_ids), ("：" + "、".join("`%s`" % i for i in material_only_ids)) if material_only_ids else ""))
    out.append("  > `material_only` 与 `deletion_readiness` 回答**两个独立问题**（SCHEMA §8.6）：前者只管「要不要存原料」，"
               "后者管「能不能删原料」——不要合起来读，更不许因为「资料不进库」就判 `ready`。")
    out.append("- 边类型分布：" + ("、".join("`%s` %d" % (k, v) for k, v in stats["edges_by_type"].items()) or "（无）"))
    out.append("")

    proj = stats["readiness"]["projects"]
    other = stats["readiness"]["other_types"]
    out.append("### 删除就绪度（`deletion_readiness`，v1.1）")
    out.append("")
    out.append("> 用户批删除时看这里（主口径 = `type: project`；其他类型只作补充）。"
               "**字段缺失时的默认语义是 `not-ready`**（保守优先，SCHEMA §9.1）；「未标注」单列，不并入 ready。")
    out.append("")
    out.append("| 档位 | 含义 | 项目数（卡片声明） | 项目数（含缺省语义） | 占全部项目 |")
    out.append("|---|---|---|---|---|")
    for level in DELETION_READINESS:
        out.append("| `%s` | %s | %d | %d | %.1f%% |"
                   % (level, READINESS_MEANING[level], proj["declared"][level], proj["effective"][level],
                      proj["pct_of_effective"][level]))
    out.append("| **未标注** | %s | %d | —（已计入 not-ready） | — |"
               % (READINESS_MEANING["未标注"], proj["unmarked"]))
    out.append("")
    out.append("- 项目节点 %d 个；其他类型节点 %d 个（补充口径，含缺省语义：ready %d / partial %d / not-ready %d / keep %d，未标注 %d）"
               % (proj["total"], other["total"], other["effective"]["ready"], other["effective"]["partial"],
                  other["effective"]["not-ready"], other["effective"]["keep"], other["unmarked"]))
    out.append("- 高危路径（标 ready 即阻断级误判，§9.3）：%s" % "、".join(stats["readiness"]["high_risk_paths"]))
    out.append("")

    ids_by_dir = {}
    for nid, doc in lib.by_id.items():
        ids_by_dir.setdefault(posixpath.dirname(doc.rel), []).append(nid)
    for dirname in DIR_ORDER:
        ids = sorted(ids_by_dir.get(dirname, []))
        detail = stats["by_dir_detail"][dirname]
        out.append("## %s/ — `%s`（%d 条）" % (dirname, NODE_DIRS[dirname], len(ids)))
        out.append("")
        out.append("> 本节统计：节点 %d ｜ 出边 %d ｜ 入边 %d ｜ 孤立节点 %d"
                   % (detail["nodes"], detail["out_edges"], detail["in_edges"], detail["isolated"]))
        out.append("")
        if not ids:
            out.append("- （空）")
            out.append("")
            continue
        for nid in ids:
            doc = lib.by_id[nid]
            fm = doc.fm
            title = fm.get("title") or "(无 title)"
            summary = fm.get("summary") or "(无 summary)"
            declared = fm.get("deletion_readiness")
            if isinstance(declared, str) and declared in DELETION_READINESS:
                tag = "[%s]" % declared
            else:
                tag = "[未标 deletion_readiness]"
            # §8.6：原料型卡给个可见标记，但**不改**它的 deletion_readiness 档位
            material_tag = " [资料·仅存做法]" if fm.get("material_only") is True else ""
            out.append("- `%s` %s%s **%s** — %s（出 %d / 入 %d）"
                       % (nid, tag, material_tag, title, summary,
                          len(graph["out_edges"].get(nid, [])), len(graph["backlinks"].get(nid, []))))
        out.append("")

    isolated = stats["isolated"]["ids"]
    out.append("## 孤立节点（既无出边也无入边）")
    out.append("")
    if isolated:
        for nid in isolated:
            out.append("- `%s` %s" % (nid, lib.by_id[nid].fm.get("title") or ""))
    else:
        out.append("- （无）")
    out.append("")

    out.append("## 断开的边（target 指向尚未存在的节点）")
    out.append("")
    if graph["broken_edges"]:
        out.append("| 来源 | 边类型 | 目标 | 位置 |")
        out.append("|---|---|---|---|")
        for item in graph["broken_edges"]:
            out.append("| `%s` | `%s` | `%s` | %s%s |"
                       % (item["source"], item["type"], item["target"], item["source_path"],
                          (":%d" % item["line"]) if item.get("line") else ""))
    else:
        out.append("- （无）")
    out.append("")

    if lib.parse_errors:
        out.append("## 解析错误")
        out.append("")
        for item in lib.parse_errors:
            out.append("- %s%s：%s" % (item["path"], (":%d" % item["line"]) if item.get("line") else "", item["message"]))
        out.append("")

    return "\n".join(out).rstrip("\n") + "\n"


def write_projections(lib, graph, stats):
    index_payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": stats["generated_at"],
        "counts": {
            "nodes": stats["nodes"],
            "edges": stats["edges"],
            "backlinks": stats["backlinks"],
            "broken_edges": stats["broken_edges"],
            "parse_errors": stats["parse_errors"],
            "isolated": stats["isolated"]["count"],
            "cleanup_candidates": stats["cleanup_candidates"],
            "by_type": stats["by_type"],
            "by_status": stats["by_status"],
        },
        "nodes": [node_index_record(lib, lib.by_id[nid], graph) for nid in sorted(lib.by_id)],
    }
    graph_payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": stats["generated_at"],
        "nodes": {nid: {"title": lib.by_id[nid].fm.get("title"), "type": lib.by_id[nid].fm.get("type"),
                        "status": lib.by_id[nid].fm.get("status"), "path": lib.by_id[nid].rel}
                  for nid in sorted(lib.by_id)},
        "out_edges": {nid: graph["out_edges"][nid] for nid in sorted(graph["out_edges"])},
        "backlinks": {nid: graph["backlinks"][nid] for nid in sorted(graph["backlinks"])},
        "broken_edges": graph["broken_edges"],
        "stats": stats,
    }
    wrote = []
    write_text(lib.root / "index.json", dumps(index_payload))
    wrote.append("index.json")
    write_text(lib.root / "graph.json", dumps(graph_payload))
    wrote.append("graph.json")
    write_text(lib.root / "INDEX.md", render_index_md(lib, graph, stats))
    wrote.append("INDEX.md")
    return wrote


# --------------------------------------------------------------------------- #
# 命令实现
# --------------------------------------------------------------------------- #


def cmd_build(args):
    root = Path(args.root)
    lib = load_library(root)
    graph = build_graph(lib)
    stats = compute_stats(lib, graph)
    errors, warnings = validate_library(lib, graph)
    wrote = write_projections(lib, graph, stats)
    payload = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "root": str(root),
        "generated_at": stats["generated_at"],
        "counts": {
            "nodes": stats["nodes"],
            "edges": stats["edges"],
            "backlinks": stats["backlinks"],
            "broken_edges": stats["broken_edges"],
            "parse_errors": stats["parse_errors"],
            "isolated": stats["isolated"]["count"],
            "files_scanned": stats["files_scanned"],
            "errors": len(errors),
            "warnings": len(warnings),
        },
        "broken_edges": graph["broken_edges"],
        "parse_errors": lib.parse_errors,
        "wrote": wrote,
        "stats": stats,
    }
    if args.json:
        print(dumps(payload), end="")
    else:
        print("build 完成（契约 %s）" % SCHEMA_VERSION)
        print("  根目录：%s" % root)
        print("  节点：%d" % stats["nodes"])
        print("  边：%d" % stats["edges"])
        print("  反向索引：%d" % stats["backlinks"])
        print("  孤立节点：%d" % stats["isolated"]["count"])
        print("  断开边：%d" % stats["broken_edges"])
        print("  解析错误：%d" % stats["parse_errors"])
        print("  硬错误：%d（跑 validate 看清单）｜ 警告：%d" % (len(errors), len(warnings)))
        print("  写入：%s" % " / ".join(wrote))
    return 0


def cmd_validate(args):
    root = Path(args.root)
    lib = load_library(root)
    graph = build_graph(lib)
    stats = compute_stats(lib, graph)
    errors, warnings = validate_library(lib, graph)
    broken = broken_edges_from_errors(errors)
    payload = {
        "ok": not errors,
        "schema_version": SCHEMA_VERSION,
        "root": str(root),
        "counts": {
            "nodes": stats["nodes"],
            "edges": stats["edges"],
            "backlinks": stats["backlinks"],
            "files_scanned": stats["files_scanned"],
            "skipped_dirs": stats["skipped_dirs"],
            "reserved_root_md": stats["reserved_root_md"],
        },
        "errors": errors,
        "warnings": warnings,
        "broken_edges": broken,
        "parse_errors": lib.parse_errors,
    }
    if args.json:
        print(dumps(payload), end="")
    else:
        print("validate：%d 个硬错误，%d 个警告（节点 %d）" % (len(errors), len(warnings), stats["nodes"]))
        for item in errors:
            loc = "%s%s" % (item["path"] or "<库>", (":%d" % item["line"]) if item.get("line") else "")
            print("  ERROR  %-32s %s  %s" % (item["code"], loc, item["message"]))
        for item in warnings:
            loc = "%s%s" % (item["path"] or "<库>", (":%d" % item["line"]) if item.get("line") else "")
            print("  WARN   %-32s %s  %s" % (item["code"], loc, item["message"]))
        if errors:
            print("结论：不通过（退出码 1）；broken_edges=%d，parse_errors=%d" % (len(broken), len(lib.parse_errors)))
        else:
            print("结论：通过（退出码 0）；broken_edges=[]，parse_errors=[]")
    return 1 if errors else 0


def _score_node(query, doc):
    q = query.lower().strip()
    fm = doc.fm
    title = fm.get("title") if isinstance(fm.get("title"), str) else ""
    summary = fm.get("summary") if isinstance(fm.get("summary"), str) else ""
    nid = (doc.id or "").lower()
    tags = fm.get("tags") if isinstance(fm.get("tags"), list) else []
    aliases = fm.get("aliases") if isinstance(fm.get("aliases"), list) else []
    total = 0
    matched = set()
    if q and q == nid:
        total += 100
        matched.add("id")
    elif q and q in nid:
        total += 60
        matched.add("id")
    if q and title.lower() == q:
        total += 90
        matched.add("title")
    elif q and q in title.lower():
        total += 50
        matched.add("title")
    for tag in tags:
        text = str(tag).lower()
        if q and q == text:
            total += 40
            matched.add("tag")
            break
        if q and q in text:
            total += 20
            matched.add("tag")
            break
    if q and q in summary.lower():
        total += 30
        matched.add("summary")
    for alias in aliases:
        if q and q in str(alias).lower():
            total += 25
            matched.add("alias")
            break
    if q and q in doc.body.lower():
        total += 10
        matched.add("body")
    haystack = " ".join([nid, title, summary, doc.body[:4000]]).lower()
    for token in q.split():
        if token and token in haystack:
            total += 5
    return total, sorted(matched)


def cmd_search(args):
    root = Path(args.root)
    lib = load_library(root)
    graph = build_graph(lib)
    results = []
    for nid in sorted(lib.by_id):
        doc = lib.by_id[nid]
        fm = doc.fm
        if args.type and fm.get("type") != args.type:
            continue
        if args.tag:
            tags = fm.get("tags") if isinstance(fm.get("tags"), list) else []
            if args.tag.lower() not in [str(t).lower() for t in tags]:
                continue
        score, matched = _score_node(args.query, doc)
        if score > 0:
            results.append((score, nid, doc, matched))
    results.sort(key=lambda item: (-item[0], item[1]))
    limited = results[: max(0, args.limit)]
    payload = {
        "ok": True,
        "query": args.query,
        "filters": {"type": args.type, "tag": args.tag, "limit": args.limit},
        "count": len(limited),
        "total_matched": len(results),
        "results": [{
            "id": nid,
            "title": doc.fm.get("title"),
            "type": doc.fm.get("type"),
            "status": doc.fm.get("status"),
            "summary": doc.fm.get("summary"),
            "deletion_readiness": (doc.fm.get("deletion_readiness")
                                   if doc.fm.get("deletion_readiness") in DELETION_READINESS else None),
            "path": doc.rel,
            "score": score,
            "matched_in": matched,
            "out_edges": len(graph["out_edges"].get(nid, [])),
            "backlinks": len(graph["backlinks"].get(nid, [])),
        } for score, nid, doc, matched in limited],
    }
    if args.json:
        print(dumps(payload), end="")
    else:
        print("search：命中 %d 条（共 %d，query=%r）" % (len(limited), len(results), args.query))
        for index, (score, nid, doc, matched) in enumerate(limited, 1):
            declared = doc.fm.get("deletion_readiness")
            tag = "[%s]" % declared if declared in DELETION_READINESS else "[未标 readiness]"
            print("  %d. [%d] %s %s  (%s/%s)  %s"
                  % (index, score, nid, tag, doc.fm.get("type"), doc.fm.get("status"), doc.fm.get("title")))
            print("     %s" % (doc.fm.get("summary") or ""))
            print("     命中：%s ｜ %s" % (", ".join(matched) or "-", doc.rel))
    return 0


def cmd_show(args):
    root = Path(args.root)
    lib = load_library(root)
    graph = build_graph(lib)
    doc = lib.by_id.get(args.id)
    if doc is None:
        if args.json:
            print(dumps({"ok": False, "error": "not_found", "id": args.id, "root": str(root),
                         "hint": "用 search 找 id；或看 INDEX.md"}), end="")
        else:
            print("找不到节点：%s（用 search 找 id，或看 INDEX.md）" % args.id)
        return 1
    out_edges = graph["out_edges"].get(args.id, [])
    backlinks = graph["backlinks"].get(args.id, [])
    if args.json:
        print(dumps({
            "ok": True,
            "id": args.id,
            "path": doc.rel,
            "frontmatter": clean(doc.fm),
            "body": doc.body,
            "out_edges": out_edges,
            "backlinks": backlinks,
        }), end="")
    else:
        fm = clean(doc.fm)
        print("%s  %s" % (args.id, fm.get("title")))
        print("  文件：%s" % doc.rel)
        print("  type: %s ｜ status: %s ｜ created: %s ｜ updated: %s"
              % (fm.get("type"), fm.get("status"), fm.get("created"), fm.get("updated")))
        print("  confidence: %s ｜ unread: %s ｜ tags: %s"
              % (fm.get("confidence"), fm.get("unread"), ", ".join(str(t) for t in (fm.get("tags") or []))))
        print("  摘要：%s" % fm.get("summary"))
        if fm.get("cleanup_candidate"):
            print("  清理建议：%s（%s）" % (fm.get("cleanup_candidate"), fm.get("cleanup_reason")))
        declared = fm.get("deletion_readiness")
        if isinstance(declared, str) and declared in DELETION_READINESS:
            print("  删除就绪度：%s（%s）" % (declared, READINESS_MEANING.get(declared, "")))
        else:
            print("  删除就绪度：未标注 → 缺省语义 not-ready（§9.1，不能当作可删）")
        if fm.get("what_would_be_lost"):
            print("  删掉原项目会失去：%s" % fm.get("what_would_be_lost"))
        if fm.get("extraction"):
            print("  提取深度：%s" % clean(fm.get("extraction")))
        if isinstance(fm.get("salvaged_code"), list) and fm.get("salvaged_code"):
            print("  已抢救进 code/：%s" % "、".join(_salvage_paths(fm.get("salvaged_code"))))
        if isinstance(fm.get("references"), list):
            if fm["references"]:
                print("  参考了什么（references）：%s" % "、".join(str(x) for x in fm["references"]))
            else:
                print("  参考了什么（references）：[]（显式记「参考来源未记录」，未编造）")
        elif fm.get("references") is not None:
            print("  参考了什么（references）：字段类型非法（应为字符串数组），见 validate")
        if fm.get("material_only"):
            print("  原料型卡（material_only: true）：原料本体不进库；reproduce=%s"
                  % ("已写" if isinstance(fm.get("reproduce"), str) and fm.get("reproduce").strip() else "缺失（见 validate 警告）"))
        print("  出边（%d）：" % len(out_edges))
        for edge in out_edges:
            print("    --%s--> %s  evidence=%s%s"
                  % (edge["type"], edge["target"], edge["evidence"] or "(无)",
                     "  [inferred]" if edge["inferred"] else ""))
        print("  反向边（%d）：" % len(backlinks))
        for edge in backlinks:
            print("    <--%s-- %s  （%s）evidence=%s"
                  % (edge["type"], edge["source"], REVERSE_READ.get(edge["reverse_type"], ""), edge["evidence"] or "(无)"))
        print("  ---- 正文 ----")
        print(doc.body if doc.body.strip() else "(正文为空)")
    return 0


def _trace_related(edge):
    return edge["type"] in TRACE_EDGE_TYPES or REVERSE_EDGE.get(edge["type"]) in TRACE_EDGE_TYPES


def _trace_event_better(candidate, previous):
    """同一 (from,to,type) 的遍历事件取舍：depth 小者优先；同 depth 时优先「沿边」(out)。

    这条规则保证 hops 去重后是确定性的——不随 BFS 里的遍历顺序漂移。
    """
    if previous is None:
        return True
    rank = lambda event: (event["depth"], 0 if event["traversal"] == "out" else 1)
    return rank(candidate) < rank(previous)


def _trace_direction(depth_from, depth_to):
    """direction 相对查询根节点：由浅指向深 = forward；由深指向浅 = backward；同深度 = lateral。"""
    if depth_to > depth_from:
        return "forward"
    if depth_to < depth_from:
        return "backward"
    return "lateral"


def cmd_trace(args):
    root = Path(args.root)
    lib = load_library(root)
    graph = build_graph(lib)
    start = args.id
    if start not in lib.by_id:
        if args.json:
            print(dumps({"ok": False, "error": "not_found", "id": start}), end="")
        else:
            print("找不到节点：%s" % start)
        return 1
    depth_limit = max(0, args.depth)
    visited = {start: {"id": start, "depth": 0, "via": None}}
    # events: 遍历事件（同一条边可能在 BFS 的两端、不同层各被走到一次）。
    # 按 (from,to,type) 归并，保留 depth 最小的一条；depth 相同时优先「沿边」(out)。
    events = {}
    frontier = [start]
    for depth in range(1, depth_limit + 1):
        next_frontier = []
        for nid in frontier:
            for edge in sorted(graph["out_edges"].get(nid, []), key=lambda e: (e["type"], e["target"])):
                if not _trace_related(edge):
                    continue
                target = edge["target"]
                key = (nid, target, edge["type"])
                candidate = {"depth": depth, "traversal": "out", "evidence": edge.get("evidence")}
                if _trace_event_better(candidate, events.get(key)):
                    events[key] = candidate
                if target not in visited:
                    visited[target] = {"id": target, "depth": depth,
                                       "via": {"from": nid, "edge_type": edge["type"], "traversal": "out"}}
                    next_frontier.append(target)
            for edge in sorted(graph["backlinks"].get(nid, []), key=lambda e: (e["type"], e["source"])):
                if not _trace_related(edge):
                    continue
                source = edge["source"]
                key = (source, nid, edge["type"])
                candidate = {"depth": depth, "traversal": "in", "evidence": edge.get("evidence")}
                if _trace_event_better(candidate, events.get(key)):
                    events[key] = candidate
                if source not in visited:
                    visited[source] = {"id": source, "depth": depth,
                                       "via": {"from": nid, "edge_type": edge["type"], "traversal": "in"}}
                    next_frontier.append(source)
        frontier = next_frontier
        if not frontier:
            break

    # hops 是「边的事实」而不是「遍历事件」：每条 (from,to,type) 只出现一次。
    # direction 的基准是**查询根节点**，不是走过它的那次遍历：
    #   forward = 边沿声明方向 from→to 由浅指向深（背离根）
    #   backward = 由深指向浅（指向根）
    #   lateral  = 两端同深度（此时根无法定义方向，如实标注而不是硬编一个）
    hops = []
    for frm, to, edge_type in sorted(events):
        event = events[(frm, to, edge_type)]
        depth_from = visited[frm]["depth"]
        depth_to = visited[to]["depth"]
        hops.append({
            "from": frm,
            "to": to,
            "type": edge_type,
            "direction": _trace_direction(depth_from, depth_to),
            "depth": event["depth"],
            "depth_from": depth_from,
            "depth_to": depth_to,
            "traversal": event["traversal"],
            "evidence": event["evidence"],
        })
    direction_semantics = (
        "direction 相对查询根节点 %s：forward = 边沿声明方向 from→to 由浅指向深（背离根）；"
        "backward = 由深指向浅（指向根）；lateral = 两端同深度（根无法定义方向）。"
        "hops 按 (from,to,type) 去重，每条边只出现一次；traversal = out（沿 from 声明的边）/ in（逆着 backlink 走）。"
        % start
    )
    for nid, item in visited.items():
        via = item["via"]
        if not via:
            continue
        if via["traversal"] == "out":
            edge_from, edge_to = via["from"], nid
        else:
            edge_from, edge_to = nid, via["from"]
        via["edge_from"] = edge_from
        via["edge_to"] = edge_to
        via["direction"] = _trace_direction(visited[edge_from]["depth"], visited[edge_to]["depth"])
    nodes = [visited[nid] for nid in sorted(visited, key=lambda x: (visited[x]["depth"], x))]
    payload = {
        "ok": True,
        "id": start,
        "depth": depth_limit,
        "edge_types": list(TRACE_EDGE_TYPES),
        "direction_semantics": direction_semantics,
        "count": len(nodes),
        "hop_count": len(hops),
        "nodes": [{"id": item["id"], "depth": item["depth"], "title": lib.by_id[item["id"]].fm.get("title"),
                   "type": lib.by_id[item["id"]].fm.get("type"), "via": item["via"]} for item in nodes],
        "hops": hops,
    }
    if args.json:
        print(dumps(payload), end="")
    else:
        print("trace %s（深度 %d，沿 %s 双向）" % (start, depth_limit, "/".join(TRACE_EDGE_TYPES)))
        print("  口径：%s" % direction_semantics)
        for item in nodes:
            if item["depth"] == 0:
                print("  [起点] %s  %s" % (item["id"], lib.by_id[item["id"]].fm.get("title")))
            else:
                via = item["via"]
                if via["traversal"] == "out":
                    step = "%s --%s--> %s" % (via["from"], via["edge_type"], item["id"])
                else:
                    step = "%s <--%s-- %s" % (via["from"], via["edge_type"], item["id"])
                print("  [%d] %s  （%s ｜ direction=%s）  %s"
                      % (item["depth"], item["id"], step, via["direction"], lib.by_id[item["id"]].fm.get("title")))
        print("  共 %d 个节点，%d 条唯一边（按 (from,to,type) 去重后）" % (len(nodes), len(hops)))
    return 0


def cmd_neighbors(args):
    root = Path(args.root)
    lib = load_library(root)
    graph = build_graph(lib)
    nid = args.id
    if nid not in lib.by_id:
        if args.json:
            print(dumps({"ok": False, "error": "not_found", "id": nid}), end="")
        else:
            print("找不到节点：%s" % nid)
        return 1
    out_edges = graph["out_edges"].get(nid, [])
    backlinks = graph["backlinks"].get(nid, [])
    if args.type:
        out_edges = [e for e in out_edges if e["type"] == args.type or e["reverse_type"] == args.type]
        backlinks = [e for e in backlinks if e["type"] == args.type or e["reverse_type"] == args.type]
    if args.json:
        print(dumps({"ok": True, "id": nid, "filter": args.type, "out_edges": out_edges, "backlinks": backlinks}), end="")
    else:
        print("%s  %s" % (nid, lib.by_id[nid].fm.get("title")))
        print("  出边（%d）%s" % (len(out_edges), ("过滤：%s" % args.type) if args.type else ""))
        for edge in out_edges:
            print("    --%s--> %s" % (edge["type"], edge["target"]))
        print("  反向边（%d）" % len(backlinks))
        for edge in backlinks:
            print("    <--%s-- %s" % (edge["type"], edge["source"]))
    return 0


def slugify(text):
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return re.sub(r"-{2,}", "-", slug)


def _yaml_out(value):
    """写回 YAML 时的安全标量（含 : # 引号等一律加双引号转义）。"""
    if value == "":
        return '""'
    risky = any(ch in value for ch in ':#[]{}\'"') or value != value.strip() or value[:1] in "-?&*!|>%@`,"
    if not risky:
        return value
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def cmd_new(args):
    root = Path(args.root)
    node_type = args.type
    if node_type not in TYPE_DIRS:
        raise KbError("type 必须是 %s 之一，实际 %r" % ("|".join(sorted(TYPE_DIRS)), node_type))
    dirname = TYPE_DIRS[node_type]
    prefix = TYPE_PREFIX[node_type]
    # 模板按 type 命名（_templates/project.md），不是按目录名（projects/）
    template_candidates = [root / "_templates" / (node_type + ".md"), root / "_templates" / (dirname + ".md")]
    template = next((path for path in template_candidates if path.is_file()), None)
    if template is None:
        raise KbError("模板不存在：应存在 %s 之一" % " 或 ".join(str(path) for path in template_candidates))
    title = (args.title or "").strip()
    if not title:
        raise KbError("--title 不能为空")
    if args.id:
        nid = args.id.strip()
        if not ID_RE.match(nid):
            raise KbError("--id 不匹配 ^(proj|know|exp|ach|dec|arc|inb)-[a-z0-9]+(-[a-z0-9]+)*$：%r" % nid)
        if not nid.startswith(prefix + "-"):
            raise KbError("--id 前缀必须与 type 匹配：%s 的 id 必须以 %s- 开头（实际 %r）" % (node_type, prefix, nid))
    else:
        slug = slugify(title)
        if not slug:
            slug = "x" + _dt.datetime.now().strftime("%Y%m%d%H%M%S")
        nid = "%s-%s" % (prefix, slug)
    slug = nid.split("-", 1)[1]
    if len(slug) > SLUG_MAX:
        raise KbError("slug 长度 %d 超过 %d：%r" % (len(slug), SLUG_MAX, nid))
    target = root / dirname / (slug + ".md")
    if target.exists():
        if args.json:
            print(dumps({"ok": False, "error": "exists", "path": rel_posix(target, root)}), end="")
        else:
            print("目标已存在，拒绝覆盖：%s" % target)
        return 1
    text = read_text(template)
    today = _dt.date.today().isoformat()
    out = []
    title_done = False
    for line in text.replace("\r\n", "\n").split("\n"):
        if re.match(r"^id:\s*\S*\s*$", line):
            out.append("id: " + nid)
            continue
        if not title_done and re.match(r"^title:\s*", line):
            out.append("title: " + _yaml_out(title))
            title_done = True
            continue
        if re.match(r"^created:\s*", line):
            out.append("created: " + today)
            continue
        if re.match(r"^updated:\s*", line):
            out.append("updated: " + today)
            continue
        out.append(line)
    write_text(target, "\n".join(out))
    if args.json:
        print(dumps({"ok": True, "id": nid, "type": node_type, "path": rel_posix(target, root),
                     "template": rel_posix(template, root), "created": today}), end="")
    else:
        print("已从模板生成：%s" % rel_posix(target, root))
        print("  id：%s ｜ type：%s ｜ created/updated：%s" % (nid, node_type, today))
        print("  下一步：填 summary、tags、source_paths 与 relations（每条边给 evidence 或 inferred: true + note），然后跑 validate。")
    return 0


def _path_volume(path, cap=20000):
    """只读体量线索：文件大小 / 目录递归大小；不跟随符号链接，超过 cap 条目则标 partial。"""
    info = {"path": str(path), "exists": False, "kind": None, "files": 0, "bytes": 0, "partial": False}
    try:
        if path.is_dir():
            info["exists"] = True
            info["kind"] = "dir"
            stack = [path]
            seen = 0
            total = 0
            count = 0
            while stack:
                current = stack.pop()
                with os.scandir(current) as entries:
                    for entry in entries:
                        seen += 1
                        if seen > cap:
                            info["partial"] = True
                            stack = []
                            break
                        try:
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(Path(entry.path))
                            elif entry.is_file(follow_symlinks=False):
                                count += 1
                                total += entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            continue
            info["files"] = count
            info["bytes"] = total
        elif path.is_file():
            info["exists"] = True
            info["kind"] = "file"
            info["files"] = 1
            info["bytes"] = path.stat().st_size
    except OSError as exc:
        info["error"] = str(exc)
    return info


def _human_bytes(size):
    units = ("B", "KB", "MB", "GB", "TB")
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return ("%d %s" % (value, unit)) if unit == "B" else ("%.1f %s" % (value, unit))
        value /= 1024.0
    return "%d B" % size


def collect_cleanup_candidates(lib):
    items = []
    for nid in sorted(lib.by_id):
        doc = lib.by_id[nid]
        fm = doc.fm
        if fm.get("cleanup_candidate") is not True:
            continue
        raw_paths = fm.get("source_paths") if isinstance(fm.get("source_paths"), list) else []
        source_paths = [str(p) for p in raw_paths]
        # 相对路径一律相对库根解析（与 §8.4 对 salvaged_code 的口径一致）
        volumes = [_path_volume(Path(p) if Path(p).is_absolute() else (lib.root / p)) for p in source_paths]
        items.append({
            "id": nid,
            "title": fm.get("title"),
            "status": fm.get("status"),
            "type": fm.get("type"),
            "path": doc.rel,
            "source_paths": source_paths,
            "deletion_readiness": (fm.get("deletion_readiness")
                                   if fm.get("deletion_readiness") in DELETION_READINESS else None),
            "what_would_be_lost": fm.get("what_would_be_lost"),
            "cleanup_reason": fm.get("cleanup_reason"),
            "cleanup_reason_missing": not (isinstance(fm.get("cleanup_reason"), str) and fm.get("cleanup_reason").strip()),
            "volume": volumes,
            "volume_bytes_total": sum(v["bytes"] for v in volumes),
            "volume_files_total": sum(v["files"] for v in volumes),
        })
    return items


def cmd_cleanup(args):
    """仅汇总建议，不执行删除：本命令严格只读，不移动、不删除任何文件。"""
    root = Path(args.root)
    lib = load_library(root)
    items = collect_cleanup_candidates(lib)
    groups = {}
    for item in items:
        key = item["source_paths"][0] if item["source_paths"] else "(无 source_paths)"
        groups.setdefault(key, []).append(item)
    payload = {
        "ok": True,
        "read_only": True,
        "note": "仅汇总卡片里已写的 cleanup_candidate 建议；本命令不执行任何删除。",
        "count": len(items),
        "missing_reason": len([i for i in items if i["cleanup_reason_missing"]]),
        "total_bytes": sum(i["volume_bytes_total"] for i in items),
        "total_files": sum(i["volume_files_total"] for i in items),
        "groups": [{"group": key, "count": len(groups[key]), "items": groups[key]} for key in sorted(groups)],
        "items": items,
    }
    if args.json:
        print(dumps(payload), end="")
        return 0
    print("清理候选（cleanup_candidate: true）：%d 条 ｜ 仅汇总建议，不执行删除" % len(items))
    print("（批删除的主视图是 readiness；本命令是顺带看看哪个建议清理）")
    if not items:
        print("  （无。库里没有标记 cleanup_candidate 的节点。）")
        return 0
    for key in sorted(groups):
        print("")
        print("来源路径：%s  （%d 条）" % (key, len(groups[key])))
        for item in groups[key]:
            print("  - %s  [%s]  readiness=%s"
                  % (item["id"], item["status"],
                     item["deletion_readiness"] or "未标（缺省语义 not-ready）"))
            print("      %s" % (item["title"] or ""))
            print("      建议清理原因：%s" % (item["cleanup_reason"] or "（未写 cleanup_reason）"))
            if item["source_paths"]:
                for volume in item["volume"]:
                    if not volume["exists"]:
                        print("      体量：%s —— 路径不存在（可能已清理）" % volume["path"])
                    elif volume["kind"] == "file":
                        print("      体量：%s —— 文件 %s" % (volume["path"], _human_bytes(volume["bytes"])))
                    else:
                        tail = "，已达扫描上限（partial）" if volume["partial"] else ""
                        print("      体量：%s —— 目录 %s / %d 个文件%s"
                              % (volume["path"], _human_bytes(volume["bytes"]), volume["files"], tail))
            else:
                print("      体量：（未写 source_paths，无法估算）")
            print("      卡片：%s" % item["path"])
    print("")
    print("合计：%d 条 ｜ 约 %s / %d 个文件 ｜ 未写 cleanup_reason 的 %d 条"
          % (len(items), _human_bytes(payload["total_bytes"]), payload["total_files"], payload["missing_reason"]))
    return 0


def _attention_record(record):
    return {
        "id": record["id"],
        "title": record["title"],
        "type": record["type"],
        "path": record["path"],
        "deletion_readiness": record["deletion_readiness"],
        "effective_readiness": record["effective_readiness"],
        "what_would_be_lost": record["what_would_be_lost"],
        "missing_what_would_be_lost": record["missing_what_would_be_lost"],
        "read_level": record["read_level"],
        "salvaged_code": record["salvaged_code"],
    }


def _print_attention(record, indent="    "):
    marker = "  [资料·仅存做法]" if record.get("material_only") else ""
    print("%s- %s  [%s → 实际 %s]  %s%s"
          % (indent, record["id"], record["deletion_readiness"] or "未标注",
             record["effective_readiness"], record["title"] or "", marker))
    lost = record["what_would_be_lost"]
    if lost:
        print("%s    what_would_be_lost：%s" % (indent, lost))
    else:
        print("%s    what_would_be_lost：（未写——批删除时看不到会永久失去什么，先补它）" % indent)
    if record["salvaged_code"]:
        print("%s    已抢救进 code/：%s" % (indent, "、".join(record["salvaged_code"])))
    if record["read_level"]:
        print("%s    提取深度 extraction.read_level：%s" % (indent, record["read_level"]))
    print("%s    卡片：%s" % (indent, record["path"]))


def cmd_readiness(args):
    """仅汇总建议，不执行删除：本命令严格只读，不移动、不删除任何文件。

    口径（SCHEMA v1.1 §8/§9）：
      * 主口径 = `type: project` 的节点。同一项目可能有多张卡（proj/exp/know/ach），
        只有 project 卡回答「这个项目能不能删」，其余类型只作补充显示。
      * `deletion_readiness` 缺失时按 §9.1 的缺省语义计入 `not-ready`（保守优先），
        但显示上单列「未标注」，不把缺口藏进 not-ready。
      * 逐条列出 `not-ready` / `partial` 的 `what_would_be_lost`——用户批删除时看的就是这个。
    """
    root = Path(args.root)
    lib = load_library(root)
    records = [_readiness_record(lib, nid) for nid in lib.by_id]
    projects = [r for r in records if r["type"] == "project"]
    others = [r for r in records if r["type"] != "project"]
    p_declared, p_effective, p_unmarked = _readiness_buckets(projects)
    # 非 project 卡的未标注记 N/A：§9.1.1 规定它们只作补充说明、不参与汇总，
    # 落进 not-ready 会让视图报出"大规模未提取"，把 agent 推去做无意义的补字段工作。
    o_declared, o_effective, o_unmarked = _readiness_buckets(others, unmarked_fallback="N/A")
    p_pct = _pcts(p_effective, len(projects))

    order = {name: index for index, name in enumerate(DIR_ORDER)}
    dir_names = sorted({r["dir"] for r in records}, key=lambda name: (order.get(name, 99), name))
    by_dir = []
    for name in dir_names:
        subset = [r for r in records if r["dir"] == name]
        proj_subset = [r for r in subset if r["type"] == "project"]
        other_subset = [r for r in subset if r["type"] != "project"]
        declared_p, effective_p, unmarked_p = _readiness_buckets(proj_subset)
        declared_o, effective_o, unmarked_o = _readiness_buckets(other_subset, unmarked_fallback="N/A")
        declared = {key: declared_p[key] + declared_o[key] for key in DELETION_READINESS}
        effective = {key: effective_p.get(key, 0) + effective_o.get(key, 0)
                     for key in list(DELETION_READINESS) + ["N/A"]}
        by_dir.append({
            "dir": name or "(根目录)",
            "total": len(subset),
            "projects": len(proj_subset),
            "non_projects": len(other_subset),
            "declared": declared,
            "effective": effective,
            "unmarked": unmarked_p + unmarked_o,
            "unmarked_projects": unmarked_p,
            "unmarked_non_projects": unmarked_o,
            "records": [{"id": r["id"], "title": r["title"], "type": r["type"],
                         "deletion_readiness": r["deletion_readiness"],
                         "effective_readiness": r["effective_readiness"],
                         "what_would_be_lost": r["what_would_be_lost"]}
                        for r in sorted(subset, key=lambda r: r["id"])],
        })

    blocked = [r for r in projects if r["effective_readiness"] in ("not-ready", "partial")]
    blocked_others = [r for r in others if r["effective_readiness"] in ("not-ready", "partial")]
    na_others = [r for r in others if r["effective_readiness"] == "N/A"]
    material_only_records = [r for r in records if r["material_only"]]
    material_only_with_reproduce = [r for r in material_only_records if r["reproduce_present"]]
    ready_projects = [r for r in projects if r["effective_readiness"] == "ready"]
    keep_projects = [r for r in projects if r["effective_readiness"] == "keep"]
    payload = {
        "ok": True,
        "read_only": True,
        "note": "仅汇总卡片里已写的 deletion_readiness；本命令不执行任何删除。",
        "root": str(root),
        "primary_scope": "type: project",
        "default_when_missing": "not-ready",
        "default_when_missing_other_types": "N/A（非 project 卡不参与汇总，只作补充显示；SCHEMA §9.1.1）",
        "meaning": READINESS_MEANING,
        "total_nodes": len(records),
        "projects": {"total": len(projects), "declared": p_declared, "effective": p_effective,
                     "unmarked": p_unmarked, "pct_of_effective": p_pct},
        "other_types": {"total": len(others), "declared": o_declared, "effective": o_effective,
                        "unmarked": o_unmarked, "na": len(na_others), "participates_in_summary": False},
        "deletable_now": {"count": len(ready_projects), "ids": [r["id"] for r in ready_projects]},
        "do_not_delete": {"count": len(keep_projects), "ids": [r["id"] for r in keep_projects]},
        "needs_attention": {"count": len(blocked), "records": [_attention_record(r) for r in blocked]},
        "needs_attention_other_types": {"count": len(blocked_others),
                                        "records": [_attention_record(r) for r in blocked_others],
                                        "note": "只含非 project 卡里显式声明 not-ready/partial 的；未标注记 N/A，不计入"},
        "na_other_types": {"count": len(na_others), "ids": [r["id"] for r in na_others],
                           "note": "非 project 卡未标注 deletion_readiness：按 §9.1.1 不参与汇总，仅列出供参考"},
        "by_dir": by_dir,
        "records": records,
        "high_risk_paths": list(HIGH_RISK_PATHS),
        "read_levels": _read_level_counts(records),
        "material_only": {
            "count": len(material_only_records),
            "ids": [r["id"] for r in material_only_records],
            "with_reproduce": len(material_only_with_reproduce),
            "without_reproduce_ids": [r["id"] for r in material_only_records if not r["reproduce_present"]],
            "note": "原料本体不进库、只存做法（SCHEMA §8.6）。它与 deletion_readiness 回答两个独立问题，"
                    "**不参与四档统计**：material_only 只管「要不要存原料」，deletion_readiness 管「能不能删原料」。",
        },
    }
    if args.json:
        print(dumps(payload), end="")
        return 0

    print("删除就绪度（deletion_readiness，SCHEMA v1.1 §8/§9）：仅汇总建议，不执行删除")
    print("  主口径 = type: project（%d 个项目节点）；缺失时按 §9.1 计入 not-ready（保守优先）" % len(projects))
    print("")
    print("  项目节点分布（含缺省语义的实际口径）：")
    for level in DELETION_READINESS:
        print("    %-9s %3d 个 ｜ 占项目 %5.1f%% ｜ %s"
              % (level, p_effective[level], p_pct[level], READINESS_MEANING[level]))
    print("    %-9s %3d 个 ｜ 已计入 not-ready，但单列出来：请先补 deletion_readiness 再批删除"
          % ("未标注", p_unmarked))
    print("  卡片声明口径（不含缺省）：ready %d ｜ partial %d ｜ not-ready %d ｜ keep %d"
          % (p_declared["ready"], p_declared["partial"], p_declared["not-ready"], p_declared["keep"]))
    print("")
    print("  其他类型节点（补充口径，%d 个；**不参与汇总**，只作参考）：ready %d ｜ partial %d ｜ not-ready %d ｜ keep %d ｜ 未标注→N/A %d"
          % (len(others), o_effective["ready"], o_effective["partial"], o_effective["not-ready"],
             o_effective["keep"], o_effective["N/A"]))
    print("    （SCHEMA §9.1.1：唯一权威是该项目 type: project 的那张卡；其余类型的值不参与汇总，"
          "未标注记 N/A，不计入 not-ready）")
    levels = _read_level_counts(records)
    print("  提取深度分布（extraction.read_level）：%s ｜ 未标注 %d"
          % (" ｜ ".join("%s %d" % (level, levels[level]) for level in READ_LEVELS), levels["未标注"]))
    print("    （not-applicable = 对象本身不含需留存的自产知识，如纯缓存；这类对象的存在量就是可安全回收的候选量）")
    print("")
    print("  原料型卡（material_only: true，原料本体不进库、只存做法）：%d 张 ｜ 已写 reproduce 的 %d 张"
          % (len(material_only_records), len(material_only_with_reproduce)))
    if material_only_records:
        for record in material_only_records:
            print("    - %s%s  %s"
                  % (record["id"], "" if record["reproduce_present"] else "  [缺 reproduce]",
                     (record["title"] or "")[:40]))
    print("    注意：material_only 与 deletion_readiness 是**两个独立问题**（SCHEMA §8.6）——")
    print("          前者只管「要不要存原料」，后者管「能不能删原料」，答案互不代替；")
    print("          绝不允许因为「资料不进库」就把卡判成 ready（手写语料 / 唯一原始测量属于资产，应判 keep/partial）。")
    print("")
    print("  按目录（含缺省语义的实际口径；N/A = 非 project 卡的未标注，不参与汇总）：")
    for group in by_dir:
        eff = group["effective"]
        print("    %-16s 节点 %d（项目 %d / 非项目 %d）：ready %d ｜ partial %d ｜ not-ready %d ｜ keep %d ｜ N/A %d ｜ 未标 %d"
              % (group["dir"] + "/", group["total"], group["projects"], group["non_projects"],
                 eff["ready"], eff["partial"], eff["not-ready"], eff["keep"], eff["N/A"],
                 group["unmarked"]))
    print("")
    print("  必须逐条复核（项目：not-ready / partial，共 %d 条）——批删除前看这里：" % len(blocked))
    if not blocked:
        print("    （无）")
    for record in blocked:
        _print_attention(record, indent="    ")
    if na_others:
        print("")
        print("  非 project 卡未标注 deletion_readiness（记 N/A，不参与汇总；仅供你判断是否需要补字段）：%d 条"
              % len(na_others))
        for record in na_others[:20]:
            print("    - %s  [%s]  %s" % (record["id"], record["type"], record["title"] or ""))
        if len(na_others) > 20:
            print("    …（其余 %d 条见 --json 的 na_other_types.ids）" % (len(na_others) - 20))
    if blocked_others:
        print("")
        print("  其他类型的 not-ready / partial（仅显式声明者，补充，共 %d 条；项目口径见上）：" % len(blocked_others))
        for record in blocked_others:
            _print_attention(record, indent="    ")
    print("")
    print("  可以删原项目的（ready，%d 个）：%s"
          % (len(ready_projects), "、".join(r["id"] for r in ready_projects) or "（无）"))
    print("  不要删的（keep，%d 个）：%s"
          % (len(keep_projects), "、".join(r["id"] for r in keep_projects) or "（无）"))
    print("  高危路径（标 ready = 阻断级误判，§9.3）：%s" % "、".join(HIGH_RISK_PATHS))
    print("  本命令只读：没有移动或删除任何文件。")
    return 0


def cmd_salvage(args):
    """仅核查、不修改：本命令严格只读，不写、不移动、不删除任何文件。

    回答一个问题：**卡片声称抢救的代码，现在还在不在、还是不是当初那份？**

    每个条目一个主状态：
      SOURCE_MATCH    源仍在，且当前 sha256 与卡片记录的 `source_sha256` 一致（源未变）
      SOURCE_DRIFTED  源存在但 sha256 不同（源在复制之后被改过）
      SOURCE_GONE     源已不存在（原件被删除，库内副本是唯一留存）
      NO_SOURCE_INFO  简写形态 / 缺 source_path / hash 缺失或畸形 ⇒ 无法判定，如实说无法判定
      MISSING         副本不在库里（= validate 的 `salvaged_code_missing`）
      `COPY_OK` 与上述主状态正交：副本在库的条目数（= total - MISSING），汇总里单列。

    路径口径：绝对路径直接用；相对路径相对库根解析（SCHEMA §8.4）。
    边界：只与卡片里**显式写的** `source_path` 比较，不猜测源在哪里；`source_sha256` 缺失或畸形时
    不比对（避免编造"源变了"的结论）。sha256 流式分块计算，不把大文件读进内存。
    """
    root = Path(args.root)
    lib = load_library(root)
    entries, summary = collect_salvage_report(lib)
    payload = {
        "ok": True,
        "read_only": True,
        "note": "只读：不修改任何文件；只与卡片里显式写的 source_path 比较，不猜测源的位置。",
        "root": str(root),
        "path_base": "绝对路径直接用；相对路径相对库根解析（SCHEMA §8.4）",
        "copy_ok_note": summary["copy_ok_note"],
        "counts": summary,
        "entries": entries,
    }
    if args.json:
        print(dumps(payload), end="")
        return 0

    print("salvage --verify：卡片声称抢救的代码现在还在不在、还是不是当初那份")
    print("  （只读：不修改任何文件；只与卡片里显式写的 source_path 比较，不猜测源在哪）")
    print("  路径口径：绝对路径直接用；相对路径相对库根 %s 解析" % root)
    print("")
    if not entries:
        print("  （全库没有任何 salvaged_code 条目。）")
        return 0
    width = max(len(entry["node_id"]) for entry in entries)
    for entry in entries:
        print("  %-*s  %-14s  %s" % (width, entry["node_id"], entry["state"], entry["path"] or "(无 path)"))
        print("      %s" % entry["detail"])
        if entry.get("source_path"):
            print("      source_path：%s（%s）"
                  % (entry["source_path"], "仍存在" if entry["source_exists"] else "已不存在"))
        if entry.get("copy_bytes") is not None:
            print("      副本：%s 字节%s"
                  % (entry["copy_bytes"],
                     ("，副本 sha256=%s…" % entry["copy_sha256"][:16]) if entry.get("copy_sha256") else ""))
    print("")
    print("  汇总（条目 %d）：" % summary["total"])
    print("    COPY_OK（副本在库，含下列四种源状态）        %d" % summary["copy_ok"])
    for state in SALVAGE_STATES:
        print("    %-40s %d" % (state, summary["states"][state]))
    print("  说明：SOURCE_MATCH 只证明「当前源文件与复制时刻的记录一致」，不证明副本本身未被改动（副本 hash 未记录）。")
    print("  本命令只读：没有修改、移动或删除任何文件。")
    return 0


def cmd_stats(args):
    root = Path(args.root)
    lib = load_library(root)
    graph = build_graph(lib)
    stats = compute_stats(lib, graph)
    errors, warnings = validate_library(lib, graph)
    payload = dict(stats)
    payload.update({
        "ok": True,
        "root": str(root),
        "errors": len(errors),
        "warnings": len(warnings),
        "broken_edges": graph["broken_edges"],
        "parse_errors": lib.parse_errors,
    })
    if args.json:
        print(dumps(payload), end="")
        return 0
    print("知识库统计（契约 %s）" % SCHEMA_VERSION)
    print("  根目录：%s" % root)
    print("  节点 %d ｜ 边 %d ｜ 反向索引 %d ｜ 孤立节点 %d"
          % (stats["nodes"], stats["edges"], stats["backlinks"], stats["isolated"]["count"]))
    print("  按 type：%s" % ("，".join("%s %d" % kv for kv in stats["by_type"].items()) or "（无）"))
    print("  按 status：%s" % ("，".join("%s %d" % kv for kv in stats["by_status"].items()) or "（无）"))
    print("  按 confidence：%s" % ("，".join("%s %d" % kv for kv in stats["by_confidence"].items()) or "（无）"))
    print("  边类型分布：%s" % ("，".join("%s %d" % kv for kv in stats["edges_by_type"].items()) or "（无）"))
    print("  unread（只是扫描事实层）：%d ｜ 清理候选：%d（其中写了 reason 的 %d）"
          % (stats["unread"], stats["cleanup_candidates"], stats["cleanup_candidates_with_reason"]))
    proj_readiness = stats["readiness"]["projects"]
    print("  项目删除就绪度（主口径，含缺省语义）：%s ｜ 未标注 %d（已计入 not-ready）"
          % ("，".join("%s %d" % (key, proj_readiness["effective"][key]) for key in DELETION_READINESS),
             proj_readiness["unmarked"]))
    levels = stats["readiness"]["read_levels"]
    print("  提取深度分布（extraction.read_level）：%s ｜ 未标注 %d"
          % ("，".join("%s %d" % (level, levels[level]) for level in READ_LEVELS), levels["未标注"]))
    print("  索引文件 %d 个 ｜ 跳过的目录 %d 个 ｜ 非节点的库根说明文件 %d 个 ｜ 节点文件体量 %d 字节"
          % (stats["files_scanned"], len(stats["skipped_dirs"]), len(stats["reserved_root_md"]), stats["node_file_bytes"]))
    print("  硬错误 %d ｜ 警告 %d ｜ 断开边 %d ｜ 解析错误 %d"
          % (len(errors), len(warnings), stats["broken_edges"], stats["parse_errors"]))
    if stats["hubs"]:
        print("  关系最多的节点：%s" % "，".join("%s(%d)" % (h["id"], h["degree"]) for h in stats["hubs"][:5]))
    if stats["isolated"]["count"]:
        print("  孤立节点：%s" % "，".join(stats["isolated"]["ids"][:10]))
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser():
    parser = argparse.ArgumentParser(
        prog="kb.py",
        description="D:\\知识库 的唯一投影与校验引擎（契约 v1，零第三方依赖）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "例：\n"
            "  python tools\\kb.py build\n"
            "  python tools\\kb.py validate --json\n"
            "  python tools\\kb.py search --query \"地图导入\" --json\n"
            "  python tools\\kb.py show --id proj-demo-asset-extract\n"
            "  python tools\\kb.py trace --id exp-ws-t58-self-injury --depth 3\n"
            "  python tools\\kb.py readiness\n"
            "  python tools\\kb.py salvage --verify\n"
            "  python tools\\kb.py cleanup\n"
            "\n"
            "写盘：build 只写 index.json / graph.json / INDEX.md（可重建投影，手改无效）；\n"
            "new 只从 _templates/ 新建卡片，绝不覆盖既有文件。\n"
            "只读：readiness / salvage / cleanup 仅汇总卡片里的内容，**永不执行删除或修改**（用户逐条批了才由人动手）。"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--root", default=str(DEFAULT_ROOT), help="库根目录（默认 %s）" % DEFAULT_ROOT)
        p.add_argument("--json", action="store_true", help="输出机器可读 JSON 到 stdout")

    p_build = sub.add_parser("build", help="生成 index.json / graph.json / INDEX.md")
    add_common(p_build)
    p_build.set_defaults(func=cmd_build)

    p_validate = sub.add_parser("validate", help="硬校验；有硬错误则退出码 1")
    add_common(p_validate)
    p_validate.set_defaults(func=cmd_validate)

    p_search = sub.add_parser("search", help="按关键词检索节点")
    add_common(p_search)
    p_search.add_argument("--query", required=True, help="关键词（大小写不敏感的子串匹配）")
    p_search.add_argument("--type", default=None, help="只搜某个 type（project/knowledge/...）")
    p_search.add_argument("--tag", default=None, help="只搜带某个 tag 的节点")
    p_search.add_argument("--limit", type=int, default=20, help="最多返回多少条（默认 20）")
    p_search.set_defaults(func=cmd_search)

    p_show = sub.add_parser("show", help="看一个节点：字段 + 正文 + 出边 + 反向边")
    add_common(p_show)
    p_show.add_argument("--id", required=True, help="节点 id")
    p_show.set_defaults(func=cmd_show)

    p_trace = sub.add_parser(
        "trace",
        help="沿因果/取代链双向追（hops 按 (from,to,type) 去重；direction 相对查询根节点）",
        description=("沿 caused_by / led_to / superseded_by 及其反向，从 --id 指定的根节点双向走。\n"
                     "hops 是「边的事实」：每条 (from,to,type) 只出现一次，from→to 是边自身的声明方向。\n"
                     "direction 的基准是查询根节点：forward = 边由浅指向深（背离根）；backward = 由深指向浅（指向根）；\n"
                     "lateral = 两端同深度（此时根无法定义方向，如实标注）。\n"
                     "nodes[].via.traversal = out（沿该节点声明的边走到它）/ in（逆着指向它的边，即 backlink）。"),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(p_trace)
    p_trace.add_argument("--id", required=True, help="起点节点 id（也就是 direction 的基准节点）")
    p_trace.add_argument("--depth", type=int, default=3, help="最大跳数（默认 3）")
    p_trace.set_defaults(func=cmd_trace)

    p_neighbors = sub.add_parser("neighbors", help="看邻居（出边 + 反向边）")
    add_common(p_neighbors)
    p_neighbors.add_argument("--id", required=True, help="节点 id")
    p_neighbors.add_argument("--type", default=None, help="只保留某种边类型（原类型或反向类型均可）")
    p_neighbors.set_defaults(func=cmd_neighbors)

    p_new = sub.add_parser("new", help="从 _templates/ 新建节点脚手架（不覆盖既有文件）")
    add_common(p_new)
    p_new.add_argument("--type", required=True, help="节点 type（决定放哪个目录、用哪个模板）")
    p_new.add_argument("--id", default=None, help="节点 id；省略时按 title 自动生成 slug")
    p_new.add_argument("--title", required=True, help="人读标题")
    p_new.set_defaults(func=cmd_new)

    p_stats = sub.add_parser("stats", help="全库统计")
    add_common(p_stats)
    p_stats.set_defaults(func=cmd_stats)

    p_cleanup = sub.add_parser("cleanup", help="列出 cleanup_candidate 节点（仅汇总建议，不执行删除）")
    add_common(p_cleanup)
    p_cleanup.set_defaults(func=cmd_cleanup)

    p_readiness = sub.add_parser("readiness",
                                 help="按目录列出 deletion_readiness 分布（批删除主视图；仅汇总，不执行删除）")
    add_common(p_readiness)
    p_readiness.set_defaults(func=cmd_readiness)

    p_salvage = sub.add_parser("salvage",
                               help="核查 salvaged_code：副本在不在、源还在不在、还是不是当初那份（只读）")
    add_common(p_salvage)
    p_salvage.add_argument("--verify", action="store_true",
                           help="逐条核查并给五态判定（本命令当前唯一模式）；只读，不修改任何文件")
    p_salvage.set_defaults(func=cmd_salvage)

    return parser


def main(argv=None):
    _configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KbError as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 1
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())