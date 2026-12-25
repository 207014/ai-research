#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tools/tests/test_kb.py — kb.py 的单元测试（契约 v1 + v1.1）。

零第三方依赖：纯标准库 unittest。所有用例都在临时目录里造库，
不读也不写真实工作区数据（唯一例外：`test_no_third_party_imports` 读 tools/kb.py 源码）。

跑法：
    python <库根>\\tools\\tests\\test_kb.py -v
    python -m unittest discover -s <库根>\\tools\\tests   （或 pytest 直接收集）
"""

import ast
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))

import kb  # noqa: E402  （被测模块）


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #


def node_md(nid, type_, *, title="标题", status="active", created="2026-01-02", updated="2026-01-03",
            summary="一句话摘要，能独立读懂。", extra="", body="## 是什么\n\n正文。\n", omit=()):
    """手工拼一份节点 Markdown（不依赖 kb.py 的写入逻辑，避免自我验证）。"""
    fields = [("id", nid), ("title", title), ("type", type_), ("status", status),
              ("created", created), ("updated", updated), ("summary", summary)]
    lines = ["---"]
    for key, value in fields:
        if key in omit:
            continue
        lines.append("%s: %s" % (key, value))
    if extra:
        lines.append(extra.strip("\n"))
    lines.append("---")
    lines.append("")
    lines.append(body)
    return "\n".join(lines) + "\n"


class KbTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="kb-test-")
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return path

    def load(self):
        return kb.load_library(self.root)

    def issues(self):
        lib = self.load()
        return kb.validate_library(lib, kb.build_graph(lib))

    def codes(self):
        errors, _warnings = self.issues()
        return sorted(item["code"] for item in errors)

    def warn_codes(self):
        _errors, warnings = self.issues()
        return sorted(item["code"] for item in warnings)

    def run_cli(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                code = kb.main(list(args))
            except SystemExit as exc:  # argparse --help / 用法错误
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 2)
        return code, buf.getvalue()

    def run_json(self, *args):
        code, out = self.run_cli(*(list(args) + ["--json"]))
        return code, json.loads(out)

    def tree(self):
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*"))


# --------------------------------------------------------------------------- #
# 1. YAML 子集解析
# --------------------------------------------------------------------------- #


class TestParser(KbTestBase):
    def test_scalars_inline_list_and_quoted_colon(self):
        self.write("knowledge/k1.md", node_md(
            "know-k1", "knowledge", title='"tmx: 坐标转换"',
            summary="Tiled 的 tile 以左上角为原点；Godot 的 TileMap 以格子为单位。",
            extra="""
tags: [godot, 地图, 逆向]
aliases:
  - 地图导入
  - tilemap
evidence_probe: "见 x.md:12 # 注释不该被吃掉"
"""))
        lib = self.load()
        self.assertEqual([], lib.parse_errors)
        fm = lib.by_id["know-k1"].fm
        self.assertEqual("tmx: 坐标转换", fm["title"])
        self.assertEqual(["godot", "地图", "逆向"], fm["tags"])
        self.assertEqual(["地图导入", "tilemap"], fm["aliases"])
        self.assertEqual("见 x.md:12 # 注释不该被吃掉", fm["evidence_probe"])
        self.assertIsInstance(fm["created"], str)  # 日期必须保持字符串
        self.assertEqual("2026-01-02", fm["created"])

    def test_object_list_nested_object_and_flow_map(self):
        self.write("projects/p1.md", node_md(
            "proj-p1", "project", extra="""
source_paths:
  - C:/some/repo
  - C:/some/other
code_index: {repo, project_id, indexed_at}
extraction:
  read_level: full
  files_read: 12
  notes: 读过关键实现与文档
relations:
  - type: caused_by
    target: exp-e1
    evidence: "T58 事故后新增了护栏，见 docs/T65.md"
  - type: depends_on
    target: know-k1
    inferred: true
    note: "读起来像依赖，但尚未复核原文"
confidence: low
"""))
        self.write("experience/e1.md", node_md("exp-e1", "experience", summary="事故卡。"))
        self.write("knowledge/k1.md", node_md("know-k1", "knowledge", summary="知识卡。"))
        lib = self.load()
        self.assertEqual([], lib.parse_errors)
        fm = lib.by_id["proj-p1"].fm
        self.assertEqual(["C:/some/repo", "C:/some/other"], fm["source_paths"])
        self.assertEqual({"repo": None, "project_id": None, "indexed_at": None}, fm["code_index"])
        self.assertEqual(12, fm["extraction"]["files_read"])
        self.assertEqual("full", fm["extraction"]["read_level"])
        self.assertEqual("caused_by", fm["relations"][0]["type"])
        self.assertEqual("exp-e1", fm["relations"][0]["target"])
        self.assertIs(True, fm["relations"][1]["inferred"])
        self.assertEqual([], self.codes())

    def test_block_scalar(self):
        self.write("projects/p1.md", node_md(
            "proj-p1", "project",
            extra="""
cleanup_reason: |
  第一行原因
  第二行原因
"""))
        fm = self.load().by_id["proj-p1"].fm
        self.assertIn("第一行原因", fm["cleanup_reason"])
        self.assertIn("第二行原因", fm["cleanup_reason"])

    def test_missing_frontmatter_is_parse_error_with_line(self):
        self.write("projects/x.md", "# 这不是节点\n\n没有 frontmatter。\n")
        lib = self.load()
        self.assertEqual(1, len(lib.parse_errors))
        self.assertEqual("parse_error", lib.parse_errors[0]["code"])
        self.assertEqual("projects/x.md", lib.parse_errors[0]["path"])
        self.assertEqual(1, lib.parse_errors[0]["line"])
        self.assertIn("parse_error", self.codes())

    def test_unclosed_frontmatter(self):
        self.write("projects/x.md", "---\nid: proj-x\ntitle: 标题\n\n## 正文\n")
        lib = self.load()
        self.assertEqual(1, len(lib.parse_errors))
        self.assertIn("没有闭合行", lib.parse_errors[0]["message"])

    def test_parse_error_reports_line_number(self):
        self.write("projects/x.md", "---\nid: proj-x\n   title: 缩进错了\ntype: project\n---\n")
        lib = self.load()
        self.assertEqual(1, len(lib.parse_errors))
        self.assertEqual(3, lib.parse_errors[0]["line"])

    def test_bom_and_crlf_are_warnings_not_errors(self):
        path = self.root / "projects" / "p1.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8-sig", newline="\r\n") as fh:
            fh.write(node_md("proj-p1", "project"))
        self.assertIn("file_has_bom", self.warn_codes())
        self.assertIn("file_has_crlf", self.warn_codes())


# --------------------------------------------------------------------------- #
# 2. 校验：v1 的 13 条
# --------------------------------------------------------------------------- #


class TestValidateV1(KbTestBase):
    def test_healthy_library_passes(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
deletion_readiness: keep
"""))
        self.write("experience/e1.md", node_md("exp-e1", "experience", extra="""
relations:
  - type: caused_by
    target: proj-p1
    evidence: "见 projects/p1.md 的坑小节"
"""))
        code, _out = self.run_cli("validate", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertEqual([], self.codes())

    def test_missing_required_fields(self):
        self.write("projects/p1.md", "---\nid: proj-p1\ntype: project\n---\n\n正文\n")
        codes = self.codes()
        # 只给了 id 与 type：缺 title/status/created/updated/summary 共 5 个
        self.assertEqual(5, codes.count("missing_field"))
        self.assertIn("missing_field", codes)

    def test_bad_id_and_duplicate_id(self):
        self.write("projects/p1.md", node_md("proj-Bad_ID", "project"))
        self.assertIn("bad_id", self.codes())

        self.write("projects/p1.md", node_md("proj-dup", "project"))
        self.write("projects/p2.md", node_md("proj-dup", "project"))
        codes = self.codes()
        self.assertEqual(2, codes.count("duplicate_id"))

    def test_id_slug_too_long(self):
        long_id = "proj-" + "a" * 65
        self.write("projects/p1.md", node_md(long_id, "project"))
        self.assertIn("bad_id", self.codes())

    def test_type_dir_mismatch(self):
        self.write("projects/p1.md", node_md("proj-p1", "knowledge"))
        self.assertIn("type_dir_mismatch", self.codes())

    def test_file_outside_node_dirs_is_error(self):
        self.write("misc/x.md", node_md("know-x", "knowledge"))
        self.assertIn("type_dir_mismatch", self.codes())

    def test_status_enum_and_raw_only_in_inbox(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", status="乱七八糟"))
        self.assertIn("bad_status", self.codes())

        self.write("projects/p1.md", node_md("proj-p1", "project", status="raw"))
        self.assertIn("raw_outside_inbox", self.codes())

        self.write("projects/p1.md", node_md("proj-p1", "project"))
        self.write("inbox/i1.md", node_md("inb-i1", "inbox", status="raw"))
        self.assertNotIn("raw_outside_inbox", self.codes())

    def test_bad_date(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", created="2026-13-45"))
        self.assertIn("bad_date", self.codes())

    def test_bad_edge_type(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
relations:
  - type: because_of
    target: proj-p1
    evidence: "x"
"""))
        self.assertIn("bad_edge_type", self.codes())

    def test_broken_edge(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
relations:
  - type: led_to
    target: ach-not-here
    evidence: "产物被工程加载"
"""))
        errors, _w = self.issues()
        self.assertIn("broken_edge", [e["code"] for e in errors])
        broken = kb.broken_edges_from_errors(errors)
        self.assertEqual(1, len(broken))
        self.assertEqual("proj-p1", broken[0]["source"])
        self.assertEqual("ach-not-here", broken[0]["target"])
        graph = kb.build_graph(self.load())
        self.assertEqual(1, len(graph["broken_edges"]))

    def test_edge_without_evidence(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
relations:
  - type: led_to
    target: proj-p1
    evidence: null
"""))
        self.assertIn("edge_without_evidence", self.codes())

    def test_inferred_edge_requires_note_and_low_confidence(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
relations:
  - type: depends_on
    target: know-k1
    inferred: true
"""))
        self.write("knowledge/k1.md", node_md("know-k1", "knowledge"))
        codes = self.codes()
        self.assertIn("edge_inferred_without_note", codes)
        self.assertIn("inferred_edge_confidence_not_low", codes)

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
confidence: low
relations:
  - type: depends_on
    target: know-k1
    inferred: true
    note: "读起来像依赖，但尚未复核原文"
"""))
        self.assertEqual([], self.codes())

    def test_self_edge(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
relations:
  - type: part_of
    target: proj-p1
    evidence: "自指"
"""))
        self.assertIn("self_edge", self.codes())

    def test_relations_not_a_list(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="relations: 不是列表"))
        self.assertIn("bad_relations", self.codes())

    def test_skip_dirs_are_not_indexed(self):
        for rel in ("_templates/project.md", "_audit/x.md", "assets/y.md", "tools/z.md", "code/README.md"):
            self.write(rel, "# 无 frontmatter，也不该被索引\n")
        lib = self.load()
        self.assertEqual([], lib.parse_errors)
        self.assertEqual([], lib.docs)
        for name in ("_templates", "_audit", "assets", "tools", "code"):
            self.assertIn(name, lib.skipped_dirs)
        self.assertEqual([], self.codes())

    def test_reserved_root_md_not_a_node(self):
        self.write("AGENTS.md", "# 入口，不是节点\n")
        self.write("README.md", "# 说明，不是节点\n")
        lib = self.load()
        self.assertEqual([], lib.parse_errors)
        self.assertIn("AGENTS.md", lib.reserved_root_md)
        self.assertIn("README.md", lib.reserved_root_md)
        self.assertEqual([], self.codes())


# --------------------------------------------------------------------------- #
# 3. 校验：v1.1（自足性 / 代码抢救）
# --------------------------------------------------------------------------- #


class TestValidateV11(KbTestBase):
    def test_deletion_readiness_enum(self):
        for level in ("ready", "partial", "not-ready", "keep"):
            extra = "deletion_readiness: %s\n" % level
            if level in ("partial", "not-ready"):
                extra += 'what_would_be_lost: "删了会失去 3 个验收读数与口径表"\n'
            if level == "partial":
                extra += "extraction:\n  read_level: partial\n"
            if level == "ready":
                extra += "extraction:\n  read_level: full\n"
            self.write("projects/p1.md", node_md("proj-p1", "project", extra=extra))
            self.assertEqual([], self.codes(), "合法值 %s 不该报错" % level)

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="deletion_readiness: 可以删"))
        self.assertIn("bad_deletion_readiness", self.codes())

    def test_extraction_read_level_enum_and_type(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: read-everything
"""))
        self.assertIn("bad_extraction", self.codes())

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="extraction: 已读"))
        self.assertIn("bad_extraction", self.codes())

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: scan-only
  files_read: 100
  notes: 只扫了目录与 mtime
deletion_readiness: not-ready
what_would_be_lost: "全部实现与读数都还在原项目里，没有落进正文"
"""))
        self.assertEqual([], self.codes())

    def test_readiness_exceeds_read_level(self):
        base = """
extraction:
  read_level: scan-only
deletion_readiness: ready
"""
        self.write("projects/p1.md", node_md("proj-p1", "project", extra=base))
        self.assertIn("readiness_exceeds_read_level", self.codes())

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: partial
deletion_readiness: ready
"""))
        self.assertIn("readiness_exceeds_read_level", self.codes())

        # full 可以判 ready；scan-only 配 not-ready / keep 也合法
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: full
deletion_readiness: ready
"""))
        self.assertEqual([], self.codes())

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: scan-only
deletion_readiness: keep
"""))
        self.assertEqual([], self.codes())

    def test_salvaged_code_must_exist(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
salvaged_code:
  - code/proj-p1/_build_map.py
"""))
        errors, _w = self.issues()
        self.assertIn("salvaged_code_missing", [e["code"] for e in errors])

        self.write("code/proj-p1/_build_map.py", "print('real source')\n")
        self.assertEqual([], self.codes())

        # 绝对路径也允许
        absolute = self.write("elsewhere/keep.py", "x = 1\n")
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
salvaged_code:
  - %s
""" % absolute.as_posix()))
        self.assertEqual([], self.codes())

    def test_salvaged_code_type_errors(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="salvaged_code: code/proj-p1/x.py"))
        self.assertIn("bad_salvaged_code", self.codes())

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
salvaged_code:
  - 123
"""))
        self.assertIn("bad_salvaged_code", self.codes())

    def test_salvaged_code_outside_code_dir_warns(self):
        self.write("assets/thing.py", "x = 1\n")
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
salvaged_code:
  - assets/thing.py
"""))
        self.assertEqual([], self.codes())
        self.assertIn("salvaged_code_outside_code_dir", self.warn_codes())

    def test_ready_on_high_risk_path_is_blocking_error(self):
        for form in ("C:/data/unique-corpus", "C:\\data\\unique-corpus"):
            self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
deletion_readiness: ready
extraction:
  read_level: full
source_paths:
  - %s
""" % form))
            self.assertIn("ready_on_high_risk_path", self.codes(), form)

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
deletion_readiness: keep
extraction:
  read_level: scan-only
source_paths:
  - C:/data/unique-corpus
"""))
        self.assertEqual([], self.codes())

    def test_what_would_be_lost_vague_and_missing(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
deletion_readiness: not-ready
what_would_be_lost: 一些资料
"""))
        warns = self.warn_codes()
        self.assertIn("what_would_be_lost_too_vague", warns)

        self.write("projects/p1.md", node_md("proj-p1", "project", extra="deletion_readiness: partial"))
        self.assertIn("missing_what_would_be_lost", self.warn_codes())

    def test_ready_but_unread_warns(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
deletion_readiness: ready
extraction:
  read_level: full
unread: true
"""))
        self.assertIn("ready_but_unread", self.warn_codes())

    def test_project_missing_readiness_and_loss_warn_but_are_not_errors(self):
        """缺陷锁：project 卡缺 deletion_readiness / what_would_be_lost 必须显式警告，代价不能无声。"""
        self.write("projects/p1.md", node_md("proj-p1", "project"))
        warns = self.warn_codes()
        self.assertIn("project_missing_deletion_readiness", warns)
        self.assertIn("project_missing_what_would_be_lost", warns)
        self.assertEqual([], self.codes())        # 只警告，不阻断

        # 非 project 卡缺这两个字段不该触发 project 级警告（§9.1.1 只对 project 卡要权威声明）
        self.write("knowledge/k1.md", node_md("know-k1", "knowledge"))
        _errors, warnings = self.issues()
        by_path = {}
        for item in warnings:
            by_path.setdefault(item["path"], []).append(item["code"])
        self.assertIn("project_missing_deletion_readiness", by_path["projects/p1.md"])
        self.assertIn("project_missing_what_would_be_lost", by_path["projects/p1.md"])
        self.assertNotIn("project_missing_deletion_readiness", by_path.get("knowledge/k1.md", []))
        self.assertNotIn("project_missing_what_would_be_lost", by_path.get("knowledge/k1.md", []))

    def test_project_missing_loss_is_not_double_reported(self):
        """project + not-ready 缺 loss：只报 missing_what_would_be_lost 一条，不重复。"""
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="deletion_readiness: not-ready"))
        warns = self.warn_codes()
        self.assertIn("missing_what_would_be_lost", warns)
        self.assertNotIn("project_missing_what_would_be_lost", warns)
        self.assertNotIn("project_missing_deletion_readiness", warns)

    def test_new_fields_are_known_not_unknown(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: full
deletion_readiness: ready
what_would_be_lost: 无，方法已落进正文的代码块
salvaged_code:
  - code/proj-p1/a.py
"""))
        self.write("code/proj-p1/a.py", "x = 1\n")
        self.assertNotIn("unknown_field", self.warn_codes())

    def test_code_dir_md_not_indexed(self):
        self.write("code/anything/README.md", "# 源码自带 README，无 frontmatter\n")
        self.assertEqual([], self.load().parse_errors)
        self.assertEqual([], self.codes())

    def test_not_applicable_allows_every_readiness(self):
        for level in ("ready", "partial", "not-ready", "keep"):
            self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: not-applicable
  files_read: 0
  notes: 纯二进制缓存，无自产内容可提取
deletion_readiness: %s
what_would_be_lost: "无知识损失；重建成本只是重新下载的时间"
cleanup_reason: "可再生产物：客户端访问对应内容时自动重新下载，故可重建"
""" % level, body="## 是什么\n\n纯缓存。重建方式：客户端重新下载。\n"))
            self.assertEqual([], self.codes(), "not-applicable + %s 应合法" % level)

    def test_not_applicable_three_gates(self):
        # 闸2 / 闸3：缺 cleanup_reason 与 what_would_be_lost 都是硬错误
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: not-applicable
deletion_readiness: ready
""", body="## 是什么\n\n纯缓存。重建方式：重新下载。\n"))
        codes = self.codes()
        self.assertIn("not_applicable_missing_reason", codes)
        self.assertIn("not_applicable_missing_loss", codes)

        # 闸1：正文找不到重建字样 → 只给警告，不阻断
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: not-applicable
deletion_readiness: ready
what_would_be_lost: "无知识损失；重建成本只是重新下载的时间"
cleanup_reason: "可再生产物，故可重建"
""", body="## 事实层\n\n2231 个文件，96.58 GB。\n"))
        self.assertEqual([], self.codes())
        self.assertIn("not_applicable_without_rebuild_note", self.warn_codes())

        # 正文写明重建方式后警告消失
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: not-applicable
deletion_readiness: ready
what_would_be_lost: "无知识损失；重建成本只是重新下载的时间"
cleanup_reason: "可再生产物，故可重建"
""", body="## 处置建议\n\n删除后客户端会自动重新下载（这就是重建方式）。\n"))
        self.assertNotIn("not_applicable_without_rebuild_note", self.warn_codes())
        self.assertEqual([], self.codes())

    def test_not_applicable_does_not_weaken_the_scan_only_gate(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: scan-only
deletion_readiness: ready
"""))
        self.assertIn("readiness_exceeds_read_level", self.codes())

    def test_salvaged_code_object_form_and_absent_source_is_fine(self):
        self.write("code/proj-p1/_build_map.py", "print('real')\n")
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
salvaged_code:
  - path: code/proj-p1/_build_map.py
    source_path: C:/work/project-a/_build_map.py
    source_sha256: 09f9CDBF0ca625c8944163f69b2967502eda94ff00719b0628f57e2b514fdc15
    copied_at: 2026-11-01
"""))
        # 大写 hex 也接受；source_path 指向的原件即使已被删除也不能报错（那是本库要承接的场景）
        self.assertEqual([], self.codes())
        # 这张卡没写 deletion_readiness / what_would_be_lost，会命中 project 级的两条警告（缺陷 2），
        # 但那与 salvaged_code 无关：这里只看"没有与 salvaged_code 相关的警告"
        unrelated = [code for code in self.warn_codes()
                     if code not in ("project_missing_deletion_readiness", "project_missing_what_would_be_lost",
                                     "project_missing_facets")]
        self.assertEqual([], unrelated)

    def test_salvaged_code_object_manifest_errors(self):
        self.write("code/proj-p1/a.py", "x = 1\n")

        def set_card(extra):
            self.write("projects/p1.md", node_md("proj-p1", "project", extra=extra))

        set_card("""
salvaged_code:
  - path: code/proj-p1/a.py
    source_sha256: abcd
""")
        self.assertIn("bad_salvage_manifest", self.codes())

        set_card("""
salvaged_code:
  - path: code/proj-p1/a.py
    copied_at: 2026-13-99
""")
        self.assertIn("bad_salvage_manifest", self.codes())

        set_card("""
salvaged_code:
  - path: code/proj-p1/a.py
    source_path: ""
""")
        self.assertIn("bad_salvage_manifest", self.codes())

        set_card("""
salvaged_code:
  - source_path: C:/some/where.py
    copied_at: 2026-11-01
""")
        codes = self.codes()
        self.assertIn("bad_salvage_manifest", codes)
        self.assertNotIn("salvaged_code_missing", codes)   # 缺 path 不该再报存在性

    def test_salvaged_code_shorthand_needs_no_manifest(self):
        self.write("code/proj-p1/a.py", "x = 1\n")
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
salvaged_code:
  - code/proj-p1/a.py
"""))
        self.assertEqual([], self.codes())
        # 简写形态不产生任何 salvaged_code 相关警告（project 缺 readiness 的两条警告与此无关，排除）
        unrelated = [code for code in self.warn_codes()
                     if code not in ("project_missing_deletion_readiness", "project_missing_what_would_be_lost",
                                     "project_missing_facets")]
        self.assertEqual([], unrelated)

    def test_salvaged_code_mixed_forms_and_error_names_the_path(self):
        self.write("code/proj-p1/a.py", "x = 1\n")
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
salvaged_code:
  - code/proj-p1/a.py
  - path: code/proj-p1/missing.py
    source_sha256: %s
    copied_at: 2026-11-01
""" % ("a" * 64)))
        errors, _warnings = self.issues()
        self.assertEqual(["salvaged_code_missing"], [e["code"] for e in errors])
        message = errors[0]["message"]
        self.assertIn("code/proj-p1/missing.py", message)   # 报错带 path
        self.assertNotIn("a" * 64, message)                 # 而不是把整个对象打出来


# --------------------------------------------------------------------------- #
# 4. build 投影
# --------------------------------------------------------------------------- #


class TestBuild(KbTestBase):
    def _sample_lib(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
deletion_readiness: keep
"""))
        self.write("experience/e1.md", node_md("exp-e1", "experience", extra="""
relations:
  - type: caused_by
    target: proj-p1
    evidence: "见 projects/p1.md 的坑小节"
"""))
        self.write("achievements/a1.md", node_md("ach-a1", "achievement", extra="""
relations:
  - type: reused_in
    target: proj-p1
    evidence: "脚本被 projects/p1.md 复算"
"""))
        self.write("knowledge/k1.md", node_md("know-k1", "knowledge", summary="孤立节点。"))

    def test_build_writes_three_projections_with_counts(self):
        self._sample_lib()
        code, out = self.run_cli("build", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertIn("节点：4", out)
        self.assertIn("边：2", out)
        self.assertIn("反向索引：2", out)
        for name in ("index.json", "graph.json", "INDEX.md"):
            self.assertTrue((self.root / name).is_file(), name)

    def test_projection_files_utf8_no_bom_lf(self):
        self._sample_lib()
        self.run_cli("build", "--root", str(self.root))
        for name in ("index.json", "graph.json", "INDEX.md"):
            raw = (self.root / name).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), name)
            self.assertNotIn(b"\r\n", raw, name)
            raw.decode("utf-8")  # 必须是合法 UTF-8

    def test_graph_has_out_edges_and_backlinks(self):
        self._sample_lib()
        self.run_cli("build", "--root", str(self.root))
        graph = json.loads((self.root / "graph.json").read_text(encoding="utf-8"))
        self.assertIn("out_edges", graph)
        self.assertIn("backlinks", graph)
        n_out = sum(len(v) for v in graph["out_edges"].values())
        n_back = sum(len(v) for v in graph["backlinks"].values())
        self.assertEqual(n_out, n_back)
        back = graph["backlinks"]["proj-p1"]
        self.assertEqual(sorted(["exp-e1", "ach-a1"]), sorted(b["source"] for b in back))
        by_source = {b["source"]: b for b in back}
        self.assertEqual("caused_by", by_source["exp-e1"]["type"])
        self.assertEqual("caused_by", by_source["exp-e1"]["forward_type"])   # 显式别名，防消费方读反
        self.assertEqual("led_to", by_source["exp-e1"]["reverse_type"])
        for node_id, edges in graph["out_edges"].items():
            for edge in edges:
                self.assertTrue(any(b["source"] == node_id and b["type"] == edge["type"]
                                    for b in graph["backlinks"][edge["target"]]))

    def test_index_json_node_records_include_v11_fields(self):
        self._sample_lib()
        self.run_cli("build", "--root", str(self.root))
        index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        records = {record["id"]: record for record in index["nodes"]}
        self.assertEqual("keep", records["proj-p1"]["deletion_readiness"])
        self.assertEqual("not-ready", records["know-k1"]["effective_deletion_readiness"])
        self.assertEqual("v1.1", index["schema_version"])

    def test_index_md_shows_readiness_tags(self):
        self._sample_lib()
        self.run_cli("build", "--root", str(self.root))
        text = (self.root / "INDEX.md").read_text(encoding="utf-8")
        self.assertIn("[keep]", text)
        self.assertIn("[未标 deletion_readiness]", text)
        self.assertIn("删除就绪度", text)
        self.assertIn("孤立节点", text)

    def test_rebuild_is_idempotent(self):
        self._sample_lib()
        self.run_cli("build", "--root", str(self.root))
        first = json.loads((self.root / "graph.json").read_text(encoding="utf-8"))["stats"]
        for name in ("index.json", "graph.json", "INDEX.md"):
            os.remove(self.root / name)
        self.run_cli("build", "--root", str(self.root))
        second = json.loads((self.root / "graph.json").read_text(encoding="utf-8"))["stats"]
        for key in ("nodes", "edges", "backlinks", "isolated", "by_type", "by_status"):
            self.assertEqual(first[key], second[key], key)


# --------------------------------------------------------------------------- #
# 5. 命令：search / show / trace / neighbors / stats / new
# --------------------------------------------------------------------------- #


class TestCommands(KbTestBase):
    def _graph_lib(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", title="PokéMMO 地图提取", extra="""
tags: [godot, 地图]
deletion_readiness: partial
extraction:
  read_level: partial
what_would_be_lost: "还有 8 个验收读数只在原项目 reports/ 下"
relations:
  - type: caused_by
    target: exp-e1
    evidence: "见 experience/e1.md 的坑小节"
"""))
        self.write("experience/e1.md", node_md("exp-e1", "experience", title="T58 自伤事故", extra="""
relations:
  - type: led_to
    target: dec-d1
    evidence: "事故促成了护栏决策，见 decisions/d1.md"
"""))
        self.write("decisions/d1.md", node_md("dec-d1", "decision", title="新增机械护栏"))
        self.write("knowledge/k1.md", node_md("know-k1", "knowledge", title="tmx 坐标转换", summary="grid = floor(pixel / tile_size)。"))

    def test_search_by_query_type_tag_limit(self):
        self._graph_lib()
        code, payload = self.run_json("search", "--root", str(self.root), "--query", "地图")
        self.assertEqual(0, code)
        self.assertGreaterEqual(payload["count"], 1)
        self.assertEqual("proj-p1", payload["results"][0]["id"])
        self.assertEqual("partial", payload["results"][0]["deletion_readiness"])

        _c, payload = self.run_json("search", "--root", str(self.root), "--query", "proj-p1")
        self.assertEqual("proj-p1", payload["results"][0]["id"])

        _c, payload = self.run_json("search", "--root", str(self.root), "--query", "o", "--type", "knowledge")
        self.assertTrue(all(item["type"] == "knowledge" for item in payload["results"]))

        _c, payload = self.run_json("search", "--root", str(self.root), "--query", "o", "--tag", "地图")
        self.assertEqual(["proj-p1"], [item["id"] for item in payload["results"]])

        _c, payload = self.run_json("search", "--root", str(self.root), "--query", "o", "--limit", "1")
        self.assertEqual(1, payload["count"])

    def test_show_found_and_missing(self):
        self._graph_lib()
        code, payload = self.run_json("show", "--root", str(self.root), "--id", "proj-p1")
        self.assertEqual(0, code)
        self.assertEqual("project", payload["frontmatter"]["type"])
        self.assertEqual(1, len(payload["out_edges"]))
        self.assertEqual(0, len(payload["backlinks"]))   # 没有别的节点指向 proj-p1

        _c, other = self.run_json("show", "--root", str(self.root), "--id", "exp-e1")
        self.assertEqual(1, len(other["out_edges"]))       # exp-e1 --led_to--> dec-d1
        self.assertEqual(["proj-p1"], [edge["source"] for edge in other["backlinks"]])
        self.assertEqual(["caused_by"], [edge["type"] for edge in other["backlinks"]])

        code, payload = self.run_json("show", "--root", str(self.root), "--id", "proj-nope")
        self.assertEqual(1, code)
        self.assertFalse(payload["ok"])
        self.assertEqual("not_found", payload["error"])

    def test_trace_walks_causal_chain_both_ways(self):
        self._graph_lib()
        code, payload = self.run_json("trace", "--root", str(self.root), "--id", "exp-e1", "--depth", "3")
        self.assertEqual(0, code)
        ids = [item["id"] for item in payload["nodes"]]
        self.assertIn("proj-p1", ids)   # caused_by（本节点是原因）
        self.assertIn("dec-d1", ids)    # led_to（本节点导致）
        directions = {(hop["from"], hop["to"], hop["direction"]) for hop in payload["hops"]}
        self.assertIn(("proj-p1", "exp-e1", "backward"), directions)   # proj --caused_by--> exp
        self.assertIn(("exp-e1", "dec-d1", "forward"), directions)     # exp --led_to--> dec

    def test_trace_depth_limit(self):
        self._graph_lib()
        _c, payload = self.run_json("trace", "--root", str(self.root), "--id", "proj-p1", "--depth", "1")
        self.assertEqual(1, max(item["depth"] for item in payload["nodes"]))

    def test_trace_hops_deduplicated_and_direction_never_contradicts(self):
        """缺陷锁：同一 (from,to,type) 不得重复出现，也不得同时带两个相反的 direction。"""
        # 构造会让老实现矛盾的结构：根同时连到 X、Y，且 X→Y 存在（X 与 Y 同深度）
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
relations:
  - type: led_to
    target: exp-x1
    evidence: "根指向 X"
  - type: led_to
    target: exp-y1
    evidence: "根指向 Y"
"""))
        self.write("experience/x1.md", node_md("exp-x1", "experience", extra="""
relations:
  - type: led_to
    target: exp-y1
    evidence: "X 也指向 Y（与根同层，构成同深度边）"
"""))
        self.write("experience/y1.md", node_md("exp-y1", "experience"))

        _c, payload = self.run_json("trace", "--root", str(self.root), "--id", "proj-p1", "--depth", "3")
        hops = payload["hops"]
        keys = [(h["from"], h["to"], h["type"]) for h in hops]
        self.assertEqual(len(keys), len(set(keys)), "同一 (from,to,type) 在 hops 里重复出现：%s" % (keys,))
        directions = {}
        for hop in hops:
            directions.setdefault((hop["from"], hop["to"], hop["type"]), set()).add(hop["direction"])
        for key, values in directions.items():
            self.assertEqual(1, len(values), "%s 同时带多个 direction：%s" % (key, values))

        # X→Y 两端同深度 ⇒ lateral，而不是硬编成 forward/backward
        lateral = [h for h in hops if (h["from"], h["to"]) == ("exp-x1", "exp-y1")]
        self.assertEqual(1, len(lateral))
        self.assertEqual("lateral", lateral[0]["direction"])
        self.assertEqual(lateral[0]["depth_from"], lateral[0]["depth_to"])

        # direction 必须与 depth_from/depth_to 自洽，且与各节点的 via.direction 同值（同一不变量）
        hops_by_key = {(h["from"], h["to"], h["type"]): h for h in hops}
        for hop in hops:
            if hop["depth_to"] > hop["depth_from"]:
                self.assertEqual("forward", hop["direction"])
            elif hop["depth_to"] < hop["depth_from"]:
                self.assertEqual("backward", hop["direction"])
            else:
                self.assertEqual("lateral", hop["direction"])
        for node in payload["nodes"]:
            via = node["via"]
            if not via:
                continue
            key = (via["edge_from"], via["edge_to"], via["edge_type"])
            self.assertIn(key, hops_by_key)
            self.assertEqual(hops_by_key[key]["direction"], via["direction"], key)
            self.assertIn(via["traversal"], ("out", "in"))

    def test_trace_direction_is_relative_to_the_query_root(self):
        """同一条边：从因查是 forward，从果查是 backward —— 基准写在输出里，不是巧合。"""
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
relations:
  - type: led_to
    target: exp-e1
    evidence: "P 导致 E"
"""))
        self.write("experience/e1.md", node_md("exp-e1", "experience"))

        _c, payload = self.run_json("trace", "--root", str(self.root), "--id", "proj-p1", "--depth", "2")
        hop = [h for h in payload["hops"] if (h["from"], h["to"]) == ("proj-p1", "exp-e1")][0]
        self.assertEqual("forward", hop["direction"])
        self.assertEqual((0, 1), (hop["depth_from"], hop["depth_to"]))
        self.assertIn("相对查询根节点 proj-p1", payload["direction_semantics"])

        _c, payload = self.run_json("trace", "--root", str(self.root), "--id", "exp-e1", "--depth", "2")
        hop = [h for h in payload["hops"] if (h["from"], h["to"]) == ("proj-p1", "exp-e1")][0]
        self.assertEqual("backward", hop["direction"])
        self.assertEqual((1, 0), (hop["depth_from"], hop["depth_to"]))
        self.assertIn("相对查询根节点 exp-e1", payload["direction_semantics"])

    def test_neighbors_and_type_filter(self):
        self._graph_lib()
        code, payload = self.run_json("neighbors", "--root", str(self.root), "--id", "proj-p1")
        self.assertEqual(0, code)
        self.assertEqual(1, len(payload["out_edges"]))
        self.assertEqual(0, len(payload["backlinks"]))

        _c, payload = self.run_json("neighbors", "--root", str(self.root), "--id", "exp-e1",
                                    "--type", "caused_by")
        # exp-e1 的出边是 led_to，但它的反向类型正是 caused_by，故按反向类型也能命中
        self.assertEqual(1, len(payload["out_edges"]))
        self.assertEqual("led_to", payload["out_edges"][0]["type"])
        self.assertEqual("caused_by", payload["out_edges"][0]["reverse_type"])
        _c, payload = self.run_json("neighbors", "--root", str(self.root), "--id", "exp-e1",
                                    "--type", "led_to")
        targets = {edge["target"] for edge in payload["out_edges"]}
        self.assertIn("dec-d1", targets)

    def test_stats_command(self):
        self._graph_lib()
        code, payload = self.run_json("stats", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertEqual(4, payload["nodes"])
        self.assertEqual(2, payload["edges"])
        # 主口径只有 proj-p1 一个项目节点
        self.assertEqual(1, payload["readiness"]["projects"]["total"])
        self.assertEqual(1, payload["readiness"]["projects"]["effective"]["partial"])
        self.assertEqual(0, payload["readiness"]["projects"]["effective"]["ready"])
        self.assertEqual(0, payload["readiness"]["projects"]["unmarked"])
        # 其他类型（exp/dec/know）都未标注 → 按 §9.1.1 记 N/A，**不得**落入 not-ready
        self.assertEqual(3, payload["readiness"]["other_types"]["total"])
        self.assertEqual(0, payload["readiness"]["other_types"]["effective"]["not-ready"])
        self.assertEqual(3, payload["readiness"]["other_types"]["effective"]["N/A"])

    def test_new_from_template_and_refuse_overwrite(self):
        self.write("_templates/project.md", """---
id: proj-CHANGEME
title: 项目标题
type: project
status: archived
created: YYYY-MM-DD
updated: YYYY-MM-DD
summary: 一句话说清这是什么。
relations: []
---

## 是什么
""")
        code, payload = self.run_json("new", "--root", str(self.root), "--type", "project",
                                      "--id", "proj-demo", "--title", "演示: 带冒号的标题")
        self.assertEqual(0, code)
        target = self.root / "projects" / "demo.md"
        self.assertTrue(target.is_file())
        text = target.read_text(encoding="utf-8")
        self.assertIn("id: proj-demo", text)
        self.assertNotIn("CHANGEME", text)
        self.assertNotIn("YYYY-MM-DD", text)
        today = __import__("datetime").date.today().isoformat()
        self.assertIn("created: " + today, text)
        # 生成的文件必须能被自己的解析器读回（引号/冒号 round-trip）
        lib = kb.load_library(self.root)
        self.assertEqual([], lib.parse_errors)
        self.assertEqual("演示: 带冒号的标题", lib.by_id["proj-demo"].fm["title"])

        code, payload = self.run_json("new", "--root", str(self.root), "--type", "project",
                                      "--id", "proj-demo", "--title", "重复")
        self.assertEqual(1, code)
        self.assertEqual("exists", payload["error"])

    def test_new_without_id_derives_slug(self):
        self.write("_templates/experience.md", """---
id: exp-CHANGEME
title: 标题
type: experience
status: active
created: YYYY-MM-DD
updated: YYYY-MM-DD
summary: 一句话。
relations: []
---

## 是什么
""")
        code, payload = self.run_json("new", "--root", str(self.root), "--type", "experience",
                                      "--title", "Build Map Script")
        self.assertEqual(0, code)
        self.assertEqual("exp-build-map-script", payload["id"])

    def test_new_rejects_prefix_mismatch(self):
        self.write("_templates/project.md", "---\nid: proj-CHANGEME\ntitle: x\ntype: project\n---\n")
        code, _out = self.run_cli("new", "--root", str(self.root), "--type", "project",
                                  "--id", "know-x", "--title", "x")
        self.assertEqual(1, code)


# --------------------------------------------------------------------------- #
# 6. readiness / cleanup（只读视图）
# --------------------------------------------------------------------------- #


class TestReadinessAndCleanup(KbTestBase):
    def _readiness_lib(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", title="甲项目", extra="""
deletion_readiness: ready
extraction:
  read_level: full
"""))
        self.write("projects/p2.md", node_md("proj-p2", "project", title="乙项目", extra="""
deletion_readiness: partial
extraction:
  read_level: partial
what_would_be_lost: "还有 8 个验收读数与 361 行口径表只在原项目 reports/ 下"
"""))
        self.write("projects/p3.md", node_md("proj-p3", "project", title="丙项目（未标）"))
        self.write("knowledge/k1.md", node_md("know-k1", "knowledge", extra="""
deletion_readiness: ready
extraction:
  read_level: full
"""))

    def test_readiness_is_project_primary_and_unmarked_defaults_not_ready(self):
        self._readiness_lib()
        code, payload = self.run_json("readiness", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertTrue(payload["read_only"])
        self.assertEqual("type: project", payload["primary_scope"])
        self.assertEqual("not-ready", payload["default_when_missing"])

        projects = payload["projects"]
        self.assertEqual(3, projects["total"])
        self.assertEqual(1, projects["declared"]["ready"])
        self.assertEqual(0, projects["declared"]["not-ready"])
        self.assertEqual(1, projects["effective"]["ready"])
        self.assertEqual(1, projects["effective"]["partial"])
        self.assertEqual(1, projects["effective"]["not-ready"])
        self.assertEqual(1, projects["unmarked"])
        self.assertEqual(["proj-p1"], payload["deletable_now"]["ids"])

        # 其他类型只作补充：knowledge 的 ready 不影响项目口径
        self.assertEqual(1, payload["other_types"]["total"])
        self.assertEqual(1, payload["other_types"]["effective"]["ready"])

        attention = {record["id"]: record for record in payload["needs_attention"]["records"]}
        self.assertEqual(sorted(["proj-p2", "proj-p3"]), sorted(attention))
        self.assertTrue(attention["proj-p3"]["missing_what_would_be_lost"])
        self.assertEqual("not-ready", attention["proj-p3"]["effective_readiness"])
        self.assertIn("8 个验收读数", attention["proj-p2"]["what_would_be_lost"])

    def test_readiness_by_dir_distribution(self):
        self._readiness_lib()
        _c, payload = self.run_json("readiness", "--root", str(self.root))
        by_dir = {group["dir"]: group for group in payload["by_dir"]}
        self.assertIn("projects", by_dir)
        self.assertEqual(3, by_dir["projects"]["total"])
        self.assertEqual(3, by_dir["projects"]["projects"])
        self.assertEqual(1, by_dir["projects"]["unmarked"])
        self.assertEqual(1, by_dir["knowledge"]["total"])

    def test_readiness_non_project_unmarked_is_na_not_not_ready(self):
        """缺陷锁：非 project 卡缺 deletion_readiness 记 N/A，不进 not-ready 合计（SCHEMA §9.1.1）。"""
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="deletion_readiness: keep\n"))
        self.write("decisions/d1.md", node_md("dec-d1", "decision"))                     # 未标注，非 project
        self.write("experience/e1.md", node_md("exp-e1", "experience", extra="""
deletion_readiness: partial
what_would_be_lost: "还有 3 个读数只在原项目里"
"""))
        _c, payload = self.run_json("readiness", "--root", str(self.root))
        others = payload["other_types"]
        self.assertEqual(2, others["total"])
        self.assertEqual(0, others["effective"]["not-ready"])   # 关键：不得把未标注算成 not-ready
        self.assertEqual(1, others["effective"]["N/A"])
        self.assertEqual(1, others["effective"]["partial"])
        self.assertEqual(False, others["participates_in_summary"])
        self.assertIn("N/A", payload["default_when_missing_other_types"])

        # 逐条记录里，非 project 未标注的 effective_readiness 就是 N/A
        records = {r["id"]: r for r in payload["records"]}
        self.assertEqual("N/A", records["dec-d1"]["effective_readiness"])
        self.assertFalse(records["dec-d1"]["participates_in_summary"])
        self.assertEqual("not-ready", records["dec-d1"]["deletion_readiness"] or "not-ready")  # None → 未标注

        # 补充口径的"必须复核"只含显式声明的卡，未标注卡归 na_other_types
        self.assertEqual(["exp-e1"], [r["id"] for r in payload["needs_attention_other_types"]["records"]])
        self.assertEqual(["dec-d1"], payload["na_other_types"]["ids"])

        # project 主口径不受影响：未标注的 project 仍按 §9.1 记 not-ready
        self.assertEqual(0, payload["projects"]["unmarked"])

    def test_readiness_human_output_marks_na(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="deletion_readiness: keep\n"))
        self.write("decisions/d1.md", node_md("dec-d1", "decision"))
        code, out = self.run_cli("readiness", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertIn("N/A", out)
        self.assertIn("不参与汇总", out)

    def test_readiness_human_output_lists_losses(self):
        self._readiness_lib()
        code, out = self.run_cli("readiness", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertIn("删除就绪度", out)
        self.assertIn("not-ready", out)
        self.assertIn("8 个验收读数", out)
        self.assertIn("未标注", out)
        self.assertIn("不执行删除", out)

    def test_readiness_and_cleanup_are_read_only(self):
        self._readiness_lib()
        self.write("projects/p4.md", node_md("proj-p4", "project", title="候选", extra="""
cleanup_candidate: true
cleanup_reason: 一次性解包产物，原始 zip 可重放
deletion_readiness: not-ready
"""))
        before = self.tree()
        self.run_cli("readiness", "--root", str(self.root))
        self.run_cli("cleanup", "--root", str(self.root))
        self.run_json("readiness", "--root", str(self.root))
        self.run_json("cleanup", "--root", str(self.root))
        self.assertEqual(before, self.tree())  # 一个文件都没多、没少、没动

    def test_cleanup_lists_reason_paths_and_volume(self):
        payload_dir = self.root / "big"
        payload_dir.mkdir(parents=True, exist_ok=True)
        (payload_dir / "a.bin").write_bytes(b"0" * 1024)
        (payload_dir / "b.bin").write_bytes(b"0" * 2048)
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
cleanup_candidate: true
cleanup_reason: 一次性解包产物，原始 zip 可重放
deletion_readiness: not-ready
what_would_be_lost: "重放脚本的口径只在原项目 README 里"
source_paths:
  - %s
""" % payload_dir.as_posix()))
        code, payload = self.run_json("cleanup", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertTrue(payload["read_only"])
        self.assertEqual(1, payload["count"])
        item = payload["items"][0]
        self.assertEqual("proj-p1", item["id"])
        self.assertEqual("not-ready", item["deletion_readiness"])
        self.assertIn("一次性解包产物", item["cleanup_reason"])
        volume = item["volume"][0]
        self.assertTrue(volume["exists"])
        self.assertEqual(2, volume["files"])
        self.assertEqual(3072, volume["bytes"])
        # 只汇总，不删除：候选目录必须原样存在
        self.assertTrue(payload_dir.is_dir())
        self.assertTrue((payload_dir / "a.bin").is_file())

    def test_read_level_distribution_in_readiness_output(self):
        self._readiness_lib()
        _code, payload = self.run_json("readiness", "--root", str(self.root))
        levels = payload["read_levels"]
        self.assertEqual(2, levels["full"])       # proj-p1 + know-k1
        self.assertEqual(1, levels["partial"])    # proj-p2
        self.assertEqual(0, levels["not-applicable"])
        self.assertEqual(1, levels["未标注"])      # proj-p3

    def test_not_applicable_ready_end_to_end(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
extraction:
  read_level: not-applicable
  files_read: 0
  notes: 纯二进制缓存
deletion_readiness: ready
what_would_be_lost: "无知识损失；重建成本只是重新下载的时间"
cleanup_reason: "可再生产物：客户端会重新下载，故可重建"
cleanup_candidate: true
""", body="## 是什么\n\n纯缓存。重建方式：删除后客户端重新下载。\n"))
        self.assertEqual(0, self.run_cli("build", "--root", str(self.root))[0])
        code, payload = self.run_json("validate", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertTrue(payload["ok"])
        _c, ready = self.run_json("readiness", "--root", str(self.root))
        self.assertEqual(["proj-p1"], ready["deletable_now"]["ids"])
        self.assertEqual(1, ready["read_levels"]["not-applicable"])

    def test_cleanup_human_output(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
cleanup_candidate: true
cleanup_reason: 一次性产物
deletion_readiness: not-ready
"""))
        code, out = self.run_cli("cleanup", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertIn("仅汇总建议，不执行删除", out)
        self.assertIn("一次性产物", out)
        self.assertIn("readiness=not-ready", out)


# --------------------------------------------------------------------------- #
# 7. 零依赖与自举
# --------------------------------------------------------------------------- #


class TestReferences(KbTestBase):
    """§8.7 第 4 面：`references`（参考了什么）+ 五面启发式警告（刻意保守）。"""

    def _card(self, extra, body="## 是什么\n\n正文。\n", nid="proj-p1", type_="project"):
        rel = "projects/p1.md" if type_ == "project" else "knowledge/k1.md"
        self.write(rel, node_md(nid, type_, extra=extra, body=body))
        return rel

    def test_references_type_validation(self):
        # 非数组
        self._card('references: "https://arxiv.org/abs/1234"\n')
        self.assertIn("bad_field_type", self.warn_codes())

        # 数组里混入非字符串
        self._card('references: ["https://x", 42]\n')
        self.assertIn("bad_field_type", self.warn_codes())

        # 空数组合法：§8.7「参考来源未记录」的机器可读形态
        self._card("references: []\n")
        self.assertEqual([], self.codes())
        self.assertNotIn("bad_field_type", self.warn_codes())

        # 合法数组（URL + 文件:行）
        self._card('references: ["https://github.com/StrickenFromHistory/PocketMonstersOnline", "docs/spec.md:12"]\n')
        self.assertNotIn("bad_field_type", self.warn_codes())
        self.assertEqual([], self.codes())

    def test_project_missing_facets_is_conservative(self):
        # 三样全缺 → 警告
        self._card("deletion_readiness: keep\n", body="## 是什么\n\n只有一个「是什么」节。\n")
        self.assertIn("project_missing_facets", self.warn_codes())

        # 命中「原理」→ 不报
        self._card("deletion_readiness: keep\n", body="## 是什么\n\n## 原理（它为什么这么做）\n\n因为…\n")
        self.assertNotIn("project_missing_facets", self.warn_codes())

        # 只出现「来源」一词（同义词命中）→ 不报（宁可漏报）
        self._card("deletion_readiness: keep\n", body="## 是什么\n\n素材来源：上游仓库。\n")
        self.assertNotIn("project_missing_facets", self.warn_codes())

        # 命中「读数」→ 不报
        self._card("deletion_readiness: keep\n", body="## 是什么\n\n无读数。\n")
        self.assertNotIn("project_missing_facets", self.warn_codes())

        # 非 project 卡 → 不受这条约束
        self.write("knowledge/k1.md", node_md("know-k1", "knowledge", body="## 是什么\n\n只有一段。\n"))
        _errors, warnings = self.issues()
        self.assertNotIn("project_missing_facets",
                         [w["code"] for w in warnings if w["path"] == "knowledge/k1.md"])

    def test_references_satisfies_the_reference_facet(self):
        # references 非空但正文极简：参考面由字段满足，不该报
        self._card('references: ["https://example/spec"]\ndeletion_readiness: keep\n', body="## 是什么\n\n极简。\n")
        self.assertNotIn("project_missing_facets", self.warn_codes())

    def test_references_shows_in_index_json_and_show(self):
        self._card('references: ["https://github.com/x/y", "docs/a.md:12"]\ndeletion_readiness: keep\n')
        self.assertEqual(0, self.run_cli("build", "--root", str(self.root))[0])
        index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        record = index["nodes"][0]
        self.assertEqual(["https://github.com/x/y", "docs/a.md:12"], record["references"])

        _c, payload = self.run_json("show", "--root", str(self.root), "--id", "proj-p1")
        self.assertEqual(["https://github.com/x/y", "docs/a.md:12"], payload["frontmatter"]["references"])

        _c, out = self.run_cli("show", "--root", str(self.root), "--id", "proj-p1")
        self.assertIn("参考了什么（references）", out)

    def test_references_does_not_affect_any_bucket(self):
        self._card('references: ["https://github.com/x/y"]\ndeletion_readiness: partial\n'
                   'what_would_be_lost: "还有 3 个读数只在原项目里"\nextraction:\n  read_level: partial\n')
        _c, payload = self.run_json("readiness", "--root", str(self.root))
        self.assertEqual(1, payload["projects"]["total"])
        self.assertEqual(1, payload["projects"]["effective"]["partial"])
        self.assertEqual(0, payload["projects"]["effective"]["ready"])
        self.assertEqual(0, payload["material_only"]["count"])   # references 与 material_only 互不影响


class TestMaterialOnly(KbTestBase):
    """§8.6：原料不进库（`material_only` + `reproduce`），且「不必存 ≠ 可以删」。"""

    def _card(self, extra):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra=extra))

    def test_material_only_without_reproduce_warns(self):
        self._card("material_only: true\n")
        self.assertIn("material_only_without_reproduce", self.warn_codes())
        self.assertEqual([], self.codes())          # 只警告，不阻断（lead 明确要求保守）

    def test_reproduce_empty_or_wrong_type_warns(self):
        self._card('reproduce: ""\n')
        self.assertIn("reproduce_empty", self.warn_codes())

        self._card("reproduce: 123\n")
        warns = self.warn_codes()
        self.assertIn("bad_field_type", warns)
        self.assertNotIn("reproduce_empty", warns)  # 非字符串走另一条分支

    def test_reproduce_pointer_heuristic_is_conservative(self):
        # 纯指针：出现「见」且看不到命令/数字 ⇒ 警告
        self._card('reproduce: "见 docs/architecture/x.md"\n')
        self.assertIn("reproduce_looks_like_pointer", self.warn_codes())

        # 有数字（行号 / 参数）⇒ 不报
        self._card('reproduce: "见 docs/architecture/x.md:12"\n')
        self.assertNotIn("reproduce_looks_like_pointer", self.warn_codes())

        # 有命令 ⇒ 不报
        self._card('reproduce: "运行 python tools/clean.py --min-len 40"\n')
        self.assertNotIn("reproduce_looks_like_pointer", self.warn_codes())

        # 有动作动词 ⇒ 不报（宁可漏报，不可误杀）
        self._card('reproduce: "从上游重新下载语料，再用清洗脚本重跑一遍"\n')
        self.assertNotIn("reproduce_looks_like_pointer", self.warn_codes())

    def test_material_only_with_executable_reproduce_is_clean(self):
        self._card("""
material_only: true
reproduce: "1) 从上游 https://example/zh 重新下载；2) 运行 python tools/clean.py --min-len 40；判据：条数 >= 1000 且去重率 < 5%"
deletion_readiness: partial
what_would_be_lost: "还有 3 个语料分片只在原项目里"
extraction:
  read_level: partial
""")
        warns = self.warn_codes()
        self.assertNotIn("material_only_without_reproduce", warns)
        self.assertNotIn("reproduce_looks_like_pointer", warns)
        self.assertNotIn("reproduce_empty", warns)
        self.assertNotIn("unknown_field", warns)    # 两个新字段必须是已知字段
        self.assertEqual([], self.codes())

    def test_material_only_does_not_affect_deletion_readiness_buckets(self):
        """§8.6：material_only 只管"要不要存原料"，不参与 deletion_readiness 四档统计。"""
        self._card("""
material_only: true
reproduce: "运行 python tools/gen.py，判据：产出 1000 条"
deletion_readiness: partial
what_would_be_lost: "还有 3 个语料分片只在原项目里"
extraction:
  read_level: partial
""")
        _c, payload = self.run_json("readiness", "--root", str(self.root))
        self.assertEqual(1, payload["projects"]["total"])
        self.assertEqual(1, payload["projects"]["effective"]["partial"])
        self.assertEqual(0, payload["projects"]["effective"]["ready"])
        self.assertEqual(1, payload["material_only"]["count"])
        self.assertEqual(["proj-p1"], payload["material_only"]["ids"])
        self.assertEqual(1, payload["material_only"]["with_reproduce"])
        self.assertEqual([], payload["material_only"]["without_reproduce_ids"])
        self.assertIn("不参与四档统计", payload["material_only"]["note"])

    def test_material_only_never_makes_a_card_ready(self):
        """原料不进库 ≠ 可以删：判档仍由 deletion_readiness 决定。"""
        self._card("""
material_only: true
reproduce: "运行 python tools/gen.py，判据：产出 1000 条"
deletion_readiness: not-ready
""")
        _c, payload = self.run_json("readiness", "--root", str(self.root))
        self.assertEqual(0, payload["deletable_now"]["count"])
        self.assertEqual(["proj-p1"], [r["id"] for r in payload["needs_attention"]["records"]])
        self.assertEqual(1, payload["material_only"]["count"])

    def test_index_md_and_readiness_mark_material_only(self):
        self._card("""
material_only: true
reproduce: "运行 python tools/gen.py --out out/；判据 1000 条"
deletion_readiness: partial
what_would_be_lost: "还有 3 个语料分片只在原项目里"
extraction:
  read_level: partial
""")
        self.assertEqual(0, self.run_cli("build", "--root", str(self.root))[0])
        index_md = (self.root / "INDEX.md").read_text(encoding="utf-8")
        self.assertIn("[资料·仅存做法]", index_md)
        self.assertIn("两个独立问题", index_md)

        code, out = self.run_cli("readiness", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertIn("[资料·仅存做法]", out)
        self.assertIn("两个独立问题", out)
        self.assertIn("绝不允许因为", out)


class TestSalvage(KbTestBase):
    """`salvage --verify`：副本在不在、源还在不在、还是不是当初那份。"""

    @staticmethod
    def _sha(data):
        return hashlib.sha256(data).hexdigest()

    def _card(self, extra):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra=extra))

    def _source(self, data):
        path = self.root / "orig" / "a.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_shorthand_copy_ok_but_source_undecidable(self):
        self.write("code/proj-p1/a.py", "x = 1\n")
        self._card("salvaged_code:\n  - code/proj-p1/a.py\n")
        code, payload = self.run_json("salvage", "--verify", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertTrue(payload["read_only"])
        self.assertEqual(1, payload["counts"]["total"])
        self.assertEqual(1, payload["counts"]["copy_ok"])
        self.assertEqual(1, payload["counts"]["states"]["NO_SOURCE_INFO"])
        entry = payload["entries"][0]
        self.assertEqual("shorthand", entry["form"])
        self.assertTrue(entry["copy_ok"])
        self.assertTrue(entry["copy_readable"])
        self.assertIsNone(entry["source_path"])

    def test_missing_copy_is_missing_state(self):
        self._card("salvaged_code:\n  - code/proj-p1/nope.py\n")
        _c, payload = self.run_json("salvage", "--verify", "--root", str(self.root))
        self.assertEqual(1, payload["counts"]["states"]["MISSING"])
        self.assertEqual(0, payload["counts"]["copy_ok"])

    def test_source_match(self):
        source = self._source(b"x = 1\n")
        self.write("code/proj-p1/a.py", "x = 1\n")
        self._card("""
salvaged_code:
  - path: code/proj-p1/a.py
    source_path: %s
    source_sha256: %s
    copied_at: 2026-11-01
""" % (source.as_posix(), self._sha(b"x = 1\n")))
        _c, payload = self.run_json("salvage", "--verify", "--root", str(self.root))
        entry = payload["entries"][0]
        self.assertEqual("SOURCE_MATCH", entry["state"])
        self.assertEqual("object", entry["form"])
        self.assertEqual(self._sha(b"x = 1\n"), entry["source_current_sha256"])
        self.assertEqual(1, payload["counts"]["states"]["SOURCE_MATCH"])

    def test_source_drifted(self):
        # 源在复制之后被改过：记录的是旧内容 hash，磁盘上已是新内容
        source = self._source("x = 1\n# 复制之后源又改了一行\n".encode("utf-8"))
        self.write("code/proj-p1/a.py", "x = 1\n")
        self._card("""
salvaged_code:
  - path: code/proj-p1/a.py
    source_path: %s
    source_sha256: %s
""" % (source.as_posix(), self._sha(b"x = 1\n")))
        _c, payload = self.run_json("salvage", "--verify", "--root", str(self.root))
        entry = payload["entries"][0]
        self.assertEqual("SOURCE_DRIFTED", entry["state"])
        self.assertNotEqual(entry["source_sha256"], entry["source_current_sha256"])
        self.assertIn("源在复制之后被改过", entry["detail"])

    def test_source_gone(self):
        self.write("code/proj-p1/a.py", "x = 1\n")
        self._card("""
salvaged_code:
  - path: code/proj-p1/a.py
    source_path: %s
    source_sha256: %s
""" % ((self.root / "orig" / "deleted.py").as_posix(), "a" * 64))
        _c, payload = self.run_json("salvage", "--verify", "--root", str(self.root))
        entry = payload["entries"][0]
        self.assertEqual("SOURCE_GONE", entry["state"])
        self.assertFalse(entry["source_exists"])
        self.assertIn("唯一留存", entry["detail"])

    def test_source_path_without_hash_is_undecidable(self):
        source = self._source(b"x = 1\n")
        self.write("code/proj-p1/a.py", "x = 1\n")
        self._card("""
salvaged_code:
  - path: code/proj-p1/a.py
    source_path: %s
""" % source.as_posix())
        _c, payload = self.run_json("salvage", "--verify", "--root", str(self.root))
        entry = payload["entries"][0]
        self.assertEqual("NO_SOURCE_INFO", entry["state"])
        self.assertIn("source_sha256", entry["detail"])

    def test_malformed_hash_is_never_reported_as_drifted(self):
        source = self._source("完全不同的内容\n".encode("utf-8"))
        self.write("code/proj-p1/a.py", "x = 1\n")
        self._card("""
salvaged_code:
  - path: code/proj-p1/a.py
    source_path: %s
    source_sha256: D1182AC14C860B28(前16位；全量见清单)
""" % source.as_posix())
        _c, payload = self.run_json("salvage", "--verify", "--root", str(self.root))
        entry = payload["entries"][0]
        self.assertEqual("NO_SOURCE_INFO", entry["state"])
        self.assertNotEqual("SOURCE_DRIFTED", entry["state"])
        self.assertEqual(0, payload["counts"]["states"]["SOURCE_DRIFTED"])

    def test_summary_counts_add_up_and_human_output_is_read_only(self):
        self.write("code/proj-p1/a.py", "x = 1\n")
        self.write("code/proj-p1/b.py", "y = 2\n")
        source = self._source(b"x = 1\n")
        self._card("""
salvaged_code:
  - code/proj-p1/a.py
  - path: code/proj-p1/b.py
    source_path: %s
    source_sha256: %s
  - code/proj-p1/missing.py
""" % (source.as_posix(), self._sha(b"x = 1\n")))
        before = self.tree()
        code, out = self.run_cli("salvage", "--verify", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertIn("COPY_OK", out)
        self.assertIn("SOURCE_MATCH", out)
        self.assertIn("MISSING", out)
        self.assertIn("只读", out)
        self.assertEqual(before, self.tree())      # 严格只读：树不变

        _c, payload = self.run_json("salvage", "--verify", "--root", str(self.root))
        counts = payload["counts"]
        self.assertEqual(3, counts["total"])
        self.assertEqual(sum(counts["states"].values()), counts["total"])
        self.assertEqual(2, counts["copy_ok"])
        self.assertEqual({"SOURCE_MATCH": 1, "SOURCE_DRIFTED": 0, "SOURCE_GONE": 0,
                          "NO_SOURCE_INFO": 1, "MISSING": 1}, counts["states"])

    def test_empty_library(self):
        code, out = self.run_cli("salvage", "--verify", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertIn("没有任何 salvaged_code", out)


class TestHygiene(KbTestBase):
    def test_no_third_party_imports(self):
        source = (TOOLS / "kb.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.level == 0:
                    imported.add(node.module.split(".")[0])
        allowed = set(getattr(sys, "stdlib_module_names", set())) | {"__future__"}
        unexpected = sorted(name for name in imported if name not in allowed)
        self.assertEqual([], unexpected, "kb.py 只允许标准库 import，发现：%s" % unexpected)
        self.assertNotIn("yaml", imported)

    def test_open_calls_are_explicit_utf8(self):
        source = (TOOLS / "kb.py").read_text(encoding="utf-8")
        heads = [chunk.split(")", 1)[0] for chunk in source.split("open(")][1:]
        self.assertGreaterEqual(len(heads), 2, "kb.py 里应当只有显式编码/显式模式 的 open 调用")
        for head in heads:
            if re.search(r"['\"][rwa]b['\"]", head):   # 二进制模式（如算 sha256）：不需要 encoding
                continue
            self.assertIn("encoding=", head, "文本 open() 未显式 encoding：%s" % head)
            self.assertIn("utf-8", head, head)

    def test_help_mentions_readiness_and_no_delete(self):
        code, out = self.run_cli("--help")
        self.assertEqual(0, code)
        self.assertIn("readiness", out)
        self.assertIn("永不执行删除", out)

    def test_build_validate_readiness_end_to_end(self):
        self.write("projects/p1.md", node_md("proj-p1", "project", extra="""
deletion_readiness: keep
"""))
        self.assertEqual(0, self.run_cli("build", "--root", str(self.root))[0])
        self.assertEqual(0, self.run_cli("validate", "--root", str(self.root))[0])
        self.assertEqual(0, self.run_cli("readiness", "--root", str(self.root))[0])
        code, payload = self.run_json("validate", "--root", str(self.root))
        self.assertEqual(0, code)
        self.assertTrue(payload["ok"])
        self.assertEqual([], payload["broken_edges"])
        self.assertEqual([], payload["parse_errors"])


if __name__ == "__main__":
    unittest.main(verbosity=2)