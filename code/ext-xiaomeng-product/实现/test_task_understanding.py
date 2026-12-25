# -*- coding: utf-8 -*-
"""test_task_understanding.py — 任务理解模块测试。"""

import pytest

from task_understanding import Task, TaskDecomposer, TaskParser, TaskType


class TestParseChinese:
    def test_create_simple(self):
        t = TaskParser().parse("创建 test.txt")
        assert t.task_type == TaskType.FILE_CREATE
        assert t.target_path == "test.txt"

    def test_create_with_name(self):
        t = TaskParser().parse("创建一个叫 test.txt 的文件")
        assert t.task_type == TaskType.FILE_CREATE
        assert t.target_path == "test.txt"

    def test_create_with_content(self):
        t = TaskParser().parse("创建 test.txt 写入 hello world")
        assert t.task_type == TaskType.FILE_CREATE
        assert t.target_path == "test.txt"
        assert t.content == "hello world"

    def test_create_content_colon(self):
        t = TaskParser().parse("创建 a.txt 内容为 你好世界")
        assert t.task_type == TaskType.FILE_CREATE
        assert t.content == "你好世界"

    def test_write_to(self):
        t = TaskParser().parse("写入 hello 到 test.txt")
        assert t.task_type == TaskType.FILE_WRITE
        assert t.target_path == "test.txt"
        assert t.content == "hello"

    def test_write_ba(self):
        t = TaskParser().parse("把 abc 写入 test.txt")
        assert t.task_type == TaskType.FILE_WRITE
        assert t.target_path == "test.txt"
        assert t.content == "abc"

    def test_read(self):
        t = TaskParser().parse("读取 test.txt")
        assert t.task_type == TaskType.FILE_READ
        assert t.target_path == "test.txt"

    def test_read_kankan(self):
        t = TaskParser().parse("查看 test.txt")
        assert t.task_type == TaskType.FILE_READ

    def test_delete(self):
        t = TaskParser().parse("删除 test.txt")
        assert t.task_type == TaskType.FILE_DELETE
        assert t.is_destructive is True

    def test_delete_shandiao(self):
        t = TaskParser().parse("删掉 test.txt")
        assert t.task_type == TaskType.FILE_DELETE
        assert t.is_destructive is True

    def test_list_dir(self):
        t = TaskParser().parse("列出 /tmp 目录")
        assert t.task_type == TaskType.LIST_DIR
        assert t.target_path == "/tmp"

    def test_list_dir_kan(self):
        t = TaskParser().parse("查看目录 D:/data")
        assert t.task_type == TaskType.LIST_DIR


class TestParseEnglish:
    def test_create_simple(self):
        t = TaskParser().parse("create test.txt")
        assert t.task_type == TaskType.FILE_CREATE
        assert t.target_path == "test.txt"

    def test_create_named(self):
        t = TaskParser().parse("create a file named test.txt")
        assert t.task_type == TaskType.FILE_CREATE
        assert t.target_path == "test.txt"

    def test_create_with_content(self):
        t = TaskParser().parse("create test.txt with content hi")
        assert t.task_type == TaskType.FILE_CREATE
        assert t.content == "hi"

    def test_write_to(self):
        t = TaskParser().parse("write hello to test.txt")
        assert t.task_type == TaskType.FILE_WRITE
        assert t.content == "hello"

    def test_read(self):
        t = TaskParser().parse("read test.txt")
        assert t.task_type == TaskType.FILE_READ

    def test_delete(self):
        t = TaskParser().parse("delete test.txt")
        assert t.task_type == TaskType.FILE_DELETE
        assert t.is_destructive is True

    def test_list_directory(self):
        t = TaskParser().parse("list directory C:/foo")
        assert t.task_type == TaskType.LIST_DIR
        assert t.target_path == "C:/foo"


class TestUnknown:
    def test_empty(self):
        t = TaskParser().parse("")
        assert t.task_type == TaskType.UNKNOWN
        assert t.parse_reason

    def test_gibberish(self):
        t = TaskParser().parse("asdfghjkl qwerty")
        assert t.task_type == TaskType.UNKNOWN
        assert t.parse_reason == "unrecognized_intent"

    def test_question(self):
        t = TaskParser().parse("这是什么")
        assert t.task_type == TaskType.UNKNOWN


class TestDeterminism:
    def test_parse_same_input_same_output(self):
        p = TaskParser()
        a = p.parse("创建 test.txt 写入 hello")
        b = p.parse("创建 test.txt 写入 hello")
        assert a.task_id == b.task_id
        assert a == b

    def test_decompose_deterministic(self):
        p = TaskParser()
        d = TaskDecomposer()
        t = p.parse("创建 test.txt 写入 hello")
        s1 = d.decompose(t)
        s2 = d.decompose(t)
        assert [x.step_id for x in s1] == [x.step_id for x in s2]


class TestDecompose:
    def test_create_one_write_step(self):
        t = TaskParser().parse("创建 test.txt 写入 hello")
        steps = TaskDecomposer().decompose(t)
        assert len(steps) == 1
        assert steps[0].params["path"] == "test.txt"
        assert steps[0].params["content"] == "hello"
        assert steps[0].verification_hint == "file_exists_and_content_matches"

    def test_delete_one_step(self):
        t = TaskParser().parse("删除 test.txt")
        steps = TaskDecomposer().decompose(t)
        assert len(steps) == 1
        assert steps[0].params["path"] == "test.txt"
        assert steps[0].verification_hint == "file_not_exists"

    def test_unknown_zero_steps(self):
        t = TaskParser().parse("乱七八糟")
        assert TaskDecomposer().decompose(t) == []

    def test_step_has_ids(self):
        t = TaskParser().parse("读取 notes.md")
        steps = TaskDecomposer().decompose(t)
        assert all(s.step_id and len(s.step_id) == 12 for s in steps)

    def test_list_step(self):
        t = TaskParser().parse("列出 /tmp 目录")
        steps = TaskDecomposer().decompose(t)
        assert len(steps) == 1
        assert steps[0].params["path"] == "/tmp"


class TestPathContentExtraction:
    def test_win_path(self):
        t = TaskParser().parse("删除 D:/temp/old.log")
        assert t.target_path == "D:/temp/old.log"

    def test_chinese_filename(self):
        t = TaskParser().parse("读取 笔记.md")
        assert t.target_path == "笔记.md"

    def test_content_not_confused_with_path(self):
        # "写入 hello 到 test.txt" 是 write；hello 是内容，test.txt 是路径
        t = TaskParser().parse("写入 hello 到 test.txt")
        assert t.task_type == TaskType.FILE_WRITE
        assert t.target_path == "test.txt"
        assert t.content == "hello"

    def test_relative_path(self):
        t = TaskParser().parse("创建 ./data/x.log")
        assert t.task_type == TaskType.FILE_CREATE
        assert t.target_path == "./data/x.log"

    def test_dotfile(self):
        t = TaskParser().parse("读取 .env")
        assert t.task_type == TaskType.FILE_READ


if __name__ == "__main__":
    pytest.main([__file__, "-v"])