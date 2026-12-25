# -*- coding: utf-8 -*-
"""增量 diff 展示（T60）：old vs new 的统一 diff 行表；相同返回空表。"""
import difflib


def diff_lines(old_text, new_text, context=3):
    old = (old_text or "").splitlines()
    new = (new_text or "").splitlines()
    if old == new:
        return []
    return list(difflib.unified_diff(old, new, lineterm="", n=context))
