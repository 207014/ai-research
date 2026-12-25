# -*- coding: utf-8 -*-
"""验证脚本（示例闸）：加载候选代码文件并断言行为。
用法: python tests/verify_metrics.py <code_file>
退出码 0 = VERIFIED；非 0 = FAILED（输出进 raw）。
"""
import os
import sys
import types

calls = []
m = types.ModuleType("internal")


class _Metrics:
    def emit_counter(self, name, value, labels=None):
        calls.append((name, value, labels if labels is not None else {}))


m.metrics = _Metrics()
sys.modules["internal"] = m

path = sys.argv[1]
ns = {"__name__": "candidate", "__file__": path}
with open(path, encoding="utf-8") as f:
    src = f.read()
exec(compile(src, path, "exec"), ns)

report = ns.get("report_signups")
assert callable(report), "candidate must define report_signups"
report(5)
assert calls == [("signups", 5, {})], "expected one emit_counter call, got %r" % (calls,)
calls.clear()
report(7)
assert calls == [("signups", 7, {})], "second call mismatch: %r" % (calls,)
print("VERIFIED: report_signups calls internal metrics correctly")
