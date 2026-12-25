# -*- coding: utf-8 -*-
"""引擎单测（无模型可跑）：flag 拼装、manifest 委托、放置数学。"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "engine"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import server
import tune

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(info) if info and not cond else ""))
    if not cond:
        fails.append(name)


# 1. flag 拼装：覆盖与追加
b = {"name": "x", "start": "llama-server.exe -m M.gguf -ngl 41 -t 4 -c 8192 --port 1"}
c = server.build_command(b, ngl=43, threads=8)
check("override ngl/threads", c[c.index("-ngl") + 1] == "43" and c[c.index("-t") + 1] == "8", c)
c2 = server.build_command(b, ctx=32768)
check("append ctx", "-c" in c2 and c2[c2.index("-c") + 1] == "32768", c2)
c3 = server.build_command({"name": "y", "start": "x.exe"}, exe="E.exe", model="M", port=9)
check("exe/model/port", c3[0] == "E.exe" and "M" in c3 and c3[-1] == "9", c3)

# 2. brains.yaml 经 manifest 统一解析（server 不自带第二套解析）
_b = server.load_brain()
check("load_brain 委托", _b["endpoint"].startswith("http") and _b["name"] == "deepseek-teacher", _b)

# 3. 放置数学（设计公式的具体数值断言）
v40 = tune.predict_v(40, kv_gb=1.34)
check("V(40,20K)≈0.244s", abs(v40 - 0.244) < 0.02, v40)
check("optimal_g(13.4)==40（设计 §1.4 同值；§1.3 的 41 为约数）", tune.optimal_g(13.4) == 40, tune.optimal_g(13.4))
check("V 单调：g 越大越小", tune.predict_v(44, kv_gb=1.34) < tune.predict_v(20, kv_gb=1.34))
try:
    tune.predict_v(99)
    check("g 越界抛错", False)
except ValueError:
    check("g 越界抛错", True)
v262 = tune.predict_v(40, kv_gb=16.0)
check("V(40,262K)≈0.60s", abs(v262 - 0.603) < 0.03, v262)

# 4. grid 规模可控（一次 sweep 不超过 12 组，避免资源失控）
check("grid 默认<=12 组", len(tune.grid()) <= 12, len(tune.grid()))

# 5. 宿主交互回归（曾因 PATH 无 pwsh 导致 FileNotFoundError）
try:
    from engine.host import run_powershell, pwsh_exe
    _exe = pwsh_exe()
    check("pwsh 可解析", bool(_exe), _exe)
    _out = run_powershell("Write-Output 'ok'")
    check("pwsh 可执行", _out.strip() == "ok", _out)
    _free = server._free_ram_gb()
    check("可用内存读数真实", _free > 0, _free)
except ImportError:
    import host as _host
    check("pwsh 可解析", bool(_host.pwsh_exe()))
    check("可用内存读数真实", server._free_ram_gb() > 0)

# 6. 提交门禁回归（2026-09-30 OOM 教训：35.7/46.8 + 15GB 必爆）
check("35.7/46.8 拒绝", server.fits(35.7, 46.8) is False)
check("25/46.8 放行", server.fits(25.0, 46.8) is True)
check("30.9/46.8 拒绝", server.fits(30.9, 46.8) is False)
# 7. 提交读数回归（转义门：读数必须真实可用，不能回 -1）
_com, _lim = server._commit_state_gb()
check("提交读数真实", _com > 0 and _lim > _com, (_com, _lim))
# 8. sweep 真生效（mock 起停/测量，不起进程；tools 包强制走回退分支）
import types as _t
_calls = {"start": [], "stop": 0}
_real_start, _real_stop = tune.start_server, tune.stop_server
def _fake_start(**kw):
    _calls["start"].append(kw)
    return ("PROC", "http://x")
def _fake_stop(p):
    _calls["stop"] += 1
_fake_ms = _t.ModuleType("measure_speed")
_fake_ms.measure = lambda base, prompt, repeats=2, warmup=1, max_tokens=32: {"decode_tps_p50": 1.5, "prefill_tps_p50": 3.0, "finish_reasons": ["length"]}
_fake_mr = _t.ModuleType("measure_resources")
_fake_mr.snapshot = lambda: {}
class _NoTools(_t.ModuleType):
    def __getattr__(self, name):
        raise ImportError("no tools package in unit test")
_old = {k: sys.modules.get(k) for k in ("tools", "measure_speed", "measure_resources")}
sys.modules["tools"] = _NoTools("tools")
sys.modules["measure_speed"] = _fake_ms
sys.modules["measure_resources"] = _fake_mr
tune.start_server = _fake_start
tune.stop_server = _fake_stop
import tempfile as _tf
_tmpd = _tf.TemporaryDirectory()
_outp = os.path.join(_tmpd.name, "r.json")
try:
    rep = tune.run_sweep([{"ngl": 20, "threads": 6, "ctx": 8192, "ub": 1024}], prompt="p", repeats=1, out=_outp)
finally:
    tune.start_server = _real_start
    tune.stop_server = _real_stop
    for k, v in _old.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v
check("sweep 传配置", _calls["start"] == [{"ngl": 20, "threads": 6, "ctx": 8192, "extra": ("-ub", "1024")}], _calls["start"])
check("sweep 必关服务", _calls["stop"] == 1, _calls["stop"])
check("sweep 出报告", rep["rows"] and rep["rows"][0]["decode_tps_p50"] == 1.5)
check("sweep 落盘", os.path.isfile(_outp) and json.load(open(_outp, encoding="utf-8"))["rows"][0]["cfg"]["ub"] == 1024)
_tmpd.cleanup()
_c = server.build_command({"start": "E.exe -m M"}, extra=("-ub", "1024"))
check("extra 拼装", "-ub" in _c and "1024" in _c, _c)
_g = tune.grid()
check("grid 默认9组envelope内", len(_g) == 9 and all(c["ngl"] <= 24 and c["ctx"] == 8192 for c in _g), len(_g))
# 9. ngl 相关成本门禁（pilot 被拒后标定：旧常量是 ngl41 时代的）
check("need(41)≈16.1保安全线", abs(server.need_commit(41) - 16.1) < 0.05, server.need_commit(41))
check("need(24)≈10.7", abs(server.need_commit(24) - 10.7) < 0.05, server.need_commit(24))
check("need(0)=3.0覆盖2.03实测", server.need_commit(0) == 3.0)
check("need(None)按最坏41", server.need_commit(None) == server.need_commit(41))
check("need_free含系统余量", abs(server.need_free(24) - (server.need_commit(24) + 4.0)) < 1e-9)
check("KV感知c32K加1.5", abs(server.need_commit(24, 32768) - (server.need_commit(24) + 1.5)) < 0.05, server.need_commit(24, 32768))
check("KV默认8192不加", server.need_commit(24, 8192) == server.need_commit(24))
check("旧断言仍成立", server.need_commit(41) == server.need_commit(41, 8192) and server.need_commit(0) == 3.0)
print("---")
if fails:
    print("失败:", fails)
    sys.exit(1)
print("全部通过")
