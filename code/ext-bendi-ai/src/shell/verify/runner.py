# -*- coding: utf-8 -*-
"""闸1/闸2 执行（D2 §2 唯一实现）。
闸1：编译/类型/lint 注册表 + 统一执行（退出码 0 且无错误输出 → VERIFIED）。
闸2：启动服务 + 冒烟（未配置冒烟 → UNRESOLVED，不是跳过）。
"""
import subprocess
import time
import urllib.request

from gate import VERIFIED, FAILED, UNRESOLVED

GATE1_TOOLS = {
    "tsc": ["tsc", "--noEmit"],
    "eslint": ["eslint", "."],
    "cargo-check": ["cargo", "check"],
    "pyright": ["pyright"],
    "go-build": ["go", "build", "./..."],
    "clippy": ["cargo", "clippy"],
}


def _run(argv, timeout=120, cwd=None):
    try:
        p = subprocess.run(argv, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
    except FileNotFoundError:
        return None, "工具缺失: " + argv[0]
    except subprocess.TimeoutExpired:
        return None, "超时 %ss: %s" % (timeout, " ".join(argv))
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _judge(exit_code, output):
    if exit_code is None:
        return UNRESOLVED
    if exit_code != 0:
        return FAILED
    low = (output or "").lower()
    if "error" in low and "0 error" not in low and "0 errors" not in low:
        return FAILED
    return VERIFIED


def run_gate1(checks, timeout=120, cwd=None):
    """checks: [{name, argv:[...]}]。返回 (verdict, raw)。任一 FAILED 即 FAILED；全 UNRESOLVED 即 UNRESOLVED。"""
    if not checks:
        return UNRESOLVED, "未配置闸1检查"
    seen_fail = False
    seen_ok = False
    seen_un = False
    raws = []
    for c in checks:
        code, out = _run(c["argv"], timeout=timeout, cwd=cwd)
        v = _judge(code, out)
        raws.append("[" + c.get("name", "?") + "=" + v + "] " + (out or "")[:2000])
        if v == FAILED:
            seen_fail = True
        elif v == VERIFIED:
            seen_ok = True
        else:
            seen_un = True
    if seen_fail:
        return FAILED, "\n".join(raws)
    if seen_ok and not seen_un:
        return VERIFIED, "\n".join(raws)
    return UNRESOLVED, "\n".join(raws)


def _wait_http(url, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def _http_get(url, timeout=15):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def run_gate2(smoke, timeout=60):
    """smoke: {start: [argv]|None, health_url: str|None, checks: [{name, url, expect}]}。
    未配置 checks → UNRESOLVED。服务起不来/冒烟不符 → FAILED。"""
    if not smoke or not smoke.get("checks"):
        return UNRESOLVED, "未配置冒烟"
    proc = None
    try:
        if smoke.get("start"):
            try:
                proc = subprocess.Popen(
                    smoke["start"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except FileNotFoundError:
                return UNRESOLVED, "启动命令缺失: " + str(smoke["start"][0])
            health = smoke.get("health_url")
            if health and not _wait_http(health, timeout=timeout):
                return FAILED, "服务未起来: " + health
        bad = []
        raws = []
        for c in smoke["checks"]:
            try:
                body = _http_get(c["url"], timeout=c.get("timeout_s", 15))
            except Exception as e:
                bad.append(c.get("name", "?") + " 请求失败")
                raws.append("[" + c.get("name", "?") + "] 请求失败: " + str(e)[:300])
                continue
            exp = c.get("expect", "")
            raws.append("[" + c.get("name", "?") + "] 返回 " + str(len(body)) + " 字符")
            if exp and exp not in body:
                bad.append(c.get("name", "?") + " 不符预期")
        if bad:
            return FAILED, "; ".join(bad) + "\n" + "\n".join(raws)
        return VERIFIED, "\n".join(raws)
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
