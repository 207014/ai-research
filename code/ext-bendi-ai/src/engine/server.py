# -*- coding: utf-8 -*-
"""llama-server 进程管理（唯一实现）。
配置唯一来源：config/brains.yaml（D9）。资源红线在此处强制执行。
"""
import os
import time
import urllib.request
import json

try:
    from .host import run_powershell
except ImportError:
    from host import run_powershell

try:
    from adapter.manifest import load_registry
except ImportError:
    import sys as _sys2
    _sys2.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    from adapter.manifest import load_registry

# 项目根 = src/engine/ 上三级（树结构固定；单测用真实 brains.yaml 覆盖此假设）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "brains.yaml")

MIN_FREE_RAM_GB = 4.0
NEED_BASE_GB = 3.0  # ngl=0 实测约 2GB 私有，+1GB 余量
NEED_PER_LAYER_GB = 0.32  # 每层实测约 0.28GB，+余量（ngl41 时 need=16.1，与旧常量一致保安全线）


KV_PER_TOKEN_B = 65536  # 混合结构实测 64KiB/token（仅 16 层全注意力存全量 KV，省 4×）


def need_commit(ngl=None, ctx=8192):
    """纯函数：提交需求 = 3.0 + 0.32×ngl + 超出 0.5GB 的 KV。未知按最坏算。"""
    g = 41 if ngl is None else ngl
    kv_extra = max(0.0, (ctx or 8192) * KV_PER_TOKEN_B / (1024 ** 3) - 0.5)
    return NEED_BASE_GB + NEED_PER_LAYER_GB * g + kv_extra


def need_free(ngl=None, ctx=None):
    """纯函数：可用内存需求（私有需求 + 系统余量）。"""
    return need_commit(ngl, ctx if ctx is not None else 8192) + MIN_FREE_RAM_GB


def load_brain(name=None, path=CONFIG_PATH):
    registry, current = load_registry(path)
    if name is None:
        name = current
    if name not in registry:
        raise KeyError("unknown brain: " + str(name))
    m = registry[name]
    return {"name": m.name, "endpoint": m.endpoint,
            "start": (m.extra or {}).get("start", ""),
            "fallback_to": m.fallback_to}


def build_command(brain, exe=None, model=None, ngl=None, threads=None,
                  ctx=None, port=None, extra=()):
    """纯函数：由配置拼出启动命令（可单测，不启动进程）。"""
    parts = (brain.get("start") or "").split()
    if exe:
        parts[0] = exe
    if model:
        i = parts.index("-m") + 1 if "-m" in parts else None
        if i is not None and i < len(parts):
            parts[i] = model
    if model is not None and "-m" not in parts:
        parts += ["-m", model]
    def setflag(flag, val):
        if val is None:
            return
        if flag in parts:
            parts[parts.index(flag) + 1] = str(val)
        else:
            parts.append(flag)
            parts.append(str(val))
    setflag("-ngl", ngl)
    setflag("-t", threads)
    setflag("-c", ctx)
    setflag("--port", port)
    parts += list(extra)
    return parts


def _free_ram_gb():
    try:
        txt = run_powershell(
            "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory")
        kb = float(txt.strip().split()[0])
        return kb / (1024 * 1024)
    except Exception:
        return -1.0


def _commit_state_gb():
    try:
        a = run_powershell("(New-Object Diagnostics.PerformanceCounter('Memory','Committed Bytes')).NextValue()")
        b = run_powershell("(New-Object Diagnostics.PerformanceCounter('Memory','Commit Limit')).NextValue()")
        return float(a.strip().split()[0]) / 1024 ** 3, float(b.strip().split()[0]) / 1024 ** 3
    except Exception:
        return -1.0, -1.0


def fits(committed_gb, limit_gb, need_gb=None):
    if need_gb is None:
        need_gb = need_commit(None)
    return committed_gb + need_gb < limit_gb


def start_server(brain_name=None, check_resources=True, ngl=None, threads=None,
                 ctx=None, extra=()):
    """启动 server；资源不足直接拒绝（红线），不启动。返回 (proc, base_url)。"""
    if check_resources:
        need_c = need_commit(ngl, ctx)
        need_f = need_free(ngl, ctx)
        free = _free_ram_gb()
        if 0 <= free < need_f:
            raise RuntimeError(
                "可用内存 %.1f GB 不足：ngl=%s 需约 %.1f GB 空闲（含 %.1f GB 余量）" % (free, ngl, need_f, MIN_FREE_RAM_GB))
        com, lim = _commit_state_gb()
        if com >= 0 and not fits(com, lim, need_c):
            raise RuntimeError(
                "已提交 %.1f/%.1f GB：ngl=%s 再加约 %.1f GB 会超限，拒绝启动" % (com, lim, ngl, need_c))
    brain = load_brain(brain_name)
    cmd = build_command(brain, ngl=ngl, threads=threads, ctx=ctx, extra=extra)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = brain.get("endpoint", "http://127.0.0.1:18080/v1").rsplit("/v1", 1)[0]
    deadline = time.time() + 300
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=10) as r:
                if r.status == 200:
                    return proc, base
        except Exception as e:
            last = e
        if proc.poll() is not None:
            raise RuntimeError("server 进程已退出，启动失败")
        time.sleep(5)
    proc.terminate()
    raise RuntimeError("server 300 秒内未就绪: " + str(last))


def stop_server(proc):
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
