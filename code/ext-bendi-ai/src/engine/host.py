# -*- coding: utf-8 -*-
"""宿主机交互（唯一实现）。
规则：任何需要起 pwsh 子进程的地方都走 run_powershell，禁止各处手写 subprocess.run(["pwsh", ...])。
背景：pwsh 不一定在子进程 PATH 里（实测 FileNotFoundError），此处做唯一解析。
"""
import os
import shutil
import subprocess


def pwsh_exe():
    cands = [
        shutil.which("pwsh"),
        r"C:\Program Files\PowerShell\7\pwsh.exe",
        r"C:\Program Files (x86)\PowerShell\7\pwsh.exe",
        "powershell",
    ]
    for c in cands:
        if not c:
            continue
        if os.path.isabs(c):
            if os.path.isfile(c):
                return c
        elif shutil.which(c):
            return c
    raise FileNotFoundError("找不到 pwsh/powershell 可执行文件")


_EXE = None


def run_powershell(script, timeout=90):
    global _EXE
    if _EXE is None:
        _EXE = pwsh_exe()
    out = subprocess.run([_EXE, "-NoProfile", "-Command", script],
                         capture_output=True, text=True, timeout=timeout)
    return out.stdout.strip()
