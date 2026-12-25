# -*- coding: utf-8 -*-
"""资源测量（D8 口径唯一实现）。
显存峰值走 GPU 计数器；内存看进程 working set；CPU 看占用核数。
"""
try:
    from engine.host import run_powershell as _pwsh
except ImportError:
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src", "engine"))
    from host import run_powershell as _pwsh


def gpu_dedicated_gb():
    txt = _pwsh("(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | Where-Object {$_.CookedValue -gt 1GB} | ForEach-Object {[math]::Round($_.CookedValue/1GB,2)}")
    vals = []
    for line in txt.splitlines():
        try:
            vals.append(float(line.strip()))
        except ValueError:
            pass
    return vals


def free_ram_gb():
    txt = _pwsh("[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB/1024,1)")
    try:
        return float(txt.strip().split()[0])
    except ValueError:
        return -1.0


def proc_workingset_gb(name):
    txt = _pwsh("Get-Process -Name '%s' -ErrorAction SilentlyContinue | ForEach-Object {[math]::Round($_.WorkingSet64/1GB,2)}" % name)
    vals = []
    for line in txt.splitlines():
        try:
            vals.append(float(line.strip()))
        except ValueError:
            pass
    return vals


def snapshot():
    return {
        "gpu_dedicated_gb": gpu_dedicated_gb(),
        "free_ram_gb": free_ram_gb(),
        "llama_workingset_gb": proc_workingset_gb("llama*"),
    }
