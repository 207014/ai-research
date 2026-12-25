# -*- coding: utf-8 -*-
"""用 Toolhelp32 枚举 llama 进程加载的所有 DLL，找非系统注入"""
import subprocess, time, ctypes
from ctypes import wintypes

TH32CS_SNAPMODULE = 0x00000008
TH32CS_SNAPMODULE32 = 0x00000010

class MODULEENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("th32ModuleID", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("GlblcntUsage", wintypes.DWORD),
        ("ProccntUsage", wintypes.DWORD),
        ("modBaseAddr", ctypes.POINTER(ctypes.c_byte)),
        ("modBaseSize", wintypes.DWORD),
        ("hModule", wintypes.HMODULE),
        ("szModule", ctypes.c_wchar * 256),
        ("szExePath", ctypes.c_wchar * 260),
    ]

kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
CreateToolhelp32Snapshot = kernel32.CreateToolhelp32Snapshot
CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
CreateToolhelp32Snapshot.restype = wintypes.HANDLE
Module32FirstW = kernel32.Module32FirstW
Module32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MODULEENTRY32W)]
Module32FirstW.restype = wintypes.BOOL
Module32NextW = kernel32.Module32NextW
Module32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MODULEENTRY32W)]
Module32NextW.restype = wintypes.BOOL
CloseHandle = kernel32.CloseHandle

def enum_modules(pid):
    snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)
    if snap == wintypes.HANDLE(-1).value or not snap:
        return []
    me = MODULEENTRY32W()
    me.dwSize = ctypes.sizeof(MODULEENTRY32W)
    mods = []
    if Module32FirstW(snap, ctypes.byref(me)):
        mods.append((me.szModule, me.szExePath))
        while Module32NextW(snap, ctypes.byref(me)):
            mods.append((me.szModule, me.szExePath))
    CloseHandle(snap)
    return mods

CLI = r'D:\ai\xiaomeng_brain\llama-b10285-cpu\llama-cli.exe'
MODEL = r'D:\ai\xiaomeng_brain\models\qwen2.5-0.5b-q4_k_m.gguf'

p = subprocess.Popen([CLI, '-m', MODEL, '-p', 'Hi', '-n', '8', '-t', '4'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.30)
pid = p.pid
print(f'PID={pid}')
mods = enum_modules(pid)
print(f'共加载 {len(mods)} 个模块')
print('=== 非系统 DLL（可疑注入）===')
sysdir = r'C:\Windows'
for name, path in mods:
    lp = (path or '').lower()
    if 'windows' not in lp and 'system32' not in lp and 'microsoft' not in lp:
        print(f'  {name} -> {path}')
    else:
        # 高亮非标准 Windows 路径
        pass
print('=== 完整列表（简）===')
for name, path in mods:
    print(f'  {name}')
try:
    p.terminate()
except Exception:
    pass
