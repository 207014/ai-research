# -*- coding: utf-8 -*-
"""
崩溃转储栈回溯分析 v3
上下文用文件偏移(Rva)读取，栈内存用虚拟地址段读取
"""
import struct
from minidump.minidumpfile import MinidumpFile

DMP = r"D:\ai\xiaomeng_brain\dumps\llama-cli.exe_260806_005904.dmp"
md = MinidumpFile.parse(DMP)

# 模块表
mods = []
for m in md.modules.modules:
    try:
        mods.append((m.baseaddress, m.size, m.name))
    except Exception:
        pass
mods.sort()

# 内存段
segs = md.memory_segments_64.memory_segments

f = open(DMP, "rb")

def read_rva(rva, size):
    f.seek(rva)
    return f.read(size)

def read_mem(addr, size):
    """按虚拟地址读取内存（用文件句柄直接读）"""
    for s in segs:
        if s.start_virtual_address <= addr < s.end_virtual_address:
            off = addr - s.start_virtual_address
            want = min(size, s.size - off)
            f.seek(s.start_file_address + off)
            return f.read(want)
    return None

def resolve(addr):
    for base, size, name in mods:
        if base <= addr < base + size:
            return name.split("\\")[-1], addr - base
    return None, addr

# ===== 崩溃线程 =====
tid = 0x4D6B4
for t in md.threads.threads:
    if t.ThreadId == tid:
        ctx = t.ThreadContext
        ctx_data = read_rva(ctx.Rva, ctx.DataSize)
        break

rip = struct.unpack("<Q", ctx_data[248:256])[0]
rsp = struct.unpack("<Q", ctx_data[152:160])[0]
rbp = struct.unpack("<Q", ctx_data[160:168])[0]
rax = struct.unpack("<Q", ctx_data[120:128])[0]
rcx = struct.unpack("<Q", ctx_data[128:136])[0]
rdx = struct.unpack("<Q", ctx_data[136:144])[0]

print("=" * 70)
print("崩溃线程 0x%X" % tid)
nm, rel = resolve(rip)
print("RIP=0x%X %s+0x%X" % (rip, nm, rel))
print("RSP=0x%X  RBP=0x%X" % (rsp, rbp))
print("RAX=0x%X RCX=0x%X RDX=0x%X" % (rax, rcx, rdx))
print("=" * 70)

# ===== 栈回溯 =====
stack_data = read_mem(rsp & ~0xF, 0x20000)
if stack_data:
    print("\n=== 栈上返回地址链（跳过系统层）===")
    seen = set()
    for off in range(0, len(stack_data) - 8, 8):
        val = struct.unpack("<Q", stack_data[off:off+8])[0]
        name, rel = resolve(val)
        if name and rel < 0x2000000 and not name.startswith(("KERNEL32", "ntdll", "KERNELBASE", "user32", "gdi32", "combase", "win32u", "ucrtbase", "msvcrt", "msvcp", "VCRUNTIME", "advapi32", "rpcrt4", "sechost", "crypt32", "bcrypt", "SHCore", "shell32", "imm32", "mswsock", "ws2_32", "psapi", "kernel.appcore", "WinTypes", "msvcp_win", "gdi32full")):
            key = (name, rel // 64)
            if key in seen:
                continue
            seen.add(key)
            print("  RSP+0x%04X: %s+0x%X" % (off, name, rel))
else:
    print("FAIL: cannot read stack")

# ===== 全部线程 =====
print("\n=== 全部线程 ===")
for t in md.threads.threads:
    tc = read_rva(t.ThreadContext.Rva, t.ThreadContext.DataSize)
    if tc and len(tc) >= 256:
        t_rip = struct.unpack("<Q", tc[248:256])[0]
        t_rsp = struct.unpack("<Q", tc[152:160])[0]
        nm, rel = resolve(t_rip)
        print("  TID 0x%X: %s+0x%X (RSP=0x%X)" % (t.ThreadId, nm, rel, t_rsp))
    else:
        print("  TID 0x%X: (no ctx)" % t.ThreadId)
f.close()
