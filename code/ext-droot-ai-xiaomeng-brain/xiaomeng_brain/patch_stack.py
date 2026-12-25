# -*- coding: utf-8 -*-
"""把 exe 的 PE 头 SizeOfStackReserve 改为 8MB，验证栈溢出假设"""
import struct, os, shutil

def patch_stack(path, new_reserve=8*1024*1024):
    with open(path, 'r+b') as f:
        data = f.read(4096)
        pe_off = struct.unpack_from('<I', data, 0x3C)[0]
        magic = struct.unpack_from('<H', data, pe_off+24)[0]
        is_64 = (magic == 0x20B)
        opt_off = pe_off + 24
        off = opt_off + (0x48 if is_64 else 0x44)
        old = struct.unpack_from('<Q' if is_64 else '<I', data, off)[0]
        f.seek(off)
        f.write(struct.pack('<Q' if is_64 else '<I', new_reserve))
        print(f'{os.path.basename(path)}: stack_reserve {old} -> {new_reserve}')

# 复制一份再改
src_dir = r'D:\ai\xiaomeng_brain\llama-b10285-cpu'
dst_dir = r'D:\ai\xiaomeng_brain\llama-b10285-stack8'
if os.path.exists(dst_dir):
    shutil.rmtree(dst_dir)
shutil.copytree(src_dir, dst_dir)
for exe in ['llama-cli.exe', 'llama-server.exe', 'llama-bench.exe', 'llama-qwen2vl-cli.exe', 'llama-imatrix.exe']:
    p = os.path.join(dst_dir, exe)
    if os.path.exists(p):
        patch_stack(p)
print('DONE')
