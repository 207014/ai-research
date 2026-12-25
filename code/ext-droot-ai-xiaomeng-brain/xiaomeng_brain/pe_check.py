import struct, os

def pe_stack_size(path):
    with open(path, 'rb') as f:
        data = f.read(4096)
    if data[:2] != b'MZ':
        return None
    pe_off = struct.unpack_from('<I', data, 0x3C)[0]
    if data[pe_off:pe_off+4] != b'PE\0\0':
        return None
    magic = struct.unpack_from('<H', data, pe_off+24)[0]  # OptionalHeader magic
    is_64 = (magic == 0x20B)
    opt_off = pe_off + 24
    # SizeOfStackReserve: PE32+ offset 0x48 from opt header start; PE32 offset 0x44
    off = opt_off + (0x48 if is_64 else 0x44)
    stack_reserve = struct.unpack_from('<Q' if is_64 else '<I', data, off)[0]
    commit_off = off + (8 if is_64 else 4)
    stack_commit = struct.unpack_from('<Q' if is_64 else '<I', data, commit_off)[0]
    return is_64, stack_reserve, stack_commit

for f in ['llama-cli.exe', 'llama-server.exe', 'llama-bench.exe']:
    p = os.path.join(r'D:\ai\xiaomeng_brain\llama-b10285-cpu', f)
    r = pe_stack_size(p)
    print(f'{f}: is64={r[0]} stack_reserve={r[1]} ({r[1]/1048576:.1f}MB) stack_commit={r[2]}')

# 对比 b5534
p2 = r'D:\models\llama.cpp\b5534\llama-cli.exe'
if os.path.exists(p2):
    r2 = pe_stack_size(p2)
    print(f'b5534 cli: is64={r2[0]} stack_reserve={r2[1]} ({r2[1]/1048576:.1f}MB)')
