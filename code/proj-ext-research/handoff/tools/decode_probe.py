"""Turn the \\uXXXX escapes in a probe output file into readable UTF-8, so Chinese can be read directly.
Usage: python -I decode_probe.py <in.txt> <out.txt>"""
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8", errors="replace").read()
s = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), s)
open(dst, "w", encoding="utf-8").write(s)
print("lines:", len(s.splitlines()), "->", dst)
