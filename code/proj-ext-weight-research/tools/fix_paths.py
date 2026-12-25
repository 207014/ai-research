# Fix evidence output paths: tmp -> 权重研究/evidence (survive tmp cleanup).
# Also fix sys.path imports: tmp/qwen4 -> 权重研究/tools.
import os, re, glob
TOOLS = r"C:\权重研究\tools"
changed = []
for fp in glob.glob(os.path.join(TOOLS, "*.py")):
    if os.path.basename(fp) == "fix_paths.py":
        continue
    s = open(fp, encoding="utf-8").read()
    orig = s
    # sys.path.insert(0, r"C:\tmp\qwen4")  -> tools (import psi_compiler etc.)
    s = s.replace(r'sys.path.insert(0, r"C:\tmp\qwen4")', r'sys.path.insert(0, r"C:\权重研究\tools")')
    s = s.replace(r"sys.path.insert(0, r'C:\tmp\qwen4')", r"sys.path.insert(0, r'C:\权重研究\tools')")
    # OUT = r"C:\tmp\qwen4\<sub>" -> evidence\<sub>
    s = s.replace(r"C:\tmp\qwen4\\", r"C:\权重研究\evidence\\")
    # also handle any remaining C:\tmp\qwen4 (no sub) used as path base
    s = s.replace(r"C:\tmp\qwen4", r"C:\权重研究\evidence")
    if s != orig:
        open(fp, "w", encoding="utf-8").write(s)
        changed.append(os.path.basename(fp))
print(f"fixed {len(changed)} scripts:")
for c in changed:
    print(" ", c)
# verify no tmp output paths remain
remain = []
for fp in glob.glob(os.path.join(TOOLS, "*.py")):
    s = open(fp, encoding="utf-8").read()
    if r"C:\tmp\qwen4" in s:
        remain.append(os.path.basename(fp))
print("remaining tmp refs:", remain)