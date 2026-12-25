"""图纸一致性自检：代码块语法 + 关键块可运行性（不训练）。

- 读 D:\\闭环\\CLOSED_LOOP_BLUEPRINT.md
- 每个 ```python 块：ast.parse；含 def/class/@dataclass 的块 exec 进同一命名空间
- 用命名空间里的 Cfg + DigitalNeuralLife + 模块函数跑 8 tick 小世界，断言有限且不变式成立
输出：PASS/FAIL，写入同目录 check_blueprint.log
"""
import ast
import pathlib
import re
import sys

import numpy as np

DOC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(r"D:\闭环\CLOSED_LOOP_BLUEPRINT.md")
LOG = DOC.with_name("check_" + DOC.stem + ".log")
text = DOC.read_text(encoding="utf-8")

results = []


def rec(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# 1) 语法
blocks = re.findall(r"```python\n(.*?)```", text, re.S)
syn_ok = True
for i, b in enumerate(blocks):
    try:
        ast.parse(b)
    except SyntaxError as ex:
        syn_ok = False
        rec(f"code block {i+1} syntax", False, f"line {ex.lineno}: {ex.msg}")
rec("全部 python 代码块 ast.parse", syn_ok, f"blocks={len(blocks)}")

# 2) 结构
heads = re.findall(r"^#{1,3} (.+)$", text, re.M)
rec("标题结构", len(heads) >= 8 and "7. 闭环总装" in text and "9.1 训练前集中验收" in text,
    f"headings={len(heads)}")

# 3) 关键块可运行性
ns = {}
exec_ok = True
for i, b in enumerate(blocks):
    if ("def " in b) or ("class " in b) or ("@dataclass" in b):
        try:
            exec(compile(b, f"<doc_block_{i+1}>", "exec"), ns)
        except Exception as ex:  # noqa: BLE001
            exec_ok = False
            rec(f"exec block {i+1}", False, f"{type(ex).__name__}: {ex}")
if exec_ok:
    rec("关键块 exec 无异常", True, f"exec 块数={sum(1 for b in blocks if 'def ' in b or 'class ' in b or '@dataclass' in b)}")

# 4) 小世界 8 tick
try:
    Cfg = ns["Cfg"]
    DNL = ns["DigitalNeuralLife"]
    cfg = Cfg(n_mat=32)
    rng = np.random.default_rng(7)
    x0 = rng.uniform(0, 4, (32, 2))
    e0 = rng.uniform(2, 6, 32)
    life = DNL(cfg, x0, e0, rng=rng)
    for t in range(8):
        L = life.step()
    finite = all(np.all(np.isfinite(a)) for a in [life.e, life.D, life.H, life.x])
    inv = (np.max(np.abs(life.H)) <= 1.0 + 1e-9 and np.all(life.e >= -1e-12)
           and np.all(life.polar_m + 1e-12 >= np.linalg.norm(life.polar_p, axis=1)))
    rec("小世界 8 tick 运行（有限 + I1/I3）", finite and inv,
        f"L_last={float(np.mean(L)):.5f}, max|H|={np.max(np.abs(life.H)):.5f}, min_e={life.e.min():.4f}")
except Exception as ex:  # noqa: BLE001
    rec("小世界 8 tick 运行", False, f"{type(ex).__name__}: {ex}")

all_ok = all(r["ok"] for r in results)
with open(r"D:\闭环\_verify\check_blueprint.log", "w", encoding="utf-8") as f:
    f.write("\n".join(f"{'PASS' if r['ok'] else 'FAIL'} | {r['check']} | {r['detail']}" for r in results))
print(f"\n== SUMMARY == checks={len(results)} pass={sum(r['ok'] for r in results)} all_ok={all_ok}")
sys.exit(0 if all_ok else 1)
