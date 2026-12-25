# -*- coding: utf-8 -*-
"""vendor 复制：按来源登记.md 把零件复制进 C:/bendiAI/src/vendor/
规则：源只读；保留原相对路径；写 MANIFEST 清单；不建副本"""
import shutil, hashlib, datetime
from pathlib import Path

DST = Path("C:/bendiAI/src/vendor")
COPY = []   # (src, dst_rel, note)

# ---- S2 小梦2（保留相对路径）----
S2 = Path("C:/AI/小梦2/src/xiaomeng")
for rel in ["neural/event_slicer.py", "neural/precision.py", "learning/hypothesis_competition.py",
            "neural/dual_prediction.py", "core/action_identity.py", "neural/action_parameters.py",
            "modalities/vision/observation_encoding.py", "core/declared_identity.py",
            "modalities/vision/learner.py", "core/workspace.py"]:
    COPY.append((S2 / rel, "s2/xiaomeng/" + rel, "S2"))

# ---- S3 小梦成品 ----
S3 = Path("C:/AI/xiaomeng成品/实现")
for fn in ["lm_model.py", "memory.py", "knowledge_retriever.py", "schema_lib.py",
           "experience_store.py", "adversarial_defense.py", "resource_arbiter.py",
           "causal_learning.py", "meta_learner.py", "int4_quant.py", "checkpoint_mgr.py"]:
    COPY.append((S3 / fn, "s3/" + fn, "S3"))

# ---- S4 aimx ----
for fn in ["warm_nex_prefix.py", "nex_memory_gateway.py", "nex_fusion.py"]:
    COPY.append((Path("D:/aimx/runtime") / fn, "s4/" + fn, "S4"))
for fn in ["aimx-llamacpp-uncommitted.patch", "aimx-llamacpp-HEAD.txt", "aimx-llamacpp-status.txt"]:
    COPY.append((Path("C:/本地AI/patches") / fn, "s4/" + fn, "S4"))

# ---- S5 NexModels ----
S5T = Path("D:/NexModels/research/mimo-v2.6/tools")
for fn in ["kv_page_store.py", "kv_runtime_executor.py", "kv_page_fault_contract.py"]:
    COPY.append((S5T / fn, "s5/tools/" + fn, "S5"))
S5E = Path("D:/NexModels/research/mimo-v2.6/exact-runtime-prototype")
for f in sorted(S5E.glob("*.comp")) + sorted(S5E.glob("*.spv")):
    COPY.append((f, "s5/shaders/" + f.name, "S5"))
for fn in ["exact_runtime.py"]:
    COPY.append((S5E / fn, "s5/shaders/" + fn, "S5"))

# ---- S7 archive（找每个目录里的 REPORT 主文件）----
ARCH = Path("C:/本地AI/archive")
s7_hits = []
for d in ARCH.iterdir():
    if not d.is_dir(): continue
    for cand in sorted(d.rglob("REPORT.md")) + sorted(d.rglob("REPORT.txt")) + sorted(d.rglob("report.md")):
        s7_hits.append(cand)
    if not [x for x in s7_hits if str(x).startswith(str(d))]:
        mds = sorted(d.rglob("*.md"))
        if mds: s7_hits.append(mds[0])
for f in s7_hits:
    COPY.append((f, "s7/" + f.parent.name + "/" + f.name, "S7"))

# ---- 执行 ----
missing = []
manifest = ["vendor 复制清单 · 生成于 " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "规则：源只读 · 目标 src/vendor/ · 原始内容未改（改造点统一为 无，脱耦在 D6 做）", ""]
copied = 0
for src, rel, grp in COPY:
    if not src.exists():
        missing.append(str(src)); continue
    dst = DST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    h = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    sz = src.stat().st_size
    manifest.append("%-40s %8.1f KB  %s  <-  %s" % (rel, sz/1024, h, src))
    copied += 1
(DST / "MANIFEST.txt").write_text("\n".join(manifest), encoding="utf-8")
print("复制完成：%d 个文件" % copied)
print("缺失：%d 个" % len(missing))
for m in missing: print("   ✘", m)
print("清单：src/vendor/MANIFEST.txt")
