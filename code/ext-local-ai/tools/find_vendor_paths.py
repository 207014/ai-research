# -*- coding: utf-8 -*-
"""发现：来源登记.md 里所有待复制文件的确切路径与大小"""
from pathlib import Path
targets = {
  "S2 小梦2": [
    ("C:/AI/小梦2/src/xiaomeng/neural/event_slicer.py", "BOCPD 主件"),
    ("C:/AI/小梦2/src/xiaomeng/neural/precision.py", "精度跟踪器"),
    ("C:/AI/小梦2/src/xiaomeng/learning/hypothesis_competition.py", "贝叶斯后验主件"),
    ("C:/AI/小梦2/src/xiaomeng/neural/dual_prediction.py", "贝叶斯依赖"),
    ("C:/AI/小梦2/src/xiaomeng/core/action_identity.py", "因果身份"),
    ("C:/AI/小梦2/src/xiaomeng/neural/action_parameters.py", "贝叶斯依赖"),
    ("C:/AI/小梦2/src/xiaomeng/modalities/vision/observation_encoding.py", "贝叶斯依赖(视觉耦合)"),
    ("C:/AI/小梦2/src/xiaomeng/core/declared_identity.py", "声明身份"),
    ("C:/AI/小梦2/src/xiaomeng/modalities/vision/learner.py", "贝叶斯依赖(视觉耦合)"),
    ("C:/AI/小梦2/src/xiaomeng/core/workspace.py", "工作区打分"),
  ],
  "S3 小梦成品": [
    ("C:/AI/xiaomeng成品/实现/lm_model.py", "MTP+推测解码"),
    ("C:/AI/xiaomeng成品/实现/memory.py", "记忆三层栈"),
    ("C:/AI/xiaomeng成品/实现/knowledge_retriever.py", "检索"),
    ("C:/AI/xiaomeng成品/实现/schema_lib.py", "图式"),
    ("C:/AI/xiaomeng成品/实现/experience_store.py", "经验库"),
    ("C:/AI/xiaomeng成品/实现/adversarial_defense.py", "J40 置信度门控"),
    ("C:/AI/xiaomeng成品/实现/resource_arbiter.py", "显存仲裁器"),
    ("C:/AI/xiaomeng成品/实现/causal_learning.py", "贝叶斯置信度"),
    ("C:/AI/xiaomeng成品/实现/meta_learner.py", "Beta 增量"),
    ("C:/AI/xiaomeng成品/实现/int4_quant.py", "int4 量化"),
  ],
  "S4 aimx": [
    ("D:/aimx/runtime/warm_nex_prefix.py", "前缀预热"),
    ("D:/aimx/runtime/nex_memory_gateway.py", "上下文预算网关"),
    ("D:/aimx/runtime/nex_fusion.py", "原子 promote"),
  ],
  "S5 NexModels": [
    ("D:/NexModels/kv_page_store.py", "KV 分页"),
    ("D:/NexModels/kv_runtime_executor.py", "KV 执行器"),
    ("D:/NexModels/kv_page_fault_contract.py", "页故障契约"),
  ],
  "S7 archive": [
    ("C:/AI/archive/llm_endpoint_verify/REPORT.md", "验证方法论"),
    ("C:/AI/archive/gpu_mt_verify/REPORT.md", "验证方法论"),
    ("C:/AI/archive/offline_nmt_verify/report/REPORT.md", "验证方法论"),
  ],
}
import os
missing = []
for grp, items in targets.items():
    print("=== %s ===" % grp)
    for p, note in items:
        f = Path(p)
        if f.exists():
            print("   ✔ %8.1f KB  %s" % (f.stat().st_size/1024, p))
        else:
            print("   ✘ 缺失       %s" % p)
            missing.append(p)
print()
print("缺失文件数:", len(missing))

# 找 checkpoint_mgr 与 NexModels 的分页文件（路径未知的）
print()
print("=== 路径未知项搜索 ===")
import glob
cands = []
for pat in ("D:/NexModels/**/kv_page*.py", "D:/NexModels/**/*pager*.py", "D:/NexModels/**/*paged*.py",
            "C:/AI/xiaomeng成品/**/checkpoint*.py", "C:/AI/xiaomeng成品/**/*checkpoint*",
            "D:/NexModels/**/*.comp"):
    cands += glob.glob(pat, recursive=True)
seen = set()
for c in sorted(cands):
    key = c.split("\\")[-1]
    if key in seen: continue
    seen.add(key)
    try: print("   %8.1f KB  %s" % (os.path.getsize(c)/1024, c))
    except Exception: pass
