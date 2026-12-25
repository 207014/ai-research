import os
TOOLS = r"C:\权重研究\tools"
MARKERS = {
    "grok_program.py": "# [grok线 v1] 早期程序提取；已被 grok_permodel_edit.py (v3定案) 取代",
    "grok_lang_demo.py": "# [grok线 v2] 语言演示；已被 grok_permodel_edit.py (v3定案) 取代",
    "grok_permodel_edit.py": "# [grok线 v3 定案] per-model targeted 编辑（多种子边界坐实）",
    "qwen_longctx.py": "# [长上下文 小模型Qwen2.5 基线] needle测试",
    "qwen_longctx_fix.py": "# [长上下文 小模型 压缩修复] 语义压缩降稀释",
    "qwen_longctx_surgery.py": "# [长上下文 小模型 锐化手术] 失败记录（全局锐化搞坏模型）",
    "qwen4_longctx.py": "# [长上下文 大模型Qwen4 基线] needle测试",
    "qwen4_longctx_fix.py": "# [长上下文 大模型 压缩修复 定案]",
    "psi_speak.py": "# [会说 v1] 8类别；已被 psi_speak2.py (v2 18类别) 扩展",
    "psi_speak2.py": "# [会说 v2 定案] 18类别+富生成",
    "psi_dialogue.py": "# [对话 v1] 规则意图；psi_dialogue2.py 是归纳电路自由理解版",
    "psi_dialogue2.py": "# [对话 v2] 归纳头驱动自由理解",
}
n = 0
for fn, mark in MARKERS.items():
    fp = os.path.join(TOOLS, fn)
    if not os.path.exists(fp):
        continue
    s = open(fp, encoding="utf-8").read()
    if mark in s:
        continue
    open(fp, "w", encoding="utf-8").write(mark + "\n" + s)
    n += 1
print(f"added {n} generation markers")