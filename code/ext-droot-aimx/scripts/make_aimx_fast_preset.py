from pathlib import Path
import shutil


src = Path(r"C:\Users\<user>\.dsh\.agent-presets\xm-work")
dst = Path(r"C:\Users\<user>\.dsh\.agent-presets\aimx-fast")
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)

p = dst / "agent.cordis.yml"
lines = p.read_text(encoding="utf-8-sig").splitlines()
blocks = []
start = None
for i, line in enumerate(lines):
    if line.startswith("- id:"):
        if start is not None:
            blocks.append(lines[start:i])
        start = i
if start is not None:
    blocks.append(lines[start:])

drop = {"tool-jobs", "command-goal", "tool-goal", "planning", "delegation", "tool-todo", "mcp-codebase-memory"}
keep = []
for block in blocks:
    ident = block[0][5:].strip()
    if ident in drop:
        continue
    if ident == "persona":
        block = [
            "- id: persona",
            "  name: '@deepseek-ai/dsh-persona'",
            "  config:",
            "    text: |-",
            "      You are a local coding agent powered by the {{model}} model, running in {{cwd}}.",
            "      Use the available filesystem, PowerShell, search, web, and skill tools to complete the user's task.",
            "      Keep prompts and tool output compact. Read relevant files first, make the smallest safe change, and report concrete results.",
        ]
    if ident == "agent-instructions":
        block = [
            "- id: agent-instructions",
            "  name: '@deepseek-ai/dsh-agent-instructions'",
            "  config:",
            "    maxBytes: 8192",
        ]
    keep.append(block)

out = []
for j, block in enumerate(keep):
    if j:
        out.append("")
    out.extend(block)
p.write_text("\n".join(out) + "\n", encoding="utf-8")
(dst / "preset.yml").write_text(
    "name: AIMX 本地快速模式\n"
    "description: 面向本地 Nex GPU 推理的轻量 DSH preset，保留文件、搜索、PowerShell、网页和技能工具，减少委托、规划、目标、作业和大型代码索引工具的首轮提示开销。\n",
    encoding="utf-8",
)
print("created", dst)
print("bytes", p.stat().st_size)
print("blocks", [b[0][5:].strip() for b in keep])
