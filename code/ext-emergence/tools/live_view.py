"""启动数字生命单窗口中文观察器。

用法（D:\智能涌现）：
    .\.venv-gpu\Scripts\python.exe tools\live_view.py

观察器本身不运行 GPU 模拟，只读取 results/live 下的低频观察快照。
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alife.gpu.live_view import run_live_view  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="数字生命培养皿单窗口中文观察器")
    ap.add_argument("--root", default="results/live", help="观察快照根目录")
    args = ap.parse_args()
    run_live_view(preview_root=args.root)


if __name__ == "__main__":
    main()
