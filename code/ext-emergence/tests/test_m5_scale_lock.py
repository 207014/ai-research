"""Process-level lock regression for official M5 scale runners."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from tools.m5_scale_run import _exclusive_run_lock


def test_exclusive_run_lock_rejects_concurrent_writer_and_recovers_after_exit(tmp_path: Path) -> None:
    out_dir = tmp_path / "screen"
    ready = tmp_path / "ready.txt"
    code = (
        "from pathlib import Path; import sys,time; "
        "from tools.m5_scale_run import _exclusive_run_lock; "
        "lock=_exclusive_run_lock(sys.argv[1]); lock.__enter__(); "
        "Path(sys.argv[2]).write_text('ready', encoding='utf-8'); "
        "time.sleep(2.0); lock.__exit__(None,None,None)"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(out_dir), str(ready)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )
    try:
        deadline = time.time() + 5.0
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.02)
        assert ready.exists(), "child failed to acquire initial lock"

        with pytest.raises(RuntimeError, match="已有另一个 M5 正式 runner"):
            with _exclusive_run_lock(str(out_dir)):
                pass
    finally:
        proc.wait(timeout=10)

    assert proc.returncode == 0
    with _exclusive_run_lock(str(out_dir)):
        pass
