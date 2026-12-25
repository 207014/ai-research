"""Run the frozen M5 physical-scale screen / validation protocol."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@contextmanager
def _exclusive_run_lock(out_dir: str):
    """Prevent two official runners from writing the same result tree concurrently.

    Windows byte-range locks are released automatically if the process dies, so a crash cannot
    leave a stale lock file that permanently blocks recovery.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".m5_scale.lock"
    fh = open(lock_path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(
                    f"已有另一个 M5 正式 runner 正在写同一结果目录: {root}"
                ) from exc
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(
                    f"已有另一个 M5 正式 runner 正在写同一结果目录: {root}"
                ) from exc

        fh.seek(0)
        fh.truncate()
        fh.write(str(os.getpid()).encode("ascii"))
        fh.flush()
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("screen")
    p.add_argument("--out", default="results/m5_scale/screen")

    p = sub.add_parser("validate")
    p.add_argument("--screen", default="results/m5_scale/screen/summary.json")
    p.add_argument("--out", default="results/m5_scale/validation")

    args = ap.parse_args()
    if args.cmd == "screen":
        with _exclusive_run_lock(args.out):
            # Lock first, then import GPU code: a duplicate process is rejected before it can
            # initialize any experiment-side machinery.
            from alife.gpu.m5_scale import screen_all

            result = screen_all(args.out)
    else:
        with _exclusive_run_lock(args.out):
            from alife.gpu.m5_scale import validate_viable

            result = validate_viable(args.screen, args.out)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"rows", "by_regime"}},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
