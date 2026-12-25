"""T1 仪器命令行：spec-check / calibrate / continuity / trivial / bind-hashes / receipt。

纪律：**绑定完成前不得取数**。
- `--scale test`   ：实现验证尺度（小规模，不写 receipt）
- `--scale frozen` ：预注册尺度（25 seed × 2048 episode × 96 步）；只有它才产生 receipt，
                     且在 `manifests/T1_manifest.json` 的 `implementation_hashes` 补齐前拒绝执行
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from ..protocol import canonical_json_bytes, sha256_hex, write_bytes_fsync
from . import calibration, continuity, instrument, spec
from .world import KIND_KNOWN_POSITIVE, KIND_NULL, World

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RECEIPT_DIR = PROJECT_ROOT / "receipts"
T1_FILES = (
    "cno_runtime/t1/__init__.py",
    "cno_runtime/t1/spec.py",
    "cno_runtime/t1/world.py",
    "cno_runtime/t1/estimator.py",
    "cno_runtime/t1/instrument.py",
    "cno_runtime/t1/calibration.py",
    "cno_runtime/t1/continuity.py",
    "cno_runtime/t1/runner.py",
)


def _implementation_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in T1_FILES:
        path = PROJECT_ROOT / rel
        if path.exists():
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _binding_ok() -> tuple[bool, list[str]]:
    manifest = json.loads(spec.MANIFEST_PATH.read_text("utf-8"))
    recorded = manifest.get("implementation_hashes")
    if not recorded:
        return False, ["manifest 里没有 implementation_hashes：必须先绑定才能取数"]
    current = _implementation_hashes()
    missing = [rel for rel in current if rel not in recorded]
    mismatch = [rel for rel, digest in current.items() if recorded.get(rel) != digest]
    problems = [f"missing: {missing}"] if missing else []
    problems += [f"mismatch: {mismatch}"] if mismatch else []
    return (not problems), problems


def cmd_spec_check(args) -> int:
    manifest = spec.load_manifest()
    world = World(seed=0, kind=KIND_KNOWN_POSITIVE)
    cells = instrument.build_grid(world)
    floors = instrument.exact_floors(world)
    instrument.check_floors_against_manifest(world, floors)
    weight_sum = sum(cell.weight for cell in cells)
    checks = {
        "manifest_revision": manifest["revision"] == spec.REQUIRED_REVISION,
        "arm_ids": spec.arm_ids() == ["learning", "no_next_action", "random_action", "frozen_learning"],
        "grid_cells": len(cells) == 128,
        "grid_weight_sum": abs(weight_sum - 1.0) < 1e-12,
        "floor_learning": abs(floors["learning"] - 0.5676239100) < 1e-9,
        "floor_no_next_ln2": abs(floors["no_next_action"] - 0.6931471805599453) < 1e-12,
        "gap": abs((floors["no_next_action"] - floors["learning"]) - 0.1255232705) < 1e-9,
        "C1_action_tv": abs(world.action_total_variation() - 0.6) < 1e-12,
        "C1_tv_above_threshold": world.action_total_variation() >= spec.thresholds()["C1_total_variation_known_positive_min"],
    }
    for name, ok in checks.items():
        print(f"spec-check: {name} {'PASS' if ok else 'FAIL'}")
    print(f"spec_digest: {spec.spec_digest()}")
    return 0 if all(checks.values()) else spec  # pragma: no cover


def _run_scale(kind: str, scale: str) -> calibration.CalibrationRun:
    stats = spec.statistics()
    if scale == "frozen":
        ok, problems = _binding_ok()
        if not ok:
            raise spec.SpecError("取数被拒（绑定未完成）: " + "; ".join(problems))
        seeds = list(stats["seeds"])
        episodes = int(stats["episodes_per_seed_per_arm"])
    else:
        seeds = [0, 1, 2]
        episodes = 16
    block_steps = int(stats["block_steps"])
    if scale != "frozen":
        block_steps = 64
    return calibration.calibrate(kind, seeds, episodes, block_steps,
                                 resamples=5000 if scale == "frozen" else 200)


def cmd_calibrate(args) -> int:
    receipts = {}
    for kind in (KIND_KNOWN_POSITIVE, KIND_NULL):
        run = _run_scale(kind, args.scale)
        receipts[kind] = run.to_dict()
        print(f"calibrate[{kind}]: verdict={run.verdict}")
        for crit in run.criteria:
            print(f"  {crit.name}: {'PASS' if crit.ok else 'FAIL'}  # {crit.detail}")
    if args.scale == "frozen":
        RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
        receipt = {
            "protocol": "CNO-T1",
            "scale": "frozen",
            "spec_digest": spec.spec_digest(),
            "implementation_hashes": _implementation_hashes(),
            "worlds": receipts,
        }
        path = RECEIPT_DIR / "t1_calibration.json"
        write_bytes_fsync(path, canonical_json_bytes(receipt) + b"\n")
        print(f"receipt: {path}")
    return 0 if all(r["verdict"] == "PASS" for r in receipts.values()) else 1


def cmd_continuity(args) -> int:
    results, trivials = continuity.run_continuity(seed=0, length=400)
    ok = True
    for item in results:
        print(f"continuity: {item.name} {'PASS' if item.ok else 'FAIL'}  # {item.detail}")
        ok = ok and item.ok
    for item in trivials:
        print(f"trivial: {item.name} {'expected-FAIL-confirmed' if item.ok else 'NOT-DETECTED'}  # {item.detail}")
        ok = ok and item.ok
    return 0 if ok else 1


def cmd_bind_hashes(args) -> int:
    manifest = json.loads(spec.MANIFEST_PATH.read_text("utf-8"))
    manifest["implementation_hashes"] = _implementation_hashes()
    write_bytes_fsync(spec.MANIFEST_PATH, canonical_json_bytes(manifest) + b"\n")
    print(f"bound {len(manifest['implementation_hashes'])} implementation hashes")
    for rel, digest in sorted(manifest["implementation_hashes"].items()):
        print(f"  {rel} {digest[:16]}")
    print("提醒：绑定后必须提交 commit，才算满足 binding_rule")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cno_runtime.t1.runner", description="CNO T1 instrument")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("spec-check")
    check.set_defaults(func=cmd_spec_check)

    cal = sub.add_parser("calibrate")
    cal.add_argument("--scale", choices=["test", "frozen"], default="test")
    cal.set_defaults(func=cmd_calibrate)

    cont = sub.add_parser("continuity")
    cont.set_defaults(func=cmd_continuity)

    bind = sub.add_parser("bind-hashes")
    bind.set_defaults(func=cmd_bind_hashes)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())