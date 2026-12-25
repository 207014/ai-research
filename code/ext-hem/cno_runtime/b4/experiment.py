"""B4 复制与变异：复制保真率 + 受控变异的功能保持率阶梯 + 恢复链变异必须被检出。

规格：`docs/B3-B5-理论关卡.md`（B4 段）。

```text
复制：整目录复制 → 两边恢复 → final_state 逐位相等 → 各续跑 8 tick 后仍逐位相等
变异：M=8 个情境的策略表，m 个位置被替换成错误值 ⇒ 功能成功率恰为 (8−m)/8
      τ_func = 0.75 ⇒ m ≤ 2 时保持功能，m ≥ 3 时失效（阶梯由算术决定，不是经验）
恢复链：schema / payload 长度 / meta 代数 三种变异必须被检出（fail-closed）
```
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from ..core import state as CS
from ..core.subject import CoreSubject, write_genesis_intent

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WORK_ROOT = PROJECT_ROOT / "work" / "b4"
RECEIPT = PROJECT_ROOT / "receipts" / "b4_receipt.json"

CONTEXTS = 8
TAU_FUNC = 0.75
LIFE_TICKS = 96


# --------------------------------------------------------------------------
# 复制保真
# --------------------------------------------------------------------------


FILES = ("cno_runtime/b4/experiment.py", "cno_runtime/core/state.py", "cno_runtime/core/subject.py", "cno_runtime/checkpoint.py", "cno_runtime/protocol.py")

def implementation_hashes() -> dict:
    import hashlib as _h
    from pathlib import Path as _P
    root = _P(__file__).resolve().parent.parent.parent
    return {rel: _h.sha256((root / rel).read_bytes()).hexdigest() for rel in FILES}

def copy_fidelity(seed: int = 20261130, ticks: int = 64) -> dict:
    base = WORK_ROOT / "copy"
    if base.exists():
        shutil.rmtree(base)
    source = base / "source"
    write_genesis_intent(source)
    subject = CoreSubject(source, seed=seed, arm=CS.ARM_LEARNING, life=ticks, checkpoints=True)
    subject.run()
    source_digest = CS.state_digest(subject.state)

    clone = base / "clone"
    if clone.exists():
        shutil.rmtree(clone)
    shutil.copytree(source, clone)

    restored_source = CoreSubject(source, seed=seed, arm=CS.ARM_LEARNING, life=ticks * 2,
                                  checkpoints=True)
    restored_source.state = {}
    restored_source.start_or_restore()
    restored_clone = CoreSubject(clone, seed=seed, arm=CS.ARM_LEARNING, life=ticks * 2,
                                 checkpoints=True)
    restored_clone.state = {}
    restored_clone.start_or_restore()
    digest_source_1 = CS.state_digest(restored_source.state)
    digest_clone_1 = CS.state_digest(restored_clone.state)

    for _ in range(8):
        restored_source.tick_once()
        restored_clone.tick_once()
    digest_source_2 = CS.state_digest(restored_source.state)
    digest_clone_2 = CS.state_digest(restored_clone.state)

    return {
        "source_digest": source_digest,
        "digests_after_restore": [digest_source_1, digest_clone_1],
        "digests_after_continue": [digest_source_2, digest_clone_2],
        "checks": {
            "restore_equal": digest_source_1 == digest_clone_1 == source_digest,
            "continue_equal": digest_source_2 == digest_clone_2,
        },
    }


# --------------------------------------------------------------------------
# 变异阶梯（全枚举）
# --------------------------------------------------------------------------


def functional_success(table: dict[int, int]) -> float:
    return sum(1 for context in range(CONTEXTS) if table[context] == CS_KEY[context]) / CONTEXTS


CS_KEY = (3, 6, 1, 4, 7, 2, 5, 0)


def mutant_retention(mutations: int) -> dict:
    base = {context: CS_KEY[context] for context in range(CONTEXTS)}
    kept = 0
    total = 0
    for contexts in itertools.combinations(range(CONTEXTS), mutations):
        alternatives = [tuple(k for k in range(8) if k != CS_KEY[context]) for context in contexts]
        for choices in itertools.product(*alternatives):
            table = dict(base)
            for context, k in zip(contexts, choices):
                table[context] = k
            total += 1
            if functional_success(table) >= TAU_FUNC:
                kept += 1
    return {"mutations": mutations, "total": total, "kept": kept,
            "retention": kept / total if total else 0.0,
            "functional_success": (CONTEXTS - mutations) / CONTEXTS}


def mutation_ladder() -> dict:
    ladder = [mutant_retention(m) for m in (1, 2, 3)]
    expected = [
        {"mutations": 1, "retention": 1.0},
        {"mutations": 2, "retention": 1.0},
        {"mutations": 3, "retention": 0.0},
    ]
    ok = all(
        abs(row["retention"] - want["retention"]) < 1e-12
        and abs(row["functional_success"] - (CONTEXTS - row["mutations"]) / CONTEXTS) < 1e-12
        for row, want in zip(ladder, expected)
    )
    return {"ladder": ladder, "matches_theory": ok}


# --------------------------------------------------------------------------
# 恢复链变异必须被检出
# --------------------------------------------------------------------------


def recovery_chain_mutations(seed: int = 20261130) -> dict:
    base = WORK_ROOT / "recovery"
    if base.exists():
        shutil.rmtree(base)
    run_dir = base / "run"
    write_genesis_intent(run_dir)
    subject = CoreSubject(run_dir, seed=seed, arm=CS.ARM_LEARNING, life=LIFE_TICKS, checkpoints=True)
    subject.run()
    root = run_dir / "checkpoints"
    valid, _ = C.scan_valid_slots(root, CS.validate_core_state)
    chosen = C.choose_latest_valid(valid)
    source_payload = (chosen.path / "payload.json").read_bytes()
    source_meta = (chosen.path / "meta.json").read_bytes()

    results = {}

    # 变异 1：schema 改成 v2
    case = base / "schema"
    if case.exists():
        shutil.rmtree(case)
    shutil.copytree(run_dir, case)
    payload = json.loads(source_payload.decode("utf-8"))
    payload["schema"] = "cno-core/v2"
    mutated = P.canonical_json_bytes(payload)
    meta = json.loads(source_meta.decode("utf-8"))
    meta["payload_sha256"] = P.sha256_hex(mutated)
    meta["payload_bytes"] = len(mutated)
    P.write_bytes_fsync(case / "checkpoints" / chosen.name / "payload.json", mutated)
    P.write_bytes_fsync(case / "checkpoints" / chosen.name / "meta.json",
                        P.canonical_json_bytes(meta))
    _, rejected = C.scan_valid_slots(case / "checkpoints", CS.validate_core_state)
    results["schema"] = [slot.code for slot in rejected]

    # 变异 2：payload 截断 1 字节
    case = base / "truncate"
    if case.exists():
        shutil.rmtree(case)
    shutil.copytree(run_dir, case)
    P.write_bytes_fsync(case / "checkpoints" / chosen.name / "payload.json", source_payload[:-1])
    _, rejected = C.scan_valid_slots(case / "checkpoints", CS.validate_core_state)
    results["truncate"] = [slot.code for slot in rejected]

    # 变异 3：meta.event_seq 改乱（payload 与 meta 不一致）
    case = base / "event_seq"
    if case.exists():
        shutil.rmtree(case)
    shutil.copytree(run_dir, case)
    meta = json.loads(source_meta.decode("utf-8"))
    meta["event_seq"] = int(meta["event_seq"]) + 1
    P.write_bytes_fsync(case / "checkpoints" / chosen.name / "meta.json",
                        P.canonical_json_bytes(meta))
    valid_after, rejected = C.scan_valid_slots(case / "checkpoints", CS.validate_core_state)
    results["event_seq"] = [slot.code for slot in rejected]

    checks = {
        "schema_mutation_detected": len(results["schema"]) >= 1,
        "truncate_mutation_detected": len(results["truncate"]) >= 1,
        "event_seq_mutation_detected": any("event_seq" in code for code in results["event_seq"]),
    }
    return {"rejected_codes": results, "checks": checks}


# --------------------------------------------------------------------------
# 判定
# --------------------------------------------------------------------------


def evaluate() -> dict:
    fidelity = copy_fidelity()
    ladder = mutation_ladder()
    chain = recovery_chain_mutations()
    checks = {
        "P1_copy_fidelity": all(fidelity["checks"].values()),
        "P2_single_mutation_retention": ladder["ladder"][0]["retention"] == 1.0,
        "P3_double_mutation_retention": ladder["ladder"][1]["retention"] == 1.0,
        "P4_triple_mutation_retention": ladder["ladder"][2]["retention"] == 0.0,
        "P5_recovery_chain_detected": all(chain["checks"].values()),
        "theory_matches": ladder["matches_theory"],
    }
    return {
        "protocol": "CNO-B4",
        "protocol_version": 1,
        "implementation_hashes": implementation_hashes(),
        "thresholds": {"tau_func": TAU_FUNC, "contexts": CONTEXTS},
        "copy_fidelity": fidelity,
        "mutation_ladder": ladder,
        "recovery_chain": chain,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.b4.experiment")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)
    if not args.all:
        parser.print_help()
        return 2
    result = evaluate()
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(RECEIPT, P.canonical_json_bytes(result) + b"\n")
    print(json.dumps({"checks": result["checks"], "ladder": result["mutation_ladder"]["ladder"],
                      "status": result["status"]}, indent=2, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
