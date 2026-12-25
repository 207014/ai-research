"""C1 核心主体：四臂实验、恢复验证、收据。

规格 `docs/C1-核心主体完全体-方案书.md` §5 / §6 / §10。

运行方式（一次跑完，不反复）：

```text
python -m cno_runtime.core.experiment --write-manifest    # 生成预注册 manifest（只做一次）
python -m cno_runtime.core.experiment --bind             # 把实现哈希写进 manifest
python -m cno_runtime.core.experiment --all              # 五 seed 四臂 + 恢复 + 收据
```
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from . import instrument
from . import state as S
from .subject import (
    CHECKPOINT_DIR,
    RUN_EVENTS,
    RUN_FINAL_STATE,
    RUN_OUTPUT,
    CoreSubject,
    read_final_state,
    write_genesis_intent,
)
from .world import KIND_KNOWN_POSITIVE, KIND_NULL, CoreWorld

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = PROJECT_ROOT / "manifests" / "c1_manifest.json"
RECEIPT_PATH = PROJECT_ROOT / "receipts" / "c1_receipt.json"
WORK_ROOT = PROJECT_ROOT / "work" / "c1"

SEEDS = (20261103, 20261104, 20261105, 20261106, 20261107)
TAIL_EPISODES = 32
GAIN_EPISODES = 96
WARMUP_EPISODES = 8
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 20261103
BOOTSTRAP_LEVEL = 0.99
RECOVERY_KILL_TICKS = (1000, 2000, 3000)
RECOVERY_LIFE = 48 * S.EPISODE_LENGTH
KILL_SLEEP_MS = 8000

TAU = 0.08
W3_MARGIN = 0.03
FLOOR_TOLERANCE = 0.01
NULL_TOLERANCE = 0.02
FROZEN_TOLERANCE = 0.02
KL_TOLERANCE = 0.25

CORE_FILES = (
    "cno_runtime/core/__init__.py",
    "cno_runtime/core/state.py",
    "cno_runtime/core/learner.py",
    "cno_runtime/core/world.py",
    "cno_runtime/core/subject.py",
    "cno_runtime/core/instrument.py",
    "cno_runtime/core/experiment.py",
    "cno_runtime/checkpoint.py",
    "cno_runtime/protocol.py",
    "cno_runtime/t1/world.py",
    "cno_runtime/t1/instrument.py",
)


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------


def implementation_hashes() -> dict[str, str]:
    digests: dict[str, str] = {}
    for rel in CORE_FILES:
        path = PROJECT_ROOT / rel
        digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def build_manifest() -> dict:
    floors = instrument.t1_floors()
    f_core = instrument.exact_core_floor()
    f_prior = instrument.exact_fixed_prior_floor(S.PI_PRIOR_LEARNING)
    kl = instrument.kl_bernoulli(0.8, S.PI_PRIOR_LEARNING)
    return {
        "revision": 1,
        "status": "PREREGISTERED",
        "protocol": "CNO-C1",
        "protocol_version": 1,
        "world": {
            "source": "cno_runtime.t1.world (T1 manifest revision 11)",
            "episode_length": S.EPISODE_LENGTH,
            "q_match": 0.8,
            "q_mismatch": 0.2,
            "action_source": "u64(seed, tick, TAG_ACTION=23) & 1",
            "evaluation_action_distribution": "i.i.d. uniform 0.5",
        },
        "floors": {
            "F_perfect": instrument.f_perfect(),
            "ln2": instrument.LN2,
            "F_w3": floors["learning"],
            "delta_max_w3": instrument.LN2 - floors["learning"],
            "I_O_A_given_S": instrument.LN2 - instrument.f_perfect(),
            "F_core": f_core,
            "delta_core": instrument.LN2 - f_core,
            "deficit_w3": floors["learning"] - instrument.f_perfect(),
            "deficit_core": f_core - instrument.f_perfect(),
            "F_prior": f_prior,
            "delta_prior": instrument.LN2 - f_prior,
            "kl_prior_learning": kl,
        },
        "thresholds": {
            "tau": TAU,
            "delta_over_w3_margin": W3_MARGIN,
            "floor_tolerance": FLOOR_TOLERANCE,
            "null_tolerance": NULL_TOLERANCE,
            "frozen_tolerance": FROZEN_TOLERANCE,
            "kl_tolerance": KL_TOLERANCE,
            "bootstrap_level": BOOTSTRAP_LEVEL,
        },
        "statistics": {
            "life_ticks": S.LIFE_TICKS,
            "episode_length": S.EPISODE_LENGTH,
            "tail_episodes": TAIL_EPISODES,
            "gain_episodes": GAIN_EPISODES,
            "warmup_episodes": WARMUP_EPISODES,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "seeds": list(SEEDS),
        },
        "arms": list(S.GATED_ARMS) + [S.ARM_PRIOR_ONLY],
        "recovery": {
            "kill_ticks": list(RECOVERY_KILL_TICKS),
            "life_ticks": RECOVERY_LIFE,
            "corrupt_latest_slot": True,
            "checkpoint_every_tick": True,
        },
        "implementation_hashes": implementation_hashes(),
    }


def load_manifest(path: Path | None = None) -> dict:
    manifest = json.loads((path or MANIFEST_PATH).read_text("utf-8"))
    if manifest.get("status") != "PREREGISTERED":
        raise instrument.InstrumentError(f"manifest status {manifest.get('status')!r}")
    return manifest


def manifest_digest(manifest: dict) -> str:
    payload = {
        "floors": manifest["floors"],
        "thresholds": manifest["thresholds"],
        "statistics": manifest["statistics"],
        "arms": manifest["arms"],
        "world": manifest["world"],
    }
    return P.sha256_hex(P.canonical_json_bytes(payload))


# --------------------------------------------------------------------------
# 单臂运行（进程内）
# --------------------------------------------------------------------------


def _fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def losses_from_artifacts(run_dir: Path, seed: int, arm: str, life: int) -> list[float]:
    """从已完成的 run 目录复算逐 tick 损失（世界是纯函数，观测可由记录重算）。"""
    from . import learner
    from .subject import kind_for_arm

    world = CoreWorld(seed, kind_for_arm(arm))
    losses: list[float] = []
    for record in P.read_jsonl_bytes(run_dir / RUN_OUTPUT):
        episode = int(record["episode"])
        step = int(record["step"])
        action = int(record["action"])
        observation = world.observation(episode, step, world.hidden(episode), action)
        losses.append(learner.log_loss(S.h2f(record["pred_hex"]), observation))
    if len(losses) != life:
        raise instrument.InstrumentError(
            f"{run_dir.name}: {len(losses)} ticks, expected {life}"
        )
    return losses


def run_arm_once(seed: int, arm: str, life: int, run_dir: Path,
                 checkpoints: bool, reuse: bool = False) -> dict:
    final_path = run_dir / RUN_FINAL_STATE
    if reuse and final_path.exists():
        final = read_final_state(run_dir)
        if int(final["tick"]) != life:
            raise instrument.InstrumentError(
                f"{run_dir.name}: tick {final['tick']} != life {life}"
            )
        losses = losses_from_artifacts(run_dir, seed, arm, life)
    else:
        write_genesis_intent(run_dir, S.DEFAULT_ORGANISM_ID)
        subject = CoreSubject(
            run_dir, seed=seed, arm=arm, life=life, checkpoints=checkpoints
        )
        losses = subject.run()
        final = subject.state
    tail = instrument.tail_mean(losses, life, TAIL_EPISODES)
    gain_window = instrument.tail_mean(losses, life, GAIN_EPISODES)
    return {
        "seed": seed,
        "arm": arm,
        "tail_mean": tail,
        "gain_window_mean": gain_window,
        "final_state_sha256": S.state_digest(final),
        "final_pi": S.h2f(final["pi"]),
        "final_tick": final["tick"],
        "hits": final["stats"]["hits"],
        "steps": final["stats"]["steps"],
    }


def measure_seed(seed: int, life: int = S.LIFE_TICKS, reuse: bool = False) -> dict:
    rows: dict[str, dict] = {}
    for arm in (S.ARM_LEARNING, S.ARM_NO_ACTION, S.ARM_FROZEN, S.ARM_NULL, S.ARM_PRIOR_ONLY):
        run_dir = WORK_ROOT / "measure" / f"{arm}-{seed}"
        if not reuse:
            _fresh(run_dir)
        # 只有 learning 臂是「活的主体」（每 tick 提交）；其余臂是纯函数参考实现，
        # 状态转移逐位相同，只是不落盘（测试里用等价性断言钉死这一点）。
        rows[arm] = run_arm_once(
            seed, arm, life, run_dir,
            checkpoints=(arm == S.ARM_LEARNING), reuse=reuse,
        )
    no_action = rows[S.ARM_NO_ACTION]["tail_mean"]
    return {
        "seed": seed,
        "arms": rows,
        "delta": no_action - rows[S.ARM_LEARNING]["tail_mean"],
        "delta_null": no_action - rows[S.ARM_NULL]["tail_mean"],
        "delta_frozen": no_action - rows[S.ARM_FROZEN]["tail_mean"],
        "delta_prior_only": no_action - rows[S.ARM_PRIOR_ONLY]["tail_mean"],
        "gain": rows[S.ARM_PRIOR_ONLY]["gain_window_mean"]
        - rows[S.ARM_LEARNING]["gain_window_mean"],
        "f_measured": rows[S.ARM_LEARNING]["tail_mean"],
    }


# --------------------------------------------------------------------------
# 恢复验证（子进程 + 强杀 + 损坏回滚）
# --------------------------------------------------------------------------


def _spawn(run_dir: Path, seed: int, arm: str, life: int, kill_tick: int,
           log_path: Path) -> subprocess.Popen:
    env = dict(os.environ)
    env["CNO_CORE_KILL_AFTER_TICK"] = str(int(kill_tick))
    env["CNO_CORE_KILL_SLEEP_MS"] = str(KILL_SLEEP_MS)
    env["PYTHONIOENCODING"] = "utf-8"
    with open(log_path, "ab") as log:
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "cno_runtime.core.subject",
                "--run-dir",
                str(run_dir),
                "--seed",
                str(seed),
                "--arm",
                arm,
                "--life",
                str(life),
            ],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def _wait_for_tick(run_dir: Path, tick: int, timeout: float = 180.0) -> bool:
    output = run_dir / RUN_OUTPUT
    deadline = time.time() + timeout
    while time.time() < deadline:
        if output.exists():
            size = output.stat().st_size
            with open(output, "rb") as handle:
                handle.seek(max(0, size - 8192))
                tail = handle.read().decode("utf-8", "replace")
            latest = -1
            for line in reversed(tail.splitlines()):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                latest = int(record.get("seq", -1))
                break
            if latest >= tick:
                return True
        time.sleep(0.05)
    return False


def _output_seqs(run_dir: Path) -> list[int]:
    seqs: list[int] = []
    for record in P.read_jsonl_bytes(run_dir / RUN_OUTPUT):
        seqs.append(int(record["seq"]))
    return seqs


def _events(run_dir: Path) -> list[dict]:
    path = run_dir / RUN_EVENTS
    if not path.exists():
        return []
    return P.read_jsonl_bytes(path)


def _corrupt_latest_slot(run_dir: Path) -> dict:
    root = run_dir / CHECKPOINT_DIR
    valid, _ = C.scan_valid_slots(root, S.validate_core_state)
    chosen = C.choose_latest_valid(valid)
    payload = chosen.path / "payload.json"
    data = bytearray(payload.read_bytes())
    data[len(data) // 2] ^= 0x01
    P.write_bytes_fsync(payload, bytes(data))
    return {"slot": chosen.name, "generation": chosen.generation, "tick": chosen.event_seq}


def recovery_checks(seed: int, life: int = S.LIFE_TICKS,
                    kill_ticks: tuple[int, ...] = RECOVERY_KILL_TICKS) -> dict:
    base = WORK_ROOT / "recover"
    clean_dir = _fresh(base / "clean")
    write_genesis_intent(clean_dir)
    clean_log = base / "clean.log"
    proc = _spawn(clean_dir, seed, S.ARM_LEARNING, life, -1, clean_log)
    clean_code = proc.wait(timeout=1800)
    clean_sha = P.sha256_hex((clean_dir / RUN_FINAL_STATE).read_bytes())

    # (A) 三次强杀：每次在「输出已 fsync、状态未提交」的窗口里被砍。
    run_dir = _fresh(base / "run")
    write_genesis_intent(run_dir)
    kill_log = base / "run.log"
    kills: list[dict] = []
    for kill_tick in kill_ticks:
        proc = _spawn(run_dir, seed, S.ARM_LEARNING, life, kill_tick, kill_log)
        reached = _wait_for_tick(run_dir, kill_tick)
        proc.kill()
        code = proc.wait(timeout=60)
        kills.append({"tick": kill_tick, "reached": reached, "exit_code": code})
        if not reached:
            raise RuntimeError(f"subject never reached kill tick {kill_tick}")
    proc = _spawn(run_dir, seed, S.ARM_LEARNING, life, -1, kill_log)
    kill_run_code = proc.wait(timeout=1800)
    kill_run_sha = P.sha256_hex((run_dir / RUN_FINAL_STATE).read_bytes())
    kill_events = _events(run_dir)
    kill_seqs = _output_seqs(run_dir)
    kill_reexecuted = [int(e["ticks"]) for e in kill_events if e.get("type") == "REEXECUTED"]
    kill_stops = [e for e in kill_events if e.get("type") == "STOP"]
    kill_restored = [e for e in kill_events if e.get("type") == "RESTORED"]

    kill_checks = {
        "final_exit_ok": kill_run_code == P.EXIT_OK,
        "clean_exit_ok": clean_code == P.EXIT_OK,
        "final_state_matches_clean": kill_run_sha == clean_sha,
        "output_seqs_complete": kill_seqs == list(range(life)),
        "restored_count": len(kill_restored) == len(RECOVERY_KILL_TICKS),
        "reexecuted_le_one": all(value <= 1 for value in kill_reexecuted),
        "replay_zero": bool(kill_stops) and int(kill_stops[-1].get("replay_event_count", -1)) == 0,
        "input_reread_zero": bool(kill_stops)
        and int(kill_stops[-1].get("input_reread_count", -1)) == 0,
    }

    # (B) 损坏最新 slot：必须被拒并回滚到上一有效 slot，且重算后 final_state 仍与 clean 相等。
    corrupt_dir = _fresh(base / "corrupt")
    write_genesis_intent(corrupt_dir)
    corrupt_log = base / "corrupt.log"
    corrupt_kill = min(kill_ticks[0], max(1, life // 2))
    proc = _spawn(corrupt_dir, seed, S.ARM_LEARNING, life, corrupt_kill, corrupt_log)
    reached = _wait_for_tick(corrupt_dir, corrupt_kill)
    proc.kill()
    proc.wait(timeout=60)
    if not reached:
        raise RuntimeError("corrupt run never reached kill tick")
    corruption = _corrupt_latest_slot(corrupt_dir)
    proc = _spawn(corrupt_dir, seed, S.ARM_LEARNING, life, -1, corrupt_log)
    corrupt_code = proc.wait(timeout=1800)
    corrupt_sha = P.sha256_hex((corrupt_dir / RUN_FINAL_STATE).read_bytes())
    corrupt_events = _events(corrupt_dir)
    corrupt_rejected = [e for e in corrupt_events if e.get("type") == "CHECKPOINT_REJECTED"]
    corrupt_rollbacks = [e for e in corrupt_events if e.get("type") == "ROLLBACK"]
    corrupt_restored = [e for e in corrupt_events if e.get("type") == "RESTORED"]
    corrupt_reexecuted = [int(e["ticks"]) for e in corrupt_events if e.get("type") == "REEXECUTED"]
    corrupt_seqs = _output_seqs(corrupt_dir)
    corrupt_stops = [e for e in corrupt_events if e.get("type") == "STOP"]

    corrupt_checks = {
        "final_exit_ok": corrupt_code == P.EXIT_OK,
        "final_state_matches_clean": corrupt_sha == clean_sha,
        "output_seqs_complete": corrupt_seqs == list(range(life)),
        "slot_rejected": len(corrupt_rejected) >= 1,
        "rollback_recorded": len(corrupt_rollbacks) >= 1,
        "restored_after_rollback": len(corrupt_restored) >= 1,
        "reexecuted_le_two": all(value <= 2 for value in corrupt_reexecuted),
        "replay_zero": bool(corrupt_stops)
        and int(corrupt_stops[-1].get("replay_event_count", -1)) == 0,
    }

    checks = dict(kill_checks)
    checks.update({f"corrupt_{key}": value for key, value in corrupt_checks.items()})
    return {
        "seed": seed,
        "life": life,
        "kills": kills,
        "corruption": corruption,
        "clean_state_sha256": clean_sha,
        "kill_run_state_sha256": kill_run_sha,
        "corrupt_run_state_sha256": corrupt_sha,
        "reexecuted_ticks": kill_reexecuted,
        "corrupt_reexecuted_ticks": corrupt_reexecuted,
        "restored": len(kill_restored),
        "rollbacks": len(corrupt_rollbacks),
        "rejected_slots": len(corrupt_rejected),
        "checks": checks,
        "pass": all(checks.values()),
    }


# --------------------------------------------------------------------------
# 判定与收据
# --------------------------------------------------------------------------


def evaluate(seeds: tuple[int, ...] = SEEDS, life: int = S.LIFE_TICKS,
             do_recovery: bool = True, reuse: bool = False) -> dict:
    manifest = load_manifest()
    floors_manifest = manifest["floors"]
    implemented = {
        "F_perfect": instrument.f_perfect(),
        "ln2": instrument.LN2,
        "F_w3": instrument.t1_floors()["learning"],
        "F_core": instrument.exact_core_floor(),
        "F_prior": instrument.exact_fixed_prior_floor(S.PI_PRIOR_LEARNING),
        "kl_prior_learning": instrument.kl_bernoulli(0.8, S.PI_PRIOR_LEARNING),
    }
    instrument.check_floors_against_manifest(implemented, manifest)

    rows = [measure_seed(seed, life, reuse=reuse) for seed in seeds]
    deltas = [row["delta"] for row in rows]
    mean_delta = instrument.mean(deltas)
    lo, hi = instrument.cluster_bootstrap_interval(
        deltas, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, BOOTSTRAP_LEVEL
    )

    tau = float(manifest["thresholds"]["tau"])
    w3_margin = float(manifest["thresholds"]["delta_over_w3_margin"])
    floor_tol = float(manifest["thresholds"]["floor_tolerance"])
    null_tol = float(manifest["thresholds"]["null_tolerance"])
    frozen_tol = float(manifest["thresholds"]["frozen_tolerance"])
    delta_w3 = float(floors_manifest["delta_max_w3"])
    f_core = float(floors_manifest["F_core"])
    kl = float(floors_manifest["kl_prior_learning"])
    kl_tol = float(manifest["thresholds"]["kl_tolerance"])
    gains = [row["gain"] for row in rows]
    mean_gain = instrument.mean(gains)

    checks = {
        "P1_delta_ge_tau": all(row["delta"] >= tau for row in rows) and mean_delta >= tau,
        "P2_delta_over_w3": mean_delta >= delta_w3 + w3_margin,
        "P3_not_below_floor": all(row["f_measured"] >= f_core - floor_tol for row in rows),
        "P4_null_effect_zero": all(abs(row["delta_null"]) <= null_tol for row in rows),
        "P5_frozen_effect_zero": all(abs(row["delta_frozen"]) <= frozen_tol for row in rows),
        "P7_bootstrap_lower": lo > tau,
        "P8_prior_learning_decomposition": abs(mean_gain - kl) <= kl_tol * kl,
    }
    recovery = (
        recovery_checks(seeds[0], min(life, RECOVERY_LIFE))
        if do_recovery
        else {"pass": False, "skipped": True}
    )
    checks["P6_recovery"] = bool(recovery.get("pass", False))

    status = "PASS" if all(checks.values()) else "FAIL"
    return {
        "protocol": manifest["protocol"],
        "protocol_version": manifest["protocol_version"],
        "manifest_revision": manifest["revision"],
        "manifest_digest": manifest_digest(manifest),
        "implementation_hashes": manifest["implementation_hashes"],
        "floors": floors_manifest,
        "floors_implemented": implemented,
        "thresholds": manifest["thresholds"],
        "statistics": manifest["statistics"],
        "rows": rows,
        "delta": {
            "mean": mean_delta,
            "stdev": instrument.stdev(deltas),
            "bootstrap_lo": lo,
            "bootstrap_hi": hi,
            "half_width": (hi - lo) / 2.0,
        },
        "checks": checks,
        "learning_gain": {
            "kl_prior_learning": kl,
            "tolerance": kl_tol,
            "window_episodes": GAIN_EPISODES,
            "values": gains,
            "mean": mean_gain,
        },
        "recovery": recovery,
        "status": status,
    }


def write_receipt(result: dict, path: Path = RECEIPT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(path, P.canonical_json_bytes(result) + b"\n")
    return path


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.core.experiment", description="CNO Core v1")
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--bind", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--life", type=int, default=S.LIFE_TICKS)
    parser.add_argument("--episodes", type=int, default=0)
    args = parser.parse_args(argv)

    life = args.episodes * S.EPISODE_LENGTH if args.episodes else args.life

    if args.write_manifest:
        manifest = build_manifest()
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        P.write_bytes_fsync(MANIFEST_PATH, P.canonical_json_bytes(manifest) + b"\n")
        print(f"manifest written: {MANIFEST_PATH}", flush=True)
        return 0

    if args.bind:
        manifest = load_manifest()
        manifest["implementation_hashes"] = implementation_hashes()
        P.write_bytes_fsync(MANIFEST_PATH, P.canonical_json_bytes(manifest) + b"\n")
        print("implementation hashes bound", flush=True)
        return 0

    if args.recover:
        result = recovery_checks(SEEDS[0], life)
        print(json.dumps(result["checks"], indent=2, ensure_ascii=False), flush=True)
        return 0 if result["pass"] else 1

    if args.measure:
        rows = [measure_seed(seed, life, reuse=args.reuse) for seed in SEEDS]
        for row in rows:
            print(
                f"seed={row['seed']} F={row['f_measured']:.6f} delta={row['delta']:.6f} "
                f"null={row['delta_null']:+.6f} frozen={row['delta_frozen']:+.6f} "
                f"prior={row['delta_prior_only']:+.6f}",
                flush=True,
            )
        return 0

    if args.all:
        result = evaluate(SEEDS, life, reuse=args.reuse)
        write_receipt(result)
        print(json.dumps({"checks": result["checks"], "delta": result["delta"],
                          "status": result["status"]}, indent=2, ensure_ascii=False), flush=True)
        return 0 if result["status"] == "PASS" else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
