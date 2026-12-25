"""Process-supervised CNO v1 world runner.

GPU allocations are engineering storage only.  A step that touches an allocation ceiling is
scientifically rejected; a fresh Vulkan process reloads the latest exact checkpoint with a larger
allocation and deterministically replays from that same world state.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESTART_FOR_CAPACITY = 75
SCIENTIFIC_COORDINATE_DOMAIN_END = 76


@contextmanager
def _exclusive_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".cno_long.lock"
    fh = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0"); fh.flush()
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"已有 CNO long runner 正在写 {root}") from exc
        else:
            import fcntl
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"已有 CNO long runner 正在写 {root}") from exc
        fh.seek(0); fh.truncate(); fh.write(str(os.getpid()).encode("ascii")); fh.flush()
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _new_config(seed: int, profile: str):
    from alife.gpu.cno_config import CNOConfig
    if profile == "capacitygate32":
        # Engineering-only gate: same science as gate32, but allocation begins exactly full so
        # the first successful division must exercise reject->expand->fresh-process replay.
        return CNOConfig(
            seed=int(seed), grid=32, n_init=32, n_max=32,
            genome_max_instructions=32, working_registers=8, signal_channels=2,
            total_material_mass=128.0,
        )
    if profile == "gate32":
        return CNOConfig(
            seed=int(seed), grid=32, n_init=32, n_max=128,
            genome_max_instructions=32, working_registers=8, signal_channels=2,
            total_material_mass=128.0,
        )
    if profile != "baseline128":
        raise ValueError(f"unknown CNO profile: {profile}")
    return CNOConfig(
        seed=int(seed), grid=128, n_init=512, n_max=2048,
        genome_max_instructions=64, working_registers=8, signal_channels=2,
        total_material_mass=2048.0,
    )


def _read_capacity(out: Path) -> dict[str, int]:
    path = out / "capacity.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return {
        k: int(raw[k])
        for k in ("n_max", "genome_max_instructions", "working_registers", "max_junctions")
        if k in raw
    }


def _expanded_capacity(cfg, before: dict[str, int], after: dict[str, int]) -> dict[str, int] | None:
    hit_unit = int(after.get("unit", 0)) > int(before.get("unit", 0))
    hit_genome = int(after.get("genome", 0)) > int(before.get("genome", 0))
    hit_work_register = int(after.get("work_register", 0)) > int(before.get("work_register", 0))
    hit_junction = int(after.get("junction", 0)) > int(before.get("junction", 0))
    if not (hit_unit or hit_genome or hit_work_register or hit_junction):
        return None
    result = {
        "n_max": int(cfg.n_max),
        "genome_max_instructions": int(cfg.genome_max_instructions),
        "working_registers": int(cfg.working_registers),
        "max_junctions": int(cfg.max_junctions),
    }
    if hit_unit:
        result["n_max"] = max(int(cfg.n_max) * 2, int(cfg.n_max) + 1024)
    if hit_genome:
        result["genome_max_instructions"] = max(
            int(cfg.genome_max_instructions) * 2,
            int(cfg.genome_max_instructions) + 32,
        )
    if hit_work_register:
        result["working_registers"] = max(
            int(cfg.working_registers) * 2,
            int(cfg.working_registers) + 8,
        )
    if hit_junction:
        result["max_junctions"] = max(
            int(cfg.max_junctions) * 2,
            int(cfg.max_junctions) + 1024,
        )
    return result


def _energy_tolerance(expected: float) -> float:
    # World energy reservoirs are stored in f32 while audits sum in f64.  This bound is fixed by
    # storage precision, not fitted to a run or outcome: 64 ulps at the total-energy scale.
    return max(1.0e-5, 64.0 * float(np.finfo(np.float32).eps) * max(1.0, abs(float(expected))))


def _read_world_meta(out: Path) -> dict:
    return json.loads((out / "world.json").read_text(encoding="utf-8-sig"))


def _audit(engine, energy_origin: float) -> dict[str, float | int]:
    engine.assert_host_invariants()
    material = int(engine.material_total_micro_host())
    stored = float(engine.stored_energy_host())
    cumulative_in, cumulative_out = engine.cumulative_external_energy_host()
    expected_energy = float(energy_origin) + float(cumulative_in) - float(cumulative_out)
    residual = stored - expected_energy
    tolerance = _energy_tolerance(expected_energy)
    if abs(residual) > tolerance:
        raise RuntimeError(
            f"CNO energy ledger broken step={engine.t}: stored={stored:.12g} "
            f"expected={expected_energy:.12g} residual={residual:.12g} tol={tolerance:.12g}"
        )
    return {
        "material_total_micro": material,
        "stored_energy": stored,
        "cumulative_external_pump_energy_in": float(cumulative_in),
        "cumulative_external_thermal_energy_out": float(cumulative_out),
        "expected_stored_energy": expected_energy,
        "energy_residual": residual,
        "energy_tolerance": tolerance,
    }


def _status(engine, *, started_wall: float, resumed_from: int, audit: dict) -> dict:
    u = engine.units
    phase = u.phase.to_numpy()
    material = u.material.to_numpy().astype(np.int64)
    q = material.sum(axis=1)
    order = u.order_micro.to_numpy().astype(np.int64)
    mask = phase == 1
    corpses = mask & (order == 0)
    lengths = u.genome_len.to_numpy()[mask]
    executed = u.executed_instructions.to_numpy()[mask]
    order_fraction = np.divide(
        order[mask].astype(np.float64),
        q[mask].astype(np.float64),
        out=np.zeros(int(np.count_nonzero(mask)), dtype=np.float64),
        where=q[mask] > 0,
    )
    pid_counter = (int(u.pid_counter_hi[0]) << 32) | int(u.pid_counter_lo[0])
    result = {
        "engine": "CNOEngine",
        "step": int(engine.t),
        "resumed_from_step": int(resumed_from),
        "wall_seconds_this_process": float(time.time() - started_wall),
        "structure_state": {
            "empty": int(np.count_nonzero(phase == 0)),
            "structures": int(np.count_nonzero(mask)),
            "corpses_observer_description": int(np.count_nonzero(corpses)),
        },
        "descendants_ever_started": int(pid_counter) - int(engine.cfg.n_init),
        "material_expected_micro": int(engine.cfg.total_material_micro()),
        "capacity_blocked": engine.capacity_counters_host(),
        "junctions": int(engine.junctions.count_host()),
        "engineering_capacity": {
            "body_slots": int(engine.cfg.n_max),
            "genome_slots_per_body": int(engine.cfg.genome_max_instructions),
            "working_register_slots_per_body": int(engine.cfg.working_registers),
            "junction_slots": int(engine.cfg.max_junctions),
        },
        "genome_len": {
            "min": int(lengths.min()) if lengths.size else None,
            "mean": float(lengths.mean()) if lengths.size else None,
            "max": int(lengths.max()) if lengths.size else None,
        },
        "organization_fraction": {
            "min": float(order_fraction.min()) if order_fraction.size else None,
            "mean": float(order_fraction.mean()) if order_fraction.size else None,
            "max": float(order_fraction.max()) if order_fraction.size else None,
        },
        "executed_instructions_last_step": {
            "min": int(executed.min()) if executed.size else None,
            "mean": float(executed.mean()) if executed.size else None,
            "max": int(executed.max()) if executed.size else None,
        },
        **audit,
    }
    return result


def run(out: Path, *, seed: int, profile: str, checkpoint_every: int,
        status_every: int, max_steps: int) -> int:
    import taichi as ti
    from alife.gpu.cno_checkpoint import load_latest, save_checkpoint
    from alife.gpu.cno_engine import (
        CNOEngine, CNOEngineeringCapacityExceeded,
        CNOIdentityDomainExhausted, CNOTimeDomainExhausted,
    )

    checkpoints = out / "checkpoints"
    latest = checkpoints / "latest.json"
    capacity = _read_capacity(out)
    world_meta_path = out / "world.json"

    if latest.exists():
        engine = load_latest(checkpoints, capacity_overrides=capacity)
        resumed_from = int(engine.t)
        world_meta = _read_world_meta(out)
        energy_origin = float(world_meta["energy_origin"])
        print(f"CNO resume step={engine.t}", flush=True)
    else:
        engine = CNOEngine(_new_config(seed, profile), seed_ancestor=True)
        resumed_from = 0
        energy_origin = float(engine.stored_energy_host())
        world_meta = {
            "engine": "CNOEngine",
            "theory": "CNO_V1_THEORY.md",
            "seed": int(seed),
            "profile": str(profile),
            "energy_origin": energy_origin,
            "material_origin_micro": int(engine.cfg.total_material_micro()),
        }
        _atomic_json(world_meta_path, world_meta)
        save_checkpoint(engine, checkpoints, keep=3)
        print(f"CNO new world seed={seed} step=0", flush=True)

    # A loaded checkpoint must itself close before any new physical step is accepted.
    _audit(engine, energy_origin)
    started = time.time()
    last_status_wall = started
    last_compute_seconds = 0.0
    while max_steps <= 0 or int(engine.t) < int(max_steps):
        compute_started = time.perf_counter()
        try:
            engine.step()
        except CNOEngineeringCapacityExceeded as exc:
            after_capacity = engine.capacity_counters_host()
            expanded = _expanded_capacity(
                engine.cfg,
                {"unit": 0, "genome": 0, "work_register": 0, "junction": 0},
                after_capacity,
            )
            if expanded is None:
                raise RuntimeError("capacity rejection raised without a capacity detector") from exc
            rollback_step = int(json.loads(
                (checkpoints / "latest.json").read_text(encoding="utf-8-sig")
            )["step"])
            expanded.update({
                "requested_after_rejected_step": int(engine.t) + 1,
                "rollback_checkpoint_step": rollback_step,
                "rejection_reason": str(exc),
            })
            _atomic_json(out / "capacity.json", expanded)
            print(
                "CNO engineering capacity hit; rejected step and expanding: "
                + json.dumps(expanded, ensure_ascii=False, sort_keys=True),
                flush=True,
            )
            return RESTART_FOR_CAPACITY
        except (CNOIdentityDomainExhausted, CNOTimeDomainExhausted) as exc:
            rollback_step = int(json.loads(
                (checkpoints / "latest.json").read_text(encoding="utf-8-sig")
            )["step"])
            terminal = {
                "engine": "CNOEngine",
                "accepted_checkpoint_step": rollback_step,
                "rejected_transition_from_step": int(engine.t),
                "reason": str(exc),
            }
            _atomic_json(out / "coordinate_domain_end.json", terminal)
            print("CNO scientific coordinate domain ended: " + json.dumps(terminal, ensure_ascii=False), flush=True)
            return SCIENTIFIC_COORDINATE_DOMAIN_END
        ti.sync()
        last_compute_seconds = time.perf_counter() - compute_started

        at_status = int(engine.t) % int(status_every) == 0
        at_checkpoint = int(engine.t) % int(checkpoint_every) == 0
        boundary_audit = None
        if at_status or at_checkpoint:
            boundary_audit = _audit(engine, energy_origin)

        if at_status:
            s = _status(
                engine, started_wall=started, resumed_from=resumed_from,
                audit=boundary_audit if boundary_audit is not None else _audit(engine, energy_origin),
            )
            s["last_compute_seconds"] = float(last_compute_seconds)
            now = time.time(); dt = max(1e-9, now - last_status_wall)
            s["recent_steps_per_second"] = float(status_every / dt)
            last_status_wall = now
            _atomic_json(out / "status.json", s)
            print(json.dumps(s, ensure_ascii=False, separators=(",", ":")), flush=True)

        if at_checkpoint:
            save_checkpoint(engine, checkpoints, keep=3)

    final_audit = _audit(engine, energy_origin)
    save_checkpoint(engine, checkpoints, keep=3)
    _atomic_json(
        out / "status.json",
        _status(engine, started_wall=started, resumed_from=resumed_from, audit=final_audit),
    )
    return 0


def _worker_command(args: argparse.Namespace, out: Path) -> list[str]:
    return [
        sys.executable, os.path.abspath(__file__), "--worker",
        "--out", str(out), "--seed", str(int(args.seed)), "--profile", str(args.profile),
        "--checkpoint-every", str(int(args.checkpoint_every)),
        "--status-every", str(int(args.status_every)),
        "--max-steps", str(int(args.max_steps)),
    ]


def supervise(args: argparse.Namespace, out: Path) -> int:
    while True:
        worker = subprocess.Popen(_worker_command(args, out), cwd=ROOT)
        try:
            code = int(worker.wait())
        except KeyboardInterrupt:
            worker.terminate(); worker.wait(); raise
        if code == RESTART_FOR_CAPACITY:
            print(
                "CNO supervisor: fresh GPU worker allocation "
                + json.dumps(_read_capacity(out), ensure_ascii=False, sort_keys=True),
                flush=True,
            )
            continue
        return code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="results/cno_v1/world1_128x128")
    ap.add_argument("--seed", type=int, default=77001)
    ap.add_argument(
        "--profile", choices=("capacitygate32", "gate32", "baseline128"),
        default="baseline128",
    )
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--status-every", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = run until externally stopped")
    args = ap.parse_args()
    if args.checkpoint_every <= 0 or args.status_every <= 0:
        raise SystemExit("checkpoint/status interval must be >0")
    out = Path(args.out)
    if args.worker:
        raise SystemExit(run(
            out, seed=args.seed, profile=args.profile,
            checkpoint_every=args.checkpoint_every, status_every=args.status_every,
            max_steps=args.max_steps,
        ))
    with _exclusive_lock(out):
        raise SystemExit(supervise(args, out))


if __name__ == "__main__":
    main()
