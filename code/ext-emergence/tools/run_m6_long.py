"""Continuous checkpointed M6 world for unattended evolution.

This is an exploratory long-running world, not an official parameter-selection experiment.
It uses the frozen M6 physical law.  Body/contact/junction array sizes are engineering storage
only. If one fills, the censored step is rejected and that GPU worker exits. A process-level
supervisor starts a fresh Python/Vulkan worker from the latest exact checkpoint with a larger
allocation and deterministically replays the interval. Finite conserved material and energy
therefore bound ecology; the scientific world has no fixed body/contact/junction ceiling.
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


@contextmanager
def _exclusive_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".m6_long.lock"
    fh = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0"); fh.flush()
            fh.seek(0)
            try: msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc: raise RuntimeError(f"已有 M6 long runner 正在写 {root}") from exc
        else:
            import fcntl
            try: fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc: raise RuntimeError(f"已有 M6 long runner 正在写 {root}") from exc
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
        except OSError: pass
        fh.close()


def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _new_config(seed: int, profile: str):
    from alife.gpu.m6_config import M6Config
    if profile == "legacy48":
        return M6Config(
            seed=int(seed), grid=48, n_init=75, n_max=300,
            max_contacts=16384, max_junctions=4096, genome_max_instructions=128,
            signal_channels=3, total_material_mass=375.0,
        )
    if profile != "baseline192":
        raise ValueError(f"unknown M6 long profile: {profile}")
    # Full M6 baseline density.  n_max/contact/junction values below are only initial GPU
    # allocations, not biological ceilings: the runner rolls back and expands them on demand.
    return M6Config(
        seed=int(seed), grid=192, n_init=1200, n_max=4096,
        max_contacts=4096, max_junctions=1024, genome_max_instructions=128,
        signal_channels=3, total_material_mass=6000.0,
    )


def _read_capacity_overrides(out: Path) -> dict[str, int]:
    path = out / "capacity.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        raw = json.load(fh)
    return {k: int(raw[k]) for k in ("n_max", "max_contacts", "max_junctions") if k in raw}


def _expanded_capacity(cfg, before: dict[str, int], after: dict[str, int]) -> dict[str, int] | None:
    hit_unit = int(after.get("unit", 0)) > int(before.get("unit", 0))
    hit_contact = int(after.get("contact", 0)) > int(before.get("contact", 0))
    hit_junction = int(after.get("junction", 0)) > int(before.get("junction", 0))
    if not (hit_unit or hit_contact or hit_junction):
        return None
    out = {
        "n_max": int(cfg.n_max),
        "max_contacts": int(cfg.max_contacts),
        "max_junctions": int(cfg.max_junctions),
    }
    if hit_unit:
        out["n_max"] = max(int(cfg.n_max) * 2, int(cfg.n_max) + 1024)
    if hit_contact:
        out["max_contacts"] = max(int(cfg.max_contacts) * 2, int(cfg.max_contacts) + 65536)
    if hit_junction:
        out["max_junctions"] = max(int(cfg.max_junctions) * 2, int(cfg.max_junctions) + 16384)
    return out


def _status(
    engine, started_wall: float, resumed_from: int, *, material_total_micro: int | None = None
) -> dict:
    u = engine.units
    phase = u.phase.to_numpy()
    structure_mask = phase == 1
    structures, constructing = engine.structure_counts()
    lengths = u.genome_len.to_numpy()[structure_mask]
    masses = u.body_mass_host()[structure_mask]
    frag = u.fragment_mode.to_numpy()
    counters = engine.capacity_counters_host()
    return {
        "engine": "M6Engine",
        "step": int(engine.t),
        "resumed_from_step": int(resumed_from),
        "wall_seconds_this_process": float(time.time() - started_wall),
        "structure_state": {"empty": int(np.count_nonzero(phase == 0)), "structures": structures, "constructing": constructing},
        "descendants_ever_started": int(engine.construction.pid_counter[0]) - int(engine.cfg.n_init),
        "junctions": int(engine.junction_count_host()),
        "open_fragment_sessions": int(np.count_nonzero(frag)),
        "material_total_micro": int(
            engine.material_total_micro_host() if material_total_micro is None else material_total_micro
        ),
        "material_expected_micro": int(engine.cfg.total_material_micro()),
        "stored_energy": float(engine.stored_energy_host()),
        "capacity_blocked": counters,
        "engineering_capacity": {
            "body_slots": int(engine.cfg.n_max),
            "contact_slots": int(engine.cfg.max_contacts),
            "junction_slots": int(engine.cfg.max_junctions),
        },
        "structure_genome_len": {
            "min": int(lengths.min()) if lengths.size else None,
            "mean": float(lengths.mean()) if lengths.size else None,
            "max": int(lengths.max()) if lengths.size else None,
        },
        "structure_body_mass": {
            "min": float(masses.min()) if masses.size else None,
            "mean": float(masses.mean()) if masses.size else None,
            "max": float(masses.max()) if masses.size else None,
        },
        "last_step_energy": {
            "pump_system_added": float(engine.fields.pump_system_energy_added[None]),
            "explicit_dissipated": float(engine.fields.explicit_energy_dissipated[None]),
        },
    }


def run(
    out: Path, *, seed: int, profile: str, checkpoint_every: int, status_every: int,
    motion_every: int, preview_every: int, max_steps: int,
) -> int:
    from alife.gpu.m6_checkpoint import load_latest, save_checkpoint
    from alife.gpu.m6_engine import M6Engine
    from alife.gpu.m6_preview import write_m6_motion_snapshot, write_m6_preview_snapshot
    import taichi as ti

    checkpoints = out / "checkpoints"
    observer = out / "observer"
    latest = checkpoints / "latest.json"
    capacity_overrides = _read_capacity_overrides(out)
    if latest.exists():
        engine = load_latest(checkpoints, capacity_overrides=capacity_overrides)
        resumed_from = int(engine.t)
        print(f"M6 resume step={engine.t}", flush=True)
    else:
        engine = M6Engine(_new_config(seed, profile), standing_variation=True)
        resumed_from = 0
        save_checkpoint(engine, checkpoints, keep=3)
        print(f"M6 new world seed={seed} step=0", flush=True)

    display_name = f"M6 · {int(engine.cfg.grid)}×{int(engine.cfg.grid)} 长期世界"
    world_id = f"m6_long_{int(engine.cfg.grid)}x{int(engine.cfg.grid)}"
    write_m6_preview_snapshot(
        engine, observer,
        world_id=world_id,
        display_name=display_name,
    )
    write_m6_motion_snapshot(engine, observer)

    expected_matter = int(engine.cfg.total_material_micro())
    started = time.time()
    last_status_wall = started
    last_compute_seconds = 0.0
    accepted_capacity_counters = engine.capacity_counters_host()
    while max_steps <= 0 or int(engine.t) < int(max_steps):
        compute_started = time.perf_counter()
        engine.step()
        # Kernel launches may be asynchronous: synchronize before reporting real step compute time.
        ti.sync()
        last_compute_seconds = time.perf_counter() - compute_started
        after_capacity = engine.capacity_counters_host()
        expanded = _expanded_capacity(engine.cfg, accepted_capacity_counters, after_capacity)
        if expanded is not None:
            # The just-computed step experienced engineering censorship and is never accepted.
            # Persist only the next storage allocation request, then terminate this GPU worker.
            # A fresh process owns the enlarged Vulkan runtime and replays from the latest exact
            # checkpoint, so Taichi runtime lifetime is never mixed with scientific-world lifetime.
            expanded.update({
                "requested_after_rejected_step": int(engine.t),
                "rollback_checkpoint_step": int(json.loads((checkpoints / "latest.json").read_text(encoding="utf-8-sig"))["step"]),
            })
            _atomic_json(out / "capacity.json", expanded)
            print("M6 engineering capacity hit; rejected step and expanding: " + json.dumps(expanded, ensure_ascii=False), flush=True)
            return RESTART_FOR_CAPACITY
        accepted_capacity_counters = after_capacity

        # Exact integer conservation is a world invariant already enforced by the transfer laws.
        # Audit at every persistence/reporting boundary, not by copying the whole world to the
        # host after every physical step. A broken interval is therefore detected before it can
        # become an accepted checkpoint.
        material_total = None
        audit_material = (
            int(engine.t) % int(status_every) == 0
            or int(engine.t) % int(checkpoint_every) == 0
        )
        if audit_material:
            material_total = int(engine.material_total_micro_host())
            if material_total != expected_matter:
                raise RuntimeError(
                    f"M6 物质账本破裂 step={engine.t}: {material_total} != {expected_matter}"
                )
        if int(engine.t) % int(motion_every) == 0:
            write_m6_motion_snapshot(engine, observer)
        if int(engine.t) % int(preview_every) == 0:
            write_m6_preview_snapshot(
                engine, observer,
                world_id=world_id,
                display_name=display_name,
            )
        if int(engine.t) % int(status_every) == 0:
            s = _status(
                engine, started, resumed_from,
                material_total_micro=material_total,
            )
            s["last_compute_seconds"] = float(last_compute_seconds)
            now = time.time(); dt = max(1e-9, now - last_status_wall)
            s["recent_steps_per_second"] = float(status_every / dt)
            last_status_wall = now
            _atomic_json(out / "status.json", s)
            print(json.dumps(s, ensure_ascii=False, separators=(",", ":")), flush=True)
        if int(engine.t) % int(checkpoint_every) == 0:
            save_checkpoint(engine, checkpoints, keep=3)

    final_material_total = int(engine.material_total_micro_host())
    if final_material_total != expected_matter:
        raise RuntimeError(
            f"M6 物质账本破裂 step={engine.t}: {final_material_total} != {expected_matter}"
        )
    save_checkpoint(engine, checkpoints, keep=3)
    _atomic_json(
        out / "status.json",
        _status(
            engine, started, resumed_from,
            material_total_micro=final_material_total,
        ),
    )
    return 0


def _worker_command(args: argparse.Namespace, out: Path) -> list[str]:
    return [
        sys.executable,
        os.path.abspath(__file__),
        "--worker",
        "--out", str(out),
        "--seed", str(int(args.seed)),
        "--profile", str(args.profile),
        "--checkpoint-every", str(int(args.checkpoint_every)),
        "--status-every", str(int(args.status_every)),
        "--motion-every", str(int(args.motion_every)),
        "--preview-every", str(int(args.preview_every)),
        "--max-steps", str(int(args.max_steps)),
    ]


def supervise(args: argparse.Namespace, out: Path) -> int:
    """Own one world while disposable child processes own individual Vulkan runtimes."""
    while True:
        worker = subprocess.Popen(_worker_command(args, out), cwd=ROOT)
        try:
            code = int(worker.wait())
        except KeyboardInterrupt:
            worker.terminate()
            worker.wait()
            raise
        if code == RESTART_FOR_CAPACITY:
            allocation = _read_capacity_overrides(out)
            print(
                "M6 supervisor: fresh GPU worker allocation "
                + json.dumps(allocation, ensure_ascii=False, sort_keys=True),
                flush=True,
            )
            continue
        return code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="results/m6_long/world2_192x192")
    ap.add_argument("--seed", type=int, default=66001)
    ap.add_argument("--profile", choices=("legacy48", "baseline192"), default="baseline192")
    ap.add_argument("--checkpoint-every", type=int, default=20)
    ap.add_argument("--status-every", type=int, default=20)
    ap.add_argument("--motion-every", type=int, default=1,
                    help="observer-only motion snapshot interval; default every physical step")
    ap.add_argument("--preview-every", type=int, default=50,
                    help="full scientific observer snapshot interval; motion remains independent")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = continuous until externally stopped")
    args = ap.parse_args()
    if args.checkpoint_every <= 0 or args.status_every <= 0 or args.motion_every <= 0 or args.preview_every <= 0:
        raise SystemExit("checkpoint/status/motion/preview interval must be > 0")
    out = Path(args.out)
    if args.worker:
        raise SystemExit(run(
            out, seed=args.seed, profile=args.profile, checkpoint_every=args.checkpoint_every,
            status_every=args.status_every, motion_every=args.motion_every,
            preview_every=args.preview_every, max_steps=args.max_steps,
        ))
    with _exclusive_lock(out):
        raise SystemExit(supervise(args, out))


if __name__ == "__main__":
    main()
