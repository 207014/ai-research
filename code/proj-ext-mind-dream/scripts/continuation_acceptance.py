"""Continuation acceptance: two independent processes, uniform course config.

Verifies that a byte-identical replica of the live character subject can be:
1. Restored and taught phase 1 (up to 8 lessons) in an isolated process.
2. Saved, then re-restored in a second isolated process that verifies
   byte-identical recovery of the phase-1 saved state before teaching phase 2.

Key invariants:
- The replica is the ONLY writable subject copy.  Logs and receipts live in
  the run directory, never in the live subject directory.
- Full SHA-256 file digests are compared (not truncated).
- All Windows reparse points (symlinks AND directory junctions) are rejected
  in the source directory before copying.
- Course config is defined once (COURSE) and passed uniformly to both
  authorization and teaching calls so count/window/opportunities never drift.
- param_diff recursively flattens dict-valued weight tables; the previous
  version only covered node_biases and edges.
- Phase-2 comparison happens before any teaching via expected_restored_state.
- Both phases must produce at least one new settled evaluation and at least
  one nonzero parameter change; missing either is a FAILED run.
- The receipt is written atomically with a fixed PASSED/FAILED status and an
  explicit exit code; a phase that never ran stays ``"not_run"``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing
import os
import pathlib
import shutil
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

SUBJECT = PROJECT / "work" / "character_subject"

# Single authoritative course configuration shared by authorization and teaching.
COURSE = dict(count=8, window=36, opportunities=26)


# ---------------------------------------------------------------------------
# File-digest and reparse-point helpers
# ---------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _script_sha256() -> str:
    """SHA-256 of this script file itself, for receipt reproducibility."""
    return _sha256_bytes(pathlib.Path(__file__).read_bytes())


def _is_reparse_point(path: pathlib.Path) -> bool:
    """True for any Windows reparse point (symlink OR junction point).

    ``Path.is_symlink()`` only catches symlinks; junctions are a separate
    reparse-point type.  ``os.lstat`` exposes ``st_file_attributes`` on
    Windows; bit 0x400 is FILE_ATTRIBUTE_REPARSE_POINT for both kinds.
    A stat failure is treated as a reparse point (fail closed).
    """
    try:
        st = os.lstat(str(path))
        return bool(getattr(st, "st_file_attributes", 0) & 0x400)
    except OSError:
        return True


def file_digests(root: pathlib.Path) -> dict[str, str]:
    """Full SHA-256 of every file under root, keyed by relative POSIX path."""
    root = pathlib.Path(root)
    out = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and not _is_reparse_point(f):
            rel = str(f.relative_to(root)).replace("\\", "/")
            out[rel] = _sha256_bytes(f.read_bytes())
    return out


def reject_reparse_points(root: pathlib.Path) -> None:
    """Raise if any Windows reparse point (symlink or junction) exists under root.

    The root directory itself is checked first; then every entry beneath it.
    """
    root = pathlib.Path(root)
    if _is_reparse_point(root):
        raise RuntimeError(f"source root is a reparse point: {root}")
    for entry in root.rglob("*"):
        if _is_reparse_point(entry):
            raise RuntimeError(f"source contains a reparse point: {entry}")


# ---------------------------------------------------------------------------
# Parameter projection and diff
# ---------------------------------------------------------------------------

LEARNING_KEYS = (
    "input_weights", "gate_weights", "prediction_weights", "prediction_bias",
    "observation_effects", "action_effects", "conditional_effects",
)


def _flatten(obj: object, path: str, out: dict[str, float]) -> None:
    """Recursively flatten obj into out, mapping path → float leaf values.

    dict → iterate over sorted keys; list/tuple → iterate by index;
    int/float → record; None → skip (absent node bias); anything else → error.
    """
    if isinstance(obj, dict):
        for k, v in sorted(obj.items()):
            _flatten(v, f"{path}.{k}", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _flatten(v, f"{path}[{i}]", out)
    elif isinstance(obj, (int, float)):
        out[path] = float(obj)
    elif obj is None:
        pass  # absent optional values (e.g. a missing node bias) are skipped
    else:
        raise ValueError(
            f"non-numeric value at {path!r}: {type(obj).__name__!r} = {obj!r}")


def parameter_projection(state: dict) -> dict:
    """Project only the genuinely learnable parameters out of a state dict."""
    core = state["core"]
    out = {}
    for key in LEARNING_KEYS:
        v = core.get(key)
        if v is not None:
            out[key] = copy.deepcopy(v)
    out["node_biases"] = [node.get("bias") for node in core.get("nodes", [])]
    out["edges"] = [
        (edge.get("source"), edge.get("target"), edge.get("weight"))
        for edge in core.get("edges", [])
    ]
    return out


def param_diff(before_proj: dict, after_proj: dict) -> dict:
    """Count changed parameter fields and bound the maximum absolute change.

    Recursively flattens dict-valued weight tables so that all six learning-key
    entries are covered, not just node_biases and edges.  Structural changes
    (added or removed paths) are reported separately and do not contribute to
    changed_fields; they indicate a topology change rather than a weight update.
    """
    before_flat: dict[str, float] = {}
    after_flat: dict[str, float] = {}
    for key in (*LEARNING_KEYS, "node_biases"):
        bv = before_proj.get(key)
        av = after_proj.get(key)
        if bv is None and av is None:
            continue
        if bv is None or av is None:
            return {"changed_fields": 0, "max_abs_change": 0.0,
                    "structural_change": f"key {key!r} absent in one snapshot"}
        _flatten(bv, key, before_flat)
        _flatten(av, key, after_flat)

    # Edges: a topology change (different count or different (src,tgt) pairs)
    # is a structural change, not a numeric parameter change.  Only when the
    # topology is identical do we compare the weights by position.
    be = before_proj.get("edges", [])
    ae = after_proj.get("edges", [])
    if len(be) != len(ae):
        return {"changed_fields": 0, "max_abs_change": 0.0,
                "structural_change": {"edge_count_before": len(be), "edge_count_after": len(ae)}}
    for i, (e_b, e_a) in enumerate(zip(be, ae)):
        # (source, target) must match; different topology = structural change.
        if (e_b[0], e_b[1]) != (e_a[0], e_a[1]):
            return {"changed_fields": 0, "max_abs_change": 0.0,
                    "structural_change": {"edge_topology_mismatch_at": i}}
        if e_b[2] is None or e_a[2] is None:
            raise ValueError(f"edge weight is None at index {i}")
        before_flat[f"edges[{i}].weight"] = float(e_b[2])
        after_flat[f"edges[{i}].weight"] = float(e_a[2])

    added = sorted(set(after_flat) - set(before_flat))
    removed = sorted(set(before_flat) - set(after_flat))
    if added or removed:
        return {"changed_fields": 0, "max_abs_change": 0.0,
                "structural_change": {"added": added[:8], "removed": removed[:8]}}

    common = list(before_flat)
    # Numeric change count: only same-coordinate numerical differences.
    changed = sum(before_flat[p] != after_flat[p] for p in common)
    diffs = [abs(after_flat[p] - before_flat[p]) for p in common]
    max_abs = max(diffs) if diffs else 0.0
    return {"changed_fields": changed, "max_abs_change": max_abs}


def new_evaluation_ids(before_evals: dict, after_evals: dict) -> list[str]:
    """Evaluation IDs present after a phase but not before it."""
    return sorted(set(after_evals) - set(before_evals))


# ---------------------------------------------------------------------------
# Phase workers (run in separate processes via multiprocessing spawn)
# ---------------------------------------------------------------------------

def _phase1_worker(replica: str, result_file: str) -> None:
    """Phase-1 process: maintenance → authorize → teach → save.

    Writes a JSON result file and exits 0 on success, 1 on failure.
    """
    import json as _json
    import sys as _sys
    import traceback as _tb
    replica = pathlib.Path(replica)
    result_path = pathlib.Path(result_file)
    result: dict = {"status": "FAILED", "error": None}
    try:
        from mind_seed import SeedCore, SeedRuntime
        from mind_seed.organ import CharacterOrgan
        from mind_seed.future import posterior_bounds

        runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(),
                                    checkpoint_dir=replica)
        if not runtime.restore_latest():
            raise RuntimeError("replica restore_latest returned False")

        result["maintenance_before_digest"] = runtime.state_digest()

        # Close the falsified course contract if present.
        if runtime.future is not None:
            support = posterior_bounds(runtime)
            result["pre_close_posterior"] = support
            if support["status"] != "MODEL_CLASS_FALSIFIED":
                raise RuntimeError(
                    f"unexpected non-falsified posterior: {support['status']}")
            close_result = runtime.close_failed_future(
                expected_state_digest=runtime.state_digest(),
                reason="continuation_acceptance_close_falsified_course",
                authority="owner",
            )
            result["close_result"] = close_result
            runtime.save_checkpoint()

        result["maintenance_after_digest"] = runtime.state_digest()

        # Authorize a fresh course with the canonical config.
        from scripts.teach import authorize_course
        authorize_course(runtime, b"ABCD", **COURSE)
        runtime.save_checkpoint()
        result["post_authorize_digest"] = runtime.state_digest()

        # Phase-1 teaching: capture state for restore comparison.
        from scripts.teach import run
        phase1 = run(str(replica), lessons=8, stage="ABCD", budget=0,
                     capture_state=True, **COURSE)
        result["phase1_raw"] = {
            "lessons": len(phase1.get("lessons", [])),
            "stop_reason": phase1.get("stop_reason"),
            "after": phase1.get("after"),
            "acceptance_states_present": "acceptance_states" in phase1,
        }
        if "acceptance_states" not in phase1:
            raise RuntimeError("phase 1 did not capture acceptance states")
        acc = phase1["acceptance_states"]
        result["phase1_restored_state"] = acc["restored"]
        result["phase1_before_save_state"] = acc["before_save"]
        result["phase1_param_diff"] = param_diff(
            parameter_projection(acc["restored"]),
            parameter_projection(acc["before_save"]),
        )
        result["phase1_new_evaluations"] = new_evaluation_ids(
            acc["restored"].get("evaluations", {}),
            acc["before_save"].get("evaluations", {}),
        )
        if len(phase1.get("lessons", [])) < 1:
            raise RuntimeError("phase 1 produced no lessons")
        if not result["phase1_new_evaluations"]:
            raise RuntimeError("phase 1 produced no new settled evaluations")
        if result["phase1_param_diff"]["changed_fields"] == 0:
            raise RuntimeError("phase 1 produced no parameter changes")

        result["status"] = "OK"
    except BaseException as exc:
        result["status"] = "FAILED"
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": _tb.format_exc(),
        }

    result_path.write_text(
        _json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _sys.exit(0 if result["status"] == "OK" else 1)


def _phase2_worker(replica: str, phase1_before_save: dict, result_file: str) -> None:
    """Phase-2 process: restore → compare → teach → verify.

    Restores the replica (which now holds phase-1's saved checkpoint), verifies
    byte-identical recovery against phase1_before_save *before* any teaching,
    then runs phase 2.
    """
    import json as _json
    import os as _os
    import sys as _sys
    import traceback as _tb
    replica = pathlib.Path(replica)
    result_path = pathlib.Path(result_file)
    result: dict = {"status": "FAILED", "error": None}
    try:
        from scripts.teach import run
        # Pass expected_restored_state so run() verifies recovery before teaching.
        phase2 = run(str(replica), lessons=8, stage="ABCD", budget=0,
                     capture_state=True, expected_restored_state=phase1_before_save,
                     **COURSE)
        result["phase2_raw"] = {
            "lessons": len(phase2.get("lessons", [])),
            "stop_reason": phase2.get("stop_reason"),
            "after": phase2.get("after"),
        }
        if "acceptance_states" not in phase2:
            raise RuntimeError("phase 2 did not capture acceptance states")
        acc2 = phase2["acceptance_states"]
        result["phase2_param_diff"] = param_diff(
            parameter_projection(acc2["restored"]),
            parameter_projection(acc2["before_save"]),
        )
        result["phase2_new_evaluations"] = new_evaluation_ids(
            acc2["restored"].get("evaluations", {}),
            acc2["before_save"].get("evaluations", {}),
        )
        # Record state digests so the receipt is auditable without the full state.
        from mind_seed.schema import sha256_json as _sha256_json, freeze_json as _freeze
        result["phase2_restored_state_digest"] = _sha256_json(_freeze(acc2["restored"]))
        result["phase2_before_save_digest"] = _sha256_json(_freeze(acc2["before_save"]))
        result["phase2_pid"] = _os.getpid()
        if len(phase2.get("lessons", [])) < 1:
            raise RuntimeError("phase 2 produced no lessons")
        if not result["phase2_new_evaluations"]:
            raise RuntimeError("phase 2 produced no new settled evaluations")
        if result["phase2_param_diff"]["changed_fields"] == 0:
            raise RuntimeError("phase 2 produced no parameter changes")

        result["status"] = "OK"
    except BaseException as exc:
        result["status"] = "FAILED"
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": _tb.format_exc(),
        }

    result_path.write_text(
        _json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _sys.exit(0 if result["status"] == "OK" else 1)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    run_id = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    run_dir = PROJECT / "work" / "continuation_acceptance" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    replica = run_dir / "subject"

    receipt: dict = {
        "kind": "continuation_acceptance",
        "run_id": run_id,
        "status": "RUNNING",
        "script_sha256": _script_sha256(),
        "phase1": "not_run",
        "phase2": "not_run",
        "project_root": str(PROJECT),
        "subject": str(SUBJECT),
        "replica": str(replica),
        "git_commit": None,
        "course_config": COURSE,
        "error": None,
    }

    import subprocess as _sp
    try:
        receipt["git_commit"] = _sp.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT)
        ).decode().strip()
    except Exception as exc:
        receipt["git_commit"] = f"unknown: {exc}"

    exit_code = 1

    try:
        # 1. Build a byte-identical replica.
        reject_reparse_points(SUBJECT)
        before_manifest = file_digests(SUBJECT)
        receipt["original_manifest_before"] = before_manifest
        shutil.copytree(SUBJECT, replica)
        after_copy_manifest = file_digests(SUBJECT)
        copied_manifest = file_digests(replica)
        if before_manifest != after_copy_manifest:
            raise RuntimeError("subject changed during copy; snapshot invalid")
        if copied_manifest != before_manifest:
            raise RuntimeError("replica file set or content differs from source")
        receipt["replica_identical_before_maintenance"] = True

        # 2. Phase 1: maintenance + authorize + teach in an isolated process.
        ctx = multiprocessing.get_context("spawn")
        p1_result_file = run_dir / "phase1_result.json"
        p1 = ctx.Process(
            target=_phase1_worker,
            args=(str(replica), str(p1_result_file)),
            daemon=False,
        )
        p1.start()
        p1.join()
        p1_result = json.loads(p1_result_file.read_text("utf-8")) if p1_result_file.exists() else {}
        receipt["phase1"] = {
            k: v for k, v in p1_result.items()
            if k not in ("phase1_restored_state", "phase1_before_save_state")
        }
        for key in ("maintenance_before_digest", "maintenance_after_digest",
                    "post_authorize_digest", "pre_close_posterior", "close_result"):
            if key in p1_result:
                receipt[key] = p1_result[key]
        if p1.exitcode != 0 or p1_result.get("status") != "OK":
            raise RuntimeError(f"phase-1 process exited with code {p1.exitcode}")

        # 3. Phase 2: re-restore + compare + teach in a second isolated process.
        phase1_before_save = p1_result.get("phase1_before_save_state")
        if phase1_before_save is None:
            raise RuntimeError("phase-1 result missing before_save state")
        p2_result_file = run_dir / "phase2_result.json"
        p2 = ctx.Process(
            target=_phase2_worker,
            args=(str(replica), phase1_before_save, str(p2_result_file)),
            daemon=False,
        )
        p2.start()
        p2.join()
        p2_result = json.loads(p2_result_file.read_text("utf-8")) if p2_result_file.exists() else {}
        receipt["phase2"] = p2_result
        # phase2_restore_match is True only when the phase-2 process itself
        # reports OK; a restore-comparison failure inside run() raises and the
        # process exits non-zero, leaving status as FAILED.
        receipt["phase2_restore_match"] = (p2_result.get("status") == "OK")
        receipt["phase2_exit_code"] = p2.exitcode
        receipt["phase2_pid"] = p2.pid
        if p2.exitcode != 0 or p2_result.get("status") != "OK":
            raise RuntimeError(f"phase-2 process exited with code {p2.exitcode}")

        # 4. Verify the live subject is untouched.
        try:
            final_manifest = file_digests(SUBJECT)
        except Exception as exc:
            raise RuntimeError(f"final subject manifest read failed: {exc}") from exc
        receipt["original_manifest_after"] = final_manifest
        if final_manifest != before_manifest:
            raise RuntimeError("live subject files changed during acceptance")

        receipt["status"] = "PASSED"
        exit_code = 0

    except BaseException as exc:
        receipt["status"] = "FAILED"
        receipt["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        exit_code = 1
    finally:
        # Always re-check the live subject; force FAILED if it changed.
        try:
            final_manifest = file_digests(SUBJECT)
            receipt["original_manifest_after"] = final_manifest
            if ("original_manifest_before" in receipt
                    and final_manifest != receipt["original_manifest_before"]):
                receipt["status"] = "FAILED"
                receipt["subject_violation"] = True
                exit_code = 1
        except Exception as exc:
            receipt["manifest_final_check_error"] = str(exc)
            receipt["status"] = "FAILED"
            exit_code = 1

        # Atomic receipt write.
        temp = run_dir / "receipt.tmp"
        temp.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(run_dir / "receipt.json")

    return exit_code


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
