#!/usr/bin/env python3
"""Bounded device-local cross-dispatch synchronization probe.

The executable keeps the logical ``activation.layer0.final_hidden`` edge
device-local and binds its bounded-probe representation
``layer0_final_hidden_f32`` to the router descriptor set in the same Vulkan
device and primary command buffer.  A readback is made only after the router
dispatch for comparison.  This is a T=1..4 transport probe, not a 70-layer
runtime or a capability claim.  Artifact names are resolved against the
project naming contract; legacy aliases are not accepted as production
outputs.
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import struct
import subprocess
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
NAMING_CONTRACT = ROOT / "mimo-artifact-naming-contract-v1.json"
CANONICAL_HIDDEN_BUFFER = "layer0_final_hidden_f32"
CANONICAL_GATE = "device_local_cross_dispatch_sync"
ROUTER_SYNC_ONLY_STAGE = "layer1_router_sync_only"
SEMANTIC_SWA_T1_STAGE = "layer1_router_sync_plus_input_rms_qkv_append_swa_oproj_residual_postnorm_topk_route_t1"
SEMANTIC_FULL_MOE_T1_STAGE = "full_moe_global_page_state_plus_top8_moe_t1"
READY_TIMEOUT_SECONDS = 30.0
JOB_RESULT_TIMEOUT_SECONDS = 120.0
STARTUP_PHASE_MARKER_PREFIXES = (
    "PIPELINES_",
    "BUFFERS_",
    "DESCRIPTORS_",
    "STATIC_UPLOAD_",
    "RESIDENT_BANK_UPLOAD_",
)
import sys

sys.path.insert(0, str(HERE.parent))
from mimo_bf16_attention_semantic_probe import build_rotary_tables  # noqa: E402
from mimo_layer_spec_resolver import (  # noqa: E402
    LAYER_TABLE,
    build_layer_dispatch_plan,
    load_layer_table,
    sha256_path,
)
from mimo_range_reader import RangeReader  # noqa: E402
from mimo_expert_page_manager import ExpertPageManager  # noqa: E402
from mimo_static_preflight import run_preflight  # noqa: E402


HIDDEN = 6144
ROPE_DIM = 64
ROUTER_ROWS = 384
RESIDENT_TOP8_COUNT = 8
PAGE_REQUEST_WORDS = 8
PAGE_REQUEST_BYTES = RESIDENT_TOP8_COUNT * PAGE_REQUEST_WORDS * 4
PAGE_REQUESTED = 1
PAGE_READY = 2
PAGE_REJECTED = 3
RESIDENT_BANK_KEYS = (
    "gate",
    "gate_scale",
    "up",
    "up_scale",
    "down",
    "down_scale",
)
RESIDENT_BANK_BYTES = {
    "gate": 8 * 6_291_456,
    "gate_scale": 8 * 393_216,
    "up": 8 * 6_291_456,
    "up_scale": 8 * 393_216,
    "down": 8 * 6_291_456,
    "down_scale": 8 * 393_216,
}
DEFAULT_RESIDENT_ABI_INVENTORY = ROOT / "reports" / "mimo-layer1-top8-page-bank-abi-inventory.json"
DEFAULT_FULL_MOE_INPUT = ROOT / "reports" / "mimo-layer6-chain-output-to-7.npz"
PAYLOAD_MANIFEST = ROOT / "mimo-layer-payload-manifest.json"


def load_payload_manifest(source: Path, layer_table_sha256: str) -> dict[str, Any]:
    """Load and bind the one layer payload contract to the current teacher."""
    if not PAYLOAD_MANIFEST.is_file():
        raise RuntimeError(f"canonical payload manifest is missing: {PAYLOAD_MANIFEST}")
    manifest = json.loads(PAYLOAD_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("schema") != "mimo-v2.6-layer-payload-manifest/v1":
        raise RuntimeError(f"unsupported payload manifest schema: {manifest.get('schema')!r}")
    if manifest.get("status") != "active_source_of_truth":
        raise RuntimeError("payload manifest is not active")
    source_info = manifest.get("source")
    if not isinstance(source_info, dict) or Path(str(source_info.get("model_dir", ""))).resolve() != source.resolve():
        raise RuntimeError("payload manifest teacher source mismatch")
    for key in ("config", "index"):
        record = source_info.get(key)
        if not isinstance(record, dict):
            raise RuntimeError(f"payload manifest source.{key} is missing")
        source_file = source / ("config.json" if key == "config" else "model.safetensors.index.json")
        if not source_file.is_file() or sha256_path(source_file) != record.get("sha256"):
            raise RuntimeError(f"payload manifest source.{key} identity drift")
    table_info = manifest.get("layer_table")
    if not isinstance(table_info, dict) or table_info.get("sha256") != layer_table_sha256:
        raise RuntimeError("payload manifest layer table identity drift")
    rows = manifest.get("layers")
    if not isinstance(rows, list) or len(rows) != 70 or [row.get("layer") for row in rows] != list(range(70)):
        raise RuntimeError("payload manifest must contain layers 0..69 exactly once")
    summary = manifest.get("summary", {})
    if summary.get("full_dense") != 1 or summary.get("full_moe") != 9 or summary.get("swa_moe") != 60:
        raise RuntimeError("payload manifest executor counts drift")
    if manifest.get("safety", {}).get("runtime_ready") is not False:
        raise RuntimeError("payload manifest cannot claim runtime_ready")
    return manifest


def manifest_layer_names(manifest: dict[str, Any], layer: int, expert: int | None = None) -> dict[str, str]:
    rows = manifest["layers"]
    row = rows[int(layer)]
    names = {
        str(logical): str(record["name"])
        for logical, record in row.get("tensors", {}).items()
        if isinstance(record, dict) and isinstance(record.get("name"), str)
    }
    if expert is not None:
        page = row.get("expert_page")
        if not isinstance(page, dict):
            raise RuntimeError(f"layer {layer} has no routed expert page contract")
        for projection, spec in page["projections"].items():
            names[f"expert_{projection}"] = spec["weight"].format(layer=int(layer), expert=int(expert))
            names[f"expert_{projection}_scale"] = spec["weight_scale"].format(layer=int(layer), expert=int(expert))
    return names


def stage_swa_attention_payload(
    *,
    layer: int,
    payloads: dict[str, bytes],
    layer_table: dict[str, Any],
    tokens: int,
    position: int,
    work: Path,
) -> dict[str, Path]:
    """Stage one layer-keyed SWA attention payload bundle.

    The layer table supplies the attention contract; the caller only supplies
    bytes already resolved through the canonical payload manifest.  Keeping
    this as one function prevents Layer2/Layer3 (and later rows) from growing
    separate naming, geometry, or rotary-table implementations.
    """
    if isinstance(layer, bool) or not 0 <= int(layer) < 70:
        raise ValueError(f"SWA attention layer must be in [0, 69], got {layer!r}")
    row = layer_table["layers"][int(layer)]
    attention = row.get("attention", {})
    if attention.get("kind") != "sliding_window" or attention.get("window") != 128 or not attention.get("sink_bias"):
        raise ValueError(f"layer {layer} is not the canonical SWA attention variant")
    prefix = f"layer{int(layer)}"
    required = {
        "input_norm": f"{prefix}_input_norm",
        "qkv": f"{prefix}_qkv",
        "qkv_scale": f"{prefix}_qkv_scale",
        "oproj": f"{prefix}_oproj",
        "post_norm": f"{prefix}_post_norm",
        "sink": f"{prefix}_sink",
        "router_weight": f"{prefix}_router_weight",
        "router_correction": f"{prefix}_router_correction",
    }
    missing = [name for name in required.values() if name not in payloads]
    if missing:
        raise RuntimeError(f"layer {layer} SWA payload bytes are missing: {missing}")
    files: dict[str, Path] = {}
    for logical, payload_key in required.items():
        destination = work / f"{prefix}_{logical}.bin"
        destination.write_bytes(payloads[payload_key])
        files[f"{prefix}_{logical}"] = destination
    theta = float(attention["rope_theta"])
    cos, sin = build_rotary_tables(tokens, position, theta)
    cos_path = work / f"{prefix}_cos.bin"
    sin_path = work / f"{prefix}_sin.bin"
    cos_path.write_bytes(np.asarray(cos.float().cpu().numpy(), dtype="<f4").tobytes())
    sin_path.write_bytes(np.asarray(sin.float().cpu().numpy(), dtype="<f4").tobytes())
    files[f"{prefix}_cos"] = cos_path
    files[f"{prefix}_sin"] = sin_path
    return files


def read_page_manager_requests(path: Path) -> list[dict[str, int]]:
    """Read the canonical GPU request records; no host route inference."""
    raw = path.read_bytes() if path.is_file() else b""
    if len(raw) != PAGE_REQUEST_BYTES:
        raise RuntimeError(f"page manager request ABI geometry mismatch: {path} has {len(raw)} bytes")
    words = np.frombuffer(raw, dtype="<u4").reshape(RESIDENT_TOP8_COUNT, PAGE_REQUEST_WORDS)
    return [
        {
            "page_id": int(row[0]),
            "layer": int(row[1]),
            "sequence": int(row[2]),
            "token_start": int(row[3]),
            "token_count": int(row[4]),
            "slot_hint": int(row[5]),
            "status": int(row[6]),
            "generation": int(row[7]),
        }
        for row in words
    ]


def parse_resident_ids(value: str | None) -> list[int] | None:
    """Parse exactly eight fixed resident expert ids and fail closed."""
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != RESIDENT_TOP8_COUNT:
        raise ValueError("--resident-expert-ids must contain exactly eight comma-separated ids")
    try:
        ids = [int(part, 10) for part in parts]
    except ValueError as exc:
        raise ValueError("--resident-expert-ids must contain decimal integers") from exc
    if any(expert < 0 or expert >= ROUTER_ROWS for expert in ids):
        raise ValueError("resident expert ids must be in [0, 383]")
    if len(set(ids)) != RESIDENT_TOP8_COUNT:
        raise ValueError("resident expert ids must be unique")
    return ids


def read_resident_inventory(path: Path) -> tuple[list[int], dict[str, Any]]:
    """Read the existing ABI inventory; never infer a path or scan all experts."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise RuntimeError(f"resident ABI inventory does not exist: {resolved}")
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read resident ABI inventory: {resolved}") from exc
    ids = data.get("route_ids")
    if not isinstance(ids, list) or len(ids) != RESIDENT_TOP8_COUNT:
        raise RuntimeError(f"resident ABI inventory must contain route_ids[8]: {resolved}")
    try:
        parsed = [int(expert) for expert in ids]
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"resident ABI inventory route_ids are not integers: {resolved}") from exc
    if any(expert < 0 or expert >= ROUTER_ROWS for expert in parsed) or len(set(parsed)) != RESIDENT_TOP8_COUNT:
        raise RuntimeError(f"resident ABI inventory route_ids are invalid: {resolved}")
    bank = data.get("page_bank")
    if not isinstance(bank, dict) or int(bank.get("resident_pages", 0)) != RESIDENT_TOP8_COUNT:
        raise RuntimeError(f"resident ABI inventory does not describe an eight-page bank: {resolved}")
    return parsed, {
        "path": str(resolved),
        "sha256": sha256_path(resolved),
        "route_ids": parsed,
        "source_model": data.get("source_model"),
        "provenance": "existing_page_bank_abi_inventory",
    }


def validate_resident_bank_files(paths: dict[str, Path]) -> dict[str, Any]:
    """Validate six explicit concatenated banks without opening model shards."""
    details: dict[str, Any] = {"provenance": "explicit_bank_payload", "files": {}}
    for key in RESIDENT_BANK_KEYS:
        path = paths.get(key)
        if path is None:
            raise RuntimeError(f"resident bank payload missing: {key}")
        resolved = path.resolve()
        if not resolved.is_file():
            raise RuntimeError(f"resident bank payload does not exist: {resolved}")
        actual = resolved.stat().st_size
        expected = RESIDENT_BANK_BYTES[key]
        if actual != expected:
            raise RuntimeError(f"resident bank geometry mismatch for {key}: {actual} != {expected}")
        details["files"][key] = artifact(resolved)
    return details


def materialize_resident_bank(
    *, source: Path, ids: list[int], inventory: dict[str, Any], work: Path,
    payload_manifest: dict[str, Any], layer: int = 1
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Build only the requested eight pages from the teacher checkpoint.

    Each page is read independently and appended to one projection-major bank.
    This intentionally never reads or enumerates the other 376 experts.
    """
    inventory_ids = inventory.get("route_ids")
    if not isinstance(inventory_ids, list) or len(inventory_ids) != RESIDENT_TOP8_COUNT:
        raise RuntimeError("resident ABI inventory must retain eight representative route ids")
    paths = {
        key: work / f"resident_top8_{key}.bin"
        for key in RESIDENT_BANK_KEYS
    }
    suffixes = {
        "gate": ".gate_proj.weight",
        "gate_scale": ".gate_proj.weight_scale",
        "up": ".up_proj.weight",
        "up_scale": ".up_proj.weight_scale",
        "down": ".down_proj.weight",
        "down_scale": ".down_proj.weight_scale",
    }
    reader = RangeReader(source)
    # Use the same atomic expert-page manager as the production MoE path.
    # A 32 MiB cap retains at most one complete Layer1 expert page and never
    # lets this materializer silently split gate/up/down tensors.
    page_cache = ExpertPageManager(32 * 2**20, payload_manifest)
    try:
        handles = {key: paths[key].open("wb") for key in RESIDENT_BANK_KEYS}
        try:
            for expert in ids:
                page = page_cache.expert(reader, int(layer), int(expert))
                values = {
                    "gate": page.gate_weight,
                    "gate_scale": page.gate_scale,
                    "up": page.up_weight,
                    "up_scale": page.up_scale,
                    "down": page.down_weight,
                    "down_scale": page.down_scale,
                }
                for key in RESIDENT_BANK_KEYS:
                    handles[key].write(values[key])
        finally:
            for handle in handles.values():
                handle.close()
    finally:
        reader.close()
    payload = validate_resident_bank_files(paths)
    payload.update({
        "provenance": "constructed_from_teacher_checkpoint_selected_eight_pages",
        "inventory": inventory,
        "expert_ids": list(ids),
        "page_lookup_general": False,
        "lifetime": "temporary_probe_directory_until_process_exit",
        "retained_artifacts": False,
        "page_manager": page_cache.stats(),
    })
    return paths, payload


def build_page_commit_payload(
    *, source: Path, current_ids: list[int], routed_ids: list[int], generation: int,
    payload_manifest: dict[str, Any], layer: int = 1
) -> tuple[list[int], bytes, dict[str, Any]]:
    """Build one incremental PAGE_COMMIT from the frozen teacher checkpoint.

    Existing resident slots are retained when they are still routed.  Only
    slots whose expert changes carry six page payloads; the table and all eight
    ready generations are published together by the C++ executor.
    """
    if len(current_ids) != RESIDENT_TOP8_COUNT or len(set(current_ids)) != RESIDENT_TOP8_COUNT:
        raise ValueError("current resident ids must contain eight unique experts")
    routed = [int(x) for x in routed_ids]
    if len(routed) != RESIDENT_TOP8_COUNT or len(set(routed)) != RESIDENT_TOP8_COUNT:
        raise ValueError("router output must contain eight unique experts for PAGE_COMMIT")
    if any(x < 0 or x >= ROUTER_ROWS for x in routed):
        raise ValueError("router output contains an expert outside [0, 383]")
    if generation <= 0:
        raise ValueError("PAGE_COMMIT generation must be positive")
    if not 0 <= int(layer) < 70:
        raise ValueError("PAGE_COMMIT layer must be in [0, 69]")
    desired = list(current_ids)
    wanted = set(routed)
    free_slots = [slot for slot, expert in enumerate(current_ids) if expert not in wanted]
    for expert in routed:
        if expert in desired:
            continue
        if not free_slots:
            raise RuntimeError("PAGE_COMMIT has no replaceable resident slot")
        desired[free_slots.pop(0)] = expert
    table = [0xFFFFFFFF] * ROUTER_ROWS
    for slot, expert in enumerate(desired):
        table[expert] = slot
    table_bytes = struct.pack("<384I", *table)
    ready_bytes = struct.pack("<8I", *([int(generation)] * RESIDENT_TOP8_COUNT))
    changed = [(slot, expert) for slot, (old, expert) in enumerate(zip(current_ids, desired)) if old != expert]
    payloads: list[tuple[int, int, dict[str, bytes]]] = []
    reader = RangeReader(source)
    cache = ExpertPageManager(32 * 2**20, payload_manifest)
    try:
        for slot, expert in changed:
            page = cache.expert(reader, int(layer), int(expert))
            payloads.append((slot, expert, {
                "gate": page.gate_weight,
                "gate_scale": page.gate_scale,
                "up": page.up_weight,
                "up_scale": page.up_scale,
                "down": page.down_weight,
                "down_scale": page.down_scale,
            }))
    finally:
        reader.close()
    expected = {"gate": 6_291_456, "gate_scale": 393_216, "up": 6_291_456,
                "up_scale": 393_216, "down": 6_291_456, "down_scale": 393_216}
    for _, _, page in payloads:
        for key, size in expected.items():
            if len(page[key]) != size:
                raise RuntimeError(f"PAGE_COMMIT page geometry mismatch for {key}: {len(page[key])} != {size}")
    return desired, table_bytes + ready_bytes, {
        "layer": int(layer),
        "generation": int(generation),
        "old_ids": list(current_ids),
        "new_ids": list(desired),
        "changed_slots": [
            {
                "slot": slot,
                "expert_id": expert,
                "crc32": {key: int(zlib.crc32(page[key]) & 0xffffffff) for key in RESIDENT_BANK_KEYS},
                "pages": page,
            }
            for slot, expert, page in payloads
        ],
        "count": len(payloads),
    }


def read_page_commit_result_with_timeout(
    process: subprocess.Popen[bytes], *, timeout_seconds: float = JOB_RESULT_TIMEOUT_SECONDS
) -> dict[str, str]:
    if process.stdout is None:
        raise RuntimeError("candidate stdout is unavailable while waiting for PAGE_COMMIT_RESULT")
    result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def read_line() -> None:
        try:
            line = process.stdout.readline().decode("utf-8", "replace").strip()
            if not line.startswith("PAGE_COMMIT_RESULT "):
                raise RuntimeError(f"candidate did not return PAGE_COMMIT_RESULT: {line!r}")
            result_queue.put(("ok", parse_kv(line)))
        except Exception as exc:  # pragma: no cover - child-process boundary
            result_queue.put(("error", exc))

    threading.Thread(target=read_line, daemon=True).start()
    try:
        kind, payload = result_queue.get(timeout=float(timeout_seconds))
    except queue.Empty as exc:
        stderr = _kill_and_collect_stderr(process)
        raise RuntimeError(f"PAGE_COMMIT_RESULT timeout; stderr={stderr}") from exc
    if kind != "ok":
        stderr = _kill_and_collect_stderr(process)
        raise RuntimeError(f"PAGE_COMMIT_RESULT failed: {payload}; stderr={stderr}") from payload
    return payload


def send_page_commit(
    *, process: subprocess.Popen[bytes], source: Path, current_ids: list[int], routed_ids: list[int], generation: int,
    payload_manifest: dict[str, Any], layer: int = 1
) -> tuple[list[int], dict[str, Any]]:
    desired, metadata, details = build_page_commit_payload(
        source=source, current_ids=current_ids, routed_ids=routed_ids, generation=generation,
        payload_manifest=payload_manifest, layer=layer
    )
    if process.stdin is None:
        raise RuntimeError("candidate stdin is unavailable for PAGE_COMMIT")
    table_bytes, ready_bytes = metadata[:1536], metadata[1536:]
    header = f"PAGE_COMMIT {generation} {layer} {details['count']} {len(table_bytes)} {len(ready_bytes)}\n".encode("ascii")
    process.stdin.write(header + table_bytes + ready_bytes)
    for item in details["changed_slots"]:
        process.stdin.write(struct.pack("<II", int(item["slot"]), int(item["expert_id"])))
        process.stdin.write(struct.pack("<6I", *(int(item["crc32"][key]) for key in RESIDENT_BANK_KEYS)))
        for key in RESIDENT_BANK_KEYS:
            process.stdin.write(item["pages"][key])
    process.stdin.write(b"\n")
    process.stdin.flush()
    result = read_page_commit_result_with_timeout(process)
    if result.get("generation") != str(generation) or result.get("layer") != str(layer) or result.get("validation") != "0":
        raise RuntimeError(f"PAGE_COMMIT rejected: {result}")
    details["changed_slots"] = [
        {"slot": int(item["slot"]), "expert_id": int(item["expert_id"]),
         "crc32": {key: int(item["crc32"][key]) for key in RESIDENT_BANK_KEYS},
         "page_bytes": {key: len(item["pages"][key]) for key in RESIDENT_BANK_KEYS}}
        for item in details["changed_slots"]
    ]
    details["performed"] = True
    details["result"] = result
    return desired, details


def resident_argv(
    *, ids: list[int], bank_files: dict[str, Path]
) -> list[str]:
    """Construct the canonical C++ resident ABI in one place."""
    if len(ids) != RESIDENT_TOP8_COUNT or len(set(ids)) != RESIDENT_TOP8_COUNT:
        raise ValueError("resident ABI requires eight unique expert ids")
    values = [str(int(expert)) for expert in ids]
    values += [str(bank_files[key]) for key in RESIDENT_BANK_KEYS]
    return ["--resident-top8", *values]


def artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_path(path)}


def run_resident_phase_diagnostic(
    *,
    executable: Path,
    bank_files: dict[str, Path],
    output: Path,
    timeout_seconds: float,
    max_mib: int,
) -> int:
    """Run only the resident-bank startup phases with a hard timeout.

    This mode intentionally uses the C++ diagnostic ABI, not ``run_one``:
    it does not read teacher layers, allocate KV state, create model shaders,
    or dispatch the eight expert slots.  The report is fail-closed whenever a
    phase is missing, non-OK, timed out, or the process writes stderr.
    """
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stdout_path = output.with_name(output.stem + ".stdout.txt")
    stderr_path = output.with_name(output.stem + ".stderr.txt")
    stage_names = ("resource_create", "staging_load", "bank_upload_submit", "ready")
    phases: dict[str, dict[str, Any]] = {}
    stdout_text = ""
    stderr_text = ""
    returncode: int | None = None
    timed_out = False
    invocation_error: str | None = None
    payload: dict[str, Any] = {}
    try:
        payload = validate_resident_bank_files(bank_files)
        command = [str(executable.resolve()), "--resident-phase-diag"]
        command += [str(bank_files[key].resolve()) for key in RESIDENT_BANK_KEYS]
        command += ["--max-mib", str(int(max_mib))]
        try:
            completed = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=float(timeout_seconds),
                check=False,
            )
            returncode = int(completed.returncode)
            stdout_text = completed.stdout.decode("utf-8", "replace")
            stderr_text = completed.stderr.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout_raw = exc.stdout or b""
            stderr_raw = exc.stderr or b""
            stdout_text = stdout_raw.decode("utf-8", "replace") if isinstance(stdout_raw, bytes) else str(stdout_raw)
            stderr_text = stderr_raw.decode("utf-8", "replace") if isinstance(stderr_raw, bytes) else str(stderr_raw)
            invocation_error = f"timeout_after_{timeout_seconds:g}s"
        except OSError as exc:
            invocation_error = f"process_start_failed:{exc}"
    except (RuntimeError, ValueError, OSError) as exc:
        invocation_error = str(exc)

    stdout_path.write_text(stdout_text, encoding="utf-8")
    stderr_path.write_text(stderr_text, encoding="utf-8")
    for line in stdout_text.splitlines():
        match = re.match(r"^PHASE\s+(\S+)\s+status=(\S+)(?:\s+(.*))?$", line.strip())
        if not match:
            continue
        name, status, rest = match.groups()
        if name in phases:
            phases[name] = {"status": "error", "error": "duplicate_phase_line"}
            continue
        fields: dict[str, Any] = {"status": status}
        if rest:
            fields.update(parse_kv(rest))
        phases[name] = fields

    observed_ok = {name: bool(phases.get(name, {}).get("status") == "ok") for name in stage_names}
    all_ok = bool(
        not timed_out
        and invocation_error is None
        and returncode == 0
        and not stderr_text.strip()
        and all(observed_ok.values())
    )
    report = {
        "schema": "mimo-v2.6-resident-phase-diagnostic/v1",
        "mode": "startup_only",
        "runtime_ready": False,
        "executable": artifact(executable.resolve()) if executable.resolve().is_file() else {"path": str(executable.resolve())},
        "bank_payload": payload,
        "max_device_mib": int(max_mib),
        "timeout_seconds": float(timeout_seconds),
        "returncode": returncode,
        "timed_out": timed_out,
        "invocation_error": invocation_error,
        "stdout_artifact": artifact(stdout_path),
        "stderr_artifact": artifact(stderr_path),
        "stdout": stdout_text,
        "stderr": stderr_text,
        "phases": {name: phases.get(name, {"status": "missing", "error": "phase_not_observed"}) for name in stage_names},
        "gates": {
            "resource_create": observed_ok["resource_create"],
            "staging_load": observed_ok["staging_load"],
            "bank_upload_submit": observed_ok["bank_upload_submit"],
            "ready": observed_ok["ready"],
            "all_phases": all_ok,
            "no_model_dispatch": all_ok and all(
                phases.get(name, {}).get("dispatches", "0") == "0" for name in stage_names if name in phases
            ),
            "runtime_ready": False,
        },
        "limitation": "Startup resource and upload phases only; no Layer0/Layer1 computation, no eight-slot dispatch, no KV allocation, and no model capability claim.",
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "gates": report["gates"]}, ensure_ascii=False))
    return 0 if all_ok else 1


def load_naming_contract() -> dict[str, Any]:
    contract = json.loads(NAMING_CONTRACT.read_text(encoding="utf-8"))
    if contract.get("status") != "active":
        raise RuntimeError(f"naming contract is not active: {NAMING_CONTRACT}")
    canonical = contract.get("canonical_artifacts", {})
    required = {
        "device_local_sync_probe_source": "exact-runtime-prototype/vulkan_device_local_cross_dispatch_sync_probe.cpp",
        "device_local_sync_probe_binary": "exact-runtime-prototype/vulkan_device_local_cross_dispatch_sync_probe.exe",
        "device_local_sync_probe_runner": "tools/mimo_device_local_cross_dispatch_sync_probe.py",
        "layer_table": "mimo-layer-table.json",
        "production_router_shader_binary": "exact-runtime-prototype/mimo_router_gemm_tiled.spv",
        "device_local_sync_probe_report": "reports/activation-boundary-same-device-runtime-probe.json",
    }
    for key, expected in required.items():
        actual = canonical.get(key, {}).get("path")
        if actual != expected:
            raise RuntimeError(f"naming contract mismatch for {key}: {actual!r} != {expected!r}")
    edge = contract.get("canonical_logical_identifiers", {}).get("activation_edge", {})
    probe_symbol = edge.get("representations", {}).get("bounded_sync_probe", {}).get("symbol")
    if probe_symbol != CANONICAL_HIDDEN_BUFFER:
        raise RuntimeError(f"naming contract hidden-buffer mismatch: {probe_symbol!r}")
    gate = contract.get("canonical_logical_identifiers", {}).get("sync_gate", {}).get("symbol")
    if gate != CANONICAL_GATE:
        raise RuntimeError(f"naming contract gate mismatch: {gate!r}")
    # The resolver owns the table structure, independent attention/MLP kind
    # derivation, stored executor_variant assertion, and count checks.
    load_layer_table(LAYER_TABLE)
    return contract


def parse_kv(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for item in text.split():
        if "=" in item:
            key, value = item.split("=", 1)
            fields[key] = value
    return fields


def read_result_header(stream: Any) -> tuple[dict[str, str], int]:
    line = stream.readline().decode("utf-8", "replace").strip()
    if not line.startswith("RESULT "):
        raise RuntimeError(f"candidate did not return RESULT: {line!r}")
    fields = line.split()
    if len(fields) < 5:
        raise RuntimeError(f"malformed candidate RESULT: {line!r}")
    # The first five fields are stable.  Extra key=value tokens are the
    # device-local synchronization evidence emitted by the candidate.
    values = {
        "job_id": fields[1],
        "wall_ms": fields[2],
        "finite": fields[3],
        "hidden_bytes": fields[4],
    }
    if len(fields) >= 6 and fields[5].isdigit():
        values["router_logits_bytes"] = fields[5]
    values.update(parse_kv(" ".join(fields[5:])))
    hidden_bytes = int(values["hidden_bytes"])
    return values, hidden_bytes


def _kill_and_collect_stderr(process: subprocess.Popen[bytes]) -> str:
    """Stop a stalled candidate and return the bounded diagnostic tail."""
    try:
        if process.poll() is None:
            process.kill()
    except OSError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            process.terminate()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if process.stderr is None:
        return ""
    try:
        return process.stderr.read().decode("utf-8", "replace")[-4000:]
    except OSError:
        return ""


def read_job_result_with_timeout(
    process: subprocess.Popen[bytes],
    *,
    timeout_seconds: float = JOB_RESULT_TIMEOUT_SECONDS,
) -> tuple[dict[str, str], bytes]:
    """Read one RESULT header and its binary payload with a hard deadline.

    The worker owns stdout for the duration of the read, so a partial header or
    a truncated binary payload cannot leave the caller blocked on a pipe.
    """
    if process.stdout is None:
        raise RuntimeError("candidate stdout is unavailable; stage=post_ready_job; elapsed=0.000s")
    started = time.monotonic()
    result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def read_result() -> None:
        try:
            values, hidden_bytes = read_result_header(process.stdout)
            hidden = process.stdout.read(hidden_bytes)
            if len(hidden) != hidden_bytes:
                raise RuntimeError(f"short hidden diagnostic: {len(hidden)} != {hidden_bytes}")
            result_queue.put(("ok", (values, hidden)))
        except Exception as exc:  # pragma: no cover - child-process boundary
            result_queue.put(("error", exc))

    threading.Thread(target=read_result, daemon=True).start()
    try:
        kind, payload = result_queue.get(timeout=float(timeout_seconds))
    except queue.Empty as exc:
        elapsed = time.monotonic() - started
        stderr = _kill_and_collect_stderr(process)
        raise RuntimeError(
            f"candidate JOB result timeout after {elapsed:.3f}s; "
            f"stage=post_ready_job; stderr={stderr}"
        ) from exc
    elapsed = time.monotonic() - started
    if kind != "ok":
        stderr = _kill_and_collect_stderr(process)
        raise RuntimeError(
            f"candidate JOB result failed after {elapsed:.3f}s; "
            f"stage=post_ready_job; error={payload}; stderr={stderr}"
        ) from payload
    values, hidden = payload
    return values, hidden


def classify_stderr(stderr: str) -> dict[str, Any]:
    """Keep startup phase markers as evidence and isolate runtime errors."""
    phase_markers: list[str] = []
    runtime_lines: list[str] = []
    for raw_line in str(stderr).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "READY" or line.startswith(STARTUP_PHASE_MARKER_PREFIXES):
            phase_markers.append(line)
        else:
            runtime_lines.append(line)
    return {
        "stderr_phase_markers": phase_markers,
        "runtime_stderr": "\n".join(runtime_lines),
    }


def _flag(fields: dict[str, str], *names: str) -> bool | None:
    for name in names:
        if name in fields:
            return fields[name] == "1"
    return None


def resident_evidence(
    *,
    values: dict[str, str],
    ready_fields: dict[str, str],
    ids: list[int],
    topk_indices: np.ndarray,
    topk_weights: np.ndarray,
    returncode: int | None,
    stderr: str,
) -> dict[str, Any]:
    """Normalize the bounded resident-bank stdout contract into report fields.

    Missing resident-specific keys are treated as unproven.  Route ids can
    still explain a failed gate, but they cannot turn a non-resident run into a
    resident pass.
    """
    stderr_state = classify_stderr(stderr)
    runtime_stderr = str(stderr_state["runtime_stderr"])
    fields = dict(ready_fields)
    fields.update(values)
    bound = bool(_flag(fields, "resident_top8_bound", "resident_bound") is True)
    # This is distinct from page_lookup_general: the bounded graph still has
    # exactly eight resident pages, but its gate/up/down GEMM now consumes the
    # device-side route_id -> page_table -> slot lookup path.
    page_table_lookup = _flag(fields, "resident_top8_page_table_lookup")
    route_map = {
        int(expert): float(weight)
        for expert, weight in zip(topk_indices.tolist(), topk_weights.tolist())
        if int(expert) < ROUTER_ROWS
    }
    per_slot: list[dict[str, Any]] = []
    for slot, expert in enumerate(ids):
        prefix_names = (
            f"resident_slot_{slot}",
            f"resident_slot{slot}",
            f"resident_top8_slot_{slot}",
            f"resident_top8_slot{slot}",
        )
        slot_fields: dict[str, str] = {}
        for prefix in prefix_names:
            for key, value in fields.items():
                if key.startswith(prefix + "_"):
                    slot_fields[key[len(prefix) + 1 :]] = value
        route_hit = bool(expert in route_map)
        slot_combined = _flag(slot_fields, "combined_finite", "finite")
        slot_device = _flag(slot_fields, "device_local", "gemm_device_local")
        slot_error = _flag(slot_fields, "validation_error")
        slot_row = {
            "slot": slot,
            "expert_id": int(expert),
            "route_hit": route_hit,
            "route_weight": route_map.get(int(expert)),
            "combined_finite": slot_combined,
            "device_local": slot_device,
            "page_table_lookup": page_table_lookup,
            "validation_error": bool(slot_error) if slot_error is not None else None,
            "stdout_fields_present": sorted(slot_fields),
        }
        slot_row["gate"] = bool(
            bound
            and route_hit
            and slot_combined is True
            and slot_device is True
            and page_table_lookup is True
            and slot_error is not True
        )
        per_slot.append(slot_row)

    explicit_all_hit = _flag(fields, "resident_top8_all_hit", "top8_all_hit")
    top8_all_hit = bool(explicit_all_hit) if explicit_all_hit is not None else bool(
        bound and len(route_map) == 8 and all(expert in route_map for expert in ids)
    )
    explicit_combined = _flag(fields, "resident_top8_combined_finite", "combined_finite")
    combined_finite = bool(explicit_combined) if explicit_combined is not None else bool(
        per_slot and all(row["combined_finite"] is True for row in per_slot)
    )
    explicit_device = _flag(fields, "resident_top8_device_local", "resident_device_local", "resident_top8_gemm_device_local")
    device_local = bool(explicit_device) if explicit_device is not None else bool(
        per_slot and all(row["device_local"] is True for row in per_slot)
    )
    explicit_error = _flag(fields, "resident_top8_validation_error", "resident_validation_error")
    page_validation = _flag(fields, "resident_top8_page_validation", "page_validation")
    validation_error = bool(
        explicit_error is True
        or page_validation not in (None, 0)
        or any(row["validation_error"] is True for row in per_slot)
        or values.get("validation_error") == "1"
    )
    gate = bool(
        bound
        and top8_all_hit
        and per_slot
        and all(row["gate"] for row in per_slot)
        and combined_finite
        and device_local
        and page_table_lookup is True
        and not validation_error
        and returncode == 0
        and not runtime_stderr
    )
    return {
        "fixed_resident_ids": bool(len(ids) == RESIDENT_TOP8_COUNT and len(set(ids)) == RESIDENT_TOP8_COUNT),
        "resident_ids": [int(expert) for expert in ids],
        "page_lookup_general": False,
        "page_table_lookup": page_table_lookup is True,
        "bound": bound,
        "top8_all_hit": top8_all_hit,
        "per_slot": per_slot,
        "combined_finite": combined_finite,
        "device_local": device_local,
        "validation_error": validation_error,
        "page_validation": page_validation,
        "stderr_phase_markers": stderr_state["stderr_phase_markers"],
        "runtime_stderr": runtime_stderr,
        "runtime_ready": False,
        "gate": gate,
        "stdout_keys": {
            "ready": sorted(ready_fields),
            "result": sorted(values),
        },
    }


def metric(actual: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    got = np.asarray(actual, dtype=np.float32).reshape(-1)
    ref = np.asarray(reference, dtype=np.float32).reshape(-1)
    if got.shape != ref.shape:
        return {"shape_equal": False, "bitwise_equal": False, "max_abs": None, "relative_l2": None, "finite": False}
    diff = got - ref
    return {
        "shape_equal": True,
        "bitwise_equal": bool(got.tobytes() == ref.tobytes()),
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mean_abs": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "relative_l2": float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref)), 1e-12)),
        "finite": bool(np.isfinite(got).all() and np.isfinite(ref).all()),
    }


def bf16_to_f32(values: np.ndarray) -> np.ndarray:
    """Decode little-endian BF16 words using the shader's widening rule."""
    bits = np.asarray(values, dtype="<u2").astype("<u4")
    return (bits << np.uint32(16)).view("<f4").astype(np.float32, copy=False)


def layer1_topk_cpu_oracle(
    post_norm_bf16: np.ndarray,
    router_bf16: np.ndarray,
    correction: np.ndarray,
) -> dict[str, Any]:
    """Reproduce the bounded Layer1 T=1 router/top-8 shader on CPU.

    The shader consumes BF16 post-norm activations and BF16 router weights,
    accumulates each row in FP32, ranks ``sigmoid(logit)+correction`` with
    expert-id tie breaking, then normalizes selected sigmoid scores.  The
    selected ids are emitted in ascending expert-id order, so the oracle does
    the same final ordering before comparing the diagnostic files.
    """
    empty: dict[str, Any] = {
        "valid": False,
        "indices": [],
        "weights": [],
        "sum": None,
        "finite": False,
        "error": "invalid Layer1 router oracle geometry",
    }
    if post_norm_bf16.size != HIDDEN or router_bf16.size != ROUTER_ROWS * HIDDEN or correction.size != ROUTER_ROWS:
        return empty
    post_norm = bf16_to_f32(post_norm_bf16)
    router_weight = bf16_to_f32(router_bf16).reshape(ROUTER_ROWS, HIDDEN)
    correction = np.asarray(correction, dtype=np.float32).reshape(ROUTER_ROWS)
    if not (np.isfinite(post_norm).all() and np.isfinite(router_weight).all() and np.isfinite(correction).all()):
        empty["error"] = "non-finite Layer1 router oracle input"
        return empty
    logits = np.empty(ROUTER_ROWS, dtype=np.float32)
    for expert in range(ROUTER_ROWS):
        # Match precise FP32 accumulation over ascending hidden indices.
        logits[expert] = np.sum(router_weight[expert] * post_norm, dtype=np.float32)
    scores = (1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0), dtype=np.float32))).astype(np.float32)
    choice = (scores + correction).astype(np.float32)
    if not (np.isfinite(logits).all() and np.isfinite(scores).all() and np.isfinite(choice).all()):
        empty["error"] = "non-finite Layer1 router oracle result"
        return empty
    expert_ids = np.arange(ROUTER_ROWS, dtype=np.int32)
    ranked = np.lexsort((expert_ids, -choice))[:8]
    # The shader accumulates the denominator in rank order, then sorts ids.
    denominator = np.float32(0.0)
    for expert in ranked:
        denominator = np.float32(denominator + scores[expert])
    denominator = np.maximum(denominator, np.float32(1.0e-20))
    indices = np.sort(ranked).astype(np.uint32)
    weights = np.asarray([scores[int(expert)] / denominator for expert in indices], dtype=np.float32)
    finite = bool(np.isfinite(indices).all() and np.isfinite(weights).all() and np.isfinite(denominator))
    if not finite:
        empty["error"] = "non-finite Layer1 router oracle route"
        return empty
    return {
        "valid": True,
        "indices": indices.tolist(),
        "weights": weights.tolist(),
        "sum": float(np.sum(weights, dtype=np.float32)),
        "finite": True,
        "logits_finite": True,
        "denominator": float(denominator),
    }


def run_one(
    *,
    source: Path,
    proto: Path,
    work: Path,
    token_ids: list[int],
    position: int,
    exe: Path,
    semantic_layer1: bool = False,
    selected_expert: int | None = None,
    resident_top8: bool = False,
    resident_ids: list[int] | None = None,
    resident_bank_files: dict[str, Path] | None = None,
    resident_payload: dict[str, Any] | None = None,
    oproj_paged: bool = False,
    oproj_weight_file: Path | None = None,
    qkv_weight_file: Path | None = None,
    qkv_scale_file: Path | None = None,
    resident_final_artifact: Path | None = None,
    continuous_layer1: bool = False,
    attention_tail_layers: tuple[int, ...] = (),
    full_layer: int | None = None,
    full_moe_representative: bool = False,
    full_moe_input: Path | None = None,
    payload_manifest: dict[str, Any],
) -> dict[str, Any]:
    if continuous_layer1:
        if not semantic_layer1 or not resident_top8:
            raise ValueError("continuous Layer1 requires semantic_layer1 and resident_top8")
        if len(token_ids) < 2:
            raise ValueError("continuous Layer1 requires at least two token ids")
    attention_tail_layers = tuple(int(layer) for layer in attention_tail_layers)
    if len(attention_tail_layers) != len(set(attention_tail_layers)):
        raise ValueError("attention tail layers cannot repeat")
    layer_table, layer_table_sha256 = load_layer_table(LAYER_TABLE)
    if attention_tail_layers:
        expected_layers = tuple(range(2, max(attention_tail_layers) + 1))
        if attention_tail_layers != expected_layers:
            raise ValueError("attention tail layers must be one contiguous chain starting at layer 2")
        for layer in attention_tail_layers:
            if layer >= len(layer_table["layers"]):
                raise ValueError(f"attention tail layer {layer} is outside the canonical layer table")
            row = layer_table["layers"][layer]
            if row["executor_variant"] != "swa_moe" or row["attention"]["kind"] != "sliding_window":
                raise ValueError(f"attention tail layer {layer} is not a canonical SWA layer")
    if attention_tail_layers and (not semantic_layer1 or not resident_top8):
        raise ValueError("attention tails require semantic_layer1 and resident_top8")
    if attention_tail_layers and continuous_layer1:
        raise ValueError("attention tails are bounded T=1 and cannot use continuous_layer1")
    if full_layer is not None:
        full_layer=int(full_layer)
        if full_layer not in attention_tail_layers or full_layer != attention_tail_layers[-1]:
            raise ValueError("full layer must be the final requested attention layer")
        row=layer_table["layers"][full_layer]
        if row["executor_variant"] != "swa_moe" or row["mlp"]["kind"] != "routed_moe":
            raise ValueError("full layer requires a routed SWA layer")
        if len(attention_tail_layers) != 1 or full_layer != 2:
            raise ValueError("the bounded WIP accepts only Layer2 as full layer")
        if not semantic_layer1 or not resident_top8 or continuous_layer1:
            raise ValueError("full layer requires semantic Layer1 resident T=1")
    if full_moe_representative and (not semantic_layer1 or not resident_top8 or continuous_layer1):
        raise ValueError("representative full_moe requires semantic resident-top8 T=1")
    if full_moe_representative and len(token_ids) != 1:
        raise ValueError("representative full_moe requires exactly one token")
    layer_table, layer_table_sha256 = load_layer_table(LAYER_TABLE)
    full_moe_layers = [
        int(row["layer"])
        for row in layer_table["layers"]
        if row["executor_variant"] == "full_moe"
    ]
    active_layer = full_moe_layers[0] if full_moe_representative else 1
    active_row = layer_table["layers"][active_layer]
    attention_tail_layers = list(attention_tail_layers)
    attention_tail_contract = {
        str(layer): {
            "layer": layer,
            "attention": layer_table["layers"][layer]["attention"],
            "payload_source": "mimo-layer-payload-manifest.json",
        }
        for layer in attention_tail_layers
    }
    tokens = 1 if continuous_layer1 else len(token_ids)
    if resident_top8:
        if not semantic_layer1:
            raise ValueError("resident top-8 requires --semantic-layer1")
        if selected_expert is not None:
            raise ValueError("resident top-8 cannot be combined with --selected-expert")
        if resident_ids is None or len(resident_ids) != RESIDENT_TOP8_COUNT:
            raise ValueError("resident top-8 requires exactly eight expert ids")
        if resident_bank_files is None:
            raise ValueError("resident top-8 requires six bank payload files")
        resident_argv(ids=resident_ids, bank_files=resident_bank_files)
    continuous_embeddings: list[bytes] | None = None
    reader = RangeReader(source)
    try:
        embedding_name = "model.embed_tokens.weight"
        row_bytes = HIDDEN * 2
        if full_moe_representative:
            if full_moe_input is None or not full_moe_input.is_file():
                raise RuntimeError(f"full_moe input boundary does not exist: {full_moe_input}")
            boundary_key = f"layer_{active_layer}"
            with np.load(full_moe_input, allow_pickle=False) as boundary:
                if boundary_key not in boundary.files:
                    raise RuntimeError(f"full_moe input boundary is missing {boundary_key}: {full_moe_input}")
                active_input = np.asarray(boundary[boundary_key], dtype=np.float32)
            if active_input.shape != (1, HIDDEN) or not np.isfinite(active_input).all():
                raise RuntimeError(
                    f"full_moe input boundary must be finite float32 [1,{HIDDEN}], got {active_input.shape}"
                )
            # Match the canonical shader's round-to-nearest-even FP32 -> BF16
            # boundary before the active full_moe input RMSNorm. The NPZ is an
            # external predecessor fixture, never a hidden activation produced here.
            embedding = torch.from_numpy(active_input).to(dtype=torch.bfloat16).view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        elif continuous_layer1:
            continuous_embeddings = [
                reader.raw_range(embedding_name, token * row_bytes, (token + 1) * row_bytes)
                for token in token_ids
            ]
            embedding = continuous_embeddings[0]
        else:
            embedding = b"".join(
                reader.raw_range(embedding_name, token * row_bytes, (token + 1) * row_bytes)
                for token in token_ids
            )
        # Resolve source tensor names through the shared layer-parameter ABI.
        # This keeps the bounded Layer0 -> Layer1 probe's producer/consumer
        # roles while removing duplicated tensor-name literals from the
        # runner.  The C++ ABI remains unchanged; this is only payload
        # selection and does not claim a multi-layer runtime.
        layer0_names = manifest_layer_names(payload_manifest, 0)
        semantic_layer = active_layer
        layer1_names = manifest_layer_names(payload_manifest, semantic_layer)
        names = {
            # Layer0 is always the producer.  Layer1 semantic payloads are
            # loaded into separate keys below; never alias them onto the
            # Layer0 descriptors.
            "input_norm": layer0_names["input_layernorm"],
            "qkv": layer0_names["qkv_weight"],
            "qkv_scale": layer0_names["qkv_scale"],
            "oproj": layer0_names["o_proj"],
            "post_norm": layer0_names["post_attention_layernorm"],
            "gate_w": layer0_names["mlp_gate_proj"],
            "gate_s": layer0_names["mlp_gate_proj_scale"],
            "up_w": layer0_names["mlp_up_proj"],
            "up_s": layer0_names["mlp_up_proj_scale"],
            "down_w": layer0_names["mlp_down_proj"],
            "down_s": layer0_names["mlp_down_proj_scale"],
            "router": layer1_names["router_weight"],
        }
        if semantic_layer1:
            names.update({
                "layer1_input_norm": layer1_names["input_layernorm"],
                "layer1_qkv": layer1_names["qkv_weight"],
                "layer1_qkv_scale": layer1_names["qkv_scale"],
                "layer1_oproj": layer1_names["o_proj"],
                "layer1_post_norm": layer1_names["post_attention_layernorm"],
                "layer1_correction": layer1_names["router_correction"],
            })
        for layer in attention_tail_layers:
            layer_names = manifest_layer_names(payload_manifest, layer)
            prefix = f"layer{layer}_"
            names.update({
                f"{prefix}input_norm": layer_names["input_layernorm"],
                f"{prefix}qkv": layer_names["qkv_weight"],
                f"{prefix}qkv_scale": layer_names["qkv_scale"],
                f"{prefix}oproj": layer_names["o_proj"],
                f"{prefix}post_norm": layer_names["post_attention_layernorm"],
                f"{prefix}sink": layer_names["attention_sink_bias"],
                f"{prefix}router_weight": layer_names["router_weight"],
                f"{prefix}router_correction": layer_names["router_correction"],
            })
        paged_keys = {"oproj", "qkv", "qkv_scale", "gate_w", "gate_s", "up_w", "up_s", "down_w", "down_s"}
        unused_layer0_keys = {"input_norm", "qkv", "qkv_scale", "oproj", "post_norm",
                              "gate_w", "gate_s", "up_w", "up_s", "down_w", "down_s"}
        payloads = {
            key: reader.raw(name)
            for key, name in names.items()
            if not (oproj_paged and key in paged_keys)
            and not (full_moe_representative and key in unused_layer0_keys)
        }
        selected_pages = None
        if semantic_layer1 and selected_expert is not None:
            expert_names = manifest_layer_names(payload_manifest, semantic_layer, expert=int(selected_expert))
            selected_pages = [reader.raw(expert_names[key]) for key in (
                "expert_gate_proj", "expert_gate_proj_scale", "expert_up_proj",
                "expert_up_proj_scale", "expert_down_proj", "expert_down_proj_scale",
            )]
            expected_page_sizes = (6291456, 393216, 6291456, 393216, 6291456, 393216)
            if tuple(len(page) for page in selected_pages) != expected_page_sizes:
                raise RuntimeError(f"selected expert page geometry mismatch: {[len(page) for page in selected_pages]} != {list(expected_page_sizes)}")
        theta = float(active_row["attention"]["rope_theta"])
    finally:
        reader.close()

    cos, sin = build_rotary_tables(tokens, position, theta)
    files: dict[str, Path] = {}
    files["embedding"] = work / f"embedding-t{tokens}.bin"
    files["embedding"].write_bytes(embedding)
    for key, raw in payloads.items():
        files[key] = work / f"{key}.bin"
        files[key].write_bytes(raw)
    if full_moe_representative:
        # The canonical active full_moe path skips every earlier dispatch and
        # does not materialize its dense/QKV weights. The positional C++ ABI
        # still carries those slots, so bind one explicit four-byte sentinel
        # to each unused slot; C++ validates that these slots stay unused.
        for key in ("input_norm", "qkv", "qkv_scale", "oproj", "post_norm",
                    "gate_w", "gate_s", "up_w", "up_s", "down_w", "down_s"):
            files[key] = work / f"{key}-unused.bin"
            files[key].write_bytes(b"\0\0\0\0")
    if oproj_paged:
        if oproj_weight_file is None:
            raise RuntimeError("--oproj-paged requires --oproj-weight-file")
        files["oproj"] = oproj_weight_file.resolve()
        if qkv_weight_file is None or qkv_scale_file is None:
            raise RuntimeError("--oproj-paged requires cached qkv weight and scale files")
        files["qkv"] = qkv_weight_file.resolve()
        files["qkv_scale"] = qkv_scale_file.resolve()
        # Reuse the existing raw fixture without copying three 100 MiB FFN
        # matrices into every temporary run directory.  The C++ paged path
        # validates each source length before READY and reads only row ranges.
        ffn_fixture = ROOT / "bf16-integrated-ffn-same-graph-fixture"
        for key in ("gate_w", "gate_s", "up_w", "up_s", "down_w", "down_s"):
            path = (ffn_fixture / f"{key}.bin").resolve()
            if not path.is_file():
                raise RuntimeError(f"missing paged FFN source: {path}")
            files[key] = path
    files["cos"] = work / f"cos-t{tokens}.bin"
    files["sin"] = work / f"sin-t{tokens}.bin"
    files["cos"].write_bytes(np.asarray(cos.view(torch.uint16).cpu().numpy(), dtype="<u2").tobytes())
    files["sin"].write_bytes(np.asarray(sin.view(torch.uint16).cpu().numpy(), dtype="<u2").tobytes())
    if semantic_layer1:
        if full_moe_representative:
            # Global PAGE state consumes the current token's rotated K/V page
            # produced by the shared append shader.  The legacy Layer1 ring
            # payload slots stay present in the frozen ABI, so provide exact
            # zero placeholders and let the global branch reject SWA use.
            files["layer1_cos"] = work / "full_moe_global_cos_f32.bin"
            files["layer1_sin"] = work / "full_moe_global_sin_f32.bin"
            files["layer1_cos"].write_bytes(np.asarray(cos.float().cpu().numpy(), dtype="<f4").tobytes())
            files["layer1_sin"].write_bytes(np.asarray(sin.float().cpu().numpy(), dtype="<f4").tobytes())
            for key, size in (("key", 128 * 8 * 192 * 2), ("value", 128 * 8 * 128 * 2), ("meta", 8), ("sink", 128 * 2)):
                files[f"layer1_{key}"] = work / f"full_moe_zero_{key}.bin"
                files[f"layer1_{key}"].write_bytes(bytes(size))
        else:
            fixture = ROOT / "calibration-swa-attention-boundary-holdout-v1"
            for key in ("cos", "sin", "key", "value", "meta", "sink"):
                src = fixture / f"{key}.bin"
                if not src.exists():
                    raise RuntimeError(f"missing Layer1 attention fixture: {src}")
                files[f"layer1_{key}"] = src
        for key in ("layer1_input_norm", "layer1_qkv", "layer1_qkv_scale"):
            files[key] = work / f"{key}.bin"
            files[key].write_bytes(payloads[key])
        files["layer1_oproj"] = work / "layer1_oproj.bin"
        files["layer1_oproj"].write_bytes(payloads["layer1_oproj"])
        files["layer1_post_norm"] = work / "layer1_post_norm.bin"
        files["layer1_post_norm"].write_bytes(payloads["layer1_post_norm"])
        files["layer1_correction"] = work / "layer1_correction.bin"
        files["layer1_correction"].write_bytes(payloads["layer1_correction"])
        if selected_pages is not None:
            for key, raw in zip(("selected_gate", "selected_gate_scale", "selected_up", "selected_up_scale", "selected_down", "selected_down_scale"), selected_pages):
                files[key] = work / f"{key}.bin"
                files[key].write_bytes(raw)
    for layer in attention_tail_layers:
        files.update(stage_swa_attention_payload(
            layer=layer, payloads=payloads, layer_table=layer_table,
            tokens=tokens, position=position, work=work,
        ))
    output_base = work / f"layer0-final-t{tokens}.bin"

    shader = lambda name: str(proto / name)
    outputs = [work / f"diag-{name}-t{tokens}.bin" for name in
               ("input-norm", "qkv", "attention", "oproj", "residual", "post-inv", "post-norm")]
    command = [
        str(exe),
        shader("f8_e4m3_gemm_bf16_packed.spv"),
        shader("layer0_input_rmsnorm_packed_bf16.spv"),
        shader("attention_layer0_ga_bf16.spv"),
        shader("oproj_layer0_bf16.spv"),
        shader("layer0_residual_bf16_packed.spv"),
        shader("layer0_rms_reduce_packed_bf16.spv"),
        shader("layer0_rms_apply_packed_bf16.spv"),
        str(files["qkv"]), str(files["qkv_scale"]), str(files["embedding"]),
        str(files["input_norm"]), str(files["cos"]), str(files["sin"]),
        str(files["oproj"]), str(files["post_norm"]),
        *(str(path) for path in outputs), str(tokens), str(position),
        shader("layer0_residual_rms_reduce_bf16.spv"),
        shader("layer0_rms_apply_bf16.spv"),
        shader("f8_e4m3_gemm_bf16_semantic.spv"),
        shader("layer0_bf16_cast.spv"),
        shader("layer0_swiglu_bf16.spv"),
        shader("layer0_final_residual_bf16.spv"),
        shader("layer0_bf16_to_f32.spv"),
        str(files["gate_w"]), str(files["gate_s"]), str(files["up_w"]),
        str(files["up_s"]), str(files["down_w"]), str(files["down_s"]),
        # The instance and selected discrete device target Vulkan 1.3.  Use
        # the production SPIR-V 1.6 router artifact; the Vulkan 1.1-targeted
        # shader is retained only as historical compatibility evidence.
        str(output_base), shader("mimo_router_gemm_tiled.spv"), str(files["router"]),
        # Never rely on the C++ executable's relative-path fallback: the
        # runner may be launched from any working directory.
        shader("mimo_f32_to_bf16_packed.spv"),
    ]
    if semantic_layer1:
        # The C++ optional ABI is argv[41]=F32->BF16 shader,
        # argv[42]=append shader, argv[43]=SWA shader, argv[44..55]=the
        # twelve Layer1 payloads, and argv[56]=the explicit layer table.
        command += [
            shader("mimo_qkv_bf16_rope_kv_append.spv"),
            shader("mimo_swa_attention_bf16_sink.spv"),
            str(files["layer1_input_norm"]), str(files["layer1_qkv"]), str(files["layer1_qkv_scale"]),
            str(files["layer1_cos"]), str(files["layer1_sin"]),
            str(files["layer1_key"]), str(files["layer1_value"]),
            str(files["layer1_meta"]), str(files["layer1_sink"]),
            str(files["layer1_oproj"]), str(files["layer1_post_norm"]),
            str(files["layer1_correction"]),
            str(LAYER_TABLE),
        ]
        if selected_pages is not None:
            command += [str(int(selected_expert)), *(str(files[key]) for key in ("selected_gate", "selected_gate_scale", "selected_up", "selected_up_scale", "selected_down", "selected_down_scale"))]
        elif resident_top8:
            command += resident_argv(ids=resident_ids or [], bank_files=resident_bank_files or {})
        if full_moe_representative:
            command += ["--full-moe-representative"]
    if oproj_paged:
        # Paged Layer0 reuses the semantic Layer1 extension ABI.  When the
        # payloads were already appended above, only the final mode marker is
        # added; the unbound paged holdout still supplies its two shaders and
        # table here.
        if not semantic_layer1:
            command += [shader("mimo_qkv_bf16_rope_kv_append.spv"),
                        shader("mimo_swa_attention_bf16_sink.spv"),
                        str(LAYER_TABLE)]
        command += ["--oproj-paged"]
    for layer in attention_tail_layers:
        prefix = f"layer{layer}_"
        command += [
            "--layer-attention-tail", str(layer),
            str(files[f"{prefix}input_norm"]), str(files[f"{prefix}qkv"]),
            str(files[f"{prefix}qkv_scale"]), str(files[f"{prefix}cos"]),
            str(files[f"{prefix}sin"]), str(files[f"{prefix}oproj"]),
            str(files[f"{prefix}post_norm"]), str(files[f"{prefix}sink"]),
        ]
        command += [
            "--layer-router-payload", str(layer),
            str(files[f"{prefix}router_weight"]),
            str(files[f"{prefix}router_correction"]),
        ]
    if full_layer is not None:
        command += ["--layer-full", str(full_layer)]
    # The manifest is a required, explicit source-of-truth marker for the
    # canonical C++ coordinator.  Keep it after all legacy and optional ABI
    # arguments so their positional indices remain frozen.
    command += ["--layer-payload-manifest", str(PAYLOAD_MANIFEST)]

    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, bufsize=0)
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    ready_queue: queue.Queue[bytes] = queue.Queue(maxsize=1)

    def read_ready_line() -> None:
        try:
            ready_queue.put(process.stdout.readline())
        except Exception as exc:  # pragma: no cover - child-process boundary
            ready_queue.put(f"READER_ERROR {exc}".encode("utf-8", "replace"))

    threading.Thread(target=read_ready_line, daemon=True).start()
    try:
        ready_raw = ready_queue.get(timeout=READY_TIMEOUT_SECONDS)
    except queue.Empty as exc:
        process.kill()
        stderr = process.stderr.read().decode("utf-8", "replace")
        raise RuntimeError(
            f"candidate READY timeout after {READY_TIMEOUT_SECONDS:.0f}s; "
            f"stage=pre_ready; stderr={stderr[-4000:]}"
        ) from exc
    ready = ready_raw.decode("utf-8", "replace").strip()
    if not ready.startswith("READY "):
        process.kill()
        stderr = process.stderr.read().decode("utf-8", "replace")
        raise RuntimeError(f"candidate READY failed: {ready!r}; stderr={stderr[-4000:]}")
    ready_fields = parse_kv(ready)

    def send_job(
        job_id: int,
        job_position: int,
        job_embedding: bytes | None = None,
        job_cos: bytes | None = None,
        job_sin: bytes | None = None,
    ) -> tuple[dict[str, str], bytes]:
        payload_embedding = embedding if job_embedding is None else job_embedding
        payload_cos = files["cos"].read_bytes() if job_cos is None else job_cos
        payload_sin = files["sin"].read_bytes() if job_sin is None else job_sin
        header = f"JOB {job_id} {job_position} {len(payload_embedding)} {len(payload_cos)} {len(payload_sin)}\n".encode("ascii")
        process.stdin.write(header + payload_embedding + payload_cos + payload_sin)
        process.stdin.flush()
        return read_job_result_with_timeout(process)

    def resolve_page_request_layer(values: dict[str, str]) -> int:
        raw_layer = values.get("page_request_layer")
        if raw_layer is None:
            raise RuntimeError("PAGE_COMMIT request is missing page_request_layer identity")
        try:
            layer = int(raw_layer)
        except ValueError as exc:
            raise RuntimeError(f"PAGE_COMMIT request has invalid page_request_layer: {raw_layer!r}") from exc
        if not 0 <= layer < len(layer_table["layers"]):
            raise RuntimeError(f"PAGE_COMMIT request layer is outside the canonical layer table: {layer}")
        row = layer_table["layers"][layer]
        if row["mlp"]["kind"] != "routed_moe" or int(row["mlp"]["experts"]) != ROUTER_ROWS:
            raise RuntimeError(f"PAGE_COMMIT request layer is not a routed 384-expert row: {layer}")
        return layer

    if continuous_layer1:
        assert continuous_embeddings is not None

        def rotary_payload(job_position: int) -> tuple[bytes, bytes]:
            job_cos, job_sin = build_rotary_tables(1, job_position, theta)
            cos_bytes = np.asarray(job_cos.view(torch.uint16).cpu().numpy(), dtype="<u2").tobytes()
            sin_bytes = np.asarray(job_sin.view(torch.uint16).cpu().numpy(), dtype="<u2").tobytes()
            return cos_bytes, sin_bytes

        continuous_rows: list[dict[str, Any]] = []
        continuous_page_commits: list[dict[str, Any]] = []
        continuous_page_manager: list[dict[str, Any]] = []
        active_generation = int(ready_fields.get("active_generation", "1"))
        current_ids = list(resident_ids or [])

        def continuous_snapshot() -> tuple[list[int], list[dict[str, int]], list[int], list[int], list[int]]:
            topk_path = Path(str(output_base) + ".router_topk_indices.bin")
            request_path = Path(str(output_base) + ".resident_page_requests.bin")
            topk = np.fromfile(topk_path, dtype="<u4") if topk_path.exists() else np.empty(0, dtype=np.uint32)
            requests = read_page_manager_requests(request_path)
            routed = [int(x) for x in topk.tolist()] if topk.size == RESIDENT_TOP8_COUNT else []
            requested = [row["page_id"] for row in requests if row["status"] == PAGE_REQUESTED]
            ready = [row["page_id"] for row in requests if row["status"] == PAGE_READY]
            rejected = [row["page_id"] for row in requests if row["status"] == PAGE_REJECTED]
            return routed, requests, requested, ready, rejected

        for index, token_embedding in enumerate(continuous_embeddings):
            job_position = int(position) + index
            job_cos, job_sin = rotary_payload(job_position)
            values, hidden = send_job(index + 1, job_position, token_embedding, job_cos, job_sin)
            routed, requests, requested, ready, rejected = continuous_snapshot()
            if len(routed) != RESIDENT_TOP8_COUNT or len(set(routed)) != RESIDENT_TOP8_COUNT:
                raise RuntimeError(f"continuous Layer1 route geometry mismatch at job {index + 1}: {routed}")
            missing = [expert for expert in routed if expert not in set(current_ids)]
            if set(requested) != set(missing) or rejected:
                raise RuntimeError(
                    f"continuous page request mismatch at job {index + 1}: "
                    f"requested={requested} missing={missing} rejected={rejected}"
                )
            commit_details: dict[str, Any] = {"performed": False, "reason": "no_missing_route"}
            if requested:
                request_layer = resolve_page_request_layer(values)
                next_generation = active_generation + 1
                current_ids, commit_details = send_page_commit(
                    process=process, source=source, current_ids=current_ids,
                    routed_ids=routed, generation=next_generation,
                    payload_manifest=payload_manifest, layer=request_layer,
                )
                active_generation = next_generation
                continuous_page_commits.append(commit_details)
                # Replaying the same position overwrites the same KV-ring slot;
                # it does not advance the sequence twice.  The next iteration
                # is the next token position on the same Vulkan process.
                values, hidden = send_job(index + 1, job_position, token_embedding, job_cos, job_sin)
                routed, requests, requested, ready, rejected = continuous_snapshot()
                if requested or rejected or set(ready) != set(routed):
                    raise RuntimeError(
                        f"continuous page commit did not publish all ready pages at job {index + 1}: "
                        f"requested={requested} ready={ready} rejected={rejected} routed={routed}"
                    )
            continuous_page_manager.append({
                "job": index + 1,
                "position": job_position,
                "route_ids": routed,
                "records": requests,
                "requested_ids": requested,
                "ready_ids": ready,
                "rejected_ids": rejected,
                "generation": active_generation,
                "layer": int(commit_details.get("layer", active_layer)),
            })
            continuous_rows.append({
                "job": index + 1,
                "position": job_position,
                "job_id": int(values.get("job_id", index + 1)),
                "finite": values.get("finite") == "1",
                "device_local": values.get("device_local_cross_dispatch_sync") == "1",
                "resident_gate": values.get("resident_top8_gate") == "1",
                "validation_error": values.get("validation_error") == "1" or values.get("resident_top8_validation_error") == "1",
                "resident_page_validation": values.get("resident_top8_page_validation"),
                "route_ids": routed,
                "generation": active_generation,
                "page_commit": commit_details,
            })

        process.stdin.write(b"QUIT\n")
        process.stdin.flush()
        process.stdin.close()
        process.wait(timeout=60)
        stderr = process.stderr.read().decode("utf-8", "replace")
        runtime_stderr = str(classify_stderr(stderr)["runtime_stderr"])
        all_finite = bool(continuous_rows and all(row["finite"] for row in continuous_rows))
        all_device_local = bool(continuous_rows and all(row["device_local"] for row in continuous_rows))
        all_resident_gate = bool(continuous_rows and all(row["resident_gate"] for row in continuous_rows))
        all_validation_clean = bool(continuous_rows and all(not row["validation_error"] for row in continuous_rows))
        continuous_gate = bool(
            process.returncode == 0 and not runtime_stderr and all_finite and all_device_local and
            all_resident_gate and all_validation_clean and
            all(not row["requested_ids"] and not row["rejected_ids"] for row in continuous_page_manager)
        )
        return {
            "T": 1,
            "semantic_layer1": True,
            "continuous_layer1": True,
            "finite_gate": all_finite,
            "validation_error_free": all_validation_clean,
            "hidden_metric": {"bitwise_equal": None, "scope": "not_compared_in_continuous_page_gate"},
            "router_cpu_holdout": None,
            "device_local_cross_dispatch_sync_gate": all_device_local,
            "selected_expert_device_local_gate": False,
            "continuous_layer1_page_manager_gate": continuous_gate,
            "continuous_layer1_rows": continuous_rows,
            "page_manager": {
                "protocol": "canonical_gpu_route_to_request_buffer_continuous_same_process",
                "jobs": continuous_page_manager,
                "active_generation": active_generation,
            },
            "page_commit": continuous_page_commits,
            "resident_top8": {
                "fixed_resident_ids": False,
                "dynamic_page_commit": bool(continuous_page_commits),
                "resident_ids": current_ids,
                "page_table_lookup": continuous_gate,
                "top8_all_hit": continuous_gate,
                "per_slot": [],
                "combined_finite": all_resident_gate,
                "device_local": all_device_local,
                "validation_error": not all_validation_clean,
                "gate": continuous_gate,
                "runtime_ready": False,
            },
            "topk_route": {"indices": continuous_rows[-1]["route_ids"], "finite": all_finite},
            "runtime_stderr": runtime_stderr,
            "runtime_ready": False,
            "numeric_holdout": False,
            "consumer_stage": SEMANTIC_FULL_MOE_T1_STAGE if full_moe_representative else SEMANTIC_SWA_T1_STAGE,
        }

    values, hidden = send_job(1, position)
    page_commit_info: dict[str, Any] = {"performed": False, "reason": "no_missing_route"}
    page_manager_info: dict[str, Any] = {"protocol": "not_bound"}
    if resident_top8:
        first_topk_path = Path(str(output_base) + ".router_topk_indices.bin")
        first_topk = np.fromfile(first_topk_path, dtype="<u4") if first_topk_path.exists() else np.empty(0, dtype=np.uint32)
        request_path = Path(str(output_base) + ".resident_page_requests.bin")
        first_requests = read_page_manager_requests(request_path)
        requested_ids = [row["page_id"] for row in first_requests if row["status"] == PAGE_REQUESTED]
        ready_ids = [row["page_id"] for row in first_requests if row["status"] == PAGE_READY]
        rejected_ids = [row["page_id"] for row in first_requests if row["status"] == PAGE_REJECTED]
        page_manager_info = {
            "protocol": "canonical_gpu_route_to_request_buffer",
            "request_artifact": str(request_path.resolve()),
            "first_job": {"records": first_requests, "requested_ids": requested_ids,
                          "ready_ids": ready_ids, "rejected_ids": rejected_ids},
        }
        if first_topk.size == RESIDENT_TOP8_COUNT and len(set(int(x) for x in first_topk.tolist())) == RESIDENT_TOP8_COUNT:
            routed_ids = [int(x) for x in first_topk.tolist()]
            missing = [expert for expert in routed_ids if expert not in set(resident_ids or [])]
            if set(requested_ids) != set(missing) or rejected_ids:
                raise RuntimeError(
                    f"page manager request mismatch: requested={requested_ids} missing={missing} rejected={rejected_ids}"
                )
            if requested_ids:
                request_layer = resolve_page_request_layer(values)
                current_generation = int(ready_fields.get("active_generation", "1"))
                resident_ids, page_commit_info = send_page_commit(
                    process=process, source=source, current_ids=list(resident_ids or []),
                    routed_ids=routed_ids, generation=current_generation + 1,
                    payload_manifest=payload_manifest, layer=request_layer,
                )
                values, hidden = send_job(2, position)
                page_commit_info["second_job"] = True
            else:
                page_commit_info["routed_ids"] = routed_ids
        else:
            page_commit_info = {"performed": False, "reason": "invalid_or_missing_topk"}
        final_requests = read_page_manager_requests(request_path)
        page_manager_info["final_job"] = {
            "records": final_requests,
            "requested_ids": [row["page_id"] for row in final_requests if row["status"] == PAGE_REQUESTED],
            "ready_ids": [row["page_id"] for row in final_requests if row["status"] == PAGE_READY],
            "rejected_ids": [row["page_id"] for row in final_requests if row["status"] == PAGE_REJECTED],
        }
    process.stdin.write(b"QUIT\n")
    process.stdin.flush()
    process.stdin.close()
    process.wait(timeout=60)
    stderr = process.stderr.read().decode("utf-8", "replace")
    router_path = Path(str(output_base) + ".router_logits.bin")
    router = np.fromfile(router_path, dtype="<f4") if router_path.exists() else np.empty(0, dtype=np.float32)
    topk_indices_path = Path(str(output_base) + ".router_topk_indices.bin")
    topk_weights_path = Path(str(output_base) + ".router_topk_weights.bin")
    topk_indices = np.fromfile(topk_indices_path, dtype="<u4") if topk_indices_path.exists() else np.empty(0, dtype=np.uint32)
    topk_weights = np.fromfile(topk_weights_path, dtype="<f4") if topk_weights_path.exists() else np.empty(0, dtype=np.float32)
    resident_final_path = Path(str(output_base) + ".resident_top8_final_f32.bin")
    resident_final_result = (
        np.fromfile(resident_final_path, dtype="<f4")
        if resident_top8 and resident_final_path.exists()
        else np.empty(0, dtype=np.float32)
    )
    layer1_post_norm_path = Path(str(output_base) + ".layer1_post_norm_bf16.bin")
    layer1_post_norm_bf16 = (np.fromfile(layer1_post_norm_path, dtype="<u2")
                             if semantic_layer1 and layer1_post_norm_path.exists()
                             else np.empty(0, dtype=np.uint16))
    attention_tail_post_norm_paths = {
        layer: Path(str(output_base) + f".attention_layer_{layer}_post_norm_bf16.bin")
        for layer in attention_tail_layers
    }
    attention_tail_post_norm = {
        layer: (np.fromfile(path, dtype="<u2") if path.exists() else np.empty(0, dtype=np.uint16))
        for layer, path in attention_tail_post_norm_paths.items()
    }
    attention_tail_finite = bool(
        all(values.size == HIDDEN and np.isfinite(bf16_to_f32(values)).all()
            for values in attention_tail_post_norm.values())
    )
    attention_tail_runtime_gate = bool(
        attention_tail_finite and
        (not attention_tail_layers or values.get("attention_tail_device_local") == "1") and
        (not attention_tail_layers or values.get("attention_tail_device_local_count") == str(len(attention_tail_layers)))
    )
    hidden_f32 = np.frombuffer(hidden, dtype="<f4").copy()
    router_weight = np.frombuffer(payloads["router"], dtype="<u2").astype("<u4")
    router_weight = (router_weight << 16).view("<f4").reshape(ROUTER_ROWS, HIDDEN)
    expected_router = (hidden_f32.reshape(tokens, HIDDEN) @ router_weight.T
                       if not full_moe_representative else np.empty(0, dtype=np.float32))
    hidden_reference_path = ROOT / "bf16-integrated-ffn-same-graph-fixture" / f"layer0_final_f32_gpu_t{tokens}.bin"
    hidden_reference = (np.fromfile(hidden_reference_path, dtype="<f4")
                        if (hidden_reference_path.exists() and not full_moe_representative)
                        else np.empty(0, dtype=np.float32))
    hidden_metric = metric(hidden_f32, hidden_reference) if hidden_reference.size else {
        "shape_equal": False, "bitwise_equal": False, "max_abs": None, "relative_l2": None, "finite": False,
    }
    topk_finite = bool(
        topk_indices.size == 8 and topk_weights.size == 8 and
        np.all(topk_indices < ROUTER_ROWS) and np.isfinite(topk_weights).all()
    )
    stderr_state = classify_stderr(stderr)
    resident_info: dict[str, Any] = {}
    if resident_top8:
        if resident_final_artifact is not None:
            if not (resident_final_result.size == HIDDEN and np.isfinite(resident_final_result).all()):
                raise RuntimeError("resident final artifact is missing, malformed, or non-finite")
            destination = resident_final_artifact.resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.asarray(resident_final_result, dtype="<f4").tofile(destination)
            # Keep the BF16 attention residual beside the final vector for
            # calibration diagnosis.  It is a diagnostic snapshot, not a
            # transport edge and is never used to claim runtime readiness.
            residual_path = Path(str(output_base) + ".layer1_residual_bf16.bin")
            if residual_path.is_file():
                residual_destination = destination.with_name(destination.stem + ".layer1_residual.bf16")
                residual_destination.write_bytes(residual_path.read_bytes())
            post_norm_path = Path(str(output_base) + ".layer1_post_norm_bf16.bin")
            if post_norm_path.is_file():
                post_norm_destination = destination.with_name(destination.stem + ".post_norm.bf16")
                post_norm_destination.write_bytes(post_norm_path.read_bytes())
        resident_info = resident_evidence(
            values=values,
            ready_fields=ready_fields,
            ids=resident_ids or [],
            topk_indices=topk_indices,
            topk_weights=topk_weights,
            returncode=process.returncode,
            stderr=stderr,
        )
        resident_info["fixed_resident_ids"] = not bool(page_commit_info.get("performed", False))
        if resident_final_artifact is not None:
            resident_info["final_f32_artifact"] = artifact(resident_final_artifact.resolve())
            residual_destination = resident_final_artifact.resolve().with_name(
                resident_final_artifact.resolve().stem + ".layer1_residual.bf16"
            )
            if residual_destination.is_file():
                resident_info["attention_residual_bf16_artifact"] = artifact(residual_destination)
            post_norm_destination = resident_final_artifact.resolve().with_name(
                resident_final_artifact.resolve().stem + ".post_norm.bf16"
            )
            if post_norm_destination.is_file():
                resident_info["post_norm_bf16_artifact"] = artifact(post_norm_destination)
    selected_expert_gate = False
    selected_info: dict[str, Any] = {}
    if selected_expert is not None:
        selected_route_path = Path(str(output_base) + ".selected_route_value.bin")
        selected_combined_path = Path(str(output_base) + ".selected_expert_combined_f32.bin")
        route_raw = selected_route_path.read_bytes() if selected_route_path.exists() else b""
        combined = np.fromfile(selected_combined_path, dtype="<f4") if selected_combined_path.exists() else np.empty(0, dtype=np.float32)
        route_weight, route_found = struct.unpack("<fI", route_raw) if len(route_raw) == 8 else (float("nan"), 0)
        route_in_topk = bool(topk_indices.size == 8 and int(selected_expert) in set(int(x) for x in topk_indices.tolist()))
        selected_expert_gate = bool(semantic_layer1 and values.get("selected_expert_bound") == "1" and values.get("selected_expert_gemm_device_local") == "1" and route_found in (0, 1) and route_found == 1 and route_in_topk and np.isfinite(route_weight) and combined.size == HIDDEN and np.isfinite(combined).all() and process.returncode == 0 and not stderr)
        selected_info = {
            "expert_id": int(selected_expert),
            "route_weight": float(route_weight),
            "route_found": int(route_found),
            "route_bytes": len(route_raw),
            "combined_bytes": int(combined.nbytes),
            "combined_finite": bool(combined.size == HIDDEN and np.isfinite(combined).all()),
            "route_in_device_topk": route_in_topk,
            "device_local": True,
            "gate": selected_expert_gate,
            "scope": "single selected expert page only; not full MoE",
        }
    topk_route: dict[str, Any] = {
        "indices": topk_indices.tolist(),
        "weights": topk_weights.tolist(),
        "finite": topk_finite,
        "device_local": bool(semantic_layer1),
        "provenance": "bounded_runtime_probe",
    }
    semantic_topk_gate = False
    if semantic_layer1:
        # Semantic routing is validated against the exact post-norm diagnostic
        # and the Layer1 router/correction payloads.  The old Layer0 hidden ->
        # router-logit metric is intentionally retained only for non-semantic
        # runs and is not a valid semantic top-k oracle.
        oracle = layer1_topk_cpu_oracle(
            layer1_post_norm_bf16,
            np.frombuffer(payloads["router"], dtype="<u2"),
            np.frombuffer(payloads["layer1_correction"], dtype="<f4"),
        )
        oracle_indices = np.asarray(oracle.get("indices", []), dtype=np.uint32)
        oracle_weights = np.asarray(oracle.get("weights", []), dtype=np.float32)
        gpu_weights = np.asarray(topk_weights, dtype=np.float32)
        ids_match = bool(topk_indices.size == 8 and oracle_indices.size == 8 and
                         np.array_equal(topk_indices, oracle_indices))
        weights_metric = metric(gpu_weights, oracle_weights) if oracle_weights.size else {
            "shape_equal": False, "bitwise_equal": False, "max_abs": None,
            "relative_l2": None, "finite": False,
        }
        weights_match = bool(weights_metric.get("shape_equal") and
                             weights_metric.get("finite") and
                             weights_metric.get("max_abs", float("inf")) <= 2e-4)
        gpu_sum = float(np.sum(gpu_weights, dtype=np.float32)) if gpu_weights.size else None
        oracle_sum = oracle.get("sum")
        sum_abs = (abs(gpu_sum - float(oracle_sum))
                   if gpu_sum is not None and oracle_sum is not None else None)
        sum_match = bool(sum_abs is not None and sum_abs <= 2e-4 and
                         abs(gpu_sum - 1.0) <= 2e-4 and abs(float(oracle_sum) - 1.0) <= 2e-4)
        post_norm_finite = bool(
            layer1_post_norm_bf16.size == HIDDEN and
            oracle.get("finite") and
            np.isfinite(bf16_to_f32(layer1_post_norm_bf16)).all()
        )
        finite_match = bool(topk_finite and post_norm_finite and oracle.get("finite", False))
        semantic_topk_gate = bool(ids_match and weights_match and sum_match and finite_match)
        topk_route.update({
            "post_norm_path": str(layer1_post_norm_path),
            "post_norm_bytes": int(layer1_post_norm_bf16.nbytes),
            "cpu_oracle": oracle,
            "ids_match": ids_match,
            "weights_metric": weights_metric,
            "weights_match": weights_match,
            "sum": {
                "gpu": gpu_sum,
                "cpu_oracle": oracle_sum,
                "max_abs": sum_abs,
                "match": sum_match,
            },
            "finite_match": finite_match,
            "gate": semantic_topk_gate,
        })
    validation_error_free = bool(ready_fields.get("validation_error") == "0" and values.get("validation_error") == "0")
    result = {
        "T": tokens,
        "token_ids": token_ids,
        "full_moe_representative": bool(full_moe_representative),
        "full_moe_layer": active_layer if full_moe_representative else None,
        "full_layer": full_layer,
        "full_layer_gate": bool(full_layer is not None and process.returncode == 0 and values.get("resident_top8_final_device_local") == "1" and values.get("resident_top8_page_validation") == "0"),
        "active_layer_config": {
            "layer": active_layer,
            "executor_variant": active_row["executor_variant"],
            "attention": active_row["attention"],
            "mlp": active_row["mlp"],
            "layer_table_sha256": layer_table_sha256,
        },
        "attention_tail_layers": attention_tail_layers,
        "attention_tail_contract": attention_tail_contract,
        "ready": ready,
        "result_header": values,
        "candidate_returncode": process.returncode,
        "stderr": stderr,
        "stderr_phase_markers": stderr_state["stderr_phase_markers"],
        "runtime_stderr": stderr_state["runtime_stderr"],
        "ready_fields": ready_fields,
        "validation_error_free": validation_error_free,
        "hidden_bytes": len(hidden),
        "hidden_reference": (str(full_moe_input.resolve()) if full_moe_representative and full_moe_input is not None else str(hidden_reference_path)),
        "hidden_metric": hidden_metric,
        "router_logits_bytes": int(router.nbytes),
        "router_metric": metric(router, expected_router),
        "topk_route": topk_route,
        "resident_top8": resident_info,
        "page_commit": page_commit_info,
        "page_manager": page_manager_info,
        "selected_expert": selected_info,
        "selected_route": (selected_info if selected_expert is not None else {"device_local": False, "bytes": 0, "gate": False}),
        "selected_expert_combined": (selected_info if selected_expert is not None else {"bytes": 0, "finite": False, "gate": False}),
        "attention_tail_evidence": {
            "layers": {
                str(layer): {
                    "path": str(attention_tail_post_norm_paths[layer]),
                    "post_norm_bytes": int(attention_tail_post_norm[layer].nbytes),
                    "finite": bool(attention_tail_post_norm[layer].size == HIDDEN and np.isfinite(bf16_to_f32(attention_tail_post_norm[layer])).all()),
                }
                for layer in attention_tail_layers
            },
            "device_local": attention_tail_runtime_gate,
            "gate": attention_tail_runtime_gate,
        },
        "device_local_cross_dispatch_sync": {
            "producer_buffer": (f"layer{active_layer - 1}_output_hidden_bf16" if full_moe_representative else CANONICAL_HIDDEN_BUFFER),
            "result_output_buffer": (f"layer{active_layer}_full_moe_output_f32" if full_moe_representative else CANONICAL_HIDDEN_BUFFER),
            "consumer_stage": (SEMANTIC_FULL_MOE_T1_STAGE if full_moe_representative else SEMANTIC_SWA_T1_STAGE) if semantic_layer1 else ROUTER_SYNC_ONLY_STAGE,
            "consumer_descriptor_binding": 1,
            "barrier": "VK_ACCESS_SHADER_WRITE_BIT -> VK_ACCESS_SHADER_READ_BIT; COMPUTE -> COMPUTE",
            "sync_primitive": ("compute_buffer_memory_barrier + ordered_same_queue_submission"
                               if attention_tail_layers else "compute_buffer_memory_barrier"),
            "timeline_semaphore_enabled": False,
            "host_activation_copy_between_stages": False,
            "diagnostic_readback_after_router_only": not attention_tail_layers,
            "model_boundary_correct": False,
            "skipped_between": ([f"layers0-{active_layer - 1}", f"ordered layer{active_layer} predecessor boundary"] if full_moe_representative else
                                ["layer1.moe"] if semantic_layer1 else
                                ["layer1.input_layernorm", "layer1.self_attn", "layer1.post_attention_layernorm", "layer1.moe"]),
            "provenance": "bounded_runtime_probe",
        },
    }
    result["finite_gate"] = bool(values.get("finite") == "1" and np.isfinite(hidden_f32).all() and np.isfinite(router).all() and (not attention_tail_layers or attention_tail_runtime_gate))
    router_cpu_holdout = bool(
        semantic_topk_gate if semantic_layer1 else
        result["router_metric"].get("max_abs", float("inf")) <= 1e-4
    )
    result["router_cpu_holdout"] = router_cpu_holdout
    result["device_local_cross_dispatch_sync_gate"] = bool(
        result["finite_gate"]
        and result["validation_error_free"]
        and values.get("device_local_cross_dispatch_sync") == "1"
        and values.get("compute_barrier") == "1"
        and values.get("producer_buffer") == (f"layer{active_layer - 1}_output_hidden_bf16" if full_moe_representative else CANONICAL_HIDDEN_BUFFER)
        and values.get("consumer_stage") == ((SEMANTIC_FULL_MOE_T1_STAGE if full_moe_representative else SEMANTIC_SWA_T1_STAGE) if semantic_layer1 else ROUTER_SYNC_ONLY_STAGE)
        and ready_fields.get("consumer_stage") == values.get("consumer_stage")
        and ready_fields.get("layer1_attention_t1") == ("1" if semantic_layer1 else "0")
        and ready_fields.get("attention_connected") == ("1" if semantic_layer1 else "0")
        and ready_fields.get("layer1_attention_tail_postnorm") == ("1" if semantic_layer1 else "0")
        and ready_fields.get("layer1_topk_t1") == ("1" if semantic_layer1 else "0")
        and ready_fields.get("router_topk_device_local") == ("1" if semantic_layer1 else "0")
        and (not resident_top8 or values.get("layer1_hidden_commit_device_local") == "1")
        and (not full_moe_representative or (
            values.get("full_moe_representative") == "1"
            and values.get("full_moe_global_page_state_device_local") == "1"
            and values.get("full_moe_uses_swa_ring") == "0"
        ))
        and values.get("model_boundary_correct") == "0"
    )
    result["semantic_layer1"] = bool(semantic_layer1)
    result["layer1_hidden_commit_device_local"] = bool(
        resident_top8 and values.get("layer1_hidden_commit_device_local") == "1"
    )
    result["attention_tail_device_local"] = attention_tail_runtime_gate
    result["selected_expert_device_local_gate"] = bool(selected_expert_gate) if selected_expert is not None else False
    result["numeric_holdout"] = False if semantic_layer1 else result["device_local_cross_dispatch_sync_gate"]
    return result


def main() -> int:
    naming_contract = load_naming_contract()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(r"D:\NexModels\source\mimo-v2.6-pro"))
    parser.add_argument("--prototype", type=Path, default=ROOT / "exact-runtime-prototype")
    parser.add_argument("--executable", type=Path, default=ROOT / "exact-runtime-prototype" / "vulkan_device_local_cross_dispatch_sync_probe.exe")
    parser.add_argument("--token-ids", default="46254,220,17,10")
    parser.add_argument("--position", type=int, default=262000)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "activation-boundary-same-device-runtime-probe.json")
    parser.add_argument("--report-refresh", action="store_true", help="explicitly refresh the canonical report; permits the pre-dispatch wiring check before the strict post-write audit")
    parser.add_argument("--semantic-layer1", action="store_true", help="run T=1 with Layer1 weights and SWA fixture; numeric holdout remains false")
    parser.add_argument("--full-moe-representative", action="store_true", help="run the bounded first full_moe row global page-state plus resident top-8 T=1 gate")
    parser.add_argument("--full-moe-input", type=Path, default=DEFAULT_FULL_MOE_INPUT,
                        help="external predecessor hidden boundary NPZ containing the active full_moe layer float32 [1,6144]")
    parser.add_argument("--continuous-layer1", action="store_true", help="run multiple T=1 Layer1 jobs in one Vulkan process with request-driven page commits")
    parser.add_argument(
        "--layer-attention-tail",
        action="append",
        type=int,
        default=[],
        metavar="LAYER",
        help="append a bounded SWA attention tail for the layer-table row; repeat for each consecutive layer (currently 2 then 3)",
    )
    parser.add_argument("--selected-expert", type=int, default=None, help="optional semantic T=1 single-expert page path; uploads one Layer1 expert before READY")
    parser.add_argument("--resident-top8", action="store_true", help="run the bounded semantic T=1 fixed-eight resident bank ABI")
    parser.add_argument("--resident-expert-ids", default=None, help="exactly eight comma-separated expert ids; when omitted, use the ABI inventory ids")
    parser.add_argument("--resident-abi-inventory", type=Path, default=DEFAULT_RESIDENT_ABI_INVENTORY, help="known eight-page ABI inventory used only to construct selected banks")
    parser.add_argument("--resident-bank-gate", type=Path, default=None)
    parser.add_argument("--resident-bank-gate-scale", type=Path, default=None)
    parser.add_argument("--resident-bank-up", type=Path, default=None)
    parser.add_argument("--resident-bank-up-scale", type=Path, default=None)
    parser.add_argument("--resident-bank-down", type=Path, default=None)
    parser.add_argument("--resident-bank-down-scale", type=Path, default=None)
    parser.add_argument("--resident-final-artifact", type=Path, default=None,
                        help="retain the bounded resident-top8 final FP32 vector for the independent BF16 oracle")
    parser.add_argument("--resident-phase-diag", action="store_true", help="run startup-only resident bank resource/upload phases")
    parser.add_argument("--resident-phase-output", type=Path, default=ROOT / "reports" / "resident-phase-diagnostic-v1.json")
    parser.add_argument("--resident-phase-timeout", type=float, default=30.0, help="hard timeout for startup-only resident diagnostic")
    parser.add_argument("--resident-phase-max-mib", type=int, default=192, help="device allocation cap for startup-only resident diagnostic")
    parser.add_argument("--oproj-paged", action="store_true", help="run T=1 Layer0 with canonical 128-row paging; with --semantic-layer1 the paged output feeds the device-local Layer1 ABI")
    parser.add_argument("--oproj-weight-file", type=Path, default=ROOT / "bf16-attention-candidate-fixture" / "o_proj_layer0_bf16.bin", help="raw BF16 [6144,16384] o_proj file for --oproj-paged")
    parser.add_argument("--qkv-weight-file", type=Path, default=ROOT / "bf16-integrated-ffn-same-graph-fixture" / "qkv_weight_f8.bin", help="raw F8 [27136,6144] qkv file for --oproj-paged")
    parser.add_argument("--qkv-scale-file", type=Path, default=ROOT / "bf16-integrated-ffn-same-graph-fixture" / "qkv_weight_scale_inv_f32.bin", help="raw F32 [216,48] qkv scale file for --oproj-paged")
    args = parser.parse_args()
    if args.resident_final_artifact is not None and not args.resident_top8:
        parser.error("--resident-final-artifact requires --resident-top8")
    if args.resident_phase_diag:
        if args.resident_phase_timeout <= 0 or args.resident_phase_timeout > 600:
            parser.error("--resident-phase-timeout must be in (0, 600]")
        if args.resident_phase_max_mib <= 0 or args.resident_phase_max_mib > 4096:
            parser.error("--resident-phase-max-mib must be in [1, 4096]")
        diagnostic_bank_args = {
            "gate": args.resident_bank_gate,
            "gate_scale": args.resident_bank_gate_scale,
            "up": args.resident_bank_up,
            "up_scale": args.resident_bank_up_scale,
            "down": args.resident_bank_down,
            "down_scale": args.resident_bank_down_scale,
        }
        if any(path is None for path in diagnostic_bank_args.values()):
            parser.error("--resident-phase-diag requires all six --resident-bank-* payloads")
        if args.semantic_layer1 or args.selected_expert is not None or args.resident_top8 or args.oproj_paged:
            parser.error("--resident-phase-diag cannot be combined with model dispatch modes")
        return run_resident_phase_diagnostic(
            executable=args.executable.resolve(),
            bank_files={key: path.resolve() for key, path in diagnostic_bank_args.items() if path is not None},
            output=args.resident_phase_output,
            timeout_seconds=args.resident_phase_timeout,
            max_mib=args.resident_phase_max_mib,
        )
    if args.selected_expert is not None and not args.semantic_layer1:
        parser.error("--selected-expert requires --semantic-layer1")
    if args.full_moe_representative and not args.semantic_layer1:
        parser.error("--full-moe-representative requires --semantic-layer1")
    if args.full_moe_representative and not args.resident_top8:
        parser.error("--full-moe-representative requires --resident-top8")
    if args.full_moe_representative and args.continuous_layer1:
        parser.error("--full-moe-representative cannot use --continuous-layer1")
    if args.continuous_layer1 and not args.resident_top8:
        parser.error("--continuous-layer1 requires --resident-top8")
    attention_tail_layers = [int(layer) for layer in args.layer_attention_tail]
    if len(attention_tail_layers) != len(set(attention_tail_layers)):
        parser.error("--layer-attention-tail cannot repeat a layer")
    layer_table_for_args, _ = load_layer_table(LAYER_TABLE)
    if attention_tail_layers:
        expected_layers = list(range(2, max(attention_tail_layers) + 1))
        if attention_tail_layers != expected_layers:
            parser.error("--layer-attention-tail must be one contiguous chain starting at layer 2")
        for layer in attention_tail_layers:
            if layer >= len(layer_table_for_args["layers"]):
                parser.error(f"--layer-attention-tail layer {layer} is outside the canonical layer table")
            row = layer_table_for_args["layers"][layer]
            if row["executor_variant"] != "swa_moe" or row["attention"]["kind"] != "sliding_window":
                parser.error(f"--layer-attention-tail layer {layer} is not a canonical SWA layer")
    if attention_tail_layers and (not args.semantic_layer1 or not args.resident_top8):
        parser.error("--layer-attention-tail requires --semantic-layer1 and --resident-top8")
    if attention_tail_layers and args.continuous_layer1:
        parser.error("--layer-attention-tail cannot be combined with --continuous-layer1")
    if args.selected_expert is not None and not 0 <= args.selected_expert < ROUTER_ROWS:
        parser.error("--selected-expert must be in [0, 383]")
    resident_ids: list[int] | None = None
    resident_inventory: dict[str, Any] | None = None
    resident_bank_args = {
        "gate": args.resident_bank_gate,
        "gate_scale": args.resident_bank_gate_scale,
        "up": args.resident_bank_up,
        "up_scale": args.resident_bank_up_scale,
        "down": args.resident_bank_down,
        "down_scale": args.resident_bank_down_scale,
    }
    explicit_resident_bank_count = sum(path is not None for path in resident_bank_args.values())
    if not args.resident_top8 and (args.resident_expert_ids is not None or explicit_resident_bank_count):
        parser.error("resident expert ids and bank payloads require --resident-top8")
    if args.resident_top8:
        if not args.semantic_layer1:
            parser.error("--resident-top8 requires --semantic-layer1")
        if args.selected_expert is not None:
            parser.error("--resident-top8 cannot be combined with --selected-expert")
        try:
            resident_ids = parse_resident_ids(args.resident_expert_ids)
            if explicit_resident_bank_count not in (0, len(RESIDENT_BANK_KEYS)):
                raise ValueError("provide all six --resident-bank-* payloads, or none")
            if explicit_resident_bank_count == 0:
                inventory_ids, resident_inventory = read_resident_inventory(args.resident_abi_inventory)
                if resident_ids is None:
                    raise ValueError(
                        "--resident-expert-ids is required when constructing a runtime bank; "
                        "inventory route_ids are historical geometry metadata, not a live route"
                    )
                inventory_source = resident_inventory.get("source_model")
                if inventory_source and Path(str(inventory_source)).resolve() != args.source.resolve():
                    raise ValueError(
                        "resident ABI inventory source_model does not match --source; "
                        f"inventory={inventory_source}, source={args.source.resolve()}"
                    )
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    if args.continuous_layer1 and args.selected_expert is not None:
        parser.error("--continuous-layer1 cannot be combined with --selected-expert")
    # Production runs consume the active report contract strictly.  A caller
    # that intentionally replaces that report must opt in explicitly; the
    # post-write audit below remains strict in both modes.
    static_preflight = run_preflight(allow_report_refresh=args.report_refresh)
    if not static_preflight["all_static_gates_pass"]:
        print(json.dumps({
            "output": str(args.output.resolve()),
            "error": "static preflight failed; Vulkan dispatch was not started",
            "static_preflight": static_preflight,
        }, ensure_ascii=False), file=sys.stderr)
        return 2
    token_ids = [int(x.strip()) for x in str(args.token_ids).split(",") if x.strip()]
    layer_table, layer_table_sha256 = load_layer_table(LAYER_TABLE)
    payload_manifest = load_payload_manifest(args.source.resolve(), layer_table_sha256)
    layer_dispatch_plan = build_layer_dispatch_plan(layer_table, payload_manifest)
    full_moe_layers = [
        int(row.layer)
        for row in layer_dispatch_plan
        if row.executor_variant == "full_moe"
    ]
    active_layer = full_moe_layers[0] if args.full_moe_representative else 1
    if args.full_moe_representative and len(token_ids) < 1:
        parser.error("--full-moe-representative requires at least one token id")
    if args.oproj_paged:
        token_ids = token_ids[:1]
    elif args.semantic_layer1 and not args.continuous_layer1:
        token_ids = token_ids[:1]
    elif len(token_ids) < 4:
        raise SystemExit("--token-ids must contain at least four IDs for T=1..4")
    resident_bank_files: dict[str, Path] | None = None
    resident_payload: dict[str, Any] | None = None
    if args.resident_top8 and explicit_resident_bank_count == len(RESIDENT_BANK_KEYS):
        resident_bank_files = {key: path.resolve() for key, path in resident_bank_args.items() if path is not None}
        resident_payload = validate_resident_bank_files(resident_bank_files)
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="mimo-same-device-boundary-", dir=str(args.output.resolve().parent)) as directory:
        work = Path(directory)
        if args.resident_top8 and resident_bank_files is None:
            if resident_ids is None or resident_inventory is None:
                raise RuntimeError("resident top-8 bank construction was not resolved")
            resident_bank_files, resident_payload = materialize_resident_bank(
                source=args.source.resolve(), ids=resident_ids, inventory=resident_inventory, work=work,
                payload_manifest=payload_manifest, layer=active_layer,
            )
        token_range = (1,) if (args.semantic_layer1 or args.oproj_paged) else range(1, 5)
        for tokens in token_range:
            results.append(run_one(source=args.source.resolve(), proto=args.prototype.resolve(), work=work,
                                   token_ids=(token_ids if args.continuous_layer1 else token_ids[:tokens]), position=int(args.position), exe=args.executable.resolve(),
                                   semantic_layer1=args.semantic_layer1, oproj_paged=args.oproj_paged,
                                   selected_expert=args.selected_expert,
                                   resident_top8=args.resident_top8, resident_ids=resident_ids,
                                   resident_bank_files=resident_bank_files, resident_payload=resident_payload,
                                   continuous_layer1=args.continuous_layer1,
                                   attention_tail_layers=tuple(attention_tail_layers),
                                   full_moe_representative=args.full_moe_representative,
                                   full_moe_input=args.full_moe_input.resolve() if args.full_moe_representative else None,
                                   payload_manifest=payload_manifest,
                                   resident_final_artifact=args.resident_final_artifact,
                                   oproj_weight_file=args.oproj_weight_file.resolve() if args.oproj_paged else None,
                                   qkv_weight_file=args.qkv_weight_file.resolve() if args.oproj_paged else None,
                                   qkv_scale_file=args.qkv_scale_file.resolve() if args.oproj_paged else None))
    resident_rows = [row.get("resident_top8", {}) for row in results] if args.resident_top8 else []
    page_commit_rows = [row.get("page_commit", {}) for row in results] if args.resident_top8 else []
    page_commit_events = [
        item
        for row in page_commit_rows
        for item in (row if isinstance(row, list) else [row])
        if isinstance(item, dict)
    ]
    final_resident_ids = (resident_rows[-1].get("resident_ids", list(resident_ids or []))
                          if resident_rows else list(resident_ids or []))
    resident_summary = {
        "fixed_resident_ids": bool(resident_rows and all(row.get("fixed_resident_ids", False) for row in resident_rows)),
        "dynamic_page_commit": bool(any(row.get("performed", False) for row in page_commit_events)),
        "page_commit": page_commit_rows,
        "resident_ids": [int(expert) for expert in final_resident_ids],
        "page_lookup_general": False,
        "page_table_lookup": bool(resident_rows and all(row.get("page_table_lookup", False) for row in resident_rows)),
        "top8_all_hit": bool(resident_rows and all(row.get("top8_all_hit", False) for row in resident_rows)),
        "per_slot": (resident_rows[0].get("per_slot", []) if resident_rows else []),
        "combined_finite": bool(resident_rows and all(row.get("combined_finite", False) for row in resident_rows)),
        "device_local": bool(resident_rows and all(row.get("device_local", False) for row in resident_rows)),
        "validation_error": bool(any(row.get("validation_error", True) for row in resident_rows)),
        "stderr_phase_markers": (resident_rows[0].get("stderr_phase_markers", []) if resident_rows else []),
        "runtime_stderr": "\n".join(str(row.get("runtime_stderr", "")) for row in resident_rows if row.get("runtime_stderr")),
        "runtime_ready": False,
        "gate": bool(resident_rows and all(row.get("gate", False) for row in resident_rows)),
        "final_f32_artifact": (resident_rows[0].get("final_f32_artifact") if resident_rows else None),
        "attention_residual_bf16_artifact": (resident_rows[0].get("attention_residual_bf16_artifact") if resident_rows else None),
        "post_norm_bf16_artifact": (resident_rows[0].get("post_norm_bf16_artifact") if resident_rows else None),
        "payload": resident_payload or {},
    }
    attention_tail_gate = bool(
        attention_tail_layers and results and
        all(row.get("attention_tail_device_local", False) for row in results)
    ) if attention_tail_layers else False
    if args.full_moe_representative:
        scope = f"External layer{active_layer - 1}->layer{active_layer} hidden boundary -> layer{active_layer} full_moe global page-state attention -> resident top-8 MoE; bounded T=1"
        limitation = f"This is a bounded layer{active_layer} full_moe representative fed by the explicit predecessor boundary fixture, using one current global KV page and eight resident experts. It does not establish the ordered 70-layer graph, full global history, long-context replay, performance, or capability equivalence."
    elif attention_tail_layers:
        scope = "Layer0 final hidden -> Layer1 bounded resident MoE commit -> contiguous SWA attention tail layers " + ",".join(str(layer) for layer in attention_tail_layers) + "; T=1"
        limitation = "This closes only the requested contiguous SWA attention tail after the bounded Layer1 resident commit. MoE execution, unbound layers, long-context replay, performance, and capability equivalence remain open."
    elif args.continuous_layer1:
        scope = "Layer0 final hidden -> continuous same-process Layer1 T=1 jobs -> GPU page requests -> incremental PAGE_COMMIT -> device-local resident top-8 MoE; bounded token sequence"
        limitation = "This is a bounded continuous Layer1 page protocol gate: one Vulkan process and persistent KV ring across the supplied token sequence, with an eight-slot resident window. It does not establish full 384-expert residency, 70-layer execution, long-context replay, performance, or capability equivalence."
    elif args.resident_top8:
        scope = "Layer0 final hidden -> semantic Layer1 attention tail -> bounded eight resident expert pages with incremental PAGE_COMMIT; T=1 gate"
        limitation = ("This is a bounded eight-slot resident bank gate with incremental page commits. It does not implement a complete 384-expert residency policy, complete Layer1 MoE residual, 70-layer execution, long-context replay, or a capability claim."
                      )
    elif args.semantic_layer1:
        scope = ("Layer0 final hidden -> Layer1 input RMSNorm -> QKV -> RoPE/KV append -> SWA attention -> o_proj -> residual -> postnorm -> one selected expert page; T=1; selected expert semantic Layer1"
                 if args.selected_expert is not None else
                 "Layer0 final hidden -> Layer1 input RMSNorm -> QKV -> RoPE/KV append -> SWA attention -> o_proj -> residual -> postnorm; T=1; semantic Layer1")
        limitation = ("Semantic Layer1 tail plus one selected expert page is dispatched with real parameters; this is one expert contribution only, not the remaining seven experts or complete Layer1 MoE, and does not establish 70-layer capability or long-context replay."
                      if args.selected_expert is not None else
                      "Semantic Layer1 attention plus o_proj/residual/postnorm tail is structurally dispatched with real Layer1 parameters and calibration SWA payloads; numeric holdout is not implemented and Layer1 MoE is still excluded.")
    else:
        scope = "Layer0 final hidden -> router sync consumer; bounded device-local probe"
        limitation = "This proves a bounded Layer0 -> router synchronization edge. It does not execute Layer1 input RMSNorm, QKV, self-attention, post_attention_layernorm, or MoE; it does not establish 70-layer capability or 262k replay."
    report = {
        "schema": ("mimo-v2.6-device-local-cross-dispatch-sync-probe/v4-resident-top8" if args.resident_top8 else
                    "mimo-v2.6-device-local-cross-dispatch-sync-probe/v3" if args.semantic_layer1 else
                    "mimo-v2.6-device-local-cross-dispatch-sync-probe/v2"),
        "scope": scope,
        "runtime_ready": False,
        "capability_claim": "not_claimed",
        "source_model": str(args.source.resolve()),
        "source_overwrite": False,
        "teacher_model_modified": False,
        "static_preflight": static_preflight,
        "layer_dispatch_plan": {
            "source": "mimo-layer-table.json + mimo-layer-payload-manifest.json",
            "layers": [
                {
                    "layer": row.layer,
                    "executor_variant": row.executor_variant,
                    "attention_kind": row.attention_kind,
                    "mlp_kind": row.mlp_kind,
                    "hidden_input_slot": row.hidden_input_slot,
                    "hidden_output_slot": row.hidden_output_slot,
                    "kv_state_slot": row.kv_state_slot,
                    "page_layer": row.page_layer,
                    "rope_theta": row.rope_theta,
                    "window": row.window,
                    "sink_bias": row.sink_bias,
                }
                for row in layer_dispatch_plan
            ],
            "count": len(layer_dispatch_plan),
            "runtime_bound": False,
            "runtime_ready": False,
        },
        "attention_tail": {
            "requested_layers": attention_tail_layers,
            "bound_layers": attention_tail_layers,
            "entry": "--layer-attention-tail <layer> <8 payload paths>",
            "layer_table_source": str(LAYER_TABLE),
        },
        "resident_top8": resident_summary,
        "full_moe_representative": {
            "enabled": bool(args.full_moe_representative),
            "layer": active_layer if args.full_moe_representative else None,
            "input_boundary": (artifact(args.full_moe_input.resolve()) if args.full_moe_representative else None),
            "input_boundary_tensor": f"layer_{active_layer} float32 [1,6144] converted once to BF16" if args.full_moe_representative else None,
            "attention_backend": "global_page_state_online_softmax" if args.full_moe_representative else None,
            "uses_swa_ring": False if args.full_moe_representative else None,
            "global_page_state_device_local": bool(args.full_moe_representative and results and all(row.get("full_moe_representative", False) and row.get("result_header", {}).get("full_moe_global_page_state_device_local") == "1" for row in results)),
            "top8_moe_device_local": bool(args.full_moe_representative and resident_summary["device_local"]),
            "scope": "bounded T=1 representative full_moe" if args.full_moe_representative else None,
            "runtime_ready": False,
        },
        "artifacts": {
            "executor_source": artifact(args.prototype.resolve() / "vulkan_device_local_cross_dispatch_sync_probe.cpp"),
            "executor_binary": artifact(args.executable.resolve()),
            "router_shader_source": artifact(args.prototype.resolve() / "mimo_router_gemm_tiled.comp"),
            "router_shader_binary": artifact(args.prototype.resolve() / "mimo_router_gemm_tiled.spv"),
            "layer_payload_manifest": artifact(PAYLOAD_MANIFEST),
            "page_lookup_gemm_shader_source": artifact(args.prototype.resolve() / "mxfp4_gemm_page_lookup.comp"),
            "page_lookup_gemm_shader_binary": artifact(args.prototype.resolve() / "mxfp4_gemm_page_lookup.spv"),
            "continuous_page_manager_shader_source": artifact(args.prototype.resolve() / "mimo_continuous_page_manager.comp"),
            "continuous_page_manager_shader_binary": artifact(args.prototype.resolve() / "mimo_continuous_page_manager.spv"),
            "probe_script": artifact(HERE),
        },
        "transport": {
            "same_vk_device": True,
            # The bounded Layer2/Layer3 tail reuses one primary command-buffer
            # handle but closes, submits, waits, and resets it between layers
            # so one shared host staging workspace cannot be overwritten before
            # its copy executes.  It is therefore not one recording for the
            # whole tail.
            "same_primary_command_buffer": not attention_tail_layers,
            "primary_command_buffer_handle_reused": True,
            "ordered_same_queue_submissions": bool(attention_tail_layers),
            "hidden_buffer": (f"layer{active_layer - 1}_output_hidden_bf16 (device-local BF16 [T,6144])" if args.full_moe_representative else f"{CANONICAL_HIDDEN_BUFFER} (device-local FP32 [T,6144])"),
            "result_output_buffer": (f"layer{active_layer}_full_moe_output_f32 (device-local FP32 [T,6144])" if args.full_moe_representative else CANONICAL_HIDDEN_BUFFER),
            "router_shader": "mimo_router_gemm_tiled.spv",
            "gate": CANONICAL_GATE,
             "proves": (f"The explicit layer{active_layer - 1}->layer{active_layer} BF16 boundary reaches layer{active_layer} full_moe global page-state attention and resident top-8 MoE through one device-local command buffer without a host activation roundtrip" if args.full_moe_representative else
                       "Layer1 resident output reaches the requested contiguous SWA attention tail through device-local scratch and ordered same-queue submissions that reuse one primary command-buffer handle, without a host activation roundtrip" if attention_tail_layers else
                       "Layer0 final hidden reaches a continuous same-process Layer1 T=1 sequence with GPU page requests, incremental commits, and fixed eight-page resident dispatch without a host activation roundtrip" if args.continuous_layer1 else
                       "Layer0 final hidden reaches semantic Layer1 tail and a fixed eight-page resident bank dispatch without a host activation roundtrip" if args.resident_top8 else
                       "Layer0 final hidden reaches the router sync consumer and Layer1 input RMSNorm/QKV/append/SWA/o_proj/residual/postnorm dispatch without a host activation roundtrip" if args.semantic_layer1 else
                       "Layer0 final hidden reaches the router sync consumer through a compute barrier without a host activation roundtrip"),
             "sync_primitive": ("compute_buffer_memory_barrier + ordered_same_queue_submission"
                                if attention_tail_layers else "compute_buffer_memory_barrier"),
            "timeline_semaphore_enabled": False,
            "model_boundary_correct": False,
             "skipped_between": ([f"layers0-{active_layer - 1} are supplied by the external boundary fixture", f"layer{active_layer} output to later layers"] if args.full_moe_representative else
                                ["layer1.moe"] if args.semantic_layer1 else
                                ["layer1.input_layernorm", "layer1.self_attn", "layer1.post_attention_layernorm", "layer1.moe"]),
            "intermediate_host_activation_copy": False,
             "diagnostic_readback": ("after each requested attention-tail post_norm for diagnostics"
                                      if attention_tail_layers else "after router dispatch only"),
            "fixed_resident_ids": resident_summary["fixed_resident_ids"],
            "page_lookup_general": False,
            "page_table_lookup": resident_summary["page_table_lookup"],
            "page_table_lookup_contract": "route_id -> page_table[384] -> resident_slot in gate/up/down GEMM",
            "attention_tail_device_local": attention_tail_gate,
            "attention_tail_layers": attention_tail_layers,
        },
        "results": results,
        "gates": {
            "all_T1_T4_finite": bool(all(row["finite_gate"] for row in results)),
            "numeric_holdout": False if args.semantic_layer1 else bool(all(row["numeric_holdout"] for row in results)),
            "all_T1_T4_validation_clean": bool(all(row["validation_error_free"] for row in results)),
            "all_T1_T4_layer0_hidden_regression": (None if args.continuous_layer1 else bool(all(row["hidden_metric"].get("bitwise_equal", False) for row in results))),
            # Non-semantic runs retain the Layer0 hidden -> router-logit CPU
            # holdout.  Semantic runs use the Layer1 post-norm top-k oracle
            # (ids, weights, normalized sum, and finite checks) above.
            "all_T1_T4_router_cpu_holdout": (None if args.continuous_layer1 else bool(all(
                row["router_cpu_holdout"] for row in results
            ))),
            "all_T1_T4_device_local_cross_dispatch_sync": bool(all(row["device_local_cross_dispatch_sync_gate"] for row in results)),
            "full_moe_representative": bool(
                args.full_moe_representative and results and
                all(row.get("full_moe_representative", False) and row.get("full_moe_layer") == active_layer for row in results)
            ) if args.full_moe_representative else None,
            "selected_expert_device_local": (bool(all(row.get("selected_expert_device_local_gate", False) for row in results)) if args.selected_expert is not None else False),
            "fixed_resident_ids": resident_summary["fixed_resident_ids"],
            "page_lookup_general": False,
            "page_table_lookup": resident_summary["page_table_lookup"],
            "top8_all_hit": resident_summary["top8_all_hit"],
            "per_slot": resident_summary["per_slot"],
            "combined_finite": resident_summary["combined_finite"],
            "device_local": resident_summary["device_local"],
            "validation_error": resident_summary["validation_error"],
            "resident_top8": resident_summary["gate"],
            "attention_tail_device_local": attention_tail_gate,
            "attention_tail_layers": attention_tail_layers,
            "continuous_layer1_page_manager": (bool(all(row.get("continuous_layer1_page_manager_gate", False) for row in results)) if args.continuous_layer1 else None),
            "model_boundary_correct": False,
            "continuous_device_activation_abi": False,
            "full_70_layer_gpu_graph": False,
            "runtime_ready": False,
        },
        "naming_contract": {
            "logical_id": "report.device_local_cross_dispatch_sync",
            "path": str(NAMING_CONTRACT),
            "sha256": sha256_path(NAMING_CONTRACT),
            "canonical_hidden_buffer": CANONICAL_HIDDEN_BUFFER,
            "canonical_gate": CANONICAL_GATE,
            "layer_table_path": str(LAYER_TABLE),
            "layer_table_sha256": layer_table_sha256,
            "layer_payload_manifest_path": str(PAYLOAD_MANIFEST),
            "layer_payload_manifest_sha256": sha256_path(PAYLOAD_MANIFEST),
            "provenance": "implementation_source_read + static_review",
        },
        "limitation": limitation,
        "continuous_layer1": ({
            "enabled": True,
            "jobs": results[0].get("continuous_layer1_rows", []) if results else [],
            "page_manager": results[0].get("page_manager", {}) if results else {},
            "runtime_ready": False,
        } if args.continuous_layer1 else {"enabled": False}),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    naming_audit = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "audit_mimo_artifact_naming.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if naming_audit.returncode != 0:
        print(
            json.dumps(
                {
                    "output": str(output),
                    "error": "strict canonical report audit failed after report write",
                    "audit_stdout": naming_audit.stdout,
                    "audit_stderr": naming_audit.stderr,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps({"output": str(output), "gates": report["gates"]}, ensure_ascii=False))
    if args.continuous_layer1:
        return 0 if report["gates"]["continuous_layer1_page_manager"] else 1
    if args.resident_top8:
        return 0 if report["gates"]["all_T1_T4_device_local_cross_dispatch_sync"] and report["gates"]["resident_top8"] and (not args.full_moe_representative or report["full_moe_representative"]["global_page_state_device_local"]) and (not attention_tail_layers or report["gates"]["attention_tail_device_local"]) else 1
    return 0 if report["gates"]["all_T1_T4_device_local_cross_dispatch_sync"] and (args.selected_expert is None or report["gates"]["selected_expert_device_local"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
