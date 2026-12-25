"""Formal structural-absorption recalibration for the single Foundation lineage."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from copy import deepcopy
from pathlib import Path


GATE_CANDIDATES = (0.0, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.5)
RECOVERY_GATE_BLOCKS = 16384
RECOVERY_COURSE_START_LR = 1.0e-6
RECOVERY_GATE_CONTROL = {
    "mode": "heldout_probe",
    "step": 0.125,
    "healthy_windows": 2,
}
RECOVERY_REBIRTH_GATE = 1./32
RECOVERY_REBIRTH_SEED = 20261020
RECOVERY_LANGUAGE_RATIO = 1
FULL_EXPOSURE_TICKS = [1, 2, 4, 8, 16]
FULL_EXPOSURE_DEPTH_WEIGHTS = [1, 1, 2, 4, 8]
FULL_EXPOSURE_VALIDATION_DEPTHS = [0, 1, 2, 4, 8, 16]
FULL_EXPOSURE_LR_DEPTH_WEIGHTS = {
    "language": 0.35,
    "1": 0.05,
    "2": 0.05,
    "4": 0.10,
    "8": 0.15,
    "16": 0.30,
}
FIXED_DOMAIN_WEIGHTS = {
    "chinese": 0.25,
    "english": 0.25,
    "math": 0.25,
    "code": 0.25,
}
MUTABLE_PLAN_FIELDS = {
    "identity",
    "course_receipt",
    "status",
    "runtime_lr",
    "last_result",
    "last_retirement",
    "last_expansion",
    "last_recalibration",
    "last_rebirth",
    "last_dynamics_repair",
    "last_full_exposure",
}


def _identity(value) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _plan_identity(plan: dict) -> str:
    return _identity({key: value for key, value in plan.items() if key not in MUTABLE_PLAN_FIELDS})


def full_exposure_handoff(plan: dict, *, work: Path) -> dict:
    """Atomically continue the lineage with Cognitive fully exposed and deeper recurrence.

    The inherited weights, optimizer moments, RNG and data cursor are retained.  Only
    the cognitive exposure becomes 1.0 and the successor training/validation depth
    contract changes.  Its frozen baseline is therefore measured at full exposure,
    so the old low-gate admission guard cannot undo the deliberate transition.
    """
    from .checkpoint import build_ckpt, save_ckpt
    from .dynamics_repair import finish_repair_transaction
    from .pretraining import corpus_assets, evaluate, load_runtime, plan_identity, read, write
    from .pretraining_policy import handoff_base_learning_rate

    recovered = finish_repair_transaction(
        work,
        plan["checkpoint"],
        journal_name="full_exposure_transaction.json",
        event_key="full_exposure_recovery",
        action="full_exposure",
    )
    if recovered is not None:
        return recovered

    corpus, arrays = corpus_assets(plan)
    domains = corpus["val_blocks_interleaved_across"]
    model, optimizer, rng, device, checkpoint = load_runtime(plan["checkpoint"], plan)
    extra = deepcopy(checkpoint.get("extra") or {})
    progress = deepcopy(extra.get("clean_pretraining") or {})
    if (progress.get("plan_identity") != plan_identity(plan)
            or progress.get("corpus_id") != corpus["corpus_id"]):
        raise ValueError("current checkpoint does not belong to the full-exposure predecessor")
    if progress.get("status") not in {
        "bounded_pause", "user_pause", "resource_pause", "capability_guard_pause",
        "structural_gate_guard_pause", "dynamics_repair_guard_pause",
    }:
        raise ValueError("full exposure requires a durable paused checkpoint")
    if int(model.config.cognitive_expansion_blocks) <= 0:
        raise ValueError("full exposure requires the cognitive expansion")
    if (abs(float(model.config.mismatch_full_weight) - 1.0) > 1e-12
            or abs(float(model.config.address_repair_gate) - 1.0) > 1e-12):
        raise ValueError("full exposure requires completed dynamics repair")
    repair_state = progress.get("dynamics_repair_state") or {}
    if repair_state.get("training_probe"):
        raise ValueError("full exposure cannot inherit an active dynamics probe")
    gate_state = progress.get("cognitive_gate_control_state") or {}
    if gate_state.get("training_probe"):
        raise ValueError("full exposure cannot inherit an active cognitive probe")
    adaptive_state = progress.get("adaptive_lr") or {}
    if adaptive_state.get("probe") or adaptive_state.get("rollback_pending"):
        raise ValueError("full exposure cannot inherit an active LR probe")

    origin_gate = float(model.config.cognitive_growth_gate)
    if not 0.0 <= origin_gate < 1.0:
        raise ValueError("full exposure handoff requires a not-yet-full predecessor gate")
    base_lr = handoff_base_learning_rate(progress, optimizer.param_groups[0]["lr"])
    global_step = int(checkpoint["global_step"])
    seen_tokens = int(checkpoint["seen_tokens"])
    epoch = int(checkpoint["epoch"])
    shard = int(checkpoint["shard"])
    block_offset = int(checkpoint["block_offset"])

    event = {
        "schema": "brain3-full-exposure-recovery/v1",
        "at_unix": int(time.time()),
        "predecessor_plan_identity": plan_identity(plan),
        "corpus_id": corpus["corpus_id"],
        "global_step": global_step,
        "cursor": int(progress["cursor"]),
        "origin_gate": origin_gate,
        "target_gate": 1.0,
        "reasoning_adaptive_ticks": list(FULL_EXPOSURE_TICKS),
        "reasoning_depth_weights": list(FULL_EXPOSURE_DEPTH_WEIGHTS),
        "weights_optimizer_rng_cursor_unchanged": True,
    }
    event["identity"] = _identity(event)
    extra.setdefault("full_exposure_recovery", []).append(event)
    extra.setdefault("foundation_courses", []).append({
        "course_number": int(plan.get("course_number", 1)),
        "plan_identity": plan_identity(plan),
        "corpus_id": corpus["corpus_id"],
        "global_step": global_step,
        "cursor": int(progress["cursor"]),
        "status": "full_exposure_handoff",
    })

    successor = {key: deepcopy(value) for key, value in plan.items() if key not in MUTABLE_PLAN_FIELDS}
    for key in (
        "dynamics_repair_control", "dynamics_repair_event_identity",
        "dynamics_repair_resume_identity", "dynamics_repair_state_start", "domain_curriculum",
    ):
        successor.pop(key, None)
    successor.update(
        course_number=int(plan.get("course_number", 1)) + 1,
        course_mode="capability_recovery",
        recovery_competencies=["full_cognitive_exposure", "recurrent_depth_8", "recurrent_depth_16"],
        predecessor_plan_identity=plan_identity(plan),
        predecessor_corpus_id=corpus["corpus_id"],
        seed=int(plan["seed"]) + 1,
        language_ratio=1,
        course_start_lr=base_lr,
        cognitive_gate_start=origin_gate,
        cognitive_gate_control={"mode": "full_exposure"},
        recovery_event_identity=event["identity"],
        reasoning_adaptive_ticks=list(FULL_EXPOSURE_TICKS),
        reasoning_depth_weights=list(FULL_EXPOSURE_DEPTH_WEIGHTS),
        validation_reasoning_depths=list(FULL_EXPOSURE_VALIDATION_DEPTHS),
        lr_depth_weights=dict(FULL_EXPOSURE_LR_DEPTH_WEIGHTS),
        # Full exposure changes structural exposure and recurrent depth only.
        # Preserve the predecessor's actual domain schedule so the recovery
        # evidence does not confound a second curriculum transition.
        domain_sampling_weights=deepcopy(
            plan.get("domain_sampling_weights", FIXED_DOMAIN_WEIGHTS)
        ),
        lr_domain_weighting=plan.get("lr_domain_weighting", "current_training_sampling"),
    )
    successor["identity"] = _plan_identity(successor)

    model.set_cognitive_growth_gate(1.0)
    validation_identity = (
        corpus["val_sha256"] + ":" + str(successor["validation_blocks"]) + ":"
        + str(successor["validation_tokens"]) + ":d"
        + ",".join(str(item) for item in successor["validation_reasoning_depths"])
        + ":a" + str(successor["validation_reasoning_anchors"])
    )
    confirmation_identity = (
        corpus["confirmation_sha256"] + ":all:" + str(successor["validation_tokens"]) + ":d"
        + ",".join(str(item) for item in successor["validation_reasoning_depths"])
        + ":a" + str(successor["validation_reasoning_anchors"])
    )
    development = evaluate(
        model, arrays["dev"], device, successor, validation_identity, domains,
        successor["validation_blocks"],
    )
    confirmation = evaluate(
        model, arrays["confirm"], device, successor, confirmation_identity, domains,
    )

    progress.update(
        plan_identity=successor["identity"],
        baseline_development=development,
        baseline_confirmation=confirmation,
        last_validation=development,
        selected_lr=float(successor["selected_lr"]),
        status="bounded_pause",
        bad_windows=0,
        adaptive_lr=None,
        clocks={"training": 0.0, "validation": 0.0, "persistence": 0.0},
        last_probe={"training_seconds": 0.0, "language_ce": development["language_ce"]},
        cognitive_gate_control_state=None,
        dynamics_repair_state=None,
        full_exposure_event_identity=event["identity"],
    )
    progress.pop("lr_transition", None)
    extra["clean_pretraining"] = progress
    extra.pop("pretraining_confirmation", None)

    previous_receipt = read(work / "course_receipt.json")
    next_receipt = deepcopy(previous_receipt)
    next_receipt.update(
        course_number=successor["course_number"],
        plan_identity=successor["identity"],
        predecessor_plan_identity=plan_identity(plan),
        predecessor_corpus_id=corpus["corpus_id"],
        inherited_global_step=global_step,
        inherited_seen_tokens=seen_tokens,
        inherited_effective_lr=base_lr,
        course_start_lr=base_lr,
        nominal_lr=float(successor["selected_lr"]),
        preserved_data_cursor=int(progress["cursor"]),
        full_exposure_recovery=event,
    )
    successor.update(
        status="ready",
        runtime_lr=float(successor["selected_lr"]),
        last_full_exposure=event,
    )
    birth = {
        "schema": "brain3-foundation-course-birth/v2",
        "course_number": successor["course_number"],
        "plan_identity": successor["identity"],
        "corpus_id": corpus["corpus_id"],
        "development": development,
        "confirmation": confirmation,
    }
    result = {
        "predecessor_course_number": int(plan.get("course_number", 1)),
        "course_number": successor["course_number"],
        "plan_identity": successor["identity"],
        "global_step": global_step,
        "cursor": int(progress["cursor"]),
        "origin_gate": origin_gate,
        "cognitive_growth_gate": 1.0,
        "reasoning_adaptive_ticks": list(FULL_EXPOSURE_TICKS),
        "reasoning_depth_weights": list(FULL_EXPOSURE_DEPTH_WEIGHTS),
        "event_identity": event["identity"],
        "weights_optimizer_rng_cursor_unchanged": True,
    }
    write(work / "full_exposure_transaction.json", {
        "status": "prepared",
        "event_identity": event["identity"],
        "plan": successor,
        "receipt": next_receipt,
        "birth": birth,
        "result": result,
    })
    del checkpoint
    gc.collect()
    state = build_ckpt(
        model, optimizer, config=model.config, global_step=global_step,
        seen_tokens=seen_tokens, epoch=epoch, shard=shard, block_offset=block_offset,
        tokenizer_path=plan["tokenizer"], data_rng=rng, extra=extra, copy_tensors=False,
    )
    save_ckpt(state, plan["checkpoint"], stream_tensors=True)
    del state, model, optimizer, rng
    gc.collect()
    return finish_repair_transaction(
        work,
        plan["checkpoint"],
        journal_name="full_exposure_transaction.json",
        event_key="full_exposure_recovery",
        action="full_exposure",
    )


def select_recovery_gate(
    scan: list[dict], *, min_gain_ce: float, max_gate: float = 1.0
) -> float:
    """Largest tested gate whose recurrent state remains materially useful."""
    eligible = []
    for item in scan:
        gain = float(item["anchor_ce_gain"]["4"])
        hard_best = int(item["difficulty_best_depth"]["hard"])
        gate = float(item["gate"])
        if (
            gate <= float(max_gate) + 1e-12
            and math.isfinite(gain)
            and gain >= float(min_gain_ce)
            and hard_best >= 2
        ):
            eligible.append(gate)
    if not eligible:
        raise RuntimeError("no tested cognitive gate preserves useful four-tick recurrence")
    return max(eligible)


def rebirth_cognitive_expansion(
    model, optimizer, *, seed: int = RECOVERY_REBIRTH_SEED
) -> dict:
    """Reinitialize only the added residual capacity at exact zero output."""
    import torch

    blocks = list(model.cognitive_expansion)
    if not blocks:
        raise ValueError("cognitive rebirth requires expansion blocks")
    if abs(float(model.config.cognitive_growth_gate)) > 1e-12:
        raise ValueError("cognitive rebirth requires a zero safe gate")
    device = blocks[0].up.weight.device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    reset_names = []
    cleared = 0
    with torch.no_grad():
        for index, block in enumerate(blocks):
            torch.nn.init.xavier_uniform_(block.up.weight, generator=generator)
            block.up.bias.zero_()
            block.down.weight.zero_()
            block.down.bias.zero_()
            for suffix, parameter in (
                ("up.weight", block.up.weight),
                ("up.bias", block.up.bias),
                ("down.weight", block.down.weight),
                ("down.bias", block.down.bias),
            ):
                reset_names.append(f"cognitive_expansion.{index}.{suffix}")
                if parameter in optimizer.state:
                    optimizer.state.pop(parameter)
                    cleared += 1
    model.set_cognitive_growth_gate(RECOVERY_REBIRTH_GATE)
    return {
        "seed": int(seed),
        "start_gate": float(RECOVERY_REBIRTH_GATE),
        "reset_parameters": reset_names,
        "cleared_optimizer_states": int(cleared),
    }


def rebirth_zero_gate_recovery(plan: dict, *, work: Path) -> dict:
    """Close an unstarted zero-gate recovery and create a trainable successor.

    Every reborn ``down`` projection is exactly zero, so moving the exposure
    gate from 0 to one probe step is function-preserving while restoring a
    non-zero gradient path into the new capacity.
    """
    from .checkpoint import build_ckpt, save_ckpt
    from .pretraining import corpus_assets, load_runtime, plan_identity, sha, write

    if plan.get("course_mode") != "capability_recovery":
        raise ValueError("cognitive rebirth requires capability recovery")
    if abs(float(plan.get("cognitive_gate_start", -1.0))) > 1e-12:
        raise ValueError("cognitive rebirth is reserved for zero-gate recovery")
    if plan.get("status") != "ready":
        raise ValueError("cognitive rebirth requires an unstarted ready recovery")

    corpus, _ = corpus_assets(plan)
    model, optimizer, rng, _, checkpoint = load_runtime(plan["checkpoint"], plan)
    extra = dict(checkpoint.get("extra") or {})
    progress = dict(extra.get("clean_pretraining") or {})
    if progress.get("status") != "structural_recovery_handoff":
        raise ValueError("cognitive rebirth requires the predecessor recovery handoff")
    if progress.get("plan_identity") != plan.get("predecessor_plan_identity"):
        raise ValueError("zero-gate recovery has already started")
    if progress.get("corpus_id") != plan.get("predecessor_corpus_id"):
        raise ValueError("zero-gate recovery corpus lineage changed")
    if progress.get("structural_recovery_event_identity") != plan.get("recovery_event_identity"):
        raise ValueError("zero-gate recovery event identity changed")
    if abs(float(model.config.cognitive_growth_gate)) > 1e-12:
        raise ValueError("checkpoint is no longer at the zero safe gate")

    zero_gate_plan_identity = plan_identity(plan)
    reset = rebirth_cognitive_expansion(model, optimizer)
    event = {
        "schema": "brain3-cognitive-expansion-rebirth/v1",
        "at_unix": int(time.time()),
        "zero_gate_plan_identity": zero_gate_plan_identity,
        "source_predecessor_plan_identity": progress["plan_identity"],
        "corpus_id": corpus["corpus_id"],
        "global_step": int(checkpoint["global_step"]),
        "cursor": int(progress["cursor"]),
        "language_blocks": int(progress["language_blocks"]),
        "source_recovery_event_identity": plan["recovery_event_identity"],
        "rebirth_seed": reset["seed"],
        "start_gate": reset["start_gate"],
        "reset_parameters": reset["reset_parameters"],
        "cleared_optimizer_states": reset["cleared_optimizer_states"],
        "function_preservation": "exact_zero_down_projection",
        "base_weights_optimizer_data_rng_unchanged": True,
        "cognitive_expansion_optimizer_reborn": True,
    }
    event["identity"] = _identity(event)
    history = list(extra.get("cognitive_rebirth") or ())
    history.append(event)
    extra["cognitive_rebirth"] = history
    progress["plan_identity"] = zero_gate_plan_identity
    progress["corpus_id"] = corpus["corpus_id"]
    progress["status"] = "structural_recovery_handoff"
    progress["cursor"] = 0
    progress["language_blocks"] = 0
    progress["selected_lr"] = float(plan["selected_lr"])
    progress["structural_recovery_event_identity"] = event["identity"]
    progress["structural_rebirth_event_identity"] = event["identity"]
    progress.pop("last_validation", None)
    extra["clean_pretraining"] = progress

    global_step = int(checkpoint["global_step"])
    seen_tokens = int(checkpoint["seen_tokens"])
    epoch = int(checkpoint["epoch"])
    shard = int(checkpoint["shard"])
    block_offset = int(checkpoint["block_offset"])
    del checkpoint
    gc.collect()
    state = build_ckpt(
        model,
        optimizer,
        config=model.config,
        global_step=global_step,
        seen_tokens=seen_tokens,
        epoch=epoch,
        shard=shard,
        block_offset=block_offset,
        tokenizer_path=plan["tokenizer"],
        data_rng=rng,
        extra=extra,
        copy_tensors=False,
    )
    save_ckpt(state, plan["checkpoint"], stream_tensors=True)

    receipt_path = work / "course_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    successor = deepcopy(plan)
    for key in MUTABLE_PLAN_FIELDS:
        successor.pop(key, None)
    successor.update(
        course_number=int(plan["course_number"]) + 1,
        predecessor_plan_identity=zero_gate_plan_identity,
        predecessor_corpus_id=corpus["corpus_id"],
        seed=int(plan["seed"]) + 1,
        language_ratio=RECOVERY_LANGUAGE_RATIO,
        cognitive_gate_start=float(RECOVERY_REBIRTH_GATE),
        cognitive_gate_control=deepcopy(RECOVERY_GATE_CONTROL),
        recovery_event_identity=event["identity"],
    )
    successor["identity"] = _plan_identity(successor)
    receipt.update(
        course_number=successor["course_number"],
        plan_identity=successor["identity"],
        predecessor_plan_identity=zero_gate_plan_identity,
        predecessor_corpus_id=corpus["corpus_id"],
        inherited_global_step=global_step,
        inherited_seen_tokens=seen_tokens,
        cognitive_rebirth={
            "event_identity": event["identity"],
            "zero_gate_plan_identity": zero_gate_plan_identity,
            "start_gate": float(RECOVERY_REBIRTH_GATE),
            "language_ratio": RECOVERY_LANGUAGE_RATIO,
                    "rebirth_seed": reset["seed"],
            "cleared_optimizer_states": reset["cleared_optimizer_states"],
        },
        structural_recovery={
            "event_identity": event["identity"],
            "start_gate": float(RECOVERY_REBIRTH_GATE),
            "gate_blocks": RECOVERY_GATE_BLOCKS,
            "gate_control": deepcopy(RECOVERY_GATE_CONTROL),
            "course_start_lr": RECOVERY_COURSE_START_LR,
            "domain_sampling_weights": dict(FIXED_DOMAIN_WEIGHTS),
        },
    )
    write(receipt_path, receipt)
    successor["course_receipt"] = sha(receipt_path)
    successor.update(
        status="ready",
        runtime_lr=float(successor["selected_lr"]),
        last_rebirth=event,
    )
    write(work / "plan.json", successor)
    result = {
        "predecessor_course_number": int(plan["course_number"]),
        "course_number": int(successor["course_number"]),
        "plan_identity": successor["identity"],
        "course_receipt": successor["course_receipt"],
        "zero_gate_plan_identity": zero_gate_plan_identity,
        "rebirth_event_identity": event["identity"],
        "start_gate": float(RECOVERY_REBIRTH_GATE),
        "language_ratio": RECOVERY_LANGUAGE_RATIO,
        "global_step": global_step,
        "cursor": int(progress["cursor"]),
        "weights_reset_scope": "cognitive_expansion_only",
        "cleared_optimizer_states": reset["cleared_optimizer_states"],
    }
    write(work / "readiness.json", {"action": "rebirth", "status": "ready", "result": result})
    return result


def recalibrate_and_handoff(plan: dict, *, work: Path) -> dict:
    """Measure the current F, lower only its exposure gate, and create one recovery course.

    Model tensors, Adam moments, RNG, global counters and data position remain on the
    same lineage.  The predecessor course is never rewritten: it is closed with an
    explicit structural-recovery handoff and a fresh immutable successor contract.
    """
    from .checkpoint import build_ckpt, save_ckpt
    from .pretraining import corpus_assets, evaluate, load_runtime, plan_identity, sha, write

    corpus, arrays = corpus_assets(plan)
    domains = corpus["val_blocks_interleaved_across"]
    model, optimizer, rng, device, checkpoint = load_runtime(plan["checkpoint"], plan)
    extra = dict(checkpoint.get("extra") or {})
    progress = dict(extra.get("clean_pretraining") or {})
    if progress.get("plan_identity") != plan_identity(plan) or progress.get("corpus_id") != corpus["corpus_id"]:
        raise ValueError("current checkpoint does not belong to the course being recalibrated")
    if progress.get("status") not in {
        "bounded_pause", "user_pause", "resource_pause", "capability_guard_pause",
        "structural_gate_guard_pause",
    }:
        raise ValueError("structural recalibration requires a durable paused checkpoint")
    if int(model.config.cognitive_expansion_blocks) <= 0:
        raise ValueError("structural recalibration requires the cognitive expansion")
    previous_gate = float(model.config.cognitive_growth_gate)
    if previous_gate < 0.5 and not (
        plan.get("course_mode") == "capability_recovery"
        and progress.get("status") == "structural_gate_guard_pause"
    ):
        raise ValueError(
            "low-gate structural recalibration is only valid after a recovery gate guard pause"
        )

    validation_identity = (
        corpus["val_sha256"]
        + ":"
        + str(plan["validation_blocks"])
        + ":"
        + str(plan["validation_tokens"])
        + ":d"
        + ",".join(str(item) for item in plan["validation_reasoning_depths"])
        + ":a"
        + str(plan["validation_reasoning_anchors"])
    )
    scan = []
    for gate in GATE_CANDIDATES:
        model.set_cognitive_growth_gate(gate)
        value = evaluate(
            model,
            arrays["dev"],
            device,
            plan,
            validation_identity + ":structural-gate=" + format(gate, ".6g"),
            domains,
            plan["validation_blocks"],
        )
        scan.append({
            "gate": gate,
            "language_ce": value["language_ce"],
            "anchor_mean_ce": value["anchor_mean_ce"],
            "anchor_ce_gain": value["anchor_ce_gain"],
            "difficulty_best_depth": {
                name: result["best_depth"]
                for name, result in value["difficulty_depth_curve"].items()
            },
            "causal_acceptance": value["causal_rejection"]["acceptance_rate"],
        })
    selected_gate = select_recovery_gate(
        scan,
        min_gain_ce=float(plan["reasoning_rejection_min_gain_ce"]),
        max_gate=previous_gate,
    )
    model.set_cognitive_growth_gate(selected_gate)

    event = {
        "schema": "brain3-structural-absorption-recalibration/v1",
        "at_unix": int(time.time()),
        "predecessor_plan_identity": plan_identity(plan),
        "corpus_id": corpus["corpus_id"],
        "global_step": int(checkpoint["global_step"]),
        "cursor": int(progress["cursor"]),
        "language_blocks": int(progress["language_blocks"]),
        "previous_gate": previous_gate,
        "selected_gate": selected_gate,
        "selection_rule": (
            "largest tested gate with depth4 CE gain >= causal-rejection minimum gain "
            "and hard heldout best depth >= 2"
        ),
        "minimum_gain_ce": float(plan["reasoning_rejection_min_gain_ce"]),
        "scan": scan,
        "weights_optimizer_rng_unchanged": True,
    }
    event["identity"] = _identity(event)
    history = list(extra.get("structural_recovery") or ())
    history.append(event)
    extra["structural_recovery"] = history
    progress["status"] = "structural_recovery_handoff"
    progress["structural_recovery_event_identity"] = event["identity"]
    extra["clean_pretraining"] = progress

    global_step = int(checkpoint["global_step"])
    seen_tokens = int(checkpoint["seen_tokens"])
    epoch = int(checkpoint["epoch"])
    shard = int(checkpoint["shard"])
    block_offset = int(checkpoint["block_offset"])
    del checkpoint
    gc.collect()
    state = build_ckpt(
        model,
        optimizer,
        config=model.config,
        global_step=global_step,
        seen_tokens=seen_tokens,
        epoch=epoch,
        shard=shard,
        block_offset=block_offset,
        tokenizer_path=plan["tokenizer"],
        data_rng=rng,
        extra=extra,
        copy_tensors=False,
    )
    save_ckpt(state, plan["checkpoint"], stream_tensors=True)

    previous_receipt = json.loads((work / "course_receipt.json").read_text(encoding="utf-8"))
    next_plan = deepcopy(plan)
    for key in MUTABLE_PLAN_FIELDS:
        next_plan.pop(key, None)
    next_plan.update(
        course_number=int(plan.get("course_number", 1)) + 1,
        course_mode="capability_recovery",
        recovery_competencies=["recurrent_depth_4", "recurrent_depth_6", "recurrent_depth_8"],
        predecessor_plan_identity=plan_identity(plan),
        predecessor_corpus_id=corpus["corpus_id"],
        seed=int(plan["seed"]) + 1,
        language_ratio=RECOVERY_LANGUAGE_RATIO,
        selected_lr=float(plan["selected_lr"]),
        course_start_lr=RECOVERY_COURSE_START_LR,
        gate_blocks=RECOVERY_GATE_BLOCKS,
        cognitive_gate_start=selected_gate,
        cognitive_gate_control=deepcopy(RECOVERY_GATE_CONTROL),
        recovery_event_identity=event["identity"],
        domain_sampling_weights=dict(FIXED_DOMAIN_WEIGHTS),
        lr_domain_weighting="current_training_sampling",
    )
    next_plan.pop("domain_curriculum", None)
    next_plan["identity"] = _plan_identity(next_plan)

    previous_controller = progress.get("adaptive_lr") or {}
    inherited_effective_lr = float(plan["selected_lr"]) * float(
        previous_controller.get("current_factor", 1.0)
    )
    next_receipt = deepcopy(previous_receipt)
    next_receipt.update(
        course_number=next_plan["course_number"],
        plan_identity=next_plan["identity"],
        predecessor_plan_identity=plan_identity(plan),
        predecessor_corpus_id=corpus["corpus_id"],
        inherited_global_step=global_step,
        inherited_seen_tokens=seen_tokens,
        inherited_effective_lr=inherited_effective_lr,
        course_start_lr=RECOVERY_COURSE_START_LR,
        nominal_lr=float(next_plan["selected_lr"]),
        data_policy=(
            "Course15 natural corpus and frozen heldout unchanged; actual training sampling fixed "
            "to 25% Chinese/English/math/code; structural recovery starts from the calibrated gate"
        ),
        structural_recovery={
            "event_identity": event["identity"],
            "start_gate": selected_gate,
            "gate_blocks": RECOVERY_GATE_BLOCKS,
            "gate_control": deepcopy(RECOVERY_GATE_CONTROL),
            "course_start_lr": RECOVERY_COURSE_START_LR,
            "domain_sampling_weights": dict(FIXED_DOMAIN_WEIGHTS),
        },
    )
    receipt_path = work / "course_receipt.json"
    write(receipt_path, next_receipt)
    next_plan["course_receipt"] = sha(receipt_path)
    next_plan.update(status="ready", runtime_lr=float(next_plan["selected_lr"]), last_recalibration=event)
    write(work / "plan.json", next_plan)
    write(
        work / "readiness.json",
        {
            "action": "recalibrate",
            "status": "ready",
            "result": {
                "predecessor_course_number": int(plan.get("course_number", 1)),
                "course_number": next_plan["course_number"],
                "plan_identity": next_plan["identity"],
                "course_receipt": next_plan["course_receipt"],
                "selected_gate": selected_gate,
                "gate_blocks": RECOVERY_GATE_BLOCKS,
                "course_start_lr": RECOVERY_COURSE_START_LR,
                "domain_sampling_weights": dict(FIXED_DOMAIN_WEIGHTS),
                "event_identity": event["identity"],
                "global_step": global_step,
                "cursor": int(progress["cursor"]),
                "language_blocks": int(progress["language_blocks"]),
                "weights_optimizer_rng_unchanged": True,
            },
        },
    )
    result = json.loads((work / "readiness.json").read_text(encoding="utf-8"))["result"]
    del state, model, optimizer, rng
    gc.collect()
    return result
