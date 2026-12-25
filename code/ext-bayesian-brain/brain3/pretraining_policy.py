"""Pure Foundation training policy for the single current checkpoint."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SCHEMA = "brain3-clean-pretraining"
LR_CONTROL = "heldout_validation_only"
FOUNDATION_OBJECTIVE_SCHEMA = "brain3-foundation-objective"
REASONING_PROTECT_EARLY = 0.12
LR_OBJECTIVE_WEIGHTS = {"language": 0.8, "1": 0.15, "2": 0.05}
LR_DOMAIN_WEIGHTING = "current_training_sampling"
# Which question the opt-in depth instrument is measuring. "best" asks once per
# input which menu budget served it best, after the rollout: that is a per-input
# difficulty PRIOR. "incremental" asks once per executed tick whether that tick
# helped: that is a realised per-tick OUTCOME. Declared here, with the rest of
# the plan vocabulary, so both validators read one list.
#
# The two mode names keep the spelling they were born with even though the
# instrument around them was renamed from "depth classifier" to "depth prior",
# because the name was never the thing that misled anyone -- the word "policy"
# was, and no mode is one. Neither value is a continue/stop decision, and the
# unit each one counts in travels with its telemetry event
# (`PLAN_MODE_DECISION_UNIT`), so a reading of one cannot be quoted as the other.
DEPTH_TARGET_MODES = ("best", "incremental")
# The canonical plan key, and the one it was born under. Both resolve; setting
# both is refused. See `brain3.pretraining.depth_instrument_plan`.
DEPTH_PRIOR_PLAN_KEY = "depth_prior"
DEPTH_RETIRED_PLAN_KEY = "depth_classifier"
DEPTH_PLAN_FIELDS = frozenset({"enabled", "hidden", "lr", "telemetry_every", "mode"})


def depth_plan_spec(plan):
    """The depth-prior spec under whichever key this plan uses, plus that key.

    Returns `(None, None)` when the plan carries neither, so a course that does
    not enable the instrument costs nothing. Both keys resolving at once is an
    error rather than a precedence rule, because a plan carrying two spellings of
    one opt-in is a plan whose author has not decided what they are enabling.
    """
    has_prior = DEPTH_PRIOR_PLAN_KEY in plan
    has_retired = DEPTH_RETIRED_PLAN_KEY in plan
    if has_prior and has_retired:
        raise ValueError(
            f"plan sets both {DEPTH_PRIOR_PLAN_KEY!r} and the retired "
            f"{DEPTH_RETIRED_PLAN_KEY!r}; keep only {DEPTH_PRIOR_PLAN_KEY!r}")
    key = DEPTH_PRIOR_PLAN_KEY if has_prior else DEPTH_RETIRED_PLAN_KEY
    if not (has_prior or has_retired):
        return None, None
    return plan.get(key), key


def handoff_base_learning_rate(progress, optimizer_lr):
    """A domain-scaled last Adam LR is not the controller's accepted base LR."""
    controller = progress.get('adaptive_lr') or {}
    if controller:
        value = float(progress['selected_lr']) * float(controller['current_factor'])
    else:
        value = float(optimizer_lr)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('invalid inherited base learning rate')
    return value


def foundation_lr_stage(*, schedule_ready, full_window, repair_active,
                        cognitive_training_active):
    """Allow LR adaptation only when no structural transaction is in flight."""
    return (
        "foundation"
        if schedule_ready and full_window and not repair_active and not cognitive_training_active
        else "foundation_schedule"
    )


def _binding_identity(plan):
    """The resolved binding configuration, or None.  Imported lazily."""
    try:
        from .pretraining import contrastive_binding_plan
    except ImportError:  # pragma: no cover - import cycle guard
        return None
    return contrastive_binding_plan(plan)


def foundation_objective_identity(plan):
    """Identity of the loss/credit contract that makes LR evidence comparable."""
    payload = {
        "schema": FOUNDATION_OBJECTIVE_SCHEMA,
        "plan_identity": plan["identity"],
        "language_ratio": int(plan["language_ratio"]),
        "reasoning_adaptive_ticks": list(plan["reasoning_adaptive_ticks"]),
        "reasoning_depth_weights": list(plan["reasoning_depth_weights"]),
        "reasoning_uncertainty_power": float(plan["reasoning_uncertainty_power"]),
        "reasoning_rejection_window_tokens": int(plan["reasoning_rejection_window_tokens"]),
        "reasoning_rejection_weight": float(plan["reasoning_rejection_weight"]),
        "reasoning_rejection_min_gain_ce": float(plan["reasoning_rejection_min_gain_ce"]),
        "reasoning_anytime_margin": float(plan.get("reasoning_anytime_margin", 0.15)),
        "reasoning_anytime_weight": float(plan.get("reasoning_anytime_weight", 0.0)),
        "reasoning_stop_weight": float(plan.get("reasoning_stop_weight", 0.0)),
        "reasoning_protect_early": REASONING_PROTECT_EARLY,
        # Contrastive binding changes WHICH loss a reasoning step optimises, so
        # it belongs in the objective identity.  Leaving it out would let a
        # course with binding and one without carry the same identity, and then
        # their learning-rate evidence would be compared as if it described the
        # same objective -- which is precisely what this hash exists to prevent.
        "contrastive_binding": _binding_identity(plan),
        "lr_objective_weights": LR_OBJECTIVE_WEIGHTS,
        "lr_domain_weighting": LR_DOMAIN_WEIGHTING,
        "domain_curriculum": plan.get("domain_curriculum"),
        "domain_sampling_weights": plan.get("domain_sampling_weights"),
        "cognitive_gate_start": plan.get("cognitive_gate_start"),
        "cognitive_gate_control": plan.get("cognitive_gate_control"),
        "dynamics_repair_control": plan.get("dynamics_repair_control"),
        "dynamics_repair_event_identity": plan.get("dynamics_repair_event_identity"),
        "lr_depth_weights": plan.get("lr_depth_weights"),
        "context_channels": plan.get('context_channels'),
        "context_growth_event_identity": plan.get('context_growth_event_identity'),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_plan(plan, *, allow_legacy_repair=False):
    if plan.get("schema") != SCHEMA or plan.get("initialization") not in {
        "inherit_and_widen", "continue_current_foundation"
    }:
        raise ValueError("unsupported Foundation training plan")
    identity = plan.get("identity")
    if not isinstance(identity, str) or len(identity) != 64 or any(
        char not in "0123456789abcdef" for char in identity.lower()
    ):
        raise ValueError("training plan identity must be one full SHA-256")
    checkpoint = plan.get("checkpoint")
    if not isinstance(checkpoint, str) or Path(checkpoint).name != "brain3.pt":
        raise ValueError("training plan must point to the unique brain3.pt")
    course_number = plan.get("course_number", 1)
    if type(course_number) is not int or course_number < 1:
        raise ValueError("invalid Foundation course number")
    course_mode = plan.get("course_mode", "foundation")
    if course_mode not in {"foundation", "capability_recovery"}:
        raise ValueError("unsupported Foundation course mode")
    if course_mode == "capability_recovery":
        recovery = plan.get("recovery_competencies")
        if (not isinstance(recovery, list) or not recovery
                or not all(isinstance(item, str) and item for item in recovery)):
            raise ValueError("capability recovery requires named recovery competencies")
        if course_number <= 1:
            raise ValueError("capability recovery requires a continuation course")
    elif plan.get("recovery_competencies"):
        raise ValueError("recovery_competencies require capability_recovery mode")
    cognitive_gate_start = plan.get("cognitive_gate_start")
    recovery_event_identity = plan.get("recovery_event_identity")
    if cognitive_gate_start is not None:
        if course_mode != "capability_recovery":
            raise ValueError("cognitive_gate_start is reserved for capability recovery")
        if (not isinstance(cognitive_gate_start, (int, float))
                or not math.isfinite(cognitive_gate_start)
                or not 0.0 <= cognitive_gate_start < 1.0):
            raise ValueError("invalid capability recovery cognitive gate start")
        if (not isinstance(recovery_event_identity, str) or len(recovery_event_identity) != 64
                or any(char not in "0123456789abcdef" for char in recovery_event_identity.lower())):
            raise ValueError("structural capability recovery requires its recalibration event identity")
    elif recovery_event_identity is not None:
        raise ValueError("recovery_event_identity requires cognitive_gate_start")
    cognitive_gate_control = plan.get("cognitive_gate_control")
    if cognitive_gate_control is not None:
        if cognitive_gate_start is None or course_mode != "capability_recovery":
            raise ValueError("cognitive gate control is reserved for structural capability recovery")
        if not isinstance(cognitive_gate_control, dict):
            raise ValueError("invalid cognitive gate control")
        gate_mode = cognitive_gate_control.get("mode")
        if gate_mode not in {"heldout_probe", "full_exposure"}:
            raise ValueError("unsupported cognitive gate control mode")
        if gate_mode == "heldout_probe":
            gate_step = cognitive_gate_control.get("step")
            if (not isinstance(gate_step, (int, float)) or not math.isfinite(gate_step)
                    or not 0.0 < gate_step <= 0.125):
                raise ValueError("invalid cognitive gate probe step")
            healthy_windows = cognitive_gate_control.get("healthy_windows")
            if type(healthy_windows) is not int or not 1 <= healthy_windows <= 8:
                raise ValueError("invalid cognitive gate healthy-window requirement")
            compensation = cognitive_gate_control.get("gradient_compensation")
            if compensation is not None and not (allow_legacy_repair and compensation == "inverse_gate"):
                raise ValueError("retired inverse-gate compensation; use the formal Repair handoff")
        elif set(cognitive_gate_control) != {"mode"}:
            raise ValueError("full_exposure cognitive control accepts no probe parameters")
    repair = plan.get("dynamics_repair_control")
    if repair is not None:
        if course_mode != "capability_recovery" or cognitive_gate_control is None:
            raise ValueError("dynamics repair requires structural recovery")
        if (not isinstance(repair, dict) or set(repair) != {
                "step", "healthy_windows", "depth_ce_guard", "probe_depth_ce_guard"}
                or not 0 < repair["step"] <= .125
                or type(repair["healthy_windows"]) is not int or not 2 <= repair["healthy_windows"] <= 8
                or not 0 < repair["probe_depth_ce_guard"] <= repair["depth_ce_guard"] <= .05):
            raise ValueError("invalid dynamics repair control")
        event = plan.get("dynamics_repair_event_identity")
        if not isinstance(event, str) or len(event) != 64:
            raise ValueError("dynamics repair event identity missing")
    depth_weights = plan.get("lr_depth_weights")
    if depth_weights is not None:
        depth_keys = set(depth_weights) - {"language"}
        adaptive_depth_keys = {str(item) for item in plan.get("reasoning_adaptive_ticks", ())}
        if ("language" not in depth_weights or not depth_keys
                or not depth_keys.issubset(adaptive_depth_keys)
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                       for v in depth_weights.values())
                or abs(sum(depth_weights.values())-1.) > 1e-9):
            raise ValueError("invalid depth-aware LR objective")
    if course_number > 1:
        for key in ("predecessor_plan_identity", "predecessor_corpus_id"):
            value = plan.get(key)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError("continuation course requires " + key)
    receipt = plan.get("course_receipt")
    if not isinstance(receipt, str) or len(receipt) != 64:
        raise ValueError("Foundation course receipt SHA-256 is required")
    if not 0 < plan["base_dim"] < plan["target_dim"] <= 4096:
        raise ValueError("invalid Foundation width contract")
    for key in ("epochs", "language_ratio", "warmup_blocks", "gate_blocks", "eval_every", "save_every"):
        if type(plan[key]) is not int or plan[key] < 1:
            raise ValueError("invalid " + key)
    if plan["language_ratio"] < 4 and not (
        course_mode == "capability_recovery"
        and cognitive_gate_control is not None
    ):
        raise ValueError("Foundation training must favour language updates outside structural recovery")
    if plan.get("lr_control") != LR_CONTROL:
        raise ValueError("Foundation LR must be controlled only by held-out validation")
    if any(key in plan for key in ("cooldown_fraction", "final_lr_fraction")):
        raise ValueError("retired fixed LR decay is not allowed")
    finish = plan.get("lr_finish")
    if finish is not None:
        if not isinstance(finish, dict):
            raise ValueError("lr_finish must be a mapping")
        updates = finish.get("updates")
        if type(updates) is not int or updates < 1:
            raise ValueError("invalid lr_finish updates")
        floor = finish.get("floor_fraction", 0.3)
        if not isinstance(floor, (int, float)) or not math.isfinite(floor) or not 0 < floor <= 1:
            raise ValueError("invalid lr_finish floor_fraction")
    if "max_grad_norm" in plan:
        raise ValueError("retired fixed raw gradient-norm clipping is not allowed")
    max_grad_rms = plan.get("max_grad_rms")
    if not isinstance(max_grad_rms, (int, float)) or not math.isfinite(max_grad_rms) or not 0 < max_grad_rms < 0.01:
        raise ValueError("invalid scale-normalized gradient RMS limit")
    emergency_grad_norm = plan.get("emergency_grad_norm")
    if not isinstance(emergency_grad_norm, (int, float)) or not math.isfinite(emergency_grad_norm) or emergency_grad_norm <= 0:
        raise ValueError("invalid emergency gradient norm")
    selected_lr = plan.get("selected_lr")
    if not isinstance(selected_lr, (int, float)) or not math.isfinite(selected_lr) or not 0 < selected_lr <= 0.0003:
        raise ValueError("invalid calibrated learning rate")
    course_start_lr = plan.get("course_start_lr")
    if course_start_lr is not None and (
        not isinstance(course_start_lr, (int, float))
        or not math.isfinite(course_start_lr)
        or not 0 < course_start_lr <= 0.0003
    ):
        raise ValueError("invalid Foundation course-start effective LR")
    if course_number == 1 and course_start_lr is not None:
        raise ValueError("course_start_lr is only valid for continuation courses")
    domain_count = plan.get("validation_domain_count")
    if type(domain_count) is not int or domain_count < 1:
        raise ValueError("validation_domain_count must be a positive integer")
    if plan["validation_blocks"] <= 0 or plan["validation_blocks"] % domain_count:
        raise ValueError("validation must contain complete domain rounds")
    competency_guard = plan.get("competency_guard_ce")
    if (not isinstance(competency_guard, (int, float))
            or not math.isfinite(competency_guard) or not 0 < competency_guard < 1):
        raise ValueError("invalid competency_guard_ce")
    source_catastrophe = plan.get("source_catastrophe_guard_ce")
    if (not isinstance(source_catastrophe, (int, float))
            or not math.isfinite(source_catastrophe)
            or source_catastrophe < competency_guard
            or source_catastrophe >= 1):
        raise ValueError("invalid source_catastrophe_guard_ce")
    if plan.get("validation_tokens") != 4096:
        raise ValueError("Foundation validation must cover the full 4096-token context")
    validation_reasoning_anchors = plan.get("validation_reasoning_anchors")
    if type(validation_reasoning_anchors) is not int or not 1 <= validation_reasoning_anchors <= 32:
        raise ValueError("validation_reasoning_anchors must be an integer in [1, 32]")
    validation_depths = plan.get("validation_reasoning_depths")
    if (not isinstance(validation_depths, list) or len(validation_depths) < 3
            or validation_depths[0] != 0
            or any(type(item) is not int or item < 0 for item in validation_depths)
            or sorted(set(validation_depths)) != validation_depths
            or 1 not in validation_depths or 2 not in validation_depths):
        raise ValueError("validation_reasoning_depths must be increasing and include 0/1/2")
    adaptive_ticks = plan.get("reasoning_adaptive_ticks")
    if (not isinstance(adaptive_ticks, list) or not adaptive_ticks
            or any(type(item) is not int or item <= 0 for item in adaptive_ticks)
            or sorted(set(adaptive_ticks)) != adaptive_ticks):
        raise ValueError("reasoning_adaptive_ticks must be positive, unique and increasing")
    if validation_depths[1:] != adaptive_ticks:
        raise ValueError("validation depths must exactly cover the adaptive training depths")
    uncertainty_power = plan.get("reasoning_uncertainty_power")
    if (not isinstance(uncertainty_power, (int, float))
            or not math.isfinite(uncertainty_power) or uncertainty_power <= 0):
        raise ValueError("reasoning_uncertainty_power must be positive")
    depth_weights = plan.get("reasoning_depth_weights")
    if (not isinstance(depth_weights, list)
            or len(depth_weights) != len(adaptive_ticks)
            or any(type(item) is not int or item <= 0 for item in depth_weights)):
        raise ValueError("reasoning_depth_weights must be positive integers aligned with adaptive depths")
    rejection_window = plan.get("reasoning_rejection_window_tokens")
    if type(rejection_window) is not int or not 2 <= rejection_window <= 16:
        raise ValueError("reasoning_rejection_window_tokens must be an integer in [2, 16]")
    rejection_weight = plan.get("reasoning_rejection_weight")
    if (not isinstance(rejection_weight, (int, float))
            or not math.isfinite(rejection_weight) or not 0.0 < rejection_weight <= 1.0):
        raise ValueError("reasoning_rejection_weight must be in (0, 1]")
    rejection_gain = plan.get("reasoning_rejection_min_gain_ce")
    if (not isinstance(rejection_gain, (int, float))
            or not math.isfinite(rejection_gain) or not 0.0 <= rejection_gain <= 2.0):
        raise ValueError("reasoning_rejection_min_gain_ce must be in [0, 2]")
    for key, upper in (("reasoning_anytime_margin", 1.0),
                       ("reasoning_anytime_weight", 2.0),
                       ("reasoning_stop_weight", 2.0)):
        value = plan.get(key)
        if value is None:
            continue
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or not 0.0 <= value <= upper):
            raise ValueError(f"{key} must be in [0, {upper}]")
    validation_rejection_windows = plan.get("validation_rejection_windows")
    if (type(validation_rejection_windows) is not int
            or not 1 <= validation_rejection_windows <= 8):
        raise ValueError("validation_rejection_windows must be an integer in [1, 8]")
    if rejection_window * validation_rejection_windows > 32:
        raise ValueError("validation rejection anchors must fit the 32-anchor budget")
    depth_instrument, depth_key = depth_plan_spec(plan)
    if depth_instrument not in (None, False):
        # An instrument, not a training credit: it is deliberately absent from
        # `foundation_objective_identity`, so switching it on cannot invalidate
        # the held-out LR evidence that was measured without it. And not a
        # router: nothing here reaches the trainer's tick allocation.
        label = "depth classifier" if depth_key == DEPTH_RETIRED_PLAN_KEY else "depth prior"
        if (not isinstance(depth_instrument, dict)
                or type(depth_instrument.get("enabled")) is not bool
                or set(depth_instrument) - DEPTH_PLAN_FIELDS
                or depth_instrument.get("mode", "best") not in DEPTH_TARGET_MODES
                or any(field in depth_instrument and (
                    not isinstance(depth_instrument[field], int) or isinstance(depth_instrument[field], bool)
                    or depth_instrument[field] < 1) for field in ("hidden", "telemetry_every"))
                or (depth_instrument.get("lr") is not None and (
                    not isinstance(depth_instrument["lr"], (int, float))
                    or isinstance(depth_instrument["lr"], bool)
                    or not math.isfinite(depth_instrument["lr"]) or depth_instrument["lr"] <= 0))):
            raise ValueError(
                f"invalid {label} plan contract under plan key {depth_key!r}")

    groups = plan.get("competency_groups")
    curriculum = plan.get("domain_curriculum")
    fixed_sampling = plan.get("domain_sampling_weights")
    names = {"chinese", "english", "math", "code"}
    if curriculum is not None and fixed_sampling is not None:
        raise ValueError("fixed domain sampling and domain curriculum are mutually exclusive")
    if fixed_sampling is not None:
        if (not isinstance(fixed_sampling, dict)
                or set(fixed_sampling) != names
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
                       for value in fixed_sampling.values())
                or abs(sum(fixed_sampling.values()) - 1.0) > 1e-9):
            raise ValueError("invalid fixed domain sampling weights")
    if curriculum is not None:
        if curriculum.get("priority_domain") not in names:
            raise ValueError("invalid priority domain")
        for field in ("priority_weights", "balanced_weights"):
            weights = curriculum.get(field) or {}
            if (set(weights) != names
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in weights.values())
                    or abs(sum(weights.values()) - 1.0) > 1e-9):
                raise ValueError("invalid curriculum weights")
        if (not 1 <= curriculum.get("priority_lr_multiplier", 0) <= 8.0
                or type(curriculum.get("ramp_language_blocks")) is not int
                or curriculum["ramp_language_blocks"] < 1
                or type(curriculum.get("release_confirmations")) is not int
                or curriculum["release_confirmations"] < 2
                or not isinstance(curriculum.get("release_priority_ce_gain"), (int, float))
                or not math.isfinite(curriculum["release_priority_ce_gain"])
                or not 0 < curriculum["release_priority_ce_gain"] <= 2.0
                or "release_ppl_ratio" in curriculum):
            raise ValueError("invalid domain curriculum release/ramp")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Foundation competency groups are required")
    for name, spec in groups.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            raise ValueError("invalid Foundation competency group")
        domains = spec.get("domains")
        if not isinstance(domains, list) or not domains or not all(isinstance(x, str) for x in domains):
            raise ValueError("invalid competency domains: " + name)
        target = spec.get("target_ppl")
        if target is not None and (
            not isinstance(target, (int, float)) or not math.isfinite(target) or target <= 1
        ):
            raise ValueError("invalid competency PPL target: " + name)
    return plan


def total_updates(rows, ratio, epochs=1):
    if rows % ratio:
        raise ValueError("course must finish complete update groups")
    return rows // ratio * (ratio + 1) * epochs


def update_slot(cursor, rows, ratio):
    per_epoch = total_updates(rows, ratio)
    epoch, within = divmod(cursor, per_epoch)
    group, slot = divmod(within, ratio + 1)
    return epoch, group * ratio + min(slot, ratio - 1), "reasoning" if slot == ratio else "language"


def reasoning_depth_floor(reasoning_index, depths, weights):
    """Deterministic smooth weighted round-robin minimum depth.

    The quota guarantees recurrent depths receive training. Predictive uncertainty may
    raise the actual depth above this floor, but can never starve a configured depth.
    """
    depths = tuple(int(item) for item in depths)
    weights = tuple(int(item) for item in weights)
    if (not depths or len(depths) != len(weights)
            or any(item <= 0 for item in depths)
            or tuple(sorted(set(depths))) != depths
            or any(item <= 0 for item in weights)):
        raise ValueError("invalid reasoning depth quota")
    total = sum(weights)
    current = [0] * len(weights)
    cycle = []
    for _ in range(total):
        for index, weight in enumerate(weights):
            current[index] += weight
        chosen = max(range(len(depths)), key=lambda index: current[index])
        current[chosen] -= total
        cycle.append(depths[chosen])
    return cycle[int(reasoning_index) % total]


def learning_rate(language_blocks, peak, plan):
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("invalid peak LR")
    count = language_blocks + 1
    warmup = plan["warmup_blocks"]
    if count <= warmup:
        return peak * count / warmup
    return peak


def finishing_lr_multiplier(plan, cursor):
    """Course-local linear finish: the LR decays from 1.0 to a floor.

    Owner request (2026-10-20): the last stretch of a course should wind the
    learning rate down instead of holding it until an abrupt retirement.  The
    decay is expressed on the *course cursor*, not on wall time, so a resumed
    run replays exactly; it multiplies whatever the held-out controller chose,
    it does not replace the controller (the retired global cooldown is still
    forbidden).
    """
    finish = plan.get("lr_finish")
    if not finish:
        return 1.0
    updates = int(finish["updates"])
    floor = float(finish.get("floor_fraction", 0.3))
    progress = min(1.0, max(0.0, int(cursor) / float(max(1, updates))))
    return max(floor, 1.0 - progress)


def foundation_validation_interval(plan, config):
    """Short exposure windows while changing structure, normal windows after."""
    interval = int(plan['eval_every'])
    controlled = plan.get('dynamics_repair_control') or plan.get('cognitive_gate_control')
    if not controlled:
        return interval
    if min(float(config.mismatch_full_weight), float(config.address_repair_gate),
           float(config.cognitive_growth_gate)) < 1.:
        return interval
    return max(1024, interval)


def cognitive_growth_gate(language_blocks, plan, floor):
    """Course-local linear exposure schedule, optionally starting above zero."""
    start = float(plan.get("cognitive_gate_start", 0.0))
    if not 0.0 <= start < 1.0 or not 0.0 <= float(floor) <= 1.0:
        raise ValueError("invalid cognitive growth gate schedule")
    progress = min(1.0, max(0.0, float(language_blocks) / float(plan["gate_blocks"])))
    scheduled = start + (1.0 - start) * progress
    return max(float(floor), min(1.0, scheduled))


def cognitive_gate_validation_healthy(validation, plan):
    """Finite recurrent observations; admission uses relative depth/capability guards.

    Foundation capacity is not conditional on a prescribed best reasoning depth
    or an absolute reasoning gain. Those are training outcomes, not prerequisites
    for exposing new trainable capacity.
    """
    control = plan.get("cognitive_gate_control")
    if control is None:
        return True
    gains = validation["anchor_ce_gain"]
    return bool(gains) and all(math.isfinite(float(value)) for value in gains.values())


def cognitive_gate_probe_candidate(current_gate, plan, *, step=None):
    """Next evidence-bounded exposure candidate; never jumps directly to full gate."""
    control = plan.get("cognitive_gate_control")
    if control is None:
        return float(current_gate)
    step = float(control["step"] if step is None else step)
    if not math.isfinite(step) or not 0 < step <= float(control["step"]):
        raise ValueError('invalid adaptive cognitive gate step')
    return min(1.0, round(float(current_gate) + step, 12))


def cognitive_gate_fallback_candidate(current_gate, plan):
    """One-rung lower exposure used only after heldout proves the current gate unsafe."""
    control = plan.get("cognitive_gate_control")
    if control is None:
        return float(current_gate)
    step = float(control["step"])
    return max(0.0, round(float(current_gate) - step, 12))


def capability_guard(reference, candidate, competency_limit, source_catastrophe_limit):
    if reference["identity"] != candidate["identity"]:
        raise ValueError("validation identity changed")
    domain_regressions = {
        key: candidate["language_domain_ce"][key] - value
        for key, value in reference["language_domain_ce"].items()
    }
    if set(domain_regressions) != set(candidate["language_domain_ce"]):
        raise ValueError("validation domains changed")
    competency_regressions = {
        key: candidate["competency_ce"][key] - value
        for key, value in reference["competency_ce"].items()
    }
    if set(competency_regressions) != set(candidate["competency_ce"]):
        raise ValueError("validation competency groups changed")
    if not all(math.isfinite(value) for value in (
        *domain_regressions.values(), *competency_regressions.values()
    )):
        raise ValueError("nonfinite domain comparison")
    passed = (
        max(competency_regressions.values()) <= competency_limit
        and max(domain_regressions.values()) <= source_catastrophe_limit
    )
    return passed, domain_regressions, competency_regressions


def curriculum_domain_ranges(corpus):
    if not corpus.get("train_layout", "").startswith("contiguous domain ranges"):
        raise ValueError("domain curriculum requires explicit contiguous domain ownership")
    ranges=[];start=0
    for name in corpus["val_blocks_interleaved_across"]:
        end=start+int(corpus["quota_train_blocks"][name])
        ranges.append((name,start,end));start=end
    if start != corpus["train_blocks"]:
        raise ValueError("domain ranges do not cover the training array")
    return ranges


def curriculum_epoch_order(ranges, weights, seed):
    import numpy as np
    rng=np.random.default_rng(seed)
    rows=ranges[-1][2]
    raw=[rows*weights[name] for name,_start,_end in ranges]
    counts=[int(value) for value in raw]
    for index in sorted(range(len(raw)),key=lambda i:raw[i]-counts[i],reverse=True)[:rows-sum(counts)]:
        counts[index]+=1
    parts=[]
    for (_name,start,end),count in zip(ranges,counts):
        size=end-start;whole,remainder=divmod(count,size)
        parts.extend(rng.permutation(size)+start for _ in range(whole))
        if remainder:parts.append(rng.permutation(size)[:remainder]+start)
    order=np.concatenate(parts)
    return order[rng.permutation(rows)]


def curriculum_domain(row, ranges):
    for name,start,end in ranges:
        if start <= row < end:return name
    raise ValueError("training row has no domain owner")


def curriculum_lr_multiplier(spec, state, domain, language_blocks):
    if domain != spec["priority_domain"]:return 1.0
    ramp=spec["ramp_language_blocks"]
    if state["phase"] == "priority":
        blend=min(1.0,max(0.0,language_blocks/ramp))
    else:
        blend=max(0.0,1.0-(language_blocks-state["phase_start_language_blocks"])/ramp)
    return 1.0+(spec["priority_lr_multiplier"]-1.0)*blend


def curriculum_objective_weights(plan, state, domains):
    """Use the actual current training sampling proportions for LR evidence."""
    fixed = plan.get("domain_sampling_weights")
    if fixed is not None:
        if set(fixed) != set(domains):
            raise ValueError("fixed sampling domains differ from validation")
        return dict(fixed)
    spec = plan.get("domain_curriculum")
    if spec is None:
        return {name: 1.0 / len(domains) for name in domains}
    if state["phase"] not in {"priority", "balanced"}:
        raise ValueError("unknown curriculum phase")
    field = "priority_weights" if state["phase"] == "priority" else "balanced_weights"
    weights = dict(spec[field])
    if set(weights) != set(domains):
        raise ValueError("curriculum objective domains differ from validation")
    return weights


def advance_domain_curriculum(spec, state, validation, language_blocks, guard_passed):
    if state["phase"] != "priority":return False
    values=validation["competency_ppl"]
    priority=values[spec["priority_domain"]+"_core"]
    reference=state.setdefault("priority_reference_ce", math.log(priority))
    # Compare this domain to its own fixed-tokenizer birth baseline. Raw PPL
    # ratios across scripts/vocabularies are not an allocation target.
    gain=reference-math.log(priority)
    eligible=guard_passed and gain >= spec["release_priority_ce_gain"]
    state["release_streak"]=state.get("release_streak",0)+1 if eligible else 0
    if state["release_streak"] < spec["release_confirmations"]:return False
    state.update(phase="balanced",phase_start_language_blocks=language_blocks)
    return True
