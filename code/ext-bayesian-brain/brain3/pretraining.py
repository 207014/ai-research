"""Canonical resumable Foundation training for the one current Brain3 checkpoint."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .pretraining_policy import (
    DEPTH_TARGET_MODES,
    LR_CONTROL,
    LR_OBJECTIVE_WEIGHTS,
    REASONING_PROTECT_EARLY,
    validate_plan,
    total_updates,
    update_slot,
    learning_rate,
    finishing_lr_multiplier,
    capability_guard,
    reasoning_depth_floor,
    foundation_objective_identity,
    curriculum_domain_ranges,
    curriculum_epoch_order,
    curriculum_domain,
    curriculum_lr_multiplier,
    curriculum_objective_weights,
    advance_domain_curriculum,
    handoff_base_learning_rate,
    cognitive_growth_gate,
    cognitive_gate_validation_healthy,
    cognitive_gate_probe_candidate,
    cognitive_gate_fallback_candidate,
    foundation_validation_interval,
    foundation_lr_stage,
)
from .depth_classifier import (
    DEFAULT_LR as DEFAULT_DEPTH_CLASSIFIER_LR,
    NO_LABEL as NO_DEPTH_LABEL,
    SCHEMA as DEPTH_CLASSIFIER_SCHEMA,
    TICK_POLICY_INPUTS,
    DepthClassifier,
    DepthLabel,
    TickPolicy,
    accumulate_budget_value,
    budget_value_counts,
    budget_value_report,
    depth_accuracy,
    depth_labels,
    per_tick_improved,
    plan_mode_means,
    restore as restore_depth_classifier,
    restore_tick_policy,
    tick_policy_accuracy,
)

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "experiments" / "pretraining"
PLAN = WORK / "plan.json"
PPL_LOG_MAX = math.log(sys.float_info.max)


def ppl_from_ce(value):
    """JSON-safe PPL diagnostic without hiding non-finite CE failures."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite CE cannot be converted to PPL")
    return math.exp(min(value, PPL_LOG_MAX))


from .hashing import sha256_file as sha


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


class RunLock:
    def __init__(self, folder):
        self.path = Path(folder) / "run.lock"
        self.owner = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            owner = read(self.path)
            try:
                alive = abs(psutil.Process(owner["pid"]).create_time() - owner["created"]) < 0.01
            except psutil.NoSuchProcess:
                alive = False
            if alive:
                raise RuntimeError("Foundation training is already active: " + str(owner))
            self.path.unlink()
        self.owner = {"pid": os.getpid(), "created": psutil.Process().create_time()}
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(self.owner, stream)
            stream.flush()
            os.fsync(stream.fileno())
        return self

    def __exit__(self, *args):
        if self.path.exists() and read(self.path) == self.owner:
            self.path.unlink()


def no_other_trainer():
    for process in psutil.process_iter(["pid", "cmdline"]):
        if process.pid in (os.getpid(), os.getppid()):
            continue
        cmd = process.info["cmdline"] or []
        if "brain3.pretraining" in cmd:
            raise RuntimeError("another Brain3 trainer is active: " + str(process.pid))


def plan_identity(plan):
    identity = plan.get("identity")
    if not isinstance(identity, str) or len(identity) != 64 or any(
        char not in "0123456789abcdef" for char in identity.lower()
    ):
        raise ValueError("training plan requires one immutable 64-hex identity")
    return identity


def corpus_assets(plan):
    from .vocabulary import validate_token_array

    folder = Path(plan["corpus"])
    meta = read(folder / "tok_meta.json")
    if not meta.get("quality2_required") or not meta.get("confirmation_blocks"):
        raise ValueError("formal Foundation training requires quality-screened train/dev/confirmation data")
    identity = hashlib.sha256(
        json.dumps(
            {key: value for key, value in meta.items() if key != "corpus_id"},
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    if identity != meta["corpus_id"] or meta["tokenizer_sha256"] != plan["tokenizer_sha256"]:
        raise ValueError("corpus identity/tokenizer mismatch")
    domains = meta["val_blocks_interleaved_across"]
    if (len(domains) != int(plan["validation_domain_count"])
            or len(set(domains)) != len(domains)
            or set(domains) != set(meta["sources"])):
        raise ValueError("Foundation corpus domains changed")
    if meta.get("competency_groups") != plan.get("competency_groups"):
        raise ValueError("Foundation competency contract differs from corpus")
    arrays = {}
    for key, filename, digest_key in (
        ("train", "train_blocks.npy", "train_sha256"),
        ("dev", "val_blocks.npy", "val_sha256"),
        ("confirm", "confirmation_blocks.npy", "confirmation_sha256"),
    ):
        path = folder / filename
        if sha(path) != meta[digest_key]:
            raise ValueError("changed token array: " + str(path))
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        expected = (
            meta["train_blocks"]
            if key == "train"
            else meta["val_blocks"]
            if key == "dev"
            else meta["confirmation_blocks"]
        )
        if array.shape != (expected, 4096) or array.dtype.kind not in "iu":
            raise ValueError("invalid token array format")
        validate_token_array(array, meta["vocab_size"])
        arrays[key] = array
    if (plan["validation_blocks"] > len(arrays["dev"])
            or plan["validation_blocks"] % len(domains)):
        raise ValueError("incomplete validation domain rounds")
    return meta, arrays


def load_runtime(path, plan):
    from tokenizers import Tokenizer

    from .block_lm import Brain3BlockLM, BlockLMConfig
    from .optim import DMLFriendlyAdamW
    from .checkpoint import move_optimizer_state_to_param_device, restore_rng, tokenizer_hash_matches
    from .learning_stages import LearningStage, validate_checkpoint_contract

    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if validate_checkpoint_contract(checkpoint.get("extra")) is not LearningStage.FOUNDATION_PRETRAINING:
        raise ValueError("Foundation trainer refuses a later-stage checkpoint")
    if not tokenizer_hash_matches(checkpoint["tokenizer_hash"], plan["tokenizer_sha256"]):
        raise ValueError("checkpoint tokenizer mismatch")
    if checkpoint["config"]["vocab_size"] != Tokenizer.from_file(plan["tokenizer"]).get_vocab_size():
        raise ValueError("checkpoint vocabulary size differs from active tokenizer")
    if checkpoint["config"]["dim"] != plan["target_dim"]:
        raise ValueError("checkpoint dimension mismatch")
    if (plan.get('context_channels') is not None
            and checkpoint['config']['conv_channels'] != plan['context_channels']):
        raise ValueError('checkpoint context channels differ from the current plan')

    if plan["device"] == "directml":
        import torch_directml

        if torch_directml.device_count() < 1:
            raise RuntimeError("DirectML device unavailable; no CPU fallback")
        device = torch_directml.device(0)
    elif plan["device"] == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise RuntimeError("requested GPU backend unavailable; no CPU fallback")

    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    group = checkpoint["optimizer"]["param_groups"][0]
    residency = os.environ.get("BRAIN3_ADAM_RESIDENCY", "auto")
    if residency not in {"auto", "resident", "offload_large"}:
        raise ValueError("invalid BRAIN3_ADAM_RESIDENCY execution profile")
    offload = residency == "offload_large" or residency == "auto" and plan["device"] == "directml"
    optimizer = DMLFriendlyAdamW(
        model.parameters(),
        lr=float(group["lr"]),
        betas=tuple(group["betas"]),
        eps=float(group["eps"]),
        weight_decay=float(group["weight_decay"]),
        state_offload_min_numel=32 * 1024 * 1024 if offload else 0,
        offload_chunk_numel=1024 * 1024,
    )
    if optimizer.state_offload_min_numel:
        import psutil
        parameters = list(model.parameters())
        saved_ids = [index for item in checkpoint["optimizer"]["param_groups"] for index in item["params"]]
        required = sum(value.numel() * value.element_size()
            for index, param in zip(saved_ids, parameters) if optimizer.offloads(param)
            for value in checkpoint["optimizer"]["state"].get(index, {}).values()
            if torch.is_tensor(value) and value.ndim > 0)
        if psutil.virtual_memory().available < required + plan["min_available_ram_gib"] * 2**30:
            raise RuntimeError("insufficient host RAM for exact CPU-offloaded Adam state")
    optimizer.load_state_dict(checkpoint["optimizer"])
    move_optimizer_state_to_param_device(optimizer)
    rng = np.random.default_rng(plan["seed"])
    restore_rng(checkpoint, rng)

    meta_path = Path(str(path).replace(".pt", ".meta.json"))
    if meta_path.is_file():
        meta = read(meta_path)
        stat = Path(path).stat()
        progress = (checkpoint.get("extra") or {}).get("clean_pretraining")
        if (
            meta.get("checkpoint_mtime_ns") == stat.st_mtime_ns
            and meta.get("checkpoint_bytes") == stat.st_size
            and meta["global_step"] == checkpoint["global_step"]
            and meta.get("runtime_clocks") is not None
            and progress
        ):
            progress["clocks"] = meta["runtime_clocks"]
    return model, optimizer, rng, device, checkpoint


@torch.no_grad()
def evaluate(model, blocks, device, plan, identity, domains, count=None):
    from .train_block import _to_device, dense_lm_streamed_eval_nll
    from .block_lm import causal_rejection_reasoning_loss

    previous = model.training
    model.eval()
    depths = tuple(int(item) for item in plan["validation_reasoning_depths"])
    recurrent_depths = tuple(item for item in depths if item > 0)
    max_depth = max(recurrent_depths)
    scores = {"language": []}
    scores.update({str(depth): [] for depth in recurrent_depths})
    anchor_depth_values = {str(depth): [] for depth in depths}
    rejection_windows = 0
    rejection_accepted = 0
    rejection_gain_sum = 0.0
    rejection_max_gain = 0.0
    rejection_depth_counts = {str(depth): 0 for depth in plan["reasoning_adaptive_ticks"]}
    policy_values: list[float] = []
    policy_depth_counts = {str(depth): 0 for depth in recurrent_depths}
    count = len(blocks) if count is None else count
    if count % len(domains) or count > len(blocks):
        raise ValueError("invalid domain coverage")
    started = time.perf_counter()
    try:
        for index in range(count):
            x = _to_device(blocks[index:index + 1, : plan["validation_tokens"]], device)
            nll, tokens = dense_lm_streamed_eval_nll(model, x)
            scores["language"].append(nll / tokens)
            anchor_count = min(
                int(plan["validation_reasoning_anchors"]),
                max(1, x.shape[1] - 17),
            )
            anchors = np.linspace(
                16, x.shape[1] - 2, num=anchor_count, dtype=np.int64
            ).tolist()
            output = model.reasoning_logits(
                x, anchors=anchors, ticks=max_depth, collect_depths=True
            )
            target = x[:, 1:][:, anchors].reshape(-1)
            block_depth_ce = {}
            for depth in depths:
                per_anchor = torch.nn.functional.cross_entropy(
                    output["depth_logits"][depth].reshape(-1, model.config.vocab_size),
                    target,
                    reduction="none",
                )
                values = per_anchor.detach().float().cpu().numpy()
                block_depth_ce[str(depth)] = values
                anchor_depth_values[str(depth)].extend(float(item) for item in values)
                if depth > 0:
                    scores[str(depth)].append(float(values.mean()))
            # The entity is a continuous thinker: grade the stopping policy,
            # not only the forced deepest readout.  Stop logits are an
            # inference-time observable, so this uses nothing a runtime would
            # not have.
            self_series = output.get("self_logits")
            stop_logits = None if self_series is None else self_series[..., 0]
            if isinstance(stop_logits, torch.Tensor) and stop_logits.numel() and block_depth_ce:
                probabilities = torch.sigmoid(
                    stop_logits.detach().float().cpu()
                ).reshape(stop_logits.shape[0], -1).numpy()
                allowed = [depth for depth in recurrent_depths
                           if depth <= probabilities.shape[0]]
                for column in range(probabilities.shape[1]):
                    chosen = allowed[-1] if allowed else 0
                    for depth in allowed:
                        if probabilities[depth - 1, column] >= 0.5:
                            chosen = depth
                            break
                    key = str(chosen)
                    if key not in block_depth_ce:
                        continue
                    policy_values.append(float(block_depth_ce[key][column]))
                    policy_depth_counts[key] += 1
            rejection_anchors = model.pick_anchor_windows(
                x.shape[1],
                offset=index,
                window_tokens=plan["reasoning_rejection_window_tokens"],
                anchor_budget=(
                    plan["reasoning_rejection_window_tokens"]
                    * plan["validation_rejection_windows"]
                ),
            )
            rejection_output = model.reasoning_logits(
                x,
                anchors=rejection_anchors,
                ticks=max_depth,
                collect_depths=True,
            )
            _, rejection = causal_rejection_reasoning_loss(
                rejection_output,
                x,
                candidate_depths=tuple(plan["reasoning_adaptive_ticks"]),
                window_tokens=plan["reasoning_rejection_window_tokens"],
                min_gain_ce=plan["reasoning_rejection_min_gain_ce"],
            )
            rejection_windows += rejection["windows"]
            rejection_accepted += rejection["accepted_windows"]
            rejection_gain_sum += rejection["mean_gain_ce"] * rejection["accepted_windows"]
            rejection_max_gain = max(rejection_max_gain, rejection["max_gain_ce"])
            for depth, value in rejection["selected_depth_counts"].items():
                rejection_depth_counts[depth] += value
    finally:
        model.train(previous)
    means = {key: sum(values) / len(values) for key, values in scores.items()}
    anchor_means = {
        key: sum(values) / len(values) for key, values in anchor_depth_values.items()
    }
    zero_values = np.asarray(anchor_depth_values["0"], dtype=np.float64)
    order = np.argsort(zero_values)
    difficulty_depth_curve = {}
    for name, indices in zip(("easy", "medium", "hard"), np.array_split(order, 3)):
        curve_ce = {
            key: float(np.asarray(anchor_depth_values[key], dtype=np.float64)[indices].mean())
            for key in anchor_depth_values
        }
        best_depth = min(curve_ce, key=curve_ce.get)
        difficulty_depth_curve[name] = {
            "count": int(len(indices)),
            "mean_depth0_ce": float(zero_values[indices].mean()),
            "ce": curve_ce,
            "ppl": {key: ppl_from_ce(value) for key, value in curve_ce.items()},
            "best_depth": int(best_depth),
        }
    domain_ce = {
        name: sum(scores["language"][offset::len(domains)])
        / len(scores["language"][offset::len(domains)])
        for offset, name in enumerate(domains)
    }
    competency_ce = {}
    competency_ppl = {}
    competency_targets = {}
    competency_pass = {}
    for name, spec in plan["competency_groups"].items():
        values = [domain_ce[domain] for domain in spec["domains"]]
        value = sum(values) / len(values)
        target = spec.get("target_ppl")
        competency_ce[name] = value
        competency_ppl[name] = ppl_from_ce(value)
        competency_targets[name] = target
        competency_pass[name] = None if target is None else competency_ppl[name] <= target
    return {
        "schema": "brain3-clean-foundation-fullcontext-validation/v3",
        "identity": identity,
        "language_ce": means["language"],
        "ppl": {key: ppl_from_ce(value) for key, value in means.items()},
        "per_block_ce": scores,
        "anchor_mean_ce": anchor_means,
        "anchor_ppl": {key: ppl_from_ce(value) for key, value in anchor_means.items()},
        "anchor_ce_gain": {
            str(depth): anchor_means["0"] - anchor_means[str(depth)]
            for depth in recurrent_depths
        },
        "reasoning_depths": list(depths),
        "difficulty_depth_curve": difficulty_depth_curve,
        "policy": {
            "ce": float(np.mean(policy_values)) if policy_values else None,
            "ppl": (ppl_from_ce(float(np.mean(policy_values)))
                    if policy_values else None),
            "gain_ce": ((float(zero_values.mean()) - float(np.mean(policy_values)))
                        if policy_values else None),
            "depth_counts": dict(policy_depth_counts),
            "anchors": len(policy_values),
        },
        "difficulty_definition": (
            "heldout depth-0 target CE tertiles; diagnostic only, never used at inference"
        ),
        "causal_rejection": {
            "window_tokens": plan["reasoning_rejection_window_tokens"],
            "windows": rejection_windows,
            "accepted_windows": rejection_accepted,
            "acceptance_rate": rejection_accepted / max(1, rejection_windows),
            "mean_gain_ce": (
                rejection_gain_sum / rejection_accepted if rejection_accepted else 0.0
            ),
            "max_gain_ce": rejection_max_gain,
            "selected_depth_counts": rejection_depth_counts,
            "judge": "detached_true_continuation_ce_after_forward",
        },
        "language_domain_ce": domain_ce,
        "domain_order": list(domains),
        "competency_ce": competency_ce,
        "competency_ppl": competency_ppl,
        "competency_targets": competency_targets,
        "competency_pass": competency_pass,
        "mean_ce": means,
        "blocks": count,
        "tokens_per_block": plan["validation_tokens"],
        "seconds": time.perf_counter() - started,
    }


def restore_probe_origin(model, optimizer, rng, path, *, expected_cursor, corpus_id):
    from .checkpoint import move_optimizer_state_to_param_device, restore_rng
    from .learning_stages import LearningStage, validate_checkpoint_contract

    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if validate_checkpoint_contract(state.get("extra")) is not LearningStage.FOUNDATION_PRETRAINING:
        raise ValueError("LR probe origin is not a Foundation checkpoint")
    progress = state["extra"]["clean_pretraining"]
    probe = (progress.get("adaptive_lr") or {}).get("probe") or {}
    if (
        progress["cursor"] != expected_cursor
        or progress["corpus_id"] != corpus_id
        or probe.get("origin_cursor") != expected_cursor
    ):
        raise ValueError("durable LR probe origin mismatch")
    if state["config"]["dim"] != model.config.dim:
        raise ValueError("probe dimension mismatch")
    optimizer.zero_grad(set_to_none=True)
    optimizer.state.clear()
    gc.collect()
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    move_optimizer_state_to_param_device(optimizer)
    model.set_growth_gate(state["config"]["growth_gate"])
    model.set_cognitive_growth_gate(state["config"].get("cognitive_growth_gate", 1.0))
    model.set_mismatch_full_weight(state["config"].get("mismatch_full_weight", 1.0))
    model.set_address_repair_gate(state["config"].get("address_repair_gate", 1.0))
    restore_rng(state, rng)
    result = {
        "global_step": state["global_step"],
        "seen_tokens": state["seen_tokens"],
        "extra": dict(state["extra"]),
        "progress": progress,
    }
    del state
    gc.collect()
    return result


def restore_repair_probe_origin(model, optimizer, rng, path, *, expected_cursor, corpus_id):
    from .checkpoint import move_optimizer_state_to_param_device, restore_rng
    from .learning_stages import LearningStage, validate_checkpoint_contract

    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if validate_checkpoint_contract(state.get("extra")) is not LearningStage.FOUNDATION_PRETRAINING:
        raise ValueError("dynamics probe origin is not a Foundation checkpoint")
    progress = state["extra"]["clean_pretraining"]
    repair = progress.get("dynamics_repair_state") or {}
    probe = repair.get("training_probe") or {}
    if (progress["cursor"] != expected_cursor
            or progress["corpus_id"] != corpus_id
            or probe.get("origin_cursor") != expected_cursor):
        raise ValueError("durable dynamics probe origin mismatch")
    if state["config"]["dim"] != model.config.dim:
        raise ValueError("dynamics probe dimension mismatch")
    optimizer.zero_grad(set_to_none=True)
    optimizer.state.clear()
    gc.collect()
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    move_optimizer_state_to_param_device(optimizer)
    model.set_growth_gate(state["config"]["growth_gate"])
    model.set_cognitive_growth_gate(state["config"].get("cognitive_growth_gate", 1.0))
    model.set_mismatch_full_weight(state["config"].get("mismatch_full_weight", 1.0))
    model.set_address_repair_gate(state["config"].get("address_repair_gate", 1.0))
    restore_rng(state, rng)
    result = {"global_step": state["global_step"], "seen_tokens": state["seen_tokens"],
              "extra": dict(state["extra"]), "progress": progress}
    del state
    gc.collect()
    return result


def restore_cognitive_probe_origin(model, optimizer, rng, path, *, expected_cursor, corpus_id):
    from .checkpoint import move_optimizer_state_to_param_device, restore_rng
    from .learning_stages import LearningStage, validate_checkpoint_contract

    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if validate_checkpoint_contract(state.get("extra")) is not LearningStage.FOUNDATION_PRETRAINING:
        raise ValueError("cognitive probe origin is not a Foundation checkpoint")
    progress = state["extra"]["clean_pretraining"]
    gate_state = progress.get("cognitive_gate_control_state") or {}
    probe = gate_state.get("training_probe") or {}
    if (progress["cursor"] != expected_cursor
            or progress["corpus_id"] != corpus_id
            or probe.get("origin_cursor") != expected_cursor):
        raise ValueError("durable cognitive probe origin mismatch")
    if state["config"]["dim"] != model.config.dim:
        raise ValueError("cognitive probe dimension mismatch")
    optimizer.zero_grad(set_to_none=True)
    optimizer.state.clear()
    gc.collect()
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    move_optimizer_state_to_param_device(optimizer)
    model.set_growth_gate(state["config"]["growth_gate"])
    model.set_cognitive_growth_gate(state["config"].get("cognitive_growth_gate", 1.0))
    model.set_mismatch_full_weight(state["config"].get("mismatch_full_weight", 1.0))
    model.set_address_repair_gate(state["config"].get("address_repair_gate", 1.0))
    restore_rng(state, rng)
    result = {"global_step": state["global_step"], "seen_tokens": state["seen_tokens"],
              "extra": dict(state["extra"]), "progress": progress}
    del state
    gc.collect()
    return result


DEPTH_PRIOR_KEY = "depth_prior"
# The key this instrument was born under, kept resolving so an in-flight course
# keeps working across the rename. It is not equal to `DEPTH_PRIOR_KEY`: a plan
# may not set both, and every contract error names the key actually used, so a
# plan still written the old way is told what to write instead of failing
# obscurely or, worse, silently not enabling anything.
DEPTH_RETIRED_PLAN_KEY = "depth_classifier"

#: The two item supplies for `contrastive_binding`.  Named constants rather than
#: bare strings because both values are hashed into
#: `foundation_objective_identity`: a course on the frozen seventy-nine and a
#: course on the unbounded stream are different objectives, and their learning
#: rate evidence must not be compared as if they were the same one.
BINDING_SUPPLY_FROZEN = "frozen_inventory"
BINDING_SUPPLY_UNBOUNDED = "unbounded"
# The name this instrument shipped under. It now resolves to `DEPTH_PRIOR_KEY`
# so the existing tests, which name it symbolically, keep pointing at whatever
# key is live; nothing should spell the literal in new code.
DEPTH_CLASSIFIER_KEY = DEPTH_PRIOR_KEY
DEPTH_CLASSIFIER_HIDDEN_DEFAULT = 32
DEPTH_CLASSIFIER_TELEMETRY_DEFAULT = 16
DEPTH_PLAN_FIELDS = frozenset({"enabled", "hidden", "lr", "telemetry_every", "mode"})


def _depth_contract_error(key, phrase):
    """A contract error that names the plan key actually used.

    The retired key is still called a depth classifier in its own errors: a plan
    that has not been renamed yet should be told plainly which of its two keys is
    wrong, not handed a message about a key it does not contain.
    """
    label = "depth classifier" if key == DEPTH_RETIRED_PLAN_KEY else "depth prior"
    return ValueError(f"{phrase.format(label=label)} (plan key {key!r})")


def contrastive_binding_plan(plan):
    """Resolve the contrastive-binding plan key; absent must cost nothing.

    Returns None for the ordinary case.  When present it is a dict that decides
    three things and nothing else:

      * ``every_n_reasoning_steps`` -- a binding step replaces a reasoning step
        every N of them, counted on the reasoning index so the schedule is a
        function of position rather than of a random draw.  Replacing rather
        than adding is deliberate: a binding step *is* a reasoning step with
        different supervision, so adding one would quietly change the
        Language:Reasoning ratio that the recovery course depends on.
      * ``rows`` -- how many items one step packs.  Rows are batch rows, so this
        is memory and supervision density, not sequence length.
      * ``ticks`` -- the recurrent depth for the binding anchor.  Fixed and
        small on purpose: the measured peak is 1-2 ticks, so this is not a place
        to spend the deep ladder's budget, and at 1 tick the `query` projection
        is not even in the graph.
      * ``loss_weight`` -- scales the binding loss against nothing else, because
        a binding step replaces the reasoning step outright.  It exists so a
        course can turn the pressure up or down without changing which steps run.
      * ``supply`` -- where the items come from.  ``frozen_inventory`` replays
        the seventy-nine sealed items forever, and that is exactly what measured
        1.0000 on them against 0.1538 on unseen items (chance 0.2628): a finite
        set is learnable by heart, so while the supply is finite the gradient
        only ever flows towards remembering.  ``unbounded`` draws a fresh batch
        every step from `brain3/binding_supply.py` and is the precondition for
        this objective measuring anything rather than memorising.  It defaults to
        ``frozen_inventory`` so a plan written before the supply existed keeps
        the exact meaning it had.

    Strict on every field, for the same reason `depth_instrument_plan` is: a
    mistyped key that silently falls back to a default would train on a different
    objective than the plan says, and the loss curve would look healthy.
    """
    raw = plan.get("contrastive_binding")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError("contrastive_binding must be a mapping")
    allowed = {"every_n_reasoning_steps", "rows", "ticks", "loss_weight", "supply"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"unknown contrastive_binding fields: {unknown}")

    def positive_int(name: str, default: int | None = None) -> int:
        value = raw.get(name, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"contrastive_binding.{name} must be a positive integer")
        return value

    every_n = positive_int("every_n_reasoning_steps")
    rows = positive_int("rows", 64)
    ticks = positive_int("ticks", 2)
    weight = raw.get("loss_weight", 1.0)
    if (not isinstance(weight, (int, float)) or isinstance(weight, bool)
            or not math.isfinite(float(weight)) or float(weight) <= 0.0):
        raise ValueError("contrastive_binding.loss_weight must be a positive finite number")
    supply = raw.get("supply", BINDING_SUPPLY_FROZEN)
    if supply not in (BINDING_SUPPLY_FROZEN, BINDING_SUPPLY_UNBOUNDED):
        raise ValueError(
            f"contrastive_binding.supply must be {BINDING_SUPPLY_FROZEN!r} or "
            f"{BINDING_SUPPLY_UNBOUNDED!r}, got {supply!r}"
        )
    return {
        "every_n_reasoning_steps": every_n,
        "rows": rows,
        "ticks": ticks,
        "loss_weight": float(weight),
        "supply": supply,
    }


#: Consolidation is part of the training algorithm, not a course switch: every
#: course that trains contrastive binding stores verified replay, births plastic
#: neurons on this cadence, and withdraws external retrieval after each birth.
CONSOLIDATION = {
    "every_steps": 4000,
    "replay_capacity": 256,
    "birth_neurons": 256,
    "birth_steps": 200,
    "birth_lr": 1e-3,
    "withdrawal_fraction": 0.25,
    "min_replay_blocks": 8,
}


def is_binding_step(binding, reasoning_index: int) -> bool:
    """Whether this reasoning slot runs binding supervision instead.

    Deterministic in the reasoning index, so the schedule replays exactly and two
    runs with the same plan see the same steps in the same places.
    """
    if binding is None:
        return False
    return reasoning_index % binding["every_n_reasoning_steps"] == 0


def depth_instrument_plan(plan):
    """Resolve the one opt-in plan key; absent or false must cost nothing.

    Returns None for the ordinary case. Nothing is constructed, no tensor is
    retained, no device synchronisation is paid and no telemetry is written
    when this returns None.

    THE KEY IS `depth_prior`, because that is what the instrument is: a per-input
    difficulty prior, decided from the input before any budget is spent. It was
    born as `depth_classifier`, which is what made it read as a router, and the
    old name still resolves so that renaming cannot break a course mid-run; it is
    retired, and setting both keys is refused rather than resolved by precedence.

    `mode` picks which question the instrument answers and defaults to `"best"`,
    so a course that already enables the instrument without naming a mode keeps
    exactly the behaviour it had: one difficulty label per anchor, after the
    rollout, about which budget served it best. `"incremental"` switches it to one
    label per executed tick, about whether that tick helped. The two speak about
    different units -- one tick budget per input, versus one realised outcome per
    executed tick -- and neither of them is a stop decision; every telemetry
    event says which unit it is reporting.
    """
    if DEPTH_PRIOR_KEY in plan and DEPTH_RETIRED_PLAN_KEY in plan:
        raise ValueError(
            f"plan sets both {DEPTH_PRIOR_KEY!r} and the retired "
            f"{DEPTH_RETIRED_PLAN_KEY!r}; keep only {DEPTH_PRIOR_KEY!r}")
    key = DEPTH_PRIOR_KEY if DEPTH_PRIOR_KEY in plan else DEPTH_RETIRED_PLAN_KEY
    spec = plan.get(key)
    if spec is None or spec is False:
        return None
    if not isinstance(spec, dict) or type(spec.get("enabled")) is not bool:
        raise _depth_contract_error(
            key, "invalid {label} plan contract: expected a dict with a boolean 'enabled'")
    unknown = sorted(set(spec) - DEPTH_PLAN_FIELDS)
    if unknown:
        raise _depth_contract_error(key, f"unknown {{label}} plan field: {unknown}")
    if spec.get("mode", "best") not in DEPTH_TARGET_MODES:
        raise _depth_contract_error(key, f"unknown {{label}} target mode: {spec.get('mode')!r}")
    return spec if spec["enabled"] else None


class DepthInstrument:
    """Carrier for the depth difficulty prior: strictly beside the cognitive body.

    It is constructed from the plan contract, the tick ladder, the state width
    and the device -- never from the model and never from its optimiser, and it
    is handed no way to reach either. Its cross-entropy lives entirely inside
    `observe`, `multi_depth_reasoning_loss` receives nothing back from it, and
    `optimizer.step()` never sees its parameters, so it cannot become a second
    path into F no matter how convenient a fused call site would find it. It
    never allocates a tick either: the trainer's tick allocation is not an input
    to anything here, and nothing here is an input to it.

    Its whole footprint travels in `extra[DEPTH_PRIOR_KEY]`, next to the
    progress record and under exactly the same save and probe-rollback
    mechanism. `cp["model"]` gains no tensor, so the one 18 GB checkpoint keeps
    loading with `strict=True` and never has to be rewritten from scratch.

    `mode` selects which of two heads exists, never both, because they answer
    different questions about different units, and one "accuracy" averaging them
    is the mistake that made the first reading unreadable:

      * `"best"` keeps a `DepthClassifier` over the tick menu: one tick BUDGET
        per input, predicted from the anchor state. That is a difficulty prior.
      * `"incremental"` keeps a `TickPolicy` over realised outcomes: one row per
        EXECUTED tick, read after the fact. It holds NO budget head at all.

    Neither mode decides whether to continue or stop, and the per-tick mode is
    not one decision away from being one: the trainer does not export the live
    cognitive state at the decided tick, so `_observe_ticks` measures outcomes
    and fits nothing, and says so in every event rather than substituting a proxy
    for the evidence it lacks.
    """

    def __init__(self, spec, labels, dim, *, device, extra=None):
        self.labels = labels
        self.dim = int(dim)
        self.device = device
        self.mode = str(spec.get("mode") or "best")
        self.hidden = max(1, int(spec.get("hidden") or DEPTH_CLASSIFIER_HIDDEN_DEFAULT))
        self.lr = float(spec.get("lr") or DEFAULT_DEPTH_CLASSIFIER_LR)
        self.every = max(1, int(
            spec.get("telemetry_every") or DEPTH_CLASSIFIER_TELEMETRY_DEFAULT))
        self.classifier = None
        self.tick_policy = None
        self.reborn = False
        self.updates = 0
        self.anchors_seen = 0
        self.labelled = 0
        self.decisions = 0
        self.improved = 0
        self.unfittable = 0
        self.inputs_missing = list(TICK_POLICY_INPUTS)
        # `adopt` ends in `_clear_window`, so the window accumulators are set up
        # there and not twice.
        self.adopt(extra or {})

    def adopt(self, extra):
        """(Re)bind to `extra`, so a probe rollback rewinds this instrument too."""
        payload = (extra or {}).get(DEPTH_PRIOR_KEY)
        if payload is None:
            # One-shot migration for the key rename. The live 18 GB checkpoint was
            # written under the retired name, and silently rebuilding the head
            # would throw away every anchor it had been shown for the sake of a
            # string. The instrument's own counters travel with it, so the
            # reading continues rather than restarting at zero.
            payload = (extra or {}).get(DEPTH_RETIRED_PLAN_KEY)
        snapshot = payload if isinstance(payload, dict) else None
        self.reborn = False
        counters = (snapshot or {}).get("counters")
        if snapshot is not None and snapshot.get("mode", "best") != self.mode:
            # The two modes label different questions off different evidence,
            # so a head trained for one means nothing to the other. Rebirth it
            # silent rather than let it answer the wrong question.
            snapshot, counters, self.reborn = None, None, True
        if self.mode == "incremental":
            self.classifier = None
            policy = restore_tick_policy(snapshot, device=self.device)
            if policy is None or policy.dim != self.dim:
                # Decision rows are built from the live cognitive state, so a
                # model that grew its state width cannot carry this head over.
                self.reborn = self.reborn or policy is not None
                policy = TickPolicy(self.dim, self.hidden, lr=self.lr).to(self.device)
            self.tick_policy = policy
        else:
            classifier = restore_depth_classifier(snapshot, device=self.device) \
                if snapshot is not None else None
            if classifier is not None and classifier.labels.ticks != self.labels.ticks:
                # Classes ARE the tick ladder, so a course that changed it cannot
                # carry this instrument forward. Rebirth it silent rather than
                # relabel a head that was trained against another menu.
                classifier, counters, self.reborn = None, None, True
            if classifier is None:
                classifier = DepthClassifier.for_ladder(
                    self.dim, self.hidden, labels=self.labels, lr=self.lr).to(self.device)
            self.classifier = classifier
        self.updates = int((counters or {}).get("updates") or 0)
        self.anchors_seen = int((counters or {}).get("anchors_seen") or 0)
        self.labelled = int((counters or {}).get("labelled") or 0)
        self.decisions = int((counters or {}).get("decisions") or 0)
        self.improved = int((counters or {}).get("improved") or 0)
        self.unfittable = int((counters or {}).get("unfittable") or 0)
        self._clear_window()

    def _clear_window(self):
        self.window_updates = 0
        self.window_anchors = 0
        self.window_correct = 0
        self.window_ticks = {}
        self.window_predicted = []
        self.window_truth = []
        self.window_decisions = 0
        self.window_improved = 0
        self.window_tick_total = {}
        self.window_tick_improved = {}
        self.window_policy_predicted = []
        self.window_policy_realised = []
        # Host-side counters for the prior-vs-quota budget comparison. They carry
        # no device tensor between updates, so a long telemetry window costs the
        # same memory as a short one.
        self.window_budget_value = {}

    def stash(self):
        """Everything the instrument is, as one `extra` payload."""
        payload = (self.classifier if self.classifier is not None
                   else self.tick_policy).snapshot()
        payload["mode"] = self.mode
        payload["counters"] = {
            "updates": self.updates,
            "anchors_seen": self.anchors_seen,
            "labelled": self.labelled,
            "decisions": self.decisions,
            "improved": self.improved,
            "unfittable": self.unfittable,
        }
        return payload

    def observe(self, depth_ce, anchor_states, ticks_used, *, tick_inputs=None):
        """One reasoning rollout's supervision, into this instrument only.

        `depth_ce` is `[n_depths, n_anchors]`, row i the readout after i ticks.
        In `best` mode `anchor_states` is the anchor state batch and the anchor
        is labelled once. In `incremental` mode it is deliberately ignored and
        `tick_inputs` carries the decision rows instead; see `_observe_ticks`.

        `ticks_used` is the budget the policy actually in force --
        `quota_floor_plus_predictive_uncertainty` -- spent on this rollout, and
        the prior mode reads it only to score its own prediction against that
        policy. It is a measurement of the policy, never an instruction to it.
        """
        if depth_ce.ndim != 2:
            raise ValueError("depth cross-entropy must be [n_depths, n_anchors]")
        self.updates += 1
        self.window_updates += 1
        key = str(int(ticks_used))
        self.window_ticks[key] = self.window_ticks.get(key, 0) + 1
        if self.mode == "incremental":
            return self._observe_ticks(depth_ce, tick_inputs)
        states = anchor_states.reshape(-1, self.dim)
        labels = depth_labels(depth_ce.t(), labels=self.labels).reshape(-1)
        keep = labels != NO_DEPTH_LABEL
        self.anchors_seen += int(labels.numel())
        self.labelled += int(keep.sum())
        self.window_anchors += int(labels.numel())
        states, truth = states[keep], labels[keep]
        predicted = self.classifier.predict(states)
        self.window_correct += int((predicted == truth).sum())
        self.window_predicted.append(predicted.cpu())
        self.window_truth.append(truth.cpu())
        # The headline reading. `predicted` is what the prior believed BEFORE it
        # was updated, on exactly the anchors the trainer spent `ticks_used` on,
        # so both sides of the comparison are scored on the same rollouts.
        accumulate_budget_value(self.window_budget_value, budget_value_counts(
            depth_ce.t()[keep], predicted, torch.full_like(predicted, int(ticks_used)),
            labels=self.labels))
        return self.classifier.step(states, truth)

    def _observe_ticks(self, depth_ce, tick_inputs):
        """Per-tick OUTCOMES from ONE rollout: did each executed tick help.

        This measures what ticks did. It does not decide whether to take the
        next one, and it is not a stop policy that has been switched off.

        `anchor_states` is not passed in and not used. It is the state AFTER the
        whole rollout, so a per-tick decision read from it would be steering the
        loop with a summary taken once the loop had already finished -- an
        outside-the-loop router wearing a policy's clothes. What a decision at
        tick t may read is the live continuous cognitive state at depth t-1, and
        `reasoning_logits` does not export that today; `tick_inputs` is where it
        would arrive, so until it does this mode measures outcomes and fits
        nothing, and says so in every event rather than quietly substituting a
        proxy for the evidence it is missing.

        `tick_inputs`, when supplied, is `[n_decisions, 2*dim+2]` in
        `TICK_POLICY_INPUTS` order and its rows are TICK-MAJOR, anchor-minor:
        every anchor's tick-1 row, then every anchor's tick-2 row, and so on.
        That is exactly the order the labels below are laid out in, so a row and
        its label cannot drift apart.
        """
        labels = per_tick_improved(depth_ce.t())
        n_anchors, n_depths = int(labels.shape[0]), int(labels.shape[1])
        if n_depths < 2:
            raise ValueError("incremental supervision needs at least one executed tick")
        # `depth_ce` arrives depth-major as `[n_depths, n_anchors]`; the target
        # helpers read depth-last, so transpose, then drop tick 0 (no previous
        # depth) and put ticks back on the first axis. Flattening that gives
        # TICK-MAJOR, anchor-minor order, which is the order `tick_inputs` rows
        # are declared in.
        rows = labels[:, 1:].t()
        flat = rows.reshape(-1)
        ticks = torch.arange(rows.shape[0], device=labels.device,
                             dtype=torch.long).repeat_interleave(n_anchors)
        total = torch.bincount(ticks[flat != NO_DEPTH_LABEL], minlength=rows.shape[0])
        helped = torch.bincount(ticks[flat == 1], minlength=rows.shape[0])
        # ONE device->host transfer per update, as the rest of this file does:
        # the per-tick denominators are needed for every event, so paying the
        # sync once for all of them beats paying it once per tick.
        counts = torch.cat([total, helped]).cpu().tolist()
        width = rows.shape[0]
        decisions_run = improved_run = 0
        for offset in range(width):
            decisions = int(counts[offset])
            helped_here = int(counts[width + offset])
            decisions_run += decisions
            improved_run += helped_here
            if not decisions:
                continue
            name = str(offset + 1)
            self.window_tick_total[name] = self.window_tick_total.get(name, 0) + decisions
            self.window_tick_improved[name] = self.window_tick_improved.get(name, 0) + helped_here
        self.window_decisions += decisions_run
        self.window_improved += improved_run
        self.decisions += decisions_run
        self.improved += improved_run
        # The realised outcome is recorded whether or not a policy existed to
        # predict it, so the base rate a policy would have to beat is on the same
        # rows and in the same window. Rows without a prediction are `NO_LABEL`
        # and `tick_policy_accuracy` drops them rather than scoring them.
        truth = flat[flat != NO_DEPTH_LABEL]
        if tick_inputs is None:
            self.inputs_missing = [name for name in TICK_POLICY_INPUTS if name != "ticks_done"]
            self.unfittable += 1
            self.window_policy_predicted.append(
                torch.full_like(truth, NO_DEPTH_LABEL))
            self.window_policy_realised.append(truth.cpu())
            return None
        self.inputs_missing = []
        features = torch.as_tensor(tick_inputs).detach()
        if features.ndim != 2 or features.shape[1] != self.tick_policy.input_width:
            raise ValueError(
                f"tick_inputs must be [n_decisions, {self.tick_policy.input_width}] "
                f"({len(TICK_POLICY_INPUTS)} declared inputs: {', '.join(TICK_POLICY_INPUTS)})")
        if features.shape[0] != int(flat.numel()):
            raise ValueError(
                f"tick_inputs has {features.shape[0]} rows but this rollout made "
                f"{int(flat.numel())} tick decisions")
        truth = flat.to(device=features.device)
        keep = truth != NO_DEPTH_LABEL
        features, truth = features[keep], truth[keep]
        self.window_policy_predicted.append(self.tick_policy.predict(features).cpu())
        self.window_policy_realised.append(truth.cpu())
        return self.tick_policy.step(features, truth)

    def due_event(self):
        """Telemetry fields for a `depth_classifier` event, or None off-cadence."""
        if self.window_updates < self.every:
            return None
        predicted = torch.cat(self.window_predicted) if self.window_predicted \
            else torch.zeros(0, dtype=torch.long)
        truth = torch.cat(self.window_truth) if self.window_truth \
            else torch.zeros(0, dtype=torch.long)
        report = {
            "instrument_schema": DEPTH_CLASSIFIER_SCHEMA,
            # Named `target_mode`, not `mode`: the envelope already spends
            # `mode` on language-vs-reasoning, and two meanings in one event
            # field is a collision waiting to be misread.
            "target_mode": self.mode,
            # The unit this event counts in, stated on every event because the
            # two modes report different denominators over different populations.
            # Nothing here is a continue/stop decision and neither field is named
            # as one, so a reading of this event cannot be quoted as a stop rate.
            **plan_mode_means(self.mode),
            "ladder": list(self.labels.ticks),
            "instrument_updates": self.updates,
            "anchors_seen": self.anchors_seen,
            "labelled": self.labelled,
            "unlabelled": self.anchors_seen - self.labelled,
            "telemetry_every": self.every,
            "window_rollouts": sum(self.window_ticks.values()),
            "window_anchors": self.window_anchors,
            "window_labelled": int(truth.numel()),
            "window_correct": self.window_correct,
            "ticks_used_histogram": dict(self.window_ticks),
            "rebirthed_on_ladder_change": self.reborn,
        }
        report["rolling_accuracy"] = (
            self.window_correct / int(truth.numel()) if int(truth.numel()) else None)
        if self.mode == "best":
            scores = depth_accuracy(predicted, truth, labels=self.labels)
            # The 32.6%-against-32.7% failure was an accuracy printed with no
            # baseline beside it, so the baseline travels with every reading.
            baseline = scores["majority_class_baseline"]
            # THE HEADLINE, and it comes first so a dashboard that reads the
            # leading field reads the comparison rather than the accuracy. The
            # majority class is still here, because it is what caught the one
            # fake result this instrument has produced.
            report.update(budget_value_report(self.window_budget_value,
                                              labels=self.labels))
            report["headline_metric"] = "prior_budget_value"
            report.update({
                "labelled_class_histogram": {
                    str(index): int(value) for index, value in enumerate(
                        torch.bincount(truth, minlength=self.labels.n_classes).tolist())
                },
                "predicted_class_histogram": {
                    str(index): int(value) for index, value in enumerate(
                        torch.bincount(predicted, minlength=self.labels.n_classes).tolist())
                },
                "per_class_accuracy": scores["per_class"],
                "majority_class": scores["majority_class"],
                "majority_class_baseline": baseline,
                "lift_over_majority": (
                    report["rolling_accuracy"] - baseline
                    if baseline is not None and report["rolling_accuracy"] is not None else None),
                "accuracy_is_the_second_opinion": True,
                "prior_steps": int(self.classifier.steps),
            })
        else:
            policy_predicted = torch.cat(self.window_policy_predicted) \
                if self.window_policy_predicted else torch.zeros(0, dtype=torch.long)
            policy_realised = torch.cat(self.window_policy_realised) \
                if self.window_policy_realised else torch.zeros(0, dtype=torch.long)
            scores = tick_policy_accuracy(policy_predicted, policy_realised)
            base_rate = scores["improvement_base_rate"]
            report.update({
                "tick_policy_inputs": list(TICK_POLICY_INPUTS),
                "tick_policy_inputs_missing": list(self.inputs_missing),
                "tick_policy_steps": int(self.tick_policy.steps),
                "window_decisions": self.window_decisions,
                "window_improved": self.window_improved,
                "realised_improvement_base_rate": base_rate,
                "always_stop_accuracy": scores["always_stop_accuracy"],
                "always_continue_accuracy": scores["always_continue_accuracy"],
                "tick_policy_scores": scores,
                "decisions_seen": self.decisions,
                "improved_seen": self.improved,
                "rollouts_without_decision_inputs": self.unfittable,
                # Per tick, not per budget: this is the benefit peak and the
                # cliff -- 54.3% at tick 1 decaying to 28.9% at tick 8 on the
                # live checkpoint -- measured on training rollouts rather than
                # read off a validation snapshot of the whole model. It is the
                # measurement that located the peak, and it is a measurement of
                # what ticks did, not a decision about whether to take the next.
                "realised_improvement_by_tick": {
                    tick: {
                        "decisions": self.window_tick_total[tick],
                        "improved": self.window_tick_improved.get(tick, 0),
                        "rate": (self.window_tick_improved.get(tick, 0)
                                 / self.window_tick_total[tick]),
                    }
                    for tick in sorted(self.window_tick_total, key=int)
                },
            })
        self._clear_window()
        return report


def reasoning_update_with_depth_instrument(
    output, tokens, *, protect_early: float, ticks: int, probe=None,
    anytime_margin: float = 0.15, anytime_weight: float = 0.0,
    stop_weight: float = 0.0,
) -> torch.Tensor:
    """The Foundation reasoning loss for one rollout, plus the opt-in instrument.

    `probe is None` -- the plan key absent or false -- is the ordinary path and
    adds nothing to it: `collect_depth_ce` stays False, so the loss function
    neither retains nor synchronises the depth matrix. When `probe` exists the
    instrument receives already-detached numbers and detached anchor states,
    updates itself with its own optimiser, and returns nothing that this loss
    or the model's optimiser could pick up.
    """
    from .block_lm import multi_depth_reasoning_loss

    base_loss, stats = multi_depth_reasoning_loss(
        output, tokens, protect_early=protect_early, record_stats=False,
        collect_depth_ce=probe is not None,
        anytime_margin=anytime_margin, anytime_weight=anytime_weight,
        stop_weight=stop_weight,
    )
    if probe is not None:
        probe.observe(stats.pop("depth_ce"), output["state"], ticks)
    return base_loss


def train_segment(plan, source, target, *, peak, limit, precision=None):
    from .train_block import _to_device, dense_lm_streamed_backward, dense_lm_chunk_tokens
    from .block_lm import causal_rejection_reasoning_loss
    from .checkpoint import build_ckpt, save_ckpt
    from .learning_stages import LearningStage, stamp_stage, validate_checkpoint_contract
    from .train_telemetry import TrainingTelemetry, gradient_measurement
    from .lr_efficiency import (
        LREfficiency,
        MIN_EFFECTIVE_LR,
        MAX_EFFECTIVE_LR,
        FOUNDATION_SCHEMA,
        controller_contract_identity,
    )

    corpus, arrays = corpus_assets(plan)
    domains = corpus["val_blocks_interleaved_across"]
    rows = len(arrays["train"])
    curriculum_spec = plan.get("domain_curriculum")
    fixed_sampling = plan.get("domain_sampling_weights")
    domain_ranges = curriculum_domain_ranges(corpus) if (curriculum_spec or fixed_sampling) else None
    model, optimizer, rng, device, checkpoint = load_runtime(source, plan)
    extra = dict(checkpoint.get("extra") or {})
    if validate_checkpoint_contract(extra) is not LearningStage.FOUNDATION_PRETRAINING:
        raise ValueError("Foundation training may resume only the Foundation stage")
    extra = stamp_stage(extra, LearningStage.FOUNDATION_PRETRAINING)
    past = extra.get("clean_pretraining") or {}
    inherited_base_lr = handoff_base_learning_rate(past, optimizer.param_groups[0]["lr"])
    course_transition = False
    if past and (
        past["corpus_id"] != corpus["corpus_id"]
        or past["plan_identity"] != plan_identity(plan)
    ):
        confirmation = extra.get("pretraining_confirmation") or {}
        normal_handoff = (
            past.get("status") in ("course_complete", "course_retired")
            and confirmation.get("capability_guard_passed") is True
        )
        recovery_handoff = (
            plan.get("course_mode") == "capability_recovery"
            and plan.get("recovery_competencies")
            and (
                (past.get("status") == "complete_confirmation_guard_failed"
                 and confirmation.get("capability_guard_passed") is False)
                or (
                    past.get("status") == "structural_recovery_handoff"
                    and plan.get("recovery_event_identity")
                    == past.get("structural_recovery_event_identity")
                )
                or (
                    past.get("status") == "dynamics_repair_handoff"
                    and plan.get("dynamics_repair_resume_identity")
                    == past.get("dynamics_repair_resume_identity")
                )
            )
        )
        legitimate_handoff = (
            (normal_handoff or recovery_handoff)
            and plan.get("predecessor_plan_identity") == past.get("plan_identity")
            and plan.get("predecessor_corpus_id") == past.get("corpus_id")
        )
        if not legitimate_handoff:
            raise ValueError("pretraining data or course identity changed during exact resume")
        history = list(extra.get("foundation_courses") or ())
        history.append({
            "course_number": int(plan.get("course_number", 1)) - 1,
            "plan_identity": past["plan_identity"],
            "corpus_id": past["corpus_id"],
            "status": past["status"],
            "cursor": int(past["cursor"]),
            "language_blocks": int(past["language_blocks"]),
            "global_step": int(checkpoint["global_step"]),
            "final_ppl": (past.get("last_validation") or {}).get("ppl"),
            "confirmation_ppl": ((confirmation.get("final") or {}).get("ppl")),
        })
        extra["foundation_courses"] = history
        extra.pop("pretraining_confirmation", None)
        past = {}
        course_transition = True

    cursor = int(past.get("cursor", 0))
    language = int(past.get("language_blocks", 0))
    gate_floor = float(model.config.growth_gate)
    cognitive_gate_floor = float(model.config.cognitive_growth_gate)
    if course_transition and plan.get("cognitive_gate_start") is not None:
        requested_gate = float(plan["cognitive_gate_start"])
        if requested_gate > cognitive_gate_floor:
            raise ValueError("structural recovery cannot increase the inherited cognitive gate")
        model.set_cognitive_growth_gate(requested_gate)
        cognitive_gate_floor = requested_gate
    gate_control_spec = plan.get("cognitive_gate_control")
    gate_control_state = None
    if gate_control_spec is not None and gate_control_spec.get("mode") == "full_exposure":
        # Full-exposure recovery intentionally trains the inherited shared F with
        # all added cognitive capacity active.  It has no admission/rollback gate:
        # the successor course's own frozen baseline is measured at gate=1.0.
        model.set_cognitive_growth_gate(1.0)
        cognitive_gate_floor = 1.0
    elif gate_control_spec is not None:
        from .dynamics_repair import (
            depth_guard,
            cognitive_probe_evidence,
            cognitive_training_gate,
            cognitive_ramp_updates,
            cognitive_cost_budget_updates,
            cognitive_commit_can_chain,
            cognitive_retry_step,
            start_cognitive_training_probe,
            advance_cognitive_training_probe,
        )
        saved_gate_control = past.get("cognitive_gate_control_state")
        if saved_gate_control:
            gate_control_state = copy.deepcopy(saved_gate_control)
            approved_gate = float(gate_control_state["approved_gate"])
            previous_gate = float(gate_control_state["previous_gate"])
            if not (
                0.0 <= previous_gate <= approved_gate <= 1.0
                and type(gate_control_state.get("healthy_windows")) is int
                and int(gate_control_state["healthy_windows"]) >= 0
            ):
                raise ValueError("invalid persisted cognitive gate controller state")
        else:
            approved_gate = float(model.config.cognitive_growth_gate)
            gate_control_state = {
                "approved_gate": approved_gate,
                "previous_gate": cognitive_gate_fallback_candidate(approved_gate, plan),
                "healthy_windows": 0,
                "rejected_probes": 0,
            }
        gate_control_state.setdefault('probe_step', min(1./32, float(gate_control_spec['step'])))
        gate_control_state.setdefault('approved_history', sorted(set([
            float(gate_control_state['previous_gate']), float(gate_control_state['approved_gate'])])))
        gate_control_state.setdefault('training_probe', None)
        if gate_control_state.get('probe_policy') != 'cost_aware_ramp_v4':
            if gate_control_state.get('training_probe') is not None:
                raise ValueError('cannot migrate an unknown active cognitive probe policy')
            # Preserve learned backoff from v2, but retire uneconomical sub-1/256
            # retries.  Do not reset to 1/32 because prior trained evidence may
            # already have proved that such a jump wastes GPU time.
            gate_control_state['probe_step'] = max(
                1./256,
                min(float(gate_control_spec['step']), float(gate_control_state['probe_step'])),
            )
            gate_control_state['healthy_windows'] = max(
                0, int(gate_control_spec['healthy_windows']) - 1
            )
            gate_control_state['probe_policy'] = 'cost_aware_ramp_v4'
        active_cognitive_probe = gate_control_state.get('training_probe')
        model.set_cognitive_growth_gate(float(
            cognitive_training_gate(active_cognitive_probe, cursor) if active_cognitive_probe
            else gate_control_state["approved_gate"]
        ))
    repair_spec = plan.get("dynamics_repair_control")
    repair_state = (copy.deepcopy(past.get("dynamics_repair_state") or plan.get("dynamics_repair_state_start"))
                    if repair_spec else None)
    if repair_spec:
        from .dynamics_repair import (next_repair_probe, repair_is_active, advance_repair,
                                      set_repair_exposure, depth_guard)
        if repair_state is None:
            raise ValueError("dynamics repair lacks persisted controller state")
        for component, value in repair_state["exposure"].items():
            set_repair_exposure(model, component, value)
    transition = past.get("lr_transition")
    inherited_effective_lr = (inherited_base_lr if course_transition
                             else float(optimizer.param_groups[0]["lr"]))
    if course_transition:
        target_start_lr = float(plan.get("course_start_lr", inherited_effective_lr))
        if abs(target_start_lr - inherited_effective_lr) > 1e-15:
            transition = {
                "start_language_blocks": 0,
                "from_lr": inherited_effective_lr,
                "target_peak": target_start_lr,
                "ramp_language_blocks": 256,
            }
    elif peak != float(past.get("selected_lr", peak)):
        transition = {
            "start_language_blocks": language,
            "from_lr": inherited_effective_lr,
            "target_peak": peak,
            "ramp_language_blocks": 256,
        }
    step = int(checkpoint["global_step"])
    seen = int(checkpoint["seen_tokens"])
    del checkpoint
    gc.collect()

    clocks = dict(past.get("clocks") or {"training": 0.0, "validation": 0.0, "persistence": 0.0})
    segment_seconds = 0.0
    limit = min(limit, total_updates(rows, plan["language_ratio"], plan["epochs"]) - cursor)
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
    baseline = evaluate(
        model,
        arrays["dev"],
        device,
        plan,
        validation_identity,
        domains,
        plan["validation_blocks"],
    )
    clocks["validation"] += baseline["seconds"]
    saved_reference = past.get("baseline_development")
    reference = (
        saved_reference
        if saved_reference and saved_reference.get("identity") == baseline["identity"]
        else baseline
    )
    if repair_state is not None and repair_state.get('reference') is None:
        repair_state['reference'] = copy.deepcopy(baseline)
        repair_state['last_good_exposure'] = copy.deepcopy(repair_state['exposure'])

    birth_path = WORK / "birth_validation.json"
    birth = read(birth_path) if birth_path.exists() else {}
    if birth and birth.get("plan_identity") != plan_identity(plan):
        if course_transition:
            birth = {}
        else:
            raise ValueError("birth validation course identity changed")
    confirmation_identity = (
        corpus["confirmation_sha256"]
        + ":all:"
        + str(plan["validation_tokens"])
        + ":d"
        + ",".join(str(item) for item in plan["validation_reasoning_depths"])
        + ":a"
        + str(plan["validation_reasoning_anchors"])
    )
    birth_contract_changed = bool(
        birth
        and (
            (birth.get("development") or {}).get("identity") != baseline["identity"]
            or (birth.get("confirmation") or {}).get("identity") != confirmation_identity
        )
    )
    baseline_confirmation = past.get("baseline_confirmation") or birth.get("confirmation")
    if (
        baseline_confirmation is None
        or baseline_confirmation.get("identity") != confirmation_identity
    ):
        baseline_confirmation = evaluate(
            model,
            arrays["confirm"],
            device,
            plan,
            confirmation_identity,
            domains,
        )
        clocks["validation"] += baseline_confirmation["seconds"]
    if course_transition or not birth or birth_contract_changed:
        write(
            birth_path,
            {
                "schema": "brain3-foundation-course-birth/v2",
                "course_number": int(plan.get("course_number", 1)),
                "plan_identity": plan_identity(plan),
                "corpus_id": corpus["corpus_id"],
                "development": baseline,
                "confirmation": baseline_confirmation,
            },
        )

    if gate_control_state is not None:
        gate_control_state.setdefault('reference', copy.deepcopy(past.get('last_validation') or baseline))

    telemetry = TrainingTelemetry(
        plan["telemetry"],
        run="clean_pretraining",
        checkpoint=target,
        corpus_id=corpus["corpus_id"],
        train_path=Path(plan["corpus"]) / "train_blocks.npy",
        val_path=Path(plan["corpus"]) / "val_blocks.npy",
        initial_step=step,
        model_dim=model.config.dim,
        seed=plan["seed"],
    )

    previous_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda *_: (WORK / "stop_requested").touch())
    order_epoch = None
    order = None
    default_sampling_phase = "fixed" if fixed_sampling is not None else "priority"
    curriculum_state = dict(past.get("domain_curriculum_state") or {
        "phase": default_sampling_phase, "release_streak": 0, "phase_start_language_blocks": 0,
    })
    if plan.get("domain_curriculum"):
        priority = plan["domain_curriculum"]["priority_domain"] + "_core"
        curriculum_state.setdefault("priority_reference_ce", math.log(baseline["competency_ppl"][priority]))
    done = 0
    reason = "bounded_pause"
    final = baseline
    bad_windows = int(past.get("bad_windows", 0))
    finite = True
    durable_cursor = cursor
    last_probe = past.get("last_probe") or {
        "training_seconds": clocks["training"],
        "language_ce": baseline["language_ce"],
    }
    rejected_updates = int(past.get("rejected_updates", 0))
    rejected_training_seconds = float(past.get("rejected_training_seconds", 0.0))
    objective_identity = foundation_objective_identity(plan)
    objective_domains = curriculum_objective_weights(plan, curriculum_state, domains)
    lr_contract = controller_contract_identity(objective_identity, baseline["identity"], peak, objective_domains)
    saved_controller = past.get("adaptive_lr") if peak == float(past.get("selected_lr", peak)) else None
    if saved_controller:
        adaptive = LREfficiency.restore(saved_controller, contract_identity=lr_contract)
    else:
        effective_lr = float(optimizer.param_groups[0]["lr"])
        if not math.isfinite(effective_lr) or effective_lr <= 0:
            raise ValueError("invalid effective LR for current controller")
        controller_start_lr = (
            float(plan.get("course_start_lr", effective_lr))
            if course_transition
            else effective_lr
        )
        factor = max(
            MIN_EFFECTIVE_LR / peak,
            min(MAX_EFFECTIVE_LR / peak, controller_start_lr / peak),
        )
        adaptive = LREfficiency(
            contract_identity=lr_contract,
            profile="foundation",
            current_factor=factor,
            stable_factor=factor,
            nominal_lr=peak,
            cooldown_windows=2,
            domain_weights=objective_domains,
            depth_weights=dict(plan.get("lr_depth_weights") or {}),
        )
    time_priority_lr = (plan.get("cognitive_gate_control") or {}).get("mode") == "full_exposure"
    if adaptive.domain_weights != objective_domains:
        raise ValueError("LR objective weights differ from the current curriculum phase")
    if adaptive.profile != "foundation":
        raise ValueError("invalid Foundation LR controller")
    if adaptive.last_canary is None:
        adaptive.observe(baseline, unix=clocks["training"], cursor=cursor, stage="foundation", time_priority=time_priority_lr)
    elif not adaptive.last_canary.get("per_block_ce"):
        adaptive.last_canary = baseline
        adaptive.last_cursor = cursor
        adaptive.last_unix = clocks["training"]
        adaptive.bad_windows = 0
        if adaptive.probe:
            adaptive.probe["origin_canary"] = baseline
    time_priority_normalized = adaptive.normalize_time_priority_state(baseline) if time_priority_lr else None
    if time_priority_normalized:
        telemetry.log("lr_time_priority_state_normalized", global_step=step, cursor=cursor,
                      nominal_lr=peak, **time_priority_normalized)
    time_priority_catchup = adaptive.apply_time_priority_backlog() if time_priority_lr else None
    if time_priority_catchup:
        telemetry.log("lr_time_priority_catchup", global_step=step, cursor=cursor,
                      nominal_lr=peak, **time_priority_catchup)
    telemetry.log(
        "lr_policy",
        global_step=step,
        cursor=cursor,
        policy="foundation_validation_speed",
        nominal_lr=peak,
        next_peak_lr=adaptive.learning_rate(peak, stage="foundation"),
        rule=adaptive.rule,
        factor=adaptive.factor,
        eval_every=plan["eval_every"],
        minimum_effective_lr=MIN_EFFECTIVE_LR,
        maximum_effective_lr=MAX_EFFECTIVE_LR,
        objective_weights=plan.get("lr_depth_weights") or LR_OBJECTIVE_WEIGHTS,
        objective_domain_weights=objective_domains,
        objective_identity=objective_identity,
        controller_contract_identity=lr_contract,
        clock="active_training_seconds",
        controller=adaptive.snapshot(),
        time_priority=time_priority_lr,
        precision=precision,
    )
    depth_spec = depth_instrument_plan(plan)
    depth_probe = DepthInstrument(
        depth_spec, DepthLabel(tuple(plan["reasoning_adaptive_ticks"])),
        model.config.dim, device=device, extra=extra,
    ) if depth_spec is not None else None

    # Contrastive binding: opt-in, and absent costs nothing -- no inventory is
    # built, no tokenizer is opened, no tensor is allocated.  The inventory is
    # validated at construction, so a plan that enables this cannot start on a
    # set whose frequency shortcut would score well.
    binding = contrastive_binding_plan(plan)
    binding_inventory = None
    binding_supply = None
    binding_encode = None
    binding_pad_id = None
    if binding is not None:
        from tokenizers import Tokenizer as _Tokenizer

        from .binding_train import BindingBlock, binding_loss, build_block
        from .contrastive_binding import validate as _validate_binding

        _validate_binding()
        from .contrastive_binding import build_inventory as build_binding_inventory

        _active_tokenizer = _Tokenizer.from_file(plan["tokenizer"])
        # `.encode` returns an Encoding object; the packer wants plain ids,
        # and the missing `.ids` here surfaced as a TypeError on the very
        # first binding step of the first course that enabled it.
        binding_encode = (
            lambda text: _active_tokenizer.encode(
                text, add_special_tokens=False).ids
        )
        binding_pad_id = _active_tokenizer.token_to_id("<|endoftext|>")
        if binding_pad_id is None:
            binding_pad_id = 0
        if binding["supply"] == BINDING_SUPPLY_UNBOUNDED:
            # Seeded from the plan identity, so the course's whole item stream
            # is a pure function of one integer and can be replayed exactly.
            # With a finite inventory the run's evidence is the sealed set and
            # replay is free; with an unbounded stream the run's evidence *is*
            # the stream, so an unreplayable stream would make the run's own
            # result impossible to re-examine.
            from .binding_supply import BindingSupply as _BindingSupply

            binding_supply = _BindingSupply(
                seed=int(plan_identity(plan)[:16], 16),
                encode=binding_encode,
            )
        else:
            binding_inventory = build_binding_inventory()

    consolidation = None
    replay = None
    next_birth_cursor = 0
    birth_count = 0
    withdrawal_fraction = 0.0
    if binding is not None:
        from .consolidation import ReplayBuffer

        consolidation = dict(CONSOLIDATION)
        replay = ReplayBuffer(capacity=consolidation["replay_capacity"])
        next_birth_cursor = int(cursor) + int(consolidation["every_steps"])

    def persist():
        nonlocal extra, durable_cursor
        if adaptive.rollback_pending or (
            adaptive.probe and cursor != adaptive.probe["origin_cursor"]
        ):
            raise RuntimeError("unaccepted LR probe must not overwrite its durable origin")
        repair_probe = (repair_state or {}).get('training_probe')
        if repair_probe and cursor != int(repair_probe['origin_cursor']):
            raise RuntimeError("unaccepted dynamics probe must not overwrite its durable origin")
        cognitive_probe = (gate_control_state or {}).get('training_probe')
        if cognitive_probe and cursor != int(cognitive_probe['origin_cursor']):
            raise RuntimeError("unaccepted cognitive probe must not overwrite its durable origin")
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        if psutil.virtual_memory().available < plan["min_available_ram_gib"] * 2**30:
            raise RuntimeError("insufficient RAM for checkpoint staging; current checkpoint preserved")
        started = time.perf_counter()
        state_progress = {
            "corpus_id": corpus["corpus_id"],
            "plan_identity": plan_identity(plan),
            "cursor": cursor,
            "language_blocks": language,
            "baseline_development": reference,
            "baseline_confirmation": baseline_confirmation,
            "selected_lr": peak,
            "lr_control": LR_CONTROL,
            "clocks": dict(clocks),
            "last_validation": final,
            "status": reason,
            "bad_windows": bad_windows,
            "last_probe": last_probe,
            "lr_transition": transition,
            "rejected_updates": rejected_updates,
            "rejected_training_seconds": rejected_training_seconds,
            "adaptive_lr": adaptive.snapshot(),
            "domain_curriculum_state": dict(curriculum_state),
            "dynamics_repair_state": copy.deepcopy(repair_state),
            "cognitive_gate_control_state": (
                copy.deepcopy(gate_control_state) if gate_control_state is not None else None
            ),
        }
        if depth_probe is not None:
            # The instrument rides the same transactional rollback as the rest of
            # `extra`: a rejected LR, dynamics-repair or cognitive probe restores
            # `extra` from its durable origin and re-adopts the classifier with
            # it, so a harmful probe rewinds this diagnostic's own training
            # history too.  That is the accepted cost of borrowing the proven
            # transaction rather than inventing a second one for a side
            # instrument; it is not a bug and must not be "fixed" later by
            # letting the classifier survive a rollback the weights did not.
            extra[DEPTH_PRIOR_KEY] = depth_probe.stash()
        extra["clean_pretraining"] = state_progress
        extra = stamp_stage(extra, LearningStage.FOUNDATION_PRETRAINING)
        state = build_ckpt(
            model,
            optimizer,
            config=model.config,
            global_step=step,
            seen_tokens=seen,
            epoch=cursor // total_updates(rows, plan["language_ratio"]),
            shard=0,
            block_offset=cursor,
            tokenizer_path=plan["tokenizer"],
            data_rng=rng,
            extra=extra,
            copy_tensors=False,
        )
        state["extra"]["clean_pretraining"]["clocks"]["persistence"] += (
            time.perf_counter() - started
        )
        save_ckpt(state, str(target), stream_tensors=True)
        elapsed = time.perf_counter() - started
        clocks["persistence"] += elapsed
        durable_cursor = cursor
        del state
        gc.collect()
        telemetry.log(
            "checkpoint",
            global_step=step,
            cursor=cursor,
            language_blocks=language,
            save_seconds=elapsed,
            clock_totals=clocks,
            growth_gate=model.config.growth_gate,
            cognitive_growth_gate=model.config.cognitive_growth_gate,
                    mismatch_full_weight=model.config.mismatch_full_weight,
                    address_repair_gate=model.config.address_repair_gate,
            optimizer_parameter_states=len(optimizer.state),
            checkpoint=str(target),
        )

    def rollback_repair_probe():
        nonlocal cursor, language, step, seen, extra, final, bad_windows, last_probe, done
        nonlocal rejected_updates, rejected_training_seconds
        nonlocal curriculum_state, order_epoch, gate_control_state, repair_state, adaptive
        origin = (repair_state or {}).get('training_probe')
        if not origin:
            raise ValueError('dynamics rollback requested without active training probe')
        abandoned = cursor - int(origin['origin_cursor'])
        started = time.perf_counter()
        restored = restore_repair_probe_origin(
            model, optimizer, rng, target,
            expected_cursor=int(origin['origin_cursor']), corpus_id=corpus['corpus_id'])
        progress = restored['progress']
        restored_repair = copy.deepcopy(progress['dynamics_repair_state'])
        restored_origin = restored_repair['training_probe']
        for component, value in restored_origin['origin_exposure'].items():
            set_repair_exposure(model, component, value)
        restored_repair.update(
            exposure=copy.deepcopy(restored_origin['origin_exposure']),
            last_good_exposure=copy.deepcopy(restored_origin['origin_exposure']),
            healthy_windows=0,
            probe_step=max(1./1024, float(restored_origin['probe_step'])/2.),
            rollback_backoff_applied=True,
            training_probe=None,
        )
        repair_state = restored_repair
        curriculum_state = dict(progress.get('domain_curriculum_state') or {
            'phase': default_sampling_phase, 'release_streak': 0, 'phase_start_language_blocks': 0})
        if gate_control_spec is not None:
            gate_control_state = dict(progress['cognitive_gate_control_state'])
            model.set_cognitive_growth_gate(float(gate_control_state['approved_gate']))
        order_epoch = None
        discarded_seconds = max(0.0, clocks['training'] - progress['clocks']['training'])
        rejected_updates += abandoned
        rejected_training_seconds += discarded_seconds
        done -= abandoned
        cursor = progress['cursor']
        language = progress['language_blocks']
        step = restored['global_step']
        seen = restored['seen_tokens']
        extra = restored['extra']
        if depth_probe is not None:
            depth_probe.adopt(extra)
        final = restored_origin['origin_canary']
        bad_windows = progress['bad_windows']
        adaptive = LREfficiency.restore(progress['adaptive_lr'], contract_identity=lr_contract)
        last_probe = {'training_seconds': clocks['training'], 'language_ce': final['language_ce']}
        clocks['persistence'] += time.perf_counter() - started
        telemetry.log('dynamics_repair_training_probe_rollback', global_step=step, cursor=cursor,
                      component=restored_origin['component'], candidate=restored_origin['candidate'],
                      exposure=repair_state['exposure'], abandoned_updates=abandoned,
                      discarded_training_seconds=discarded_seconds,
                      weights_optimizer_cursor_rng_restored=True, clock_totals=clocks)
        persist()

    def rollback_cognitive_probe():
        nonlocal cursor, language, step, seen, extra, final, bad_windows, last_probe, done
        nonlocal rejected_updates, rejected_training_seconds
        nonlocal curriculum_state, order_epoch, gate_control_state, repair_state, adaptive
        origin = (gate_control_state or {}).get('training_probe')
        if not origin:
            raise ValueError('cognitive rollback requested without active training probe')
        projected = origin.get('projected_total_updates')
        abandoned = cursor - int(origin['origin_cursor'])
        started = time.perf_counter()
        restored = restore_cognitive_probe_origin(
            model, optimizer, rng, target,
            expected_cursor=int(origin['origin_cursor']), corpus_id=corpus['corpus_id'])
        progress = restored['progress']
        restored_gate = copy.deepcopy(progress['cognitive_gate_control_state'])
        restored_origin = restored_gate.get('training_probe')
        if not restored_origin:
            raise ValueError('durable cognitive probe origin lacks transaction state')
        gate_limit = float((repair_spec or {}).get('depth_ce_guard', .025))
        catastrophe_limit = max(.10, gate_limit * 4.)
        retry_step = cognitive_retry_step(
            origin,
            catastrophe_limit=catastrophe_limit,
            min_step=1./256,
        )
        rejected_probes = int(restored_gate.get('rejected_probes', 0)) + 1
        restored_gate.update(
            approved_gate=float(restored_origin['origin_gate']),
            healthy_windows=(
                0 if retry_step <= 1./256 + 1e-12 and rejected_probes >= 2
                else max(0, int(gate_control_spec['healthy_windows']) - 1)
            ),
            probe_step=retry_step,
            training_probe=None,
            rejected_probes=rejected_probes,
        )
        gate_control_state = restored_gate
        model.set_cognitive_growth_gate(float(restored_origin['origin_gate']))
        if repair_spec:
            repair_state = copy.deepcopy(progress['dynamics_repair_state'])
            for component, value in repair_state['exposure'].items():
                set_repair_exposure(model, component, value)
        curriculum_state = dict(progress.get('domain_curriculum_state') or {
            'phase': default_sampling_phase, 'release_streak': 0, 'phase_start_language_blocks': 0})
        order_epoch = None
        discarded_seconds = max(0.0, clocks['training'] - progress['clocks']['training'])
        rejected_updates += abandoned
        rejected_training_seconds += discarded_seconds
        done -= abandoned
        cursor = progress['cursor']
        language = progress['language_blocks']
        step = restored['global_step']
        seen = restored['seen_tokens']
        extra = restored['extra']
        if depth_probe is not None:
            depth_probe.adopt(extra)
        final = copy.deepcopy(restored_origin['origin_canary'])
        bad_windows = progress['bad_windows']
        adaptive = LREfficiency.restore(progress['adaptive_lr'], contract_identity=lr_contract)
        last_probe = {'training_seconds': clocks['training'], 'language_ce': final['language_ce']}
        clocks['persistence'] += time.perf_counter() - started
        telemetry.log(
            'cognitive_gate_training_probe_rollback', global_step=step, cursor=cursor,
            from_gate=restored_origin['candidate_gate'], to_gate=restored_origin['origin_gate'],
            probe_step=restored_origin['probe_step'], abandoned_updates=abandoned,
            next_probe_step=retry_step,
            projected_total_updates=projected,
            discarded_training_seconds=discarded_seconds,
            weights_optimizer_cursor_rng_restored=True, clock_totals=clocks,
        )
        persist()

    def rollback_probe():
        nonlocal cursor, language, step, seen, extra, final, bad_windows, last_probe, done
        nonlocal rejected_updates, rejected_training_seconds
        nonlocal curriculum_state, order_epoch, gate_control_state, repair_state
        origin = adaptive.rollback_pending
        abandoned = cursor - origin["origin_cursor"]
        started = time.perf_counter()
        restored = restore_probe_origin(
            model,
            optimizer,
            rng,
            target,
            expected_cursor=origin["origin_cursor"],
            corpus_id=corpus["corpus_id"],
        )
        progress = restored["progress"]
        curriculum_state = dict(progress.get("domain_curriculum_state") or {
            "phase": default_sampling_phase, "release_streak": 0, "phase_start_language_blocks": 0,
        })
        if gate_control_spec is not None and gate_control_spec.get("mode") == "heldout_probe":
            restored_gate_state = progress.get("cognitive_gate_control_state")
            if not restored_gate_state:
                raise ValueError("LR rollback origin lacks cognitive gate controller state")
            gate_control_state = dict(restored_gate_state)
            model.set_cognitive_growth_gate(float(gate_control_state["approved_gate"]))
        elif gate_control_spec is not None and gate_control_spec.get("mode") == "full_exposure":
            gate_control_state = None
            model.set_cognitive_growth_gate(1.0)
        if repair_spec:
            repair_state = copy.deepcopy(progress["dynamics_repair_state"])
            for component, value in repair_state["exposure"].items():
                set_repair_exposure(model, component, value)
        order_epoch = None
        discarded_seconds = max(0.0, clocks["training"] - progress["clocks"]["training"])
        rejected_updates += abandoned
        rejected_training_seconds += discarded_seconds
        done -= abandoned
        cursor = progress["cursor"]
        language = progress["language_blocks"]
        step = restored["global_step"]
        seen = restored["seen_tokens"]
        extra = restored["extra"]
        if depth_probe is not None:
            depth_probe.adopt(extra)
        final = origin["origin_canary"]
        bad_windows = progress["bad_windows"]
        adaptive.complete_rollback(cursor=cursor, training_seconds=clocks["training"])
        last_probe = {
            "training_seconds": clocks["training"],
            "language_ce": final["language_ce"],
        }
        clocks["persistence"] += time.perf_counter() - started
        telemetry.log(
            "start",
            initial_step=step,
            checkpoint=str(target),
            model_dim=model.config.dim,
            resume_reason="lr_probe_origin_restored",
            corpus_id=corpus["corpus_id"],
        )
        telemetry.log(
            "lr_probe_rollback",
            global_step=step,
            cursor=cursor,
            language_blocks=language,
            lr=adaptive.learning_rate(peak, stage="foundation"),
            growth_gate=model.config.growth_gate,
            cognitive_growth_gate=model.config.cognitive_growth_gate,
                    mismatch_full_weight=model.config.mismatch_full_weight,
                    address_repair_gate=model.config.address_repair_gate,
            abandoned_updates=abandoned,
            discarded_training_seconds=discarded_seconds,
            weights_optimizer_cursor_rng_restored=True,
            clock_totals=clocks,
        )
        persist()

    try:
        model.train()
        while done < limit:
            if (WORK / "stop_requested").exists():
                reason = "user_pause"
                break
            if psutil.virtual_memory().available < plan["min_available_ram_gib"] * 2**30:
                reason = "resource_pause"
                break

            epoch, row, kind = update_slot(cursor, rows, plan["language_ratio"])
            order_key = (epoch, curriculum_state["phase"])
            if order_key != order_epoch:
                if fixed_sampling is not None:
                    order = curriculum_epoch_order(
                        domain_ranges, fixed_sampling, plan["seed"] + epoch
                    )
                elif curriculum_spec:
                    weight_key = "priority_weights" if curriculum_state["phase"] == "priority" else "balanced_weights"
                    order = curriculum_epoch_order(
                        domain_ranges, curriculum_spec[weight_key],
                        plan["seed"] + epoch + (100000 if curriculum_state["phase"] == "balanced" else 0),
                    )
                else:
                    order = np.random.default_rng(plan["seed"] + epoch).permutation(rows)
                order_epoch = order_key
            row = int(order[row])
            domain = curriculum_domain(row, domain_ranges) if domain_ranges else None
            started = time.perf_counter()
            x = _to_device(arrays["train"][row:row + 1], device)
            optimizer.zero_grad(set_to_none=True)
            next_language = language + int(kind == "language")
            model.set_growth_gate(max(gate_floor, min(1.0, next_language / plan["gate_blocks"])))
            if model.config.cognitive_expansion_blocks:
                if gate_control_state is not None:
                    cognitive_probe = gate_control_state.get('training_probe')
                    model.set_cognitive_growth_gate(float(
                        cognitive_training_gate(cognitive_probe, cursor) if cognitive_probe
                        else gate_control_state["approved_gate"]
                    ))
                else:
                    model.set_cognitive_growth_gate(
                        cognitive_growth_gate(next_language, plan, cognitive_gate_floor)
                    )
            adaptive_peak = (
                adaptive.learning_rate(peak, stage="foundation")
                * finishing_lr_multiplier(plan, cursor)
            )
            rate = learning_rate(
                max(0, next_language - 1),
                adaptive_peak,
                plan,
            )
            if transition:
                blend = min(
                    1.0,
                    max(
                        0.0,
                        (next_language - transition["start_language_blocks"])
                        / transition["ramp_language_blocks"],
                    ),
                )
                rate = transition["from_lr"] + (rate - transition["from_lr"]) * blend
            base_rate = rate
            domain_multiplier = (
                curriculum_lr_multiplier(curriculum_spec, curriculum_state, domain, next_language)
                if curriculum_spec else 1.0
            )
            rate = min(base_rate * domain_multiplier, MAX_EFFECTIVE_LR)
            domain_multiplier = rate / base_rate
            for group in optimizer.param_groups:
                group["lr"] = rate

            ticks = None
            tick_policy = None
            reasoning_uncertainty = None
            reasoning_tick_floor = None
            rejection = None
            binding_stats = None
            if kind == "language":
                loss = dense_lm_streamed_backward(model, x)
                targets = x.shape[1] - 1
            elif binding is not None and is_binding_step(binding, cursor // (
                    plan["language_ratio"] + 1)):
                # A binding step IS a reasoning step with different supervision,
                # so it replaces one rather than adding to the schedule.  Adding
                # would silently change the Language:Reasoning ratio that the
                # recovery course is deliberately running at 1:1.
                reasoning_index = cursor // (plan["language_ratio"] + 1)
                binding_items = (
                    binding_supply.draw(binding["rows"])
                    if binding_supply is not None else binding_inventory
                )
                binding_block = build_block(
                    binding_items, binding_encode, pad_id=binding_pad_id,
                    max_rows=binding["rows"], step_index=reasoning_index,
                )
                binding_block = BindingBlock(**{
                    **binding_block.__dict__,
                    "tokens": binding_block.tokens.to(device),
                })
                if replay is not None:
                    from .consolidation import ReplayBlock as _ReplayBlock

                    replay.add(_ReplayBlock(
                        tokens=binding_block.tokens, anchor=binding_block.anchor,
                        candidate_ids=binding_block.candidate_ids,
                        gold_index=binding_block.gold_index))
                binding_retrieval = "full"
                if withdrawal_fraction > 0.0 and rng.random() < withdrawal_fraction:
                    binding_retrieval = "off"
                loss, binding_stats = binding_loss(
                    model, binding_block, ticks=binding["ticks"],
                    retrieval_mode=binding_retrieval,
                )
                loss = loss * binding["loss_weight"]
                tick_policy = "contrastive_binding"
                ticks = int(binding["ticks"])
                reasoning_tick_floor = None
                targets = len(binding_block)
                reasoning_uncertainty = None
                base_loss = None
                replay_loss = None
                rejection = None
                loss.backward()
            else:
                reasoning_index = cursor // (plan["language_ratio"] + 1)
                reasoning_tick_floor = reasoning_depth_floor(
                    reasoning_index,
                    tuple(plan["reasoning_adaptive_ticks"]),
                    tuple(plan["reasoning_depth_weights"]),
                )
                eligible_ticks = tuple(
                    item for item in plan["reasoning_adaptive_ticks"]
                    if item >= reasoning_tick_floor
                )
                offset = int(rng.integers(0, max(1, x.shape[1] - 1)))
                reasoning_anchors = model.pick_anchor_windows(
                    x.shape[1],
                    offset,
                    window_tokens=plan["reasoning_rejection_window_tokens"],
                )
                output = model.reasoning_logits(
                    x,
                    adaptive_ticks=eligible_ticks,
                    adaptive_power=plan["reasoning_uncertainty_power"],
                    anchors=reasoning_anchors,
                    collect_depths=True,
                )
                tick_policy = "quota_floor_plus_predictive_uncertainty"
                ticks = int(output["ticks_used"])
                reasoning_uncertainty = output.get("uncertainty_entropy_ratio")
                base_loss = reasoning_update_with_depth_instrument(
                    output, x, protect_early=REASONING_PROTECT_EARLY,
                    ticks=ticks, probe=depth_probe,
                    anytime_margin=float(plan.get("reasoning_anytime_margin", 0.15)),
                    anytime_weight=float(plan.get("reasoning_anytime_weight", 0.0)),
                    stop_weight=float(plan.get("reasoning_stop_weight", 0.0)),
                )
                replay_loss, rejection = causal_rejection_reasoning_loss(
                    output,
                    x,
                    candidate_depths=tuple(plan["reasoning_adaptive_ticks"]),
                    window_tokens=plan["reasoning_rejection_window_tokens"],
                    min_gain_ce=plan["reasoning_rejection_min_gain_ce"],
                    record_stats=False,
                )
                loss = base_loss + plan["reasoning_rejection_weight"] * replay_loss
                loss.backward()
                targets = len(output["anchors"])
                del output, base_loss, replay_loss

            cognitive_gradient_scale = 1.0

            # The plastic population is trained only by birth sessions; the main
            # optimizer must never overwrite what replay taught it.
            for parameter in model.plastic.parameters():
                parameter.grad = None

            gradient = gradient_measurement(
                model,
                clip_rms=plan["max_grad_rms"],
                emergency_clip_norm=plan["emergency_grad_norm"],
                measured_loss=loss,
            )
            value = gradient.pop("measured_loss")
            if repair_spec and model.config.address_repair_rows:
                for parameter in (model.query.weight, model.query.bias, model.context_memory.key.weight):
                    if parameter is not None:
                        optimizer.activate_fresh_coordinates(parameter, model.config.address_repair_gate > 0.)
            optimizer.step()
            if (consolidation is not None and replay is not None
                    and len(replay) >= consolidation["min_replay_blocks"]
                    and cursor >= next_birth_cursor):
                from .consolidation import abstraction_birth

                birth_metrics = abstraction_birth(
                    model, replay,
                    steps=consolidation["birth_steps"],
                    lr=consolidation["birth_lr"],
                    birth_neurons=consolidation["birth_neurons"],
                    ticks=int(binding["ticks"]),
                    seed=int(plan_identity(plan)[:16], 16) + birth_count,
                )
                model.train()
                birth_count += 1
                next_birth_cursor = cursor + consolidation["every_steps"]
                # Withdrawal ramps with births instead of jumping to the final
                # fraction after the first one: the first abstraction is the
                # weakest, so it keeps more external evidence available.
                withdrawal_fraction = min(
                    float(consolidation["withdrawal_fraction"]),
                    0.1 * float(birth_count),
                )
                event = {
                    "event": "abstraction_birth",
                    "global_step": int(cursor),
                    "cursor": int(cursor),
                    "births": birth_count,
                    "withdrawal_fraction": withdrawal_fraction,
                    **birth_metrics,
                }
                with (WORK / "birth_events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                print(json.dumps(event, ensure_ascii=False), flush=True)
            group_items = list(gradient.pop("_device_gradient_groups").items())
            # The first value depends on the just-updated parameter and remains
            # the canonical whole-step completion barrier. Pure telemetry rides
            # on the same transfer instead of synchronizing before Adam.
            packed = [model.lm_head.weight.detach().reshape(-1)[0]]
            packed.extend(item for _, item in group_items)
            device_stats = None
            depth_items = []
            if rejection and rejection.get("_device_stats"):
                device_stats = rejection.pop("_device_stats")
                depth_items = list(device_stats["selected_depth_counts"].items())
                packed.extend((
                    device_stats["accepted_windows"],
                    device_stats["accepted_gain_sum"],
                    device_stats["max_gain_ce"],
                ))
                packed.extend(item for _, item in depth_items)
            measured = torch.stack([
                item.detach().reshape(()).float() for item in packed
            ]).cpu().tolist()
            gradient["gradient_groups"] = {
                name:round(float(measured[1 + index]), 7)
                for index, (name, _) in enumerate(group_items)
            }
            if device_stats is not None:
                base = 1 + len(group_items)
                accepted_windows = int(round(float(measured[base])))
                rejection.update(
                    accepted_windows=accepted_windows,
                    acceptance_rate=accepted_windows / max(1, int(rejection["windows"])),
                    mean_gain_ce=(
                        float(measured[base + 1]) / accepted_windows
                        if accepted_windows else 0.0
                    ),
                    max_gain_ce=(float(measured[base + 2]) if accepted_windows else 0.0),
                    selected_depth_counts={
                        name: int(round(float(measured[base + 3 + index])))
                        for index, (name, _) in enumerate(depth_items)
                    },
                )
            elapsed = time.perf_counter() - started
            clocks["training"] += elapsed
            segment_seconds += elapsed
            cursor += 1
            step += 1
            seen += int(x.numel())
            language = next_language
            done += 1
            depth_event = depth_probe.due_event() if depth_probe is not None else None
            if depth_event is not None:
                telemetry.log("depth_prior", global_step=step, cursor=cursor,
                              mode=kind, **depth_event)
            telemetry.log(
                "step",
                global_step=step,
                cursor=cursor,
                mode=kind,
                loss=value,
                lr=rate,
                lr_base=base_rate,
                lr_domain_multiplier=domain_multiplier,
                training_domain=domain,
                curriculum_phase=curriculum_state["phase"],
                step_seconds=elapsed,
                wall_seconds=elapsed,
                train_tokens=int(x.numel()),
                throughput_tokens_s=int(x.numel()) / elapsed,
                dense_chunk_tokens=dense_lm_chunk_tokens(model) if kind == 'language' else None,
                adam_cuda_fused_parameters=optimizer.last_cuda_fused_parameters,
                supervised_targets=int(targets),
                block_id=row,
                epoch=epoch,
                reasoning_ticks=ticks,
                reasoning_tick_policy=tick_policy,
                # Binding telemetry rides the same event so the falsification test
                # is one stream: if `binding_accuracy` sits at chance while
                # `loss` falls, the run is teaching something other than what
                # the plan says, and that is visible without a second reader.
                binding_accuracy=(
                    binding_stats["binding_accuracy"] if binding_stats else None),
                binding_margin=(
                    binding_stats["binding_margin"] if binding_stats else None),
                binding_rows=(
                    binding_stats["binding_rows"] if binding_stats else None),
                binding_ticks=(
                    binding_stats["ticks"] if binding_stats else None),
                # The supply's own accounting, on the same event.  "Unbounded" is
                # a claim about the item stream, so it has to be a number the run
                # reports rather than a property the code is trusted to have: if
                # a future edit narrowed the pools, `repeat_rate_of_emitted`
                # would climb and the claim would fail on the run's own log.
                binding_supply=(binding["supply"] if binding else None),
                binding_supply_emitted=(
                    binding_supply.report.emitted
                    if binding_supply is not None and binding_stats else None),
                binding_supply_repeat_rate=(
                    round(
                        binding_supply.report.rejected_repeat
                        / max(1, binding_supply.report.emitted), 6)
                    if binding_supply is not None and binding_stats else None),
                reasoning_tick_floor=reasoning_tick_floor,
                reasoning_uncertainty_entropy_ratio=reasoning_uncertainty,
                reasoning_rejection_window_tokens=(
                    plan["reasoning_rejection_window_tokens"] if rejection else None
                ),
                reasoning_rejection_weight=(
                    plan["reasoning_rejection_weight"] if rejection else None
                ),
                reasoning_rejection_windows=(rejection or {}).get("windows"),
                reasoning_rejection_accepted_windows=(rejection or {}).get("accepted_windows"),
                reasoning_rejection_acceptance_rate=(rejection or {}).get("acceptance_rate"),
                reasoning_rejection_mean_gain_ce=(rejection or {}).get("mean_gain_ce"),
                reasoning_rejection_max_gain_ce=(rejection or {}).get("max_gain_ce"),
                reasoning_rejection_selected_depth_counts=(
                    (rejection or {}).get("selected_depth_counts")
                ),
                supervised_depth_targets=(
                    int(targets) * (int(ticks) + 1)
                    if kind == "reasoning" else int(targets)
                ),
                growth_gate=model.config.growth_gate,
                cognitive_growth_gate=model.config.cognitive_growth_gate,
                    mismatch_full_weight=model.config.mismatch_full_weight,
                    address_repair_gate=model.config.address_repair_gate,
                cognitive_gradient_scale=cognitive_gradient_scale,
                language_blocks=language,
                process_rss_mib=telemetry.rss_mib(),
                **gradient,
            )
            del x, loss
            optimizer.zero_grad(set_to_none=True)

            eval_interval = foundation_validation_interval(plan, model.config)
            if cursor % eval_interval == 0:
                active_cognitive_probe = (gate_control_state or {}).get('training_probe')
                if active_cognitive_probe is not None:
                    # The optimizer step above used the exposure at its start;
                    # validation sees the exact exposure reached at this cursor.
                    model.set_cognitive_growth_gate(
                        cognitive_training_gate(active_cognitive_probe, cursor)
                    )
                final = evaluate(
                    model,
                    arrays["dev"],
                    device,
                    plan,
                    validation_identity,
                    domains,
                    plan["validation_blocks"],
                )
                clocks["validation"] += final["seconds"]
                okay, regressions, competency_regressions = capability_guard(
                    reference,
                    final,
                    plan["competency_guard_ce"],
                    plan["source_catastrophe_guard_ce"],
                )
                bad_windows = 0 if okay else bad_windows + 1
                elapsed_train = clocks["training"] - last_probe["training_seconds"]
                delta = last_probe["language_ce"] - final["language_ce"]
                telemetry.log(
                    "foundation_validation",
                    evaluation_interval=eval_interval,
                    global_step=step,
                    cursor=cursor,
                    ppl=final["ppl"],
                    mean_ce=final["mean_ce"],
                    language_domain_ce=final["language_domain_ce"],
                    domain_order=final["domain_order"],
                    competency_ce=final["competency_ce"],
                    competency_ppl=final["competency_ppl"],
                    competency_targets=final["competency_targets"],
                    competency_pass=final["competency_pass"],
                    per_block_ce=final["per_block_ce"],
                    anchor_mean_ce=final["anchor_mean_ce"],
                    anchor_ppl=final["anchor_ppl"],
                    anchor_ce_gain=final["anchor_ce_gain"],
                    reasoning_depths=final["reasoning_depths"],
                    difficulty_depth_curve=final["difficulty_depth_curve"],
                    difficulty_definition=final["difficulty_definition"],
                    policy=final.get("policy"),
                    causal_rejection=final["causal_rejection"],
                    validation_role="lr_development",
                    blocks=plan["validation_blocks"],
                    domains=len(domains),
                    tokens_per_block=plan["validation_tokens"],
                    block_indices=list(range(plan["validation_blocks"])),
                    recurrent_anchors_per_block=plan["validation_reasoning_anchors"],
                    validation_identity=validation_identity,
                    cognitive_growth_gate=float(model.config.cognitive_growth_gate),
                    domain_regressions=regressions,
                    competency_regressions=competency_regressions,
                    clock_totals=clocks,
                    active_training_ce_per_hour=(
                        delta * 3600 / elapsed_train if elapsed_train > 0 else None
                    ),
                    relative_ppl_improvement=1 - math.exp(-delta),
                )
                last_probe = {
                    "training_seconds": clocks["training"],
                    "language_ce": final["language_ce"],
                }
                lr_ramp_done = (
                    not transition
                    or language
                    >= transition["start_language_blocks"] + transition["ramp_language_blocks"]
                )
                structural_recovery = plan.get("cognitive_gate_start") is not None
                ramp_done = lr_ramp_done and (
                    structural_recovery or model.config.cognitive_growth_gate >= 1.0
                )
                full_window = cursor - adaptive.last_cursor >= eval_interval // 2
                repair_active = bool(
                    repair_spec and repair_is_active(model, repair_state, repair_spec['step'])
                )
                cognitive_training_active = bool(
                    (gate_control_state or {}).get('training_probe')
                )
                stage = foundation_lr_stage(
                    schedule_ready=ramp_done,
                    full_window=full_window,
                    repair_active=repair_active,
                    cognitive_training_active=cognitive_training_active,
                )
                old_peak = adaptive.learning_rate(peak, stage="foundation")
                decision = adaptive.observe(
                    final, unix=clocks["training"], cursor=cursor, stage=stage,
                    time_priority=time_priority_lr,
                )
                new_peak = adaptive.learning_rate(peak, stage="foundation")
                telemetry.log(
                    "lr_decision",
                    global_step=step,
                    policy="foundation_validation_speed",
                    previous_peak_lr=old_peak,
                    next_peak_lr=new_peak,
                    next_lr=learning_rate(
                        language, new_peak, plan
                    ) * finishing_lr_multiplier(plan, cursor),
                    nominal_lr=peak,
                    active_training_seconds=clocks["training"],
                    **decision,
                )
                if adaptive.rollback_pending:
                    rollback_probe()
                    continue
                if (curriculum_spec and adaptive.probe is None
                        and not (gate_control_state or {}).get('training_probe')
                        and advance_domain_curriculum(curriculum_spec, curriculum_state, final, language, okay)):
                    order_epoch = None
                    previous_domains = dict(adaptive.domain_weights)
                    objective_domains = curriculum_objective_weights(plan, curriculum_state, domains)
                    lr_contract = controller_contract_identity(objective_identity, final["identity"], peak, objective_domains)
                    adaptive = adaptive.rebase(
                        domain_weights=objective_domains, canary=final,
                        unix=clocks["training"], cursor=cursor, contract_identity=lr_contract,
                    )
                    telemetry.log(
                        "lr_objective_rebased", global_step=step, cursor=cursor,
                        previous_domain_weights=previous_domains,
                        objective_domain_weights=objective_domains,
                        controller_contract_identity=lr_contract,
                        lr_base=adaptive.learning_rate(peak, stage="foundation"),
                        reason="curriculum_phase_changed_reset_incomparable_speed_history",
                    )
                    telemetry.log(
                        "curriculum_transition", global_step=step, cursor=cursor,
                        phase=curriculum_state["phase"],
                        weights=curriculum_spec["balanced_weights"],
                        language_blocks=language,
                    )
                    persist()
                repair_was_active = bool(
                    repair_spec and repair_is_active(model, repair_state, repair_spec["step"])
                )
                if repair_was_active and adaptive.probe is None and full_window:
                    def repair_evaluate():
                        value = evaluate(model, arrays["dev"], device, plan, validation_identity,
                                         domains, plan["validation_blocks"])
                        clocks["validation"] += value["seconds"]
                        return value
                    def repair_capability(value):
                        return capability_guard(reference, value, plan["competency_guard_ce"],
                                                plan["source_catastrophe_guard_ce"])[0]
                    def repair_emit(event, **fields):
                        telemetry.log(event, global_step=step, cursor=cursor, **fields)
                    final, repair_stop, exposure_changed, repair_rollback = advance_repair(
                        model, repair_state, final, repair_spec, repair_evaluate,
                        repair_capability, repair_emit, cursor=cursor)
                    if repair_rollback:
                        rollback_repair_probe()
                        continue
                    if repair_stop:
                        reason = "dynamics_repair_guard_pause"
                        break
                    if exposure_changed:
                        if gate_control_state is not None and not repair_is_active(
                            model, repair_state, repair_spec['step']
                        ):
                            gate_control_state.update(reference=copy.deepcopy(final), healthy_windows=0)
                        adaptive = adaptive.rebase(domain_weights=objective_domains,
                            canary=final, unix=clocks["training"], cursor=cursor,
                            contract_identity=lr_contract)
                        telemetry.log("dynamics_repair_exposure", global_step=step, cursor=cursor,
                                      exposure=repair_state["exposure"], cognitive_growth_gate=model.config.cognitive_growth_gate)
                        persist()
                if gate_control_state is not None and adaptive.probe is None and not repair_was_active and full_window:
                    current_gate = float(gate_control_state["approved_gate"])
                    gate_reference = gate_control_state['reference']
                    gate_limit = float((repair_spec or {}).get('depth_ce_guard', .025))
                    catastrophe_limit = max(.10, gate_limit * 4.)
                    required = int(gate_control_spec["healthy_windows"])
                    training_probe = gate_control_state.get('training_probe')
                    if training_probe is not None:
                        ramp_updates = int(training_probe['ramp_updates'])
                        cost_budget_updates = int(training_probe['cost_budget_updates'])
                        catastrophe_ok = capability_guard(
                            reference,
                            final,
                            max(.10, float(plan["competency_guard_ce"]) * 4.),
                            max(.20, float(plan["source_catastrophe_guard_ce"]) * 2.),
                        )[0]
                        commit_ok = okay and cognitive_gate_validation_healthy(final, plan)
                        evidence = cognitive_probe_evidence(
                            training_probe['origin_canary'],
                            final,
                            gate_reference,
                            commit_limit=gate_limit,
                            catastrophe_limit=catastrophe_limit,
                        )
                        action = advance_cognitive_training_probe(
                            gate_control_state,
                            evidence,
                            catastrophe_ok=catastrophe_ok,
                            commit_ok=commit_ok,
                            required_windows=required,
                            window_updates=eval_interval,
                            max_total_updates=cost_budget_updates,
                        )
                        training_probe = gate_control_state['training_probe']
                        spent_updates = int(training_probe['windows']) * eval_interval
                        telemetry.log(
                            "cognitive_gate_training_probe",
                            global_step=step,
                            cursor=cursor,
                            from_gate=training_probe['origin_gate'],
                            candidate_gate=training_probe['candidate_gate'],
                            probe_step=training_probe['probe_step'],
                            window=training_probe['windows'],
                            spent_updates=spent_updates,
                            cost_budget_updates=cost_budget_updates,
                            ramp_updates=training_probe['ramp_updates'],
                            ramp_progress=min(
                                1., spent_updates / max(1, int(training_probe['ramp_updates']))
                            ),
                            peak_deficit_ce=training_probe.get('peak_deficit_ce'),
                            current_deficit_ce=evidence['max_depth_regression_ce'],
                            projected_total_updates=training_probe.get('projected_total_updates'),
                            catastrophe_safe=evidence['catastrophe_safe'],
                            commit_healthy=evidence['commit_healthy'],
                            action=action,
                            anchor_ce_gain=final["anchor_ce_gain"],
                            hard_best_depth=final["difficulty_depth_curve"]["hard"]["best_depth"],
                        )
                        if action == 'rollback':
                            rollback_cognitive_probe()
                            continue
                        if action == 'commit':
                            candidate_gate = float(training_probe['candidate_gate'])
                            origin_gate = float(training_probe['origin_gate'])
                            probe_step = float(training_probe['probe_step'])
                            chain_next = cognitive_commit_can_chain(
                                evidence,
                                spent_updates=spent_updates,
                                ramp_updates=int(training_probe['ramp_updates']),
                            )
                            history = list(gate_control_state['approved_history'])
                            if not history or abs(history[-1] - candidate_gate) > 1e-12:
                                history.append(candidate_gate)
                            gate_control_state.update(
                                previous_gate=origin_gate,
                                approved_gate=candidate_gate,
                                approved_history=history,
                                healthy_windows=(0 if chain_next else max(0, required - 1)),
                                reference=copy.deepcopy(final),
                                probe_step=min(
                                    float(gate_control_spec['step']),
                                    probe_step * max(
                                        2.,
                                        min(4., cost_budget_updates / max(eval_interval, spent_updates)),
                                    ),
                                ),
                                training_probe=None,
                            )
                            model.set_cognitive_growth_gate(candidate_gate)
                            bad_windows = 0
                            last_probe = {
                                "training_seconds": clocks["training"],
                                "language_ce": final["language_ce"],
                            }
                            adaptive = adaptive.rebase(
                                domain_weights=objective_domains,
                                canary=final,
                                unix=clocks["training"],
                                cursor=cursor,
                                contract_identity=lr_contract,
                            )
                            telemetry.log(
                                "cognitive_gate_training_probe_commit",
                                global_step=step,
                                cursor=cursor,
                                from_gate=origin_gate,
                                cognitive_growth_gate=candidate_gate,
                                spent_updates=spent_updates,
                                projected_total_updates=spent_updates,
                                cost_budget_updates=cost_budget_updates,
                                chained_next=chain_next,
                            )
                            if chain_next and candidate_gate < 1. - 1e-12:
                                next_probe_step = float(gate_control_state['probe_step'])
                                next_candidate_gate = cognitive_gate_probe_candidate(
                                    candidate_gate, plan, step=next_probe_step
                                )
                                if next_candidate_gate > candidate_gate + 1e-12:
                                    next_ramp_updates = cognitive_ramp_updates(
                                        next_probe_step, eval_interval
                                    )
                                    next_cost_budget = cognitive_cost_budget_updates(
                                        next_ramp_updates, eval_interval
                                    )
                                    telemetry.log(
                                        "cognitive_gate_probe",
                                        global_step=step,
                                        cursor=cursor,
                                        from_gate=candidate_gate,
                                        candidate_gate=next_candidate_gate,
                                        accepted=False,
                                        training_adaptation_started=True,
                                        ramp_trained=True,
                                        chained_from_commit=True,
                                        ramp_updates=next_ramp_updates,
                                        cost_budget_updates=next_cost_budget,
                                        probe_step=next_probe_step,
                                        anchor_ce_gain=final["anchor_ce_gain"],
                                        hard_best_depth=final["difficulty_depth_curve"]["hard"]["best_depth"],
                                    )
                                    start_cognitive_training_probe(
                                        gate_control_state,
                                        current_gate=candidate_gate,
                                        candidate_gate=next_candidate_gate,
                                        cursor=cursor,
                                        origin_canary=final,
                                        probe_step=next_probe_step,
                                        ramp_updates=next_ramp_updates,
                                        cost_budget_updates=next_cost_budget,
                                    )
                                    model.set_cognitive_growth_gate(candidate_gate)
                            persist()
                            continue
                        # A sanctioned candidate adaptation must not be stopped
                        # by the generic capability-pause counter before its
                        # cost-aware transaction has had its allotted evidence.
                        bad_windows = 0
                        continue

                    current_healthy = (okay and cognitive_gate_validation_healthy(final, plan)
                        and depth_guard(gate_reference, final, gate_limit, require_paired_support=True))
                    if not current_healthy:
                        fallback_gate = float(gate_control_state["previous_gate"])
                        if fallback_gate < current_gate - 1e-12:
                            model.set_cognitive_growth_gate(fallback_gate)
                            recovered = evaluate(
                                model,
                                arrays["dev"],
                                device,
                                plan,
                                validation_identity,
                                domains,
                                plan["validation_blocks"],
                            )
                            clocks["validation"] += recovered["seconds"]
                            recovered_okay, recovered_regressions, recovered_competency = capability_guard(
                                reference,
                                recovered,
                                plan["competency_guard_ce"],
                                plan["source_catastrophe_guard_ce"],
                            )
                            recovered_healthy = (
                                recovered_okay
                                and cognitive_gate_validation_healthy(recovered, plan)
                                and depth_guard(gate_reference, recovered, gate_limit, require_paired_support=True)
                            )
                            telemetry.log(
                                "cognitive_gate_revert",
                                global_step=step,
                                cursor=cursor,
                                from_gate=current_gate,
                                to_gate=fallback_gate,
                                recovered=recovered_healthy,
                                anchor_ce_gain=recovered["anchor_ce_gain"],
                                hard_best_depth=recovered["difficulty_depth_curve"]["hard"]["best_depth"],
                            )
                            if recovered_healthy:
                                history = gate_control_state['approved_history'][:-1]
                                if not history or abs(history[-1]-fallback_gate) > 1e-12:
                                    raise ValueError('cognitive fallback is not an actually approved gate')
                                gate_control_state.update(
                                    approved_gate=fallback_gate,
                                    previous_gate=history[-2] if len(history) > 1 else 0.,
                                    approved_history=history,
                                    healthy_windows=0,
                                    reference=recovered,
                                    probe_step=max(1./256, float(gate_control_state['probe_step'])/2.),
                                )
                                final = recovered
                                okay = recovered_okay
                                regressions = recovered_regressions
                                competency_regressions = recovered_competency
                                last_probe = {
                                    "training_seconds": clocks["training"],
                                    "language_ce": final["language_ce"],
                                }
                                adaptive = adaptive.rebase(
                                    domain_weights=objective_domains,
                                    canary=final,
                                    unix=clocks["training"],
                                    cursor=cursor,
                                    contract_identity=lr_contract,
                                )
                                persist()
                            else:
                                reason = "structural_gate_guard_pause"
                                break
                        else:
                            reason = "structural_gate_guard_pause"
                            break
                    else:
                        gate_control_state["healthy_windows"] = int(
                            gate_control_state.get("healthy_windows", 0)
                        ) + 1
                        if gate_control_state["healthy_windows"] >= required:
                            probe_step = float(gate_control_state['probe_step'])
                            ramp_updates = cognitive_ramp_updates(probe_step, eval_interval)
                            cost_budget_updates = cognitive_cost_budget_updates(
                                ramp_updates, eval_interval
                            )
                            candidate_gate = cognitive_gate_probe_candidate(current_gate, plan, step=probe_step)
                            gate_control_state["healthy_windows"] = 0
                            if candidate_gate > current_gate + 1e-12:
                                telemetry.log(
                                    "cognitive_gate_probe",
                                    global_step=step,
                                    cursor=cursor,
                                    from_gate=current_gate,
                                    candidate_gate=candidate_gate,
                                    accepted=False,
                                    training_adaptation_started=True,
                                    ramp_trained=True,
                                    ramp_updates=ramp_updates,
                                    cost_budget_updates=cost_budget_updates,
                                    probe_step=probe_step,
                                    anchor_ce_gain=final["anchor_ce_gain"],
                                    hard_best_depth=final["difficulty_depth_curve"]["hard"]["best_depth"],
                                )
                                start_cognitive_training_probe(
                                    gate_control_state,
                                    current_gate=current_gate,
                                    candidate_gate=candidate_gate,
                                    cursor=cursor,
                                    origin_canary=final,
                                    probe_step=probe_step,
                                    ramp_updates=ramp_updates,
                                    cost_budget_updates=cost_budget_updates,
                                )
                                model.set_cognitive_growth_gate(current_gate)
                                bad_windows = 0
                                # Persist the exact committed origin before the
                                # first ramped optimizer update. A failed ramp
                                # restores this weight/Adam/RNG/cursor state.
                                persist()
                                continue
                if adaptive.probe and adaptive.probe["windows"] == 0:
                    persist()
                elif decision["reason"] == "probe_confirmed_faster_after_two_windows":
                    persist()
                hard_capability_catastrophe = (
                    max(regressions.values(), default=0.0)
                    > float(plan["source_catastrophe_guard_ce"])
                    or max(competency_regressions.values(), default=0.0)
                    > max(0.10, float(plan["competency_guard_ce"]) * 4.0)
                )
                if (
                    hard_capability_catastrophe
                    or bad_windows >= 8
                    or (
                        not time_priority_lr
                        and bad_windows >= 2
                        and adaptive.cooldown_windows == 0
                        and adaptive.probe is None
                    )
                ):
                    # Owner decision 2026-10-17: the capability guard keeps
                    # measuring but no longer stops training.  At the 6e-6
                    # high-loss LR floor all four domains sit above their birth
                    # baseline and oscillate rather than diverge, so the guard
                    # fired roughly every 1000 updates and the GPU idled.  The
                    # eyes stay open: this event carries the same numbers every
                    # failing window, and capability_guard() still raises on
                    # non-finite values, so a blown-up model cannot pass
                    # silently.  Restore by putting `break` back.
                    telemetry.log(
                        "capability_guard_warn",
                        global_step=step,
                        cursor=cursor,
                        bad_windows=bad_windows,
                        hard_catastrophe=hard_capability_catastrophe,
                        domain_regressions=regressions,
                        competency_regressions=competency_regressions,
                        pausing=False,
                    )

            if (
                cursor % plan["save_every"] == 0
                and adaptive.probe is None
                and not (repair_state or {}).get('training_probe')
                and not (gate_control_state or {}).get('training_probe')
                and cursor != durable_cursor
            ):
                persist()

        if (gate_control_state or {}).get('training_probe'):
            rollback_cognitive_probe()
        if (repair_state or {}).get('training_probe'):
            rollback_repair_probe()
        if adaptive.probe:
            adaptive.cancel_probe()
            rollback_probe()

        final = evaluate(
            model,
            arrays["dev"],
            device,
            plan,
            validation_identity,
            domains,
            plan["validation_blocks"],
        )
        clocks["validation"] += final["seconds"]
        completed = cursor == total_updates(rows, plan["language_ratio"], plan["epochs"])
        if completed:
            reason = "course_complete"

        confirmation = None
        if completed:
            confirmation = evaluate(
                model,
                arrays["confirm"],
                device,
                plan,
                confirmation_identity,
                domains,
            )
            clocks["validation"] += confirmation["seconds"]
            okay, regressions, competency_regressions = capability_guard(
                baseline_confirmation,
                confirmation,
                plan["competency_guard_ce"],
                plan["source_catastrophe_guard_ce"],
            )
            extra["pretraining_confirmation"] = {
                "baseline": baseline_confirmation,
                "final": confirmation,
                "capability_guard_passed": okay,
                "regressions": regressions,
                "competency_regressions": competency_regressions,
            }
            if not okay:
                reason = "complete_confirmation_guard_failed"
            elif model.config.growth_gate != 1.0:
                reason = "complete_growth_gate_failed"
            elif repair_spec and repair_is_active(model, repair_state, repair_spec["step"]):
                reason = "complete_dynamics_repair_gate_failed"
            elif model.config.cognitive_growth_gate != 1.0:
                reason = "complete_cognitive_growth_gate_failed"
            else:
                lineage = [dict(item) for item in extra.get("growth_lineage") or ()]
                if lineage:
                    head = dict(lineage[-1])
                    if head.get("status") == "candidate":
                        head["status"] = "accepted"
                        head["evidence"] = {
                            "scope": "Foundation pretraining",
                            "plan_identity": plan_identity(plan),
                            "confirmation": extra["pretraining_confirmation"],
                        }
                        lineage[-1] = head
                        extra["growth_lineage"] = lineage

        persist()
        result = {
            "peak_lr": peak,
            "baseline": baseline,
            "final": final,
            "training_seconds": segment_seconds,
            "optimized_updates": done,
            "cursor": cursor,
            "language_blocks": language,
            "global_step": step,
            "finite_updates": finite,
            "full_optimizer_states": len(optimizer.state) == len(list(model.parameters())),
            "status": reason,
            "checkpoint": str(target),
            "clocks": clocks,
            "confirmation": confirmation,
            "rejected_updates": rejected_updates,
            "rejected_training_seconds": rejected_training_seconds,
            "adaptive_lr": adaptive.snapshot(),
            "domain_curriculum_state": dict(curriculum_state),
            "growth_gate": float(model.config.growth_gate),
            "cognitive_growth_gate": float(model.config.cognitive_growth_gate),
            "dynamics_repair_state": copy.deepcopy(repair_state),
            "cognitive_gate_control_state": (
                copy.deepcopy(gate_control_state) if gate_control_state is not None else None
            ),
        }
        telemetry.log(
            "complete" if completed else "pause",
            **{key: value for key, value in result.items() if key not in ("baseline", "final")},
        )
        return result
    except KeyboardInterrupt:
        telemetry.log(
            "failure",
            global_step=step,
            cursor=cursor,
            error="interrupt outside deferred signal boundary",
            last_durable_checkpoint=str(target),
        )
        raise
    except Exception as exc:
        telemetry.log(
            "failure",
            global_step=step,
            cursor=cursor,
            error=str(exc),
            last_durable_checkpoint=str(target),
        )
        raise
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        telemetry.close()


def retire_course(plan):
    """Retire one immutable Foundation course after frozen confirmation passes.

    Retirement changes only course metadata.  Model weights, Adam state, RNG,
    counters and data position are preserved from the current durable checkpoint.
    """
    from .checkpoint import build_ckpt, save_ckpt

    corpus, arrays = corpus_assets(plan)
    domains = corpus["val_blocks_interleaved_across"]
    model, optimizer, rng, device, checkpoint = load_runtime(plan["checkpoint"], plan)
    extra = dict(checkpoint.get("extra") or {})
    progress = dict(extra.get("clean_pretraining") or {})
    if (
        progress.get("corpus_id") != corpus["corpus_id"]
        or progress.get("plan_identity") != plan_identity(plan)
    ):
        raise ValueError("current checkpoint does not belong to the course being retired")
    if progress.get("status") not in {
        "bounded_pause", "user_pause", "resource_pause", "capability_guard_pause"
    }:
        raise ValueError("Foundation course retirement requires a durable paused checkpoint")
    baseline = progress.get("baseline_confirmation")
    if not baseline:
        raise ValueError("Foundation course retirement requires its frozen confirmation baseline")
    confirmation_identity = (
        corpus["confirmation_sha256"]
        + ":all:"
        + str(plan["validation_tokens"])
        + ":d"
        + ",".join(str(item) for item in plan["validation_reasoning_depths"])
        + ":a"
        + str(plan["validation_reasoning_anchors"])
    )
    confirmation = evaluate(
        model,
        arrays["confirm"],
        device,
        plan,
        confirmation_identity,
        domains,
    )
    passed, regressions, competency_regressions = capability_guard(
        baseline,
        confirmation,
        plan["competency_guard_ce"],
        plan["source_catastrophe_guard_ce"],
    )
    if not passed:
        raise RuntimeError(
            "Foundation retirement confirmation failed capability guard: "
            + json.dumps(regressions, ensure_ascii=False)
        )
    progress["status"] = "course_retired"
    extra["clean_pretraining"] = progress
    extra["pretraining_confirmation"] = {
        "baseline": baseline,
        "final": confirmation,
        "capability_guard_passed": True,
        "regressions": regressions,
        "competency_regressions": competency_regressions,
        "reason": "curriculum_distribution_change",
    }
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
    result = {
        "status": "course_retired",
        "course_number": int(plan.get("course_number", 1)),
        "plan_identity": plan_identity(plan),
        "corpus_id": corpus["corpus_id"],
        "global_step": global_step,
        "cursor": int(progress["cursor"]),
        "language_blocks": int(progress["language_blocks"]),
        "confirmation_ppl": confirmation["ppl"],
        "regressions": regressions,
        "weights_optimizer_rng_unchanged": True,
    }
    del state, model, optimizer, rng
    gc.collect()
    return result


def main():
    import sys as _sys
    if len(_sys.argv) > 1 and _sys.argv[1] == "restamp-tokenizer":
        from pathlib import Path as _Path
        from .checkpoint import restamp_tokenizer_hash
        if len(_sys.argv) != 6 or _sys.argv[2] != "--checkpoint" or _sys.argv[4] != "--tokenizer":
            raise SystemExit("usage: restamp-tokenizer --checkpoint PATH --tokenizer PATH")
        print(json.dumps(restamp_tokenizer_hash(_Path(_sys.argv[3]), _Path(_sys.argv[5])),
                         ensure_ascii=False, indent=2))
        raise SystemExit(0)
    if len(_sys.argv) > 1 and _sys.argv[1] == "train-memory":
        from .memory_training import main_train_memory
        raise SystemExit(main_train_memory(_sys.argv[2:]))
    if len(_sys.argv) > 1 and _sys.argv[1] == "train-dialogue":
        from .dialogue_training import main_train_dialogue
        raise SystemExit(main_train_dialogue(_sys.argv[2:]))

    if len(_sys.argv) > 1 and _sys.argv[1] == "train-preference":
        from .dialogue_preference import main_train_preference
        raise SystemExit(main_train_preference(_sys.argv[2:]))

    if len(_sys.argv) > 1 and _sys.argv[1] == "train-reasoning":
        from .reasoning_training import main_train_reasoning
        raise SystemExit(main_train_reasoning(_sys.argv[2:]))

    if len(_sys.argv) > 1 and _sys.argv[1] == "migrate-checkpoint":
        from .migrate_checkpoint import main_migrate_checkpoint
        raise SystemExit(main_migrate_checkpoint(_sys.argv[2:]))
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "status", "retire", "expand", "recalibrate", "rebirth", "repair", "context", "full-exposure", "promote-memory", "promote-dialogue"])
    parser.add_argument(
        "--max-updates",
        type=int,
        default=0,
        help="0 runs the remaining complete course; positive values are explicit bounded sessions",
    )
    parser.add_argument("--lr", type=float)
    parser.add_argument("--graduation-evidence", type=Path)
    parser.add_argument("--memory-store", type=Path)
    parser.add_argument("--memory-acceptance-evidence", type=Path)
    parser.add_argument("--create-memory-store", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)

    plan = validate_plan(read(PLAN), allow_legacy_repair=args.action == "repair")
    if args.action == "status":
        print(json.dumps(plan, ensure_ascii=False))
        return

    # TF32 is enabled for the training loop only.
    #
    # PyTorch defaults to cudnn.allow_tf32=True but matmul.allow_tf32=False,
    # so every GEMM -- including lm_head, which is 4096x128000 and accounts
    # for about 91% of the language step's MACs -- ran in true FP32. The
    # language step is compute bound rather than bandwidth bound (it sustains
    # ~59 TFLOPS), so TF32 tensor cores are the one lever left there.
    #
    # It is deliberately NOT applied globally. Function-preserving structural
    # work (widen / recalibrate / rebirth / repair / context) compares logits
    # at atol 2e-5, and TF32's 10-bit mantissa moves them by ~1e-3; those
    # actions therefore keep full FP32 and stay on the default path.
    precision = {"matmul_tf32": False, "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32)}
    if args.action == "train" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        precision["matmul_tf32"] = True
    plan_precision = precision

    no_other_trainer()
    with RunLock(WORK):
        def finish_handoff(output):
            """Close one course-handoff action and schedule its ruler reading.

            The frozen clean-Chinese ruler is the only instrument that measures
            generalization rather than fit to the training distribution, and it
            went unused for 590k updates because nothing ever asked for the next
            reading.  It cannot be called from here: 32 blocks of forward passes
            need a GPU or several minutes of CPU, and a training process that
            blocks on that can be killed in the middle of a save.  So the handoff
            only records that a boundary now exists and prints the command that
            measures it -- an explicit step in the handoff sequence rather than a
            timer that fires on its own, and one that leaves a durable pending
            record when it is skipped instead of silence.

            A failure to record must never cost a completed handoff, so this is
            reported and swallowed.
            """
            try:
                from .clean_ruler import record_course_boundary

                boundary = record_course_boundary(
                    output, plan=plan, checkpoint=plan["checkpoint"])
                print("干净留出尺：课程边界已记录，测量命令 " + boundary["command"],
                      flush=True)
            except Exception as exc:  # a scheduling receipt must not fail a handoff
                print(f"干净留出尺边界记录失败（不影响交接）：{type(exc).__name__}: {exc}",
                      flush=True)
            print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)

        if args.action == "context":
            from .context_growth import finish_context_transaction
            recovered = finish_context_transaction(WORK, plan['checkpoint'])
            if recovered is not None:
                print(json.dumps(recovered, ensure_ascii=False), flush=True)
                return
        if args.action == "repair":
            from .dynamics_repair import finish_repair_transaction
            recovered = finish_repair_transaction(WORK, plan['checkpoint'])
            if recovered is not None:
                print(json.dumps(recovered, ensure_ascii=False), flush=True)
                return
        if args.action == "full-exposure":
            from .dynamics_repair import finish_repair_transaction
            recovered = finish_repair_transaction(
                WORK,
                plan['checkpoint'],
                journal_name='full_exposure_transaction.json',
                event_key='full_exposure_recovery',
                action='full_exposure',
            )
            if recovered is not None:
                print(json.dumps(recovered, ensure_ascii=False), flush=True)
                return
        receipt_path = WORK / "course_receipt.json"
        receipt = read(receipt_path)
        if (
            sha(receipt_path) != plan["course_receipt"]
            or receipt["plan_identity"] != plan_identity(plan)
        ):
            raise ValueError("Foundation course receipt or identity changed")
        if args.action == "promote-memory":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError("Memory promotion does not accept update or learning-rate overrides")
            if args.graduation_evidence is None or args.memory_store is None:
                raise ValueError("Memory promotion requires --graduation-evidence and --memory-store")
            from .stage_promotion import promote_foundation_checkpoint_to_memory
            from .checkpoint import archive_checkpoint

            meta_path = Path(plan["checkpoint"]).with_suffix(".meta.json")
            try:
                step_label = int(json.loads(meta_path.read_text(encoding="utf-8"))["global_step"])
            except Exception:
                step_label = 0
            archive_checkpoint(
                Path(plan["checkpoint"]),
                label=f"foundation_final_{step_label:09d}",
                archive_dir=Path(plan["checkpoint"]).parent / "archive")

            output = promote_foundation_checkpoint_to_memory(
                plan["checkpoint"],
                args.graduation_evidence,
                args.memory_store,
                create_memory_store=args.create_memory_store,
            )
            plan.update(status="memory_stage_promoted", last_stage_promotion=output)
            write(PLAN, plan)
            write(
                WORK / "readiness.json",
                {"action": "promote-memory", "status": "memory_stage_promoted", "result": output},
            )
            print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)
            return
        if args.action == "promote-dialogue":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError("Dialogue promotion does not accept update or learning-rate overrides")
            if args.memory_acceptance_evidence is None:
                raise ValueError("Dialogue promotion requires --memory-acceptance-evidence")
            from .stage_promotion import promote_memory_checkpoint_to_dialogue

            output = promote_memory_checkpoint_to_dialogue(
                plan["checkpoint"], args.memory_acceptance_evidence)
            plan.update(status="dialogue_stage_promoted", last_stage_promotion=output)
            write(PLAN, plan)
            write(
                WORK / "readiness.json",
                {"action": "promote-dialogue", "status": "dialogue_stage_promoted",
                 "result": output},
            )
            print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)
            return
        if args.action == "recalibrate":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError("Recalibrate does not accept update or learning-rate overrides")
            from .structural_recovery import recalibrate_and_handoff

            output = recalibrate_and_handoff(plan, work=WORK)
            finish_handoff(output)
            return
        if args.action == "context":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError('Context does not accept update or LR overrides')
            from .context_growth import grow_context_and_handoff
            output = grow_context_and_handoff(plan, work=WORK)
            finish_handoff(output)
            return
        if args.action == "repair":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError("Repair does not accept update or LR overrides")
            from .dynamics_repair import repair_checkpoint_and_handoff
            output = repair_checkpoint_and_handoff(plan, work=WORK)
            finish_handoff(output)
            return
        if args.action == "full-exposure":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError("Full exposure does not accept update or LR overrides")
            from .structural_recovery import full_exposure_handoff
            output = full_exposure_handoff(plan, work=WORK)
            finish_handoff(output)
            return
        if args.action == "rebirth":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError("Rebirth does not accept update or learning-rate overrides")
            from .structural_recovery import rebirth_zero_gate_recovery

            output = rebirth_zero_gate_recovery(plan, work=WORK)
            finish_handoff(output)
            return
        if args.action == "expand":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError("Expand does not accept update or learning-rate overrides")
            from .structural_growth import expand_cognitive_checkpoint

            output = expand_cognitive_checkpoint(
                plan["checkpoint"],
                hidden_dim=16384,
                blocks=2,
                gate_blocks=2048,
            )
            plan.update(status="cognitive_expanded", last_expansion=output)
            write(PLAN, plan)
            write(
                WORK / "readiness.json",
                {"action": "expand", "status": "cognitive_expanded", "result": output},
            )
            print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)
            return
        if args.action == "retire":
            if args.max_updates != 0 or args.lr is not None:
                raise ValueError("Retire does not accept update or learning-rate overrides")
            output = retire_course(plan)
            plan.update(status="course_retired", last_retirement=output)
            write(PLAN, plan)
            write(WORK / "readiness.json", {"action": "retire", "status": "course_retired", "result": output})
            stop = WORK / "stop_requested"
            if stop.exists():
                stop.unlink()
            finish_handoff(output)
            return
        if plan.get("status") not in (
            "ready",
            "running",
            "bounded_pause",
            "user_pause",
            "resource_pause",
            "capability_guard_pause",
            "structural_gate_guard_pause",
            "dynamics_repair_guard_pause",
        ):
            raise RuntimeError("resumable Foundation training state required")
        if args.max_updates < 0:
            raise ValueError("max-updates must be nonnegative")
        stop = WORK / "stop_requested"
        if stop.exists():
            stop.unlink()
        peak = args.lr if args.lr is not None else plan.get("runtime_lr", plan["selected_lr"])
        if not math.isfinite(peak) or not 0 < peak <= 0.0003:
            raise ValueError("invalid requested LR")
        plan.update(runtime_lr=peak, status="running")
        write(PLAN, plan)
        output = train_segment(
            plan,
            plan["checkpoint"],
            plan["checkpoint"],
            peak=peak,
            limit=args.max_updates or 2147483647,
            precision=plan_precision,
        )
        plan.update(status=output["status"], last_result=output)
        write(PLAN, plan)
        write(
            WORK / "readiness.json",
            {"action": "train", "status": plan["status"], "result": output},
        )
        print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
