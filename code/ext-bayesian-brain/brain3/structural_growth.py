"""Function-preserving widening of the single current Brain3 model.

Structural growth never creates a second selectable model.  The current
`checkpoints/brain3.pt` is loaded, widened in memory, checked once for exact
inherited-function preservation, then atomically replaced through the normal
checkpoint writer.  Git owns source versions; model training state has one
current checkpoint.
"""
from __future__ import annotations

import copy
import gc
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from .block_lm import BlockLMConfig, Brain3BlockLM
from .checkpoint import save_ckpt
from .optim import DMLFriendlyAdamW

SCHEMA = "brain3-structural-growth"
CONTEXT_SCHEMA = "brain3-context-extension"
IDENTITY_BYPASS_SCHEMA = "brain3-context-identity-bypass"
COGNITIVE_EXPANSION_SCHEMA = "brain3-cognitive-expansion"
FULL_BLOCK_CONTEXT_DILATIONS = (65, 128, 256, 512, 1024)
DEFAULT_COGNITIVE_EXPANSION_HIDDEN = 16384
DEFAULT_COGNITIVE_EXPANSION_BLOCKS = 2


def _model_tensor(
    name: str,
    old: torch.Tensor,
    template: torch.Tensor,
    old_dim: int,
    new_dim: int,
) -> torch.Tensor:
    """Map one model tensor into a wider shape while preserving inherited output."""
    if tuple(old.shape) == tuple(template.shape):
        return old.detach().clone()

    dst = template.detach().clone()
    if name == "encoder.embedding.weight":
        dst[:, :old_dim] = old
        return dst
    if name == "encoder.convs.0.weight":
        dst.zero_()
        dst[:, :old_dim, :] = old
        return dst
    if name == "encoder.proj.weight":
        dst[:old_dim, :] = old
        return dst
    if name == "encoder.proj.bias":
        dst[:old_dim] = old
        return dst
    if name == "encoder.identity_residual_gate":
        dst.zero_()
        dst[:old_dim] = old
        return dst

    if name in {
        "pre1.weight",
        "pre2.weight",
        "context_memory.value.weight",
        "context_memory.output.weight",
    }:
        dst[:old_dim, :].zero_()
        dst[:old_dim, :old_dim] = old
        return dst
    if name in {"pre1.bias", "pre2.bias"}:
        dst[:old_dim] = old
        return dst

    if name in {"query.weight", "context_memory.key.weight"}:
        dst[old_dim:, :].mul_(0.01)
        dst[:old_dim, :].zero_()
        dst[:old_dim, :old_dim] = old
        return dst
    if name == "query.bias":
        dst.zero_()
        dst[:old_dim] = old
        return dst

    if name == "liquid.drive.weight":
        dst[:old_dim, :].zero_()
        for part in range(4):
            old_lo = part * old_dim
            new_lo = part * new_dim
            dst[:old_dim, new_lo:new_lo + old_dim] = old[:, old_lo:old_lo + old_dim]
        return dst
    if name in {"liquid.drive.bias", "liquid.tau_logits"}:
        dst[:old_dim] = old
        return dst

    if name == "lm_head.weight":
        dst[:, old_dim:].zero_()
        dst[:, :old_dim] = old
        return dst

    if name in {"self_correction.0.weight"}:
        dst.zero_()
        dst[:, :old_dim] = old
        return dst
    if name == "cognitive_stop_head.weight":
        # The decision head reads the widened state; new coordinates are born
        # silent. Channels are appended rows, so every inherited row keeps its
        # meaning when the head is widened.
        rows = min(int(old.shape[0]), int(dst.shape[0]))
        dst.zero_()
        dst[:rows, :old_dim] = old[:rows]
        return dst

    if name == "plastic.in_syn":
        # Four-way transition signal: each dim-wide part is widened in place.
        dst.zero_()
        for part in range(4):
            old_lo = part * old_dim
            new_lo = part * new_dim
            dst[:, new_lo:new_lo + old_dim] = old[:, old_lo:old_lo + old_dim]
        return dst
    if name == "plastic.out":
        dst.zero_()
        dst[:old_dim, :] = old
        return dst
    if name == "plastic.out_bias":
        dst.zero_()
        dst[:old_dim] = old
        return dst

    if name in {"neuron_computer.W", "neuron_computer.G"}:
        # Fast-path input is the four-way drive; widen each part in place.
        dst.zero_()
        parts = int(old.shape[-1]) // int(old_dim)
        for part in range(parts):
            old_lo = part * old_dim
            new_lo = part * new_dim
            dst[..., new_lo:new_lo + old_dim] = old[..., old_lo:old_lo + old_dim]
        return dst
    if name == "neuron_computer.Q":
        # Result predictions are D-wide; new coordinates are born silent.
        dst.zero_()
        dst[..., :old_dim] = old[..., :old_dim]
        return dst

    raise RuntimeError(
        f"no structural-growth mapping for {name}: {tuple(old.shape)} -> {tuple(template.shape)}"
    )


def _optimizer_tensor(
    name: str,
    old: torch.Tensor,
    new_param: torch.Tensor,
    old_dim: int,
    new_dim: int,
) -> torch.Tensor:
    if old.ndim == 0:
        return old.detach().clone()
    if tuple(old.shape) == tuple(new_param.shape):
        return old.detach().clone()
    return _model_tensor(
        name,
        old.detach().cpu(),
        torch.zeros_like(new_param, device="cpu"),
        old_dim,
        new_dim,
    )


def _require_closed_neuron_bank(model: Brain3BlockLM) -> None:
    bank = getattr(model, "neuron_computer", None)
    if bank is None:
        return
    if bank.gate_value != 0.0 or bank.learning_enabled:
        raise RuntimeError(
            "structural growth requires the neuron-computer bank gate and "
            "learning to be closed (set_neuron_gate(0), "
            "set_neuron_learning(False)) before widening")


def widen_model(parent: Brain3BlockLM, new_dim: int, *, seed: int = 0) -> Brain3BlockLM:
    _require_closed_neuron_bank(parent)
    old_cfg = parent.config
    old_dim = int(old_cfg.dim)
    new_dim = int(new_dim)
    if new_dim <= old_dim:
        raise ValueError(f"new_dim must be greater than {old_dim}")
    if new_dim > 4096:
        raise ValueError("public ThoughtState width is capped at 4096; grow internal residual capacity")
    if parent.config.mismatch_legacy_dim is not None or parent.config.address_repair_rows:
        raise ValueError("repaired public state cannot be widened; grow internal residual capacity")

    observed = (
        old_dim
        if old_cfg.mismatch_observed_dim is None
        else int(old_cfg.mismatch_observed_dim)
    )
    child_cfg = replace(
        old_cfg,
        dim=new_dim,
        mismatch_observed_dim=observed,
        growth_base_dim=old_dim,
        growth_gate=0.0,
    )
    cpu_rng = torch.random.get_rng_state()
    torch.manual_seed(int(seed))
    try:
        child = Brain3BlockLM(child_cfg)
    finally:
        torch.random.set_rng_state(cpu_rng)

    parent_state = parent.state_dict()
    child_state = child.state_dict()
    if parent_state.keys() != child_state.keys():
        raise RuntimeError("parent/child parameter names differ")
    mapped = {
        name: _model_tensor(
            name,
            parent_state[name].detach().cpu(),
            child_state[name].detach().cpu(),
            old_dim,
            new_dim,
        )
        for name in parent_state
    }
    child.load_state_dict(mapped, strict=True)
    return child


def migrate_optimizer(
    parent: Brain3BlockLM,
    parent_optimizer: DMLFriendlyAdamW,
    child: Brain3BlockLM,
) -> DMLFriendlyAdamW:
    if len(parent_optimizer.param_groups) != 1:
        raise RuntimeError("structural growth requires one optimizer parameter group")
    group = parent_optimizer.param_groups[0]
    child_optimizer = DMLFriendlyAdamW(
        child.parameters(),
        lr=float(group["lr"]),
        betas=tuple(group["betas"]),
        eps=float(group["eps"]),
        weight_decay=float(group["weight_decay"]),
    )
    old_dim = int(parent.config.dim)
    new_dim = int(child.config.dim)
    parent_named = dict(parent.named_parameters())
    child_named = dict(child.named_parameters())
    if parent_named.keys() != child_named.keys():
        raise RuntimeError("parent/child parameter names differ")

    for name, child_param in child_named.items():
        source = parent_optimizer.state.get(parent_named[name])
        if not source:
            continue
        migrated: dict[str, Any] = {}
        for key, value in source.items():
            if key == "growth_age":
                raise ValueError("unpublished growth ages require explicit migration")
            if key == "coordinate_ages":
                migrated[key] = copy.deepcopy(value)
                if name == "liquid.drive.weight" and old_dim != new_dim:
                    mapped_ages = []
                    for region in value:
                        for part in range(4):
                            lo = max(region['box'][1][0], part*old_dim)
                            hi = min(region['box'][1][1], (part+1)*old_dim)
                            if lo < hi:
                                box = copy.deepcopy(region['box'])
                                box[1] = [lo+part*(new_dim-old_dim), hi+part*(new_dim-old_dim)]
                                mapped_ages.append({'box': box, 'step': region['step']})
                    migrated[key] = mapped_ages
                continue
            if torch.is_tensor(value):
                migrated[key] = _optimizer_tensor(
                    name,
                    value,
                    child_param.detach().cpu(),
                    old_dim,
                    new_dim,
                )
            else:
                migrated[key] = copy.deepcopy(value)
        child_optimizer.state[child_param] = migrated
        old_shape = tuple(parent_named[name].shape)
        if old_shape != tuple(child_param.shape):
            inherited = [[[0, size] for size in old_shape]]
            if name == "liquid.drive.weight":
                inherited = [[[0, old_dim], [part*new_dim, part*new_dim+old_dim]]
                             for part in range(4)]
            uncovered = [[[0, size] for size in child_param.shape]]
            for keep in inherited:
                remaining = []
                for box in uncovered:
                    intersection = [[max(a[0], b[0]), min(a[1], b[1])]
                                    for a, b in zip(box, keep)]
                    if any(lo >= hi for lo, hi in intersection):
                        remaining.append(box); continue
                    core = copy.deepcopy(box)
                    for axis, (lo, hi) in enumerate(intersection):
                        if core[axis][0] < lo:
                            piece = copy.deepcopy(core); piece[axis][1] = lo
                            remaining.append(piece); core[axis][0] = lo
                        if hi < core[axis][1]:
                            piece = copy.deepcopy(core); piece[axis][0] = hi
                            remaining.append(piece); core[axis][1] = hi
                uncovered = remaining
            for box in uncovered:
                child_optimizer.fresh_coordinates(child_param, box)
    return child_optimizer


def extend_context_model(
    parent: Brain3BlockLM,
    residual_dilations: tuple[int, ...] = FULL_BLOCK_CONTEXT_DILATIONS,
) -> Brain3BlockLM:
    """Add zero-born residual causal convolutions without changing outputs."""
    if tuple(parent.config.context_residual_dilations):
        raise ValueError("context residual stack already exists")
    residual_dilations = tuple(int(item) for item in residual_dilations)
    if not residual_dilations or any(item <= 0 for item in residual_dilations):
        raise ValueError("invalid context residual dilations")
    child_cfg = replace(
        parent.config,
        context_residual_dilations=residual_dilations,
    )
    child = Brain3BlockLM(child_cfg)
    incompatible = child.load_state_dict(parent.state_dict(), strict=False)
    expected_missing = {
        name
        for name in child.state_dict()
        if name.startswith("encoder.residual_convs.")
    }
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "context extension changed inherited parameter names: "
            f"missing={incompatible.missing_keys} unexpected={incompatible.unexpected_keys}"
        )
    for name, tensor in child.state_dict().items():
        if name in expected_missing and torch.count_nonzero(tensor).item() != 0:
            raise RuntimeError("new context residual parameters must be born at zero")
    return child


def extend_identity_bypass_model(parent: Brain3BlockLM) -> Brain3BlockLM:
    """Add a zero-born full-dimensional token-identity residual path."""
    if parent.config.context_identity_bypass:
        raise ValueError("current checkpoint already has the identity bypass")
    child_cfg = replace(parent.config, context_identity_bypass=True)
    child = Brain3BlockLM(child_cfg)
    incompatible = child.load_state_dict(parent.state_dict(), strict=False)
    expected_missing = {"encoder.identity_residual_gate"}
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "identity bypass changed inherited parameter names: "
            f"missing={incompatible.missing_keys} unexpected={incompatible.unexpected_keys}"
        )
    gate = child.encoder.identity_residual_gate
    if gate is None or torch.count_nonzero(gate).item() != 0:
        raise RuntimeError("identity residual gate must be born exactly at zero")
    return child


def expand_cognitive_model(
    parent: Brain3BlockLM,
    *,
    hidden_dim: int = DEFAULT_COGNITIVE_EXPANSION_HIDDEN,
    blocks: int = DEFAULT_COGNITIVE_EXPANSION_BLOCKS,
    seed: int = 20261016,
) -> Brain3BlockLM:
    """Add zero-born residual capacity *inside* the one recurrent F.

    Unlike ``widen_model``, this deliberately keeps ``config.dim`` and every
    external 4096D interface unchanged.  The 128k embedding/lm_head therefore
    do not grow.  New D->H->D residual blocks are born behind a zero cognitive
    gate and with zero output projections, so the inherited function is exact.
    """
    hidden_dim = int(hidden_dim)
    blocks = int(blocks)
    if hidden_dim <= 0 or blocks <= 0:
        raise ValueError("cognitive expansion requires positive hidden_dim and blocks")
    if int(parent.config.cognitive_expansion_blocks) != 0:
        raise ValueError("current model already has cognitive expansion blocks")
    if float(parent.config.growth_gate) != 1.0:
        raise ValueError("inherited structural growth gate must be fully open before F expansion")

    child_cfg = replace(
        parent.config,
        cognitive_expansion_hidden=hidden_dim,
        cognitive_expansion_blocks=blocks,
        cognitive_growth_gate=0.0,
    )
    cpu_rng = torch.random.get_rng_state()
    torch.manual_seed(int(seed))
    try:
        child = Brain3BlockLM(child_cfg)
    finally:
        torch.random.set_rng_state(cpu_rng)

    incompatible = child.load_state_dict(parent.state_dict(), strict=False)
    expected_missing = {
        f"cognitive_expansion.{index}.{name}"
        for index in range(blocks)
        for name in ("up.weight", "up.bias", "down.weight", "down.bias")
    }
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "cognitive expansion changed inherited parameter names: "
            f"missing={incompatible.missing_keys} unexpected={incompatible.unexpected_keys}"
        )
    for index, block in enumerate(child.cognitive_expansion):
        if torch.count_nonzero(block.down.weight).item() != 0:
            raise RuntimeError(f"cognitive block {index} output weight must be born at zero")
        if torch.count_nonzero(block.down.bias).item() != 0:
            raise RuntimeError(f"cognitive block {index} output bias must be born at zero")
    if child.config.dim != parent.config.dim:
        raise RuntimeError("internal cognitive expansion must not change ThoughtState width")
    return child


def _remap_optimizer_state_by_name(raw_optimizer, parent, child):
    """Preserve all historical Adam state while adding state-less new params."""
    groups = raw_optimizer.get("param_groups") or []
    if len(groups) != 1:
        raise RuntimeError("context extension requires one optimizer parameter group")
    old_names = [name for name, _ in parent.named_parameters()]
    new_names = [name for name, _ in child.named_parameters()]
    old_ids = list(groups[0]["params"])
    if len(old_ids) != len(old_names):
        raise RuntimeError("optimizer/model parameter order mismatch before context extension")
    old_id_to_name = dict(zip(old_ids, old_names))
    new_name_to_id = {name: index for index, name in enumerate(new_names)}
    if not set(old_names).issubset(new_name_to_id):
        raise RuntimeError("context extension lost inherited optimizer parameters")
    new_state = {}
    for old_id, state in raw_optimizer.get("state", {}).items():
        name = old_id_to_name.get(old_id)
        if name is None:
            raise RuntimeError("optimizer state references an unknown old parameter")
        new_state[new_name_to_id[name]] = state
    group = copy.deepcopy(groups[0])
    group["params"] = list(range(len(new_names)))
    return {"state": new_state, "param_groups": [group]}


@torch.no_grad()
def preservation_report(
    parent: Brain3BlockLM,
    child: Brain3BlockLM,
    *,
    seed: int = 1234,
    length: int = 48,
) -> dict[str, float]:
    """One deterministic preservation check covering language and recurrent paths."""
    _require_closed_neuron_bank(parent)
    _require_closed_neuron_bank(child)
    if parent.config.vocab_size != child.config.vocab_size:
        raise ValueError("vocabulary changed during structural growth")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    tokens = torch.randint(1, parent.config.vocab_size, (1, int(length)), generator=generator)
    anchors = sorted({max(1, length // 3), max(2, 2 * length // 3), length - 2})
    ticks = min(2, parent.config.ticks)
    parent.eval()
    child.eval()
    language_parent = parent.language_logits(tokens)
    language_child = child.language_logits(tokens)
    reasoning_parent = parent.reasoning_logits(tokens, anchors=anchors, ticks=ticks)["logits"]
    reasoning_child = child.reasoning_logits(tokens, anchors=anchors, ticks=ticks)["logits"]
    final_parent = parent.forward_final(tokens, ticks=ticks)
    final_child = child.forward_final(tokens, ticks=ticks)
    return {
        "language_max_abs": float((language_parent - language_child).abs().max().item()),
        "reasoning_max_abs": float((reasoning_parent - reasoning_child).abs().max().item()),
        "final_max_abs": float((final_parent - final_child).abs().max().item()),
    }


def widen_checkpoint(
    checkpoint_path: str | Path,
    new_dim: int,
    *,
    seed: int = 0,
    preservation_tolerance: float = 2e-5,
) -> dict[str, Any]:
    """Atomically widen the one current checkpoint after one preservation check."""
    path = Path(checkpoint_path).resolve()
    if path.name != "brain3.pt":
        raise ValueError("structural growth may mutate only the unique brain3.pt")
    raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    parent_cfg = BlockLMConfig(**raw["config"])
    parent = Brain3BlockLM(parent_cfg)
    parent.load_state_dict(raw["model"], strict=True)

    group = raw["optimizer"]["param_groups"][0]
    parent_optimizer = DMLFriendlyAdamW(
        parent.parameters(),
        lr=float(group["lr"]),
        betas=tuple(group["betas"]),
        eps=float(group["eps"]),
        weight_decay=float(group["weight_decay"]),
    )
    parent_optimizer.load_state_dict(raw["optimizer"])

    child = widen_model(parent, int(new_dim), seed=seed)
    child_optimizer = migrate_optimizer(parent, parent_optimizer, child)
    report = preservation_report(parent, child)
    worst = max(report.values())
    if worst > float(preservation_tolerance):
        raise RuntimeError(
            f"structural growth changed inherited function: {worst:.6g} > {preservation_tolerance:.6g}"
        )

    extra = dict(raw.get("extra") or {})
    if bool(extra.get("sensory_trained", False)) and extra.get("sensory_state") is None:
        raise RuntimeError("trained sensory frontend is missing from the current checkpoint")
    history = list(extra.get("structural_growth") or ())
    event = {
        "schema": SCHEMA,
        "at_unix": int(time.time()),
        "from_dim": int(parent_cfg.dim),
        "to_dim": int(new_dim),
        "parent_parameters": sum(parameter.numel() for parameter in parent.parameters()),
        "current_parameters": sum(parameter.numel() for parameter in child.parameters()),
        "seed": int(seed),
        "preservation": report,
        "preservation_tolerance": float(preservation_tolerance),
        "inherited_global_step": int(raw.get("global_step", 0)),
        "inherited_seen_tokens": int(raw.get("seen_tokens", 0)),
    }
    history.append(event)
    extra["structural_growth"] = history
    extra.pop("growth_lineage", None)
    extra.pop("episodic_policy_state", None)
    extra.pop("episodic_policy_trained", None)
    extra.pop("growth_warmup", None)

    grown = dict(raw)
    grown["model"] = {name: tensor.detach().cpu() for name, tensor in child.state_dict().items()}
    grown["optimizer"] = child_optimizer.state_dict()
    grown["config"] = asdict(child.config)
    grown["extra"] = extra
    save_ckpt(grown, str(path), stream_tensors=True)
    return event


def extend_context_checkpoint(
    checkpoint_path: str | Path,
    residual_dilations: tuple[int, ...] = FULL_BLOCK_CONTEXT_DILATIONS,
    *,
    minimum_receptive_field: int = 4096,
    preservation_tolerance: float = 2e-5,
) -> dict[str, Any]:
    """Atomically extend the unique checkpoint to full-block causal context."""
    path = Path(checkpoint_path).resolve()
    if path.name != "brain3.pt":
        raise ValueError("context extension may mutate only the unique brain3.pt")
    raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    parent_cfg = BlockLMConfig(**raw["config"])
    if tuple(parent_cfg.context_residual_dilations):
        raise ValueError("current checkpoint already has context residual dilations")
    parent = Brain3BlockLM(parent_cfg)
    parent.load_state_dict(raw["model"], strict=True)
    child = extend_context_model(parent, residual_dilations)
    if child.encoder.receptive_field < int(minimum_receptive_field):
        raise RuntimeError(
            f"context extension receptive field {child.encoder.receptive_field} "
            f"< required {minimum_receptive_field}"
        )
    report = preservation_report(parent, child, length=96)
    worst = max(report.values())
    if worst > float(preservation_tolerance):
        raise RuntimeError(
            f"context extension changed inherited function: {worst:.6g} "
            f"> {preservation_tolerance:.6g}"
        )
    parent_parameters = sum(parameter.numel() for parameter in parent.parameters())
    current_parameters = sum(parameter.numel() for parameter in child.parameters())
    optimizer_state = _remap_optimizer_state_by_name(raw["optimizer"], parent, child)
    event = {
        "schema": CONTEXT_SCHEMA,
        "at_unix": int(time.time()),
        "base_dilations": list(parent_cfg.dilations),
        "residual_dilations": list(child.config.context_residual_dilations),
        "old_receptive_field": int(parent.encoder.receptive_field),
        "new_receptive_field": int(child.encoder.receptive_field),
        "parent_parameters": int(parent_parameters),
        "current_parameters": int(current_parameters),
        "added_parameters": int(current_parameters - parent_parameters),
        "preservation": report,
        "preservation_tolerance": float(preservation_tolerance),
        "inherited_global_step": int(raw.get("global_step", 0)),
        "inherited_seen_tokens": int(raw.get("seen_tokens", 0)),
    }
    extra = dict(raw.get("extra") or {})
    history = list(extra.get("context_extension") or ())
    history.append(event)
    extra["context_extension"] = history
    grown = dict(raw)
    grown["model"] = {
        name: tensor.detach().cpu() for name, tensor in child.state_dict().items()
    }
    grown["optimizer"] = optimizer_state
    grown["config"] = asdict(child.config)
    grown["extra"] = extra
    del parent
    gc.collect()
    save_ckpt(grown, str(path), stream_tensors=True)
    return event


def extend_identity_bypass_checkpoint(
    checkpoint_path: str | Path,
    *,
    preservation_tolerance: float = 2e-5,
) -> dict[str, Any]:
    """Atomically add the zero-born identity bypass to the unique checkpoint."""
    path = Path(checkpoint_path).resolve()
    if path.name != "brain3.pt":
        raise ValueError("identity bypass may mutate only the unique brain3.pt")
    raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    parent_cfg = BlockLMConfig(**raw["config"])
    if parent_cfg.context_identity_bypass:
        raise ValueError("current checkpoint already has the identity bypass")
    parent = Brain3BlockLM(parent_cfg)
    parent.load_state_dict(raw["model"], strict=True)
    child = extend_identity_bypass_model(parent)
    report = preservation_report(parent, child, length=96)
    worst = max(report.values())
    if worst > float(preservation_tolerance):
        raise RuntimeError(
            f"identity bypass changed inherited function: {worst:.6g} "
            f"> {preservation_tolerance:.6g}"
        )
    parent_parameters = sum(parameter.numel() for parameter in parent.parameters())
    current_parameters = sum(parameter.numel() for parameter in child.parameters())
    optimizer_state = _remap_optimizer_state_by_name(raw["optimizer"], parent, child)
    event = {
        "schema": IDENTITY_BYPASS_SCHEMA,
        "at_unix": int(time.time()),
        "parent_parameters": int(parent_parameters),
        "current_parameters": int(current_parameters),
        "added_parameters": int(current_parameters - parent_parameters),
        "gate_parameters": int(child.config.dim),
        "preservation": report,
        "preservation_tolerance": float(preservation_tolerance),
        "inherited_global_step": int(raw.get("global_step", 0)),
        "inherited_seen_tokens": int(raw.get("seen_tokens", 0)),
    }
    extra = dict(raw.get("extra") or {})
    history = list(extra.get("context_identity_bypass") or ())
    history.append(event)
    extra["context_identity_bypass"] = history
    grown = dict(raw)
    grown["model"] = {
        name: tensor.detach().cpu() for name, tensor in child.state_dict().items()
    }
    grown["optimizer"] = optimizer_state
    grown["config"] = asdict(child.config)
    grown["extra"] = extra
    del parent
    gc.collect()
    save_ckpt(grown, str(path), stream_tensors=True)
    return event


def expand_cognitive_checkpoint(
    checkpoint_path: str | Path,
    *,
    hidden_dim: int = DEFAULT_COGNITIVE_EXPANSION_HIDDEN,
    blocks: int = DEFAULT_COGNITIVE_EXPANSION_BLOCKS,
    gate_blocks: int = 2048,
    seed: int = 20261016,
    preservation_tolerance: float = 2e-5,
) -> dict[str, Any]:
    """Atomically expand the single F while keeping its 4096D interface fixed.

    This is a Foundation-only structural handoff.  The current course must have
    been formally completed/retired with its frozen capability guard before the
    unique checkpoint may be changed.  Model/Adam/RNG/global counters stay on
    the same lineage; only new F coordinates are added with empty Adam state.
    """
    from .learning_stages import LearningStage, validate_checkpoint_contract

    path = Path(checkpoint_path).resolve()
    if path.name != "brain3.pt":
        raise ValueError("cognitive expansion may mutate only the unique brain3.pt")
    if int(gate_blocks) <= 0:
        raise ValueError("gate_blocks must be positive")
    raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if validate_checkpoint_contract(raw.get("extra")) is not LearningStage.FOUNDATION_PRETRAINING:
        raise ValueError("cognitive expansion is allowed only during Foundation pretraining")
    extra = dict(raw.get("extra") or {})
    progress = dict(extra.get("clean_pretraining") or {})
    confirmation = dict(extra.get("pretraining_confirmation") or {})
    if progress.get("status") not in {"course_complete", "course_retired"}:
        raise ValueError("cognitive expansion requires a formally finished Foundation course")
    if confirmation.get("capability_guard_passed") is not True:
        raise ValueError("cognitive expansion requires a passed frozen confirmation guard")

    parent_cfg = BlockLMConfig(**raw["config"])
    parent = Brain3BlockLM(parent_cfg)
    parent.load_state_dict(raw["model"], strict=True)
    child = expand_cognitive_model(
        parent,
        hidden_dim=int(hidden_dim),
        blocks=int(blocks),
        seed=int(seed),
    )
    report = preservation_report(parent, child, length=96)
    worst = max(report.values())
    if worst > float(preservation_tolerance):
        raise RuntimeError(
            f"cognitive expansion changed inherited function: {worst:.6g} "
            f"> {preservation_tolerance:.6g}"
        )
    parent_parameters = sum(parameter.numel() for parameter in parent.parameters())
    current_parameters = sum(parameter.numel() for parameter in child.parameters())
    optimizer_state = _remap_optimizer_state_by_name(raw["optimizer"], parent, child)
    event = {
        "schema": COGNITIVE_EXPANSION_SCHEMA,
        "at_unix": int(time.time()),
        "thought_state_dim": int(parent_cfg.dim),
        "hidden_dim": int(hidden_dim),
        "blocks": int(blocks),
        "gate_blocks": int(gate_blocks),
        "parent_parameters": int(parent_parameters),
        "current_parameters": int(current_parameters),
        "added_parameters": int(current_parameters - parent_parameters),
        "birth_gate": float(child.config.cognitive_growth_gate),
        "preservation": report,
        "preservation_tolerance": float(preservation_tolerance),
        "seed": int(seed),
        "inherited_global_step": int(raw.get("global_step", 0)),
        "inherited_seen_tokens": int(raw.get("seen_tokens", 0)),
        "predecessor_plan_identity": progress.get("plan_identity"),
        "predecessor_corpus_id": progress.get("corpus_id"),
    }
    history = list(extra.get("cognitive_expansion") or ())
    history.append(event)
    extra["cognitive_expansion"] = history

    grown = dict(raw)
    grown["model"] = {
        name: tensor.detach().cpu() for name, tensor in child.state_dict().items()
    }
    grown["optimizer"] = optimizer_state
    grown["config"] = asdict(child.config)
    grown["extra"] = extra
    del parent
    gc.collect()
    save_ckpt(grown, str(path), stream_tensors=True)
    return event


__all__ = [
    "widen_model", "migrate_optimizer", "preservation_report", "widen_checkpoint",
    "extend_context_model", "extend_context_checkpoint", "FULL_BLOCK_CONTEXT_DILATIONS",
    "extend_identity_bypass_model", "extend_identity_bypass_checkpoint",
    "expand_cognitive_model", "expand_cognitive_checkpoint",
    "DEFAULT_COGNITIVE_EXPANSION_HIDDEN", "DEFAULT_COGNITIVE_EXPANSION_BLOCKS",
]
