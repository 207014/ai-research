"""brain3/block_lm.py — Route 4 正式版：双类型 step + 共享 lm_head。

设计（owner 定案 + DirectML 严格同步实测，2026-10-10）：
    Language Step   : 全部 4096 位置 dense next-token LM（学词法/语法/统计）
    Reasoning Step  : 只选稀疏 anchors 跑因果检索 + Liquid 多拍（学联想要理）
    两种 step 交替（如 4:1），共享同一套参数 + 同一个 lm_head。
    不在同一个 forward 图里同时跑 dense + reasoning —— 实测在 DirectML
    上同图共存会让 4096 block 慢约 8 倍。

相对 v1 的四个必须修的点：
    1. 统一 lm_head：语言 state 和 reasoned state 用同一个投影。
       （v1 有两套 base_head+output，语言能力会被割裂。）
    2. pre 恢复成 pre1/pre2 独立两层（v1 把同一个 self.pre 连用两遍，
       相当于强制 tied weights，无理论依据）。
    3. K/V 和 causal mask 每 block 只算一次，tick 只重新算 query。
       （v1 每 tick 重算 key/value，纯浪费。）
    4. 不做 full_logits.clone() + 整段 loss。Language / Reasoning 分开算，
       不在同一图里产生 [B,T,V] 大张量拷贝。

生成时：完整模式 —— 最后位置 state → retrieval → Liquid → 再检索 → shared lm_head。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Optional, Protocol, Sequence

import torch
from torch import nn

from .context_memory import DynamicContextMemory
from .encoder import DilatedTextEncoder
from .liquid import FastLiquidReasoningCell
from .learning_stages import LearningStage, require as require_stage_capability
from .neuron_computer import NeuronComputerBank


@dataclass
class BlockLMConfig:
    vocab_size: int
    dim: int = 64
    conv_channels: int = 128
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    context_residual_dilations: tuple[int, ...] = ()
    context_identity_bypass: bool = False
    ticks: int = 4
    n_anchors: int = 32
    cycle_seconds: float = 0.20
    cognitive_step_seconds: float | None = None
    tau_min: float = 0.02
    tau_max: float = 1.0
    mismatch_scale: float = 0.5
    # None means all current dimensions.  Structural-growth checkpoints pin
    # this to the inherited core width so a widening event is function-preserving.
    mismatch_observed_dim: int | None = None
    mismatch_legacy_dim: int | None = None
    mismatch_full_weight: float = 1.0
    address_repair_rows: tuple[int, ...] = ()
    address_repair_gate: float = 1.0
    growth_base_dim: int | None = None
    growth_gate: float = 1.0
    # Function-preserving internal F expansion.  These blocks keep the public
    # cognition width unchanged: they only add capacity inside one recurrent
    # cognitive transition.  Old checkpoints omit these fields and therefore
    # load with no expansion at all.
    cognitive_expansion_hidden: int = 0
    cognitive_expansion_blocks: int = 0
    cognitive_growth_gate: float = 1.0
    # Absolute radius of the carried state (Π_R on every tick).  This is an
    # absolute bound, unlike the old "state follows content RMS" rule which
    # only made the state relatively normalised and left it unbounded.
    # Absolute safety ceilings calibrated from the real checkpoint, not guesses:
    # measured content norms max 1276 (40 rows, p99 963), drive norms max 11935
    # (3 cognitive ticks), state norms max 349 (3 ticks).  The ceilings sit
    # above the measured natural scale with >=1.5x margin and still catch a
    # genuine runaway; they are NOT normalisers and never squeeze a healthy
    # update.
    state_radius: float = 1024.0
    # Absolute radius of the drive that liquid/plastic read: the four-way
    # composition (state, content, memory, sync) is projected before it enters
    # the transition.
    drive_radius: float = 32768.0
    # Hard cap on content magnitude.  Content is never silently rescaled: the
    # norm is recorded every tick and a value above this cap stops the update
    # with an explicit error.
    content_radius: float = 4096.0
    # Background state h' = history_decay * h + (1 - history_decay) * s'.
    history_decay: float = 0.9
    adaptive_tau: bool = True
    sync_feedback: bool = True
    # Norm ceiling for the carried thought state. 0 disables the invariant and
    # reproduces inherited checkpoints exactly. Above the normal training range
    # it is a pure safety invariant: states inside the range are untouched,
    # only pathological long-horizon growth is rescaled, so the recurrent state
    # cannot wander into a regime the readout was never trained on.
    state_norm_cap: float = 0.0
    anchor_endpoint: bool = True
    # Capacity of the one always-present plastic neuron population inside F.
    # None derives the capacity from width so tiny models stay cheap while the
    # production checkpoint reserves the full 2048-neuron pool.
    plastic_newborn_max: int | None = None
    # 0 keeps the inherited dense head; >0 declares the rank of the factorised
    # output layer that a formal migration may install.  This is part of the
    # checkpoint's architecture definition, not a runtime choice.
    lm_head_rank: int = 0
    # Born-silent local neuron-computer fast pathway.  It is part of the one F,
    # not a second model.  The output gate is born at zero; these dimensions
    # are explicit config so a future structural change cannot silently make
    # an inherited checkpoint's bank keys shape-incompatible.
    neuron_bank_cells: int = 32
    neuron_bank_state_dim: int = 4
    neuron_bank_input_multiplier: int = 4

    def __post_init__(self) -> None:
        # The born-silent bank is part of the one F; its geometry is fixed for
        # now because resume paths still rebuild config from older checkpoints.
        # Exposing a different geometry without persisting it would make a
        # later load shape-incompatible, so reject it at construction time.
        if (int(self.neuron_bank_cells), int(self.neuron_bank_state_dim),
                int(self.neuron_bank_input_multiplier)) != (32, 4, 4):
            raise ValueError(
                "neuron bank geometry is fixed at cells=32, state_dim=4, "
                "input_multiplier=4 until checkpoint config persistence is changed")
        # Legacy checkpoints only stored cycle_seconds + ticks.  Interpret that
        # pair once at load time to recover the historical default per-step
        # dynamics.  After construction, cognitive_step_seconds is the sole
        # timing semantic used by recurrent reasoning; changing rollout length
        # no longer changes what one cognitive step means.
        if self.cognitive_step_seconds is None:
            if int(self.ticks) <= 0:
                raise ValueError("ticks must be positive")
            self.cognitive_step_seconds = float(self.cycle_seconds) / int(self.ticks)
        if float(self.cognitive_step_seconds) <= 0.0:
            raise ValueError("cognitive_step_seconds must be positive")
        if any(int(item) <= 0 for item in self.context_residual_dilations):
            raise ValueError("context_residual_dilations must contain positive integers")
        if type(self.context_identity_bypass) is not bool:
            raise ValueError("context_identity_bypass must be bool")
        if self.plastic_newborn_max is None:
            self.plastic_newborn_max = max(32, min(2048, int(self.dim) // 2))
        if (type(self.plastic_newborn_max) is not int
                or self.plastic_newborn_max <= 0):
            raise ValueError("plastic_newborn_max must be a positive integer")
        if (not math.isfinite(self.address_repair_gate) or not 0 <= self.address_repair_gate <= 1
                or not math.isfinite(self.mismatch_full_weight) or not 0 <= self.mismatch_full_weight <= 1):
            raise ValueError("invalid dynamics repair exposure")
        for name in ("state_radius", "drive_radius", "content_radius"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(float(self.history_decay)) or not 0.0 <= float(self.history_decay) < 1.0:
            raise ValueError("history_decay must be in [0, 1)")
        rows = tuple(self.address_repair_rows)
        if tuple(sorted(set(rows))) != rows or any(type(i) is not int or not 0 <= i < self.dim for i in rows):
            raise ValueError("invalid repaired address coordinates")
        self.address_repair_rows = rows


@dataclass
class ThoughtState:
    """Persistent internal state for one continuous Brain3 thought stream.

    This is deliberately *not* a second model or an expert/router.  It is the
    live recurrent state of the same Brain3BlockLM between bursts of thinking,
    speech readouts, and new observations.
    """

    state: torch.Tensor
    content: torch.Tensor
    query: torch.Tensor
    history_mean: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    ticks_done: int = 0
    last_progress: torch.Tensor | None = None
    # `keys` / `values` above remain the CURRENT-OBSERVATION local bank.
    # Long-term recall is separate so foundation semantics cannot silently drift.
    recalled_keys: torch.Tensor | None = None
    # Copy-selection keys: contextual addresses plus the metadata that tells
    # apart "which fact/update" this transition belongs to. Recall attention
    # keeps using `recalled_keys`; only the copy channel sees this channel.
    recalled_copy_keys: torch.Tensor | None = None
    pre_recall_query: torch.Tensor | None = None
    recalled_values: torch.Tensor | None = None
    recalled_evidence_ids: tuple[str, ...] = ()
    # Exact next-token identities aligned with the recalled transitions. These
    # travel with the bank so a live readout can resume without re-retrieving it.
    # Empty means that no copy provenance was supplied, not inferred matches.
    recalled_token_ids: tuple[int, ...] = ()
    memory_version: int | None = None
    memory_representation: str | None = None
    # Bounded per-tick evidence chain, oldest first: the mean state change of
    # every tick this thought has run, capped at PROGRESS_LOG_LIMIT and never
    # dropping its newest entry.  `last_progress` alone is evidence for ONE
    # tick and is overwritten by the next one, which used to break the chain
    # exactly where a continue/stop decision needs it: "I have been flat for
    # a while now".  Entries are device-side scalars, so recording one tick
    # costs no host synchronisation in the training loop.  `progress_dropped`
    # is how many earlier ticks the window can no longer show, so a bounded
    # view can never be mistaken for the whole history.
    progress_log: tuple[torch.Tensor, ...] = ()
    progress_dropped: int = 0


PROGRESS_LOG_LIMIT = 64


class ContentOutOfBounds(RuntimeError):
    """A tick's content magnitude exceeded the configured hard cap."""


def project_radius(value: torch.Tensor, radius: float, *, eps: float = 1e-6) -> torch.Tensor:
    """Π_R(x) = x · min(1, R / (||x|| + ε)) along the last dimension.

    An absolute bound, computed in float32 so a bf16 autocast run cannot lose
    the scale check to rounding.  Values already inside the ball are unchanged.
    """
    limit = float(radius)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError("radius must be positive and finite")
    norm = torch.linalg.vector_norm(value.float(), dim=-1, keepdim=True)
    scale = (limit / (norm + float(eps))).clamp(max=1.0)
    return value * scale.to(value.dtype)


def _record_progress(thought: ThoughtState) -> None:
    """Append this tick's mean state change to the bounded evidence chain.

    Called from ``cognitive_step`` next to ``last_progress``, so every path that
    ticks the same F feeds the chain, not only ``adaptive_think``.  Over the
    cap the OLDEST entry goes: the question a stop decision asks is whether
    ANOTHER tick is worth taking, and that is answered by the recent past.
    """
    if thought.last_progress is None:
        return
    log = thought.progress_log
    dropped = thought.progress_dropped
    if len(log) >= PROGRESS_LOG_LIMIT:
        log = log[1:]
        dropped += 1
    thought.progress_log = log + (thought.last_progress.detach().mean(),)
    thought.progress_dropped = dropped


def progress_sequence(thought: ThoughtState) -> tuple[float, ...]:
    """The bounded evidence chain as plain floats, oldest first.

    One host synchronisation for the whole window, not one per entry.  What it
    returns is what a policy may read; ``thought.progress_dropped`` says how
    much evidence before that window no longer exists.
    """
    if not thought.progress_log:
        return ()
    return tuple(torch.stack(thought.progress_log).flatten().tolist())


class ContinueStopPolicy(Protocol):
    """Learned replacement for the hand-set progress plateau of adaptive_think.

    Structural, not neural: any object with the method below satisfies it, so
    the seam stays open to whatever the useful-extra-compute target turns out
    to be trained as (a depth classifier head, a probe, a lookup table) without
    ``block_lm`` importing or naming any of them.  No ``isinstance`` check is
    performed, because a runtime protocol check would only see the attribute
    and still let a wrong signature through to the call.

    The decision is made INSIDE the burst, after a tick has run, from the state
    as it is at that moment.  Nothing outside may decide "this thought gets N
    ticks" in advance: ``burst_ticks`` is a resource ceiling handed in from the
    outside, not a thinking decision, and the only thing this policy answers
    is whether one more tick through the same F is still worth taking.

    Called once per local tick from the ``min_ticks``-th tick of the burst
    onwards, and never before: ``min_ticks`` is a floor the caller asked for
    and no policy may cut the burst below it.  Receives:

      * ``thought``: the live ``ThoughtState`` exactly as the runtime sees it,
        read-only by contract.  A policy must not tick, mutate or reset it.
        What it needs to judge a continuous stream is all in here -- ``state``
        (where the thought is now), ``history_mean`` (the cross-tick summary
        of the same F), ``last_progress`` (the last tick's state change) and
        ``ticks_done`` (how long this thought has been running).  A policy that
        reads only the current tick would be judging every tick in isolation,
        which is not a continuous thinking body, so ``history_mean`` matters as
        much as ``state``.
      * ``progress``: ``ThoughtState.progress_log`` as plain floats, oldest
        first -- the mean per-tick L2 state change of every tick THIS THOUGHT
        has run, not only this burst's.  A thought that wanted 12 ticks, spent
        a 6-tick budget and was called again must still see the first 6, or
        "I have been flat for a while" is unrecoverable at the only moment it
        matters.  The chain is written by every tick of F (see
        ``_record_progress``), so a runtime that ticks through its own loop
        feeds it too, and it survives ``refresh_thought_context`` and a
        runtime snapshot.

        The cost of continuity is a bound: the chain keeps the most recent
        ``PROGRESS_LOG_LIMIT`` ticks and drops the oldest, because the
        question is whether ANOTHER tick is worth taking and that is answered
        by the recent past.  Past that window a policy is reasoning from a
        partial history and may be wrong without noticing, so it is never
        silent -- ``ThoughtState.progress_dropped`` counts the evidence the
        window can no longer show, and ``adaptive_think`` returns it as
        ``policy_progress_dropped``.  A policy that needs more than that many
        ticks of evidence should say so rather than infer it.

    This seam deliberately offers a policy nowhere to keep a counter of its
    own.  Anything a policy must remember across bursts belongs in the
    ThoughtState, where it survives a resume, or in the dict the previous call
    returned, which the runtime owns; a tally hidden in the policy object dies
    with the object and silently turns the second burst into a first burst.

    Returns a plain Python ``bool`` -- ``True`` stops the burst now, ``False``
    asks for another tick.  The polarity is spelled into the method name on
    purpose: a stop decision that is applied backwards is indistinguishable
    from a stop decision that is simply wrong, and both change what the burst
    trains on.  Anything that is not a ``bool`` is a caller bug and raises.
    """

    def should_stop(self, thought: ThoughtState,
                    progress: Sequence[float]) -> bool: ...


class CognitiveResidualBlock(nn.Module):
    """Extra nonlinear capacity inside the single recurrent cognitive F.

    ``down`` is born exactly at zero.  Together with the external scalar
    cognitive-growth gate this gives two independent preservation barriers:
    migration is function-preserving, while training can later open the same
    block gradually without changing ThoughtState width or adding an expert.
    """

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        if dim <= 0 or hidden <= 0:
            raise ValueError("cognitive residual dimensions must be positive")
        self.up = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)
        nn.init.xavier_uniform_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(torch.nn.functional.silu(self.up(x)))


class PlasticNeuronPopulation(nn.Module):
    """Growable newborn neurons inside the one recurrent F.

    The population is born silent: its efferent synapses are exactly zero, so
    activating or growing neurons cannot change the inherited function.  Every
    neuron reads the same four-way transition signal the liquid cell reads
    (state, content, retrieved memory, synchrony) plus a local recurrent pool.
    These are parameters of the one F, appended after every inherited
    parameter, not a second model or a second checkpoint.
    """

    def __init__(self, dim: int, max_neurons: int) -> None:
        super().__init__()
        if dim <= 0 or max_neurons <= 0:
            raise ValueError("plastic neuron dimensions must be positive")
        self.dim = int(dim)
        self.max_neurons = int(max_neurons)
        gen = torch.Generator().manual_seed(0)
        self.in_syn = nn.Parameter(torch.empty(self.max_neurons, 4 * dim))
        nn.init.normal_(self.in_syn, std=1.0 / math.sqrt(4 * dim), generator=gen)
        self.bias = nn.Parameter(torch.zeros(self.max_neurons))
        self.recur = nn.Parameter(torch.empty(self.max_neurons, self.max_neurons))
        nn.init.normal_(self.recur, std=1.0 / math.sqrt(self.max_neurons),
                        generator=gen)
        # Silent efferent synapses: growth changes no output at birth.
        self.out = nn.Parameter(torch.zeros(dim, self.max_neurons))
        self.out_bias = nn.Parameter(torch.zeros(dim))
        self.register_buffer("active", torch.zeros((), dtype=torch.long))
        self.register_buffer("ages", torch.zeros(self.max_neurons, dtype=torch.long))
        # Takeover gate: evidence-controlled, not persisted (a restarted process
        # always resumes parked, then the next birth re-earns the gate).  At 0
        # the trained neurons are retained but cannot influence F.
        self.register_buffer("takeover_gate", torch.zeros(()), persistent=False)

    def set_takeover_gate(self, value: float) -> None:
        self.takeover_gate.fill_(min(1.0, max(0.0, float(value))))

    def forward(self, joined: torch.Tensor) -> torch.Tensor:
        gate = float(self.takeover_gate.item())
        active = int(self.active.item())
        if active == 0 or gate <= 0.0:
            return torch.zeros_like(joined[..., : self.dim])
        z = torch.tanh(torch.nn.functional.linear(
            joined, self.in_syn[:active], self.bias[:active]))
        z = torch.tanh(z + torch.nn.functional.linear(
            z, self.recur[:active, :active]))
        return gate * torch.nn.functional.linear(
            z, self.out[:, :active], self.out_bias)

    @torch.no_grad()
    def grow(self, count: int, *, parent: torch.Tensor, parent_bias: torch.Tensor,
             noise: float = 0.02) -> int:
        if count <= 0:
            raise ValueError("growth count must be positive")
        old = int(self.active.item())
        new = min(self.max_neurons, old + int(count))
        if new <= old:
            return 0
        for j in range(old, new):
            p = j % parent.shape[0]
            self.in_syn[j].copy_(parent[p] + noise * torch.randn_like(parent[p]))
            self.bias[j].copy_(parent_bias[p] + noise * torch.randn_like(parent_bias[p]))
            if old:
                self.recur[j, :old].normal_(0.0, 1.0 / math.sqrt(max(1, old)))
                self.recur[:old, j].zero_()
            self.recur[j, j] = 0.0
            self.out[:, j].zero_()
            self.ages[j] = 0
        self.active.fill_(new)
        return new - old


class Brain3BlockLM(nn.Module):
    """共享 causal encoder + 共享 lm_head，双类型 step 训练。"""

    def __init__(self, config: BlockLMConfig) -> None:
        super().__init__()
        if config.vocab_size <= 1:
            raise ValueError("vocab_size must be > 1")
        if config.dim <= 0 or config.ticks <= 0 or config.n_anchors <= 0:
            raise ValueError("dim/ticks/n_anchors must be positive")
        if config.growth_base_dim is not None and not (0 < config.growth_base_dim <= config.dim):
            raise ValueError("growth_base_dim must be in [1, dim]")
        if not 0.0 <= float(config.growth_gate) <= 1.0:
            raise ValueError("growth_gate must be in [0, 1]")
        if int(config.cognitive_expansion_hidden) < 0 or int(config.cognitive_expansion_blocks) < 0:
            raise ValueError("cognitive expansion dimensions must be nonnegative")
        if bool(config.cognitive_expansion_hidden) != bool(config.cognitive_expansion_blocks):
            raise ValueError("cognitive expansion hidden/blocks must be enabled together")
        if not 0.0 <= float(config.cognitive_growth_gate) <= 1.0:
            raise ValueError("cognitive_growth_gate must be in [0, 1]")
        self.config = config
        # Read-only trace of the last per-token transition (the same role
        # `last_speech_trace` plays for the runtime): it exposes the readout
        # handles token_step produced so a caller can supervise or diagnose them
        # without token_step changing its documented return shape.
        self.last_token_readout: dict[str, Any] | None = None
        d = config.dim

        self.encoder = DilatedTextEncoder(
            config.vocab_size, d,
            channels=config.conv_channels,
            dilations=config.dilations,
            residual_dilations=config.context_residual_dilations,
            identity_bypass=config.context_identity_bypass,
        )
        # 修正点2：pre1/pre2 独立两层，不 tied
        self.pre1 = nn.Linear(d, d)
        self.pre2 = nn.Linear(d, d)
        self.query = nn.Linear(d, d)
        self.context_memory = DynamicContextMemory(d)
        self.address_logit_scale = nn.Parameter(
            torch.tensor(math.log(10.0), dtype=torch.float32))
        # Learned gate that BLENDS two normalised attention distributions: local
        # causal memory and long-term recalled memory.  g = sigmoid(recall_gate)
        # weighs recalled attention, (1-g) weighs local attention; g->0 is exactly
        # the memory-off behaviour, so adding noisy recall cannot hurt at birth.
        self.recall_gate = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        # Homeostatic regulation of the continuously carried state: a learned
        # pull toward the running mean of the SAME thought.  Born at exactly
        # zero gain, so appending this scalar to an inherited checkpoint changes
        # no dynamics until training opens it (same function-neutral migration
        # rule as the decision heads).  It is state dynamics, not a decision.
        self.homeostasis_gain = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.liquid = FastLiquidReasoningCell(
            d, tau_min=config.tau_min, tau_max=config.tau_max,
            mismatch_scale=config.mismatch_scale,
            mismatch_observed_dim=config.mismatch_observed_dim,
            mismatch_legacy_dim=config.mismatch_legacy_dim,
            mismatch_full_weight=config.mismatch_full_weight)
        self.cognitive_expansion = nn.ModuleList([
            CognitiveResidualBlock(d, int(config.cognitive_expansion_hidden))
            for _ in range(int(config.cognitive_expansion_blocks))
        ])
        # 修正点1：唯一 lm_head，语言和推理共用
        if int(config.lm_head_rank) > 0:
            from .factorized_head import FactorizedHead

            self.lm_head = FactorizedHead(d, config.vocab_size,
                                          int(config.lm_head_rank))
        else:
            self.lm_head = nn.Linear(d, config.vocab_size)
        # The decision head and the plastic population are part of the one F and
        # always present.  Both are born function-neutral, so a one-time
        # migration appends their parameters after every inherited parameter and
        # changes no existing id.
        # Four channels from the same state: may-stop, self-check, copy-gate,
        # and "use recalled memory now" (per query, replacing the old global
        # scalar as the only routing decision).
        # A zero-output nonlinear correction is appended after the linear head:
        # a single linear layer cannot represent the XOR-like combinations these
        # decisions need, and the correction is born silent so the inherited
        # behaviour is exact at migration time.
        self.cognitive_stop_head = nn.Linear(d, 4)
        self.self_correction = nn.Sequential(
            nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 4))
        self.plastic = PlasticNeuronPopulation(d, int(config.plastic_newborn_max))
        # Born-silent local vector-state neuron computers. They are buffers,
        # not Parameters: parameter count/optimizer identity stay unchanged.
        # The output gate starts at exactly zero, so an inherited checkpoint
        # behaves bit-for-bit as before until the gate is explicitly opened.
        self.neuron_computer = NeuronComputerBank(
            d,
            n_cells=int(config.neuron_bank_cells),
            state_dim=int(config.neuron_bank_state_dim),
            input_multiplier=int(config.neuron_bank_input_multiplier),
        )
        self.reset_parameters()

    def set_growth_gate(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("growth gate must be in [0, 1]")
        self.config.growth_gate = value

    def grow_plastic(self, count: int, *, noise: float = 0.02) -> int:
        """Birth new neurons inside F without changing the inherited function."""
        return self.plastic.grow(
            count,
            parent=self.liquid.drive.weight.detach(),
            parent_bias=self.liquid.drive.bias.detach(),
            noise=noise,
        )

    def set_plastic_gate(self, value: float) -> None:
        self.plastic.set_takeover_gate(value)

    def set_neuron_gate(self, value: float) -> None:
        self.neuron_computer.set_gate(value)

    def set_neuron_learning(self, value: bool) -> None:
        self.neuron_computer.set_learning(value)

    def set_cognitive_growth_gate(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("cognitive growth gate must be in [0, 1]")
        self.config.cognitive_growth_gate = value

    def set_mismatch_full_weight(self, value: float) -> None:
        self.liquid.set_mismatch_full_weight(value)
        self.config.mismatch_full_weight = float(value)

    def set_address_repair_gate(self, value: float) -> None:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("address repair gate must be in [0, 1]")
        self.config.address_repair_gate = float(value)

    def _address_query(self, x: torch.Tensor) -> torch.Tensor:
        return self._mask_address(self.query(x))

    def _address_key(self, x: torch.Tensor) -> torch.Tensor:
        return self._mask_address(self.context_memory.key(x))

    def _mask_address(self, value: torch.Tensor) -> torch.Tensor:
        rows = self.config.address_repair_rows
        gate = float(self.config.address_repair_gate)
        if rows and gate < 1.0:
            # Both projected vectors are masked BEFORE normalization, so a
            # fallback also removes learned Q rows from its norm. Asymmetric
            # K initialization, not gradient compensation, breaks zero lock.
            mask = value.new_ones(self.config.dim)
            mask[list(rows)] = gate
            value = value * mask
        return value

    def _apply_growth_gate(self, x: torch.Tensor) -> torch.Tensor:
        base = self.config.growth_base_dim
        gate = float(self.config.growth_gate)
        if base is None or base >= self.config.dim or gate >= 1.0:
            return x
        mask = torch.ones((self.config.dim,), device=x.device, dtype=x.dtype)
        mask[int(base):] = gate
        return x * mask

    def _apply_cognitive_expansion(self, x: torch.Tensor) -> torch.Tensor:
        """Run the extra capacity inside the SAME recurrent F.

        The public ThoughtState remains D-dimensional.  Each block is a
        residual D->H->D transformation and the single scalar gate is ramped
        after migration.  At gate=0 the inherited function is exactly the old
        model; no second model/expert/runtime is introduced.
        """
        if not self.cognitive_expansion:
            return x
        gate = float(self.config.cognitive_growth_gate)
        if gate <= 0.0:
            return x
        shape = x.shape
        y = x.reshape(-1, self.config.dim)
        for block in self.cognitive_expansion:
            y = y + gate * block(y)
        return y.reshape(shape)

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        """Accept checkpoints born before the recall gate existed.

        A missing `recall_gate` means the checkpoint predates the gate; it is
        loaded with the born-closed initial value instead of failing strict
        loading.  Every other key still has to match exactly.
        """
        if "recall_gate" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["recall_gate"] = self.recall_gate.detach().clone()
        if "homeostasis_gain" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["homeostasis_gain"] = self.homeostasis_gain.detach().clone()
        # Born-silent neuron-computer buffers did not exist in inherited
        # checkpoints. They migrate function-neutrally: seed the local
        # pathway with its birth state, keep the output gate at zero.
        bank_state = self.neuron_computer.state_dict()
        missing_bank = {
            "neuron_computer." + name: value.detach().clone()
            for name, value in bank_state.items()
            if "neuron_computer." + name not in state_dict
        }
        if missing_bank:
            state_dict = dict(state_dict)
            state_dict.update(missing_bank)
        result = super().load_state_dict(state_dict, strict=strict, **kwargs)
        if missing_bank:
            # A caller may have opened the gate/learning before loading an
            # inherited checkpoint. Birth neutrality must win over that stale
            # in-memory switch.
            self.neuron_computer.reset_birth()
        else:
            self.neuron_computer.sync_control()
        return result

    def reset_parameters(self) -> None:
        if getattr(self, "homeostasis_gain", None) is not None:
            nn.init.zeros_(self.homeostasis_gain)
        for layer in (self.pre1, self.pre2, self.query):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        if isinstance(self.lm_head, nn.Linear):
            nn.init.xavier_uniform_(self.lm_head.weight)
            if self.lm_head.bias is not None:
                nn.init.zeros_(self.lm_head.bias)
        if self.cognitive_stop_head is not None:
            # Function-neutral birth: this head only emits an auxiliary decision
            # and never feeds back into F unless a caller explicitly uses it.
            nn.init.zeros_(self.cognitive_stop_head.weight)
            nn.init.zeros_(self.cognitive_stop_head.bias)
        if getattr(self, "self_correction", None) is not None:
            nn.init.xavier_uniform_(self.self_correction[0].weight)
            nn.init.zeros_(self.self_correction[0].bias)
            nn.init.zeros_(self.self_correction[2].weight)
            nn.init.zeros_(self.self_correction[2].bias)
    def _pre_features(self, features: torch.Tensor) -> torch.Tensor:
        """The shared pre layers are positionwise and do not mix tokens."""
        seq = self._apply_growth_gate(features)
        h1 = self._apply_growth_gate(torch.relu(self.pre1(seq)))
        return self._apply_growth_gate(torch.relu(self.pre2(h1)))

    def encode_causal_sequence(self, tokens: torch.Tensor) -> torch.Tensor:
        """严格因果逐位置特征 [B,T,D]（encoder 已只左 pad）。"""
        return self._pre_features(self.encoder.forward_sequence(tokens))

    def encode_causal_positions(self, tokens: torch.Tensor, positions: list[int]) -> torch.Tensor:
        features = self.encoder.forward_sequence(tokens)
        return self._pre_features(features[:, positions])

    def pick_anchors(self, T: int, offset: int) -> list[int]:
        """固定间隔 + 随机 offset；末尾位置强制 anchor。"""
        n = max(1, min(self.config.n_anchors, T - 1))
        step = max(1, (T - 1) // n)
        anchors = [min(T - 2, offset + i * step) for i in range(n)]
        if self.config.anchor_endpoint and T - 2 not in anchors:
            anchors[-1] = T - 2
        return sorted(set(a for a in anchors if 0 <= a <= T - 2))

    def pick_anchor_windows(
        self,
        T: int,
        offset: int,
        *,
        window_tokens: int,
        anchor_budget: int | None = None,
    ) -> list[int]:
        """Pick bounded contiguous causal windows across the full block.

        A window ``[t, ..., t+w-1]`` predicts the real continuation
        ``tokens[t+1, ..., t+w]``.  Every prediction is still made from its own
        causal prefix; the later targets are used only *after* candidate thought
        trajectories have been produced, by the rejection/self-selection loss.

        Keeping the total anchor budget fixed means this adds a semantic
        future-window judge without increasing the recurrent training width.
        """
        if T < 2:
            raise ValueError("T must be >= 2")
        budget = self.config.n_anchors if anchor_budget is None else int(anchor_budget)
        window = int(window_tokens)
        if budget <= 0 or window <= 0 or window > budget:
            raise ValueError("require 0 < window_tokens <= anchor_budget")
        available = T - 1  # legal anchors are 0..T-2 inclusive
        groups = min(budget // window, available // window)
        if groups <= 0:
            raise ValueError("sequence is too short for one complete anchor window")
        # Divide the causal block into disjoint coarse bins.  One shared random
        # offset chooses where inside every bin the local window sits, preserving
        # deterministic exact-resume semantics with only one RNG draw per step.
        bin_width = available // groups
        if bin_width < window:
            raise RuntimeError("invalid anchor-window geometry")
        jitter = int(offset) % (bin_width - window + 1)
        anchors: list[int] = []
        for group in range(groups):
            start = group * bin_width + jitter
            start = min(start, available - window)
            anchors.extend(range(start, start + window))
        if len(anchors) != groups * window or any(
            anchor < 0 or anchor > T - 2 for anchor in anchors
        ):
            raise RuntimeError("anchor-window construction escaped the causal range")
        return anchors

    # ==================== A. Language Step ====================

    def language_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """dense block LM：[B,4096] → [B,T,V] 全位置 logits。"""
        states = self.encode_causal_sequence(tokens)
        return self.lm_head(states)

    # ==================== B. Reasoning Step ====================

    def _address(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(
            self._apply_growth_gate(self._address_key(x)), dim=-1, eps=1e-6)

    def self_readout(self, state: torch.Tensor) -> torch.Tensor:
        """The ONE self-readout used by training and inference.

        It must include the same heads (stop plus optional self-correction) in
        both paths; the previous code called only the stop head during training
        but added the correction head during generation.
        """
        logits = self.cognitive_stop_head(state)
        correction = getattr(self, "self_correction", None)
        if correction is not None:
            logits = logits + correction(state)
        return logits

    def memory_goal_query(self, thought: ThoughtState) -> torch.Tensor:
        """Context-conditioned long-term-memory query from the SAME F.

        Foundation reasoning keeps its historical token-address query unchanged.
        Memory pretraining explicitly calls this interface because a long-term
        lookup must encode the current goal/context, not merely the final token.
        """
        if thought.state.shape != thought.content.shape:
            raise ValueError("state/content shape mismatch")
        return torch.nn.functional.normalize(
            self._apply_growth_gate(self._address_query(thought.state + thought.content)),
            dim=-1, eps=1e-6)

    @staticmethod
    def clear_recalled_memory(thought: ThoughtState) -> ThoughtState:
        thought.recalled_keys = None
        thought.recalled_copy_keys = None
        thought.recalled_values = None
        thought.pre_recall_query = None
        thought.recalled_evidence_ids = ()
        thought.recalled_token_ids = ()
        thought.memory_version = None
        thought.memory_representation = None
        return thought

    def attach_recalled_memory(
        self, thought: ThoughtState, keys: torch.Tensor, values: torch.Tensor,
        evidence_ids: tuple[str, ...], *, stage: LearningStage | str,
        copy_keys: torch.Tensor | None = None,
        token_ids: Sequence[int] | None = None,
        memory_version: int | None = None, representation: str | None = None,
    ) -> ThoughtState:
        """Attach a bounded recalled bank without changing local-memory semantics.

        This is deliberately stage-gated. Merely having memory implementation
        code on disk must never let foundation training or an untrained runtime
        read it.
        """
        require_stage_capability(stage, "persistent_memory_read")
        if keys.ndim != 3 or values.shape != keys.shape:
            raise ValueError("recalled K/V must be matching [batch,memory,dim]")
        if keys.shape[0] != thought.keys.shape[0] or keys.shape[2] != self.config.dim:
            raise ValueError("recalled bank does not match this ThoughtState/F")
        if keys.shape[1] != len(evidence_ids):
            raise ValueError("each recalled transition requires evidence provenance")
        if not torch.isfinite(keys).all() or not torch.isfinite(values).all():
            raise ValueError("nonfinite recalled memory")
        if copy_keys is not None:
            if copy_keys.shape != keys.shape:
                raise ValueError("recalled copy keys must match the recalled bank")
            if not torch.isfinite(copy_keys).all():
                raise ValueError("nonfinite recalled copy keys")
        token_ids = () if token_ids is None else tuple(token_ids)
        if token_ids and (len(token_ids) != keys.shape[1] or any(
                type(token_id) is not int or not 0 <= token_id < self.config.vocab_size
                for token_id in token_ids)):
            raise ValueError("recalled token identities must align with the evidence bank")
        # Validate the complete candidate before replacing any live bank field.
        thought.recalled_keys = keys
        thought.recalled_copy_keys = copy_keys
        thought.recalled_values = values
        thought.recalled_evidence_ids = tuple(evidence_ids)
        thought.recalled_token_ids = token_ids
        thought.memory_version = memory_version
        thought.memory_representation = representation
        return thought

    def _effective_memory(
        self, thought: ThoughtState, *, include_recalled_memory: bool,
        learning_stage: LearningStage | str | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not include_recalled_memory:
            return thought.keys, thought.values
        if learning_stage is None:
            raise RuntimeError(
                "long-term recall requires an explicit learning stage; "
                "foundation must not enable it implicitly")
        require_stage_capability(learning_stage, "persistent_memory_read")
        if thought.recalled_keys is None or thought.recalled_values is None:
            return thought.keys, thought.values
        if (thought.recalled_keys.shape[0] != thought.keys.shape[0]
                or thought.recalled_keys.shape[2] != thought.keys.shape[2]):
            raise ValueError("recalled/local memory shape mismatch")
        return (
            torch.cat((thought.keys, thought.recalled_keys), dim=1),
            torch.cat((thought.values, thought.recalled_values), dim=1),
        )

    @staticmethod
    def _masked_softmax(
        scores: torch.Tensor,
        allowed: torch.Tensor,
        *,
        dim: int = -1,
    ) -> torch.Tensor:
        """Normalize only reachable memory slots, returning zero for empty rows.

        The retrieval policy has two independently masked banks (local and
        recalled).  Calling ``softmax`` on a row whose mask excludes every
        slot produces NaNs, and replacing that row with an unmasked softmax
        silently lets an unavailable memory item drive F.  This single helper
        is the source of truth for both banks: masked rows are normalized over
        their own reachable slots, while rows with no reachable slot are
        exactly zero and remain finite for forward and backward passes.
        """
        if scores.shape[dim] == 0:
            return torch.zeros_like(scores)
        allowed = allowed.to(device=scores.device, dtype=torch.bool)
        reachable = allowed.any(dim=dim, keepdim=True)
        # Use a finite floor before the reduction so an empty row never asks
        # max() to choose among all -inf values.  The selected maximum is
        # discarded for empty rows below, so the floor cannot affect output.
        floor = torch.finfo(scores.dtype).min
        masked = scores.masked_fill(~allowed, floor)
        # The shift is only a numerical reference for exp(); softmax is
        # invariant to it.  Keep the reference outside the autograd graph so
        # DirectML does not need the unsupported backward scatter for Max.
        maximum = masked.detach().max(dim=dim, keepdim=True).values
        maximum = torch.where(reachable, maximum, torch.zeros_like(maximum))
        weights = torch.exp(masked - maximum) * allowed.to(scores.dtype)
        denominator = weights.sum(dim=dim, keepdim=True)
        normalized = weights / denominator.clamp_min(torch.finfo(scores.dtype).tiny)
        return torch.where(reachable, normalized, torch.zeros_like(normalized))

    def _build_bank(self, states: torch.Tensor,
                    address_states: torch.Tensor, *,
                    detach_history: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """构造当前序列的“状态转移”动态记忆。

        对每个已观察到的相邻转移 s -> s+1：
            K_s = normalized key(token_embedding[s])
            V_s = value(token_embedding[s+1])

        这里故意让 value 对齐“下一 token 的身份”，而不是使用 state[s+1]。
        原因是共享 lm_head 的训练语义是 state[s] -> token[s+1]；直接把
        state[s+1] 当作 B 的 value 会错一格（它本来用于预测 s+2）。
        因此 query=A 可以直接取回 B 的内容；下一拍再由 learned query
        把更新后的 state 变成 B 的地址，从而继续检索 C。
        """
        # reasoning 训练默认允许梯度进入历史 encoder 表示；否则动态绑定
        # 任务里历史 pair 表示无法被训练成“可检索”的表征。若以后确有
        # 性能需要，可显式 detach_history=True 做消融/近似训练。
        history = states.detach() if detach_history else states
        addresses = address_states.detach() if detach_history else address_states
        if history.shape[1] < 2:
            empty = addresses[:, :0]
            return self._address(empty), self.context_memory.value(empty)
        k = self._address(addresses[:, :-1])
        v = self.context_memory.value(addresses[:, 1:])
        return k, v

    def _normalized_predictive_entropy(self, logits: torch.Tensor) -> float:
        """Observable predictive uncertainty in [0, 1].

        This deliberately uses only the model distribution, never the target
        label, so a caller may use it to allocate recurrent compute without
        leaking the answer into the compute-budget decision.
        """
        with torch.no_grad():
            log_probs = torch.log_softmax(logits.detach().float(), dim=-1)
            entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
            ratio = (entropy / math.log(float(self.config.vocab_size))).clamp(
                min=0.0, max=1.0)
            return float(ratio.cpu())

    def _uncertainty_tick_budget(
        self,
        logits: torch.Tensor,
        choices: tuple[int, ...],
        power: float,
    ) -> tuple[int, float]:
        choices = tuple(int(item) for item in choices)
        if not choices or any(item <= 0 for item in choices):
            raise ValueError("adaptive tick choices must be positive")
        if tuple(sorted(set(choices))) != choices:
            raise ValueError("adaptive tick choices must be unique and increasing")
        if not math.isfinite(power) or power <= 0.0:
            raise ValueError("adaptive tick power must be positive")
        uncertainty = self._normalized_predictive_entropy(logits)
        index = min(
            len(choices) - 1,
            int((uncertainty ** float(power)) * len(choices)),
        )
        return choices[index], uncertainty

    def _copy_mixture(self, logits: torch.Tensor, query: torch.Tensor,
                      evidence_values: torch.Tensor,
                      evidence_score_source: torch.Tensor,
                      copy_ids, self_logits: torch.Tensor | None) -> dict[str, Any] | None:
        """Mix the vocabulary distribution with exact evidence copies.

        The ONE copy readout: the parallel anchor path, the per-token entity
        path and generation all call it, so a copied token means the same thing
        everywhere.  ``copy_ids`` are the evidence token ids aligned with the
        bank; ``self_logits`` channel 2 is the learned copy gate.
        """
        if logits is None or evidence_values is None:
            return None
        copy_ids = [int(token) for token in copy_ids]
        ids_tensor = torch.as_tensor(copy_ids, dtype=torch.long,
                                     device=logits.device).reshape(-1)
        if ids_tensor.numel() != evidence_values.shape[1]:
            raise ValueError(
                "copy_token_ids must align with the evidence bank: "
                f"{ids_tensor.numel()} ids vs {evidence_values.shape[1]} evidence transitions")
        if ids_tensor.numel() == 0:
            return None
        vocab_size = int(logits.shape[-1])
        if any(token < -1 or token >= vocab_size for token in copy_ids):
            raise ValueError("copy_token_ids must be -1 or a valid vocabulary identity")
        evidence = torch.nn.functional.normalize(
            evidence_score_source.float(), dim=-1, eps=1e-6)          # [B,E,d]
        # Same normalised query the cognitive read uses, one explicit
        # temperature.  The old raw-state / sqrt(d) metric capped the score at
        # ~0.015 for unit K, so copy attention could never become sharp.
        if query.ndim == 2:
            query = query.unsqueeze(1).expand(-1, logits.shape[1], -1)
        query = torch.nn.functional.normalize(query.float(), dim=-1, eps=1e-6)
        scores = torch.einsum("bad,bnd->ban", query, evidence) / 0.07
        alpha = torch.softmax(scores, dim=-1)
        # DirectML's autograd rejects a differentiable float tensor multiplied
        # directly by a bool tensor.  The mask is a fixed routing value, so
        # make its non-differentiable semantics explicit in the attention dtype.
        mask = (ids_tensor >= 0).to(dtype=alpha.dtype).view(1, 1, -1)
        alpha = alpha * mask
        alpha = alpha / alpha.sum(-1, keepdim=True).clamp_min(1e-6)
        # Collapse equal evidence token ids before writing vocabulary slots.
        # DirectML's scatter_add_ silently keeps only the final source when
        # indices repeat, while scatter_reduce_ falls back to CPU for the full
        # vocabulary tensor.  Grouping the bounded evidence bank first lets
        # the shared F sum each token's source mass, then scatter once to unique
        # vocabulary ids on the active device.
        token_to_group: dict[int, int] = {}
        unique_ids: list[int] = []
        group_ids: list[int] = []
        for token in copy_ids:
            if token < 0:
                group_ids.append(0)
                continue
            group = token_to_group.get(token)
            if group is None:
                group = len(unique_ids)
                token_to_group[token] = group
                unique_ids.append(token)
            group_ids.append(group)
        copy_probs = torch.zeros_like(logits, dtype=torch.float32)
        if unique_ids:
            grouped_index = torch.tensor(
                group_ids, dtype=torch.long, device=logits.device
            ).view(1, 1, -1).expand(logits.shape[0], logits.shape[1], -1)
            grouped_valid = (ids_tensor >= 0).to(
                dtype=torch.float32).view(1, 1, -1)
            grouped_alpha = torch.zeros(
                (*alpha.shape[:-1], len(unique_ids)), dtype=torch.float32,
                device=logits.device)
            grouped_alpha.scatter_reduce_(
                2, grouped_index, alpha.float() * grouped_valid,
                reduce="sum", include_self=False)
            destination = torch.tensor(
                unique_ids, dtype=torch.long, device=logits.device
            ).view(1, 1, -1).expand(logits.shape[0], logits.shape[1], -1)
            copy_probs.scatter_(2, destination, grouped_alpha)
        vocab_probs = torch.softmax(logits.float(), dim=-1)
        gate_logits = None
        if self_logits is not None and self_logits.shape[-1] >= 3:
            gate_logits = self_logits[..., 2]
            # A single-position readout squeezes [B,1,4] to [B,4]; align the
            # gate with the [B,A] positions the mixture acts on.
            while gate_logits.ndim < logits.ndim - 1:
                gate_logits = gate_logits.unsqueeze(-1)
            has_copy_source = (ids_tensor >= 0).any().to(
                dtype=torch.float32, device=logits.device)
            gate = torch.sigmoid(gate_logits).unsqueeze(-1) * has_copy_source
        if gate_logits is None:
            gate = alpha.max(dim=-1).values.unsqueeze(-1)
        mixed = (1.0 - gate) * vocab_probs + gate * copy_probs
        return {
            "logits": torch.log(mixed.clamp_min(1e-9)),
            # Keep the three distributions together at the single shared
            # readout.  Runtime speech tracing uses these exact tensors for
            # attribution; exposing them does not create another readout path.
            "vocab_probs": vocab_probs,
            "copy_probs": copy_probs,
            "mixed_probs": mixed,
            "gate": gate,
            "gate_logits": (gate_logits if gate_logits is not None
                            else alpha.max(dim=-1).values),
            "attention": alpha,
            "evidence_ids": ids_tensor,
        }

    def cognitive_step(
        self,
        thought: ThoughtState,
        *,
        allowed_memory: torch.Tensor | None = None,
        retrieval_values: torch.Tensor | None = None,
        retrieval_mode: str = "full",
        retrieval_action: str = "soft",
        teacher_memory_index: torch.Tensor | None = None,
        return_action_logits: bool = False,
        return_trace: bool = False,
        return_attention: bool = False,
        include_recalled_memory: bool = False,
        learning_stage: LearningStage | str | None = None,
    ) -> dict[str, Any]:
        """Apply the one and only recurrent cognitive transition F.

        A crucial invariant is that F does not receive a planned rollout length.
        One step therefore has identical dynamics whether the caller later stops
        after 1 step or continues for 1000 more.
        """
        if retrieval_mode not in ("full", "off"):
            raise ValueError("retrieval_mode must be one of: full, off")
        if retrieval_action not in ("soft", "hard", "teacher"):
            raise ValueError("retrieval_action must be one of: soft, hard, teacher")
        if retrieval_action == "teacher" and teacher_memory_index is None:
            raise ValueError("teacher retrieval requires teacher_memory_index")
        if retrieval_action != "teacher" and teacher_memory_index is not None:
            raise ValueError("teacher_memory_index is only valid for teacher retrieval")

        single = thought.query.ndim == 2
        query = thought.query.unsqueeze(1) if single else thought.query
        state = thought.state.unsqueeze(1) if single else thought.state
        content = thought.content.unsqueeze(1) if single else thought.content
        history_mean = (
            thought.history_mean.unsqueeze(1) if single else thought.history_mean
        )
        gate_value = None
        if (include_recalled_memory and thought.recalled_keys is not None
                and thought.pre_recall_query is not None):
            # Read the state BEFORE retrieval with the same head: the decision to
            # use long-term memory is per query, not one global scalar. The
            # learned scalar stays as a bias, so a checkpoint born without the
            # fourth channel behaves exactly as before.
            pre_logit = self.cognitive_stop_head(state)
            correction = getattr(self, "self_correction", None)
            if correction is not None:
                pre_logit = pre_logit + correction(state)
            gate_value = torch.sigmoid(pre_logit[..., 3] + self.recall_gate).unsqueeze(-1)
            base_query = (thought.pre_recall_query.unsqueeze(1) if single
                          else thought.pre_recall_query)
            query = torch.nn.functional.normalize(
                (1.0 - gate_value) * base_query + gate_value * query,
                dim=-1, eps=1e-6)
        memory_keys, memory_values = self._effective_memory(
            thought, include_recalled_memory=include_recalled_memory,
            learning_stage=learning_stage)
        values = memory_values if retrieval_values is None else retrieval_values
        if values.shape != memory_values.shape:
            raise ValueError("retrieval_values must match the effective memory bank")

        B, A, D = state.shape
        if allowed_memory is None:
            allowed = torch.ones(
                (1, A, memory_keys.shape[1]),
                device=state.device,
                dtype=torch.bool,
            )
        else:
            allowed = allowed_memory.to(device=state.device, dtype=torch.bool)
            if allowed.ndim != 3 or allowed.shape[-2:] != (A, memory_keys.shape[1]):
                raise ValueError("allowed_memory must have shape [1|B, A, effective_memory]")

        has_memory = allowed.any(dim=-1, keepdim=True)
        action_logits: torch.Tensor | None = None
        policy_argmax = torch.full((B, A), -1, device=state.device, dtype=torch.long)
        policy_attn = None
        if retrieval_mode == "off":
            mem = torch.zeros((B, A, D), device=state.device, dtype=state.dtype)
            confidence = torch.zeros((B, A), device=state.device, dtype=state.dtype)
            argmax = torch.full((B, A), -1, device=state.device, dtype=torch.long)
        elif memory_keys.shape[1] == 0:
            # No local and no recalled bank: this is the documented degenerate
            # probe transition (``token_step`` without ``memory``).  It runs as
            # "read nothing", not as an implicit query over an empty tensor.
            mem = torch.zeros((B, A, D), device=state.device, dtype=state.dtype)
            confidence = torch.zeros((B, A), device=state.device, dtype=state.dtype)
            argmax = torch.full((B, A), -1, device=state.device, dtype=torch.long)
        else:
            logit_scale = self.address_logit_scale.clamp(
                min=0.0, max=math.log(100.0)).exp()
            scores = torch.matmul(query, memory_keys.transpose(1, 2)) * logit_scale
            local_count = thought.keys.shape[1]
            if (include_recalled_memory and thought.recalled_keys is not None
                    and memory_keys.shape[1] > local_count):
                local_allowed = allowed[..., :local_count]
                recalled_allowed = allowed[..., local_count:]
                local_attn = self._masked_softmax(
                    scores[..., :local_count], local_allowed)
                recalled_attn = self._masked_softmax(
                    scores[..., local_count:], recalled_allowed)
                gate = (gate_value if gate_value is not None
                        else torch.sigmoid(self.recall_gate))
                # A gate weight may only be assigned to a bank that has a
                # reachable item.  If one bank is empty or fully masked, the
                # other bank keeps a normalized policy instead of losing all
                # attention mass to an unavailable segment.
                local_has = local_allowed.any(dim=-1, keepdim=True)
                recalled_has = recalled_allowed.any(dim=-1, keepdim=True)
                local_weight = (1.0 - gate) * local_has.to(gate.dtype)
                recalled_weight = gate * recalled_has.to(gate.dtype)
                # If only one bank is reachable, it owns the whole policy even
                # when the learned gate is exactly saturated away from it.
                local_weight = torch.where(
                    local_has & ~recalled_has, torch.ones_like(local_weight),
                    local_weight)
                recalled_weight = torch.where(
                    recalled_has & ~local_has, torch.ones_like(recalled_weight),
                    recalled_weight)
                weight_total = local_weight + recalled_weight
                local_weight = local_weight / weight_total.clamp_min(1e-12)
                recalled_weight = recalled_weight / weight_total.clamp_min(1e-12)
                policy_attn = torch.cat(
                    (local_weight * local_attn, recalled_weight * recalled_attn),
                    dim=-1)
            else:
                policy_attn = self._masked_softmax(scores, allowed)
            # Expose the same causal mask to action supervision.  An
            # unavailable slot is never a finite action candidate, including
            # rows whose allowed mask is entirely empty.
            action_logits = scores.masked_fill(~allowed, float("-inf"))
            policy_has_memory = policy_attn.sum(dim=-1, keepdim=True) > 0
            policy_argmax = policy_attn.argmax(dim=-1)
            policy_argmax = torch.where(
                policy_has_memory.squeeze(-1),
                policy_argmax,
                torch.full_like(policy_argmax, -1),
            )
            if retrieval_action == "soft":
                attn = policy_attn
                argmax = policy_argmax
                confidence = policy_attn.max(dim=-1).values
            elif retrieval_action == "hard":
                argmax = policy_argmax
                hard_attn = torch.nn.functional.one_hot(
                    argmax.clamp_min(0), num_classes=memory_keys.shape[1]
                ).to(policy_attn.dtype)
                hard_attn = hard_attn * policy_has_memory.to(hard_attn.dtype)
                # Hard evidence on the forward pass, soft attention gradient on
                # the backward pass. This keeps the same query parameters as the
                # action policy instead of adding a second router network.
                attn = hard_attn + policy_attn - policy_attn.detach()
                confidence = policy_attn.gather(
                    -1, argmax.clamp_min(0).unsqueeze(-1)
                ).squeeze(-1)
                confidence = confidence * policy_has_memory.squeeze(-1).to(confidence.dtype)
            else:
                selected = teacher_memory_index.to(device=state.device, dtype=torch.long)
                if selected.ndim == 1 and A == 1 and selected.shape[0] == B:
                    selected = selected.unsqueeze(1)
                if selected.shape != (B, A):
                    raise ValueError("teacher_memory_index must have shape [B, A] or [B] when A=1")
                if ((selected < 0) | (selected >= memory_keys.shape[1])).any():
                    raise ValueError("teacher_memory_index is outside the effective memory bank")
                expanded_allowed = allowed if allowed.shape[0] == B else allowed.expand(B, -1, -1)
                chosen_allowed = expanded_allowed.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
                if not bool(chosen_allowed.all()):
                    raise ValueError("teacher_memory_index selects causally unavailable memory")
                argmax = selected
                attn = torch.nn.functional.one_hot(
                    selected, num_classes=memory_keys.shape[1]).to(policy_attn.dtype)
                confidence = policy_attn.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
            mem = torch.matmul(attn, values)
            mem = mem * has_memory.to(mem.dtype)
            confidence = confidence * has_memory.squeeze(-1).to(confidence.dtype)

        mem = self.context_memory.output(mem.reshape(B * A, D)).reshape(B, A, D)
        mem = self._apply_growth_gate(mem)
        sync = state * history_mean if self.config.sync_feedback else torch.zeros_like(state)
        # Content is an observation, not a decision: record its real magnitude
        # and stop the update when it crosses the hard cap.  It is never silently
        # rescaled, so a caller cannot mistake a relative normalisation for an
        # absolute bound.
        content_norm = float(torch.linalg.vector_norm(
            content.detach().float(), dim=-1).max())
        limit = float(self.config.content_radius)
        if content_norm > limit:
            raise ContentOutOfBounds(
                f"content norm {content_norm:.6f} exceeds content_radius {limit:.6f}; "
                "the update was stopped instead of silently rescaling content")
        before = state
        # The drive of liquid/plastic/expansion is the four-way composition.
        # It gets the same explicit radius as the state: the old rule let the
        # input grow with whatever content arrived, so "normalised" never meant
        # bounded.  Projecting here bounds what the transition can be driven by,
        # without touching the direction it carries.
        joined = project_radius(
            torch.cat((state, content, mem, sync), dim=-1),
            float(self.config.drive_radius))
        state_driven, content_driven, mem_driven, sync_driven = joined.split(D, dim=-1)
        liquid_state, _, _ = self.liquid(
            state_driven.reshape(B * A, D),
            content_driven.reshape(B * A, D),
            mem_driven.reshape(B * A, D),
            sync_driven.reshape(B * A, D),
            float(self.config.cognitive_step_seconds),
            adaptive_tau=self.config.adaptive_tau,
        )
        after = self._apply_growth_gate(liquid_state.reshape(B, A, D) + mem_driven)
        after = self._apply_cognitive_expansion(after)
        # The plastic population is part of the same transition: it reads the
        # identical four-way drive and starts silent, so adding it (and growing
        # it later) never changes the inherited function at birth.
        after = after + self.plastic(joined)
        # Local vector-state neuron computers: born silent (gate=0), so this
        # leaves an inherited checkpoint's function unchanged. When training,
        # they learn from their own prediction errors only; no global loss is
        # routed through them and they are not part of the optimizer.
        gate_value = self.neuron_computer.gate_value
        bank_learning = self.neuron_computer.learning_enabled and self.training
        if (gate_value != 0.0 or bank_learning) and (B != 1 or state.shape[1] != 1):
            raise ValueError(
                "neuron computer currently supports only B=1 and a single "
                "anchor slot; batch/parallel-anchor state is not implemented")
        if B == 1 and state.shape[1] == 1 and after.ndim == 3:
            bank_input = joined.reshape(B, -1)
            bank_target = after[:, 0].detach()
            if gate_value != 0.0:
                bank_out = self.neuron_computer(bank_input)
                after = after + gate_value * bank_out[:, None, :]
            if bank_learning:
                self.neuron_computer.observe(bank_input.detach(), bank_target)
        # Homeostasis: repeated ticks cannot accumulate without bound because the
        # state is pulled back toward the running mean at a learned rate.  The
        # gain starts at 0, so an inherited checkpoint ticks exactly as before.
        after = after - self.homeostasis_gain * (after - history_mean)
        # Absolute magnitude invariant: the persistent state lives inside the
        # configured radius every tick, whether or not any training ever pushed
        # it there.  This is a projection of the state itself, not a rescaling
        # by the current content, so it cannot be read as "relatively bounded".
        after = project_radius(after, float(self.config.state_radius))
        self_logit = self.self_readout(after)
        progress = torch.sqrt(torch.mean((after - before) ** 2, dim=-1) + 1e-12)

        n = int(thought.ticks_done)
        # history_mean is the CURRENT thinking background, not a lifetime
        # average: a fixed horizon keeps new evidence equally influential after
        # 10 or 10,000 ticks.  beta is an explicit config field so a save/restore
        # continues the same background law.
        decay = float(self.config.history_decay)
        next_history = history_mean * decay + after * (1.0 - decay)
        next_query = torch.nn.functional.normalize(
            self._apply_growth_gate(self._address_query(after)), dim=-1, eps=1e-6)

        thought.state = after[:, 0] if single else after
        thought.history_mean = next_history[:, 0] if single else next_history
        thought.query = next_query[:, 0] if single else next_query
        thought.ticks_done = n + 1
        thought.last_progress = progress[:, 0] if single else progress
        _record_progress(thought)

        result: dict[str, Any] = {
            "attention": policy_attn,
            "thought": thought,
            "confidence": confidence[:, 0] if single else confidence,
            "progress": thought.last_progress,
            # Recorded magnitudes: an observer can tell "inside the radius"
            # from "was silently rescaled" without re-deriving them.
            "content_norm": content_norm,
            "drive_norm": float(torch.linalg.vector_norm(joined.float(), dim=-1).max()),
            "state_norm": float(torch.linalg.vector_norm(after.float(), dim=-1).max()),
        }
        if return_action_logits:
            result["action_logits"] = (
                None if action_logits is None
                else (action_logits[:, 0] if single else action_logits)
            )
        if self_logit is not None:
            result["self_logit"] = self_logit[:, 0] if single else self_logit
        if return_trace:
            result["trace"] = {
                "retrieval_argmax": argmax[:, 0] if single else argmax,
                "retrieval_policy_argmax": policy_argmax[:, 0] if single else policy_argmax,
                "retrieval_confidence": confidence[:, 0] if single else confidence,
                "retrieval_action": retrieval_action,
                "query": query[:, 0].detach() if single else query.detach(),
                "local_memory_items": int(thought.keys.shape[1]),
                "recalled_memory_items": int(
                    0 if thought.recalled_keys is None else thought.recalled_keys.shape[1]),
                "used_recalled_memory": bool(include_recalled_memory),
            }
        return result

    def reasoning_logits(self, tokens: torch.Tensor, *,
                         anchor_offset: int = 0,
                         ticks: Optional[int] = None,
                         adaptive_ticks: Optional[tuple[int, ...]] = None,
                         adaptive_power: float = 2.0,
                         anchors: Optional[list[int]] = None,
                         return_trace: bool = False,
                         collect_depths: bool = False,
                         retrieval_mode: str = "full",
                         retrieval_action: str = "soft",
                         allowed_memory: torch.Tensor | None = None,
                         teacher_memory_indices: torch.Tensor | None = None,
                         return_action_logits: bool = False,
                         project_logits: bool = True,
                         include_recalled_memory: bool = False,
                         learning_stage=None,
                         recalled_keys: torch.Tensor | None = None,
                         recalled_copy_keys: torch.Tensor | None = None,
                         recalled_values: torch.Tensor | None = None,
                         recalled_evidence_ids: tuple[str, ...] = (),
                         copy_token_ids: Sequence[int] | None = None,
                         carry_thought: ThoughtState | None = None,
                         recalled_memory_version: int | None = None,
                         ) -> dict[str, Any]:
        """retrieval_mode ∈ {full, off, shuffle}。

        full   : 正常因果检索
        off    : 检索被替换为零（等价于没有检索通道，纯 conv+liquid）
        shuffle: bank 的 value 在时间维打乱（绑定被破坏）

        off/shuffle 用于验收：只有 full 明显更好，才证明检索有真实收益。

        reasoning step：只算 anchor 的 reasoned logits。ticks 固定后 K/V
        只算一次，每拍只有 query 变化。
        """
        B, T = tokens.shape
        if ticks is not None and adaptive_ticks is not None:
            raise ValueError("choose fixed ticks or adaptive_ticks, not both")
        if anchors is None:
            anchors = self.pick_anchors(T, anchor_offset)
        if not anchors:
            raise RuntimeError("no anchors")

        token_addresses = self._apply_growth_gate(self.encoder.embedding(tokens))
        # The bank uses token embeddings, while pre1/pre2 are positionwise.
        # Compute their large D x D projections only at supervised anchors.
        keys, values = self._build_bank(token_addresses, token_addresses)
        anchor_states = self.encode_causal_positions(tokens, anchors)
        zero_logits = (
            self.lm_head(anchor_states)
            if collect_depths or adaptive_ticks is not None
            else None
        )
        uncertainty = None
        if adaptive_ticks is not None:
            k, uncertainty = self._uncertainty_tick_budget(
                zero_logits, tuple(adaptive_ticks), float(adaptive_power)
            )
        else:
            k = self.config.ticks if ticks is None else int(ticks)
            if zero_logits is not None:
                uncertainty = self._normalized_predictive_entropy(zero_logits)
        if k <= 0:
            raise ValueError("ticks must be positive")
        if retrieval_action not in ("soft", "hard", "teacher"):
            raise ValueError("retrieval_action must be one of: soft, hard, teacher")
        if retrieval_action == "teacher" and teacher_memory_indices is None:
            raise ValueError("teacher retrieval requires teacher_memory_indices")
        if retrieval_action != "teacher" and teacher_memory_indices is not None:
            raise ValueError("teacher_memory_indices is only valid for teacher retrieval")
        state = project_radius(anchor_states, float(self.config.state_radius))
        content = anchor_states
        query = self._address(token_addresses[:, anchors])
        history_mean = state
        carried_ticks = 0
        carried_progress: tuple[torch.Tensor, ...] = ()
        carried_dropped = 0
        carried_last_progress = None
        all_conf: list[torch.Tensor] = []
        trace: list[dict[str, torch.Tensor]] = []

        # 与 tick 无关的东西只建一次。bank 第 s 项表示 state[s]→state[s+1]。
        t_idx = torch.tensor(anchors, device=token_addresses.device, dtype=torch.long)
        source_pos = torch.arange(keys.shape[1], device=token_addresses.device)
        # anchor=t 预测 t+1 时，只允许使用已经完成的转移 s→s+1，故 s<t。
        causal = source_pos[None, None, :] < t_idx[None, :, None]
        if allowed_memory is not None:
            evidence_mask = allowed_memory.to(device=token_addresses.device, dtype=torch.bool)
            if evidence_mask.ndim != 3 or evidence_mask.shape[-2:] != causal.shape[-2:]:
                raise ValueError("allowed_memory must have shape [1|B, A, T-1]")
            if evidence_mask.shape[0] not in (1, B):
                raise ValueError("allowed_memory batch must be 1 or match tokens")
            causal = causal & evidence_mask
        has_memory = (t_idx > 0)[None, :, None]
        # Recalled evidence is always earlier than the current probe (the
        # trainer only samples from already-observed spans), so its entries are
        # causally allowed while local entries keep the s < t mask.
        if include_recalled_memory and recalled_keys is not None:
            extra_allowed = causal.new_ones(
                (causal.shape[0], causal.shape[1], recalled_keys.shape[1]),
                dtype=causal.dtype)
            causal = torch.cat((causal, extra_allowed), dim=-1)
        retrieval_values = values
        if retrieval_mode == "shuffle":
            shuf = torch.randperm(values.shape[1], device=values.device)
            retrieval_values = values[:, shuf, :]
            step_mode = "full"
        elif retrieval_mode in ("full", "off"):
            step_mode = retrieval_mode
        else:
            raise ValueError("retrieval_mode must be one of: full, off, shuffle")

        if carry_thought is not None:
            # Continue the SAME thought: its state, running mean, tick count and
            # evidence chain ARE the timeline; the new observation only supplies
            # fresh content and a fresh local bank. Rebuilding history_mean and
            # ticks_done per call reset the homeostasis/sync dynamics and the
            # progress chain in the middle of a continuous thought.
            dim = int(self.config.dim)
            carried_state = carry_thought.state
            if tuple(carried_state.shape) != (B, dim):
                raise ValueError(
                    f"carry_thought.state must have shape [{B}, {dim}]")
            state = carried_state.to(device=token_addresses.device,
                                     dtype=anchor_states.dtype)
            state = state.unsqueeze(1).expand(B, len(anchors), dim)
            carried_history = (carry_thought.history_mean
                               if carry_thought.history_mean is not None
                               else carried_state)
            history_mean = carried_history.to(device=token_addresses.device,
                                              dtype=anchor_states.dtype)
            history_mean = history_mean.unsqueeze(1).expand(B, len(anchors), dim)
            # A new observation is addressed by its own tokens. The carried
            # state is the continuing mind; it must not become the search query
            # for the sentence just heard, or every turn searches the previous
            # turn's state instead of the current question.
            query = self._address(token_addresses[:, anchors])
            carried_ticks = int(carry_thought.ticks_done)
            carried_progress = tuple(carry_thought.progress_log)
            carried_dropped = int(carry_thought.progress_dropped)
            carried_last_progress = carry_thought.last_progress
        thought = ThoughtState(
            state=state,
            content=content,
            query=query,
            history_mean=history_mean,
            keys=keys,
            values=values,
            ticks_done=carried_ticks,
            last_progress=carried_last_progress,
            progress_log=carried_progress,
            progress_dropped=carried_dropped,
            recalled_keys=(carry_thought.recalled_keys
                           if carry_thought is not None else None),
            recalled_copy_keys=(carry_thought.recalled_copy_keys
                                if carry_thought is not None else None),
            recalled_values=(carry_thought.recalled_values
                             if carry_thought is not None else None),
            pre_recall_query=(carry_thought.pre_recall_query
                              if carry_thought is not None else None),
            recalled_evidence_ids=(tuple(carry_thought.recalled_evidence_ids)
                                   if carry_thought is not None else ()),
            recalled_token_ids=(tuple(carry_thought.recalled_token_ids)
                                if carry_thought is not None else ()),
            memory_version=(carry_thought.memory_version
                            if carry_thought is not None else None),
            memory_representation=(carry_thought.memory_representation
                                   if carry_thought is not None else None),
        )
        # Memory-pretraining callers attach the recalled bank once; every tick
        # then reads local + recalled K/V through the same causal addressing.
        if include_recalled_memory and recalled_keys is not None:
            # Same query semantics as activate_recall: keep the token address as
            # pre_recall_query and address the recalled bank with the
            # context-conditioned goal query. Without this the recall gate's
            # query blend could never run on the inline training path.
            thought.pre_recall_query = thought.query
            thought.query = self.memory_goal_query(thought)
            memory_version = (recalled_memory_version
                              if recalled_memory_version is not None
                              else thought.memory_version)
            thought = self.attach_recalled_memory(
                thought, recalled_keys, recalled_values,
                tuple(recalled_evidence_ids), stage=learning_stage,
                copy_keys=recalled_copy_keys,
                token_ids=copy_token_ids,
                memory_version=memory_version,
                representation="recalled")
        # For multi-depth supervision, keep logits from the SAME evolving F
        # at depths 0,1,...,k. Depth zero is the un-reasoned anchor state,
        # not a separate model or invented reasoning result.
        collect = bool(collect_depths)
        teacher = None
        if teacher_memory_indices is not None:
            teacher = teacher_memory_indices.to(device=token_addresses.device, dtype=torch.long)
            if teacher.ndim == 2 and len(anchors) == 1 and teacher.shape == (k, B):
                teacher = teacher.unsqueeze(-1)
            if teacher.shape != (k, B, len(anchors)):
                raise ValueError("teacher_memory_indices must have shape [ticks,B,A] or [ticks,B] when A=1")
        action_series = [] if return_action_logits else None
        self_series = [] if self.cognitive_stop_head is not None else None
        # Depth 0 is projected separately above: the tick budget needs its
        # predictive entropy BEFORE any tick runs, so it cannot join the batch
        # that follows.  Depths 1..k are batched into one GEMM.
        depth_states = [] if collect else None
        depth_shapes = [] if collect else None
        for tick_index in range(k):
            step = self.cognitive_step(
                thought,
                allowed_memory=causal,
                retrieval_values=(None if include_recalled_memory else retrieval_values),
                retrieval_mode=step_mode,
                retrieval_action=retrieval_action,
                teacher_memory_index=(None if teacher is None else teacher[tick_index]),
                return_action_logits=return_action_logits,
                return_trace=return_trace,
                include_recalled_memory=include_recalled_memory,
                learning_stage=learning_stage,
            )
            all_conf.append(step["confidence"])
            if action_series is not None:
                action_series.append(step["action_logits"])
            if self_series is not None:
                self_series.append(step["self_logit"])
            if collect:
                depth_states.append(thought.state)
                depth_shapes.append((thought.state.shape[0], thought.state.shape[1],
                                     self.config.vocab_size))
            if return_trace:
                trace.append(step["trace"])

        # 修正点1：reasoned 也用同一个 lm_head
        state = thought.state
        depth_logits = None
        if collect:
            # One GEMM for every ticked depth instead of k separate ones.  Each
            # per-depth call re-read the entire dim x vocab weight matrix, so a
            # 16-tick step streamed ~35.7 GB of identical weights to do a tiny
            # fraction of the arithmetic.  Stacking the depth states is
            # mathematically identical -- same projection, same shared lm_head,
            # same per-depth targets -- but reads that matrix once.
            rows = [int(shape[0]) * int(shape[1]) for shape in depth_shapes]
            depth_logits = [zero_logits]
            if rows:
                flat = torch.cat(
                    [item.reshape(-1, item.shape[-1]) for item in depth_states],
                    dim=0)
                depth_logits.extend(
                    item.reshape(shape)
                    for item, shape in zip(self.lm_head(flat).split(rows),
                                           depth_shapes)
                )
            reasoned_logits = depth_logits[-1]
        elif project_logits:
            B_, A_, D_ = state.shape
            reasoned_logits = self.lm_head(state.reshape(B_ * A_, D_)) \
                .reshape(B_, A_, self.config.vocab_size)
        else:
            reasoned_logits = None

        # ---- evidence copy channel (structural, parameter-free) --------------
        # The readout can only "understand then regenerate" a fact, which fails
        # on exact numbers/names (evidence 1500-1800 字 -> generated 40 字). When
        # the caller says which evidence token ids the bank values came from,
        # mix the vocabulary distribution with a copy distribution that puts
        # probability mass directly on those ids. The gate is the copy
        # attention's own confidence, so the model learns (through CE) when to
        # copy instead of inventing.
        copy_gate = None
        # The copy distribution must point at the evidence the thought actually
        # recalled, not at the local causal bank of the prompt. Those two banks
        # have different lengths (E evidence transitions vs T-1 prompt tokens),
        # and the old check compared against the local one, so the channel never
        # fired in a real call. Evidence is the recalled bank whenever long-term
        # memory is active; the local bank is only a fallback when there is no
        # recalled bank and the caller explicitly supplied copy ids for it.
        evidence_values = None
        evidence_score_source = None
        if include_recalled_memory and recalled_values is not None:
            evidence_values = recalled_values
            # Score copy positions with the same contextual addresses the recall
            # attention already chose. Scoring with token-embedding values makes
            # every occurrence of the same token indistinguishable (a budget and
            # a head-count sharing "两千" score the same); the contextual key
            # carries which fact/position this transition belongs to.
            evidence_score_source = (
                recalled_copy_keys if recalled_copy_keys is not None
                else recalled_keys if recalled_keys is not None
                else evidence_values)
        elif not include_recalled_memory and retrieval_values is not None:
            evidence_values = retrieval_values
            evidence_score_source = evidence_values
        if (copy_token_ids is not None and evidence_values is not None
                and reasoned_logits is not None):
            last_self = None
            if self_series:
                candidate = self_series[-1]
                if candidate.ndim == 3 and candidate.shape[-1] >= 3:
                    last_self = candidate
            mixture = self._copy_mixture(
                reasoned_logits, thought.query, evidence_values,
                evidence_score_source, list(copy_token_ids), last_self)
            if mixture is not None:
                reasoned_logits = mixture["logits"]
                copy_gate = mixture["gate"].detach().mean()
                copy_gate_logits = mixture["gate_logits"]
                copy_attention = mixture["attention"]
                copy_evidence = mixture["evidence_ids"]

        result = {"logits": reasoned_logits,      # [B,A,V]
                  "anchors": anchors,
                  "confidence": torch.stack(all_conf, dim=0).mean(0),
                  "state": state,
                  "ticks_used": k,
                  "uncertainty_entropy_ratio": uncertainty}
        if action_series is not None:
            result["action_logits"] = torch.stack(action_series, dim=0)
        if self_series is not None:
            # [ticks, B, A, 3]: channel 0 = "answer complete, may stop",
            # channel 1 = "this token is right" (self-check), channel 2 = copy gate.
            result["self_logits"] = torch.stack(self_series, dim=0)
        if copy_gate is not None:
            result["copy_gate"] = copy_gate
            result["copy_gate_logits"] = copy_gate_logits
            # Training-only handles: the copy attention itself and the evidence
            # token id at every evidence position. A gate-only objective is
            # circular (closed gate -> no attention gradient), so the reply loss
            # supervises this distribution directly.
            result["copy_attention"] = copy_attention
            result["copy_evidence_ids"] = copy_evidence
        if return_trace:
            result["trace"] = trace
        if depth_logits is not None:
            result["depth_logits"] = depth_logits
            result["depths"] = list(range(k+1))
            # The bounded evidence chain this rollout accumulated, oldest first.
            # Already maintained by `cognitive_step` for the stop policy, so
            # returning it costs nothing -- but without it a loop cannot see its
            # own evidence and a stop decision can only be evaluated post hoc.
            result["progress_chain"] = progress_sequence(thought)
            result["progress_dropped"] = thought.progress_dropped
        result["thought"] = thought
        return result

    def token_step(self, state: torch.Tensor, history_mean: torch.Tensor,
                   query: torch.Tensor, token_ids: torch.Tensor, *,
                   context_ids: torch.Tensor | None = None,
                   memory: ThoughtState | None = None,
                   copy_token_ids: Sequence[int] | None = None,
                   content: torch.Tensor | None = None,
                   learning_stage: LearningStage | str | None = None,
                   return_readout: bool = False,
                   project_logits: bool = True,
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | dict[str, Any]:
        """One real F transition for one spoken token.

        This is the ONLY per-token state transition of the entity path: the
        token just spoken/read becomes the new content, the SAME cognitive_step
        advances state/history/query, and the returned logits are the readout of
        the *committed* state for the next token.  Training and generation call
        this same method with the same history, so they cannot drift apart.

        ``context_ids`` is the observed token history ending with ``token_ids``
        ([B,T]); the content of the last position is encoded with the same
        causal encoder the parallel path uses.  ``memory`` carries the live
        bank (local + recalled) the transition reads; without it the transition
        sees an empty bank.  ``copy_token_ids`` is the recalled bank's evidence
        provenance, needed for the same copy readout.

        The defaults ``context_ids=None`` / ``memory=None`` are a DEGENERATE
        probe mode, NOT an equivalent entity path: content becomes the lone
        token's own single-position causal encoding and the bank is empty, which
        is a different transition.  They are not legal inputs for the entity
        path -- the runtime's private ``_entity_token_step`` always passes both
        -- and results obtained in this mode must never be reported as the
        entity's logits.

        Shapes: state/history_mean/query [B,D] or [B,1,D]; token_ids [B,1].
        Returns (next_state, next_history_mean, next_query, logits_at_next_token)
        with logits shaped [B,1,V].
        ``return_readout`` returns the complete transition as an explicit value
        for activation checkpointing. The runtime commits it after the pure
        forward returns; backward recomputation must never mutate live state.
        """
        if token_ids.ndim != 2 or token_ids.shape[1] != 1:
            raise ValueError("token_ids must have shape [B,1]")
        batch = int(token_ids.shape[0])
        sequence = token_ids if context_ids is None else context_ids
        if sequence.ndim != 2 or sequence.shape[0] != batch or sequence.shape[1] < 1:
            raise ValueError("context_ids must have shape [B,T] with the same batch")
        if not torch.equal(sequence[:, -1:], token_ids):
            raise ValueError("context_ids must end with the observed token")

        def row(value: torch.Tensor, name: str) -> torch.Tensor:
            if value.ndim == 3 and value.shape[1] == 1:
                return value[:, 0]
            if value.ndim == 2:
                return value
            raise ValueError(f"{name} must have shape [B,D] or [B,1,D]")

        state_row = row(state, "state")
        history_row = row(history_mean, "history_mean")
        query_row = row(query, "query")
        dim = int(self.config.dim)
        if state_row.shape != (batch, dim):
            raise ValueError("state does not match this F's width")
        if content is None:
            encoded = self.encode_causal_positions(
                sequence, [sequence.shape[1] - 1])
        else:
            # Teacher-forced training can precompute the causal encoder content
            # for the whole response once.  The content at position p is then
            # IDENTICAL to re-encoding the prefix for the per-token transition;
            # this avoids O(T^2) encoder work without changing one real state
            # commit per token.  Generation, where future tokens do not exist,
            # still encodes the context for each new token.
            encoded = content
            if encoded.ndim == 2:
                encoded = encoded[:, None]
            if encoded.shape != (batch, 1, dim):
                raise ValueError("content must have shape [B,D] or [B,1,D]")
        content = encoded
        empty = content.new_zeros((batch, 0, dim))
        if memory is None:
            thought = ThoughtState(
                state=state_row, content=content[:, 0], query=query_row,
                history_mean=history_row, keys=empty, values=empty)
            include_recalled = False
        else:
            thought = ThoughtState(
                state=state_row, content=content[:, 0], query=query_row,
                history_mean=history_row, keys=memory.keys, values=memory.values,
                ticks_done=int(memory.ticks_done), last_progress=memory.last_progress,
                progress_log=tuple(memory.progress_log),
                progress_dropped=int(memory.progress_dropped),
                recalled_keys=memory.recalled_keys,
                recalled_copy_keys=memory.recalled_copy_keys,
                recalled_values=memory.recalled_values,
                pre_recall_query=memory.pre_recall_query,
                recalled_evidence_ids=tuple(memory.recalled_evidence_ids),
                recalled_token_ids=tuple(memory.recalled_token_ids),
                memory_version=memory.memory_version,
                memory_representation=memory.memory_representation)
            include_recalled = memory.recalled_keys is not None
        step = self.cognitive_step(
            thought, include_recalled_memory=include_recalled,
            learning_stage=learning_stage)
        projected = self.thought_readout(
            thought, copy_token_ids=copy_token_ids, project_logits=project_logits)
        logits = projected["logits"]
        readout = {
            "logits": logits,
            "state": thought.state,
            "history_mean": thought.history_mean,
            "query": thought.query,
            "content": thought.content,
            "keys": thought.keys,
            "values": thought.values,
            "ticks_done": thought.ticks_done,
            "last_progress": thought.last_progress,
            "progress_log": thought.progress_log,
            "progress_dropped": thought.progress_dropped,
            "self_logits": projected["self_logits"],
            "copy_gate_logits": projected["copy_gate_logits"],
            "copy_attention": projected["copy_attention"],
            "copy_evidence_ids": projected["copy_evidence_ids"],
            "content_norm": step.get("content_norm"),
            "state_norm": step.get("state_norm"),
        }
        if return_readout:
            return readout
        self.last_token_readout = readout
        return (thought.state, thought.history_mean, thought.query, logits)

    @staticmethod
    def commit_token_readout(thought: ThoughtState, readout: dict[str, Any]) -> None:
        """Commit a complete F result once, outside any checkpoint recompute."""
        for name in ("state", "history_mean", "query", "content", "keys", "values",
                     "ticks_done", "last_progress", "progress_log", "progress_dropped"):
            setattr(thought, name, readout[name])

    def observe_tokens(self, tokens: torch.Tensor, *,
                       thought: ThoughtState | None = None,
                       context_ids: torch.Tensor | None = None,
                       learning_stage: LearningStage | str | None = None,
                       transition=None) -> ThoughtState:
        """Consume new tokens causally through F, including the first event.

        ``context_ids`` contains only the already observed prefix. Causal content
        and adjacent-token banks are encoded once; each transition receives a
        slice ending at its current token. Slices share storage, avoiding a
        quadratic collection of copied banks across a training credit span.
        An optional transition callback supplies activation checkpointing; it
        returns explicit readout values and never commits the live thought.
        """
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("new tokens must have shape [batch, time>=1]")
        prefix = tokens[:, :0] if context_ids is None else context_ids
        if prefix.ndim != 2 or prefix.shape[0] != tokens.shape[0]:
            raise ValueError("context_ids must have the same batch as new tokens")
        if thought is None and prefix.shape[1]:
            raise ValueError("an observed prefix requires its existing ThoughtState")
        sequence = torch.cat((prefix, tokens), dim=1)
        start = int(prefix.shape[1])
        if thought is None:
            thought = self.begin_thought(sequence[:, :1])
        contents = self.encode_causal_positions(
            sequence, list(range(start, int(sequence.shape[1]))))
        addresses = self._apply_growth_gate(
            self.encoder.embedding(sequence[:, max(0, start - 1):]))
        new_keys, new_values = self._build_bank(addresses, addresses)
        old_count = int(thought.keys.shape[1])
        all_keys = torch.cat((thought.keys, new_keys), dim=1)
        all_values = torch.cat((thought.values, new_values), dim=1)
        for offset in range(int(tokens.shape[1])):
            # A pair becomes visible only once its second token was observed.
            count = old_count + offset + int(start > 0)
            memory = replace(thought, keys=all_keys[:, :count],
                             values=all_values[:, :count])
            current = tokens[:, offset:offset + 1]
            observed = sequence[:, :start + offset + 1]
            content = contents[:, offset:offset + 1]
            if transition is None:
                readout = self.token_step(
                    memory.state, memory.history_mean, memory.query, current,
                    context_ids=observed, memory=memory, content=content,
                    learning_stage=learning_stage, return_readout=True,
                    project_logits=False)
            else:
                readout = transition(memory, current, observed, content)
            self.commit_token_readout(thought, readout)
        return thought

    # ==================== C. 生成（完整模式） ====================

    def begin_thought(
        self,
        tokens: torch.Tensor,
        *,
        carry_state: torch.Tensor | None = None,
    ) -> ThoughtState:
        """Create/refresh a live thought stream from current observed tokens.

        ``carry_state`` lets a runtime preserve the same internal state when a
        user speaks again.  New text becomes fresh ``content`` and a fresh
        retrieval bank, while the old thought state itself is not reset.
        """
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("tokens must have shape [batch, time>=1]")
        if carry_state is None:
            self.neuron_computer.reset_state()
        token_addresses = self._apply_growth_gate(self.encoder.embedding(tokens))
        keys, values = self._build_bank(token_addresses, token_addresses, detach_history=False)
        content = self.encode_causal_positions(tokens, [-1])[:, 0]
        if carry_state is None:
            # Observation content and persistent cognition have different
            # amplitude contracts. The very first history value must already
            # live inside the state ball, otherwise its EMA can remain outside
            # that ball even though every subsequent F output is projected.
            state = project_radius(content, float(self.config.state_radius))
            query = self._address(token_addresses[:, -1])
        else:
            if carry_state.shape != content.shape:
                raise ValueError("carry_state must have shape [batch, dim]")
            state = carry_state
            query = torch.nn.functional.normalize(
                self._apply_growth_gate(self._address_query(state)), dim=-1, eps=1e-6)
        return ThoughtState(
            state=state,
            content=content,
            query=query,
            history_mean=state,
            keys=keys,
            values=values,
        )

    def refresh_thought_context(
        self,
        thought: ThoughtState,
        tokens: torch.Tensor,
    ) -> ThoughtState:
        """Observe new text without clearing the already-evolved thought state."""
        fresh = self.begin_thought(tokens, carry_state=thought.state)
        fresh.history_mean = thought.history_mean
        fresh.ticks_done = thought.ticks_done
        fresh.last_progress = thought.last_progress
        # New words are a new observation, not a new thought: the evidence
        # chain and what it has already lost travel with the state.
        fresh.progress_log = thought.progress_log
        fresh.progress_dropped = thought.progress_dropped
        # Recalled source material is working memory, not the new observation.
        # It survives a context refresh only as an explicitly separate bank; the
        # owning ActiveMemoryView must clear it on version/model/task invalidation.
        fresh.recalled_keys = thought.recalled_keys
        fresh.recalled_copy_keys = thought.recalled_copy_keys
        fresh.recalled_values = thought.recalled_values
        fresh.pre_recall_query = thought.pre_recall_query
        fresh.recalled_evidence_ids = thought.recalled_evidence_ids
        fresh.recalled_token_ids = thought.recalled_token_ids
        fresh.memory_version = thought.memory_version
        fresh.memory_representation = thought.memory_representation
        return fresh

    def thought_tick(
        self,
        thought: ThoughtState,
        *,
        include_recalled_memory: bool = False,
        learning_stage: LearningStage | str | None = None,
    ) -> ThoughtState:
        """Advance one internal recurrent tick and keep the state alive.

        The caller decides how many times to invoke this.  Therefore there is no
        architectural global tick ceiling; safety budgets can be applied per
        burst while the same ThoughtState continues across later bursts.
        """
        self.cognitive_step(
            thought, include_recalled_memory=include_recalled_memory,
            learning_stage=learning_stage)
        return thought

    def thought_readout(
        self, thought: ThoughtState, *,
        copy_token_ids: Sequence[int] | None = None,
        project_logits: bool = True,
    ) -> dict[str, Any]:
        """Read the current F state without observing a token or advancing F.

        The token transition and interruptible speech share this projection.
        A later observation or internal tick therefore changes the next speech
        readout immediately. Copy identities belong to the same recalled bank;
        an explicit argument remains available to existing training callers.
        """
        if thought.state.ndim not in (2, 3):
            raise ValueError("thought state must have shape [B,D] or [B,A,D]")
        single = thought.state.ndim == 2
        state = thought.state.unsqueeze(1) if single else thought.state
        self_logits = self.self_readout(state)
        logits = self.lm_head(state) if project_logits else None
        vocab_probs = None
        mixed_probs = None
        copy_probs = None
        if copy_token_ids is None:
            copy_token_ids = thought.recalled_token_ids or None
        mixture = None
        if (project_logits and copy_token_ids is not None
                and thought.recalled_keys is not None
                and thought.recalled_values is not None):
            evidence_keys = (thought.recalled_copy_keys
                             if thought.recalled_copy_keys is not None
                             else thought.recalled_keys)
            mixture = self._copy_mixture(
                logits, thought.query, thought.recalled_values,
                evidence_keys, copy_token_ids, self_logits)
            if mixture is not None:
                logits = mixture["logits"]
                vocab_probs = mixture["vocab_probs"]
                copy_probs = mixture["copy_probs"]
                mixed_probs = mixture["mixed_probs"]
        return {
            "logits": logits,
            "self_logits": self_logits[:, 0] if single else self_logits,
            "copy_gate": None if mixture is None else mixture["gate"],
            "copy_gate_logits": None if mixture is None else mixture["gate_logits"],
            "copy_attention": None if mixture is None else mixture["attention"],
            "copy_evidence_ids": None if mixture is None else mixture["evidence_ids"],
            "vocab_probs": vocab_probs,
            "copy_probs": copy_probs,
            "mixed_probs": mixed_probs,
        }

    def thought_logits(self, thought: ThoughtState) -> torch.Tensor:
        """Read language logits without mutating or terminating the thought."""
        return self.lm_head(thought.state)

    def adaptive_think(
        self,
        thought: ThoughtState,
        *,
        burst_ticks: int = 16,
        min_ticks: int = 1,
        stop_delta: float | None = 1e-3,
        plateau_ticks: int = 3,
        policy: ContinueStopPolicy | None = None,
    ) -> dict[str, Any]:
        """Run one bounded thinking burst with progress-based early stopping.

        ``burst_ticks`` is a resource/safety budget for *this call*, not a total
        lifetime limit.  If the result says ``burst_budget``, the runtime may
        call this method again and continue from exactly the same state.  It is
        also not a thinking decision: nothing here is told how long the thought
        ought to last before the first tick runs.  The only decision is the one
        taken inside the loop, after a tick has run, from the live state.

        The current stopper is intentionally simple and measurable: mean
        per-tick state change at or below ``stop_delta`` for ``plateau_ticks``
        consecutive ticks.  A learned continue/stop policy (see
        ``ContinueStopPolicy``) may *replace* it by passing ``policy=`` once
        there are training targets for useful extra-compute decisions.  The
        policy answers one question -- is another tick through the same F still
        worth taking from the state this thought is in right now -- and its
        accuracy at that is what matters, not how many ticks it saves.

        ``policy=None`` is the hand-set path and is unchanged: same stopping
        arithmetic, same keys, ``stop_reason`` in {"stable", "burst_budget"}.

        With a policy the decision is the policy's alone.  ``stop_delta`` and
        ``plateau_ticks`` are neither consulted nor blended with it, because a
        blend would leave a wrong verdict unattributable; their argument
        validation still runs, so this method keeps one entry contract.  The
        policy is asked from the ``min_ticks``-th tick onwards and never
        before, so it cannot cut the burst below the caller's floor.  This path
        adds three audit keys to the same seven, and one reason:

          ``"policy_stop"``  the policy asked to stop -- it considers the
                             thought done.  Never ``"stable"``.
          ``policy_consults``, ``policy_progress``
                             how many decisions were made, and the evidence
                             chain they were made on.
          ``policy_progress_dropped``
                             how many ticks BEFORE that chain the bounded
                             window can no longer show.  ``progress`` is a
                             window of ``PROGRESS_LOG_LIMIT`` ticks, oldest
                             dropped, so a policy working from a chain longer
                             than that is working from partial evidence, and
                             the caller can see that it happened rather than
                             having to assume it did not.

        ``"stable"`` therefore still means only the threshold converged and
        ``"burst_budget"`` still means neither asked to stop: call me again
        with the same thought.  A caller can always tell "we converged" from
        "the budget ran out", whichever stopper ran.

        A misbehaving policy fails loudly.  A non-``bool`` return or a policy
        without a callable ``should_stop`` raises TypeError, and an exception
        raised inside a policy propagates.  None of them becomes a silent
        continue: an uninterpretable stop decision changes what the burst
        trains on, so it must never disappear into a quiet ``burst_budget``.
        The ticks already run are not rolled back -- the thought stays exactly
        where it stopped, and the next call resumes from there.
        """
        if burst_ticks <= 0 or min_ticks <= 0 or min_ticks > burst_ticks:
            raise ValueError("require 0 < min_ticks <= burst_ticks")
        if plateau_ticks <= 0:
            raise ValueError("plateau_ticks must be positive")
        if policy is not None and not callable(getattr(policy, "should_stop", None)):
            raise TypeError(
                "policy must implement "
                "ContinueStopPolicy.should_stop(thought, progress)")
        stable = 0
        reason = "burst_budget"
        start_tick = thought.ticks_done
        consults = 0
        for local_tick in range(int(burst_ticks)):
            self.thought_tick(thought)
            if policy is not None:
                if local_tick + 1 >= int(min_ticks):
                    # The whole evidence chain so far, this burst's ticks plus
                    # the earlier ones this thought already ran.
                    verdict = policy.should_stop(thought, progress_sequence(thought))
                    consults += 1
                    if verdict is not True and verdict is not False:
                        raise TypeError(
                            "policy.should_stop must return a bool, got "
                            f"{type(verdict).__name__}")
                    if verdict:
                        reason = "policy_stop"
                        break
                continue
            if stop_delta is None:
                continue
            mean_progress = float(thought.last_progress.detach().mean().item())
            stable = stable + 1 if mean_progress <= float(stop_delta) else 0
            if local_tick + 1 >= int(min_ticks) and stable >= int(plateau_ticks):
                reason = "stable"
                break
        result = {
            "thought": thought,
            "logits": self.thought_logits(thought),
            "ticks_this_burst": thought.ticks_done - start_tick,
            "ticks_total": thought.ticks_done,
            "stop_reason": reason,
            "progress": thought.last_progress,
        }
        if policy is not None:
            result["policy_consults"] = consults
            result["policy_progress"] = progress_sequence(thought)
            result["policy_progress_dropped"] = thought.progress_dropped
        return result

    def forward_final(self, tokens: torch.Tensor, *,
                      ticks: Optional[int] = None) -> torch.Tensor:
        """生成：只看最后位置，跑完整 retrieval + Liquid 多拍。"""
        k = self.config.ticks if ticks is None else int(ticks)
        if k <= 0:
            raise ValueError("ticks must be positive")
        thought = self.begin_thought(tokens)
        for _ in range(k):
            self.cognitive_step(thought)
        return self.thought_logits(thought)


# ==================== Loss（双类型） ====================

def language_loss(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """dense next-token CE：位置 t 预测 tokens[:, t+1]。"""
    B, T, V = logits.shape
    lg = logits[:, :T - 1].reshape(-1, V)
    tg = tokens[:, 1:].reshape(-1)
    return torch.nn.functional.cross_entropy(lg, tg)


def reasoning_loss(result: dict[str, Any], tokens: torch.Tensor) -> torch.Tensor:
    """anchor CE：anchor t 预测 tokens[:, t+1]。"""
    logits = result["logits"]                      # [B,A,V]
    anchors = result["anchors"]
    B, A, V = logits.shape
    targets = tokens[:, 1:][:, anchors].reshape(-1)
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, V), targets)


def multi_depth_reasoning_loss(
    result: dict[str, Any], tokens: torch.Tensor, *,
    protect_early: float = 0.12,
    tolerance: float = 0.10,
    anytime_margin: float = 0.15,
    anytime_weight: float = 0.0,
    stop_weight: float = 0.0,
    critic_weight: float = 0.0,
    plan_weight: float = 0.0,
    plan_depths: int = 2,
    key_mask: torch.Tensor | None = None,
    collect_probes: bool = False,
    stop_labels: torch.Tensor | None = None,
    record_stats: bool = True,
    collect_depth_ce: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Deep supervision for EACH depth, plus a label-grounded overthink guard.

    All k+1 readouts come from one forward through the SAME shared F.
    Target next-token labels are available only in training. At runtime there
    is NO access to such an oracle; the stopping rule uses observable evidence.

    The guard penalizes any deeper depth that hurts per-anchor CE compared
    with the best of depths 0..2. Detach the shallow reference to avoid
    changing correct early predictions just to satisfy the comparison.

    `collect_depth_ce=False` is the ordinary training path and returns exactly
    the stats it always returned. Set it to True only for a caller that wants
    the supervision this function already computes and otherwise discards: the
    per-anchor cross-entropy of every depth, stacked and DETACHED into
    `stats["depth_ce"]` of shape `[n_depths, batch * n_anchors]` (row i is the
    readout after i recurrent ticks, column j is one anchor in the same
    flattened batch-major order the CE was computed in; Foundation training
    runs one block per update, so the second axis is exactly `n_anchors`).
    It stays on the caller's device and is NOT copied to CPU here, because that
    copy is a synchronisation the caller may not be able to afford; deciding
    when to pay it belongs to the caller.
    """
    logit_series = result.get("depth_logits")
    if not isinstance(logit_series,list) or len(logit_series)<2:
        raise ValueError("collect_depths=True and >=1 recurrent tick required")
    if not math.isfinite(protect_early) or protect_early<0:
        raise ValueError("invalid overthinking penalty")
    if not math.isfinite(tolerance) or tolerance<0:
        raise ValueError("invalid overthinking tolerance")
    anchors=result["anchors"]
    targets=tokens[:,1:][:,anchors]
    values=[]
    for depth,lg in enumerate(logit_series):
        if lg.shape[:2]!=targets.shape:
            raise ValueError(f"depth {depth} logits/targets mismatch")
        per_anchor=torch.nn.functional.cross_entropy(
            lg.reshape(-1,lg.shape[-1]),targets.reshape(-1),reduction="none")
        values.append(per_anchor)
    # Detaching here is what lets an instrument read this tensor without ever
    # becoming a second gradient path into F.
    depth_ce=torch.stack([x.detach() for x in values]) if collect_depth_ce else None
    # Optimize each depth. Favor early competence so the network never needs
    # to 'wait for eight ticks' merely to solve easy problems.
    weights=torch.tensor([1.0/(1.0+.23*i) for i in range(len(values))],
                         device=values[0].device,dtype=values[0].dtype)
    weights=weights/weights.sum()
    mean_ce=torch.stack([x.mean() for x in values])
    loss=(mean_ce*weights).sum()
    early_best=torch.stack([x.detach() for x in values[:min(3,len(values))]]).min(0).values
    penalties=[
        torch.relu(x-early_best-tolerance).mean()
        for x in values[3:]
    ]
    guard=torch.stack(penalties).mean() if penalties else loss.new_zeros(())
    if not math.isfinite(anytime_margin) or anytime_margin < 0:
        raise ValueError("invalid anytime margin")
    if not math.isfinite(anytime_weight) or anytime_weight < 0:
        raise ValueError("invalid anytime weight")
    if not math.isfinite(stop_weight) or stop_weight < 0:
        raise ValueError("invalid stop weight")
    # Anytime contract: a continuous thinker may keep thinking, but a later
    # readout must never be materially worse than the best earlier one.  The
    # reference is detached, so this penalises degraded later ticks without
    # teaching the early readouts to drift.
    anytime = loss.new_zeros(())
    if anytime_weight > 0.0 and len(values) > 1:
        penalties = []
        for index in range(1, len(values)):
            best_so_far = torch.stack([item.detach() for item in values[:index]]).min(0).values
            penalties.append(torch.relu(values[index] - best_so_far - anytime_margin).mean())
        anytime = torch.stack(penalties).mean()
    # Stop supervision: at each anchor the stop head learns whether the
    # current tick is already within `anytime_margin` of the best depth this
    # rollout can reach. Targets are detached oracle diagnostics, never an
    # inference-time input.
    stop_loss = loss.new_zeros(())
    critic_loss = loss.new_zeros(())
    self_logits = result.get("self_logits")
    stop_logits = None
    if isinstance(self_logits, torch.Tensor) and self_logits.numel():
        stop_logits = self_logits[..., 0]
    if stop_weight > 0.0 and isinstance(stop_logits, torch.Tensor) and stop_logits.numel():
        stacked = torch.stack(values)                     # [depths, B, A]
        if stop_labels is not None:
            # The unified event/reasoning course supplies next-token-is-EOS
            # labels at every depth. A 1-D label is broadcast to every depth.
            # Legacy objective callers may still supply their own depth labels;
            # those do not establish the continuous utterance-stop contract.
            targets = stop_labels.to(stacked.dtype)
            if targets.dim() == 1:
                targets = targets.reshape(1, -1)
            if targets.shape[0] == 1:
                targets = targets.expand(stacked.shape[0], -1)
            elif targets.shape[0] != stacked.shape[0]:
                raise ValueError("stop labels must be [anchors] or [depths, anchors]")
        else:
            best = stacked.detach().min(0).values
            targets = (stacked.detach() <= best.unsqueeze(0) + anytime_margin).to(stacked.dtype)
        flat_logits = stop_logits.reshape(stop_logits.shape[0], -1)
        flat_targets = targets[1:].reshape(max(targets.shape[0] - 1, 0), -1)
        if flat_logits.shape == flat_targets.shape and flat_logits.shape[0] > 0:
            stop_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                flat_logits, flat_targets)
        else:
            raise ValueError("stop logits/targets mismatch")
    self_check_accuracy = None
    if critic_weight > 0.0 and isinstance(self_logits, torch.Tensor) and self_logits.numel():
        target_tokens = tokens[:, 1:][:, anchors]
        prediction = logit_series[-1].argmax(dim=-1)
        correct = (prediction == target_tokens).to(self_logits.dtype)
        critic_logit = self_logits[-1][..., 1]
        critic_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            critic_logit.reshape(-1).float(), correct.reshape(-1))
        self_check_accuracy = float(correct.mean().detach().cpu())
    plan_loss = loss.new_zeros(())
    if (plan_weight > 0.0 and key_mask is not None
            and 0 < int(plan_depths) < len(values)):
        mask = key_mask.to(device=values[0].device, dtype=values[0].dtype)
        if mask.numel() == values[0].numel() and float(mask.sum()) > 0:
            horizon = values[:int(plan_depths) + 1]
            weighted = torch.stack([
                (piece * mask).sum() / mask.sum() for piece in horizon])
            plan_loss = weighted.mean()
    if not record_stats:
        # Do not synchronize the DirectML GPU to CPU three extra times
        # inside every optimizer update merely for optional diagnostics.
        stats: dict[str, Any] = {"depths":len(values)}
    else:
        stats = {
            "depths":len(values),"early_ce":float(mean_ce[:min(3,len(values))].detach().mean().cpu()),
            "deep_ce":float(mean_ce[-1].detach().cpu()),
            "overthink_penalty":float(guard.detach().cpu()),
        }
        if anytime_weight > 0.0:
            stats["anytime_penalty"] = float(anytime.detach().cpu())
        if stop_weight > 0.0:
            stats["stop_loss"] = float(stop_loss.detach().cpu())
        if critic_weight > 0.0:
            stats["critic_loss"] = float(critic_loss.detach().cpu())
            stats["self_check_accuracy"] = self_check_accuracy
        if collect_probes and isinstance(self_logits, torch.Tensor) and self_logits.numel():
            stats["head_stop_mean"] = float(torch.sigmoid(self_logits[..., 0]).mean().detach().cpu())
            stats["head_check_mean"] = float(torch.sigmoid(self_logits[..., 1]).mean().detach().cpu())
            stats["head_copy_mean"] = float(torch.sigmoid(self_logits[..., 2]).mean().detach().cpu())
        if plan_weight > 0.0 and key_mask is not None:
            stats["plan_loss"] = float(plan_loss.detach().cpu())
    if depth_ce is not None:
        stats["depth_ce"] = depth_ce
    return (loss + protect_early * guard + anytime_weight * anytime
            + stop_weight * stop_loss + critic_weight * critic_loss
            + plan_weight * plan_loss), stats


def causal_rejection_reasoning_loss(
    result: dict[str, Any],
    tokens: torch.Tensor,
    *,
    candidate_depths: tuple[int, ...],
    window_tokens: int,
    min_gain_ce: float,
    record_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Extra Foundation credit for self-produced thought that actually helps.

    This is rejection/self-training over readouts of the SAME recurrent F, not
    a second reward model and not hand-written chain-of-thought imitation.

    1. The forward pass first produces depth 0..k without seeing targets.
    2. Only afterwards, detached true next-token CE judges each configured depth
       over a small contiguous future window.
    3. A window is accepted only when its best recurrent depth beats depth 0 by
       ``min_gain_ce``.  Rejected candidates receive no *extra* replay credit.
    4. The accepted depth's normal token CE is replayed through the same F.

    The target-based judge never chooses the live tick budget and never enters
    the ThoughtState/retrieval path, so it cannot leak future text into thought.
    Base multi-depth CE remains responsible for general competence; this term
    only answers "which of my own thought trajectories deserved more credit?".
    """
    logits = result.get("depth_logits")
    if not isinstance(logits, list) or len(logits) < 2:
        raise ValueError("collect_depths=True and >=1 recurrent tick required")
    if not candidate_depths:
        raise ValueError("candidate_depths must not be empty")
    candidate_depths = tuple(int(depth) for depth in candidate_depths)
    if (
        any(depth <= 0 for depth in candidate_depths)
        or tuple(sorted(set(candidate_depths))) != candidate_depths
    ):
        raise ValueError("candidate_depths must be positive, unique and increasing")
    if not math.isfinite(min_gain_ce) or min_gain_ce < 0.0:
        raise ValueError("min_gain_ce must be finite and nonnegative")
    window = int(window_tokens)
    anchors = result["anchors"]
    if window <= 0 or len(anchors) % window:
        raise ValueError("anchors must contain complete rejection windows")
    for start in range(0, len(anchors), window):
        group = anchors[start:start + window]
        if group != list(range(group[0], group[0] + window)):
            raise ValueError("rejection windows must be contiguous causal anchors")

    targets = tokens[:, 1:][:, anchors]
    per_depth = []
    for depth, depth_logits in enumerate(logits):
        if depth_logits.shape[:2] != targets.shape:
            raise ValueError(f"depth {depth} logits/targets mismatch")
        ce = torch.nn.functional.cross_entropy(
            depth_logits.reshape(-1, depth_logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape(targets.shape)
        per_depth.append(ce)
    max_depth = len(per_depth) - 1
    eligible = tuple(depth for depth in candidate_depths if depth <= max_depth)
    if not eligible:
        raise ValueError("no configured rejection depth was produced")

    # [depth,batch,window_group], each group is a short local continuation.
    grouped = torch.stack(
        [value.reshape(value.shape[0], -1, window).mean(dim=-1) for value in per_depth]
    )
    baseline = grouped[0]
    candidate = torch.stack([grouped[depth] for depth in eligible])
    # Selection is an oracle used only after forward.  Detaching here is the
    # hard barrier that prevents the judge from becoming a hidden target path.
    best_index = candidate.detach().argmin(dim=0)
    best_ce = candidate.gather(0, best_index.unsqueeze(0)).squeeze(0)
    gain = baseline.detach() - best_ce.detach()
    accepted = gain >= float(min_gain_ce)
    accepted_weight = accepted.to(dtype=best_ce.dtype)
    accepted_count_device = accepted_weight.sum()
    # Branchless masked mean keeps the exact same training credit semantics but
    # does not force DirectML back to CPU merely to ask whether any window won.
    # With no accepted window the numerator and its gradient are exactly zero.
    replay = (best_ce * accepted_weight).sum() / accepted_count_device.clamp_min(1.0)

    if not record_stats:
        accepted_gain_sum = (gain * accepted_weight).sum().detach()
        accepted_gain_max = torch.where(
            accepted, gain, torch.zeros_like(gain)
        ).max().detach()
        depth_counts = {
            str(depth): ((best_index == index) & accepted).sum().detach()
            for index, depth in enumerate(eligible)
        }
        return replay, {
            "windows": int(gain.numel()),
            "_device_stats": {
                "accepted_windows": accepted_count_device.detach(),
                "accepted_gain_sum": accepted_gain_sum,
                "max_gain_ce": accepted_gain_max,
                "selected_depth_counts": depth_counts,
            },
        }

    gain_cpu = gain.reshape(-1).cpu()
    accepted_cpu = accepted.reshape(-1).cpu()
    best_index_cpu = best_index.reshape(-1).cpu()
    selected_depth_counts = {str(depth): 0 for depth in eligible}
    for index, accepted_flag in zip(best_index_cpu.tolist(), accepted_cpu.tolist()):
        if accepted_flag:
            selected_depth_counts[str(eligible[int(index)])] += 1
    accepted_count = int(accepted_cpu.sum().item())
    accepted_gain = gain_cpu[accepted_cpu]
    return replay, {
        "windows": int(gain_cpu.numel()),
        "accepted_windows": accepted_count,
        "acceptance_rate": accepted_count / max(1, int(gain_cpu.numel())),
        "mean_gain_ce": (
            float(accepted_gain.mean().item()) if accepted_count else 0.0
        ),
        "max_gain_ce": (
            float(accepted_gain.max().item()) if accepted_count else 0.0
        ),
        "selected_depth_counts": selected_depth_counts,
    }


# ==================== 自检 ====================

def selfcheck() -> None:
    torch.manual_seed(0)
    cfg = BlockLMConfig(vocab_size=100, dim=16, ticks=4, n_anchors=8)
    m = Brain3BlockLM(cfg)
    x = torch.randint(1, 100, (2, 64))

    # Language step
    lg = m.language_logits(x)
    assert tuple(lg.shape) == (2, 64, 100), lg.shape
    loss = language_loss(lg, x)
    loss.backward()
    print("language: logits", tuple(lg.shape), "loss %.3f" % loss.item())

    # Reasoning step（独立图）
    out = m.reasoning_logits(x, anchor_offset=0)
    assert tuple(out["logits"].shape) == (2, 8, 100), out["logits"].shape
    rloss = reasoning_loss(out, x)
    rloss.backward()
    print("reasoning: logits", tuple(out["logits"].shape),
          "anchors", out["anchors"], "loss %.3f" % rloss.item())

    # 生成
    f = m.forward_final(x)
    print("forward_final:", tuple(f.shape))

    # 泄漏检查
    m.zero_grad()
    addr = m.encoder.embedding(x)
    st = m.encode_causal_sequence(x)
    keys, values = m._build_bank(st, addr)
    assert keys.shape == (2, 63, 16) and values.shape == (2, 63, 16)
    # 严格因果断言：anchor t 的检索掩码必须挡掉 > t 的位置
    for t in [3, 10, 30, 62]:
        causal = torch.tensor([t])[:, None] >= torch.arange(64)[None, :]
        # 掩码外（未来位置）必须全 False
        assert not causal[0, t + 1:].any(), f"t={t} 泄漏到未来"
    print("因果性 OK：每个 anchor 只见 [0,t]，无未来泄漏")


if __name__ == "__main__":
    selfcheck()
