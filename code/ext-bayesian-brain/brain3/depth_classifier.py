"""Training-time instrument: a per-input difficulty PRIOR over reasoning depth.

This module currently supplies diagnostics and supervised labels for research;
it is not wired into the live stop decision.  A future learned policy may
predict expected value from the state available at decision time, but it must
never read the realised future-token gain used as its training target.

`multi_depth_reasoning_loss` already computes a per-anchor, per-depth
cross-entropy for every depth it supervises, and then throws that tensor away.
Those numbers are the only evidence anyone has about how much thinking any given
input needs, so this module reads exactly those labels rather than inventing new
supervision for the tick policy that is guessing at it.

WHAT THE LABEL IS. `depth_labels` takes the argmin, per anchor, of the CE over
the tick budgets this plan can actually spend. Read plainly: "of the budgets on
offer, which one served this input best". That is a per-input difficulty prior,
decided from the input, once, before any budget is spent. It is the same kind of
object as the project's `learned_compute_budget` capability bit (Reasoning
Post-training): a learned budget is a prior over difficulty, not a decision.

WHAT THE LABEL IS NOT. This label is not itself the live continue/stop action,
because it is a realised outcome -- an argmin over cross-entropies against the
true next token. It exists in training and after-the-fact evaluation, while a
running policy must use only the live state and other features available at the
decision point. A separate policy may learn a forecast from those features;
feeding the realised gain back into the policy would be leakage.
The old checkpoint measurements in the archived design record describe one
training state and do not settle the general learnability of online policies.

It serves two questions, kept apart on purpose:

  * `prior` (plan mode `"best"`; `depth_labels`, `DepthClassifier`) asks, after
    the fact, WHICH budget out of a fixed menu served this input best. That
    question needs the whole rollout and is read once per anchor. It cannot say
    anything about where the benefit turns into harm.
  * `per_tick` (plan mode `"incremental"`; `per_tick_improved`, `TickPolicy`)
    asks, for each tick the loop actually ran, DID THAT TICK HELP. That question
    is per tick, and its row count is the measurement that located the benefit
    peak: 54.3% at tick 1 decaying to 28.9% at tick 8 on the live checkpoint.

Neither mode is a stop decision. `plan_mode_means` states which decision unit
each mode speaks about, so a reading of one can never be quoted as the other.

HOW THE PRIOR IS JUDGED. Not by 6-way accuracy. The measured per-depth held-out
perplexity of the real model runs 160.78 / 138.11 / 140.77 / 153.06 / 196.89 /
339.94 for 0/1/2/4/8/16 ticks, so the ladder's first class dominates and
accuracy over it is dominated by that one class. The classifier's first reading
was 32.6% against a 32.7% majority class: it had learned nothing, and the
accuracy could not show that without the baseline printed beside it.

So the headline is a value comparison instead, `budget_value_counts`: does
spending the budget the prior predicts beat spending the budget the policy
actually in force spends (`quota_floor_plus_predictive_uncertainty`, the quota
floor plus predictive-entropy deepening)? Both sides are scored by the SAME
quantity -- the realised improvement rate of the marginal tick at the chosen
budget -- on the SAME anchors, and the sample count behind each figure is
reported with it. Majority-class accuracy is still emitted, as a cheap second
opinion that has already caught one fake result, but it is not the headline.

The evidence an online decision may READ is a separate question from the
outcome it is trained AGAINST, and they are not symmetric. The label is the
realised outcome -- the cross-entropy the tick's own readout produced against
the true next token, compared with the readout before it. That needs the
target, so it exists only in training and only after the fact. The features
must not: at the tick the decision is made the only honest inputs are the live
continuous cognitive state F is in at that instant (`state`, `history_mean`,
`last_progress`, `ticks_done`), exactly what `ContinueStopPolicy.should_stop(
thought, progress)` receives at inference. Feeding realised gains back in as
inputs would train a policy on evidence a running loop can never see, and the
accuracy it then reports would be a number about the past, not a decision.

It is deliberately NOT part of the cognitive body:

  * `Brain3BlockLM` holds no submodule of this class, so `cp["model"]` is
    unchanged and every `load_state_dict(..., strict=True)` on the single 18 GB
    `brain3.pt` still resolves against the existing weights.
  * Its parameters travel in the checkpoint's `extra` dict, which the stage
    contract only reads for stage/capabilities/persistent-memory identity and
    otherwise carries verbatim; `validate_checkpoint_contract` does not reject
    keys it does not know.
  * Its output is never fed back into F, the Foundation loss or the trainer's
    tick allocation. This is a reading, not a gate, and it stays that way: the
    prior is an opt-in measuring device, not a router.
  * Its final layer is zero-initialised, so at birth every logit is exactly zero
    and the head returns a uniform distribution. An instrument with no opinion
    cannot change any behaviour even if someone reads its argmax, and a
    confidently wrong random head would immediately start steering compute
    allocation with noise. This is the same birth contract the project already
    uses for `identity_gate` and for newly appended output rows: a component that
    must be switched on deliberately must not arrive already shouting.
  * It owns a private optimiser instance and receives already-detached anchor
    states, and `step` detaches again, so there is no gradient path from its
    loss back into the cognitive body.

Whether this difficulty prior ever earns a permanent seat inside F is a separate
decision. It has not been made.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
from torch import nn

from .checkpoint import move_optimizer_state_to_param_device
from .optim import DMLFriendlyAdamW

SCHEMA = "brain3-depth-classifier/v1"
TICK_POLICY_SCHEMA = "brain3-tick-policy/v1"
DEFAULT_TICKS = (1, 2, 4, 8, 16)
NO_LABEL = -1
DEFAULT_LR = 3e-3
# What a continue/stop decision is allowed to read, in the order `TickPolicy`
# expects them. This is not a summary chosen for convenience: it is exactly the
# live continuous cognitive state, taken at the tick being decided. A decision
# taken from anything computed before the loop started would be a router picking
# a budget, which is the thing this project is not.
TICK_POLICY_INPUTS = ("state", "history_mean", "last_progress", "ticks_done")

# The unit each plan mode decides about. Neither of them is "stop". The `best`
# mode is the difficulty prior: one whole tick BUDGET per anchor, chosen from
# the input, before anything is spent. The `incremental` mode is the per-tick
# realised OUTCOME: one observation per executed tick, read after the fact.
# These are different denominators over different populations, so a number from
# one is not a number from the other and neither is a continue/stop decision.
# Telemetry carries this next to every reading, and `plan_mode_means` returns it
# so a caller cannot get the pairing wrong.
PLAN_MODE_DECISION_UNIT = {
    "best": "one_tick_budget_per_input",
    "incremental": "one_realised_outcome_per_executed_tick",
}
PLAN_MODE_QUESTION = {
    "best": "how much reasoning depth does this input need",
    "incremental": "did this executed tick actually improve the prediction",
}


def plan_mode_means(mode: str) -> dict[str, str]:
    """The decision unit a plan mode reports about, plus the question it asks.

    Deliberately does NOT echo the mode back under a `mode` key: the telemetry
    envelope already spends `mode` on language-vs-reasoning, and an event that
    carried both would be a collision waiting to be misread. `target_mode`
    already names the mode.
    """
    key = str(mode)
    if key not in PLAN_MODE_DECISION_UNIT:
        return {}
    return {"decision_unit": PLAN_MODE_DECISION_UNIT[key],
            "question": PLAN_MODE_QUESTION[key]}

# The host-side scalar vector `budget_value_counts` transfers, in order. The
# order IS the transfer layout, which is why it is a named constant and not a
# list rebuilt at the call site. `CE_SCALARS` are nats, not counts.
SCALAR_NAMES = (
    "anchors", "prior_unpredicted", "prior_no_tick", "prior_beyond_rollout",
    "prior_unobserved_depth", "quota_no_tick", "quota_observable", "quota_helped",
    "paired", "paired_prior_helped", "paired_quota_helped", "paired_prior_gain_ce",
    "paired_quota_gain_ce", "paired_prior_ce", "paired_quota_ce",
)
CE_SCALARS = frozenset({
    "paired_prior_gain_ce", "paired_quota_gain_ce", "paired_prior_ce", "paired_quota_ce",
})


@dataclass(frozen=True)
class DepthLabel:
    """The tick menu the classifier's classes stand for.

    Class 0 is reserved for "this anchor needed no extra thinking". Classes
    1..len(ticks) index `ticks` in order, so the default ladder
    ``(1, 2, 4, 8, 16)`` gives six classes: 0 ticks, then 1, 2, 4, 8 and 16.
    """

    ticks: tuple[int, ...] = DEFAULT_TICKS

    def __post_init__(self) -> None:
        ticks = tuple(int(item) for item in self.ticks)
        if not ticks or any(item <= 0 for item in ticks) or tuple(sorted(set(ticks))) != ticks:
            raise ValueError("tick ladder must be positive, unique and increasing")
        object.__setattr__(self, "ticks", ticks)

    @property
    def n_classes(self) -> int:
        return 1 + len(self.ticks)

    def ticks_for_class(self, index: int) -> int:
        """Class id -> the tick count it names. Class 0 names zero ticks."""
        if type(index) is not int or not 0 <= index < self.n_classes:
            raise ValueError(f"class id must lie in [0, {self.n_classes})")
        return 0 if index == 0 else self.ticks[index - 1]

    def class_for_ticks(self, ticks: int) -> Optional[int]:
        """Tick count -> class id, or None when this menu cannot spend that many."""
        if type(ticks) is not int or ticks < 0:
            raise ValueError("tick count must be a nonnegative integer")
        if ticks == 0:
            return 0
        return self.ticks.index(ticks) + 1 if ticks in self.ticks else None

    def depth_columns(self, ticks: int) -> int:
        """How many depth columns a rollout that spent `ticks` produces."""
        if type(ticks) is not int or ticks < 1:
            raise ValueError("a rollout must spend at least one tick")
        return ticks + 1

    def column_classes(self, n_columns: int, *, device=None) -> torch.Tensor:
        """Class id per depth column, `NO_LABEL` where the column names no budget."""
        if type(n_columns) is not int or n_columns < 1:
            raise ValueError("a depth axis must hold at least column 0")
        columns = torch.arange(n_columns, dtype=torch.long, device=device)
        out = torch.full_like(columns, NO_LABEL)
        out[0] = 0
        for index, value in enumerate(self.ticks):
            if value < n_columns:
                out[value] = index + 1
        return out

    def as_dict(self) -> dict[str, Any]:
        return {"ticks": list(self.ticks), "n_classes": self.n_classes}


DEPTH_LABELS = DepthLabel()


def per_depth_ce_matrix(values: Sequence[torch.Tensor]) -> torch.Tensor:
    """Stack the per-depth per-anchor CE into one depth-last matrix.

    `values` is the list of `[batch, anchors]` CE tensors the reasoning loss
    computes internally. Column index i of the result is depth i, i.e. the
    readout after i recurrent ticks, which is the indexing `DepthLabel`
    assumes. This helper only reshapes; it does not recompute any CE.
    """
    series = list(values)
    if len(series) < 2:
        raise ValueError("per-depth CE must cover at least depths 0 and 1")
    shape = tuple(series[0].shape)
    if any(tuple(item.shape) != shape for item in series):
        raise ValueError("per-depth CE tensors must share one anchor shape")
    return torch.stack([item.detach() for item in series], dim=-1)


def per_tick_gains(ce: torch.Tensor) -> torch.Tensor:
    """How much each tick the loop actually ran moved the prediction, per anchor.

    `ce` is the same `[..., n_columns]` layout `depth_labels` reads: column i is
    the cross-entropy of the readout after i recurrent ticks. The gain of tick t
    is `ce[t-1] - ce[t]`, so a POSITIVE gain means that tick made the prediction
    better and a negative one means it made it worse, which is a statement about
    one tick rather than about a budget.

    Column 0 has no previous depth, so it is NaN and always will be. So is any
    column whose comparison cannot be made, and that is the whole point of the
    NaN rather than a 0.0: a NaN/+inf entry marks a depth nobody observed, and
    padding it with "no change" would claim that thinking did nothing when in
    fact nobody looked. One missing depth therefore takes two entries with it --
    its own gain and the next tick's -- because each of those two asserts a
    comparison against the number that is missing, and no others.

    So a rollout that only reached depth k yields gains for t = 1..k and NaN
    beyond it, and a rollout that reached 16 ticks with three unobserved middle
    depths yields gains only around the depths that actually happened. Callers
    filter on `torch.isfinite`, never on `gain != 0`.

    This is the same supervision `multi_depth_reasoning_loss` already produced,
    differenced along the depth axis. It is a pure function of a detached
    tensor: no model, no gradient, no device synchronisation, two slices of
    arithmetic.

    Shape: `[..., n_columns]` in and out, float32, NaN where undefined.
    """
    if not torch.is_tensor(ce):
        raise ValueError("per-depth cross-entropy must be a tensor")
    if ce.ndim < 1 or ce.shape[-1] < 1:
        raise ValueError("per-depth cross-entropy needs a nonempty depth axis")
    work = ce.detach().to(dtype=torch.float32)
    if work.shape[-1] < 2:
        return torch.full_like(work, float("nan"))
    delta = work[..., :-1] - work[..., 1:]        # slot j is tick j+1
    # `inf - finite` is +inf, not NaN, so finiteness is checked explicitly
    # instead of being inferred from the arithmetic.
    comparable = torch.isfinite(work[..., :-1]) & torch.isfinite(work[..., 1:])
    gain = torch.full_like(delta, float("nan"))
    gain = torch.where(comparable, delta, gain)
    return torch.cat([torch.full_like(work[..., :1], float("nan")), gain], dim=-1)


def per_tick_improved(ce: torch.Tensor, *, min_gain: float = 0.0) -> torch.Tensor:
    """`1` where tick t improved the prediction, `0` where it did not, `NO_LABEL` where nobody can tell.

    The training target for one continue/stop decision: tick t is worth having
    taken exactly when its readout beat the readout before it. Every executed
    tick is a decision point, including depths the tick menu cannot select (a
    4-tick rollout decides about ticks 1, 2, 3 and 4, even though "3 ticks" is
    not a budget anything would ever spend), because the loop takes one tick at a
    time and asks about each one. That is the difference from `depth_labels`,
    whose candidates are restricted to the menu.

    `min_gain` is a margin in nats and defaults to zero, so by default any strict
    improvement counts and an exactly-flat tick does not. A margin is available
    but is NOT set here for the same reason `depth_labels` takes no margin:
    choosing it would put a hand-set prior about how much a tick is worth into
    the target, and the instrument would then be reporting that prior back to
    the policy instead of reporting what the tick did. If a margin is ever
    wanted it belongs in the plan contract, not in this default.

    Shape: `[..., n_columns]` in, `[...]` of int64 out; column 0 and every
    unobserved column are `NO_LABEL` and must be dropped, never relabelled.
    """
    if not math.isfinite(float(min_gain)):
        raise ValueError("min_gain must be finite")
    gains = per_tick_gains(ce)
    decided = torch.isfinite(gains)
    helped = torch.zeros_like(gains, dtype=torch.long)
    helped = torch.where(gains > float(min_gain), torch.ones_like(helped), helped)
    return torch.where(decided, helped, torch.full_like(helped, NO_LABEL))


def depth_labels(ce: torch.Tensor, *, labels: DepthLabel = DEPTH_LABELS) -> torch.Tensor:
    """Turn per-anchor per-depth CE into one difficulty label per anchor.

    The label answers exactly one question: of the tick budgets this plan can
    actually spend, which one served this input best? Read as a prior, it is
    "this input needs about this much thinking", decided from the input before
    any budget is spent. It is NOT a continue/stop decision and cannot be: it is
    an argmin over cross-entropies against the true next token, so it only
    exists once that token exists. It reads supervision the Foundation loss
    already computed; it adds no new objective.

    Rules, applied in this order:

    1. The LAST axis of `ce` is depth and is indexed by ticks used, so column i
       is the readout after i recurrent ticks. Only columns this rollout
       actually produced may be consulted.
    2. A column is a CANDIDATE only when its tick count names a spendable
       budget: column 0 always is (class 0, "needed no extra thinking"), and
       column t is one only when t is in the plan's `reasoning_adaptive_ticks`.
       A rollout that spent 4 ticks yields columns 0..4, but column 3 names 3
       ticks, which this tick policy can never choose. Such a column was
       observed yet is not selectable, and it is excluded rather than rounded up
       to the next budget, because labelling it "4 ticks" would claim something
       the measurement never showed.
    3. A NaN or +inf entry marks a column that was not observed at all, such as
       padding on a shorter rollout. It is excluded the same way.
    4. The label is the class of the smallest CE among candidate columns. No
       margin is required to beat a shallower column: the Foundation loss already
       carries an overthink guard that prefers early competence, and re-encoding
       that prior here would make this instrument report the guard back to itself
       instead of reporting where the raw CE minimum actually sits.
    5. Ties go to the SMALLEST class id, i.e. the shallowest budget. The winner
       is selected as the position of the minimum rather than as whatever index
       a backend reduction happens to return first for a tie, so the answer does
       not depend on reduction tie-breaking behaviour.
    6. An anchor with no candidate column left is UNLABELLED and receives
       NO_LABEL (-1); `depth_label` returns None for it. Such an anchor must be
       dropped before training and is never silently relabelled as depth 0,
       which would teach the classifier that unusable anchors need no thinking.

    Shape: `[..., n_columns]` in, `[...]` of int64 labels out.
    """
    if not torch.is_tensor(ce):
        raise ValueError("per-depth cross-entropy must be a tensor")
    if ce.ndim < 1 or ce.shape[-1] < 1:
        raise ValueError("per-depth cross-entropy needs a nonempty depth axis")
    n_columns = int(ce.shape[-1])
    work = ce.detach().to(dtype=torch.float32)
    classes = labels.column_classes(n_columns, device=work.device)
    usable = classes >= 0
    score = torch.where(
        usable & torch.isfinite(work),
        work,
        torch.full_like(work, float("inf")),
    )
    best = score.amin(dim=-1, keepdim=True)
    winner = (score == best) & torch.isfinite(best)
    order = torch.arange(n_columns, dtype=torch.long, device=work.device).expand_as(winner)
    pick = torch.where(winner, order, n_columns).amin(dim=-1, keepdim=True)
    return torch.where(
        pick < n_columns,
        classes[pick.clamp_max(n_columns - 1)],
        torch.full_like(pick, NO_LABEL),
    ).squeeze(-1)


def depth_label(ce: torch.Tensor, *, labels: DepthLabel = DEPTH_LABELS) -> Optional[int]:
    """One anchor's label, or None when that anchor has no usable observation."""
    if not torch.is_tensor(ce) or ce.ndim != 1:
        raise ValueError("single-anchor labelling requires a 1-D depth vector")
    value = int(depth_labels(ce, labels=labels).item())
    return None if value == NO_LABEL else value


def _plain(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


class DepthClassifier(nn.Module):
    """A small dim -> hidden -> n_classes read-out of a difficulty PRIOR.

    "How deep did this input need to go", one tick budget per anchor, decided
    from the anchor state. It is the depth-prior counterpart of a learned compute
    budget: a prior over difficulty, not a decision, and not a continue/stop
    policy. Nothing in the cognitive body reads it, and it reads no tick decision.

    Born silent: `head` is exactly zero, so its output is uniform and it has no
    opinion about anything until it has been trained. Nothing in the cognitive
    body reads it yet, and this class registers no submodule into F.
    """

    def __init__(self, dim: int, hidden: int, n_classes: int, *,
                 labels: DepthLabel = DEPTH_LABELS,
                 lr: float = DEFAULT_LR, weight_decay: float = 0.0) -> None:
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (dim, hidden, n_classes)):
            raise ValueError("dim, hidden and n_classes must be positive integers")
        if n_classes != labels.n_classes:
            raise ValueError(
                f"n_classes must equal 1 + len(tick ladder) = {labels.n_classes}")
        if lr <= 0:
            raise ValueError("depth classifier learning rate must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.n_classes = int(n_classes)
        self.labels = labels
        self.steps = 0
        self.body = nn.Linear(self.dim, self.hidden)
        self.act = nn.Tanh()
        self.head = nn.Linear(self.hidden, self.n_classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.optimizer = DMLFriendlyAdamW(
            self.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    @classmethod
    def for_ladder(cls, dim: int, hidden: int, *,
                   labels: DepthLabel = DEPTH_LABELS,
                   lr: float = DEFAULT_LR, weight_decay: float = 0.0) -> "DepthClassifier":
        return cls(dim, hidden, labels.n_classes, labels=labels,
                   lr=lr, weight_decay=weight_decay)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.head(self.act(self.body(states)))

    @torch.no_grad()
    def predict(self, states: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(states) or states.ndim != 2 or states.shape[1] != self.dim:
            raise ValueError(f"expected a [n_anchors, {self.dim}] state batch")
        return self(states.to(dtype=self.body.weight.dtype)).argmax(-1)

    def step(self, states: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
        """Train ONLY this classifier on detached anchor states.

        `states` is `[n_anchors, dim]` and `labels` holds one integer class per
        anchor with no `NO_LABEL` rows: drop unlabelled anchors with the
        `depth_labels` sentinel before calling. Accuracy is read BEFORE the
        update, so it reports what the classifier believed at the moment the
        labels were produced. Returns a small record, not a loss tensor the
        caller is expected to add to anything.
        """
        if not torch.is_tensor(states) or states.ndim != 2:
            raise ValueError("anchor states must be a [n_anchors, dim] tensor")
        if states.shape[1] != self.dim:
            raise ValueError(
                f"anchor state width {states.shape[1]} does not match dim {self.dim}")
        if not torch.is_tensor(labels) or labels.ndim != 1 or labels.shape[0] != states.shape[0]:
            raise ValueError("one integer class label per anchor state is required")
        target = labels.detach().to(device=states.device, dtype=torch.long)
        if target.numel() == 0:
            return {"loss": 0.0, "correct": 0, "n": 0}
        if int(target.amin()) < 0 or int(target.amax()) >= self.n_classes:
            raise ValueError(
                f"labels must lie in [0, {self.n_classes}); "
                f"drop {NO_LABEL} rows from depth_labels before training")
        # Detaching here, not merely at the caller, is the hard barrier: this
        # instrument's loss must never become a second path into the cognitive
        # body, however convenient a fused call site might find it.
        data = states.detach().to(dtype=self.body.weight.dtype)
        logits = self(data)
        loss = torch.nn.functional.cross_entropy(logits, target)
        correct = int((logits.detach().argmax(-1) == target).sum())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.steps += 1
        return {"loss": float(loss.detach()), "correct": correct, "n": int(target.numel())}

    def snapshot(self) -> dict[str, Any]:
        """A plain dict for the checkpoint's `extra`, with the sizes to rebuild it."""
        return {
            "schema": SCHEMA,
            "dim": self.dim,
            "hidden": self.hidden,
            "n_classes": self.n_classes,
            "ticks": list(self.labels.ticks),
            "steps": int(self.steps),
            "state": _plain(self.state_dict()),
            "optimizer": _plain(self.optimizer.state_dict()),
        }


def restore(snapshot: Optional[dict[str, Any]], *,
            device=None) -> Optional[DepthClassifier]:
    """Rebuild a classifier from an `extra` snapshot; a missing snapshot is a no-op.

    Returns None when there is nothing to restore, which is the ordinary case for
    every checkpoint written before this instrument existed and for a training
    run in which no anchor ever produced a label.
    """
    if snapshot is None:
        return None
    if not isinstance(snapshot, dict):
        raise ValueError("depth classifier snapshot must be a plain dict")
    if snapshot.get("schema") != SCHEMA:
        raise ValueError(f"unsupported depth classifier snapshot schema: {snapshot.get('schema')!r}")
    missing = [key for key in ("dim", "hidden", "n_classes", "ticks", "state", "optimizer")
               if key not in snapshot]
    if missing:
        raise ValueError(f"depth classifier snapshot is incomplete: {', '.join(missing)}")
    # `Optimizer.load_state_dict` keeps references to tensors that already sit
    # on the right device, so loading straight from the caller's dict would let
    # this classifier's Adam moments mutate the checkpoint `extra` in place.
    # The snapshot has to be a value, not a view someone else keeps writing to.
    payload = _plain(snapshot)
    classifier = DepthClassifier(
        int(payload["dim"]), int(payload["hidden"]), int(payload["n_classes"]),
        labels=DepthLabel(tuple(payload["ticks"])))
    try:
        classifier.load_state_dict(payload["state"], strict=True)
        classifier.optimizer.load_state_dict(payload["optimizer"])
    except (RuntimeError, KeyError, ValueError, TypeError) as error:
        # A snapshot whose tensors disagree with its own declared sizes is
        # corrupt, not a new architecture. One error type for "unusable".
        raise ValueError(f"depth classifier snapshot does not match its declared shape: {error}") from error
    classifier.steps = int(payload.get("steps", 0))
    if device is not None:
        classifier.to(device)
        move_optimizer_state_to_param_device(classifier.optimizer)
    return classifier


def depth_accuracy(predicted: Any, truth: Any, *,
                   labels: DepthLabel = DEPTH_LABELS,
                   ignore_index: int = NO_LABEL) -> dict[str, Any]:
    """Overall accuracy plus a per-class breakdown, ignoring unlabelled rows.

    A row is dropped when either side is `ignore_index`, because a class the
    classifier never predicted cannot be scored as a miss. A class with no
    support reports `accuracy: None` rather than 0.0: an unobserved class has no
    measured rate, and 0.0 would read as "always wrong" in a dashboard.

    `majority_class_baseline` is the share of the single most common true class,
    i.e. the score of a classifier that learned the label distribution and
    nothing else. It is reported here rather than left to the reader because the
    measured failure mode of this instrument was exactly that omission: 32.6%
    accuracy next to a 32.7% majority class reads as a result and is not one.
    An `accuracy` at or below that number has learned nothing, however it is
    displayed.

    This stays a SECOND opinion, not the headline. 6-way accuracy over a ladder
    whose first class dominates cannot answer the question the prior actually
    raises; `budget_value_counts` can, and does.
    """
    predicted_values = torch.as_tensor(predicted).detach().reshape(-1).to(torch.long)
    truth_values = torch.as_tensor(truth).detach().reshape(-1).to(torch.long)
    if predicted_values.shape != truth_values.shape:
        raise ValueError("predicted classes and true labels must have the same length")
    keep = (predicted_values != ignore_index) & (truth_values != ignore_index)
    predicted_values = predicted_values[keep]
    truth_values = truth_values[keep]
    total = int(truth_values.numel())
    if total:
        lowest = int(min(int(predicted_values.amin()), int(truth_values.amin())))
        highest = int(max(int(predicted_values.amax()), int(truth_values.amax())))
        if lowest < 0 or highest >= labels.n_classes:
            raise ValueError(f"classes must lie in [0, {labels.n_classes}) or equal {NO_LABEL}")
    hits = torch.bincount(predicted_values[predicted_values == truth_values],
                          minlength=labels.n_classes)
    support = torch.bincount(truth_values, minlength=labels.n_classes)
    correct = int(hits.sum())
    return {
        "accuracy": (correct / total) if total else None,
        "correct": correct,
        "total": total,
        "ignored": int(keep.numel()) - total,
        "majority_class_baseline": (
            (int(support.amax()) / total) if total else None),
        "majority_class": (int(support.argmax()) if total else None),
        "per_class": {
            str(index): {
                "ticks": labels.ticks_for_class(index),
                "support": int(support[index]),
                "correct": int(hits[index]),
                "accuracy": (int(hits[index]) / int(support[index])
                             if int(support[index]) else None),
            }
            for index in range(labels.n_classes)
        },
    }


# ---- the headline: is the prior's budget worth spending? ------------------

def _ticks_of_class(classes: torch.Tensor, labels: DepthLabel) -> torch.Tensor:
    """Class ids -> the tick budget each one names; `-1` for `NO_LABEL`.

    Class 0 is a real answer, "this input needs no extra thinking", so it maps to
    a budget of 0 and is NOT folded into the unknown case. `-1` is reserved for a
    row nobody predicted.
    """
    table = torch.tensor([0, *labels.ticks], dtype=torch.long, device=classes.device)
    known = classes != NO_LABEL
    index = classes.clamp(min=0, max=labels.n_classes - 1)
    return torch.where(known, table[index], torch.full_like(classes, NO_LABEL))


def _at_depth(values: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    """Pick `values[..., ticks]` per row; NaN where that depth was never observed.

    A budget the rollout did not run to is not a number, it is an absent
    measurement, so it becomes NaN rather than the nearest column that does
    exist. Reading column 1 because column 4 was missing would score the policy
    on a tick it never took.
    """
    n_columns = int(values.shape[-1])
    usable = (ticks >= 0) & (ticks < n_columns)
    index = ticks.clamp(min=0, max=max(n_columns - 1, 0))
    picked = values.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    return torch.where(usable, picked, torch.full_like(picked, float("nan")))


def _masked_bincount(values: torch.Tensor, mask: torch.Tensor, length: int) -> torch.Tensor:
    """Histogram `values` into buckets `0..length`, counting only the kept rows.

    Dropped rows are parked in a scratch bucket one past the end, which is then
    sliced away. Parking them at bucket 0 instead would silently inflate
    "chose zero ticks", which is exactly the count a reader would take the
    prior's refusal to spend anything from.
    """
    index = torch.where(mask, values, torch.full_like(values, length + 1))
    return torch.bincount(index, minlength=length + 2)[:length + 1]


def budget_value_counts(ce: torch.Tensor, prior_classes: Any, quota_ticks: Any, *,
                        labels: DepthLabel = DEPTH_LABELS) -> dict[str, Any]:
    """One rollout's worth of evidence for "is the prior's budget worth spending?".

    THE COMPARISON. `prior_classes` is what the difficulty prior predicts: one
    tick budget per anchor, chosen from the anchor state alone. `quota_ticks` is
    what the policy actually in force -- `quota_floor_plus_predictive_uncertainty`,
    the quota floor plus predictive-entropy deepening -- actually spent on the same
    anchors. Both sides are scored by the SAME realised quantity, the marginal
    improvement rate of the tick at the chosen budget, read off `ce`. Acting on
    the prior is worth doing only if that rate beats the quota's on the same
    anchors.

    THE COMPARISON IS PAIRED, and that is not a convenience. A prior that wants
    more ticks than the rollout ran can only be scored on anchors whose rollout
    went that deep, and scoring it on a different population from the quota's
    would be comparing two different anchor sets. So both sides are restricted to
    the anchors where both budgets were observed, and the count of that set is
    reported beside both figures. `prior_beyond_rollout` says how many anchors the
    prior wanted deeper than anybody ran, which is the honest measure of how far
    this instrument can even see: a large value means the prior is asking for
    depth this evidence cannot grade.

    THE MARGINAL QUANTITY, deliberately. The score is the improvement of the
    TICK AT the chosen budget against the readout before it, not the total gain
    from zero. Total gain is monotonically increasing in depth on most inputs, so
    scoring it would hand the prior a free win for always answering "16 ticks"
    and would turn this into a measure of how much compute it was willing to
    waste. The marginal rate is not monotone: the realised per-tick improvement
    runs 54.3% at tick 1 decaying to 28.9% at tick 8, so choosing well means
    choosing the depth where the next tick still pays, and choosing badly is
    visible as a rate that falls.

    A budget of 0 takes no tick, so no marginal outcome exists for it. Those
    anchors are counted in `prior_no_tick` / `quota_no_tick` and excluded from the
    rates rather than scored as failures -- which is also why the prior cannot
    buy a good rate by answering class 0 everywhere: that choice is reported as a
    count, loudly, right next to the rates.

    Returns host-side counters only, so a window of rollouts can be accumulated
    and turned into rates later by `budget_value_report` without holding any
    device tensor between steps. `accumulate_budget_value` merges two windows.
    """
    if not torch.is_tensor(ce) or ce.ndim != 2:
        raise ValueError("budget value needs a [n_anchors, n_columns] depth matrix")
    work = ce.detach().to(dtype=torch.float32)
    n_anchors, n_columns = int(work.shape[0]), int(work.shape[1])
    prior = torch.as_tensor(prior_classes).detach().reshape(-1).to(
        device=work.device, dtype=torch.long)
    quota = torch.as_tensor(quota_ticks).detach().reshape(-1).to(
        device=work.device, dtype=torch.long)
    if prior.shape != quota.shape or int(prior.shape[0]) != n_anchors:
        raise ValueError("one prior class and one spent quota budget per anchor")
    if n_anchors and (int(prior.amin()) < NO_LABEL or int(prior.amax()) >= labels.n_classes):
        raise ValueError(
            f"prior classes must lie in [0, {labels.n_classes}) or equal {NO_LABEL}")
    if quota.numel() and int(quota.amin()) < 0:
        raise ValueError("a spent tick budget cannot be negative")

    prior_ticks = _ticks_of_class(prior, labels)
    prior_gain = _at_depth(per_tick_gains(work), prior_ticks)
    quota_gain = _at_depth(per_tick_gains(work), quota)
    prior_ce = _at_depth(work, prior_ticks)
    quota_ce = _at_depth(work, quota)
    prior_ok = torch.isfinite(prior_gain)
    quota_ok = torch.isfinite(quota_gain)
    prior_helped = prior_ok & (prior_gain > 0.0)
    quota_helped = quota_ok & (quota_gain > 0.0)
    paired = prior_ok & quota_ok

    limit = max(n_columns - 1, max(labels.ticks))
    counts = {
        "prior_chosen": _masked_bincount(prior_ticks, prior_ticks >= 0, limit),
        "prior_observable": _masked_bincount(prior_ticks, prior_ok, limit),
        "prior_improved": _masked_bincount(prior_ticks, prior_helped, limit),
        "quota_chosen": _masked_bincount(quota, quota >= 0, limit),
        "quota_observable": _masked_bincount(quota, quota_ok, limit),
        "quota_improved": _masked_bincount(quota, quota_helped, limit),
    }
    zero = torch.zeros((), device=work.device, dtype=torch.float64)
    # The four ways a prior budget can fail to be gradable are DISJOINT and, with
    # `paired`, partition the anchors exactly. `prior_no_tick` is the case where
    # gain column 0 is NaN by construction -- there is no previous depth to
    # compare against -- so it must be excluded from `prior_unobserved_depth` or
    # the same anchor is counted twice and the partition stops adding up.
    scalars = {
        "anchors": torch.tensor(float(n_anchors), device=work.device, dtype=torch.float64),
        "prior_unpredicted": (prior_ticks == NO_LABEL).sum(),
        "prior_no_tick": (prior_ticks == 0).sum(),
        "prior_beyond_rollout": (prior_ticks >= n_columns).sum(),
        "prior_unobserved_depth": ((prior_ticks > 0) & ~prior_ok
                                   & (prior_ticks < n_columns)).sum(),
        "quota_no_tick": (quota == 0).sum(),
        "quota_observable": quota_ok.sum(),
        "quota_helped": quota_helped.sum(),
        "paired": paired.sum(),
        "paired_prior_helped": (paired & prior_helped).sum(),
        "paired_quota_helped": (paired & quota_helped).sum(),
        "paired_prior_gain_ce": torch.where(paired, prior_gain, zero).sum(),
        "paired_quota_gain_ce": torch.where(paired, quota_gain, zero).sum(),
        "paired_prior_ce": torch.where(paired, prior_ce, zero).sum(),
        "paired_quota_ce": torch.where(paired, quota_ce, zero).sum(),
    }
    # ONE device->host transfer for the whole vector, as the rest of this file
    # does: every denominator in the report needs it, so paying the sync once
    # beats paying it once per figure. Nothing above may reach for `float()`,
    # which would turn each scalar into its own synchronisation.
    flat = torch.cat([
        torch.stack([scalars[name] for name in SCALAR_NAMES]),
        *[item.to(dtype=torch.float64) for item in counts.values()],
    ]).cpu().tolist()
    totals = {
        name: (float(value) if name in CE_SCALARS else int(round(value)))
        for name, value in zip(SCALAR_NAMES, flat)
    }
    budgeted = {
        key: {str(tick): int(counts[key][tick].item()) for tick in range(limit + 1)}
        for key in counts
    }
    return {"scalars": totals, "by_budget": budgeted, "max_budget": limit}


def accumulate_budget_value(into: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Merge one rollout's `budget_value_counts` into a window accumulator."""
    for key, value in new["scalars"].items():
        into.setdefault("scalars", {})
        into["scalars"][key] = into["scalars"].get(key, 0) + value
    for key, row in new["by_budget"].items():
        target = into.setdefault("by_budget", {}).setdefault(key, {})
        for tick, value in row.items():
            target[tick] = target.get(tick, 0) + value
    into["max_budget"] = max(int(into.get("max_budget", 0)), int(new["max_budget"]))
    return into


def _rate(improved: float, total: float) -> Optional[float]:
    """A rate, or None when nothing was measured. Never a bare 0.0."""
    return (improved / total) if total else None


def _delta(first: Optional[float], second: Optional[float]) -> Optional[float]:
    return (first - second) if (first is not None and second is not None) else None


def budget_value_report(counts: dict[str, Any], *,
                        labels: DepthLabel = DEPTH_LABELS) -> dict[str, Any]:
    """Turn accumulated `budget_value_counts` into the headline comparison.

    The number to read is `marginal_tick_improvement_rate.prior_minus_quota`,
    with `paired_anchors` beside it: a difficulty prior earns its keep only when
    spending the budget it predicts makes the marginal tick help more often than
    spending the budget the quota floor plus predictive-entropy policy spends,
    on the same anchors, by more than the noise in a handful of rows. A prior
    that ties it has learned nothing an entropy threshold would not have given
    away for free.

    `mean_ce_at_chosen_budget` is the second figure and runs the other way:
    LOWER is better there, so a negative `prior_minus_quota` is the prior
    winning. It is reported because a rate can be improved by changing which
    anchors get graded while the resulting predictions stay equally bad, and
    because "how much better is the readout you actually get" is the thing a
    compute budget is supposed to buy.

    `quota_on_all_observable` is the quota's rate over every anchor it spent a
    tick on, not just the paired ones. When it differs from the paired figure the
    paired set is not representative of the quota's own traffic, and that is
    worth seeing before believing the lift.
    """
    scalars = dict(counts.get("scalars") or {})
    by_budget = dict(counts.get("by_budget") or {})
    paired = int(scalars.get("paired", 0))
    prior_rate = _rate(float(scalars.get("paired_prior_helped", 0)), paired)
    quota_rate = _rate(float(scalars.get("paired_quota_helped", 0)), paired)
    quota_all = _rate(float(scalars.get("quota_helped", 0)),
                      float(scalars.get("quota_observable", 0)))
    prior_ce = (float(scalars.get("paired_prior_ce", 0)) / paired) if paired else None
    quota_ce = (float(scalars.get("paired_quota_ce", 0)) / paired) if paired else None
    prior_gain = (float(scalars.get("paired_prior_gain_ce", 0)) / paired) if paired else None
    quota_gain = (float(scalars.get("paired_quota_gain_ce", 0)) / paired) if paired else None
    per_budget = {}
    for tick in sorted(range(int(counts.get("max_budget", 0)) + 1)):
        name = str(tick)
        chosen = int((by_budget.get("prior_chosen") or {}).get(name, 0))
        quota_n = int((by_budget.get("quota_chosen") or {}).get(name, 0))
        observable = int((by_budget.get("prior_observable") or {}).get(name, 0))
        quota_observable = int((by_budget.get("quota_observable") or {}).get(name, 0))
        if not chosen and not quota_n:
            continue
        per_budget[name] = {
            "ticks": tick,
            "class": labels.class_for_ticks(tick),
            "prior_chosen": chosen,
            "prior_graded": observable,
            "prior_rate": _rate(float((by_budget.get("prior_improved") or {}).get(name, 0)),
                                observable),
            "quota_chosen": quota_n,
            "quota_graded": quota_observable,
            "quota_rate": _rate(float((by_budget.get("quota_improved") or {}).get(name, 0)),
                                quota_observable),
        }
    return {
        "question": ("does spending the tick budget the difficulty prior predicts beat "
                     "spending the budget quota_floor_plus_predictive_uncertainty spends"),
        "decision_unit": PLAN_MODE_DECISION_UNIT["best"],
        "anchors": int(scalars.get("anchors", 0)),
        "paired_anchors": paired,
        "marginal_tick_improvement_rate": {
            "prior": prior_rate,
            "quota_on_paired_anchors": quota_rate,
            "quota_on_all_observable": quota_all,
            "prior_minus_quota": _delta(prior_rate, quota_rate),
            "prior_improved": int(scalars.get("paired_prior_helped", 0)),
            "quota_improved": int(scalars.get("paired_quota_helped", 0)),
            "higher_is_better": True,
        },
        "mean_ce_at_chosen_budget": {
            "prior": prior_ce,
            "quota_on_paired_anchors": quota_ce,
            "prior_minus_quota": _delta(prior_ce, quota_ce),
            "lower_is_better": True,
        },
        "mean_marginal_gain_ce": {
            "prior": prior_gain,
            "quota_on_paired_anchors": quota_gain,
            "prior_minus_quota": _delta(prior_gain, quota_gain),
            "higher_is_better": True,
        },
        "by_budget": per_budget,
        # The ways a predicted budget can be unscoreable, DISJOINT and together
        # with `paired_anchors` an exact partition of `anchors`. All of them are
        # counted rather than dropped, because "how often does this instrument
        # not know" is a property of the evidence and belongs in the reading.
        "prior_unpredicted": int(scalars.get("prior_unpredicted", 0)),
        "prior_chose_no_tick": int(scalars.get("prior_no_tick", 0)),
        "prior_beyond_rollout": int(scalars.get("prior_beyond_rollout", 0)),
        "prior_unobserved_depth": int(scalars.get("prior_unobserved_depth", 0)),
        "quota_chose_no_tick": int(scalars.get("quota_no_tick", 0)),
        "anchors_accounted_for": (
            int(scalars.get("anchors", 0)) == paired
            + int(scalars.get("prior_unpredicted", 0))
            + int(scalars.get("prior_no_tick", 0))
            + int(scalars.get("prior_beyond_rollout", 0))
            + int(scalars.get("prior_unobserved_depth", 0))),
        "coverage_caveat": (
            "paired anchors are only those whose rollout ran at least as deep as "
            "the prior asked for, so this set over-represents rollouts that went "
            "deep; read prior_beyond_rollout before believing the lift"),
    }


class TickPolicy(nn.Module):
    """Per-executed-tick OUTCOME read-out, born as silent as `DepthClassifier`.

    Not a stop decision and not wired to one. Two classes: 1 = the tick that was
    taken improved the prediction, 0 = it did not. The polarity is the inverse of
    `ContinueStopPolicy.should_stop` on purpose, because a decision applied
    backwards is indistinguishable from a decision that is simply wrong.

    The input row is the live continuous cognitive state at the tick being
    decided, in `TICK_POLICY_INPUTS` order: `state` and `history_mean` at that
    depth, the running `last_progress` summary and `ticks_done`, giving a fixed
    width of `2*dim + 2`. That is not a design preference; it is the only
    feature set a running loop could actually produce, because it is what
    `should_stop(thought, progress)` is handed at inference. The training label
    is the opposite kind of thing: the realised outcome of that tick, which
    needs the true next token and therefore exists only here, after the fact.

    Born with an exactly zero head, like every other component in this project
    that must be switched on deliberately. At birth its output is uniform, so
    `continue_probability` is exactly 0.5 and it has no opinion about how long to
    think. It owns a private optimiser, receives detached rows, and `step`
    detaches again, so its loss can never reach the cognitive body.
    """

    n_classes = 2

    def __init__(self, dim: int, hidden: int, *,
                 lr: float = DEFAULT_LR, weight_decay: float = 0.0) -> None:
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (dim, hidden)):
            raise ValueError("dim and hidden must be positive integers")
        if lr <= 0:
            raise ValueError("tick policy learning rate must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.steps = 0
        self.body = nn.Linear(self.input_width, self.hidden)
        self.act = nn.Tanh()
        self.head = nn.Linear(self.hidden, self.n_classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.optimizer = DMLFriendlyAdamW(
            self.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    @property
    def input_width(self) -> int:
        """`state` + `history_mean` + `last_progress` + `ticks_done`."""
        return 2 * self.dim + 2

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.head(self.act(self.body(rows)))

    @torch.no_grad()
    def predict(self, rows: torch.Tensor) -> torch.Tensor:
        """Class per decision row: 1 continue, 0 stop."""
        if not torch.is_tensor(rows) or rows.ndim != 2 or rows.shape[1] != self.input_width:
            raise ValueError(f"expected a [n_decisions, {self.input_width}] decision batch")
        return self(rows.to(dtype=self.body.weight.dtype)).argmax(-1)

    @torch.no_grad()
    def continue_probability(self, rows: torch.Tensor) -> torch.Tensor:
        """P(take another tick) per decision row, in [0, 1]."""
        if not torch.is_tensor(rows) or rows.ndim != 2 or rows.shape[1] != self.input_width:
            raise ValueError(f"expected a [n_decisions, {self.input_width}] decision batch")
        return torch.softmax(self(rows.to(dtype=self.body.weight.dtype)), -1)[:, 1]

    def step(self, rows: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
        """Train ONLY this policy on detached decision rows.

        `rows` is `[n_decisions, input_width]` and `labels` holds one int per
        row: 1 when the tick that was actually taken improved the prediction, 0
        when it did not, with no `NO_LABEL` rows (drop them first). Accuracy is
        read BEFORE the update, so it reports what the policy believed at the
        moment the realised outcomes were produced.
        """
        if not torch.is_tensor(rows) or rows.ndim != 2:
            raise ValueError("decision rows must be a [n_decisions, width] tensor")
        if rows.shape[1] != self.input_width:
            raise ValueError(
                f"decision row width {rows.shape[1]} does not match the "
                f"{len(TICK_POLICY_INPUTS)} declared inputs ({self.input_width})")
        if not torch.is_tensor(labels) or labels.ndim != 1 or labels.shape[0] != rows.shape[0]:
            raise ValueError("one realised-outcome label per decision row is required")
        target = labels.detach().to(device=rows.device, dtype=torch.long)
        if target.numel() == 0:
            return {"loss": 0.0, "correct": 0, "n": 0}
        if int(target.amin()) < 0 or int(target.amax()) >= self.n_classes:
            raise ValueError(
                f"labels must be 0 or 1; drop {NO_LABEL} rows from per_tick_improved "
                "before training")
        data = rows.detach().to(dtype=self.body.weight.dtype)
        logits = self(data)
        loss = torch.nn.functional.cross_entropy(logits, target)
        correct = int((logits.detach().argmax(-1) == target).sum())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.steps += 1
        return {"loss": float(loss.detach()), "correct": correct, "n": int(target.numel())}

    def snapshot(self) -> dict[str, Any]:
        """A plain dict for the checkpoint's `extra`, with the sizes to rebuild it."""
        return {
            "schema": TICK_POLICY_SCHEMA,
            "dim": self.dim,
            "hidden": self.hidden,
            "inputs": list(TICK_POLICY_INPUTS),
            "steps": int(self.steps),
            "state": _plain(self.state_dict()),
            "optimizer": _plain(self.optimizer.state_dict()),
        }


def restore_tick_policy(snapshot: Optional[dict[str, Any]], *,
                        device=None) -> Optional[TickPolicy]:
    """Rebuild a tick policy from an `extra` snapshot; a missing snapshot is a no-op.

    Mirrors `restore`, including the deep copy: `Optimizer.load_state_dict` keeps
    references to the caller's tensors, so loading straight out of the snapshot
    would let this policy's Adam moments mutate the checkpoint `extra` in place.
    A snapshot whose declared inputs are not the ones this build reads is
    rejected rather than reinterpreted, because the input order IS the contract.
    """
    if snapshot is None:
        return None
    if not isinstance(snapshot, dict):
        raise ValueError("tick policy snapshot must be a plain dict")
    if snapshot.get("schema") != TICK_POLICY_SCHEMA:
        raise ValueError(f"unsupported tick policy snapshot schema: {snapshot.get('schema')!r}")
    missing = [key for key in ("dim", "hidden", "inputs", "state", "optimizer")
               if key not in snapshot]
    if missing:
        raise ValueError(f"tick policy snapshot is incomplete: {', '.join(missing)}")
    if tuple(snapshot["inputs"]) != TICK_POLICY_INPUTS:
        raise ValueError(
            f"tick policy reads {TICK_POLICY_INPUTS}; snapshot declares {tuple(snapshot['inputs'])}")
    payload = _plain(snapshot)
    policy = TickPolicy(int(payload["dim"]), int(payload["hidden"]))
    try:
        policy.load_state_dict(payload["state"], strict=True)
        policy.optimizer.load_state_dict(payload["optimizer"])
    except (RuntimeError, KeyError, ValueError, TypeError) as error:
        raise ValueError(f"tick policy snapshot does not match its declared shape: {error}") from error
    policy.steps = int(payload.get("steps", 0))
    if device is not None:
        policy.to(device)
        move_optimizer_state_to_param_device(policy.optimizer)
    return policy


def tick_policy_accuracy(predicted: Any, realised: Any, *,
                         ignore_index: int = NO_LABEL) -> dict[str, Any]:
    """Decision quality for a continue/stop policy, always beside its trivial baselines.

    `realised` is the outcome: 1 where the tick that was actually taken improved
    the prediction, 0 where it did not, `ignore_index` where the comparison could
    not be made. `predicted` is the policy's class, 1 = continue and 0 = stop;
    pass None, or `ignore_index` per row, for decisions that were measured with
    no policy to predict them.

    Two denominators, deliberately. `decisions` and `improvement_base_rate`
    count every decided row, because the base rate is a property of the model
    and exists whether or not anybody predicted it. `scored` and `accuracy`
    count only rows where a prediction exists, so a policy is never graded on
    decisions it was not shown.

    Every rate is stated against the rate the same measurement gives for free.
    Because the outcome is "this tick helped", a policy that ALWAYS stops is
    right exactly as often as no tick improves -- so on a 7% improvement base
    rate it scores 0.93 having learned nothing whatsoever, and on a 50% one it
    scores 0.50. That is why `always_stop_accuracy` and `always_continue_accuracy`
    are computed and emitted in the same record as `accuracy`, and why
    `lift_over_always_stop` is the number to read: accuracy minus the best
    constant policy. A policy with no positive lift is not a policy.
    """
    realised_values = torch.as_tensor(realised).detach().reshape(-1).to(torch.long)
    total_rows = int(realised_values.numel())
    predicted_values = None
    if predicted is not None:
        predicted_values = torch.as_tensor(predicted).detach().reshape(-1).to(torch.long)
        if predicted_values.shape != realised_values.shape:
            raise ValueError("predicted decisions and realised outcomes must have the same length")
    decided = realised_values != ignore_index
    realised_values = realised_values[decided]
    total = int(realised_values.numel())
    if total and (int(realised_values.amin()) < 0 or int(realised_values.amax()) >= 2):
        raise ValueError(f"realised outcomes must be 0/1 or equal {NO_LABEL}")
    scored_mask = decided & (predicted_values != ignore_index) \
        if predicted_values is not None else decided
    scored_realised = realised_values[scored_mask[decided]]
    scored = int(scored_realised.numel())
    if predicted_values is not None and scored:
        if int(predicted_values[scored_mask].amin()) < 0 \
                or int(predicted_values[scored_mask].amax()) >= 2:
            raise ValueError("predicted decisions must be 0 (stop) or 1 (continue)")
    improved = int((realised_values == 1).sum()) if total else 0
    base_rate = (improved / total) if total else None
    always_stop = (1.0 - base_rate) if base_rate is not None else None
    accuracy = lift = None
    continue_precision = stop_precision = None
    continue_decisions = stop_decisions = 0
    continue_improved = stop_without_improvement = 0
    if predicted_values is not None and scored:
        choices = predicted_values[scored_mask]
        went_on = choices == 1
        stopped = ~went_on
        continue_decisions = int(went_on.sum())
        stop_decisions = int(stopped.sum())
        continue_improved = int((scored_realised[went_on] == 1).sum())
        stop_without_improvement = int((scored_realised[stopped] == 0).sum())
        accuracy = int((choices == scored_realised).sum()) / scored
        lift = (accuracy - always_stop) if always_stop is not None else None
        continue_precision = (continue_improved / continue_decisions) if continue_decisions else None
        stop_precision = (stop_without_improvement / stop_decisions) if stop_decisions else None
    return {
        "fitted": accuracy is not None,
        "decisions": total,
        "scored": scored,
        "ignored": total_rows - total,
        "unpredicted": total - scored,
        "realised_improved": improved,
        "improvement_base_rate": base_rate,
        "always_stop_accuracy": always_stop,
        "always_continue_accuracy": base_rate,
        "accuracy": accuracy,
        "lift_over_always_stop": lift,
        "continue_decisions": continue_decisions,
        "continue_improved": continue_improved,
        "continue_precision": continue_precision,
        "stop_decisions": stop_decisions,
        "stop_without_improvement": stop_without_improvement,
        "stop_precision": stop_precision,
    }


__all__ = [
    "SCHEMA", "TICK_POLICY_SCHEMA", "DEFAULT_TICKS", "NO_LABEL",
    "TICK_POLICY_INPUTS", "PLAN_MODE_DECISION_UNIT", "PLAN_MODE_QUESTION",
    "plan_mode_means", "DepthLabel", "DEPTH_LABELS",
    "per_depth_ce_matrix", "depth_labels", "depth_label", "DepthClassifier",
    "restore", "depth_accuracy", "per_tick_gains", "per_tick_improved",
    "budget_value_counts", "accumulate_budget_value", "budget_value_report",
    "TickPolicy", "restore_tick_policy", "tick_policy_accuracy",
]
