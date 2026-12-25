"""Finite conditional learning with Core-replaceable VM organization.

The learner is data in the Core's memory: a finite set of context views (single
features and feature pairs), a bounded population of small VM programs, and an
explicit unknown/global hypothesis.  All three use the same categorical
predictive distribution for experience updates and for future-value proof.
No language/image/audio-specific algorithm exists here; only features supplied
by the organ and generic arithmetic on symbols. The statistical learner is the
birth organization; an installed Core program owns its learning computation
and private finite VM memory in this same persisted model container.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import random
from contextvars import ContextVar

from .machine import execute, in_proof_context, number
from .schema import canonical_bytes


MODEL_KIND = "experience-model/1"
BYTE_ALPHABET = 256
REWRITE_CAPACITY_LIMITS = {
    "max_views": (1, 8192), "max_programs": (1, 8192),
    "max_keys": (1, 8192), "max_stream": (1, 8192),
    "buffer_size": (1, 8192), "refresh": (1, 8192),
}
OPS = {"+": "add", "-": "sub", "*": "mul", "%": "mod",
       "^": "xor", "&": "and", "|": "or"}
# The experience model lives in Core memory and must stay restorable:
# canonical bytes of the whole memory stay within
# memory_capacity * 128 (see SeedCore.from_state_dict). The Core measures the
# remaining real capacity; this learner cannot expand that authorized bound.


def memory_bytes(state) -> int:
    """Canonical byte size of one experience-learner state."""
    byte_length = getattr(state, "byte_length", None)
    if byte_length is not None:
        return byte_length
    return len(canonical_bytes(state))


def _renormalize_all(state) -> None:
    """Renormalize every submodel after forgetting, keeping total mass 1."""
    for mode in sorted(state.get("modes", {})):
        item = state["modes"][mode]
        for signature in sorted(item.get("submodels", {})):
            _weights_normalize(item["submodels"][signature])


# Future-equivalence is checked exactly: two contexts merge only when their
# conditional target distributions are identical as rational proportions.
# An epsilon-tolerant merge would need a multi-step error bound that does not
# exist, so it is not used here.
MERGE_COMPARISONS = 200000


def _same_distribution(left, right) -> bool:
    """Exact equality of two count vectors as distributions (cross-multiplied)."""
    n_left, n_right = sum(left.values()), sum(right.values())
    if n_left <= 0 or n_right <= 0:
        return n_left == n_right
    for symbol in set(left) | set(right):
        if left.get(symbol, 0) * n_right != right.get(symbol, 0) * n_left:
            return False
    return True


# A seed detector threshold retained for callers inspecting context differences;
# it is neither immutable memory protection nor a numerical error bound.
FORGET_EPSILON = 0.01
# How many forgettable candidates the Core's memory rule may inspect per
# compaction. A bounded number keeps one VM call well inside its fuel budget.
MEMORY_DECISIONS = 16


def _plan_forgetting(candidates, needed, policy):
    """Unified forgetting plan with fail-closed decision protocol.

    Batches candidates (at most MEMORY_DECISIONS per batch), submits each batch
    to Core's memory rule if installed, collects explicit approvals, and ensures
    that decision failures block all deletion rather than defaulting to approval.

    Args:
        candidates: list of (value, id, ...metadata) tuples, already sorted.
                    entry[0] = value (float, lower = less informative = more forgettable)
                    entry[1] = opaque identity (any hashable; caller defines semantics)
                    entry[5] = deviation (float) — used as Core input
                    entry[6] = mass (int/float) — used as Core input
                    compact_state passes composite (mode, signature, name, raw_key) as id.
                    _observe passes the raw view key string as id.
        needed: int or None. Number of deletions required (None = as many as approved)
        policy: dict with optional "_memory" callable (batch -> list of bool or None)

    Returns:
        dict with:
            "approved": [id, ...] identities explicitly approved for deletion
            "vetoed": [id, ...] identities explicitly vetoed
            "status": "ok" | "no_rule" | "failed" | "insufficient"
            "error": str or None (details when status="failed")
    """
    approved, vetoed = [], []
    decide = policy.get("_memory") if isinstance(policy, dict) else None

    if decide is None:
        # No Core memory rule installed: use seed-layer admission criterion.
        # The seed may lose information under finite capacity. Its information
        # scores order the loss; they do not pretend that it is lossless.
        n = len(candidates) if needed is None else min(needed, len(candidates))
        return {
            "approved": [entry[1] for entry in candidates[:n]],
            "vetoed": [],
            "status": "no_rule",
            "error": None
        }

    # Core memory rule installed: batch review with fail-closed semantics.
    for batch_start in range(0, len(candidates), MEMORY_DECISIONS):
        batch = candidates[batch_start:batch_start + MEMORY_DECISIONS]
        # Prepare decision inputs: (mass, deviation, value) for each candidate
        inputs = [(entry[6] if len(entry) > 6 else 0,
                   entry[5] if len(entry) > 5 else 0.0,
                   entry[0]) for entry in batch]

        try:
            decisions = decide(inputs)
        except Exception as exc:
            # Core rule raised exception: decision failed, block all deletion
            return {
                "approved": [],
                "vetoed": [],
                "status": "failed",
                "error": f"Core memory rule raised: {type(exc).__name__}: {exc}"
            }

        if decisions is None:
            # Core returned None: decision failed, block all deletion
            return {
                "approved": [],
                "vetoed": [],
                "status": "failed",
                "error": "Core memory rule returned None"
            }

        if not isinstance(decisions, (list, tuple)):
            return {
                "approved": [],
                "vetoed": [],
                "status": "failed",
                "error": f"Core memory rule returned {type(decisions).__name__}, expected list"
            }

        if len(decisions) != len(batch):
            return {
                "approved": [],
                "vetoed": [],
                "status": "failed",
                "error": f"Core memory rule returned {len(decisions)} decisions for {len(batch)} candidates"
            }

        # Collect approvals and vetoes
        for entry, decision in zip(batch, decisions):
            key = entry[1]
            if decision is True:
                approved.append(key)
            elif decision is False:
                vetoed.append(key)
            else:
                # Non-boolean decision: fail
                return {
                    "approved": [],
                    "vetoed": [],
                    "status": "failed",
                    "error": f"Core memory rule returned non-boolean: {type(decision).__name__}"
                }

    # All batches reviewed successfully
    if needed is not None and len(approved) < needed:
        return {
            "approved": approved,
            "vetoed": vetoed,
            "status": "insufficient",
            "error": None
        }

    return {
        "approved": approved,
        "vetoed": vetoed,
        "status": "ok",
        "error": None
    }


def _resolve_key(view, key):
    """A merged context reads and writes the representative's statistics."""
    return view.get("aliases", {}).get(key, key)


def merge_equivalent(state, *, budget=MERGE_COMPARISONS) -> int:
    """Merge contexts whose conditional distributions are exactly equal.

    Equality is checked on integer counts, so the merge introduces no error
    at all: the merged contexts share one statistic whose distribution is the
    same weighted average, and later observations of either update it. A
    tolerance-based merge is not offered, because it would need a multi-step
    error bound that does not exist. Returns the number merged; deterministic
    in sorted key order.
    """
    merged, comparisons = 0, 0
    for mode in sorted(state.get("modes", {})):
        item = state["modes"][mode]
        for signature in sorted(item.get("submodels", {})):
            sub = item["submodels"][signature]
            for _, view in _view_items(sub):
                keys = sorted(view["keys"])
                if len(keys) < 2:
                    continue
                representatives = []
                for key in keys:
                    counts = view["keys"][key]
                    match = None
                    for rep_key, rep_counts in representatives:
                        comparisons += 1
                        if comparisons > budget:
                            break
                        if _same_distribution(counts, rep_counts):
                            match = (rep_key, rep_counts)
                            break
                    if comparisons > budget:
                        break
                    if match is None:
                        representatives.append((key, counts))
                        continue
                    rep_key, rep_counts = match
                    for symbol, value in counts.items():
                        rep_counts[symbol] = rep_counts.get(symbol, 0) + value
                    del view["keys"][key]
                    view.setdefault("aliases", {})[key] = rep_key
                    merged += 1
                if comparisons > budget:
                    break
            if comparisons > budget:
                break
        if comparisons > budget:
            break
    return merged


def _forget_view_key(state, sub, view, key) -> float:
    """Remove one view key and rebalance its mass honestly.

    The view loses weight in proportion to the forgotten share of its
    counts; the freed mass goes to the explicit unknown hypothesis and the
    submodel is renormalized. The removed context no longer supplies its old
    conditional evidence. Returning mass to unknown is explicit accounting,
    not a proof of Bayesian equivalence or monotone calibration/sharpness.
    """
    counts = view["keys"].pop(key, None)
    if counts is None:
        return 0.0
    forgotten = sum(counts.values())
    aliases = view.get("aliases", {})
    for alias in [alias for alias, representative in aliases.items()
                  if representative == key or alias == key]:
        del aliases[alias]
    total = max(1, int(view.get("total", 0)))
    freed = float(view.get("weight", 0.0)) * min(1.0, forgotten / total)
    view["weight"] = float(view.get("weight", 0.0)) - freed
    view["total"] = int(view.get("total", 0)) - forgotten
    sub["unknown"]["weight"] = float(sub["unknown"].get("weight", 0.0)) + freed
    state["forgetting"] = int(state.get("forgetting", 0)) + 1
    # Even an unchanged mean loses evidential count/precision. This is a
    # deletion count, never a claimed bound on future prediction error.
    state["lossy_forgetting"] = int(state.get("lossy_forgetting", 0)) + 1
    _weights_normalize(sub)
    return freed


def _forget_program(state, sub, program) -> float:
    """Remove one program hypothesis and return its mass to unknown."""
    freed = float(program["weight"])
    sub["programs"] = [item for item in sub["programs"] if item is not program]
    sub["unknown"]["weight"] = float(sub["unknown"].get("weight", 0.0)) + freed
    state["forgetting"] = int(state.get("forgetting", 0)) + 1
    if freed > 0:
        state["lossy_forgetting"] = int(state.get("lossy_forgetting", 0)) + 1
    _weights_normalize(sub)
    return freed


def _forget_stream(state, count) -> int:
    """Drop the oldest context entries. Context loss is counted, not modelled.

    Context is not a weighted hypothesis: dropping it changes which features
    are available (absent history reads as 0), so it is recorded separately
    from evidence forgetting.
    """
    count = min(int(count), max(0, len(state.get("stream", [])) - 1))
    if count <= 0:
        return 0
    del state["stream"][:count]
    state["context_dropped"] = int(state.get("context_dropped", 0)) + count
    return count


# Default memory-organization coefficients. With these values the eviction
# order is exactly the seed's original one (view keys by count, programs by
# weight), so a Core without a `memory` rule behaves as before. A Core that
# rewrites `rules["memory"]` changes the organization policy, not the
# forgetting accounting: what is forgotten is still settled by
# _forget_view_key/_forget_program.
DEFAULT_POLICY = {"singles": 1.0, "pairs": 1.0, "seed": 1.0,
                  "views": 0.0, "sharp": 1.0}
DEFAULT_RETRIEVAL = {"views": 0, "sharp": 1.0}


def _policy_value(policy, name) -> float:
    """One bounded coefficient; anything invalid falls back to the seed value."""
    default = DEFAULT_POLICY[name]
    if not isinstance(policy, dict):
        return default
    try:
        value = float(policy.get(name, default))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return max(-8.0, min(8.0, value))


def _form_value(policy, name) -> float:
    """Formation strength for one class of memory; <=0 means do not form it."""
    return max(0.0, _policy_value(policy, name))


def _retrieval_limit(retrieval):
    """How many matching views to consult. None means all, 0 means none."""
    value = retrieval.get("views", 0) if isinstance(retrieval, dict) else 0
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value):
        value = 0.0
    if value < 0:
        return 0
    if value == 0:
        return None
    return int(min(256, value))


def _retrieval_sharp(retrieval) -> float:
    value = retrieval.get("sharp", 1.0) if isinstance(retrieval, dict) else 1.0
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value):
        return 1.0
    return max(0.125, min(8.0, value))


def _view_aggregate(view) -> dict:
    """The view's overall target distribution across all its contexts."""
    totals = {}
    for counts in view["keys"].values():
        for symbol, value in counts.items():
            totals[symbol] = totals.get(symbol, 0) + value
    total = sum(totals.values())
    if total <= 0:
        return {}
    return {symbol: value / total for symbol, value in totals.items()}


def context_deviation(counts, aggregate) -> float:
    """How far one context's conditional distribution sits from the view's.

    The score ranks finite-memory loss and records whether a deletion loses a
    distinction. An informative statistic can still be forgotten; its former
    precision must then be relinquished rather than claimed as retained.
    """
    mass = sum(counts.values())
    if mass <= 0:
        return 0.0
    distribution = {symbol: value / mass for symbol, value in counts.items()}
    return max((abs(distribution.get(symbol, 0.0) - aggregate.get(symbol, 0.0))
                for symbol in set(distribution) | set(aggregate)), default=0.0)


def context_value(counts, aggregate, view_total) -> float:
    """Decision value of one context: mass times how much it predicts differently.

    A rare context close to the aggregate receives a low seed eviction score.
    This ranks finite-memory loss; it does not certify that the discarded
    distinction has no possible future value.
    """
    mass = sum(counts.values())
    if mass <= 0 or view_total <= 0:
        return 0.0
    distribution = {symbol: value / mass for symbol, value in counts.items()}
    deviation = max((abs(distribution.get(symbol, 0.0) - aggregate.get(symbol, 0.0))
                     for symbol in set(distribution) | set(aggregate)), default=0.0)
    return (mass / view_total) * deviation


def _merge_and_record(state) -> int:
    """Merge exact-equivalent contexts and record the count for audit."""
    merged = merge_equivalent(state)
    if merged:
        state["merge_threshold"] = 0.0
        state["merge_count"] = int(state.get("merge_count", 0)) + merged
    return merged


def compact_state(state, *, budget_bytes: int, policy=None) -> dict:
    """Fit finite storage, explicitly accounting for information that is lost.

    Exact-equivalent contexts merge first. Remaining statistics are ordered by
    information value, program mass, then old replay/context records. A Core
    memory rule reviews every candidate before deletion, so neither failures
    nor explicit vetoes can be bypassed through another eviction path. The
    installed learning program and its private memory are never host-evicted:
    their organization belongs to that program. Immutable alphabet/counter/code
    residue can still make an actual budget impossible and is reported as such.
    """
    budget_bytes = max(1, int(budget_bytes))
    evicted = {"view_keys": 0, "programs": 0, "stream": 0, "met": False,
               "forgotten_mass": 0.0, "merged_keys": 0, "refused": 0,
               "buffer": 0, "lossy_keys": 0, "feature_names": 0}
    current = memory_bytes(state)
    if current <= budget_bytes:
        evicted["met"] = True
        return evicted
    # Theory eq. 9 first: pasts that predict the same future are merged, not
    # forgotten. Only what remains distinct competes for eviction below.
    evicted["merged_keys"] = _merge_and_record(state)
    current = memory_bytes(state)
    if current <= budget_bytes:
        evicted["met"] = True
        return evicted
    pool, locations = [], {}
    for mode in sorted(state.get("modes", {})):
        item = state["modes"][mode]
        for signature in sorted(item.get("submodels", {})):
            sub = item["submodels"][signature]
            for name, view in _view_items(sub):
                if not view["keys"]:
                    continue
                aggregate = _view_aggregate(view)
                view_total = sum(sum(item.values()) for item in view["keys"].values())
                for key, counts in view["keys"].items():
                    deviation = context_deviation(counts, aggregate)
                    identity = ("key", mode, signature, name, key)
                    pool.append((context_value(counts, aggregate, view_total),
                                 identity,
                                 mode, signature, name, deviation,
                                 sum(counts.values())))
                    locations[identity] = (sub, view, key, deviation)
            for index, program in enumerate(sub["programs"]):
                identity = ("program", mode, signature, "", index)
                pool.append((float(program["weight"]), identity, None, None, None,
                             1.0, 1))
                locations[identity] = (sub, program)
            for index, record in enumerate(sub.get("buffer", [])):
                identity = ("buffer", mode, signature, "", index)
                pool.append((float(index), identity, None, None, None, 1.0, 1))
                locations[identity] = (sub, record)
    for index, record in enumerate(state.get("stream", [])[:-1]):
        identity = ("stream", "", "", "", index)
        pool.append((float(index), identity, None, None, None, 1.0, 1))
        locations[identity] = record
    for mode in sorted(state.get("program_feature_names", {})):
        identity = ("feature_names", mode, "", "", "")
        pool.append((0.0, identity, None, None, None, 1.0, 1))
        locations[identity] = mode
    order = {"key": 0, "program": 1, "buffer": 2, "stream": 3,
             "feature_names": 4}
    pool.sort(key=lambda entry: (order[entry[1][0]], entry[0], entry[1]))
    plan = _plan_forgetting(pool, needed=None, policy=policy)
    if plan["status"] == "failed":
        evicted["refused"] += len(pool)
        return evicted
    evicted["refused"] = len(plan["vetoed"])
    for index, identity in enumerate(plan["approved"], 1):
        kind = identity[0]
        location = locations[identity]
        if kind == "key":
            sub, view, raw_key, deviation = location
            freed = _forget_view_key(state, sub, view, raw_key)
            evicted["view_keys"] += 1
            evicted["forgotten_mass"] += freed
            evicted["lossy_keys"] += 1
        elif kind == "program":
            sub, program = location
            evicted["forgotten_mass"] += _forget_program(state, sub, program)
            evicted["programs"] += 1
        elif kind == "buffer":
            sub, record = location
            sub["buffer"] = [item for item in sub["buffer"] if item is not record]
            state["context_dropped"] = int(state.get("context_dropped", 0)) + 1
            evicted["buffer"] += 1
        elif kind == "stream":
            state["stream"] = [item for item in state["stream"] if item is not location]
            state["context_dropped"] = int(state.get("context_dropped", 0)) + 1
            evicted["stream"] += 1
        elif kind == "feature_names":
            del state["program_feature_names"][location]
            if not state["program_feature_names"]:
                del state["program_feature_names"]
            state["context_dropped"] = int(state.get("context_dropped", 0)) + 1
            evicted["feature_names"] += 1
        if index % 16 == 0 and memory_bytes(state) <= budget_bytes:
            break
    evicted["met"] = memory_bytes(state) <= budget_bytes
    if not evicted["met"] and not evicted["refused"]:
        evicted["refused"] = 1  # The remaining structural residue cannot fit.
    return evicted


def new_state(*, max_order=4, max_views=40, max_programs=32, max_keys=2048,
              max_stream=512, buffer_size=32, refresh=64,
              alpha="1/2", epsilon="1/100"):
    return {"kind": MODEL_KIND, "max_order": int(max_order), "max_views": int(max_views),
            "max_programs": int(max_programs), "max_keys": int(max_keys),
            "max_stream": int(max_stream), "buffer_size": int(buffer_size),
            "refresh": int(refresh), "alpha": float(number(alpha)),
            "epsilon": float(number(epsilon)), "modes": {}, "stream": [],
            "pos": 0, "updates": 0, "seed": 0, "forgetting": 0,
            "context_dropped": 0, "budget_share": "1",
            "retrieval": dict(DEFAULT_RETRIEVAL),
            "merge_threshold": 0.0, "merge_count": 0,
            "recent_bits": []}


def _mode(state, mode):
    if mode not in state["modes"]:
        raise ValueError("mode has not been observed")
    return state["modes"][mode]


def _ensure_mode(state, mode, *, scores=False):
    if mode not in state["modes"]:
        state["modes"][mode] = {
            "kind": "scores" if scores else "bytes",
            "alphabet": [] if scores else None,
            "alphabet_values": [] if scores else None,
            "size": 0 if scores else BYTE_ALPHABET,
            "submodels": {},
        }
    return state["modes"][mode]


def _numeric_mode(mode):
    return mode in ("evaluation", "action.channel")


def _signature(features):
    return "|".join(sorted(features))


def _submodel(state, mode, features):
    item = _ensure_mode(state, mode, scores=_numeric_mode(mode))
    signature = _signature(features)
    sub = item["submodels"].get(signature)
    if sub is None:
        # Scale is not semantic: _predict_sub divides by the total mass. A
        # fresh submodel therefore only needs its unknown hypothesis; the
        # first successful update normalizes it together with views/programs.
        sub = {"unknown": {"counts": {}, "total": 0, "weight": 0.25},
               "views": {}, "programs": [], "buffer": [],
               "feature_names": list(features.keys()), "updates": 0, "seed": 0}
        item["submodels"][signature] = sub
    return item, sub


def _score_index(mode, value):
    text = str(number(value))
    alphabet = mode["alphabet"]
    if text not in alphabet:
        if len(alphabet) >= 256:
            raise ValueError("score alphabet exceeds its finite capacity")
        alphabet.append(text)
        mode["alphabet_values"].append(float(number(value)))
        mode["size"] = len(alphabet)
    return alphabet.index(text)


def _target_index(state, mode, value):
    item = _ensure_mode(state, mode, scores=_numeric_mode(mode))
    if item["kind"] == "scores":
        return _score_index(item, value)
    value = int(number(value))
    if not 0 <= value < BYTE_ALPHABET:
        value %= BYTE_ALPHABET
    return value


def _view_items(sub):
    return sorted(sub["views"].items())


def _weights_normalize(sub):
    total = float(sub["unknown"]["weight"])
    for _, view in _view_items(sub):
        total += float(view["weight"])
    for program in sub["programs"]:
        total += float(program["weight"])
    if total <= 0:
        # No hypothesis has mass left (everything was forgotten). Fall back to
        # the explicit unknown hypothesis instead of keeping a dead model.
        sub["unknown"]["weight"] = 1.0
        for _, view in _view_items(sub):
            view["weight"] = 0.0
        for program in sub["programs"]:
            program["weight"] = 0.0
        return
    sub["unknown"]["weight"] = float(sub["unknown"]["weight"]) / total
    for _, view in _view_items(sub):
        view["weight"] = float(view["weight"]) / total
    for program in sub["programs"]:
        program["weight"] = float(program["weight"]) / total


def _view_key(view, features):
    return "|".join(str(int(features.get(name, 0))) for name in view["features"])


def _p_unknown(sub, size):
    if size <= 0:
        return []
    total = int(sub["unknown"]["total"])
    denom = float(total + size)
    counts = sub["unknown"]["counts"]
    return [(int(counts.get(str(index), 0)) + 1) / denom for index in range(size)]


def _p_view(state, sub, view, features, p_unknown):
    key = _resolve_key(view, _view_key(view, features))
    counts = view["keys"].get(key, {})
    n = sum(counts.values())
    alpha = float(state["alpha"])
    denom = float(n) + alpha
    return [(int(counts.get(str(index), 0)) + alpha * p_unknown[index]) / denom
            for index in range(len(p_unknown))]


# Exact memo of the pure program prediction, scoped to one observation update
# outside proofs (predict and update evaluate the same programs on the same
# features). Proof runs keep machine.proof_memo's own accounting.
_observation_predictions = ContextVar("experience_observation_predictions", default=None)


def _program_pred(program, features, size, alphabet_values=None):
    from .machine import proof_memo
    memo = _observation_predictions.get()
    if memo is None or in_proof_context():
        return proof_memo(
            "experience-program-prediction",
            [program["code"], features, size, alphabet_values],
            lambda: _program_pred_uncached(program, features, size, alphabet_values))
    key = canonical_bytes([program["code"], features, size, alphabet_values])
    if key not in memo:
        memo[key] = _program_pred_uncached(program, features, size, alphabet_values)
    return memo[key]


def _program_pred_uncached(program, features, size, alphabet_values=None):
    inputs = {f"feat.{name}": str(int(value)) for name, value in features.items()}
    result = execute(program["code"], inputs, fuel=128, capacity=64)
    if result.status != "Done" or "value" not in result.outputs:
        return None
    try:
        raw = number(result.outputs["value"])
        if alphabet_values:
            return min(range(len(alphabet_values)),
                       key=lambda index: abs(number(alphabet_values[index]) - raw))
        return int(raw) % size if size else None
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def _predict_sub(state, sub, size, alphabet_values, features):
    if size <= 0:
        return []
    p_unknown = _p_unknown(sub, size)
    epsilon = float(state["epsilon"])
    total = float(sub["unknown"]["weight"])
    out = [float(sub["unknown"]["weight"]) * value for value in p_unknown]
    # Retrieval policy: which matching views are consulted and how their
    # posterior weights are tempered. It never edits stored evidence; the
    # defaults (all views, sharp=1) reproduce the seed exactly.
    retrieval = state.get("retrieval") if isinstance(state, dict) else None
    limit = _retrieval_limit(retrieval)
    sharp = _retrieval_sharp(retrieval)
    views = _view_items(sub)
    if limit is not None and limit < len(views):
        views = sorted(views, key=lambda pair: (-float(pair[1]["weight"]), pair[0]))[:limit]
    for _, view in views:
        weight = float(view["weight"])
        if sharp != 1.0:
            weight = weight ** sharp if weight > 0 else 0.0
        total += weight
        distribution = _p_view(state, sub, view, features, p_unknown)
        for index, value in enumerate(distribution):
            out[index] += weight * value
    for program in sub["programs"]:
        weight = float(program["weight"])
        total += weight
        pred = _program_pred(program, features, size, alphabet_values)
        for index, value in enumerate(p_unknown):
            out[index] += weight * epsilon * value
        if pred is not None:
            out[pred] += weight * (1 - epsilon)
    if total <= 0:
        return []
    return [value / total for value in out]


class ExperienceProgramError(ValueError):
    """An installed program failed; it is never replaced by a hidden learner."""


def program_inputs(state, mode, features, *, target=-1, phase=0, policy=None) -> dict:
    """Build the actual VM inputs for an existing experience mode, read-only."""
    item = _mode(state, mode)
    inputs = dict(state.get("program_inputs", {}))
    if isinstance(policy, dict):
        inputs.update(policy.get("_inputs", {}))
    inputs.update({"phase": phase, "target": target, "size": item["size"],
                   "mode": int(hashlib.sha256(str(mode).encode("utf-8")).hexdigest()[:8], 16),
                   f"mode.{mode}": 1})
    inputs.update({f"feat.{name}": str(number(value)) for name, value in features.items()})
    inputs.update({f"alphabet.{index}": value
                   for index, value in enumerate(item.get("alphabet") or [])})
    inputs["target.value"] = (item["alphabet"][target]
                              if target >= 0 and item["kind"] == "scores" else target)
    return inputs


def observed_program_input_names(state) -> list[str]:
    """Describe inputs from real observations and persisted legacy submodels."""
    names = set()
    observed = state.get("program_feature_names", {})
    for mode, item in sorted(state.get("modes", {}).items()):
        features = set(observed.get(mode, []))
        if mode not in observed:
            for sub in item.get("submodels", {}).values():
                features.update(sub.get("feature_names", []))
        names.update(program_inputs(state, mode, dict.fromkeys(features, 0)))
    return sorted(names)


def _run_experience_program(state, mode, features, *, target=-1, phase=0,
                            policy=None, refs=None):
    """Execute the Core-owned learner with its persisted, authorized VM limits.

    Inputs are numeric mode/phase/target/size, ``mode.<name>``, ``feat.<name>``,
    and ``alphabet.<index>``. Outputs ``p.<index>`` (or dynamic numeric keys)
    are nonnegative masses; absent mass means unknown/uniform. Observation
    calls may only write memory and need not also emit a distribution.
    """
    item = _mode(state, mode)
    inputs = program_inputs(state, mode, features, target=target, phase=phase,
                            policy=policy)
    result = execute(state["program"], inputs,
                     memory=state.get("program_memory", {}),
                     fuel=int(state["program_fuel"]),
                     capacity=int(state["program_capacity"]),
                     refs=refs)
    if result.status != "Done":
        raise ExperienceProgramError(f"experience program returned {result.status}")
    for name, value in result.outputs.items():
        key = name[2:] if name.startswith("p.") else name
        if name.startswith("p.") or key.isdecimal():
            if not key.isdecimal() or not 0 <= int(key) < item["size"]:
                raise ExperienceProgramError("experience probability index outside alphabet")
            if number(value) < 0:
                raise ExperienceProgramError("experience program emitted negative probability mass")
    masses = []
    for index in range(item["size"]):
        mass = number(result.outputs.get(f"p.{index}",
                                        result.outputs.get(str(index), "0")))
        if mass < 0:
            raise ExperienceProgramError("experience program emitted negative probability mass")
        masses.append(mass)
    total = sum(masses)
    distribution = ([float(value / total) for value in masses] if total > 0
                    else [1.0 / len(masses)] * len(masses) if masses else [])
    if phase:
        state["program_memory"] = dict(result.state["memory"])
    return distribution


def predict(state, mode, features):
    """Categorical predictive distribution over target indices (floats)."""
    item = _ensure_mode(state, mode, scores=_numeric_mode(mode))
    if state.get("program") is not None:
        return _run_experience_program(state, mode, features)
    _, sub = _submodel(state, mode, features)
    return _predict_sub(state, sub, item["size"], item.get("alphabet_values"), features)


def _add_view(state, sub, feature_names, policy=None):
    existing = {tuple(view["features"]) for _, view in _view_items(sub)}
    group_total = sum(float(view["weight"]) for _, view in _view_items(sub))
    feature_names = sorted(feature_names)

    def add(names, strength):
        key = tuple(names)
        if key in existing or len(sub["views"]) >= state["max_views"]:
            return False
        count = len(sub["views"])
        for _, view in _view_items(sub):
            view["weight"] = float(view["weight"]) * count / (count + 1)
        base = (group_total / (count + 1)) if group_total else 0.5 / (count + 1)
        sub["views"][":".join(names)] = {
            "features": list(names), "weight": base * min(8.0, strength),
            "keys": {}, "total": 0}
        existing.add(key)
        return True

    singles = _form_value(policy, "singles")
    pairs = _form_value(policy, "pairs")
    if singles > 0:
        for name in feature_names:
            add([name], singles)
    if pairs > 0:
        # Per-pair decision: the Core's memory rule may accept or reject each
        # pair and scale its formation weight. Without a rule every pair is
        # formed, exactly as before.
        decide = policy.get("_pair") if isinstance(policy, dict) else None
        for left, right in itertools.combinations(feature_names, 2):
            keep, strength = True, pairs
            if decide is not None:
                decision = decide(left, right, sub["views"].get(left),
                                  sub["views"].get(right))
                if decision is not None:
                    keep, strength = decision
            if keep:
                add([left, right], strength)
    _weights_normalize(sub)


def _compile(expr, alphabet_size):
    """Compile a finite expression tree into one VM program."""
    code = []
    next_reg = [10]

    def reg():
        next_reg[0] += 1
        return next_reg[0]

    def emit(node):
        if node[0] == "in":
            r = reg()
            code.append(["input", r, f"feat.{node[1]}"])
            return r
        if node[0] == "const":
            r = reg()
            code.append(["const", r, int(node[1]) % max(1, alphabet_size)])
            return r
        if node[0] == "op":
            left, right = emit(node[2]), emit(node[3])
            r = reg()
            code.append([OPS[node[1]], r, left, right])
            return r
        if node[0] == "if":
            cond = node[1]
            if cond[0] != "lt":
                raise ValueError("conditional needs a less-than test")
            left, right = emit(cond[1]), emit(cond[2])
            c = reg()
            code.append(["lt", c, left, right])
            then_reg, else_reg = emit(node[2]), emit(node[3])
            one = reg()
            code.append(["const", one, 1])
            not_c = reg()
            code.append(["sub", not_c, one, c])
            t = reg()
            code.append(["mul", t, then_reg, c])
            e = reg()
            code.append(["mul", e, else_reg, not_c])
            result = reg()
            code.append(["add", result, t, e])
            return result
        raise ValueError("unknown expression")
    out = emit(expr)
    code += [["emit", "value", out], ["halt"]]
    return code


def _complexity(expr):
    if expr[0] in ("in", "const"):
        return 1
    if expr[0] == "op":
        return 1 + _complexity(expr[2]) + _complexity(expr[3])
    return 1 + _complexity(expr[1][1]) + _complexity(expr[1][2]) + \
        _complexity(expr[2]) + _complexity(expr[3])


def _product_expr(names):
    names = sorted(names)
    sign_names = [name for name in names if name.endswith(".s")] or list(names)
    if not sign_names:
        return None
    product = ["in", sign_names[0]]
    for name in sign_names[1:]:
        product = ["op", "*", product, ["in", name]]
    return product


def _seed_programs(state, sub, feature_names, size, policy=None):
    seed = _form_value(policy, "seed")
    if seed <= 0:
        return
    limit = max(1, min(state["max_programs"],
                       int(state["max_programs"] * min(1.0, seed))))
    names = sorted(feature_names)
    targets = sorted({int(entry["target"]) for entry in sub["buffer"]})
    constants = sorted(set(range(min(8, max(1, size)))) | set(targets))[:16]
    exprs = [["in", name] for name in names[:16]]
    exprs += [["const", value] for value in constants]
    pairs = list(itertools.combinations(names[:10], 2))
    for left, right in pairs:
        for op in ("+", "-", "*", "%", "^", "&", "|"):
            exprs.append(["op", op, ["in", left], ["in", right]])
    for left, right in pairs[:8]:
        exprs.append(["if", ["lt", ["in", left], ["in", right]],
                      ["in", left], ["in", right]])
    product = _product_expr(names)
    if product is not None:
        exprs.append(product)
    exprs.sort(key=lambda expr: (_complexity(expr), str(expr)))
    exprs = exprs[:limit]
    if product is not None and not any(expr == product for expr in exprs):
        exprs[-1] = product
    programs, masses = [], []
    for expr in exprs:
        try:
            code = _compile(expr, max(1, size))
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        programs.append({"expr": copy.deepcopy(expr), "code": code,
                         "weight": 0.0, "complexity": _complexity(expr)})
        masses.append(1.0 / (2 ** _complexity(expr)))
    total = sum(masses)
    group = 0.25
    for program, mass in zip(programs, masses):
        program["weight"] = group * mass / total if total else 0.0
    sub["programs"] = programs
    _weights_normalize(sub)


def _add_program(state, sub, expr, size, group_mass=None):
    try:
        code = _compile(expr, max(1, size))
    except (ValueError, KeyError, IndexError, TypeError):
        return False
    count = len(sub["programs"])
    if count >= state["max_programs"]:
        return False
    total = sum(float(program["weight"]) for program in sub["programs"])
    shared = (total if group_mass is None else group_mass) / (count + 1)
    if total and group_mass is None:
        for program in sub["programs"]:
            program["weight"] = float(program["weight"]) * count / (count + 1)
    sub["programs"].append({"expr": copy.deepcopy(expr), "code": code,
                            "weight": shared, "complexity": _complexity(expr)})
    _weights_normalize(sub)
    return True


def _mutate(expr, feature_names, constants, rng, depth=0):
    if depth > 2:
        return copy.deepcopy(expr)
    choices = [["in", name] for name in feature_names] + [["const", value] for value in constants]
    if expr[0] in ("in", "const"):
        return copy.deepcopy(rng.choice(choices))
    if rng.random() < 0.35:
        return copy.deepcopy(rng.choice(choices))
    if expr[0] == "op":
        left = _mutate(expr[2], feature_names, constants, rng, depth + 1)
        right = _mutate(expr[3], feature_names, constants, rng, depth + 1)
        op = rng.choice(list(OPS))
        return ["op", op, left, right]
    if expr[0] == "if":
        cond = ["lt", _mutate(expr[1][1], feature_names, constants, rng, depth + 1),
                _mutate(expr[1][2], feature_names, constants, rng, depth + 1)]
        return ["if", cond, _mutate(expr[2], feature_names, constants, rng, depth + 1),
                _mutate(expr[3], feature_names, constants, rng, depth + 1)]
    return copy.deepcopy(expr)


def _refresh_programs(state, sub, feature_names, size, alphabet_values, policy=None):
    seed = _form_value(policy, "seed")
    if seed <= 0 or not sub["programs"] or not sub["buffer"]:
        return
    epsilon = float(state["epsilon"])
    p_unknown = _p_unknown(sub, size)
    scored = []
    for program in sub["programs"]:
        score = 0.0
        for entry in sub["buffer"]:
            pred = _program_pred(program, entry["features"], size, alphabet_values)
            probability = float(epsilon * p_unknown[entry["target"]] if pred is None
                                else ((1 - epsilon) if pred == entry["target"] else 0)
                                + epsilon * float(p_unknown[entry["target"]]))
            score += __import__("math").log(max(probability, 1e-12))
        scored.append((score, program))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    # Programs are never deleted for scoring low: a low mass is not proof of
    # no future value, and the conservative policy must not have a side door.
    # They only serve as parents for variation; new ones are added while the
    # population has room and refused otherwise.
    keep = [program for _, program in scored[:max(1, state["max_programs"] // 2)]]
    rng = random.Random(sub["seed"])
    sub["seed"] = int(sub["seed"]) + 1
    constants = sorted({int(entry["target"]) for entry in sub["buffer"]})[:16]
    names = list(feature_names)
    if not names:
        return
    for _ in range(max(1, int((state["max_programs"] // 8) * min(1.0, seed)))):
        base = copy.deepcopy(rng.choice(keep)["expr"]) if keep else ["in", names[0]]
        if keep and rng.random() < 0.4:
            other = copy.deepcopy(rng.choice(keep)["expr"])
            expr = ["op", rng.choice(list(OPS)), base, other]
        else:
            expr = _mutate(base, names, constants, rng)
        _add_program(state, sub, expr, size)


def _observe(state, mode, target_index, features, policy=None):
    state.setdefault("program_feature_names", {})[mode] = sorted(features)
    if state.get("program") is not None:
        result = _run_experience_program(state, mode, features, target=target_index,
                                         phase=1, policy=policy)
        state["updates"] = int(state["updates"]) + 1
        return result
    item, sub = _submodel(state, mode, features)
    if item["kind"] == "scores" and target_index >= item["size"]:
        raise ValueError("target index outside score alphabet")
    feature_names = sorted(features.keys())
    new_features = [name for name in feature_names if name not in sub.get("feature_names", [])]
    _add_view(state, sub, feature_names, policy)
    seed_strength = _form_value(policy, "seed")
    if not sub["programs"] and seed_strength > 0:
        _seed_programs(state, sub, feature_names, item["size"], policy)
    elif new_features and seed_strength > 0:
        product = _product_expr(feature_names)
        if product is not None:
            _add_program(state, sub, product, item["size"])
    sub["feature_names"] = feature_names
    p_unknown = _p_unknown(sub, item["size"])
    epsilon = float(state["epsilon"])
    alphabet_values = item.get("alphabet_values")
    probabilities = [(sub["unknown"], p_unknown[target_index])]
    for _, view in _view_items(sub):
        probabilities.append((view, _p_view(state, sub, view, features, p_unknown)[target_index]))
    for program in sub["programs"]:
        pred = _program_pred(program, features, item["size"], alphabet_values)
        p = (epsilon * p_unknown[target_index] if pred is None
             else ((1 - epsilon) if pred == target_index else 0)
             + epsilon * p_unknown[target_index])
        probabilities.append((program, p))
    for holder, probability in probabilities:
        holder["weight"] = float(holder["weight"]) * probability
    _weights_normalize(sub)
    sub["unknown"]["counts"][str(target_index)] = \
        int(sub["unknown"]["counts"].get(str(target_index), 0)) + 1
    sub["unknown"]["total"] = int(sub["unknown"]["total"]) + 1
    for _, view in _view_items(sub):
        key = _resolve_key(view, _view_key(view, features))
        counts = view["keys"].setdefault(key, {})
        counts[str(target_index)] = int(counts.get(str(target_index), 0)) + 1
        view["total"] = int(view["total"]) + 1
    for _, view in _view_items(sub):
        if len(view["keys"]) > state["max_keys"]:
            aggregate = _view_aggregate(view)
            view_total = sum(sum(item.values()) for item in view["keys"].values())
            # Information value orders finite-memory loss; it is not an
            # immutable protection claim. A Core's explicit veto still holds.
            forgettable = [(context_value(counts, aggregate, view_total), key,
                           context_deviation(counts, aggregate), sum(counts.values()))
                           for key, counts in view["keys"].items()]
            forgettable.sort(key=lambda entry: (entry[0], entry[1]))
            excess = len(view["keys"]) - state["max_keys"]

            # Unified forgetting plan with fail-closed decision protocol.
            # forgettable entry: (value, key, deviation, mass)
            # _plan_forgetting expects (value, key, ...extra) where
            # entry[5]=deviation, entry[6]=mass for index compatibility.
            # Remap to match _plan_forgetting's index 5/6 convention:
            plan_candidates = [(entry[0], entry[1], None, None, None,
                                entry[2], entry[3]) for entry in forgettable]
            plan = _plan_forgetting(plan_candidates, excess, policy)

            if plan["status"] == "failed":
                raise MemoryError(
                    f"max_keys={state['max_keys']} exceeded: Core memory rule "
                    f"failed in view {view['features']}: {plan['error']}"
                )
            if plan["status"] == "insufficient":
                if len(forgettable) == 0:
                    raise MemoryError(
                        f"max_keys={state['max_keys']} exceeded: need to delete "
                        f"{excess} keys but no candidates are available for "
                        f"finite-memory deletion in view {view['features']}"
                    )
                else:
                    raise MemoryError(
                        f"max_keys={state['max_keys']} exceeded: need to delete "
                        f"{excess} keys but only {len(plan['approved'])} of "
                        f"{len(forgettable)} forgettable candidates were approved "
                        f"by Core memory rule in view {view['features']}"
                    )
            # status == "ok" or "no_rule": delete all approved keys
            for key in plan["approved"][:excess]:
                _forget_view_key(state, sub, view, key)
    sub["buffer"].append({"features": copy.deepcopy(features), "target": target_index})
    if len(sub["buffer"]) > state["buffer_size"]:
        dropped = len(sub["buffer"]) - state["buffer_size"]
        sub["buffer"] = sub["buffer"][-state["buffer_size"]:]
        state["context_dropped"] = int(state.get("context_dropped", 0)) + dropped
    sub["updates"] = int(sub["updates"]) + 1
    state["updates"] = int(state["updates"]) + 1
    if sub["updates"] % state["refresh"] == 0:
        _refresh_programs(state, sub, feature_names, item["size"], alphabet_values, policy)
    return probabilities


def _observe_one(state, mode, target, features, policy=None):
    """One update inside its caller's already-established atomic transaction."""
    token = _observation_predictions.set({}) if _observation_predictions.get() is None else None
    try:
        item = _ensure_mode(state, mode, scores=_numeric_mode(mode))
        index = _target_index(state, mode, target)
        distribution = predict(state, mode, features)
        probability = distribution[index] if index < len(distribution) else 1.0 / max(1, item["size"])
        _observe(state, mode, index, features, policy)
    finally:
        if token is not None:
            _observation_predictions.reset(token)
    observed_bits = _bits(probability)
    _record_bits(state, observed_bits)
    return {"target": index, "bits": observed_bits, "probability": probability,
            "distribution": distribution}


def observe(state, mode, target, features, *, policy=None):
    """Observe one target symbol/value; returns the pre-update bits and distribution.

    This is an atomic learning transaction: when any of the listed domain
    exceptions occurs after state mutation, the complete state is rolled back to
    its pre-observation snapshot. Partial updates to modes, alphabet, views,
    weights, counts, or buffer never persist after such exceptions.

    Caught exceptions (complete rollback):
    - MemoryError: max_keys exceeded with insufficient forgettable candidates
    - ValueError: invalid mode, target, or feature arguments
    - KeyError: missing key during internal processing
    - IndexError: index out of bounds during view or buffer operations
    - OverflowError: arithmetic overflow in weight or count computation
    - TypeError: type mismatch in internal processing

    Not caught (process-level signals): KeyboardInterrupt, SystemExit, Exception
    subclasses outside the domain list above.
    """
    import copy as _copy
    backup = _copy.deepcopy(state)
    try:
        return _observe_one(state, mode, target, features, policy)
    except (MemoryError, ValueError, KeyError, IndexError, OverflowError, TypeError):
        state.clear()
        state.update(backup)
        raise


def observe_bounded(state, mode, target, features, *, budget_bytes: int, policy=None):
    """Observe one symbol, then compact the learner under its memory budget.

    The budget is the Core's measured remaining checkpoint memory capacity.
    Compaction is deterministic (see compact_state); the returned
    summary reports what was evicted, if anything. If even full compaction
    cannot meet the budget (undeletable alphabet/counts residue), the
    observation is rolled back and MEMORY_BUDGET_EXCEEDED is reported, so
    the Runtime refuses the commit instead of jamming growth forever.

    This is an atomic learning transaction: the pre-observation backup is taken
    before any state mutation (_target_index may add new evaluation symbols),
    and all changes (observation, compaction, recent_bits) commit together or
    roll back together. A rolled-back observation never pollutes recent_bits.
    """
    import copy as _copy
    # Take backup BEFORE any mutation, including _target_index which may add
    # new evaluation symbols.
    backup = _copy.deepcopy(state)
    try:
        # Bits are recorded inside the transaction; compaction below can still
        # roll the whole observation back.
        entry = _observe_one(state, mode, target, features, policy)
        index, observed_bits = entry["target"], entry["bits"]
        probability, distribution = entry["probability"], entry["distribution"]
        evicted = compact_state(state, budget_bytes=budget_bytes, policy=policy)
        if not evicted["met"]:
            state.clear()
            state.update(backup)
            reason = "approved finite compaction cannot meet the learner budget"
            return {"target": index, "bits": observed_bits, "probability": probability,
                    "distribution": distribution, "status": "MEMORY_BUDGET_EXCEEDED",
                    "reason": reason, "evicted": evicted, "memory_bytes": memory_bytes(backup)}
        return {"target": index, "bits": observed_bits, "probability": probability,
                "distribution": distribution, "status": "OBSERVED",
                "evicted": evicted, "memory_bytes": memory_bytes(state)}
    except (ValueError, KeyError, IndexError, OverflowError, TypeError, MemoryError) as exc:
        state.clear()
        state.update(backup)
        # Exception path: report failure with the original (pre-mutation) memory size.
        return {"target": 0, "bits": None, "probability": 0.0,
                "distribution": [], "status": ("EXPERIENCE_PROGRAM_FAILED"
                    if isinstance(exc, ExperienceProgramError) else "MEMORY_BUDGET_EXCEEDED"),
                "reason": f"observe failed: {type(exc).__name__}: {exc}",
                "evicted": {"view_keys": 0, "programs": 0, "stream": 0,
                            "feature_names": 0, "met": False},
                "memory_bytes": memory_bytes(backup)}


def _bits(probability):
    import math
    # A zero-probability surprise has infinite log loss. JSON cannot persist
    # float infinity, so retain its exact meaning with an explicit string.
    return -math.log2(float(probability)) if probability > 0 else "inf"


def _record_bits(state, bits):
    if "recent_bits" in state:
        state["recent_bits"].append(bits)
        state["recent_bits"] = state["recent_bits"][-32:]


def raw_data_symbols(payload):
    """Raw data bytes only; channel dictionaries are not mistaken for data."""
    if isinstance(payload, dict):
        if "bytes" in payload:
            return [int(value) % 256 for value in payload["bytes"]]
        if "data" in payload and isinstance(payload["data"], (list, bytes, bytearray)):
            return [int(value) % 256 for value in payload["data"]]
        if "value" in payload:
            value = payload["value"]
            if isinstance(value, (list, bytes, bytearray, str)):
                return raw_data_symbols(value)
            if isinstance(value, dict) and ("bytes" in value or "data" in value):
                return raw_data_symbols(value)
        return None
    if isinstance(payload, (bytes, bytearray)):
        return [int(value) % 256 for value in payload]
    if isinstance(payload, list):
        if all(isinstance(value, int) and not isinstance(value, bool) for value in payload):
            return [int(value) % 256 for value in payload]
        return None
    if isinstance(payload, str):
        return list(payload.encode("utf-8"))
    return None


def payload_shape(payload, length):
    if isinstance(payload, dict) and isinstance(payload.get("shape"), list):
        shape = [int(value) for value in payload["shape"] if int(value) > 0]
        if shape:
            return shape
    return [int(length)]


def data_features(state, meta):
    stream = state["stream"]
    order = int(state["max_order"])
    features = {}
    for index in range(order):
        features[f"prev.{index}"] = int(stream[-1 - index]["symbol"]) if len(stream) > index else 0
    width = int(meta.get("width", 0) or 0)
    pos = int(state["pos"])
    features["width"] = width
    features["pos"] = pos % 65536
    features["pos.mod.2"] = pos % 2
    features["pos.mod.4"] = pos % 4
    features["pos.mod.8"] = pos % 8
    features["pos.mod.16"] = pos % 16
    features["col"] = pos % width if width else 0
    features["row.0"] = int(stream[-width]["symbol"]) if width and len(stream) >= width else 0
    features["row.1"] = int(stream[-2 * width]["symbol"]) if width and len(stream) >= 2 * width else 0
    features["source"] = int(meta.get("source_code", 0)) % 256
    return features


def channel_features(observations, actions, *, mode="evaluation", previous=None,
                     previous_observations=None, previous_actions=None):
    features = {}
    for name, value in (observations or {}).items():
        numeric = float(number(value))
        features[f"obs.{name}"] = int(round(numeric * 1000))
        features[f"obs.{name}.s"] = int(round(numeric))
    for name, value in (actions or {}).items():
        numeric = float(number(value))
        features[f"act.{name}"] = int(round(numeric * 1000))
        features[f"act.{name}.s"] = int(round(numeric))
    if previous is not None:
        numeric = float(number(previous))
        features[f"prev.{mode}"] = int(round(numeric * 1000))
        features[f"prev.{mode}.s"] = int(round(numeric))
    for name, value in (previous_observations or {}).items():
        numeric = float(number(value))
        features[f"pobs.{name}"] = int(round(numeric * 1000))
        features[f"pobs.{name}.s"] = int(round(numeric))
    for name, value in (previous_actions or {}).items():
        numeric = float(number(value))
        features[f"pact.{name}"] = int(round(numeric * 1000))
        features[f"pact.{name}.s"] = int(round(numeric))
    return features


def _advance_stream(state, symbol, width):
    state["stream"].append({"symbol": symbol, "width": width})
    excess = len(state["stream"]) - int(state["max_stream"])
    if excess > 0:
        _forget_stream(state, excess)
    state["pos"] = int(state["pos"]) + 1


def _empty_summary() -> dict:
    return {"view_keys": 0, "programs": 0, "stream": 0, "met": True,
            "forgotten_mass": 0.0, "merged_keys": 0, "refused": 0,
            "feature_names": 0}


# The learner is checked and, if needed, compacted once per batch instead of
# once per symbol: serializing the whole model for every byte made a batch
# quadratic in its length. The batch boundary is also the rollback unit when
# compaction has to refuse.
DATA_CHECK_EVERY = 64


def observe_data(state, chunk, *, shape=None, source="stream", budget_bytes=None,
                 policy=None):
    """Observe a finite byte block; shape metadata enables generic offset views."""
    symbols = raw_data_symbols(chunk)
    if symbols is None:
        return []
    shape = list(shape) if shape is not None else payload_shape(chunk, len(symbols))
    width = int(shape[-2]) if len(shape) >= 2 else 0
    source_code = int(hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:8], 16) % 256
    meta = {"width": width, "shape": shape, "source_code": source_code}
    losses = []
    if budget_bytes is None:
        for symbol in symbols:
            features = data_features(state, meta)
            losses.append(observe(state, "data", symbol, features, policy=policy))
            _advance_stream(state, symbol, width)
        _merge_and_record(state)
        return losses

    initial = copy.deepcopy(state)
    checkpoint = None
    index = 0
    while index < len(symbols):
        end = min(len(symbols), index + DATA_CHECK_EVERY)
        start = len(losses)
        failure = None
        for symbol in symbols[index:end]:
            features = data_features(state, meta)
            try:
                losses.append(_observe_one(state, "data", symbol, features, policy))
            except (ValueError, KeyError, IndexError, OverflowError, TypeError, MemoryError) as exc:
                failure = {"target": symbol, "bits": None, "probability": 0.0,
                           "distribution": [], "status": ("EXPERIENCE_PROGRAM_FAILED"
                           if isinstance(exc, ExperienceProgramError) else "MEMORY_BUDGET_EXCEEDED"),
                           "reason": f"observe failed: {type(exc).__name__}: {exc}"}
                losses.append(failure)
                break
            _advance_stream(state, symbol, width)
        if failure is not None:
            state.clear()
            state.update(checkpoint if checkpoint is not None else initial)
            for entry in losses[start:]:
                entry["status"] = failure["status"]
                entry["reason"] = failure["reason"]
            losses[-1]["stopped_at"] = len(losses)
            break
        index = end
        summary = None
        if memory_bytes(state) > budget_bytes:
            summary = compact_state(state, budget_bytes=budget_bytes, policy=policy)
        if summary is None or summary["met"]:
            if summary is not None:
                for entry in losses[start:]:
                    entry["evicted"] = summary
            checkpoint = copy.deepcopy(state)
            continue
        # This batch cannot be kept: restore the last state that fit and
        # report exactly which symbols were not retained.
        state.clear()
        state.update(checkpoint if checkpoint is not None else initial)
        reason = "approved finite compaction cannot meet the learner budget"
        for entry in losses[start:]:
            entry["status"] = "MEMORY_BUDGET_EXCEEDED"
            entry["reason"] = reason
            entry["evicted"] = summary
        losses[-1]["stopped_at"] = len(losses)
        break
    _merge_and_record(state)
    final = (_empty_summary() if memory_bytes(state) <= budget_bytes
             else compact_state(state, budget_bytes=budget_bytes, policy=policy))
    for entry in losses:
        entry["final_evicted"] = final
    return losses


def observe_action_sequence(state, result, observations, actions, *, previous=None,
                             budget_bytes=None, policy=None):
    symbols = raw_data_symbols(result)
    if symbols is None:
        # A result is not necessarily a byte payload. Numeric port channels are
        # direct scalar observations, independent of organ identity; encode a
        # genuinely structured nonnumeric result only when no such view exists.
        channels = None
        if isinstance(result, dict) and result:
            try:
                channels = [(name, number(int(value) if isinstance(value, bool) else value))
                            for name, value in sorted(result.items())]
            except (ValueError, TypeError):
                channels = None
        if channels is not None:
            return _observe_action_channels(state, channels, observations, actions,
                                            previous=previous, budget_bytes=budget_bytes,
                                            policy=policy)
        symbols = list(canonical_bytes(result))
    losses = []
    for symbol in symbols:
        features = channel_features(observations, actions, mode="action", previous=previous)
        if budget_bytes is None:
            losses.append(observe(state, "action", symbol, features, policy=policy))
        else:
            entry = observe_bounded(state, "action", symbol, features,
                                    budget_bytes=budget_bytes, policy=policy)
            losses.append(entry)
            if entry.get("status") != "OBSERVED":
                entry["stopped_at"] = len(losses)
                break
        previous = symbol
    if budget_bytes is not None:
        summary = compact_state(state, budget_bytes=budget_bytes, policy=policy)
        for entry in losses:
            entry["final_evicted"] = summary
    return losses


def _observe_action_channels(state, channels, observations, actions, *,
                             previous=None, budget_bytes=None, policy=None):
    """Observe one finite result vector using one transaction and compaction.

    Its channel name is a generic numeric feature; values retain their actual
    numeric score alphabet instead of being truncated into byte targets.
    """
    backup = copy.deepcopy(state)
    losses = []
    try:
        base = channel_features(observations, actions, mode="action", previous=previous)
        for name, value in channels:
            features = {**base, "result.channel": int(hashlib.sha256(
                str(name).encode("utf-8")).hexdigest()[:8], 16)}
            entry = _observe_one(state, "action.channel", value, features, policy)
            entry["channel"] = name
            losses.append(entry)
        summary = (compact_state(state, budget_bytes=budget_bytes, policy=policy)
                   if budget_bytes is not None else _empty_summary())
        if not summary["met"]:
            state.clear()
            state.update(backup)
        for entry in losses:
            entry.update(status="OBSERVED" if summary["met"] else "MEMORY_BUDGET_EXCEEDED",
                         evicted=summary, final_evicted=summary)
            if not summary["met"]:
                entry["reason"] = "approved finite compaction cannot meet the learner budget"
        return losses
    except (ValueError, KeyError, IndexError, OverflowError, TypeError, MemoryError) as exc:
        state.clear()
        state.update(backup)
        status = ("EXPERIENCE_PROGRAM_FAILED" if isinstance(exc, ExperienceProgramError)
                  else "MEMORY_BUDGET_EXCEEDED")
        reason = f"observe failed: {type(exc).__name__}: {exc}"
        for entry in losses:
            entry.update(status=status, reason=reason)
        losses.append({"target": None, "bits": None, "probability": 0.0,
                       "distribution": [], "status": status, "reason": reason})
        return losses


def observe_evaluation(state, value, observations, actions, *, previous=None,
                       previous_observations=None, previous_actions=None,
                       budget_bytes=None, policy=None):
    features = channel_features(observations, actions, mode="evaluation", previous=previous,
                                previous_observations=previous_observations,
                                previous_actions=previous_actions)
    if budget_bytes is None:
        result = observe(state, "evaluation", value, features, policy=policy)
    else:
        result = observe_bounded(state, "evaluation", value, features,
                                 budget_bytes=budget_bytes, policy=policy)
        # observe_bounded is an atomic transaction: if it returned OBSERVED,
        # memory is already under budget and recent_bits already recorded.
        # No second compaction needed (and must not re-check, because it
        # would break atomicity if the second check failed after commit).
    return result


def snapshot(state, mode):
    """A frozen predictive snapshot for future-value proof, in the same semantics."""
    item = _mode(state, mode)
    submodels = {}
    for signature, sub in item["submodels"].items():
        submodels[signature] = {
            "unknown": copy.deepcopy(sub["unknown"]),
            "views": copy.deepcopy(sub["views"]),
            "programs": copy.deepcopy(sub["programs"]),
            "feature_names": list(sub["feature_names"]),
            "updates": int(sub["updates"]),
        }
    result = {"kind": "experience-snapshot/1", "mode": mode, "size": item["size"],
            "kind_of_alphabet": item["kind"], "alphabet": list(item["alphabet"] or []),
            "alphabet_values": list(item["alphabet_values"] or []),
            "alpha": float(state["alpha"]), "epsilon": float(state["epsilon"]),
            "forgetting": int(state.get("forgetting", 0)),
            "lossy_forgetting": int(state.get("lossy_forgetting", 0)),
            "context_dropped": int(state.get("context_dropped", 0)),
            "retrieval": copy.deepcopy(state.get("retrieval", DEFAULT_RETRIEVAL)),
            "merge_threshold": float(state.get("merge_threshold", 0.0)),
            "merge_count": int(state.get("merge_count", 0)),
            "submodels": submodels}
    if state.get("program") is not None:
        for name in ("program", "program_memory", "program_fuel", "program_capacity",
                     "program_inputs"):
            if name in state:
                result[name] = copy.deepcopy(state[name])
    return result


def snapshot_predict(snapshot, features):
    """Predict from a frozen experience snapshot with the learner's semantics."""
    if snapshot.get("kind") != "experience-snapshot/1":
        raise ValueError("invalid experience snapshot")
    size = int(snapshot["size"])
    if size <= 0:
        return []
    if snapshot.get("program") is not None:
        state = {name: copy.deepcopy(snapshot[name])
                 for name in ("program", "program_memory", "program_fuel",
                              "program_capacity", "program_inputs") if name in snapshot}
        state["modes"] = {snapshot["mode"]: {
            "kind": snapshot["kind_of_alphabet"], "size": size,
            "alphabet": snapshot["alphabet"],
            "alphabet_values": snapshot.get("alphabet_values"),
        }}
        return _run_experience_program(state, snapshot["mode"], features)
    sub = snapshot["submodels"].get(_signature(features))
    if sub is None:
        return [1.0 / size] * size
    state = {"alpha": snapshot["alpha"], "epsilon": snapshot["epsilon"],
             "retrieval": copy.deepcopy(snapshot.get("retrieval", DEFAULT_RETRIEVAL))}
    item = {"size": size, "alphabet_values": snapshot.get("alphabet_values")}
    return _predict_sub(state, sub, size, item["alphabet_values"], features)


def _effective_weight(weight, sharp) -> float:
    """The weight prediction actually uses, with the retrieval sharpening."""
    weight = float(weight)
    if sharp == 1.0:
        return weight
    return weight ** sharp if weight > 0 else 0.0


def future_snapshot(state, mode, *, max_views=None, max_programs=None):
    """Frozen snapshot for future proof.

    By default the whole model is carried, so the future model is the same
    distribution the learner updates. If a caller sets a limit, the omitted
    share is recorded in `truncated_mass`, computed on the *effective* weights
    prediction actually uses - the retrieval limit and the sharpening are
    applied first - and taken as the worst case over submodels. For a frozen
    snapshot that omitted fraction is the same for every history and action,
    so it bounds each step's total variation (TV <= m) and, over H steps,
    |E_p G - E_q G| <= H*m for goals in [0, 1].

    This bound is about truncation only. It says nothing about a model that
    was merged during learning, where the representative keeps being updated
    and no static bound exists.
    """
    snap = snapshot(state, mode)
    retrieval = state.get("retrieval", DEFAULT_RETRIEVAL)
    sharp = _retrieval_sharp(retrieval)
    limit = _retrieval_limit(retrieval)
    worst = 0.0
    for sub in snap["submodels"].values():
        unknown = float(sub["unknown"]["weight"])
        views = sorted(sub["views"].items(),
                       key=lambda pair: (-float(pair[1]["weight"]), pair[0]))
        programs = sorted(sub["programs"],
                          key=lambda program: (-float(program["weight"]),
                                               str(program["expr"])))
        used_views = views if limit is None else views[:limit]
        full_total = (unknown
                      + sum(_effective_weight(view["weight"], sharp)
                            for _, view in used_views)
                      + sum(float(program["weight"]) for program in programs))
        kept_views = views if max_views is None else views[:max_views]
        kept_programs = programs if max_programs is None else programs[:max_programs]
        used_kept_views = kept_views if limit is None else kept_views[:limit]
        kept_total = (unknown
                      + sum(_effective_weight(view["weight"], sharp)
                            for _, view in used_kept_views)
                      + sum(float(program["weight"]) for program in kept_programs))
        if full_total > 0 and kept_total < full_total:
            worst = max(worst, (full_total - kept_total) / full_total)
        if max_views is not None:
            sub["views"] = dict(kept_views)
        if max_programs is not None:
            sub["programs"] = list(kept_programs)
    snap["truncated_mass"] = min(1.0, worst)
    return snap


def previous_evaluation_context(events):
    return previous_evaluation_context_reversed(reversed(list(events or [])))


def previous_evaluation_context_reversed(newest_first):
    """The latest evaluation's value and its action's context, scanning the
    history newest first; cost is the distance read, not the whole life."""
    events = iter(newest_first)
    evaluation = None
    for event in events:
        if event.get("type") == "experience.episode":
            return None, None, None
        if event.get("type") == "evaluation":
            evaluation = event
            break
    if evaluation is None:
        return None, None, None
    command_id = evaluation.get("payload", {}).get("command_id")
    for item in events:
        if item.get("type") == "action.result" and                 item.get("payload", {}).get("command_id") == command_id:
            actions = item.get("payload", {}).get("actions") or {}
            observations = {}
            for previous in events:
                if previous.get("type") == "observation":
                    payload = previous.get("payload", {})
                    value = payload.get("value") if isinstance(payload, dict) else None
                    if isinstance(value, dict):
                        observations = value
                    elif isinstance(payload, dict):
                        observations = payload
                    break
            return evaluation.get("payload", {}).get("value"), observations, actions
    return evaluation.get("payload", {}).get("value"), None, None


def features_from_history(record, events, mode):
    previous, previous_observations, previous_actions = previous_evaluation_context(events)
    context = record.get("context") or {}
    return channel_features(context.get("observations"), context.get("actions"),
                            mode=mode, previous=previous,
                            previous_observations=previous_observations,
                            previous_actions=previous_actions)


def causal_hypotheses_from_history(observations, actions, feedbacks, *,
                                    capability, max_hypotheses=16,
                                    model_programs=()):
    """Generate finite causal hypothesis set from actual experience triplets.

    Takes observed (obs, act, feedback) history and enumerates a bounded set of
    causal world models: no-effect, linear effect, and interaction. Each model
    is returned as a data-only-causal-port/1 program suitable for PriorSpec.

    Arguments:
        observations: list of {feature: value} dicts
        actions: list of {action_channel: value} dicts
        feedbacks: list of numeric scores
        capability: sha256 digest of the organ capability
        max_hypotheses: maximum candidates, excluding the required base member
        model_programs: independent causal-port models produced by this Core

    Returns:
        dict with "base" (base model) and "models"/"weights" (hypothesis list +
        geometric weights), ready to construct PriorSpec(**result, capability=...).

    Linear and interaction programs are the seed proposal grammar. Core-owned
    causal programs can replace those candidates without that grammar being a
    permanent model-class ceiling. Every member retains its own world code;
    none is replaced by a copy of the learner's mixed prediction.
    """
    from .machine import number
    from fractions import Fraction
    import copy

    if not isinstance(observations, list) or not isinstance(actions, list) or not isinstance(feedbacks, list):
        raise ValueError("causal_hypotheses_from_history requires list inputs")
    if not (len(observations) == len(actions) == len(feedbacks)):
        raise ValueError("observation/action/feedback lists must have the same length")
    if len(observations) < 1:
        raise ValueError("at least one experience triplet is required")
    if not isinstance(capability, str) or len(capability) != 64:
        raise ValueError("capability must be a 64-character hex digest")
    if type(max_hypotheses) is not int or not 1 <= max_hypotheses <= 255:
        raise ValueError("max_hypotheses must leave room for the finite base member")

    # Collect feature/action names from the actual experience
    all_obs_features = set()
    all_act_features = set()
    for obs in observations:
        if isinstance(obs, dict):
            all_obs_features.update(obs.keys())
    for act in actions:
        if isinstance(act, dict):
            all_act_features.update(act.keys())

    obs_features = sorted(all_obs_features)
    act_features = sorted(all_act_features)

    # Compute correlations to rank hypotheses
    def correlation(values1, values2, target):
        """Simple correlation: sum (v1 * target) / sum |v1|."""
        if len(values1) != len(target):
            return 0.0
        total = sum(float(number(v1)) * float(number(t)) for v1, t in zip(values1, target))
        norm = sum(abs(float(number(v1))) for v1 in values1) + 1e-9
        return abs(total / norm)

    # Build hypothesis candidates
    hypotheses = []

    # H0: no effect (constant zero)
    hypotheses.append({
        "kind": "constant",
        "value": 0,
        "score": 0.0,
        "description": "no effect"
    })

    # H1: each observation feature alone
    for feat in obs_features:
        values = [float(number(obs.get(feat, 0))) for obs in observations]
        score = correlation(values, values, feedbacks)
        hypotheses.append({
            "kind": "obs_linear",
            "feature": feat,
            "score": score,
            "description": f"r = obs.{feat}"
        })

    # H2: each action channel alone
    for feat in act_features:
        values = [float(number(act.get(feat, 0))) for act in actions]
        score = correlation(values, values, feedbacks)
        hypotheses.append({
            "kind": "act_linear",
            "feature": feat,
            "score": score,
            "description": f"r = act.{feat}"
        })

    # H3: interaction obs * act (one pair)
    if obs_features and act_features:
        for obs_feat in obs_features:
            for act_feat in act_features:
                values = [float(number(observations[i].get(obs_feat, 0)))
                          * float(number(actions[i].get(act_feat, 0)))
                          for i in range(len(observations))]
                score = correlation(values, values, feedbacks)
                hypotheses.append({
                    "kind": "interaction",
                    "obs_feature": obs_feat,
                    "act_feature": act_feat,
                    "score": score,
                    "description": f"r = obs.{obs_feat} * act.{act_feat}"
                })

    # Every actual finite feature participates before the authorized model
    # count is applied. Lexicographic position cannot exclude a capability.
    hypotheses.sort(key=lambda h: -h["score"])

    # Convert each hypothesis to a data-only-causal-port/1 model
    def build_model(hyp):
        """Build one causal port program from a hypothesis."""
        # Input bindings
        inputs = {
            "ungraded_count": {"path": ["r", "ungraded"], "default": [], "length": True},
            "pending": {"path": ["r", "port", "pending"], "default": False, "equals": True}
        }

        if hyp["kind"] == "constant":
            # r = 0 always
            code = [
                ["const", 0, 0],
                ["const", 1, 1],
                ["const", 2, 2],
                ["input", 3, "ungraded_count"],
                ["input", 4, "pending"],
                # route: 2 if ungraded, 1 if pending, else 0
                ["lt", 5, 0, 3],
                ["mul", 6, 5, 2],
                ["mul", 7, 4, 5],
                ["sub", 4, 4, 7],
                ["add", 6, 6, 4],
                ["emit", "route", 6],
                ["emit", "value", 0],  # feedback always 0
                ["halt"]
            ]

        elif hyp["kind"] == "obs_linear":
            feat = hyp["feature"]
            inputs[f"obs_{feat}"] = {"path": ["r", "ungraded", 0, "context", "observations", feat], "default": 0}
            code = [
                ["const", 0, 0],
                ["const", 1, 1],
                ["const", 2, 2],
                ["input", 3, "ungraded_count"],
                ["input", 4, "pending"],
                ["input", 8, f"obs_{feat}"],
                ["lt", 5, 0, 3],
                ["mul", 6, 5, 2],
                ["mul", 7, 4, 5],
                ["sub", 4, 4, 7],
                ["add", 6, 6, 4],
                ["emit", "route", 6],
                ["emit", "value", 8],  # r = obs feature value
                ["halt"]
            ]

        elif hyp["kind"] == "act_linear":
            feat = hyp["feature"]
            inputs[f"act_{feat}"] = {"path": ["r", "ungraded", 0, "context", "actions", feat], "default": 0}
            code = [
                ["const", 0, 0],
                ["const", 1, 1],
                ["const", 2, 2],
                ["input", 3, "ungraded_count"],
                ["input", 4, "pending"],
                ["input", 8, f"act_{feat}"],
                ["lt", 5, 0, 3],
                ["mul", 6, 5, 2],
                ["mul", 7, 4, 5],
                ["sub", 4, 4, 7],
                ["add", 6, 6, 4],
                ["emit", "route", 6],
                ["emit", "value", 8],  # r = action value
                ["halt"]
            ]

        elif hyp["kind"] == "interaction":
            obs_feat = hyp["obs_feature"]
            act_feat = hyp["act_feature"]
            inputs[f"obs_{obs_feat}"] = {"path": ["r", "ungraded", 0, "context", "observations", obs_feat], "default": 0}
            inputs[f"act_{act_feat}"] = {"path": ["r", "ungraded", 0, "context", "actions", act_feat], "default": 0}
            code = [
                ["const", 0, 0],
                ["const", 1, 1],
                ["const", 2, 2],
                ["input", 3, "ungraded_count"],
                ["input", 4, "pending"],
                ["input", 8, f"obs_{obs_feat}"],
                ["input", 9, f"act_{act_feat}"],
                ["mul", 10, 8, 9],  # obs * act
                ["lt", 5, 0, 3],
                ["mul", 6, 5, 2],
                ["mul", 7, 4, 5],
                ["sub", 4, 4, 7],
                ["add", 6, 6, 4],
                ["emit", "route", 6],
                ["emit", "value", 10],
                ["halt"]
            ]

        else:
            raise ValueError(f"unknown hypothesis kind: {hyp['kind']}")

        # Route schedule: which Runtime method to call
        routes = {
            "0": {"method": "receive", "args": [], "kwargs": {
                "payload": 0, "lesson_id": "generated", "authority": "owner"}},
            "1": {"method": "tick", "args": [], "kwargs": {}},
            "2": {"method": "feedback", "args": [], "kwargs": {
                "evaluation_id": ["$concat", ["eval.", ["$out", "value", "integer"]]],
                "lesson_id": ["$ref", ["r", "ungraded", 0, "lesson_id"]],
                "value": ["$out", "value", "number"],
                "authority": "owner",
                "search": False
            }},
        }

        # Default fallback for each phase
        point = lambda answer: [{"mass": "1", "answer": answer}]
        empty_state = {}
        default = {
            "schedule": point({"method": "wait", "args": [], "kwargs": {}}),
            "observe": point({"result": None, "event": False, "state": empty_state}),
            "check": point({"result": None, "event": False, "state": empty_state}),
            "execute": point({"result": None, "event": False, "state": empty_state}),
            "settle": point({"result": None, "event": False, "state": empty_state}),
            "query": point({"result": None, "event": False, "state": empty_state}),
        }

        return {
            "code": {
                "program": code,
                "fuel": 512,
                "capacity": 0,
                "view": {"r": ["$ref", ["request"]]},
                "inputs": inputs,
                "result": [{"mass": "1", "answer": ["$case", "route", routes]}]
            },
            "default": default,
            "member": {
                "kernel": "data-only-causal-port/1",
                "capability": capability
            }
        }

    # Core-produced models are a genuine open proposal source, not another
    # predictor. The ordinary PriorSpec checker remains the validity boundary.
    models, identities = [], set()
    for model in model_programs:
        identity = canonical_bytes(model)
        if identity not in identities:
            models.append(copy.deepcopy(model))
            identities.add(identity)
        if len(models) >= max_hypotheses:
            break
    for hypothesis in hypotheses:
        if len(models) >= max_hypotheses:
            break
        model = build_model(hypothesis)
        identity = canonical_bytes(model)
        if identity not in identities:
            models.append(model)
            identities.add(identity)

    # Geometric weights: 2^-1, 2^-2, ..., 2^-n; remainder goes to base model.
    # PriorSpec requires sum(weights)==1, so include base as last model.
    n = len(models)
    geo_weights = [Fraction(1, 2 ** (i + 1)) for i in range(n)]
    geo_sum = sum(geo_weights)                      # 1 - 2^-n
    remainder = Fraction(1) - geo_sum               # = 2^-n

    # Base model: constant-zero no-effect model; also used as PriorSpec.base
    base = build_model({"kind": "constant", "value": 0, "score": 0.0, "description": "base"})

    # Add base as last model with the remaining mass
    models_all = models + [base]
    weights_all = [str(w) for w in geo_weights] + [str(remainder)]

    result = {
        "capability": capability,
        "base": base,
        "models": models_all,
        "weights": weights_all
    }
    from .future import PriorSpec
    PriorSpec(**result)
    return result


