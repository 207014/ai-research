"""Seed memory: conditional counts, evolving VM expressions, honest forgetting.

Programs earn prequential scores only on real observations after their birth.
Refresh uses those accumulated consequences, never replaying stored examples.
The plain-data model has no default population cap. Explicit resource bounds
and the core's memory rule govern deletion; discarded mass returns to unknown.

Observation prepares only touched containers and count rows. Unshared native
buffers append last; sealed snapshot histories append a private bounded block.
Both publish only after validation and approvals. Preparation failures leave
the model unchanged; a genuine allocation failure during final publication is
raised for the caller to pause, not disguised as successful forgetting. This
is not a general transaction or a guarantee against process/OOM interruption.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import random

from .machine import execute, execute_output, number
from .experience_fork import _History

MODEL_KIND = "seed-experience/1"
BYTE_ALPHABET = 256
OPS = {"+": "add", "-": "sub", "*": "mul", "%": "mod",
       "^": "xor", "&": "and", "|": "or"}

DEFAULT_POLICY = {"singles": 1.0, "pairs": 0.0, "seed": 1.0,
                  "views": 0.0, "sharp": 1.0}
DEFAULT_RETRIEVAL = {"views": 0, "sharp": 1.0}

MERGE_COMPARISONS = 200000
MEMORY_DECISIONS = 16
FORGET_EPSILON = 0.01
# Compute scheduling per heartbeat (resource boundary), NOT a population cap:
# the hypothesis population may grow without limit; each observation evaluates
# a weight-sampled subset of at most this many programs. Below it, evaluation is
# exact and deterministic. Sampled evidence updates use a mean-field likelihood
# for unsampled hypotheses so the mixture stays unbiased in expectation.
PROGRAM_EVAL_BUDGET = 32

BOUND_NAMES = ("max_views", "max_programs", "max_keys", "buffer_size",
               "refresh", "max_submodels", "max_modes", "max_alphabet")


def new_state(*, max_views=None, max_programs=None, max_keys=None,
              buffer_size=None, refresh=64, max_submodels=None, max_modes=None,
              max_alphabet=None, alpha="1/2", epsilon="1/100"):
    bounds = {"max_views": max_views, "max_programs": max_programs,
              "max_keys": max_keys, "buffer_size": buffer_size,
              "max_submodels": max_submodels, "max_modes": max_modes,
              "max_alphabet": max_alphabet}
    for name, value in bounds.items():
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be None or a positive integer")
    if type(refresh) is not int or refresh < 1:
        raise ValueError("refresh must be a positive integer")
    alpha, epsilon = float(number(alpha)), float(number(epsilon))
    if not 0.0 < alpha <= 1.0 or not 0.0 < epsilon <= 1.0:
        raise ValueError("alpha and epsilon must be in (0, 1]")
    return {"kind": MODEL_KIND, **bounds, "refresh": refresh,
            "alpha": alpha, "epsilon": epsilon,
            "modes": {}, "updates": 0, "seed": 0, "forgetting": 0,
            "lossy_forgetting": 0, "context_dropped": 0,
            "retrieval": dict(DEFAULT_RETRIEVAL),
            "merge_threshold": 0.0, "merge_count": 0, "recent_bits": []}


def _renormalize_all(state) -> None:
    for mode in sorted(state.get("modes", {})):
        item = state["modes"][mode]
        for signature in sorted(item.get("submodels", {})):
            _weights_normalize(item["submodels"][signature])


def _same_distribution(left, right) -> bool:
    """Exact equality of two count vectors as distributions (cross-multiplied)."""
    n_left, n_right = sum(left.values()), sum(right.values())
    if n_left <= 0 or n_right <= 0:
        return n_left == n_right
    for symbol in set(left) | set(right):
        if left.get(symbol, 0) * n_right != right.get(symbol, 0) * n_left:
            return False
    return True


def _resolve_key(view, key):
    return view.get("aliases", {}).get(key, key)


def merge_equivalent(state, *, budget=MERGE_COMPARISONS) -> int:
    """Merge contexts whose conditional distributions are exactly equal."""
    # Unlike observe, this public writer can touch every submodel, including
    # alias maps. Count rows are detached only when actually merged below.
    _own_population(state, aliases=True)
    merged, comparisons = 0, 0
    for mode in sorted(state.get("modes", {})):
        item = state["modes"][mode]
        for signature in sorted(item.get("submodels", {})):
            sub = item["submodels"][signature]
            for _, view in _view_items(sub):
                keys = sorted(view["keys"])
                if len(keys) < 2:
                    continue
                representatives, owned_rows = [], set()
                for key in keys:
                    counts = view["keys"][key]
                    match = None
                    for representative in representatives:
                        rep_key, rep_counts = representative
                        comparisons += 1
                        if comparisons > budget:
                            break
                        if _same_distribution(counts, rep_counts):
                            match = representative
                            break
                    if comparisons > budget:
                        break
                    if match is None:
                        representatives.append([key, counts])
                        continue
                    rep_key, rep_counts = match
                    if rep_key not in owned_rows:
                        rep_counts = dict(rep_counts)
                        view["keys"][rep_key] = match[1] = rep_counts
                        owned_rows.add(rep_key)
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


def _record_forgetting(state, count=1, *, contexts=0):
    # Zero current weight does not prove absence of future information.
    state["forgetting"] = int(state.get("forgetting", 0)) + count
    state["lossy_forgetting"] = int(state.get("lossy_forgetting", 0)) + count
    state["context_dropped"] = int(state.get("context_dropped", 0)) + contexts


def _forget_view_key(state, sub, view, key) -> float:
    """Remove an approved key, transferring rather than renormalizing its mass."""
    counts = view["keys"].pop(key, None)
    if counts is None:
        return 0.0
    forgotten = sum(counts.values())
    if "aliases" in view:
        view["aliases"] = {alias: representative
                           for alias, representative in view["aliases"].items()
                           if representative != key and alias != key}
    total = max(1, int(view.get("total", 0)))
    freed = float(view.get("weight", 0.0)) * min(1.0, forgotten / total)
    view["weight"] = float(view.get("weight", 0.0)) - freed
    view["total"] = int(view.get("total", 0)) - forgotten
    sub["unknown"]["weight"] = float(sub["unknown"].get("weight", 0.0)) + freed
    _record_forgetting(state)
    return freed


def _forget_program(state, sub, program) -> float:
    """Remove exactly one approved program; even zero-weight loss is recorded."""
    index = next((i for i, item in enumerate(sub["programs"])
                  if item is program), None)
    if index is None:
        return 0.0
    freed = float(program["weight"])
    sub["programs"] = sub["programs"][:index] + sub["programs"][index + 1:]
    sub["unknown"]["weight"] = float(sub["unknown"].get("weight", 0.0)) + freed
    _record_forgetting(state)
    return freed


def _forget_view(state, sub, name) -> float:
    """Drop an approved view; its mass returns to unknown."""
    view = sub["views"].pop(name, None)
    if view is None:
        return 0.0
    freed = float(view.get("weight", 0.0))
    sub["unknown"]["weight"] = float(sub["unknown"].get("weight", 0.0)) + freed
    _record_forgetting(state)
    return freed


def _sub_mass(sub):
    return math.fsum([float(sub["unknown"]["weight"])]
                     + [float(view["weight"]) for view in sub["views"].values()]
                     + [float(program["weight"]) for program in sub["programs"]])


def _retain_unknown(parent, mass):
    # Different mode/signature alphabets cannot be mixed. This parent-level
    # account records lost mass; a missing child predicts only its honest prior.
    parent["unknown"] = {"weight": float(parent.get("unknown", {}).get("weight", 0.0)) + mass}


def _policy_value(policy, name) -> float:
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
    return max(0.0, _policy_value(policy, name))


def _retrieval_limit(retrieval):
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
    totals = {}
    for counts in view["keys"].values():
        for symbol, value in counts.items():
            totals[symbol] = totals.get(symbol, 0) + value
    total = sum(totals.values())
    if total <= 0:
        return {}
    return {symbol: value / total for symbol, value in totals.items()}


def context_deviation(counts, aggregate) -> float:
    mass = sum(counts.values())
    if mass <= 0:
        return 0.0
    distribution = {symbol: value / mass for symbol, value in counts.items()}
    return max((abs(distribution.get(symbol, 0.0) - aggregate.get(symbol, 0.0))
                for symbol in set(distribution) | set(aggregate)), default=0.0)


def context_value(counts, aggregate, view_total) -> float:
    mass = sum(counts.values())
    if mass <= 0 or view_total <= 0:
        return 0.0
    distribution = {symbol: value / mass for symbol, value in counts.items()}
    deviation = max((abs(distribution.get(symbol, 0.0) - aggregate.get(symbol, 0.0))
                     for symbol in set(distribution) | set(aggregate)), default=0.0)
    return (mass / view_total) * deviation


def _merge_and_record(state) -> int:
    merged = merge_equivalent(state)
    if merged:
        state["merge_threshold"] = 0.0
        state["merge_count"] = int(state.get("merge_count", 0)) + merged
    return merged


def _plan_forgetting(candidates, needed, policy):
    """Unified forgetting plan; a Core memory rule may approve or veto each item.

    Without a rule the seed's information order decides. With a rule, failures
    and vetoes block deletion rather than silently approving it.
    """
    approved, vetoed = [], []
    decide = policy.get("_memory") if isinstance(policy, dict) else None
    if decide is None:
        n = len(candidates) if needed is None else min(needed, len(candidates))
        return {"approved": [entry[1] for entry in candidates[:n]],
                "vetoed": [], "status": "no_rule", "error": None}
    for batch_start in range(0, len(candidates), MEMORY_DECISIONS):
        batch = candidates[batch_start:batch_start + MEMORY_DECISIONS]
        inputs = [(entry[6] if len(entry) > 6 else 0,
                   entry[5] if len(entry) > 5 else 0.0,
                   entry[0]) for entry in batch]
        try:
            decisions = decide(inputs)
        except MemoryError:
            raise
        except Exception as exc:
            return {"approved": [], "vetoed": [], "status": "failed",
                    "error": f"Core memory rule raised: {type(exc).__name__}: {exc}"}
        if decisions is None or not isinstance(decisions, (list, tuple)) \
                or len(decisions) != len(batch):
            return {"approved": [], "vetoed": [], "status": "failed",
                    "error": "Core memory rule returned an invalid decision list"}
        for entry, decision in zip(batch, decisions):
            if decision is True:
                approved.append(entry[1])
            elif decision is False:
                vetoed.append(entry[1])
            else:
                return {"approved": [], "vetoed": [], "status": "failed",
                        "error": "Core memory rule returned a non-boolean decision"}
    if needed is not None and len(approved) < needed:
        return {"approved": approved, "vetoed": vetoed, "status": "insufficient",
                "error": None}
    return {"approved": approved, "vetoed": vetoed, "status": "ok", "error": None}


def _key_candidates(view, identity):
    aggregate = _view_aggregate(view)
    total = int(view["total"])
    return sorted((context_value(counts, aggregate, total), identity + (key,),
                   None, None, None, context_deviation(counts, aggregate),
                   sum(counts.values())) for key, counts in view["keys"].items())


def compact_state(state, *, bounds=None, policy=None) -> dict:
    """Plan all required deletions before applying any of them, without replay.

    Unbounded/already-fitting memory is left alone, including exact contexts.
    All object kinds use the same approval interface. A veto/failed plan leaves
    this call unchanged, with met=False; no alternative deletion path is tried.
    Actual allocation/process failure while applying a plan still propagates:
    this in-place API is not a general rollback transaction.
    """
    requested = dict(bounds or {})
    limits = {}
    for name in BOUND_NAMES:
        if name == "refresh":
            continue
        current, wanted = state.get(name), requested.get(name)
        for value in (current, wanted):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} bound must be a positive integer")
        limits[name] = (wanted if current is None else current if wanted is None
                        else min(current, wanted))
    evicted = {"view_keys": 0, "views": 0, "programs": 0, "buffer": 0,
               "submodels": 0, "modes": 0, "merged_keys": 0,
               "forgotten_mass": 0.0, "refused": 0, "met": True}
    if all(value is None for value in limits.values()):
        return evicted
    actions = []

    def excess(count, name):
        limit = limits[name]
        return max(0, count - limit) if limit is not None else 0

    def choose(candidates, needed):
        plan = _plan_forgetting(sorted(candidates), needed, policy)
        if plan["status"] in ("failed", "insufficient") or len(plan["approved"]) < needed:
            evicted.update(met=False, refused=1, reason=plan["error"] or "forgetting denied")
            return None
        chosen = set(plan["approved"][:needed])
        # Descending list indices remain valid when earlier entries are removed.
        actions.extend(sorted(chosen, key=lambda identity: identity[-1], reverse=True))
        return chosen

    removed_modes = set()
    needed = excess(len(state["modes"]), "max_modes")
    if needed:
        removed_modes = choose([(sum(int(s.get("updates", 0))
                                     for s in item["submodels"].values()), ("modes", mode))
                                for mode, item in state["modes"].items()], needed)
        if removed_modes is None:
            return evicted
    for mode, item in sorted(state["modes"].items()):
        if ("modes", mode) in removed_modes:
            continue
        # Alphabet indices are persistent identities, not removable list slots.
        if excess(item["size"], "max_alphabet") and item["kind"] == "scores":
            evicted.update(met=False, refused=1, reason="alphabet cannot be truncated")
            return evicted
        removed_subs = set()
        needed = excess(len(item["submodels"]), "max_submodels")
        if needed:
            removed_subs = choose([(int(sub.get("updates", 0)), ("submodels", mode, sig))
                                   for sig, sub in item["submodels"].items()], needed)
            if removed_subs is None:
                return evicted
        for signature, sub in sorted(item["submodels"].items()):
            if ("submodels", mode, signature) in removed_subs:
                continue
            removed_views = set()
            needed = excess(len(sub["views"]), "max_views")
            if needed:
                removed_views = choose([(float(view["weight"]),
                                         ("views", mode, signature, name))
                                        for name, view in sub["views"].items()], needed)
                if removed_views is None:
                    return evicted
            needed = excess(len(sub["programs"]), "max_programs")
            if needed and choose([(_program_score(program), ("programs", mode, signature, i),
                                   None, None, None, float(program["weight"]),
                                   int(program.get("prequential_count", 0)))
                                  for i, program in enumerate(sub["programs"])], needed) is None:
                return evicted
            needed = excess(len(sub["buffer"]), "buffer_size")
            if needed and choose([(i, ("buffer", mode, signature, i), None, None, None, 0.0, 1)
                                  for i in range(len(sub["buffer"]))], needed) is None:
                return evicted
            for name, view in sorted(sub["views"].items()):
                if ("views", mode, signature, name) in removed_views:
                    continue
                needed = excess(len(view["keys"]), "max_keys")
                if needed and choose(_key_candidates(view, ("view_keys", mode, signature, name)),
                                     needed) is None:
                    return evicted

    if actions:
        _own_population(state)
    owned_buffers = set()
    for identity in actions:
        kind, mode = identity[:2]
        item = state["modes"][mode]
        freed = 0.0
        if kind == "modes":
            freed = math.fsum(_sub_mass(sub) for sub in item["submodels"].values())
            freed += float(item.get("unknown", {}).get("weight", 0.0))
            _retain_unknown(state, freed)
            del state["modes"][mode]
            _record_forgetting(state, contexts=1)
        else:
            signature = identity[2]
            sub = item["submodels"][signature]
            if kind == "submodels":
                freed = _sub_mass(sub)
                _retain_unknown(item, freed)
                del item["submodels"][signature]
                _record_forgetting(state, contexts=1)
            elif kind == "views":
                freed = _forget_view(state, sub, identity[3])
            elif kind == "programs":
                freed = _forget_program(state, sub, sub["programs"][identity[3]])
            elif kind == "buffer":
                if (mode, signature) not in owned_buffers:
                    # A native live list may back frozen prefix views too.
                    # Only an actual approved trim may walk/copy history.
                    sub["buffer"] = list(sub["buffer"])
                    owned_buffers.add((mode, signature))
                del sub["buffer"][identity[3]]
                _record_forgetting(state, contexts=1)
            elif kind == "view_keys":
                freed = _forget_view_key(state, sub, sub["views"][identity[3]], identity[4])
        evicted[kind] += 1
        evicted["forgotten_mass"] += freed
    return evicted


def _mode(state, mode):
    if mode not in state["modes"]:
        raise ValueError("mode has not been observed")
    return state["modes"][mode]


def _new_mode(scores):
    return {"kind": "scores" if scores else "bytes",
            "alphabet": [] if scores else None,
            "alphabet_values": [] if scores else None,
            "size": 0 if scores else BYTE_ALPHABET, "submodels": {}}


def _ensure_mode(state, mode, *, scores=False):
    if mode not in state["modes"]:
        limit = state.get("max_modes")
        if limit is not None and len(state["modes"]) >= limit:
            raise ValueError("mode capacity exhausted")
        state["modes"][mode] = _new_mode(scores)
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
        limit = state.get("max_submodels")
        if limit is not None and len(item["submodels"]) >= limit:
            raise ValueError("submodel capacity exhausted")
        sub = {"unknown": {"counts": {}, "total": 0, "weight": 1.0},
               "views": {}, "programs": [], "buffer": [], "targets": {},
               "feature_names": sorted(features), "updates": 0, "seed": 0,
               "grammar_cursor": 0}
        item["submodels"][signature] = sub
    return item, sub


def _score_index(state, item, value):
    text = str(number(value))
    alphabet = item["alphabet"]
    if text not in alphabet:
        limit = state.get("max_alphabet")
        if limit is not None and len(alphabet) >= limit:
            raise ValueError("score alphabet exceeds its finite capacity")
        # The observation owns the item, not its previously published lists.
        item["alphabet"] = alphabet + [text]
        item["alphabet_values"] = item["alphabet_values"] + [text]
        item["size"] = len(item["alphabet"])
        return len(alphabet)
    return alphabet.index(text)


def _target_index(state, mode, value):
    item = _ensure_mode(state, mode, scores=_numeric_mode(mode))
    if item["kind"] == "scores":
        return _score_index(state, item, value)
    value = int(number(value))
    if not 0 <= value < BYTE_ALPHABET:
        value %= BYTE_ALPHABET
    return value


def _view_items(sub):
    return sorted(sub["views"].items())


def _weights_normalize(sub):
    holders = [sub["unknown"], *sub["views"].values(), *sub["programs"]]
    weights = [float(holder["weight"]) for holder in holders]
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("invalid experience weight")
    total = math.fsum(weights)
    for holder, weight in zip(holders, weights):
        holder["weight"] = weight / total if total > 0 else 0.0
    if total == 0:
        sub["unknown"]["weight"] = 1.0
    # Normalization never removes a hypothesis, however small its share.


class _PreparedFeatures(dict):
    """Canonical str-valued feature dict carrying once-parsed Fraction VM inputs."""

    __slots__ = ("vm_inputs",)

    def __init__(self, raw):
        if isinstance(raw, _PreparedFeatures):
            super().__init__(raw)
            self.vm_inputs = raw.vm_inputs
            return
        vm_inputs = {}
        items = {}
        for name, value in raw.items():
            parsed = number(value)
            items[name] = str(parsed)
            vm_inputs[f"feat.{name}"] = parsed
        super().__init__(items)
        self.vm_inputs = vm_inputs


_ALPHABET_CACHE: tuple[int, int, list] = (0, -1, [])


def _parsed_alphabet(alphabet_values):
    global _ALPHABET_CACHE
    ident, length, cached = _ALPHABET_CACHE
    if id(alphabet_values) == ident and len(alphabet_values) == length:
        return cached
    parsed = [number(v) for v in alphabet_values]
    _ALPHABET_CACHE = (id(alphabet_values), len(alphabet_values), parsed)
    return parsed


def _view_key(view, features):
    if isinstance(features, _PreparedFeatures):
        return "|".join(features.get(name, "0") for name in view["features"])
    return "|".join(str(number(features.get(name, 0))) for name in view["features"])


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


def _program_pred(program, features, size, alphabet_values=None):
    return _program_pred_uncached(program, features, size, alphabet_values)


def _program_pred_uncached(program, features, size, alphabet_values=None):
    inputs = (features.vm_inputs if isinstance(features, _PreparedFeatures)
              else {f"feat.{name}": number(value) for name, value in features.items()})
    status, outputs = execute_output(program["code"], inputs, fuel=128, capacity=64)
    if status != "Done" or "value" not in outputs:
        return None
    try:
        raw = outputs["value"]
        if alphabet_values:
            parsed_alpha = _parsed_alphabet(alphabet_values)
            return min(range(len(parsed_alpha)),
                       key=lambda index: abs(parsed_alpha[index] - raw))
        return int(raw) % size if size else None
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def _eval_subset(sub, updates):
    """Weight-sampled compute budget for this heartbeat (resource scheduling).
    Returns (programs, normalized_weights). Exact when population <= budget."""
    programs = sub["programs"]
    if len(programs) <= PROGRAM_EVAL_BUDGET:
        return programs, [float(p["weight"]) for p in programs]
    rng = random.Random((int(sub.get("seed", 0)) * 1000003 + int(updates)) & 0xFFFFFFFF)
    weights = [max(0.0, float(p["weight"])) for p in programs]
    if math.fsum(weights) <= 0:
        pick = rng.sample(programs, PROGRAM_EVAL_BUDGET)
        return pick, [1.0 / len(pick)] * len(pick)
    picked = rng.choices(programs, weights=weights, k=PROGRAM_EVAL_BUDGET)
    combined, order = {}, []
    for p in picked:
        if id(p) not in combined:
            combined[id(p)] = 0.0
            order.append(p)
        combined[id(p)] += float(p["weight"])
    total = math.fsum(combined.values())
    return order, [combined[id(p)] / total for p in order]


def _predict_sub(state, sub, size, alphabet_values, features, *,
                 programs=None, program_predictions=None, program_weights=None,
                 view_distributions=None, p_unknown=None):
    if size <= 0:
        return []
    if p_unknown is None:
        p_unknown = _p_unknown(sub, size)
    progs = programs if programs is not None else sub["programs"]
    if program_predictions is None:
        program_predictions = [_program_pred(program, features, size, alphabet_values)
                               for program in progs]
    if program_weights is None:
        program_weights = [float(program["weight"]) for program in progs]
    epsilon = float(state["epsilon"])
    total = float(sub["unknown"]["weight"])
    out = [total * value for value in p_unknown]
    retrieval = state.get("retrieval")
    limit, sharp = _retrieval_limit(retrieval), _retrieval_sharp(retrieval)
    views = _view_items(sub)
    if limit is not None and limit < len(views):
        views = sorted(views, key=lambda pair: (-float(pair[1]["weight"]), pair[0]))[:limit]
    for name, view in views:
        weight = float(view["weight"])
        if sharp != 1.0:
            weight = weight ** sharp if weight > 0 else 0.0
        total += weight
        distribution = (view_distributions[name] if view_distributions is not None
                        else _p_view(state, sub, view, features, p_unknown))
        for index, value in enumerate(distribution):
            out[index] += weight * value
    for program, pred, weight in zip(progs, program_predictions, program_weights):
        total += weight
        # An unusable hypothesis contributes unknown, not missing mass.
        background = epsilon if pred is not None else 1.0
        for index, value in enumerate(p_unknown):
            out[index] += weight * background * value
        if pred is not None:
            out[pred] += weight * (1 - epsilon)
    return [value / total for value in out] if total > 0 else p_unknown


class ExperienceProgramError(ValueError):
    """An installed program failed; it is never replaced by a hidden learner."""


def program_inputs(state, mode, features, *, target=-1, phase=0, policy=None) -> dict:
    item = state["modes"].get(mode)
    if item is None:
        item = _new_mode(_numeric_mode(mode))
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


def _run_experience_program(state, mode, features, *, target=-1, phase=0,
                            policy=None, refs=None):
    item = state["modes"].get(mode)
    if item is None:
        item = _new_mode(_numeric_mode(mode))
    try:
        inputs = program_inputs(state, mode, features, target=target, phase=phase,
                                policy=policy)
        result = execute(state["program"], inputs,
                         memory=state.get("program_memory", {}),
                         fuel=int(state["program_fuel"]),
                         capacity=int(state["program_capacity"]), refs=refs)
        if result.status != "Done":
            raise ExperienceProgramError(f"experience program returned {result.status}")
        outputs = result.outputs
        has_masses = False
        for name, value in outputs.items():
            key = name[2:] if name.startswith("p.") else name
            if name.startswith("p.") or key.isdecimal():
                has_masses = True
                if not key.isdecimal() or not 0 <= int(key) < item["size"]:
                    raise ExperienceProgramError("experience probability index outside alphabet")
                if number(value) < 0:
                    raise ExperienceProgramError("experience program emitted negative probability mass")
        masses = [number(outputs.get(f"p.{index}", outputs.get(str(index), "0")))
                  for index in range(item["size"])]
        total = sum(masses)
        if total <= 0 and (has_masses or (not phase and item["size"])):
            raise ExperienceProgramError("experience program emitted no positive probability mass")
        distribution = [float(value / total) for value in masses] if total > 0 else []
        if phase:
            # The VM owns its result memory; phase 0 never publishes stores.
            state["program_memory"] = dict(result.state["memory"])
        return distribution
    except ExperienceProgramError:
        raise
    except (ValueError, KeyError, IndexError, OverflowError, TypeError, ZeroDivisionError) as exc:
        raise ExperienceProgramError(f"invalid experience program: {exc}") from exc


def predict(state, mode, features, *, refs=None):
    """Read-only categorical prediction; an unseen numeric alphabet is empty."""
    if state.get("program") is not None:
        return _run_experience_program(state, mode, features, refs=refs)
    item = state["modes"].get(mode)
    if item is None:
        size = 0 if _numeric_mode(mode) else BYTE_ALPHABET
        return [1.0 / size] * size if size else []
    sub = item["submodels"].get(_signature(features))
    if sub is None:
        size = item["size"]
        return [1.0 / size] * size if size else []
    subset, subset_weights = _eval_subset(sub, sub["updates"])
    return _predict_sub(state, sub, item["size"], item.get("alphabet_values"),
                        _PreparedFeatures(features), programs=subset,
                        program_weights=subset_weights)


def prediction_bits(state, mode, target, features, *, refs=None) -> float | str:
    """Read-only surprise; a target outside the declared support has zero mass."""
    distribution = predict(state, mode, features, refs=refs)
    item = state["modes"].get(mode)
    if _numeric_mode(mode) or (item is not None and item["kind"] == "scores"):
        text = str(number(target))
        alphabet = item["alphabet"] if item is not None else []
        if text not in alphabet:
            return "inf"
        index = alphabet.index(text)
    else:
        index = int(number(target)) % BYTE_ALPHABET
    return _bits(distribution[index] if index < len(distribution) else 0.0)


def _add_view(state, sub, feature_names, policy=None):
    existing = {tuple(view["features"]) for _, view in _view_items(sub)}
    group_total = sum(float(view["weight"]) for _, view in _view_items(sub))
    feature_names = sorted(feature_names)

    def add(names, strength):
        key = tuple(names)
        limit = state.get("max_views")
        if key in existing or (limit is not None and len(sub["views"]) >= limit):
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


def _program_constants(sub, size):
    constants = dict.fromkeys(range(min(8, max(1, size))))
    constants.update((value, None) for value in sorted(int(key) for key in sub.get("targets", {})))
    return list(constants)


def _seed_programs(state, sub, feature_names, size, policy=None):
    """Offer a few grammar positions; the persisted cursor eventually visits all.

    This is a birth work quantum, not a population limit. No feature suffix,
    hand-built circuit, or prefix of feature names receives special treatment.
    """
    strength = _form_value(policy, "seed")
    if strength <= 0:
        return
    names = sorted(feature_names)
    constants = _program_constants(sub, size)
    ops = list(OPS)
    for _ in range(max(1, int(4 * min(1.0, strength)))):
        cursor = int(sub.get("grammar_cursor", 0))
        sub["grammar_cursor"] = cursor + 1
        family, position = cursor % 4, cursor // 4
        if family == 1:
            expr = ["const", constants[position % len(constants)]]
        elif not names:
            continue
        elif family == 0:
            expr = ["in", names[position % len(names)]]
        elif family == 2:
            pair = position // len(ops)
            left, right = names[(pair // len(names)) % len(names)], names[pair % len(names)]
            expr = ["op", ops[position % len(ops)], ["in", left], ["in", right]]
        else:
            left, right = names[(position // len(names)) % len(names)], names[position % len(names)]
            expr = ["if", ["lt", ["in", left], ["in", right]], ["in", left], ["in", right]]
        _add_program(state, sub, expr, size, policy=policy)


def _add_program(state, sub, expr, size, group_mass=None, *, policy=None):
    if any(program["expr"] == expr for program in sub["programs"]):
        return False
    try:
        code = _compile(expr, max(1, size))
    except (ValueError, KeyError, IndexError, TypeError):
        return False
    limit = state.get("max_programs")
    if limit is not None and len(sub["programs"]) >= limit:
        # A concrete birth needs a slot under an explicit resource bound. Never
        # silently freeze the bounded population or replace a vetoed resident.
        candidates = sorted((_program_score(program), i, None, None, None,
                             float(program["weight"]), int(program.get("prequential_count", 0)))
                            for i, program in enumerate(sub["programs"]))
        approved = _approved_or_raise(candidates, len(sub["programs"]) + 1 - limit, policy)
        for i in sorted(approved, reverse=True):
            _forget_program(state, sub, sub["programs"][i])
    count = len(sub["programs"])
    total = math.fsum(float(program["weight"]) for program in sub["programs"])
    if total > 0 and group_mass is None:
        shared = total / (count + 1)
        for program in sub["programs"]:
            program["weight"] = float(program["weight"]) * count / (count + 1)
    else:
        available = float(sub["unknown"]["weight"])
        shared = min(available, max(0.0, float(group_mass)) / (count + 1)
                     if group_mass is not None else available / 4)
        sub["unknown"]["weight"] = available - shared
    sub["programs"].append({"expr": copy.deepcopy(expr), "code": code,
                            "weight": shared, "complexity": _complexity(expr),
                            "born_at": int(sub["updates"]),
                            "prequential_log_score": 0.0, "prequential_count": 0,
                            "prequential_baseline": 0.0, "prequential_invalid": 0})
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


def _program_score(program):
    count = int(program.get("prequential_count", 0))
    # Newborns have no evidence; ranking does not manufacture a historical score.
    return float(program.get("prequential_log_score", 0.0)) / count if count else 0.0


def _program_excess(program):
    """Mean log-score advantage over the unknown background on the same future
    observations. Negative = the hypothesis is worse than admitting ignorance;
    all-invalid = it never produced a usable prediction. Both are real measured
    burden, not a normalized-share threshold (no implicit population cap)."""
    count = int(program.get("prequential_count", 0))
    if not count:
        return 0.0
    score = float(program.get("prequential_log_score", 0.0))
    baseline = float(program.get("prequential_baseline", 0.0))
    return (score - baseline) / count


def _forget_burdensome_programs(state, sub, policy):
    """Contribution-gated forgetting (BIO law 4 / F4): after a young window,
    hypotheses measurably worse than the unknown background, or never usable,
    are proposed for removal through the SAME approval interface as every other
    deletion. A veto keeps them; no fixed count cap is introduced."""
    grace = max(1, int(state.get("refresh", 64)))
    candidates = []
    for i, program in enumerate(sub["programs"]):
        count = int(program.get("prequential_count", 0))
        if count < grace:
            continue  # young window: not yet judged
        dead = int(program.get("prequential_invalid", 0)) >= count
        excess = _program_excess(program)
        if dead or excess < 0.0:
            candidates.append((excess, ("programs", i), None, None, None, excess, count))
    if not candidates:
        return
    plan = _plan_forgetting(sorted(candidates), len(candidates), policy)
    if plan["status"] in ("failed", "insufficient"):
        return  # the core's memory rule vetoed; residents stay
    approved = {identity[1] for identity in plan["approved"]}
    for i in sorted(approved, reverse=True):
        _forget_program(state, sub, sub["programs"][i])


def _consolidate_programs(state, sub, size):
    """Knowledge compression, not a population cap: hypotheses that are
    behaviourally identical on a deterministic probe set are merged (weights
    summed into the survivor). Function is preserved; the population collapses
    to the behaviour-distinct set, so per-step cost stops growing with history."""
    programs = sub["programs"]
    if len(programs) <= 1:
        return 0
    names = sorted(sub.get("feature_names", []))[:12]
    if not names:
        return 0
    probes = []
    for mask in range(8):
        probes.append({name: (1.0 if (mask >> (i % 3)) & 1 else -1.0)
                       for i, name in enumerate(names)})
    groups = {}
    for program in programs:
        signature = tuple(_program_pred(program, probe, max(1, int(size)), None)
                          for probe in probes)
        groups.setdefault(signature, []).append(program)
    merged = 0
    kept = []
    for signature, members in groups.items():
        if len(members) == 1:
            kept.append(members[0])
            continue
        survivor = max(members, key=lambda p: float(p["weight"]))
        survivor["weight"] = math.fsum(float(p["weight"]) for p in members)
        kept.append(survivor)
        merged += len(members) - 1
    if merged:
        sub["programs"] = kept
        _weights_normalize(sub)
        state["merge_count"] = int(state.get("merge_count", 0)) + merged
        state["program_merges"] = int(state.get("program_merges", 0)) + merged
    return merged


def _refresh_programs(state, sub, feature_names, size, alphabet_values, policy=None):
    """Select parents by their future-observation mean log score, without replay.

    Selection is not deletion by share; only measured burden (worse than the
    unknown background, or never usable) past the young window is proposed for
    approved forgetting, plus explicit resource bounds.
    """
    _consolidate_programs(state, sub, size)
    _forget_burdensome_programs(state, sub, policy)
    strength = _form_value(policy, "seed")
    if strength <= 0:
        return
    ranked = sorted((program for program in sub["programs"]
                     if int(program.get("prequential_count", 0)) > 0),
                    key=_program_score, reverse=True)
    parents = ranked[:max(1, (len(ranked) + 1) // 2)]
    _seed_programs(state, sub, feature_names, size, policy)
    if not parents:
        return
    rng = random.Random(sub["seed"])
    sub["seed"] = int(sub["seed"]) + 1
    constants = _program_constants(sub, size)
    names = sorted(feature_names)
    for _ in range(max(1, int(2 * min(1.0, strength)))):
        base = rng.choice(parents)["expr"]
        if rng.random() < 0.4:
            expr = ["op", rng.choice(list(OPS)), base, rng.choice(parents)["expr"]]
        else:
            expr = _mutate(base, names, constants, rng)
        _add_program(state, sub, expr, size, policy=policy)


def _owned_submodel(previous, *, aliases=False):
    """Detach the containers changed by experience writers, keeping history."""
    sub = dict(previous)
    sub["unknown"] = dict(previous["unknown"])
    sub["unknown"]["counts"] = dict(previous["unknown"]["counts"])
    sub["views"] = {name: dict(view, keys=dict(view["keys"]))
                    for name, view in previous["views"].items()}
    if aliases:
        for view in sub["views"].values():
            if "aliases" in view:
                view["aliases"] = dict(view["aliases"])
    sub["programs"] = [dict(program) for program in previous["programs"]]
    return sub


def _own_population(state, *, aliases=False):
    """Detach for explicit population-wide merge/compaction, never history."""
    state["modes"] = {
        mode: dict(item, submodels={signature: _owned_submodel(sub, aliases=aliases)
                                    for signature, sub in item["submodels"].items()})
        for mode, item in state["modes"].items()
    }


def _prepare_observation(state, mode, features):
    """Own only this mode/submodel's changed containers, not history or code."""
    prepared = dict(state)
    prepared["modes"] = dict(state["modes"])
    if mode in state["modes"]:
        prepared["modes"][mode] = dict(state["modes"][mode])
    item = _ensure_mode(prepared, mode, scores=_numeric_mode(mode))
    if state.get("program") is not None:
        return prepared
    item["submodels"] = dict(item["submodels"])
    signature = _signature(features)
    previous = item["submodels"].get(signature)
    if previous is None:
        _submodel(prepared, mode, features)
        return prepared
    sub = _owned_submodel(previous)
    if "targets" not in sub:
        # Existing count support is sufficient; never replay an older buffer.
        sub["targets"] = {key: int(key) for key in sub["unknown"]["counts"]}
    item["submodels"][signature] = sub
    return prepared


def _approved_or_raise(candidates, needed, policy):
    plan = _plan_forgetting(candidates, needed, policy)
    if plan["status"] in ("failed", "insufficient") or len(plan["approved"]) < needed:
        raise MemoryError(plan["error"] or "structural bound exceeded: forgetting denied")
    return plan["approved"][:needed]


def _prepare_buffer(state, mode, sub, entry, policy):
    limit = state.get("buffer_size")
    buffer = sub["buffer"]
    if limit is None or len(buffer) < limit:
        if isinstance(buffer, _History):
            sub["buffer"] = buffer.appended(entry)
            return None
        return buffer, entry
    needed = len(buffer) + 1 - limit
    signature = _signature(entry["features"])
    candidates = [(i, ("buffer", mode, signature, i), None, None, None, 0.0, 1)
                  for i in range(len(buffer) + 1)]
    approved = _approved_or_raise(candidates, needed, policy)
    removed = {identity[-1] for identity in approved}
    # A full list is built only for an actual approved, explicitly bounded trim.
    kept = [value for i, value in enumerate(buffer) if i not in removed]
    if len(buffer) not in removed:
        kept.append(entry)
    sub["buffer"] = kept
    _record_forgetting(state, len(removed), contexts=len(removed))
    return None


def _observe(state, mode, target_index, features, policy=None, *, refs=None):
    """Prepare one update on owned containers; return prediction and final append."""
    if isinstance(policy, dict) and any(name in policy for name in ("views", "sharp")):
        state["retrieval"] = dict(state.get("retrieval", DEFAULT_RETRIEVAL))
        for name in ("views", "sharp"):
            if name in policy:
                state["retrieval"][name] = _policy_value(policy, name)
    if state.get("program") is not None:
        distribution = _run_experience_program(state, mode, features, policy=policy, refs=refs)
        _run_experience_program(state, mode, features, target=target_index,
                                phase=1, policy=policy, refs=refs)
        state["updates"] = int(state["updates"]) + 1
        return distribution, None
    item, sub = _submodel(state, mode, features)
    if not 0 <= target_index < item["size"]:
        raise ValueError("target index outside alphabet")
    feature_names = sorted(features)
    p_unknown = _p_unknown(sub, item["size"])
    epsilon = float(state["epsilon"])
    alphabet_values = item.get("alphabet_values")
    views = {name: _p_view(state, sub, view, features, p_unknown)
             for name, view in _view_items(sub)}
    subset, subset_weights = _eval_subset(sub, sub["updates"])
    predictions = [_program_pred(program, features, item["size"], alphabet_values)
                   for program in subset]
    distribution = _predict_sub(state, sub, item["size"], alphabet_values, features,
                                programs=subset, program_predictions=predictions,
                                program_weights=subset_weights, view_distributions=views,
                                p_unknown=p_unknown)
    probabilities = [(sub["unknown"], p_unknown[target_index])]
    probabilities.extend((sub["views"][name], values[target_index])
                         for name, values in views.items())
    sampled = {id(program) for program in subset}
    mix_p = distribution[target_index] if target_index < len(distribution) else 0.0
    for program, pred in zip(subset, predictions):
        p = (p_unknown[target_index] if pred is None
             else ((1 - epsilon) if pred == target_index else 0)
             + epsilon * p_unknown[target_index])
        probabilities.append((program, p))
        count = int(program.get("prequential_count", 0))
        program.setdefault("born_at", int(sub["updates"]) - count)
        score = float(program.get("prequential_log_score", 0.0))
        score = score + math.log(p) if p > 0 else -math.inf
        program["prequential_log_score"] = score if math.isfinite(score) else "-inf"
        baseline = float(program.get("prequential_baseline", 0.0))
        base_p = p_unknown[target_index]
        baseline = baseline + math.log(base_p) if base_p > 0 else -math.inf
        program["prequential_baseline"] = baseline if math.isfinite(baseline) else "-inf"
        program["prequential_invalid"] = int(program.get("prequential_invalid", 0)) + int(pred is None)
        program["prequential_count"] = count + 1
    for holder, probability in probabilities:
        holder["weight"] = float(holder["weight"]) * probability
    # Mean-field likelihood for unsampled hypotheses keeps the mixture unbiased
    # in expectation under the per-heartbeat compute budget.
    for program in sub["programs"]:
        if id(program) not in sampled:
            program["weight"] = float(program["weight"]) * mix_p
    _weights_normalize(sub)
    _add_view(state, sub, feature_names, policy)
    symbol = str(target_index)
    sub["unknown"]["counts"][symbol] = int(sub["unknown"]["counts"].get(symbol, 0)) + 1
    sub["unknown"]["total"] = int(sub["unknown"]["total"]) + 1
    for _, view in _view_items(sub):
        key = _resolve_key(view, _view_key(view, features))
        counts = dict(view["keys"].get(key, {}))
        counts[symbol] = int(counts.get(symbol, 0)) + 1
        view["keys"][key] = counts
        view["total"] = int(view["total"]) + 1
    max_keys = state.get("max_keys")
    for name, view in _view_items(sub):
        if max_keys is None or len(view["keys"]) <= max_keys:
            continue
        candidates = _key_candidates(view, ("view_keys", mode, _signature(features), name))
        for identity in _approved_or_raise(candidates, len(view["keys"]) - max_keys, policy):
            _forget_view_key(state, sub, view, identity[-1])
    if symbol not in sub["targets"]:
        sub["targets"] = dict(sub["targets"])
        sub["targets"][symbol] = target_index
    sub["feature_names"] = feature_names
    sub["updates"] = int(sub["updates"]) + 1
    state["updates"] = int(state["updates"]) + 1
    # Birth happens after scoring this observation, so it cannot earn its answer.
    if sub["updates"] % state["refresh"] == 0:
        _refresh_programs(state, sub, feature_names, item["size"], alphabet_values, policy)
    elif not sub["programs"]:
        _seed_programs(state, sub, feature_names, item["size"], policy)
    pending = _prepare_buffer(state, mode, sub,
                              {"features": dict(features), "target": target_index}, policy)
    return distribution, pending


def _bits(probability):
    return -math.log2(float(probability)) if probability > 0 else "inf"


def _record_bits(state, bits):
    state["recent_bits"] = state.get("recent_bits", [])[-31:] + [bits]


def observe(state, mode, target, features, *, policy=None, refs=None):
    """Learn one real observation, preserving the public plain-dict interface.

    Validation, VM evaluation and bound approvals precede publication. Only
    touched dicts/rows are copied; the unbounded buffer is not scanned/copied.
    Domain failures and denied bounds leave the input model unchanged. Genuine
    MemoryError propagates (including in final append/publication): the caller
    must pause rather than retry/compact a possibly interrupted publication.
    External side effects of a supplied policy callback are not rolled back.
    """
    features = _PreparedFeatures(features)
    prepared = _prepare_observation(state, mode, features)
    index = _target_index(prepared, mode, target)
    try:
        distribution, pending = _observe(prepared, mode, index, features, policy, refs=refs)
    except ExperienceProgramError as exc:
        return {"target": index, "bits": None, "probability": None,
                "distribution": [], "status": "EXPERIENCE_PROGRAM_FAILED", "reason": str(exc)}
    probability = distribution[index] if index < len(distribution) else 0.0
    bits = _bits(probability)
    _record_bits(prepared, bits)
    result = {"target": index, "bits": bits, "probability": probability,
              "distribution": distribution, "status": "OBSERVED"}
    # Native buffers append here; sealed histories already prepared a private
    # bounded block. Neither copies lifetime history for normal observation.
    if pending is not None:
        buffer, entry = pending
        buffer.append(entry)
    state.update(prepared)
    return result
