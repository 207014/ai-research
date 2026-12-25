"""The seed's growth-policy law (protocol §8/§9): trusted draw and cohort credit.

A pure numeric kernel and permanent CPU reference (§11): binary64, a fixed or
correctly rounded reduction (math.fsum), no platform substitution. The core owns
the policy state (growth_state["policy"]: uid, revision, h per growth category,
w per feature) and computes the features; this module states only the law:

  s(c)  = h[family(c)] + w . phi(c),            ||phi(c)|| <= 1
  q     = softmax(s)
  p(c)  = (1 - eps) q(c) + eps / |pool|          conditional on the pool
  beta  = (1 - eps) q(chosen) / p(chosen) <= 1
  g_w   = beta (phi(chosen) - E_q phi)           ||g_w|| <= 2
  g_h   = beta (onehot(family(chosen)) - q_fam)  ||g_h|| <= 2, block <= 2 sqrt 2
  G     = A * step * sum_t g_t                   never divided by the draw count
  A == 0 leaves the policy exactly unchanged; A None (UNKNOWN) applies nothing.

The norm cap is an execution contract; a clipped estimate is not claimed unbiased.
The position codec below identifies the core's full rewrite grammar; it does not
provide a second proposal generator. Imports only stdlib.
"""

import math
from collections.abc import Mapping

DRAW_HALF_BOUND = 2.0
DRAW_BLOCK_BOUND = 2.0 * math.sqrt(2.0)


def bounded(raw):
    """phi = raw / max(1, ||raw||): ||phi|| <= 1 without inflating small vectors."""
    norm = math.sqrt(math.fsum(v * v for v in raw))
    return [float(v) / norm for v in raw] if norm > 1.0 else [float(v) for v in raw]


def softmax(scores):
    """q = softmax(s), max-shifted; an empty pool has no conditional probability."""
    if not scores:
        raise ValueError("growth pool is empty")
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = math.fsum(exps)
    return [e / total for e in exps]


def mix(q, eps):
    """p(c|pool) = (1 - eps) q(c) + eps/|pool|."""
    if not 0.0 <= eps <= 1.0:
        raise ValueError("pool exploration must be in [0,1]")
    floor = eps / len(q)
    return [(1.0 - eps) * qc + floor for qc in q]


def probabilities(h, w, families, features, eps):
    """(q, p) of a scored pool: s = h[family] + w . phi for every candidate."""
    if len(families) != len(features):
        raise ValueError("pool families and features differ in length")
    scores = []
    for family, phi in zip(families, features):
        if len(phi) != len(w):
            raise ValueError("feature dimension differs from the policy")
        scores.append(h[family] + math.fsum(wk * xk for wk, xk in zip(w, phi)))
    q = softmax(scores)
    return q, mix(q, eps)


def draw(p, unit):
    """Inverse-CDF draw of one index under p with a key in [0, 1).

    A key past the rounded cumulative sum falls to the last candidate that has
    probability, so the chosen draw always has p > 0.
    """
    if not 0.0 <= unit < 1.0:
        raise ValueError("draw key must be in [0,1)")
    cumulative = 0.0
    for index, probability in enumerate(p):
        cumulative += probability
        if unit < cumulative:
            return index
    return max(index for index, probability in enumerate(p) if probability > 0.0)


def draw_gradient(q, p, chosen, features, families, num_families, eps):
    """One real draw's (g_h, g_w) before the cohort return (§9)."""
    if not 0 <= chosen < len(q) or p[chosen] <= 0.0:
        raise ValueError("chosen candidate is outside the pool or has no probability")
    # beta <= 1 holds exactly in reals; min() only absorbs rounding at eps = 0.
    beta = min(1.0, (1.0 - eps) * q[chosen] / p[chosen])
    dim = len(features[chosen])
    mean = [math.fsum(q[c] * features[c][k] for c in range(len(q))) for k in range(dim)]
    g_w = [beta * (features[chosen][k] - mean[k]) for k in range(dim)]
    mass = [0.0] * num_families
    for c, qc in enumerate(q):
        mass[families[c]] += qc
    g_h = [beta * ((1.0 if f == families[chosen] else 0.0) - mass[f])
           for f in range(num_families)]
    return g_h, g_w


def block_norm(g_h, g_w):
    return math.sqrt(math.fsum(v * v for v in g_h) + math.fsum(v * v for v in g_w))


def cohort_update(gradients, advantage, *, num_families, feature_dim, step, cap):
    """Sum of a cohort's draw gradients and its one bounded update.

    Returns (sum_h, sum_w, update, clipped) where update is (g_h, g_w), or None
    when the advantage is UNKNOWN. Sums are correctly rounded (fsum), so the
    result does not depend on draw order.
    """
    sum_h = [math.fsum(g_h[f] for g_h, _ in gradients) for f in range(num_families)]
    sum_w = [math.fsum(g_w[k] for _, g_w in gradients) for k in range(feature_dim)]
    if advantage is None:
        return sum_h, sum_w, None, False
    scale = float(advantage) * step
    g_h = [scale * v for v in sum_h]
    g_w = [scale * v for v in sum_w]
    norm = block_norm(g_h, g_w)
    if norm <= cap:
        return sum_h, sum_w, (g_h, g_w), False
    factor = cap / norm
    return sum_h, sum_w, ([v * factor for v in g_h], [v * factor for v in g_w]), True


# ── Stable positions for the core's one full rewrite grammar ──────────────────

def _node_uid(core, index):
    """Resolve an execution index without mistaking it for a persistent UID."""
    if core is None or type(index) is not int or not 0 <= index < core.node_count:
        raise ValueError("position refers to an absent node")
    return core.nodes[index].uid


def _operation_position(operation, core):
    if not isinstance(operation, Mapping):
        return None
    try:
        kind = operation.get("op")
        if kind == "parameter":
            field, key = operation["field"], operation["key"]
            if field in ("nodes", "edges"):
                if type(key) is not int or key < 0:
                    return None
                if core is not None and not any(item.uid == key for item in getattr(core, field)):
                    return None
                return ("parameter", field, key, "bias" if field == "nodes" else "weight")
            if field not in ("prediction_bias", "input_weights", "gate_weights",
                             "prediction_weights", "observation_effects",
                             "action_effects", "conditional_effects"):
                return None
            if not isinstance(key, str):
                return None
            target = getattr(core, field)[key] if core is not None else None
            if field == "prediction_bias":
                return ("parameter", field, key)
            if field in ("input_weights", "gate_weights", "prediction_weights"):
                index = operation["index"]
                uid = _node_uid(core, index)
                target[index]  # A node alone does not establish a parameter slot.
                return ("parameter", field, key, uid)
            source = operation["source"]
            if not isinstance(source, str):
                return None
            if core is not None:
                target = target[source]
            if field == "conditional_effects":
                index = operation["index"]
                uid = _node_uid(core, index)
                target[index]
                return ("parameter", field, key, source, uid)
            return ("parameter", field, key, source)
        if kind in ("connect", "disconnect"):
            return (kind, _node_uid(core, operation["source"]),
                    _node_uid(core, operation["target"]))
        if kind == "add_node":
            parent = operation.get("parent")
            if "parent" not in operation:
                if core is None or not core.node_count:
                    return None
                parent = core.rewrite_count % core.node_count
            return (kind, _node_uid(core, parent))
        if kind in ("delete_node", "program"):
            return (kind, _node_uid(core, operation["node"]))
        if kind == "learning_program":
            return (kind,)
        address_field = {"rule": "name", "memory": "key", "experience": "field",
                         "learning": "field"}.get(kind)
        if address_field is not None:
            address = operation[address_field]
            if isinstance(address, str) and address:
                return (kind, address)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        # Unknown/malformed addresses never fall back to a different live seat.
        return None
    return None


def operation_positions(proposal, core=None):
    """Return one stable position (or explicit None) per operation, in order.

    Accept a RewriteProposal, an operation list/tuple, or a single operation dict.
    Resolve dense indices against the proposal's birth core BEFORE applying it;
    callers must retain the resulting UIDs for settlement after graph edits.
    An invalid/empty proposal yields []; an unknown operation retains its None
    entry so a joint bundle cannot conceal an unrecognized local edit.
    """
    operations = getattr(proposal, "operations", proposal)
    if isinstance(operations, Mapping):
        operations = [operations]
    if not isinstance(operations, (list, tuple)):
        return []
    return [_operation_position(operation, core) for operation in operations]


def extract_position_from_proposal(proposal, core=None):
    """Return a single UID seat or ('joint', tuple(per_operation_positions)).

    Parameter seats are ('parameter', *core._parameter_descriptors()[slot]).
    Other seats start with their exact operation name, separating connect from
    disconnect and add_node from delete_node. Nested positions contain tuples
    only; SeatRegistry restores them recursively after JSON serialization.
    Empty proposals and bundles containing unknown positions return None.
    """
    positions = operation_positions(proposal, core)
    if not positions or any(position is None for position in positions):
        return None
    return positions[0] if len(positions) == 1 else ("joint", tuple(positions))
