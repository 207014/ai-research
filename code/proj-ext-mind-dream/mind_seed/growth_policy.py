"""The Core's growth-policy law (protocol §8/§9): trusted draw and cohort credit.

A pure numeric kernel and permanent CPU reference (§11): binary64, a fixed or
correctly rounded reduction (math.fsum), no platform substitution. The Core owns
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
"""

import math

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
