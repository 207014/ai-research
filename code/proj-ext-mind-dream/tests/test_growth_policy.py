"""Protocol §8/§9 growth-policy law: the pure kernel in mind_seed.growth_policy.

Every expected number is hand-computed from the published law (independent of
the kernel's reduction order), not re-derived by calling the kernel: softmax and
the eps-mixed conditional p, beta <= 1, the per-draw gradient and its bounds,
family aggregation, G = A * step * sum g_t (never /T), A == 0 strict no drift,
UNKNOWN applies nothing, and the norm cap as an execution contract.
"""

import math
import random

import pytest

from mind_seed import growth_policy as gp


def test_bounded_scales_only_vectors_longer_than_one():
    # ||[3,4]|| = 5 -> [.6,.8]; ||[.3,.4]|| = .5 is left as it is.
    assert gp.bounded([3.0, 4.0]) == pytest.approx([0.6, 0.8])
    assert gp.bounded([0.3, 0.4]) == [0.3, 0.4]
    assert gp.bounded([0.0, 0.0]) == [0.0, 0.0]


def test_softmax_exact_and_max_shift_stable():
    assert gp.softmax([0.0, 0.0]) == [0.5, 0.5]
    # exp(ln2)=2, exp(ln2)=2, exp(ln4)=4, total 8 -> [2/8, 2/8, 4/8].
    assert gp.softmax([math.log(2), math.log(2), math.log(4)]) == pytest.approx([0.25, 0.25, 0.5])
    assert gp.softmax([1000.0, 1000.0]) == [0.5, 0.5]
    # exp(-1000) underflows to 0 in binary64: a hard argmax, still normalized.
    assert gp.softmax([1000.0, 0.0]) == [1.0, 0.0]
    with pytest.raises(ValueError):
        gp.softmax([])


def test_mix_is_the_conditional_pool_probability():
    # q=[.25,.75], eps=.2, |pool|=2 -> floor .1; p=[.8*.25+.1, .8*.75+.1]=[.3,.7].
    assert gp.mix([0.25, 0.75], 0.2) == pytest.approx([0.3, 0.7])
    assert gp.mix([0.25, 0.75], 0.0) == [0.25, 0.75]
    assert gp.mix([0.25, 0.75], 1.0) == [0.5, 0.5]
    # A zero-q candidate still receives the exploration floor eps/|pool|.
    assert gp.mix([1.0, 0.0], 0.2) == pytest.approx([0.9, 0.1])
    with pytest.raises(ValueError):
        gp.mix([0.5, 0.5], 1.5)


def test_probabilities_score_family_bias_plus_feature_weights():
    # h=[0, ln3], w=0: scores [0, ln3] -> q=[1/4, 3/4]; eps=.2 -> p=[.3,.7].
    q, p = gp.probabilities([0.0, math.log(3)], [0.0], [0, 1], [[0.0], [0.0]], 0.2)
    assert q == pytest.approx([0.25, 0.75]) and p == pytest.approx([0.3, 0.7])
    # h=0, w=[ln3, 0], onehot features: scores [ln3, 0] -> q=[3/4, 1/4].
    q2, _ = gp.probabilities([0.0, 0.0], [math.log(3), 0.0], [0, 1],
                             [[1.0, 0.0], [0.0, 1.0]], 0.0)
    assert q2 == pytest.approx([0.75, 0.25])
    with pytest.raises(ValueError):
        gp.probabilities([0.0], [0.0], [0, 0], [[0.0]], 0.0)
    with pytest.raises(ValueError):
        gp.probabilities([0.0], [0.0, 0.0], [0], [[0.0]], 0.0)


def test_draw_inverse_cdf_and_positive_fallback():
    # p=[.3,.7]: [0,.3) -> 0, [.3,1) -> 1.
    assert gp.draw([0.3, 0.7], 0.0) == 0
    assert gp.draw([0.3, 0.7], 0.29) == 0
    assert gp.draw([0.3, 0.7], 0.3) == 1
    assert gp.draw([0.3, 0.7], 0.999) == 1
    # A key past a rounded cumulative sum lands on the last candidate with p > 0,
    # never on a zero-probability one.
    assert gp.draw([0.6, 0.0], 0.7) == 0
    with pytest.raises(ValueError):
        gp.draw([0.5, 0.5], 1.0)


def test_draw_gradient_exact_two_candidate_onehot_features():
    # q=p=[.5,.5], eps=.5 -> beta=.5*.5/.5=.5. E_q phi=[.5,.5].
    # chosen 0: g_w=.5*([1,0]-[.5,.5])=[.25,-.25]; g_h the same (own families).
    q = p = [0.5, 0.5]
    phi = [[1.0, 0.0], [0.0, 1.0]]
    g_h, g_w = gp.draw_gradient(q, p, 0, phi, [0, 1], 2, 0.5)
    assert g_w == [0.25, -0.25] and g_h == [0.25, -0.25]
    # Whole block sqrt(4 * .0625) = .5 <= 2 sqrt 2.
    assert gp.block_norm(g_h, g_w) == pytest.approx(0.5)
    assert gp.draw_gradient(q, p, 1, phi, [0, 1], 2, 0.5) == ([-0.25, 0.25], [-0.25, 0.25])


def test_draw_gradient_importance_weight_is_below_one():
    # q=[.25,.75], eps=.2 -> p=[.3,.7]; chosen 0: beta=.8*.25/.3=2/3.
    # E_q phi=[.25,.75] -> g_w=2/3*[.75,-.75]=[.5,-.5].
    g_h, g_w = gp.draw_gradient([0.25, 0.75], [0.3, 0.7], 0,
                                [[1.0, 0.0], [0.0, 1.0]], [0, 1], 2, 0.2)
    assert g_w == pytest.approx([0.5, -0.5]) and g_h == pytest.approx([0.5, -0.5])
    with pytest.raises(ValueError):
        gp.draw_gradient([0.5, 0.5], [0.5, 0.0], 1, [[0.0], [0.0]], [0, 0], 1, 0.0)


def test_draw_gradient_family_aggregation_not_per_candidate_onehot():
    # families=[0,0,1], q=[.2,.3,.5], eps=0 -> beta=1, q_family=[.5,.5].
    q = [0.2, 0.3, 0.5]
    phi = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    assert gp.draw_gradient(q, q, 0, phi, [0, 0, 1], 2, 0.0)[0] == pytest.approx([0.5, -0.5])
    # A sibling in family 0 shares the same family gradient.
    assert gp.draw_gradient(q, q, 1, phi, [0, 0, 1], 2, 0.0)[0] == pytest.approx([0.5, -0.5])
    assert gp.draw_gradient(q, q, 2, phi, [0, 0, 1], 2, 0.0)[0] == pytest.approx([-0.5, 0.5])


def test_cohort_update_is_A_times_step_times_sum_never_over_T():
    two = [([0.25, -0.25], [0.25, -0.25])] * 2
    # sum=[.5,-.5]; A=2, step=1 -> [1,-1] (NOT divided by T=2).
    sum_h, sum_w, update, clipped = gp.cohort_update(
        two, 2.0, num_families=2, feature_dim=2, step=1.0, cap=10.0)
    assert sum_h == [0.5, -0.5] and sum_w == [0.5, -0.5]
    assert update == ([1.0, -1.0], [1.0, -1.0]) and clipped is False
    # step .5 halves it.
    assert gp.cohort_update(two, 2.0, num_families=2, feature_dim=2,
                            step=0.5, cap=10.0)[2] == ([0.5, -0.5], [0.5, -0.5])


def test_cohort_update_zero_unknown_and_cap():
    two = [([0.25, -0.25], [0.25, -0.25])] * 2
    # A == 0: an exactly zero update.
    _, _, zero, clipped = gp.cohort_update(two, 0.0, num_families=2, feature_dim=2,
                                           step=1.0, cap=10.0)
    assert not any(zero[0]) and not any(zero[1]) and clipped is False
    # UNKNOWN: sums are still receipted, no update exists.
    sum_h, _, none, _ = gp.cohort_update(two, None, num_families=2, feature_dim=2,
                                         step=1.0, cap=10.0)
    assert none is None and sum_h == [0.5, -0.5]
    # A=2: block [1,-1,1,-1] has norm 2; cap 1 scales by .5.
    _, _, capped, clipped = gp.cohort_update(two, 2.0, num_families=2, feature_dim=2,
                                             step=1.0, cap=1.0)
    assert clipped is True
    assert capped[0] == pytest.approx([0.5, -0.5]) and capped[1] == pytest.approx([0.5, -0.5])


def test_cohort_sum_is_correctly_rounded_and_order_free():
    # 1e16 + 1 rounds back to 1e16 left to right; the exact sum is 1.
    grads = [([1e16], [0.0]), ([1.0], [0.0]), ([-1e16], [0.0])]
    forward = gp.cohort_update(grads, None, num_families=1, feature_dim=1, step=1.0, cap=1.0)
    backward = gp.cohort_update(grads[::-1], None, num_families=1, feature_dim=1,
                                step=1.0, cap=1.0)
    assert forward[0] == [1.0] and backward[0] == [1.0]


def test_per_draw_and_cohort_bounds_hold_over_seeded_pools():
    rng = random.Random(20261114)
    for _ in range(200):
        n, dim = rng.randint(2, 6), rng.randint(1, 5)
        nf = rng.randint(1, n)
        eps = rng.uniform(0.0, 0.5)
        families = [rng.randrange(nf) for _ in range(n)]
        features = [gp.bounded([rng.uniform(-2, 2) for _ in range(dim)]) for _ in range(n)]
        q, p = gp.probabilities([rng.uniform(-5, 5) for _ in range(nf)],
                                [rng.uniform(-5, 5) for _ in range(dim)], families, features, eps)
        g_h, g_w = gp.draw_gradient(q, p, rng.randrange(n), features, families, nf, eps)
        assert math.sqrt(math.fsum(v * v for v in g_w)) <= gp.DRAW_HALF_BOUND + 1e-12
        assert math.sqrt(math.fsum(v * v for v in g_h)) <= gp.DRAW_HALF_BOUND + 1e-12
        assert gp.block_norm(g_h, g_w) <= gp.DRAW_BLOCK_BOUND + 1e-12
    advantage, T = 1.5, 5
    grads = []
    for t in range(T):
        q, p = gp.probabilities([0.1 * t, 0.2, -0.3], [0.0] * 3, [0, 1, 2],
                                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.1)
        grads.append(gp.draw_gradient(q, p, t % 3, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                                    [0.0, 0.0, 1.0]], [0, 1, 2], 3, 0.1))
    _, _, (g_h, g_w), _ = gp.cohort_update(grads, advantage, num_families=3, feature_dim=3,
                                           step=1.0, cap=1e9)
    assert math.sqrt(math.fsum(v * v for v in g_w)) <= 2 * T * abs(advantage) + 1e-12
    assert gp.block_norm(g_h, g_w) <= gp.DRAW_BLOCK_BOUND * T * abs(advantage) + 1e-12
