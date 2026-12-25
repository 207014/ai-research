"""Protocol §8/§9 growth policy integrated in the Core and the cohort verdict.

The policy is Core state (growth_state["policy"]), born uniform and materialized
with a stable UID at the first draw. These gates prove: a pool of one is exactly
the deterministic generator path; pool and features never read the policy
(source exclusion); a draw records the trusted accounting fields; settlement is
G = A * step * sum g_t with step/cap fixed at the cohort's first draw, A == 0 no
drift, UNKNOWN no update, stale or tampered draws refused; the policy
round-trips; and the runtime credits every real cohort draw exactly once at the
verdict (KEEP to live, REJECT to the same-source baseline, PAUSED UNKNOWN) while
an IDLE filtered draw is typed UNKNOWN. Restricted measurement, not a subject run.
"""

import copy

import pytest

from mind_seed.core import GROWTH_CATEGORIES, POLICY_FEATURES, CoreConfig, SeedCore
from mind_seed.gate import BirthSpec
from mind_seed.organ import ToySignalOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import thaw_json

LEARNING = GROWTH_CATEGORIES.index("learning")
PROGRAM = GROWTH_CATEGORIES.index("program")


def _core(**over):
    config = dict(initial_nodes=2, initial_edges=1, exploration=0)
    config.update(over)
    return SeedCore(CoreConfig(**config))


def _record(policy, *, chosen=0, step=0.5, cap=10.0, p_selected=0.5, revision=None):
    """A two-candidate draw with onehot features under a zero policy, eps 0."""
    phi = [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]]
    return {"draw_id": f"d{chosen}{step}", "source_uid": policy["uid"],
            "source_revision": policy["revision"] if revision is None else revision,
            "families": [0, 1], "features": phi, "exploration": 0.0,
            "step": step, "cap": cap, "chosen": chosen, "p_selected": p_selected,
            "status": "installed"}


def test_born_policy_is_absent_then_materialized_at_the_first_draw():
    core = _core()
    assert "policy" not in core.state_dict().get("growth_state", {})
    next_uid = core.state_dict()["next_uid"]
    _, draw = core.draw_rewrite(2)
    policy = core.growth_state["policy"]
    assert policy == {"uid": next_uid, "revision": 0,
                      "h": [0.0] * len(GROWTH_CATEGORIES), "w": [0.0] * len(POLICY_FEATURES)}
    assert draw["source_uid"] == next_uid and draw["source_revision"] == 0
    assert core.state_dict()["next_uid"] == next_uid + 1


def test_pool_of_one_is_the_deterministic_generator_path():
    a, b = _core(), _core()
    proposal, draw = a.draw_rewrite(1)
    assert proposal.operations == b.next_rewrite(None).operations
    assert draw["chosen"] == 0 and draw["p_selected"] == 1.0
    assert proposal.base_digest == a.state_digest()


def test_draw_records_the_trusted_accounting_fields():
    core = _core(exploration=0.4)
    _, draw = core.draw_rewrite(2)
    # The born generator offers the learning slot then a program mutation.
    assert draw["families"] == [LEARNING, PROGRAM] and draw["pool_size"] == 2
    assert draw["cursor"] == [0, 2] and core.search_cursor == 2
    # Zero policy: q = [.5,.5]; p = .6*.5 + .4/2 = .5 for either candidate.
    assert draw["p_selected"] == pytest.approx(0.5)
    assert draw["exploration"] == 0.4 and draw["status"] == "drawn"
    assert draw["step"] == core.config.learning_rate and draw["cap"] == core.config.credit_clip
    assert 0.0 <= draw["random_key"] < 1.0
    for phi in draw["features"]:
        assert len(phi) == len(POLICY_FEATURES)
        assert sum(v * v for v in phi) <= 1.0 + 1e-12
    for key in ("draw_id", "pool_cid", "context_cid"):
        assert len(draw[key]) == 64


def test_pool_and_features_never_read_the_policy():
    core = _core(exploration=0.4)
    core.draw_rewrite(1)  # materialize the policy, then fork two identical lives
    zero, biased = core.clone(), core.clone()
    biased.growth_state["policy"]["h"] = [float(i) for i in range(len(GROWTH_CATEGORIES))]
    biased.growth_state["policy"]["w"] = [1.0, -2.0, 3.0, -4.0, 5.0]
    _, a = zero.draw_rewrite(2)
    _, b = biased.draw_rewrite(2)
    for key in ("pool_cid", "context_cid", "families", "features", "cursor", "random_key"):
        assert a[key] == b[key], key
    assert a["p_selected"] != b["p_selected"]


def test_policy_steers_the_draw_through_the_family_bias():
    core = _core(exploration=0.4)
    core.draw_rewrite(2)
    # The same life at the same generator cursor, with a learned family bias.
    state = thaw_json(core.state_dict())
    state["search_cursor"] = 0
    state["growth_state"]["policy"]["h"][LEARNING] = 3.0
    _, draw = SeedCore.from_state_dict(state).draw_rewrite(2)
    assert draw["families"] == [LEARNING, PROGRAM]
    # q(learning) = e^3/(e^3+1); p = .6 q + .4/2.
    import math
    q = math.exp(3.0) / (math.exp(3.0) + 1.0)
    expected = 0.6 * q + 0.2 if draw["chosen"] == 0 else 0.6 * (1 - q) + 0.2
    assert draw["p_selected"] == pytest.approx(expected)


def test_settlement_is_A_times_pinned_step_times_sum():
    core = _core()
    core.draw_rewrite(1)
    policy = core.growth_state["policy"]
    # beta=1, g_h = g_w = [.5,-.5,0...]; A=2, step=.5 (recorded) -> [.5,-.5,...].
    # The Core's own learning_rate (0.04) is not used: step is fixed at the draw.
    receipt = core.settle_growth_policy([_record(policy)], 2.0)
    assert receipt["status"] == "APPLIED" and receipt["changed"] is True
    assert receipt["draw_count"] == 1 and receipt["return"] == 2.0
    assert receipt["source_revision"] == 0 and receipt["target_revision"] == 1
    assert receipt["clipped"] is False and len(receipt["sum_trace_cid"]) == 64
    assert policy["h"] == [0.5, -0.5] + [0.0] * (len(GROWTH_CATEGORIES) - 2)
    assert policy["w"] == [0.5, -0.5, 0.0, 0.0, 0.0]


def test_settlement_sums_draws_never_divides_and_caps():
    core = _core()
    core.draw_rewrite(1)
    policy = core.growth_state["policy"]
    two = [_record(policy), {**_record(policy), "draw_id": "second"}]
    core.settle_growth_policy(two, 2.0)
    # sum = [1,-1]; A*step = 1 -> [1,-1] in both blocks (not halved by T=2).
    assert policy["h"][:2] == [1.0, -1.0] and policy["w"][:2] == [1.0, -1.0]
    capped = _core()
    capped.draw_rewrite(1)
    pinned = capped.growth_state["policy"]
    # One draw, A=2, step .5 -> block norm 1; cap .5 scales to [.25,-.25].
    receipt = capped.settle_growth_policy([_record(pinned, cap=0.5)], 2.0)
    assert receipt["clipped"] is True
    assert pinned["h"][:2] == pytest.approx([0.25, -0.25])
    assert pinned["w"][:2] == pytest.approx([0.25, -0.25])


def test_zero_advantage_no_drift_unknown_no_update_and_empty():
    core = _core()
    core.draw_rewrite(1)
    policy = core.growth_state["policy"]
    before = copy.deepcopy(policy)
    zero = core.settle_growth_policy([_record(policy)], 0.0)
    assert zero["status"] == "APPLIED" and zero["changed"] is False and zero["return"] == 0.0
    unknown = core.settle_growth_policy([_record(policy)], None)
    assert unknown["status"] == "UNKNOWN" and unknown["return"] is None
    assert unknown["changed"] is False
    empty = core.settle_growth_policy([], 1.0)
    assert empty["draw_count"] == 0 and empty["changed"] is False
    assert policy == before


def test_stale_or_tampered_draws_are_refused():
    core = _core()
    core.draw_rewrite(1)
    policy = core.growth_state["policy"]
    with pytest.raises(ValueError):
        core.settle_growth_policy([_record(policy, revision=1)], 1.0)
    with pytest.raises(ValueError):
        core.settle_growth_policy([_record(policy, p_selected=0.6)], 1.0)
    with pytest.raises(ValueError):  # the same draw is never credited twice
        core.settle_growth_policy([_record(policy), _record(policy)], 1.0)
    assert policy["revision"] == 0


def test_real_draw_settles_by_its_family_gradient():
    core = _core()
    _, draw = core.draw_rewrite(2)
    assert draw["families"] == [LEARNING, PROGRAM] and draw["chosen"] == 1
    # eps 0: beta = 1; g_h = onehot(program) - [.5 learning, .5 program].
    # A = 1, step = learning_rate .04 -> h[learning] = -.02, h[program] = .02.
    core.settle_growth_policy([draw], 1.0)
    h = core.growth_state["policy"]["h"]
    assert h[LEARNING] == pytest.approx(-0.02) and h[PROGRAM] == pytest.approx(0.02)
    assert all(v == 0.0 for i, v in enumerate(h) if i not in (LEARNING, PROGRAM))


def test_policy_round_trips_and_invalid_policy_is_refused():
    core = _core()
    _, draw = core.draw_rewrite(2)
    core.settle_growth_policy([draw], 1.0)
    restored = SeedCore.from_state_dict(core.state_dict())
    assert restored.growth_state["policy"] == core.growth_state["policy"]
    assert restored.state_digest() == core.state_digest()
    for corrupt in ({"h": [0.0]}, {"w": [0.0] * 4}, {"uid": core.state_dict()["next_uid"]},
                    {"revision": -1}, {"h": [float("nan")] * len(GROWTH_CATEGORIES)}):
        state = thaw_json(core.state_dict())
        state["growth_state"]["policy"].update(corrupt)
        with pytest.raises(ValueError):
            SeedCore.from_state_dict(state)


def _runtime(**over):
    core = _core(**over)
    organ = ToySignalOrgan(drift=0, action_gain=0)
    return SeedRuntime(core, organ, budget=1000,
                       birth=BirthSpec.local(organ.describe(), core.config, budget=1000))


def _trial(baseline_snapshot, draws, **over):
    trial = {"baseline_loss": "1", "trial_loss": "0", "operations": [{"op": "add_node"}],
             "source": "fixed_grammar", "samples": 1, "feedbacks": 1, "expected_feedbacks": 1,
             "start_step": 0, "cost": "1", "members": [], "contexts": {},
             "baseline": baseline_snapshot, "draws": draws}
    trial.update(over)
    return trial


def test_keep_credits_the_live_policy_once():
    runtime = _runtime()
    _, draw = runtime.core.draw_rewrite(2)
    assert draw["families"] == [LEARNING, PROGRAM] and draw["chosen"] == 1
    staged = runtime.core.clone()
    # trial_loss 0 < baseline_loss 1: A = 0 - (-1) = 1 -> KEEP.
    survivor, _, result = runtime._finish_growth_trial(
        staged, _trial(runtime.core.state_dict(), [draw]), {})
    receipt = result["growth_policy"]
    assert result["accepted"] is True and receipt["status"] == "APPLIED"
    assert receipt["draws"] == [{"draw_id": draw["draw_id"], "status": "drawn"}]
    assert receipt["objective_kind"] == result["evidence_kind"]
    assert len(receipt["cohort_id"]) == 64
    policy = survivor.growth_state["policy"]
    assert policy["revision"] == 1
    assert policy["h"][PROGRAM] == pytest.approx(0.02)


def test_reject_credits_the_same_source_on_the_baseline():
    runtime = _runtime()
    baseline_snapshot = runtime.core.state_dict()  # before the policy existed
    _, draw = runtime.core.draw_rewrite(2)
    staged = runtime.core.clone()
    # trial_loss 2 > baseline_loss 1: A = -2 - (-1) = -1 -> REJECT.
    survivor, _, result = runtime._finish_growth_trial(
        staged, _trial(baseline_snapshot, [draw], trial_loss="2"), {})
    assert result["accepted"] is False and result["cohort_state"] == "REJECT"
    policy = survivor.growth_state["policy"]
    # REJECT keeps the real sampling learning on the surviving baseline.
    assert policy["uid"] == draw["source_uid"] and policy["revision"] == 1
    assert policy["h"][PROGRAM] == pytest.approx(-0.02)
    assert policy["h"][LEARNING] == pytest.approx(0.02)


def test_paused_cohort_is_unknown_and_applies_nothing():
    runtime = _runtime()
    _, draw = runtime.core.draw_rewrite(2)
    staged = runtime.core.clone()
    survivor, _, result = runtime._finish_growth_trial(
        staged, _trial(runtime.core.state_dict(), [draw], state="PAUSED"), {},
        failure={"type": "infra", "message": "paused"})
    receipt = result["growth_policy"]
    assert result["cohort_state"] == "PAUSED"
    assert receipt["status"] == "UNKNOWN" and receipt["changed"] is False
    assert survivor.growth_state["policy"]["revision"] == 0


def test_develop_accounts_every_draw_by_disposition():
    runtime = _runtime(exploration=0.4)
    first = runtime.develop()
    # Two opportunities at tick_cost .25 each, whatever the disposition.
    assert first["cost"] == "1/2" and first["growth_draw"]["pool_size"] == 2
    assert first["status"] == "NO_CHANGE"
    # No cohort: a filtered draw has no defined return.
    assert first["growth_draw"]["credit"] == "UNKNOWN" and runtime.growth_trial is None
    assert runtime.core.growth_state["policy"]["revision"] == 0
    for _ in range(8):
        result = runtime.develop()
        if result["status"] == "TRIAL_STARTED":
            break
    assert result["status"] == "TRIAL_STARTED"
    assert result["growth_draw"]["credit"] == "COHORT"
    draws = runtime.growth_trial["draws"]
    assert [d["status"] for d in draws] == ["installed"]
    assert draws[0]["draw_id"] == result["growth_draw"]["draw_id"]
    rolled = runtime.develop()
    assert rolled["growth_draw"]["credit"] == "COHORT"
    draws = runtime.growth_trial["draws"]
    assert len(draws) == 2 and draws[1]["draw_id"] == rolled["growth_draw"]["draw_id"]
    assert draws[1]["status"] == ("installed" if rolled["status"] == "TRIAL_STARTED"
                                  else rolled["status"])
