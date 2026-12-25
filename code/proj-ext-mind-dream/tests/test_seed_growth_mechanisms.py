"""Slice4: the four coupled growth-law mechanisms (protocol §17.9–17.12 v2.1).

Each mechanism gets a focused unit gate (blueprint §4):
  M1 consequence-as-credit: a positive advantage shifts the proposal distribution
     toward the credited family; A==0 leaves it unchanged.
  M2 selection != differentiation: a function-preserving neutral birth is kept as
     free capacity (no serial trial hold) and several can accumulate.
  M3 pressure-gated honest forgetting: hard pressure prunes the lowest lifetime
     contribution but protects r_eff>1 bistable carriers; ample => no prune.
  M4 lifetime consequence: ranking uses cumulative credit + r_eff, not one-step.
"""

import pytest

from seed import growth_policy
from seed.core import (GROWTH_CATEGORIES, CoreConfig, SeedCore)

CHANNELS = ("in.0", "in.1")
ACTIONS = ("act",)


def _core(seed=3, **kw):
    n = kw.setdefault("initial_nodes", 16)
    kw.setdefault("initial_edges", min(32, n * n))
    cfg = CoreConfig(seed=seed, **kw)
    core = SeedCore(cfg, prediction_channels=CHANNELS, action_channels=ACTIONS)
    core.add_result_channel("out")
    return core


def _feed(core, n=30):
    """Accumulate real experiences so the growth buffer is non-empty."""
    for t in range(n):
        obs = {"in.0": 1.0 if t % 2 else -1.0, "in.1": -1.0 if t % 3 else 1.0}
        core.tick(obs, forced_actions={"act": 0.0})
        ctx = core.capture_context()
        core.learn(obs, update=False)
        core.learn_result(ctx, {"out": 1.0 if t % 2 else -1.0})


# ── M1: consequence shapes the proposal distribution ──────────────────────────
def test_m1_advantage_sign_shapes_policy(monkeypatch):
    """G = A * step * sum g is linear in the advantage: opposite consequences
    push the policy in opposite directions (consequence-as-credit, mechanism 1)."""
    import seed.core as core_module
    monkeypatch.setattr(core_module, "_available_memory_bytes", lambda: 1024 ** 3)
    pos, neg = _core(), _core()
    _, draw_pos = pos.draw_rewrite(52)  # spans several categories
    _, draw_neg = neg.draw_rewrite(52)  # identical born pool, separate exactly-once draw
    policy_pos, policy_neg = pos._growth_policy(), neg._growth_policy()
    h0, w0 = list(policy_pos["h"]), list(policy_pos["w"])
    pos.settle_growth_policy([draw_pos], 1.0)
    neg.settle_growth_policy([draw_neg], -1.0)
    dh_pos = [policy_pos["h"][i] - h0[i] for i in range(len(h0))]
    dw_pos = [policy_pos["w"][i] - w0[i] for i in range(len(w0))]
    dh_neg = [policy_neg["h"][i] - h0[i] for i in range(len(h0))]
    dw_neg = [policy_neg["w"][i] - w0[i] for i in range(len(w0))]
    assert any(dh_pos) or any(dw_pos)  # a real consequence moved the policy
    assert dh_pos == [-x for x in dh_neg]
    assert dw_pos == [-x for x in dw_neg]


def test_m1_credited_family_rises_when_uncertain():
    core = _core()
    _, draw = core.draw_rewrite(52)
    policy = core._growth_policy()
    fam = draw["families"][draw["chosen"]]
    q, _ = growth_policy.probabilities(policy["h"], policy["w"], draw["families"],
                                       draw["features"], draw["exploration"])
    mass = sum(q[c] for c in range(len(q)) if draw["families"][c] == fam)
    h0 = list(policy["h"])
    core.settle_growth_policy([draw], 1.0)
    if mass < 1.0:
        assert policy["h"][fam] > h0[fam]  # credited family reinforced


def test_m1_zero_advantage_no_shift():
    core = _core()
    _, draw = core.draw_rewrite(6)
    policy = core._growth_policy()
    h0, w0 = list(policy["h"]), list(policy["w"])
    core.settle_growth_policy([draw], 0.0)
    assert policy["h"] == h0 and policy["w"] == w0


def test_m1_local_admission_keeps_living_timeline():
    """Local-async growth: adoption must NOT advance the living timeline (the
    churn check runs on a throwaway copy, never on the adopted state)."""
    core = _core(proposal_pool=1, exploration=1.0)
    _feed(core, 8)
    uid = core.nodes[0].uid
    core.growth_state["lifetime"][str(uid)]["ordinal"] = 9  # add_node
    t0 = core.step_index
    core.develop()
    assert core.step_index == t0
    entry, = core.growth_state["probation"]
    assert (entry["kind"], entry["initiator_uid"], entry["birth_step"]) == ("add_node", uid, t0)


def test_m1_probation_accrues_on_the_job_credit():
    """C10: a locally admitted piece goes on probation, accrues signed credit from
    REAL ongoing learning, and is judged by consequence at window end (闭环)."""
    from seed.seat import SeatRegistry

    core = _core()
    _feed(core, 40)
    registry = SeatRegistry(seed=0)
    core.growth_state["seat_registry"] = registry
    position = (0, "bias")
    seat = registry.get_or_create_seat(position, "parameter")
    node = core.nodes[0]
    undo = [{"kind": "parameter", "field": "nodes", "key": node.uid, "attr": "bias", "old": node.bias}]
    _, draw = core.draw_rewrite(2)
    core.growth_state["probation"] = [
        {"position": list(position), "until_step": core.step_index + 10,
         "undo": undo, "draw": draw,
         "ops": [{"op": "parameter", "field": "nodes", "key": node.uid, "value": node.bias}]}]
    _feed(core, 4)
    assert seat.lifetime_abs_credit > 0.0  # on-the-job credit accrued
    # Window end: _settle_probation adjudicates by consequence and retires the entry.
    core.step_index += 20
    _feed(core, 2)
    assert core.growth_state.get("probation") == []


# ── M2: selection != differentiation (free capacity, no serial hold) ──────────
def test_m2_neutral_births_accumulate_without_serial_hold():
    """Controlled mechanism gate: several function-preserving add_node births enter
    concurrent probation / free capacity in sequence, none blocked by a global
    serial trial hold on non-overlapping parent nodes."""
    core = _core(initial_nodes=6, initial_edges=0, proposal_pool=1, exploration=1.0,
                 growth_amplitude_ratio=0.0)
    parents = [n.uid for n in core.nodes[:4]]
    for uid in parents:
        _feed(core, 8)
        core.growth_state["lifetime"][str(uid)]["ordinal"] = 9  # add_node
        core.develop()
    assert core.node_count == 10
    assert [(e["kind"], e["initiator_uid"]) for e in core.growth_state["probation"]] == [
        ("add_node", uid) for uid in parents]


def test_m2_develop_does_not_block_on_pending_or_empty_buffer():
    core = _core()
    core.develop()  # empty buffer -> no-op, no crash
    assert core.node_count == core.config.initial_nodes


# ── M3 pressure-prune removed (owner: no fixed caps); credit/grace starvation is
#    covered by tests/test_seed_reaping.py. r_eff>1 protection lives there too. ──


# ── M4: lifetime consequence != one-step credit ───────────────────────────────
def test_m4_lifetime_ranking_uses_cumulative_credit():
    core = _core(initial_nodes=3)
    # node 0: high lifetime credit; node 1: low lifetime; node 2: medium.
    core.growth_state["lifetime"] = {
        str(core.nodes[0].uid): {"credit": 10.0},
        str(core.nodes[1].uid): {"credit": 0.1},
        str(core.nodes[2].uid): {"credit": 1.0},
    }
    c0 = core._lifetime_contribution(0)
    c1 = core._lifetime_contribution(1)
    c2 = core._lifetime_contribution(2)
    assert c0 > c2 > c1  # ranking by cumulative lifetime credit, not by index


def test_m4_carrier_radius_adds_to_contribution():
    core = _core(initial_nodes=2)
    core.growth_state["lifetime"] = {str(n.uid): {"credit": 0.0} for n in core.nodes}
    base = core._lifetime_contribution(0)
    core.edges.append(type(core.edges[0])(0, 0, 0.5, uid=core._alloc_uid()))
    boosted = core._lifetime_contribution(0)
    assert boosted > base  # r_eff>1 carrier gains contribution even with zero credit
