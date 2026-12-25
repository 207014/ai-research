"""Grace-window reaping (mechanisms 3/4, measurable form): a free-capacity
addition that never earns lifetime credit within GROWTH_GRACE_STEPS is honestly
reaped; differentiated capacity and r_eff>1 carriers survive; zero-weight added
edges are reaped; nothing is reaped before the window closes."""
import pytest

from seed.core import (CREDIT_ALIVE_EPS, GROWTH_GRACE_STEPS, CoreConfig,
                       SeedCore)

CH = ("in.0",)
INP = {"in.0": 1.0}


def _core(nodes=4):
    # Starvation is driven by the seed's own lifetime credit + grace window (no
    # node budget; owner ruling: growth is a black box, no fixed caps). floor=0
    # makes the reaping decision fully deterministic for the unit tests.
    return SeedCore(CoreConfig(seed=0, initial_nodes=nodes, initial_edges=0,
                               growth_reap_explore_floor=0.0),
                    prediction_channels=CH, action_channels=("act",))


def _adopt(core, ops):
    candidate = core.rewrite_candidate(core.propose_rewrite(ops))
    snapshot = candidate.state_dict()
    saved_growth, saved_cursor = core.growth_state, core.search_cursor
    core.load_state_dict(snapshot)
    core.growth_state, core.search_cursor = saved_growth, saved_cursor
    return candidate


def _grace_node(core, uid, born_step=0):
    core.growth_state.setdefault("neutral_grace", []).append(
        {"step": born_step, "kind": "node", "uid": uid})


def _grace_edge(core, source, target, born_step=0):
    edge = next(e for e in core.edges if (e.source, e.target) == (source, target))
    core.growth_state.setdefault("neutral_grace", []).append(
        {"step": born_step, "kind": "edge", "uid": edge.uid})


def test_neutral_node_reaped_after_grace():
    core = _core()
    base = core.node_count
    candidate = _adopt(core, [{"op": "add_node"}])
    uid = candidate.nodes[-1].uid
    assert core.node_count == base + 1  # the neutral birth was adopted
    assert str(uid) in [str(n.uid) for n in core.nodes]
    _grace_node(core, uid, born_step=0)
    core.step_index = GROWTH_GRACE_STEPS  # window closed, zero lifetime credit
    core._reap_neutral()
    assert core.node_count == base  # reaped back
    assert core.growth_state["forgotten"][-1]["reason"] == "neutral_reap"
    assert all(g.get("uid") != uid for g in core.growth_state.get("neutral_grace", []))


def test_no_reap_before_grace_window():
    core = _core()
    candidate = _adopt(core, [{"op": "add_node"}])
    uid = candidate.nodes[-1].uid
    _grace_node(core, uid, born_step=0)
    core.step_index = GROWTH_GRACE_STEPS - 1
    before = core.node_count
    core._reap_neutral()
    assert core.node_count == before
    assert core.growth_state["forgotten"] == [] if "forgotten" in core.growth_state else True


def test_differentiated_node_survives():
    core = _core()
    candidate = _adopt(core, [{"op": "add_node"}])
    uid = candidate.nodes[-1].uid
    _grace_node(core, uid, born_step=0)
    lifetime = core.growth_state.setdefault("lifetime", {})
    for node in core.nodes:
        lifetime[str(node.uid)] = {"credit": 0.2}
    lifetime[str(uid)] = {"credit": 1.0}  # it differentiated
    core.step_index = GROWTH_GRACE_STEPS
    before = core.node_count
    core._reap_neutral()
    assert core.node_count == before
    # its grace entry is retired (kept for life)
    assert all(g.get("uid") != uid for g in core.growth_state.get("neutral_grace", []))


def test_bistable_carrier_protected():
    core = _core()
    candidate = _adopt(core, [{"op": "add_node"}])
    uid = candidate.nodes[-1].uid
    index = [str(n.uid) for n in core.nodes].index(str(uid))
    # give it a strong self-loop: r_eff > 1 (bistable memory carrier)
    from seed.core import Edge
    core.edges.append(Edge(index, index, 2.0, uid=core._alloc_uid()))
    assert core._node_r_eff(index) > 1.0
    _grace_node(core, uid, born_step=0)
    core.step_index = GROWTH_GRACE_STEPS
    before = core.node_count
    core._reap_neutral()
    assert core.node_count == before  # zero credit but protected


def test_zero_weight_added_edge_reaped():
    core = _core()
    _adopt(core, [{"op": "connect", "source": 0, "target": 1, "weight": 0.0}])
    _grace_edge(core, 0, 1, born_step=0)
    assert len(core.edges) == 1
    core.step_index = GROWTH_GRACE_STEPS
    core._reap_neutral()
    assert len(core.edges) == 0
    assert core.growth_state["forgotten"][-1]["reason"] == "neutral_reap"


def test_exploration_floor_renews_window_instead_of_reaping():
    """Audit fix (2026-11-16): the reaping exploration floor gives a zero-credit
    piece a deterministic chance to get a RENEWED probation window instead of
    being reaped — a slow-maturing precursor is not killed by one absent window."""
    core = SeedCore(CoreConfig(seed=0, initial_nodes=4, initial_edges=0,
                               growth_reap_explore_floor=1.0),
                    prediction_channels=CH, action_channels=("act",))
    candidate = _adopt(core, [{"op": "add_node"}])
    uid = candidate.nodes[-1].uid
    _grace_node(core, uid, born_step=0)
    core.step_index = GROWTH_GRACE_STEPS
    before = core.node_count
    core._reap_neutral()
    assert core.node_count == before  # floor=1.0 -> always renewed, never reaped
    entries = [g for g in core.growth_state.get("neutral_grace", []) if g.get("uid") == uid]
    assert entries and entries[0]["step"] == core.step_index  # window renewed


def test_used_edge_survives():
    core = _core()
    _adopt(core, [{"op": "connect", "source": 0, "target": 1, "weight": 0.0}])
    core.edges[0].weight = 0.1  # ongoing learning made it real
    _grace_edge(core, 0, 1, born_step=0)
    core.step_index = GROWTH_GRACE_STEPS
    core._reap_neutral()
    assert len(core.edges) == 1
