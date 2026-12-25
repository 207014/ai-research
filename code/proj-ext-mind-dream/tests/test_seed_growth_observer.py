import json
from dataclasses import replace

import pytest

from seed.core import (CoreConfig, DELAYED_CREDIT_STEPS, GROWTH_GRACE_STEPS, GROWTH_INTERVAL,
                       RewriteProposal, SeedCore)


def _core():
    core = SeedCore(CoreConfig(initial_nodes=3, exploration=1.0, proposal_pool=2),
                    prediction_channels=("sense",))
    core.step_index = GROWTH_INTERVAL
    core.growth_state["exp_buffer"] = [{"targets": {"sense": 0.0}}]
    return core


def _wire(target=1):
    return RewriteProposal(({"op": "connect", "source": 0, "target": target, "weight": 0.0},))


@pytest.mark.parametrize("overlap", [False, True])
def test_draw_observer_reports_stable_endpoints_and_filtered_candidates(monkeypatch, overlap):
    core = _core()
    core.nodes[1].uid = 100
    proposals = iter((_wire(), _wire(2)))
    monkeypatch.setattr(core, "_structured_rewrite", lambda ordinal, actor: next(proposals))
    monkeypatch.setattr(core, "_trial_overlap", lambda positions: overlap)
    events = []
    core.growth_observer = events.append

    proposal, draw = core.draw_rewrite(2, actor=0)

    event, = events
    assert event["event"] == "draw"
    assert event["step"] == GROWTH_INTERVAL
    assert event["owner_uid"] == core.nodes[0].uid
    assert event["cursor"][1] - event["cursor"][0] == 2
    assert event["cursor"][0] == (event["excluded"] if overlap else event["candidates"])[0]["ordinal"]
    assert event["draw_id"] == (None if overlap else list(draw["draw_id"]))
    if overlap:
        assert proposal is None and not event["candidates"] and event["chosen"] is None
        assert [row["reason"] for row in event["excluded"]] == ["overlapping_trial"] * 2
        rows = event["excluded"]
    else:
        assert event["chosen"] == draw["chosen"]
        assert event["candidates"][event["chosen"]]["probability"] == draw["p_selected"]
        assert sum(row["probability"] for row in event["candidates"]) == pytest.approx(1)
        rows = event["candidates"]
    assert tuple(rows[0]["positions"][0]) == ("connect", core.nodes[0].uid, 100)
    json.dumps(event, allow_nan=False)
    if proposal is not None:
        event["candidates"][event["chosen"]]["operations"][0]["weight"] = 1.0
        assert proposal.operations[0]["weight"] == 0.0


def test_trial_and_delayed_settlement_keep_draw_id_and_do_not_change_state(monkeypatch):
    cores = [_core(), _core()]
    events = []

    def observe(event):
        events.append(event)
        if event["event"] == "trial_settled":
            event["receipt"]["positions"].clear()
            raise RuntimeError("failed external recorder")

    assert cores[0].growth_observer is None
    cores[1].growth_observer = observe
    after = []
    for core in cores:
        monkeypatch.setattr(core, "_structured_rewrite", lambda ordinal, actor: _wire())
        monkeypatch.setattr(core, "_consequence_multi", lambda *args, **kwargs: (0.0, 0.0))
        core.develop()
        trial, = core.growth_state["probation"]
        draw_id = list(trial["draw"]["draw_id"])
        core.step_index = trial["until_step"]
        core._settle_probation()
        deferred, = core.growth_state["delayed_credit"]
        core.step_index = deferred["until_step"]
        monkeypatch.setattr(core, "_delayed_prediction_return", lambda *args: (None, "no_comparable_experience"))
        core._settle_probation()
        after.append(core.state_dict())
    assert after[0] == after[1]
    assert SeedCore.from_state_dict(after[1]).growth_observer is None
    assert [e["event"] for e in events] == ["draw", "trial_started", "trial_settled", "delayed_settled"]
    assert all(e["draw_id"] == draw_id for e in events)
    assert events[1]["until_step"] == trial["until_step"]
    assert events[1]["new_uids"] == [cores[1].edges[0].uid]
    assert events[2]["receipt"]["local_policy_deferred"] is True
    assert events[3]["receipt"]["status"] == "UNKNOWN"


@pytest.mark.parametrize("wire, prediction", [(False, 0.0), (True, -0.07)])
def test_trial_extension_reports_new_deadline_without_retiring_draw(monkeypatch, wire, prediction):
    core = _core()
    events = []
    core.growth_observer = events.append
    program = RewriteProposal(({"op": "program", "node": 0, "code": [["halt"]]},))
    monkeypatch.setattr(core, "_structured_rewrite", lambda ordinal, actor: _wire() if wire else program)
    monkeypatch.setattr(core, "_consequence_multi", lambda *args: (prediction, 0.0))
    monkeypatch.setattr(core, "_choice_return", lambda *args: {
        "status": "UNKNOWN", "reason": "inconclusive_sign", "disagreements": 1, "advantage": None,
    })
    core.develop()
    trial, = core.growth_state["probation"]
    core.step_index = trial["until_step"]
    core._settle_probation()
    draw, started, extended = events
    assert extended == {"event": "trial_extended", "step": started["until_step"],
                        "draw_id": draw["draw_id"], "reason": "inconclusive_sign",
                        "until_step": GROWTH_INTERVAL + DELAYED_CREDIT_STEPS}
    assert core.growth_state["probation"] == [trial]
    assert trial["draw"]["status"] == "drawn"
    core.step_index = extended["until_step"]
    core._settle_probation()
    receipt = core.growth_state["recent"][-1]
    assert receipt["prediction_advantage"] == prediction
    assert receipt["reason"] == "choice_unknown_expired" and not receipt["accepted"]


def test_invalid_draw_reports_rejection_without_probation(monkeypatch):
    core = _core()
    events = []
    core.growth_observer = events.append
    bad = RewriteProposal(({"op": "connect", "source": 0, "target": 999, "weight": 0.0},))
    monkeypatch.setattr(core, "_structured_rewrite", lambda ordinal, actor: bad)
    core.develop()
    draw, rejection = events
    assert draw["event"] == "draw"
    assert rejection["event"] == "trial_rejected"
    assert rejection["draw_id"] == draw["draw_id"]
    assert rejection["reason"] == "invalid"
    assert not core.growth_state.get("probation")


def _add_ordinary_grace_wire(core, target):
    core.rewrite_candidate(_wire(target), in_place=True)
    uid = core.edges[-1].uid
    core.growth_state.setdefault("neutral_grace", []).append({"step": 0, "kind": "edge", "uid": uid})
    return uid


@pytest.mark.parametrize("have_experience", [False, True])
def test_due_neutral_reap_runs_on_growth_cadence_without_new_trial(monkeypatch, have_experience):
    core = _core()
    core.config = replace(core.config, growth_reap_explore_floor=0.0)
    first = _add_ordinary_grace_wire(core, 1)
    second = _add_ordinary_grace_wire(core, 2)
    if not have_experience:
        core.growth_state["exp_buffer"].clear()
    monkeypatch.setattr(core, "_structured_rewrite", lambda ordinal, actor: None)

    core.step_index = GROWTH_GRACE_STEPS - 1
    core.develop()
    assert [edge.uid for edge in core.edges] == [first, second]
    core.step_index += 1
    core.develop()
    core.develop()  # Repeated calls at this clock cannot reap another wire.
    assert [edge.uid for edge in core.edges] == [second]
    assert not core.growth_state.get("probation")
    core.step_index += 1
    core.develop()
    assert [edge.uid for edge in core.edges] == [second]
    core.step_index += GROWTH_INTERVAL - 1
    core.develop()
    assert not core.edges


@pytest.mark.parametrize("develop_first", [False, True])
def test_due_neutral_reap_waits_for_delayed_settlement_and_shares_same_beat_limit(monkeypatch, develop_first):
    core = _core()
    core.config = replace(core.config, growth_reap_explore_floor=0.0)
    monkeypatch.setattr(core, "_structured_rewrite", lambda ordinal, actor: _wire())
    monkeypatch.setattr(core, "_consequence_multi", lambda *args: (0.0, 0.0))
    core.develop()
    trial, = core.growth_state["probation"]
    delayed_uid = core.edges[0].uid
    core.step_index = trial["until_step"]
    core._settle_probation()
    ledger, = core.growth_state["delayed_credit"]
    core.growth_state["exp_buffer"].clear()
    core.step_index = ledger["until_step"] - GROWTH_INTERVAL
    core.develop()
    assert [edge.uid for edge in core.edges] == [delayed_uid]

    ordinary_uid = _add_ordinary_grace_wire(core, 2)
    core.step_index = ledger["until_step"]

    def signed_return(*args):
        assert delayed_uid in {edge.uid for edge in core.edges}
        return -0.5, None

    monkeypatch.setattr(core, "_delayed_prediction_return", signed_return)
    if develop_first:
        core.develop()
    core._settle_probation()
    if not develop_first:
        core.develop()
    assert not core.growth_state["delayed_credit"]
    assert [edge.uid for edge in core.edges] == [delayed_uid if develop_first else ordinary_uid]
    assert len(core.growth_state["forgotten"]) == 1
    core.step_index += GROWTH_INTERVAL
    core.develop()
    assert not core.edges
