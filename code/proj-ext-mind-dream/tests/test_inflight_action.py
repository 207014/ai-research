"""Thinking while acting (§3/§10 revision, 2026-11-15): an accepted command makes
the Core that chose it the live subject at once; thinking, waiting and perception
go on while the act is in the world, and the result settles later from the
action-time context. Structural entries still wait for the result (barrier)."""

import copy
import shutil
from dataclasses import dataclass, field

import pytest

from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
from mind_seed.gate import GateError
from mind_seed.machine import number
from mind_seed.schema import bounded_float, canonical_bytes, capacity_contract, thaw_json

RECOVERY = capacity_contract()["pending_recovery_halt"]


@dataclass
class AsyncSignalOrgan(ToySignalOrgan):
    """Accepts a command and finishes it later, as a real body does."""

    aborted: list = field(default_factory=list)

    def start_command(self, command_id, actions):
        if command_id in self.commands:
            return
        self.check_command(command_id)
        self.commands[command_id] = {"status": "started", "actions": dict(actions)}

    def finish(self, command_id):
        result = self.execute(self.commands[command_id]["actions"])
        self.commands[command_id] = {"status": "done", "result": copy.deepcopy(result)}

    def abort(self, command_id):
        del self.commands[command_id]
        self.aborted.append(command_id)

    def query_command(self, command_id):
        if command_id in self.aborted:
            return {"status": "not_executed"}
        return super().query_command(command_id)

    def input_state(self, payload):
        preview = type(self)(**copy.deepcopy(self.state_dict()))
        preview.signal = bounded_float(payload)
        return preview.state_dict()

    def load_state_dict(self, state):
        self.__dict__.update(type(self)(**copy.deepcopy(state)).__dict__)


def born(path, organ, *, authorize_goal=True, budget=100):
    core = SeedCore(CoreConfig(initial_nodes=3, initial_edges=2, exploration=0))
    runtime = SeedRuntime(core, organ, budget=budget, checkpoint_dir=path,
                          birth=BirthSpec.local(organ.describe(), core.config, budget=budget))
    if authorize_goal:
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def act(runtime):
    """One real action, settled as soon as the body reports it."""
    receipt = runtime.tick()
    if receipt.get("status") != "PENDING":
        return receipt["command_id"]
    runtime.organ.finish(receipt["command_id"])
    assert runtime.reconcile_pending()["status"] == "SETTLED"
    return receipt["command_id"]


def constant_prediction(monkeypatch, value):
    def offer(core, contract):
        core.search_cursor += 1
        code = [["const", 0, 0], ["emit", "predict.default", 0], ["const", 0, value]]
        code += [["emit", channel, 0] for channel in core.output_channels]
        code += [["halt"]]
        return core.propose_rewrite([{"op": "rule", "name": "prediction", "code": code}],
                                    source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)


def life_bytes(runtime):
    """Everything the subject learned and owes, with event times set aside:
    an accepted act is one persistent event and its result another, and a
    command id names its event time, so ids are compared by action order."""
    state = thaw_json(runtime._state_view())
    names = {command: f"command#{index}" for index, command in enumerate(state["records"])}

    def renamed(value):
        if isinstance(value, dict):
            return {names.get(key, key): renamed(item) for key, item in value.items()}
        if isinstance(value, list):
            return [renamed(item) for item in value]
        return names.get(value, value) if isinstance(value, str) else value

    def timeless(view):
        if view is None:
            return None
        return {"view": {key: value for key, value in view.items()
                         if key not in ("events", "event_archive")},
                "events": [[event["type"], event["source"], event["payload"]]
                           for event in SeedCore.from_state_dict(view).all_events()]}
    return canonical_bytes(renamed({
        "core": timeless(state["core"]), "cohort_baseline": timeless(state.get("cohort_baseline")),
        **{key: state.get(key) for key in (
            "records", "evaluations", "remaining_budget", "cohort_contexts",
            "growth_trial", "pending_effect", "halted")}}))


def body():
    return dict(drift=0.3, action_gain=0.2)


@pytest.mark.parametrize("cohort", [False, True])
def test_settling_without_inflight_activity_equals_synchronous_action(tmp_path, monkeypatch, cohort):
    sync = born(tmp_path / "sync", ToySignalOrgan(**body()))
    late = born(tmp_path / "async", AsyncSignalOrgan(**body()))
    if cohort:
        constant_prediction(monkeypatch, 1)
        for runtime in (sync, late):
            runtime.develop(trial_feedbacks=1)
        first = {id(sync): act(sync)}
        # An active cohort keeps the blocking form: nothing runs mid-effect.
        receipt = late.tick()
        assert receipt["status"] == "PENDING" and receipt["installed"] is False
        with pytest.raises(RuntimeError, match="external effect unresolved"):
            late.think()
        late.organ.finish(receipt["command_id"])
        assert late.reconcile_pending()["status"] == "SETTLED"
        first[id(late)] = receipt["command_id"]
        for runtime in (sync, late):
            runtime.feedback("cohort.score", first[id(runtime)], -1, authority="owner", search=False)
            assert runtime.growth_trial is None and runtime.cohort_baseline is not None
    for _ in range(3):
        act(sync)
        act(late)
    assert life_bytes(sync) == life_bytes(late)
    assert late.sequence == sync.sequence + 3  # three accepted, installed acts


def test_subject_thinks_perceives_and_learns_from_action_time_context(tmp_path):
    runtime = born(tmp_path / "live", AsyncSignalOrgan(**body()))
    for _ in range(3):
        act(runtime)
    receipt = runtime.tick()
    assert receipt["status"] == "PENDING" and receipt["installed"] is True
    command = receipt["command_id"]
    action_context = runtime.pending_effect["context"]
    clock, sequence, budget = runtime.core.neural_clock, runtime.sequence, runtime.remaining_budget
    think_cost = 2 * number(runtime.core.config.tick_cost)
    runtime.think(clocks=4)
    runtime.wait()
    assert runtime.receive(payload=0.5, authority="owner")["status"]
    assert runtime.core.neural_clock == clock + 5
    assert runtime.sequence == sequence + 6
    assert runtime.pending_effect["id"] == command and runtime.core.pending
    assert runtime.remaining_budget == budget - 5 * think_cost
    live_context = runtime.core.capture_context()
    assert list(live_context["states"]) != list(action_context["states"])
    before = runtime.core.clone()
    runtime.organ.finish(command)
    settled = runtime.reconcile_pending()
    assert settled["status"] == "SETTLED" and runtime.pending_effect is None
    assert runtime.records[command]["context"] == action_context

    def learned(context):
        probe = before.clone()
        probe.learn_action(runtime.records[command]["result"], context)
        return probe._parameters_snapshot()
    assert runtime.core._parameters_snapshot() == learned(action_context)
    assert runtime.core._parameters_snapshot() != learned(live_context)
    assert runtime.organ.step_index == 4  # four real executions, none repeated


def test_structural_entries_wait_for_the_result(tmp_path):
    runtime = born(tmp_path / "live", AsyncSignalOrgan(**body()))
    command = runtime.tick()["command_id"]
    with pytest.raises(RuntimeError, match="external effect unresolved"):
        runtime.tick()
    with pytest.raises(RuntimeError, match="external effect unresolved"):
        runtime.feedback("early", command, 1, authority="owner")
    assert runtime.develop(trial_feedbacks=1)["status"] == "EFFECT_IN_FLIGHT"
    assert runtime.run_life(opportunities=2)["opportunities"] == 2
    assert runtime.growth_trial is None and runtime.pending_effect["id"] == command
    runtime.organ.finish(command)
    assert runtime.reconcile_pending()["status"] == "SETTLED"
    runtime.feedback("late", command, 1, authority="owner", search=False)
    assert runtime.records[command]["evaluation"] == "late"


def test_inflight_budget_keeps_the_settlement_reserved(tmp_path):
    runtime = born(tmp_path / "live", AsyncSignalOrgan(**body()), budget=3)
    runtime.tick()
    config = runtime.core.config
    reserved = runtime.remaining_budget - runtime._spendable_budget()
    assert reserved == number(config.tick_cost) + number(config.action_cost)
    clocks = int(runtime._spendable_budget() // (2 * number(config.tick_cost)))
    with pytest.raises(GateError, match="insufficient internal compute budget"):
        runtime.think(clocks=clocks + 1)
    runtime.think(clocks=clocks)
    runtime.organ.finish(runtime.pending_effect["id"])
    assert runtime.reconcile_pending()["status"] == "SETTLED"
    assert runtime.remaining_budget >= 0


def test_crash_while_in_flight_resumes_thinking_and_settles_exactly_once(tmp_path):
    live = born(tmp_path / "live", AsyncSignalOrgan(**body()))
    act(live)
    command = live.tick()["command_id"]
    live.think(clocks=3)
    shutil.copytree(tmp_path / "live", tmp_path / "crashed")
    restored = born(tmp_path / "crashed", AsyncSignalOrgan(**body()), authorize_goal=False)
    assert restored.restore_latest() is True
    assert restored.halted == RECOVERY and restored._in_flight()
    assert restored.core.state_digest() == live.core.state_digest()
    with pytest.raises(RuntimeError, match="external outcome unresolved"):
        restored.think()
    assert restored.reconcile_pending() == {"status": "IN_FLIGHT", "command_id": command}
    assert restored.halted is None
    restored.think(clocks=2)
    restored.organ.finish(command)
    assert restored.reconcile_pending()["status"] == "SETTLED"
    assert restored.reconcile_pending() == {"status": "SETTLED"}
    assert restored.organ.step_index == 2 and command in restored.records
    again = born(tmp_path / "crashed", AsyncSignalOrgan(**body()), authorize_goal=False)
    assert again.restore_latest() is True and again.pending_effect is None


def test_crash_between_start_and_acceptance_settles_in_blocking_form(tmp_path, monkeypatch):
    live = born(tmp_path / "live", AsyncSignalOrgan(**body()))

    def crash(self, staged, reserve_id):
        shutil.copytree(tmp_path / "live", tmp_path / "crashed")
        raise KeyboardInterrupt
    monkeypatch.setattr(SeedRuntime, "_accept_command", crash)
    with pytest.raises(KeyboardInterrupt):
        live.tick()
    monkeypatch.undo()
    restored = born(tmp_path / "crashed", AsyncSignalOrgan(**body()), authorize_goal=False)
    assert restored.restore_latest() is True
    command = restored.pending_effect["id"]
    assert not restored._installed(restored.pending_effect)
    # The durable stage predates the body's receipt: unknown, so only reconcile.
    assert restored.reconcile_pending() == {"status": "UNRESOLVED", "command_id": command}
    # A body that keeps its own command journal reports the started act.
    restored.organ.commands[command] = copy.deepcopy(live.organ.commands[command])
    assert restored.reconcile_pending() == {"status": "UNRESOLVED", "command_id": command}
    restored.organ.finish(command)
    assert restored.reconcile_pending()["status"] == "SETTLED"
    assert restored.organ.step_index == 1 and command in restored.records


def test_unexecuted_command_withdraws_prediction_and_keeps_life(tmp_path):
    runtime = born(tmp_path / "live", AsyncSignalOrgan(**body()))
    budget = runtime.remaining_budget
    clock = runtime.core.neural_clock
    command = runtime.tick()["command_id"]
    runtime.think(clocks=2)
    runtime.organ.abort(command)
    assert runtime.reconcile_pending() == {"status": "CANCELLED", "command_id": command}
    assert runtime.pending_effect is None and not runtime.core.pending
    assert command not in runtime.records
    assert runtime.core.neural_clock == clock + 3  # the choosing Clock and two thoughts stay
    tick = number(runtime.core.config.tick_cost)
    assert runtime.remaining_budget == budget - tick - 2 * (2 * tick)
    assert runtime.core.all_events()[-1]["type"] == "action.not_executed"
    act(runtime)
    restored = born(tmp_path / "live", AsyncSignalOrgan(**body()), authorize_goal=False)
    assert restored.restore_latest() is True


def test_inflight_live_failure_waits_instead_of_draining(tmp_path, monkeypatch):
    runtime = born(tmp_path / "live", AsyncSignalOrgan(**body()))
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=1)
    first = act(runtime)
    receipt = runtime.feedback("keep", first, 1, comparison_value=-1, authority="owner", search=False)
    assert receipt["rewrite"]["status"] == "TRIAL_RETAINED"
    assert "prediction" in runtime.core.rules
    assert "prediction" not in runtime._concurrent_baseline().rules
    original = SeedRuntime._think_state_step

    def live_fails(core, drive, inputs, fuel):
        if "prediction" in core.rules:
            return None, "Invalid"
        return original(core, drive, inputs, fuel)
    monkeypatch.setattr(SeedRuntime, "_think_state_step", staticmethod(live_fails))
    command = runtime.tick()["command_id"]
    assert runtime._in_flight()
    runtime.think()
    # §3 barrier: no drain onto the baseline graph while the act is in flight.
    assert "prediction" in runtime.core.rules and runtime.core.pending
    monkeypatch.setattr(SeedRuntime, "_think_state_step", staticmethod(original))
    runtime.organ.finish(command)
    assert runtime.reconcile_pending()["status"] == "SETTLED"
    monkeypatch.setattr(SeedRuntime, "_think_state_step", staticmethod(live_fails))
    runtime.think()
    assert "prediction" not in runtime.core.rules  # settled: the ordinary drain applies
