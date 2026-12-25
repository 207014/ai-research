"""C16 wiring/measurement contracts, not training or capability evidence.

Isolation: copy a life state into LiveShell(C16WorldOrgan(trials=...)), with no
save_path. Compare arms over identical balanced trials and byte input; frozen
uses step_once(adapt=False), live uses the ordinary autonomous heartbeat. Only
the real chosen action reaches execute; score last_outcome after query. Keep
final-test trials out of core growth/selection buffers. For existing sequence
experience consumers collect {inputs: observe(), actions: returned actions,
targets: execute's actual next observation}; never install an expected action.
"""
import copy
from collections import Counter, defaultdict

import pytest

from seed.core import CoreConfig
from seed.organ import CapabilitySpec, CharacterOrgan, EventOrgan
from seed.persist import load_state, save_state
from seed.shell import LiveShell, ShellPaused
from seed.world import C16WorldOrgan, ClosedWorldOrgan, WorldTrial, balanced_trials


def make_world(cue=1, instruction=1, noise=(41, 193)):
    return C16WorldOrgan(trials=[WorldTrial("case", cue, instruction, noise)])


def query(world, actions=None):
    while world.phase not in ("query", "idle"):
        world.execute(actions or {})
    return world.observe()


def shell_for(world=None):
    shell = LiveShell(world if world is not None else CharacterOrgan(), save_every=0,
                      config=CoreConfig(seed=7, initial_nodes=4, initial_edges=4))
    shell.load_or_birth()
    return shell


def test_generator_balances_all_four_cells_and_matched_nuisance():
    trials = balanced_trials(7, seed=9, split="selection")
    assert len(trials) == len({trial.instance_id for trial in trials}) == 28
    assert Counter((t.cue, t.instruction) for t in trials) == {
        (-1, -1): 7, (-1, 1): 7, (1, -1): 7, (1, 1): 7}
    by_nuisance = defaultdict(Counter)
    for t in trials:
        by_nuisance[(t.distractors, t.instruction)][t.cue * t.instruction] += 1
    assert all(count[-1] == count[1] for count in by_nuisance.values())
    assert trials == balanced_trials(7, seed=9, split="selection")


def test_independent_instance_and_strictly_disjoint_nuisance_partitions():
    a = balanced_trials(3, split="selection", noise_alphabet=range(128))
    b = balanced_trials(3, split="test", noise_alphabet=range(128, 256))
    assert {t.instance_id for t in a}.isdisjoint(t.instance_id for t in b)
    assert {v for t in a for v in t.distractors}.isdisjoint(v for t in b for v in t.distractors)


@pytest.mark.parametrize("instruction", [-1, 1])
def test_counterfactual_query_is_identical_including_byte_and_time_wires(instruction):
    worlds = [make_world(cue, instruction) for cue in (-1, 1)]
    for world in worlds:
        world.feed(b"same stream")
    first = [world.observe() for world in worlds]
    assert first[0]["world.cue"] == -first[1]["world.cue"]
    queries = [query(world) for world in worlds]
    assert queries[0] == queries[1]
    assert queries[0]["world.cue"] == queries[0]["world.result"] == 0.0
    for world in worlds:
        assert world.describe().targets == {"read.motion": 1.0, "world.result": 1.0}
        assert world.choice_axis == "world.act"
        assert set(world.observe()) == set(world.describe().observation_channels)
        assert all(-1 <= value <= 1 for value in world.observe().values())
        assert "instance_id" not in world.observe()


@pytest.mark.parametrize("cue,instruction", [(-1, -1), (-1, 1), (1, -1), (1, 1)])
def test_result_depends_on_actual_query_action_after_cue_and_nuisance(cue, instruction):
    good, bad, wait = [make_world(cue, instruction) for _ in range(3)]
    for world in (good, bad, wait):
        assert world.describe().targets == {}
        assert world.choice_axis is None
        query(world, {"world.act": -cue * instruction})
        assert world.last_outcome == {}  # premature movements earn no result
        assert world.observe()["world.result.present"] == -1.0
    yes = good.execute({"world.act": cue * instruction})
    no = bad.execute({"world.act": -cue * instruction})
    zero = wait.execute({})
    assert [obs["world.result"] for obs in (yes, no, zero)] == [1.0, -1.0, 0.0]
    assert yes["world.result.present"] == 1.0
    assert good.phase == bad.phase == wait.phase == "result"
    assert good.last_outcome == {"instance_id": "case", "action": cue * instruction, "result": 1.0}
    assert good.describe().targets == {}
    assert good.choice_axis is None
    end = good.execute({"world.act": -cue * instruction})
    assert good.phase == "idle" and end["world.result.present"] == -1.0
    assert good.clock == len(good.trials[0].distractors) + 3


def test_legacy_text_physics_survives_every_phase_completion_and_world_removal():
    world, plain = make_world(), ClosedWorldOrgan()
    for organ in (world, plain):
        organ.feed(b"a\x00zdefghi")
    writes_by_step = [
        {"write.present": 1.0},  # emit zero: matches next byte, advance two
        {"write.present": 1.0, "write.bit.0": 1.0},  # wrong byte: stall
        {}, {}, {}, {}, {}, {}]
    for writes in writes_by_step:
        world.execute(writes | {"world.act": 1.0})
        plain.execute(writes)
        assert world.inner.state_dict() == plain.inner.state_dict()
        assert (world.advances, world.stalls, world.repeats) == (
            plain.advances, plain.stalls, plain.repeats)
        assert {k: v for k, v in world.observe().items() if k.startswith("read.")} == plain.observe()
    assert world.advances == world.stalls == 1
    assert world.drain_outputs() == plain.drain_outputs()
    # Both removable choices keep their continuing body and time. Wrapping the
    # same inner retains the C14 law; attaching inner directly gives raw text I/O.
    shell = shell_for(world)
    continuing = world.detach()
    assert continuing.inner is world.inner
    assert continuing.state_dict() == plain.state_dict()
    shell.attach_organ(continuing)
    snapshot = continuing.state_dict()
    shell.step_once(adapt=False)
    assert shell.organ is continuing
    assert continuing.clock == snapshot["inner"]["clock"] + 1


@pytest.mark.parametrize("heartbeats", range(6))
def test_world_and_pending_input_roundtrip_in_every_phase(tmp_path, heartbeats):
    world = make_world()
    world.feed(b"abcdefghi")
    for _ in range(heartbeats):
        world.execute({"world.act": -1.0})
    original = world.state_dict()
    preview = world.input_state([255, 0])
    assert world.state_dict() == original
    assert preview["trials"] == original["trials"]
    path = tmp_path / "organ.json"
    save_state(path, original)
    restored = C16WorldOrgan()
    restored.load_state_dict(load_state(path))
    assert restored.state_dict() == world.state_dict()
    for _ in range(3):
        assert restored.execute({"world.act": 1.0}) == world.execute({"world.act": 1.0})
        assert restored.state_dict() == world.state_dict()


def test_generic_goal_forwarding_and_actual_execute_feedback():
    class GoalOrgan(EventOrgan):
        def describe(self):
            return CapabilitySpec("any", ("sense", "result"), {"move": (-1.0, 1.0)},
                                  targets={"result": -0.25})

        def observe(self):
            return {"sense": 0.5, "result": 0.0}

        def execute(self, actions):
            assert actions == {"move": -0.5}
            return {"sense": -0.5, "result": -0.125}

    class Core:
        pending = False

        def tick(self, observations, **kwargs):
            assert kwargs["targets"] == {"result": -0.25}
            assert kwargs["result_channels"] == ("result",)
            assert "forced_actions" not in kwargs
            return {}, {"move": -0.5}

        def learn(self, observations):
            assert observations == {"sense": -0.5, "result": -0.125}
            self.learned = True

        def develop(self):
            assert self.learned

    shell = LiveShell(GoalOrgan())
    shell.core = Core()
    shell.step_once()
    assert shell.step == 1


def test_goal_declarations_reject_answers_or_invalid_values():
    with pytest.raises(ValueError, match="observed result"):
        CapabilitySpec("port", ("sense",), {"move": (-1, 1)}, targets={"move": 1})
    for value in (float("nan"), float("inf"), 2, True):
        with pytest.raises(ValueError):
            CapabilitySpec("port", ("result",), {}, targets={"result": value})


def test_frozen_shell_never_learns_or_develops_but_lives_and_acts(monkeypatch):
    shell = shell_for(make_world())
    before = shell.core.state_dict()
    learn = shell.core.learn
    updates = []

    def settle(observations, *, update=True):
        updates.append(update)
        return learn(observations, update=update)

    def forbidden():
        pytest.fail("frozen shell called develop")

    monkeypatch.setattr(shell.core, "learn", settle)
    monkeypatch.setattr(shell.core, "develop", forbidden)
    chosen = []
    for _ in range(5):
        chosen.append(shell.step_once(adapt=False)[1])
    after = shell.core.state_dict()
    for field in ("input_weights", "gate_weights", "prediction_weights", "prediction_bias",
                  "action_effects", "observation_effects", "conditional_effects", "edges",
                  "rules", "learning_program", "learning_state", "memory", "growth_state",
                  "search_cursor", "rewrite_count", "last_parameter_credit", "contribution_ema"):
        assert after[field] == before[field], field
    assert updates == [False] * 5
    assert shell.step == shell.core.step_index == shell.organ.clock == 5
    assert any(a["state"] != b["state"] for a, b in zip(before["nodes"], after["nodes"]))
    assert chosen and shell.organ.last_outcome
    assert shell.organ.last_outcome["action"] == (1 if chosen[3]["world.act"] > 0 else
                                                  -1 if chosen[3]["world.act"] < 0 else 0)


def test_normal_path_still_learns_and_develops(monkeypatch):
    shell = shell_for()
    calls = []
    learn, develop = shell.core.learn, shell.core.develop

    def learning(observations):
        calls.append("learn")
        return learn(observations)

    def growing():
        calls.append("develop")
        return develop()

    monkeypatch.setattr(shell.core, "learn", learning)
    monkeypatch.setattr(shell.core, "develop", growing)
    shell.step_once()
    assert calls == ["learn", "develop"]


def test_old_life_and_world_attach_detach_keep_core_and_byte_continuity():
    shell = shell_for()
    shell.organ.feed(b"old life\x00")
    snapshot = shell.state_dict()
    snapshot["step"] = snapshot["core"]["step_index"] = 130000
    original = copy.deepcopy(snapshot)
    world = make_world()
    shell.load_state_dict(snapshot)
    core = shell.core
    # Loading the same old life into the new world migrates the body only.
    migrated = LiveShell(world, save_every=0)
    migrated.load_state_dict(snapshot)
    assert snapshot == original
    assert migrated.step == migrated.core.step_index == 130000
    assert migrated.organ.inner.state_dict() == shell.organ.state_dict()
    assert migrated.core.input_weights["read.bit.0"] == core.input_weights["read.bit.0"]
    assert [n.state for n in migrated.core.nodes] == [n.state for n in core.nodes]
    assert migrated.core.memory == core.memory
    shell.attach_organ(world)
    assert shell.core is core
    shell.step_once(adapt=False)
    continuing = copy.deepcopy(world.inner.state_dict())
    shell.attach_organ(world.inner)
    assert shell.core is core and shell.step == 130001
    assert shell.organ.state_dict() == continuing
    assert shell.core.prediction_channels == CharacterOrgan().describe().observation_channels
    assert shell.core.action_channels == tuple(CharacterOrgan().describe().action_limits)
    assert "world.act" not in shell.step_once(adapt=False)[1]
    assert shell.organ.clock == continuing["clock"] + 1
    assert shell.step == shell.core.step_index == 130002
    shell.step_once()  # removing the world also retains ordinary learning/growth
    assert shell.step == shell.core.step_index == 130003


def test_frozen_two_arms_resume_identically_without_file_side_effects(tmp_path):
    world = C16WorldOrgan(trials=balanced_trials(1, seed=2))
    world.feed(b"retained byte stream")
    a = shell_for(world)
    for _ in range(3):
        a.step_once(adapt=False)
    snapshot = a.state_dict()
    b = LiveShell(C16WorldOrgan(), save_every=0)
    b.load_state_dict(copy.deepcopy(snapshot))
    for _ in range(4):
        assert a.step_once(adapt=False) == b.step_once(adapt=False)
        assert a.organ.last_outcome == b.organ.last_outcome
    assert a.state_dict() == b.state_dict()
    assert a.save_path is b.save_path is None
    assert a.organ.inner.sink is b.organ.inner.sink is None
    assert list(tmp_path.iterdir()) == []


def test_removing_world_from_snapshot_keeps_legacy_world_role():
    world = make_world()
    world.feed(b"abcde")
    query(world)
    snapshot = world.state_dict()
    legacy = ClosedWorldOrgan()
    legacy.load_state_dict(snapshot)
    assert legacy.inner.state_dict() == world.inner.state_dict()
    assert legacy.describe().targets == {"read.motion": 1.0}
    assert all(not ch.startswith("world.") for ch in legacy.observe())


def test_actual_world_experience_fits_existing_context_sequence_evaluator():
    shell = shell_for(make_world())
    shell.organ.feed(b"actual bytes")
    sequence = []
    for _ in range(5):
        inputs = shell.organ.observe()
        _, actions = shell.step_once(adapt=False)
        sequence.append({"inputs": inputs, "actions": actions,
                         "targets": shell.organ.observe()})
    clone = type(shell.core).from_state_dict(shell.core.state_dict())
    memory = copy.deepcopy(clone.memory)
    err, predictions, _ = clone._exp_eval(clone, {"sequence": sequence}, learn=False)
    assert 0 <= err <= 2 and "world.result" in predictions
    assert sequence[3]["targets"]["world.result.present"] == 1.0
    assert clone.memory == memory


@pytest.mark.parametrize("action, result", [(0.0, 0.0), (-1.0, -1.0)])
def test_event_result_learns_only_the_real_query_feedback(monkeypatch, action, result):
    shell = shell_for(make_world())
    world, core = shell.organ, shell.core
    monkeypatch.setattr(core, "develop", lambda: None)
    # Keep a nonzero prediction on both the query and the presentation beat.
    chosen = dict.fromkeys(core.action_channels, 0.0) | {"world.act": action}
    monkeypatch.setattr(core, "_choose_actions", lambda *args, **kw: chosen)
    core.prediction_weights["world.result"][0] = 0.8
    before = list(core.prediction_weights["world.result"])
    while world.phase != "query":
        prediction, _ = shell.step_once()
        recorded = core.growth_state["exp_buffer"][-1]
        assert "world.result" not in recorded["targets"]
        assert recorded["next_observations"]["world.result"] == 0.0
        assert set(recorded["targets"]) == set(world.observe()) - {"world.result"}
        assert core.last_error == pytest.approx(sum(abs(v - prediction[ch]) for ch, v in
                                                   recorded["targets"].items()) / len(recorded["targets"]))
        assert core.prediction_weights["world.result"] == before
    _, actions = shell.step_once()
    assert actions["world.act"] == action and world.last_outcome["result"] == result
    assert core.growth_state["exp_buffer"][-1]["targets"]["world.result"] == result
    assert core.prediction_weights["world.result"] != before
    after_query = list(core.prediction_weights["world.result"])
    assert world.observe()["world.result.present"] == 1.0
    shell.step_once()
    assert core.last_observations["world.result.present"] == 1.0
    assert core.last_observations["world.result"] == result
    assert "world.result" not in core.growth_state["exp_buffer"][-1]["targets"]
    assert core.prediction_weights["world.result"] == after_query


def test_result_presence_masks_legacy_replay_scoring_learning_and_mapping():
    shell = shell_for(make_world())
    world, core = shell.organ, shell.core
    inputs = world.observe()
    actions = dict.fromkeys(core.action_channels, 0.0)
    absent = world.execute(actions)
    core.action_offsets["world.result"]["world.act"] = 0.2
    actions["world.act"] = 1.0
    legacy = {"inputs": inputs, "actions": actions, "targets": absent}
    curated = {**legacy, "targets": {"world.result": 0.0, "world.result.present": -1.0},
               "next_observations": absent}
    for sample in (legacy, curated):
        arm = core._clone_for_eval()
        _, pred, logits = core._exp_eval(arm, sample, learn=True)
        assert "world.result" in pred and "world.result" not in logits
        assert arm.action_offsets["world.result"]["world.act"] == 0.2
        assert "world.result" not in arm.growth_state["exp_buffer"][-1]["targets"]
    target = dict(absent, **{"world.result.present": 1.0})
    true_zero = {**curated, "targets": {"world.result": 0.0}, "next_observations": target}
    arm = core._clone_for_eval()
    score, pred, logits = core._exp_eval(arm, true_zero, learn=True)
    assert score == abs(pred["world.result"]) and "world.result" in logits
    assert arm.action_offsets["world.result"]["world.act"] != 0.2
    missing_only = {**curated, "targets": {"world.result": 0.0}}
    with pytest.raises(ValueError, match="no observed outcome"):
        core._exp_eval(core._clone_for_eval(), missing_only)
    _, _, sequence_logits = core._exp_eval(core._clone_for_eval(),
                                           {"sequence": [true_zero, missing_only]})
    assert sequence_logits["world.result"] == logits["world.result"]
    assert core._compare_arms(core._clone_for_eval(), core._clone_for_eval(),
                              [missing_only, true_zero], learn=True) == (0.0, 0.0)


def test_restore_result_presence_keeps_body_and_restarts_old_choice_evidence():
    shell = shell_for(make_world())
    before = copy.deepcopy(shell.state_dict())
    before["core"].pop("result_presence", None)
    before["core"]["growth_state"].update(choice_log=[{"step": 0}], exp_buffer=[{"historical": True}])
    restored = LiveShell(C16WorldOrgan(), save_every=0)
    restored.load_state_dict(before)
    assert restored.core.result_presence == restored.organ.describe().result_presence
    assert "choice_log" not in restored.core.growth_state
    assert restored.core.growth_state["exp_buffer"] == [{"historical": True}]
    assert restored.state_dict()["core"]["nodes"] == before["core"]["nodes"]
    assert restored.state_dict()["organ"] == before["organ"]
    restored.core.growth_state["choice_log"] = [{"step": 0}]
    roundtrip = LiveShell(C16WorldOrgan(), save_every=0)
    roundtrip.load_state_dict(restored.state_dict())
    assert roundtrip.core.growth_state["choice_log"] == [{"step": 0}]


def test_organ_replacement_rejects_incomplete_heartbeat():
    shell = shell_for()
    shell.pause("interrupted", incomplete=True)
    with pytest.raises(ShellPaused):
        shell.attach_organ(make_world())


@pytest.mark.parametrize("migration", ["load", "attach"])
def test_wire_change_filters_only_stale_short_samples_preserving_life_and_trials(migration):
    shell = shell_for()
    old = {"inputs": shell.organ.observe(), "actions": dict.fromkeys(shell.core.action_channels, 0.0),
           "targets": shell.organ.observe()}
    world = make_world()
    new = {"inputs": world.observe(), "actions": dict.fromkeys(world.describe().action_limits, 0.0),
           "targets": world.observe()}
    # Preserve compatible new samples (including sparse measurement sequences).
    seq = {"actions": new["actions"], "sequence": [dict(new, targets={"world.result": 1.0})]}
    shell.core.growth_state.update({"val_buffer": [old, seq], "exp_buffer": [old, new],
        "probation": [{"until_step": 130001, "credit": 7.0, "undo": [], "draw": {"draw_id": [1]}}],
        "delayed_credit": [{"until_step": 130512, "acc": 9.0}],
        "lifetime": {"0": {"credit": 12.0}}, "error_ema": .4})
    shell.progress = {"life": {"frozen": {"core": {"kept": True}}, "read_offset": 123}}
    before = shell.state_dict()
    if migration == "load":
        migrated = LiveShell(world, save_every=0)
        migrated.load_state_dict(before)
        shell = migrated
    else:
        shell.attach_organ(world)
    assert shell.core.growth_state["val_buffer"] == [seq]
    assert shell.core.growth_state["exp_buffer"] == [new]
    for key in ("probation", "delayed_credit", "lifetime", "error_ema"):
        assert shell.core.growth_state[key] == before["core"]["growth_state"][key]
    assert shell.core.memory == before["core"]["memory"]
    assert shell.progress == before["progress"]
    assert before["core"]["growth_state"]["exp_buffer"] == [old, new]
    # Removal is also a wire change: new-world samples cannot judge old text.
    shell.attach_organ(world.detach())
    assert shell.core.growth_state["val_buffer"] == []
    assert shell.core.growth_state["exp_buffer"] == []


def test_same_wires_keep_all_buffers_even_when_goal_or_organ_identity_changes():
    shell = shell_for(make_world())
    # State must be preserved on same-body restores; migration is not a general
    # cleanup/filter invoked at every load or every query phase transition.
    shell.core.growth_state.update(val_buffer=[{"historical": "keep"}], exp_buffer=[{"also": "keep"}])
    before = shell.state_dict()
    restored = LiveShell(C16WorldOrgan(), save_every=0)
    restored.load_state_dict(before)
    assert restored.core.growth_state == shell.core.growth_state
    same = make_world(-1)
    same.organ_id = "other-identity-same-wires"
    restored.attach_organ(same)
    assert restored.core.growth_state == shell.core.growth_state


def test_expired_trial_waits_for_new_compatible_consequences_after_migration(monkeypatch):
    shell = shell_for()
    old = {"inputs": shell.organ.observe(), "actions": dict.fromkeys(shell.core.action_channels, 0.0),
           "targets": shell.organ.observe()}
    trial = {"until_step": 0, "undo": [], "credit": 2.0}
    shell.core.growth_state.update(val_buffer=[old], exp_buffer=[old], probation=[trial])
    shell.attach_organ(make_world())
    calls = []

    def settle(state, probation, buffer):
        assert probation == [trial]
        assert all(set(exp["inputs"]) == set(shell.core.prediction_channels) for exp in buffer)
        calls.append(buffer)

    monkeypatch.setattr(shell.core, "_settle_probation_inner", settle)
    shell.core._settle_probation()
    assert calls == []
    assert shell.core.growth_state["probation"] == [trial]
    shell.step_once()
    assert calls == []  # tick occurred before the first compatible consequence
    shell.core._settle_probation()
    assert len(calls) == 1
    assert all(item.get("reason") != "harmful_revert" for item in shell.core.growth_state.get("recent", []))


@pytest.mark.parametrize("constructor", [lambda: WorldTrial("x", 0, 1, (3,)),
    lambda: WorldTrial("x", 1, 1, (256,)), lambda: balanced_trials(-1),
    lambda: balanced_trials(1, distractors=0), lambda: balanced_trials(noise_alphabet=()),
    lambda: C16WorldOrgan(trials=[WorldTrial("x", 1, 1, (3,))], phase_index=4)])
def test_invalid_world_inputs_are_rejected(constructor):
    with pytest.raises(ValueError):
        constructor()
