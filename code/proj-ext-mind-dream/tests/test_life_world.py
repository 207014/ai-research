"""Life-world gates: time channel, closed-loop agency, old-life migration,
context-carrying whole-item judge, autonomous closed-loop living. Not capability
claims; these pin the charter §4/§10 causal chain and continuity."""
from types import SimpleNamespace

import pytest

from seed.core import CoreConfig, Edge, SeedCore
from seed.organ import CharacterOrgan
from seed.persist import load_state, save_state
from seed.shell import LiveShell
from seed.world import C16WorldOrgan, ClosedWorldOrgan, WorldTrial
from scripts import world_live, world_measurements
from scripts.world_eval import byte_obs

NEUTRAL = {f"write.bit.{i}": -1.0 for i in range(8)} | {"write.present": -1.0}


def emit(byte):
    return {f"write.bit.{i}": (1.0 if byte & (1 << i) else -1.0) for i in range(8)} | {
        "write.present": 1.0}


def test_stream_measures_the_arrival_after_an_emission_and_hears_self_during_quiet():
    for value, score in ((0, 1.), (1, .75), (255, -1.)):
        organ = ClosedWorldOrgan(stream_training=True)
        organ.feed(bytes([90, 0]))
        assert organ.observe()["read.agreement.present"] == -1
        result = organ.execute(emit(value))
        assert result["read.agreement"] == score and result["read.agreement.present"] == 1
        assert organ.bytes_read == 1 and organ.read() == b"\x00"
        organ.visitor = {"input": [81], "elapsed": 0, "duration": 4}
        assert organ.observe()["read.bit.0"] == 1
        result = organ.execute(emit(3))
        assert result["read.self"] == 1 and result["read.agreement.present"] == -1
        resumed = ClosedWorldOrgan()
        resumed.load_state_dict(organ.state_dict())
        assert resumed.observe() == result
        assert resumed.bytes_read == 1 and resumed.read() == b"\x00"


def test_time_wires_and_silence_are_perceived_and_state_evolves():
    organ = CharacterOrgan()
    shell = LiveShell(organ, save_path=None, save_every=0,
                      config=CoreConfig(seed=1, initial_nodes=4, initial_edges=4))
    shell.load_or_birth()
    obs = organ.observe()
    assert "read.clock" in obs and "read.silence" in obs
    states = []
    for _ in range(6):  # nobody feeds: life still heartbeats and internally evolves
        shell.step_once()
        states.append([n.state for n in shell.core.nodes])
        obs = organ.observe()
    assert obs["read.present"] == -1.0
    assert organ.silence == 6
    assert any(a != b for a, b in zip(states, states[1:]))  # internal activity in silence


@pytest.mark.parametrize("organ_type", [CharacterOrgan, ClosedWorldOrgan])
def test_silence_counts_empty_input_heartbeats_with_or_without_emission(organ_type):
    organ = organ_type()
    assert organ.execute(NEUTRAL)["read.silence"] == -15 / 16
    organ.feed(b"")
    assert organ.silence == 1
    obs = organ.execute(emit(ord("a")))
    assert obs["read.present"] == -1.0
    assert obs["read.silence"] == -14 / 16
    assert organ.silence == organ.clock == 2
    assert organ.drain_outputs() == b"a"

    organ.feed(b"\x00")
    obs = organ.observe()
    assert obs["read.present"] == 1.0
    assert obs["read.silence"] == -1.0 and organ.silence == 0
    obs = organ.execute(NEUTRAL)  # consumes the last byte, not an empty heartbeat
    assert obs["read.present"] == -1.0
    assert obs["read.silence"] == -1.0
    assert organ.execute(NEUTRAL)["read.silence"] == -15 / 16


def test_closed_loop_emission_causally_changes_next_input():
    organ = ClosedWorldOrgan()
    organ.feed(b"abcde")
    before = organ.bytes_read
    organ.execute(emit(ord("b")))  # matches next byte -> story continues faster
    assert organ.bytes_read == before + 2
    held = organ.read()
    organ.execute(emit(ord("z")))  # mismatch -> story stalls
    assert organ.read() == held
    assert organ.stalls == 1
    obs = organ.execute(NEUTRAL)  # no emission -> stream advances 1
    assert organ.read() != held
    assert obs["read.present"] == 1.0 and obs["read.silence"] == -1.0


def test_read_motion_reports_stream_displacement_and_omits_unscorable_terminal_emission():
    def execute(data, action):
        organ = ClosedWorldOrgan()
        organ.feed(data)
        return organ, organ.execute(action)

    stopped, stopped_obs = execute(b"ab", emit(ord("z")))
    walked_one, one_obs = execute(b"ab", NEUTRAL)
    walked_two, two_obs = execute(b"ab", emit(ord("b")))
    assert [stopped_obs["read.motion"], one_obs["read.motion"], two_obs["read.motion"]] == [-1, 0, 1]
    assert all(obs["read.motion.present"] == 1 for obs in (stopped_obs, one_obs, two_obs))
    assert [stopped.bytes_read, walked_one.bytes_read, walked_two.bytes_read] == [0, 1, 2]

    terminal, terminal_obs = execute(b"a", emit(ord("z")))
    assert terminal_obs["read.motion.present"] == -1
    assert terminal_obs["read.motion"] == 0
    assert terminal.stalls == terminal.repeats == 0
    assert terminal.bytes_read == 0 and terminal.clock == 1


@pytest.mark.parametrize("timing,noise", [("visible", ()), ("short", (8,)), ("delayed", (8, 41))])
def test_reaction_window_moves_before_the_only_scored_action(timing, noise):
    def make(instruction):
        world = C16WorldOrgan(trials=[WorldTrial("case", 1, instruction, noise, timing)],
                              reaction_window=True)
        world.feed(b"abcdefghij")
        return world

    left, right, opposite = make(1), make(1), make(-1)
    worlds = (left, right, opposite)
    for _ in range(1 + len(noise)):
        assert left.observe() == right.observe() == opposite.observe()
        for world in worlds:
            world.execute({"world.act": 1})

    announced = left.observe()
    assert left.phase == "instruction"
    assert announced["world.instruction"] == 1
    assert opposite.observe() == announced | {"world.instruction": -1.0}
    clock = left.clock
    for world in worlds:
        assert world.choice_axis is None and world.describe().targets == {"read.motion": 1.0}
        world.execute({"world.act": 1})
        assert world.phase == "reaction"
        assert world.choice_axis is None and world.describe().targets == {"read.motion": 1.0}
        assert world.observe()["world.instruction"] == 0

    positions = [world.execute({"world.act": action})
                 for world, action in zip(worlds, (-1, 1, -1), strict=True)]
    assert positions[0] == positions[2]  # matched histories differ only at the announcement
    assert positions[0] == positions[1] | {"world.position": -0.5}
    assert positions[1]["world.position"] == 0.5
    for world in worlds:
        assert world.clock == clock + 2 and world.phase == "query"
        assert world.bytes_read == world.clock  # position and text advanced on real heartbeats
        assert world.choice_axis == "world.act" and world.choice_result == "world.result"
        assert world.describe().targets == {"world.result": 1.0, "read.motion": 1.0}
        assert not world.last_outcome and world.observe()["world.result.present"] == -1

    restored = C16WorldOrgan()
    restored.load_state_dict(left.state_dict())
    assert restored.observe() == left.observe()
    results = [world.execute({"world.act": 1}) for world in (*worlds, restored)]
    assert [obs["world.position"] for obs in results] == [0.0, 1.0, 0.0, 0.0]
    assert [obs["world.result"] for obs in results] == [1.0, 1.0, -1.0, 1.0]
    assert all(obs["world.result.present"] == 1 for obs in results)
    assert left.execute({})["world.position"] == 0 and left.phase == "idle"


def test_old_nine_channel_life_migrates_time_channels_without_reset():
    old = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4),
                   prediction_channels=tuple(f"read.bit.{i}" for i in range(8)) + ("read.present",),
                   action_channels=tuple(NEUTRAL))
    old.input_weights["read.bit.0"][0] = 0.777
    state = {"core": old.state_dict(), "organ": CharacterOrgan().state_dict(),
             "step": 0, "progress": {}}
    shell = LiveShell(CharacterOrgan(), save_path=None, save_every=0)
    shell.load_state_dict(state)
    assert "read.clock" in shell.core.prediction_channels
    assert "read.silence" in shell.core.prediction_channels
    assert shell.core.input_weights["read.bit.0"][0] == 0.777  # learned weight preserved
    assert len(shell.core.input_weights["read.clock"]) == shell.core.node_count
    assert shell.core.gate_weights["read.clock"] == [0.0] * shell.core.node_count
    shell.step_once()  # lives with the new channels


def test_judge_sequence_is_context_carrying_and_whole_item():
    spec = CharacterOrgan().describe()
    core = SeedCore(CoreConfig(seed=5, initial_nodes=4, initial_edges=4),
                    prediction_channels=spec.observation_channels,
                    action_channels=tuple(NEUTRAL))
    item = b"abcd"
    exp = world_measurements.item_sequence(item, prefix_len=2)
    err, pred, logits = core._exp_eval(core, exp, learn=False)
    assert 0.0 <= err <= 2.0
    assert set(pred) >= {"read.bit.0"}
    measured = [s for s in exp["sequence"] if s["targets"]]
    assert len(measured) == len(item) - 2  # whole answer region measured, prefix lived


def test_autonomous_closed_loop_life_runs_and_continues(tmp_path, monkeypatch):
    train = tmp_path / "train.txt"
    train.write_bytes(b"hello world\nfoo bar\n" * 8)
    save = tmp_path / "subject.json"
    monkeypatch.setattr(world_live, "LIFE_SAVE", save)
    monkeypatch.setattr(world_live, "LIFE_TRAIN", train)

    first = world_live.main(30, birth=True)
    assert first["status"] == "completed" and first["net_steps"] == 30
    first_query = first["reaction_queries"][0]
    assert first_query["instruction_step"] == first_query["step"] - 2
    assert first_query["instruction_to_action_reachability"] == "reachable"
    assert "world.act" in first["tissue_start"]["cells"][0]["sockets"]
    # Resume follows the birth material, not whatever happens to be today's default.
    monkeypatch.setattr(world_live, "LIFE_TRAIN", tmp_path / "unrelated.txt")
    second = world_live.main(20)
    assert second["status"] == "completed" and second["start_step"] == 30
    assert second["net_steps"] == 20 and second["saved_step"] == 50
    relations = second["actual_delta"]["relations"]
    assert sum(row["positive"] + row["negative"] + row["zero"] for row in relations.values()) > 0

    before = save.read_bytes()
    with pytest.raises(FileExistsError):
        world_live.main(1, birth=True)
    train.write_bytes(b"changed corpus\n")
    with pytest.raises(ValueError, match="training material changed"):
        world_live.main(1)
    assert save.read_bytes() == before


def test_live_world_finishes_legacy_batch_then_scores_first_new_query(tmp_path, monkeypatch):
    train = tmp_path / "train.txt"
    train.write_bytes(b"hello world\n" * 20)
    save = tmp_path / "subject.json"
    monkeypatch.setattr(world_live, "LIFE_SAVE", save)
    old = world_live._life_batch(0, world_live.LEGACY_LIFE_VERSION)
    body = C16WorldOrgan(trials=old)
    shell = LiveShell(body, save_every=0, config=CoreConfig(initial_nodes=1, initial_edges=0))
    shell.load_or_birth()
    relations = world_live._timing_rows(*world_live.MOVEMENTS, *world_live.OUTCOMES)
    for _ in range(sum(trial.beats() for trial in old) - 2):
        trial, phase = body.trial, body.phase
        shell.step_once(adapt=False)
        if phase == "query":
            row = relations[trial.timing]
            action, result = body.last_outcome["action"], body.last_outcome["result"]
            row[world_live._movement(action)] += 1
            row["positive" if result > 0 else "negative" if result < 0 else "zero"] += 1
    assert body.phase == "query" and shell.step == body.clock == 46
    shell.progress["life"] = {"version": world_live.LEGACY_LIFE_VERSION,
                              "file": world_live.file_identity(train), "batch": 0,
                              "read_offset": 0, "fed": 0, "consumed": 0, "seen_offset": 0,
                              "start": {"step": 0}, "processed": shell.step, "relations": relations}
    save_state(save, shell.state_dict())

    cutovers = []
    original = SeedCore.start_world_evidence

    def record(core):
        cutovers.append(core.step_index)
        assert "world.position" in core.prediction_channels
        return original(core)

    def scored(rows):
        return sum(sum(row[k] for k in world_live.OUTCOMES) for row in rows.values())

    monkeypatch.setattr(SeedCore, "start_world_evidence", record)
    old_report = world_live.main(2)
    assert old_report["saved_step"] == 48 and not cutovers
    assert scored(old_report["actual_delta"]["legacy_relations"]) == 1
    assert scored(old_report["actual_delta"]["relations"]) == 0
    assert old_report["first_scored_reaction_query"] is None
    completed_old = load_state(save)
    assert completed_old["progress"]["life"]["version"] == world_live.LEGACY_LIFE_VERSION

    first = world_live._life_batch(1)[0]
    prequery = first.beats(reaction_window=True) - 2
    before_query = world_live.main(prequery)
    assert cutovers == [48]
    assert before_query["reaction_start_batch"] == 1
    assert before_query["first_scored_reaction_query"] is None
    assert sum(before_query["actual_delta"]["reaction_movements"][first.timing][k]
               for k in world_live.MOVEMENTS) == 1
    staged = load_state(save)
    assert staged["step"] == staged["core"]["step_index"] == staged["organ"]["inner"]["clock"] == 48 + prequery
    life = staged["progress"]["life"]
    assert life["batch"] == 1 and life["version"] == world_live.LIFE_VERSION
    assert life["legacy_relations"] == completed_old["progress"]["life"]["relations"]
    assert scored(life["legacy_relations"]) == 12 and scored(life["relations"]) == 0

    scored_report = world_live.main(1)
    finished = load_state(save)
    assert cutovers == [48]
    assert scored(scored_report["actual_delta"]["relations"]) == 1
    assert scored(scored_report["actual_delta"]["legacy_relations"]) == 0
    assert scored_report["first_scored_reaction_query"] == {
        "step": 49 + prequery, "timing": first.timing, **finished["organ"]["last_outcome"]}
    assert finished["organ"]["last_outcome"]["instance_id"] == first.instance_id
    query, = scored_report["reaction_queries"]
    assert query["instruction_to_action_reachability"] == "unknown"
    assert query["instruction_step"] is None and query["reaction_origin"] is None
    assert query["nonexplored"] is not True
    assert scored(scored_report["nonexplored_relations"]) == 0


def test_live_receipt_tissue_uses_action_contacts_and_nonzero_links():
    contacts = {"world.instruction": (0,), "world.act": (1,)}
    core = SimpleNamespace(
        nodes=[SimpleNamespace(uid=i, parent_uid=None, contact_path=str(i)) for i in range(2)],
        prediction_channels=("world.instruction",), action_channels=("world.act",),
        _contact_indices=contacts.__getitem__, edges=[Edge(0, 1, 0.0), Edge(1, 0, -0.5)],
    )
    tissue = world_live._tissue(core)
    assert [cell["sockets"] for cell in tissue["cells"]] == [["world.instruction"], ["world.act"]]
    assert tissue["links"] == [[1, 0]]


@pytest.mark.parametrize("reaction_edges,query_edges,split,expected", [
    ([(0, 1, 0.5)], [(1, 2, -0.5)], False, "reachable"),
    ([], [(0, 1, 0.5), (1, 2, -0.5)], False, "unreachable"),
    ([(0, 1, 0.0)], [(1, 2, -0.5)], False, "unreachable"),
    ([(0, 1, 0.5)], [(1, 2, -0.5)], True, "unknown"),
    ([], [(0, 2, 0.5)], False, "reachable"),
])
def test_live_receipt_follows_one_nonzero_edge_per_beat(reaction_edges, query_edges, split, expected):
    contacts = {"world.instruction": (0,), "world.act": (2,)}
    core = SimpleNamespace(nodes=[SimpleNamespace(uid=i, last_wake=0) for i in range(3)], neural_clock=1,
                           _contact_indices=contacts.__getitem__, step_index=1,
                           edges=[Edge(0, 1, 1.0), Edge(1, 2, 1.0)])
    trace = world_live._InstructionReach(core)
    trace.before_action("instruction")
    core.edges = [Edge(*edge) for edge in reaction_edges]
    trace.before_action("reaction")
    if split:
        # Even restoration before query cannot bridge the intervening UID exit.
        trace.after_beat({0, 2, 3})
    core.edges = [Edge(*edge) for edge in query_edges]
    trace.before_action("query")
    assert trace.status == expected and trace.instruction_step == 1


@pytest.mark.parametrize("exploration_origin", ["birth_sample", "birth_wide_goal"])
def test_live_receipt_counts_nonexplored_wrong_and_neutral(tmp_path, monkeypatch, exploration_origin):
    train, save = tmp_path / "train.txt", tmp_path / "subject.json"
    train.write_bytes(b"hello world\n")
    monkeypatch.setattr(world_live, "LIFE_SAVE", save)
    test_block = world_live._life_batch(0)[:4]
    positive_cue = test_block[0].cue
    choices = {}
    step = 0
    for trial in test_block:
        step += trial.beats(reaction_window=True)
        query = step - 2  # zero-based core.step_index at selection
        expected = trial.cue * trial.instruction
        if trial.cue == positive_cue:
            choices[query] = (expected if trial.instruction == 1 else 0), "program"
        else:
            choices[query] = -expected, "birth_goal"
            if trial.instruction == 1:
                choices[query - 1] = 1, exploration_origin

    def select(core, goals, limits, action_values=None, *, samples=None, contacts=None):
        value, origin = choices.get(core.step_index, (0, "birth_neutral"))
        core.last_selection = {"channel_origins": dict.fromkeys(limits, "birth_neutral")
                               | {"world.act": origin}}
        return dict.fromkeys(limits, 0) | {"world.act": value}

    monkeypatch.setattr(SeedCore, "_choose_actions", select)
    report = world_live.main(step, birth=True, train_path=train)
    timing = test_block[0].timing
    assert report["nonexplored_relations"][timing] == {"positive": 1, "negative": 1, "zero": 1}
    assert len(report["reaction_queries"]) == 4
    by_result = sorted((row["result"], row["nonexplored"]) for row in report["reaction_queries"])
    assert by_result == [(-1, False), (-1, True), (0, True), (1, True)]
    pair = report["opposite_instructions"][timing]
    assert (pair["pairs"], pair["neither_explored"], pair["switched"],
            pair["switched_neither_explored"], pair["both_correct_neither_explored"]) == (2, 1, 1, 0, 0)


def test_live_receipt_ends_at_last_successful_save(tmp_path, monkeypatch):
    train, save = tmp_path / "train.txt", tmp_path / "subject.json"
    train.write_bytes(b"hello world\n")
    monkeypatch.setattr(world_live, "LIFE_SAVE", save)
    trials = world_live._life_batch(0)
    first_end = trials[0].beats(reaction_window=True)
    second_end = first_end + trials[1].beats(reaction_window=True)
    monkeypatch.setattr(world_live, "SAVE_EVERY", first_end)
    save_original = LiveShell.save

    def fail_after_first(shell):
        if shell.step > first_end:
            raise OSError("test: interrupted save")
        return save_original(shell)

    monkeypatch.setattr(LiveShell, "save", fail_after_first)
    report = world_live.main(second_end, birth=True, train_path=train)
    saved = load_state(save)
    assert report["status"] == "paused" and saved["step"] == report["saved_step"] == first_end
    query, = report["reaction_queries"]
    assert query["step"] == first_end - 1
    relations = report["actual_delta"]["relations"]
    assert sum(row[key] for row in relations.values() for key in world_live.OUTCOMES) == 1
    assert "reaction_queries" not in saved["progress"]["life"]
    assert "before_action" not in saved["organ"]


@pytest.mark.parametrize("index,extra_before,practice_count", [(2, 0, 8), (6, 160, 4), (10, 240, 0), (11, 240, 0)])
def test_practice_clock_counts_only_prior_extra_beats(index, extra_before, practice_count):
    start = 2
    old = world_live._life_batch(index)
    batch = world_live._life_batch(index, practice_start=start)
    assert batch[practice_count:] == old
    elapsed = 48 + (index - 1) * 72 + extra_before
    cursor = min(practice_count + 1, len(batch))
    clock = elapsed + sum(t.beats(reaction_window=True) for t in batch[:cursor])
    body = SimpleNamespace(reaction_window=True, trials=batch, clock=clock, phase_index=0, trial_index=cursor)
    shell = SimpleNamespace(organ=body, step=clock)
    progress = dict(batch=index, version=world_live.LIFE_VERSION, reaction_start_batch=1, practice_start_batch=start)
    world_live._validate_relation_cursor(shell, progress)
    body.clock += 1
    with pytest.raises(ValueError, match="heartbeat"):
        world_live._validate_relation_cursor(shell, progress)
