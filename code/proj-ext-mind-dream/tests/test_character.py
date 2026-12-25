"""Raw character transport and real learning through the existing single core."""

from pathlib import Path
import json
import subprocess
import sys

import pytest

from mind_seed.core import CoreConfig, SeedCore
from mind_seed.gate import GoalSpec
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import sha256_json


def parameter_digest(core):
    state = core.state_dict()
    parameters = {key: state[key] for key in (
        "input_weights", "prediction_weights", "prediction_bias",
        "observation_effects", "action_effects",
    )}
    parameters["edges"] = [(edge["source"], edge["target"], edge["weight"])
                           for edge in state["edges"]]
    parameters["node_biases"] = [node["bias"] for node in state["nodes"]]
    return sha256_json(parameters)


def command(byte):
    return {"write.present": 1.0,
            **{f"write.bit.{i}": 1.0 if byte & (1 << i) else -1.0 for i in range(8)}}


def test_character_port_transports_every_utf8_byte_without_turn_rules():
    data = "你😀\nA".encode("utf-8")
    port = CharacterOrgan()
    port.feed(data)
    delivered = []
    port.sink = delivered.append
    for byte in data:
        assert port.read() == bytes([byte])
        observation = port.observe()
        assert observation.payload["read.present"] == 1.0
        # Emitting while input is present is permitted: no turn-taking policy here.
        port.execute(command(byte))
    assert port.read() == b""
    assert b"".join(delivered) == data
    assert bytes(port.outputs) == data
    assert port.bytes_read == len(data)
    assert port.observe().payload["read.present"] == -1.0


def test_character_experience_changes_parameters_and_reload_continues_same_subject(tmp_path):
    port = CharacterOrgan()
    port.feed(b"AB" * 24)
    runtime = SeedRuntime.local(SeedCore(CoreConfig(seed=7)), port, checkpoint_dir=tmp_path,
                                goals={"read.present": 1.0})
    before = parameter_digest(runtime.core)
    for _ in range(17):
        runtime.tick()
    after = parameter_digest(runtime.core)
    assert after != before
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    assert parameter_digest(restored.core) == after
    runtime.checkpoints = None  # comparison only; the restored subject owns persistence
    for _ in range(9):
        assert restored.tick() == runtime.tick()
        assert restored.state_digest() == runtime.state_digest()
    assert parameter_digest(restored.core) != after


def test_character_no_output_is_a_transport_option_and_restore_never_replays_sink():
    port = CharacterOrgan()
    port.feed(b"Z")
    called = []
    port.sink = called.append
    port.execute({"write.present": -1.0})
    assert port.bytes_read == 1 and port.outputs == [] and called == []
    port.execute_command("one", command(65))
    state = port.state_dict()
    restored = CharacterOrgan()
    restored.sink = called.append
    restored.load_state_dict(state)
    assert b"".join(called) == b"A"
    restored.execute_command("one", command(65))
    assert b"".join(called) == b"A"


def test_feedback_objective_on_the_character_body_uses_bounded_joint_fallback():
    from mind_seed.gate import GoalSpec
    core = SeedCore(CoreConfig(seed=13, exploration=0))
    port = CharacterOrgan()
    port.feed(b"A")
    runtime = SeedRuntime.local(core, port)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    record = runtime.tick()
    assert set(record["actions"]) == set(port.describe().action_limits)
    assert all(value in (-1.0, 1.0) for value in record["actions"].values())
    runtime.feedback("teacher.1", record["command_id"], 1, authority="owner")


def test_character_cli_resumes_all_state_without_replaying_input(tmp_path):
    root = Path(__file__).resolve().parents[1]
    args = [sys.executable, "-m", "mind_seed.cli", "teach"]
    split, full = tmp_path / "split", tmp_path / "full"

    def run(options):
        process = subprocess.run(args + options, cwd=root, capture_output=True,
                                 encoding="utf-8", timeout=30)
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout)

    run(["--text", "AB" * 16, "--goal-feedback", "--steps", "11", "--quiet",
         "--checkpoint-dir", str(split)])
    continued = run(["--resume", "--steps", "21", "--quiet", "--checkpoint-dir", str(split)])
    uninterrupted = run(["--text", "AB" * 16, "--goal-feedback", "--steps", "32", "--quiet",
                         "--checkpoint-dir", str(full)])
    assert continued["runtime_digest"] == uninterrupted["runtime_digest"]
    assert continued["bytes_read_total"] == 32
    assert continued["parameters_changed"] is True


def test_character_cli_reports_one_complete_utf8_lesson_and_feedback_only_does_not_tick(tmp_path):
    root = Path(__file__).resolve().parents[1]
    args = [sys.executable, "-m", "mind_seed.cli", "teach", "--quiet",
            "--checkpoint-dir", str(tmp_path)]

    def run(options):
        process = subprocess.run(args + options, cwd=root, capture_output=True,
                                 encoding="utf-8", timeout=30)
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout)

    first = run(["--text", "你好。", "--goal-feedback"])
    assert first["bytes_read_total"] == 9
    assert first["bytes_pending"] == 0
    assert first["lesson_command_count"] == 9
    assert first["first_command_id"]
    assert first["last_command_id"]
    assert first["first_command_id"] != first["last_command_id"]
    assert first["lesson_id"]

    feedback = tmp_path / "feedback.json"
    feedback.write_text(json.dumps({"evaluation_id": "lesson.evaluation",
                                    "lesson_id": first["lesson_id"], "value": 1}),
                         encoding="utf-8")
    second = run(["--resume", "--feedback", str(feedback), "--steps", "0"])
    assert second["evaluations"] == 1
    assert second["lesson_command_count"] == 9
    assert second["start_step"] == second["end_step"]


def test_character_cli_split_input_continues_the_same_lesson(tmp_path):
    root = Path(__file__).resolve().parents[1]
    args = [sys.executable, "-m", "mind_seed.cli", "teach", "--quiet"]

    def run(*options):
        process = subprocess.run(args + list(options), cwd=root, capture_output=True,
                                 encoding="utf-8", timeout=30)
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout)

    split_dir = tmp_path / "split"
    full_dir = tmp_path / "full"
    first = run("--text", "你好。", "--goal-feedback", "--steps", "3",
                "--checkpoint-dir", str(split_dir))
    continued = run("--resume", "--steps", "6", "--checkpoint-dir", str(split_dir))
    full = run("--text", "你好。", "--goal-feedback", "--checkpoint-dir", str(full_dir))
    assert continued["lesson_id"] == first["lesson_id"] == full["lesson_id"]
    assert continued["lesson_command_count"] == 9
    assert continued["first_command_id"] == full["first_command_id"]
    assert continued["last_command_id"] == full["last_command_id"]
    assert continued["runtime_digest"] == full["runtime_digest"]


def test_receipt_and_output_retirement_waits_for_durable_result(tmp_path, monkeypatch):
    monkeypatch.setattr(SeedCore, "_choose_actions", lambda *args, **kwargs: command(65))
    port = CharacterOrgan()
    port.feed(b"AB")
    delivered = []
    port.sink = delivered.append
    runtime = SeedRuntime.local(SeedCore(), port, checkpoint_dir=tmp_path,
                                goals={"read.present": 1.0})
    runtime.begin_lesson("pending.output")
    commit = runtime.checkpoints.commit

    def fail_final_commit(state, previous, sequence, *, interval):
        if state["pending_effect"] is None and state["core"]["step_index"] == 1:
            raise OSError("result commit interrupted")
        return commit(state, previous, sequence, interval=interval)

    monkeypatch.setattr(runtime.checkpoints, "commit", fail_final_commit)
    with pytest.raises(OSError, match="result commit"):
        runtime.tick()
    command_id = runtime.pending_effect["id"]
    assert port.commands[command_id]["status"] == "done"
    assert port.outputs == [65] and delivered == [b"A"]
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.organ.commands[command_id]["status"] == "done"
    result = restored.reconcile_pending()
    assert result["status"] == "SETTLED"
    assert restored.core.step_index == 1
    assert restored.organ.commands == {} and restored.organ.outputs == []
    assert restored.organ.queue == [66] and restored.organ.cursor == 0
    assert delivered == [b"A"]
    events = restored.core.all_events()
    assert events[-1]["payload"]["lesson_id"] == "pending.output"


def test_legacy_lifetime_state_migrates_without_changing_core_or_unrated_context(tmp_path, monkeypatch):
    monkeypatch.setattr(SeedCore, "_choose_actions", lambda *args, **kwargs: command(65))
    port = CharacterOrgan()
    port.feed(b"AB")
    runtime = SeedRuntime.local(SeedCore(), port, checkpoint_dir=tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    # Produce the previous representation with genuine executed/graded actions.
    with monkeypatch.context() as old:
        old.setattr(runtime, "_settled_organ_state", lambda records: port.state_dict())
        old.setattr(runtime, "_compact_evaluated_records", lambda records: False)
        rated = runtime.tick()["command_id"]
        runtime.feedback("old.score", rated, 1, authority="owner")
        unrated = runtime.tick()["command_id"]
    state = runtime.state_dict()
    # That representation predates protected replay episodes as well as
    # receipt retirement. Do not mix new replay claims with old full records.
    state.update(rewrite_episodes=[], rewrite_due=None, rewrite_status=None)
    runtime.checkpoints.save(state, runtime.sequence)
    core_digest = runtime.core.state_digest()
    budget = runtime.remaining_budget
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.core.state_digest() == core_digest
    assert restored.remaining_budget == budget
    assert restored.records[rated]["context"] is None
    assert restored.records[rated]["context_digest"] == sha256_json(state["records"][rated]["context"])
    assert restored.records[unrated] == state["records"][unrated]
    assert restored.organ.commands == {} and restored.organ.outputs == []
    assert restored.feedback("old.score", rated, 1, authority="owner")["status"] == "ALREADY_SETTLED"
    restored.feedback("new.score", unrated, -1, authority="owner")


def test_capacity_rejection_happens_before_preparing_an_external_effect(tmp_path):
    port = CharacterOrgan()
    port.feed(b"A")
    runtime = SeedRuntime.local(SeedCore(), port, checkpoint_dir=tmp_path,
                                goals={"read.present": 1.0})
    for i in range(4096):
        port.commands[f"external.{i}"] = {"status": "started"}
    before = runtime.state_digest()
    with pytest.raises(ValueError, match="journal is full"):
        runtime.tick()
    assert runtime.state_digest() == before
    assert runtime.pending_effect is None
    assert port.read() == b"A" and port.clock == 0
    assert runtime.checkpoints.latest() is None


def test_explicit_not_executed_cancellation_preserves_subject_and_input(tmp_path):
    class RejectedCommand(CharacterOrgan):
        def execute_command(self, command_id, actions):
            raise ValueError("rejected before execution")

        def query_command(self, command_id):
            return {"status": "not_executed"}

    port = RejectedCommand()
    port.feed(b"B")
    runtime = SeedRuntime.local(SeedCore(), port, checkpoint_dir=tmp_path,
                                goals={"read.present": 1.0})
    core_digest, budget = runtime.core.state_digest(), runtime.remaining_budget
    with pytest.raises(RuntimeError, match="organ execution failed"):
        runtime.tick()
    command_id = runtime.pending_effect["id"]
    assert runtime.reconcile_pending() == {"status": "CANCELLED", "command_id": command_id}
    assert runtime.pending_effect is None and runtime.halted is None
    assert runtime.core.state_digest() == core_digest and runtime.remaining_budget == budget
    assert port.read() == b"B" and port.clock == 0
    assert CharacterOrgan().query_command("missing")["status"] == "unknown"


def test_character_cli_reports_each_output_and_silence_after_retirement(tmp_path, monkeypatch, capsys):
    from mind_seed.cli import main

    def select(core, *args, **kwargs):
        return ({**command(65), "write.present": -1.0}
                if core.step_index == 1 else command(65 + core.step_index // 2))

    monkeypatch.setattr(SeedCore, "_choose_actions", select)
    assert main(["teach", "--text", "ABC", "--goal-feedback",
                 "--checkpoint-dir", str(tmp_path)]) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [record["output_hex"] for record in records[:-1]] == ["41", "", "42"]
    assert records[-1]["output_hex"] == "4142"
