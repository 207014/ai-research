"""A refused runtime snapshot never partially replaces the live entity."""
import copy

import pytest
import torch

from brain3.continuous import Brain3Runtime
from brain3.persistent_memory import PersistentMemoryStore
from tests.test_runtime_loop import make_runtime


def same_tree(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same_tree(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            same_tree(a, b)
    else:
        assert left == right


def corrupted(data, case):
    if case == "memory_tick_missing":
        del data["memory_tick"]
    elif case == "uuid":
        data["memory"]["store_uuid"] = "wrong"
    elif case == "version":
        data["memory"]["latest_version"] += 1
    elif case == "tokenizer":
        data["memory"]["tokenizer_sha256"] = "0" * 64
    elif case == "partition":
        data["memory"]["partition"] = "another"
    elif case == "radii_nan":
        data["radii"]["state_radius"] = float("nan")
    elif case == "state_nan":
        data["thought"]["state"][0, 0] = float("nan")
    elif case == "shape":
        data["thought"]["state"] = data["thought"]["state"][:, :-1]
    elif case == "token":
        data["thought"]["timeline_ids"][0] = -1
    elif case == "stream":
        data["dialogue"]["stream_id"] = "invalid"
    elif case == "log":
        data["observation_log"][0]["known_at"] = 900
    elif case == "progress":
        data["thought"]["progress_log"] = (torch.tensor(float("inf")),)
    return data


@pytest.mark.parametrize("case", ["memory_tick_missing", "uuid", "version", "tokenizer",
    "partition", "radii_nan", "state_nan", "shape", "token", "stream", "log", "progress"])
def test_every_rejected_snapshot_keeps_live_state_and_bindings(tmp_path, case):
    runtime, _tokenizer, _model, _ = make_runtime(tmp_path)
    with PersistentMemoryStore(tmp_path / "facts.db", create=True) as store:
        runtime.bind_memory(store)
        runtime.observe_message("你好", session_id="s1")
        before = runtime.snapshot()
        thought, view = runtime.thought, runtime.view
        runtime._last_token_readout = {"sentinel": 1}
        path = tmp_path / "bad.pt"
        torch.save(corrupted(copy.deepcopy(before), case), path)
        with pytest.raises(ValueError):
            runtime.restore(path)
        assert runtime.thought is thought and runtime.view is view
        assert runtime._last_token_readout == {"sentinel": 1}
        same_tree(before, runtime.snapshot())


def test_valid_restore_preserves_stream_identity_and_exact_memory_binding(tmp_path):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    with PersistentMemoryStore(tmp_path / "facts.db", create=True) as store:
        runtime.bind_memory(store)
        runtime.observe_message("你好", session_id="s1")
        path = tmp_path / "runtime.pt"
        runtime.save(path)
        restored = Brain3Runtime(model, tokenizer, runtime.sensory,
            learning_stage=runtime.learning_stage, sensory_trained=runtime.sensory_trained,
            user_id=runtime.user_id, started_at=runtime.started_at)
        restored.bind_memory(store)
        restored.restore(path)
        same_tree(runtime.snapshot(), restored.snapshot())
        assert restored._stream_id == runtime._stream_id
        assert restored.memory_tick == runtime.memory_tick


@pytest.mark.parametrize("component", ["core", "sensory"])
def test_manual_runtime_model_identity_uses_actual_parameters(tmp_path, component):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    runtime.observe_message("你好", session_id="s1")
    path = tmp_path / "runtime.pt"
    runtime.save(path)
    restored = Brain3Runtime(copy.deepcopy(model), tokenizer, copy.deepcopy(runtime.sensory),
        learning_stage=runtime.learning_stage, sensory_trained=runtime.sensory_trained)
    restored.observe_message("你好", session_id="different")
    with torch.no_grad():
        next(getattr(restored, component).parameters()).reshape(-1)[0] += 0.5
    before = restored.snapshot()
    with pytest.raises(ValueError, match="model identity"):
        restored.restore(path)
    same_tree(before, restored.snapshot())


def test_empty_assistant_snapshot_restores_but_empty_user_is_rejected(tmp_path):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    runtime.observe_message("你好", session_id="s1")
    runtime.learn_response("", session_id="s1")
    assert runtime.latest_observation.text == ""
    snapshot = runtime.snapshot()
    path = tmp_path / "empty.pt"
    torch.save(snapshot, path)
    restored = Brain3Runtime(model, tokenizer, runtime.sensory,
        learning_stage=runtime.learning_stage, sensory_trained=runtime.sensory_trained,
        user_id=runtime.user_id, started_at=runtime.started_at)
    restored.restore(path)
    same_tree(snapshot, restored.snapshot())
    snapshot["latest_observation"]["source"] = "user_assertion"
    snapshot["observation_log"][-1]["source"] = "user_assertion"
    torch.save(snapshot, path)
    before = restored.snapshot()
    with pytest.raises(ValueError):
        restored.restore(path)
    same_tree(before, restored.snapshot())


def test_modifying_snapshot_metadata_never_changes_live_observations(tmp_path):
    runtime, _tokenizer, _model, _ = make_runtime(tmp_path)
    runtime.observe_message("你好", session_id="s1")
    runtime._observation_log[-1]["nested"] = {"value": 1}
    snapshot = runtime.snapshot()
    snapshot["latest_observation"]["text"] = "changed"
    snapshot["observation_log"][-1]["text"] = "changed"
    snapshot["observation_log"][-1]["nested"]["value"] = 2
    assert runtime.latest_observation.text == "你好"
    assert runtime._observation_log[-1]["text"] == "你好"
    assert runtime._observation_log[-1]["nested"]["value"] == 1


def test_checkpoint_hash_does_not_hide_an_eval_parameter_change(tmp_path):
    runtime, _tokenizer, model, _ = make_runtime(tmp_path)
    runtime.checkpoint_sha256 = "a" * 64
    runtime.eval()
    runtime.observe_message("你好", session_id="s1")
    path = tmp_path / "original.pt"
    runtime.save(path)
    with torch.no_grad():
        next(model.parameters()).reshape(-1)[0] += 0.5
    thought = runtime.thought
    with pytest.raises(ValueError, match="model identity"):
        runtime.restore(path)
    assert runtime.thought is thought
