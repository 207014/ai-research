"""Tests for the reasoning-stage multi-depth trainer."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from brain3.learning_stages import LearningStage
from brain3.reasoning_training import (
    choose_ticks, load_tasks, reasoning_example, reasoning_step,
    train_reasoning_loop,
)


def write_tasks(path: Path) -> None:
    tasks = [
        {"task_id": "arith_0", "family": "arithmetic", "prompt": "从 5 开始，加 3，乘 2，是多少？",
         "answer": "16", "depth_hint": 3, "meta": {}},
        {"task_id": "mh_0", "family": "multihop", "prompt": "小A 的妹妹是小B；小B 在大连。小A 的妹妹在哪？",
         "answer": "大连", "depth_hint": 2, "meta": {}},
    ]
    path.write_text("\n".join(json.dumps(task, ensure_ascii=False) for task in tasks) + "\n",
                    encoding="utf-8")


def make_setup(tmp_path):
    from tests.test_dialogue_training import tiny_checkpoint, write_tokenizer

    checkpoint = tmp_path / "dialogue.pt"
    tokenizer_path = tmp_path / "tok.json"
    tasks_path = tmp_path / "tasks.jsonl"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_tokenizer(tokenizer_path)
    # Fixtures also carry the real token identity required at course adoption.
    from brain3.checkpoint import tokenizer_hash
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state["tokenizer_hash"] = tokenizer_hash(str(tokenizer_path))
    torch.save(state, checkpoint)
    write_tasks(tasks_path)
    return checkpoint, tokenizer_path, tasks_path


def test_choose_ticks_respects_hint_floor():
    import random

    rng = random.Random(0)
    for _ in range(50):
        ticks = choose_ticks({"depth_hint": 4}, rng)
        assert 4 <= ticks <= 6
    assert choose_ticks({"depth_hint": 99}, rng) >= 2


def test_reasoning_example_has_anchors(tmp_path):
    from tokenizers import Tokenizer

    _checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    task = load_tasks(tasks_path)[0]
    class RecordingTokenizer:
        class _Encoding:
            def __init__(self, ids):
                self.ids = ids

        def __init__(self):
            self.texts = []

        def encode(self, text):
            self.texts.append(text)
            return self._Encoding([(ord(char) % 200) + 10 for char in text])

    recording = RecordingTokenizer()
    ids, anchors = reasoning_example(recording, task)
    assert anchors and len(anchors) == len(set(anchors))
    assert max(anchors) < len(ids) - 1
    assert any("答案：" in text for text in recording.texts), recording.texts


def test_reasoning_loop_runs_and_logs_depth(tmp_path):
    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    log_path = tmp_path / "log.jsonl"
    result = train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=3,
        save_every=0, validate_every=2, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=4, log_path=log_path)
    assert result["updates"] == 3
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    steps = [event for event in events if event["event"] == "step"]
    assert steps and all(event["kind"] == "reasoning" for event in steps)
    assert any(event["ticks"] is not None for event in steps)
    assert any(event.get("mean_depth_ce") is not None for event in steps)


def test_reasoning_loop_saves_when_boundary_lands_on_replay(tmp_path):
    import numpy as np

    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    replay_path = tmp_path / "replay.npy"
    np.save(replay_path, np.random.RandomState(0).randint(
        0, 32, size=(4, 8)).astype(np.int64))
    log_path = tmp_path / "log.jsonl"
    train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=4,
        save_every=2, validate_every=0, replay_blocks=replay_path,
        replay_every=2, lr=1e-3, amp="off", max_ticks=4, log_path=log_path)
    events = [json.loads(line) for line in
              log_path.read_text(encoding="utf-8").splitlines()]
    saved = {event["step"] for event in events if event["event"] == "save"}
    assert {2, 4} <= saved, saved


def _memory_fixture(tmp_path):
    """Tiny format-aligned memory row for the combined continuous loop."""
    import json as _json

    row = {
        "sample_id": "mem_0",
        "sessions": [
            {"session_id": "s1", "started_at": "2027-03-01T19:40:00+08:00"},
            {"session_id": "s2", "started_at": "2027-03-02T10:00:00+08:00"},
        ],
        "events": [
            {"event_id": "e1", "session_id": "s1", "role": "user",
             "content": "稿子要求正文 1500 到 1800 字"},
            {"event_id": "e2", "session_id": "s2", "role": "user",
             "content": "上次说的字数要求是多少？"},
            {"event_id": "e3", "session_id": "s2", "role": "assistant",
             "content": "你说的要点是：1500 到 1800 字。", "train_target": True},
        ],
    }
    rows_path = tmp_path / "memory_rows.jsonl"
    rows_path.write_text(_json.dumps(row, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    return rows_path


def test_combined_loop_interleaves_memory_steps(tmp_path):
    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    rows_path = _memory_fixture(tmp_path)
    log_path = tmp_path / "log.jsonl"
    train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=4,
        save_every=0, validate_every=0, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=4, log_path=log_path,
        memory_rows_path=rows_path, memory_every=2,
        memory_ticks=1, memory_window=2)
    events = [json.loads(line) for line in
              log_path.read_text(encoding="utf-8").splitlines()]
    memory_steps = [event for event in events if event.get("kind") == "memory"]
    assert memory_steps, events


def test_migrate_checkpoint_adds_the_copy_gate(tmp_path):
    import torch as _torch

    from brain3.migrate_checkpoint import migrate_checkpoint

    checkpoint, tokenizer_path, _tasks_path = make_setup(tmp_path)
    state = _torch.load(checkpoint, map_location="cpu", weights_only=False)
    state["model"] = {key: value for key, value in state["model"].items()
                      if not key.startswith("copy_gate_head.")}
    state["model"]["cognitive_stop_head.weight"] = state["model"]["cognitive_stop_head.weight"][:1]
    state["model"]["cognitive_stop_head.bias"] = state["model"]["cognitive_stop_head.bias"][:1]
    old_path = tmp_path / "old.pt"
    _torch.save(state, old_path)
    new_path = tmp_path / "new.pt"
    result = migrate_checkpoint(old_path, new_path, tokenizer_path=tokenizer_path)
    assert result["added_parameters"] >= 0
    migrated = _torch.load(new_path, map_location="cpu", weights_only=False)
    assert migrated["model"]["cognitive_stop_head.weight"].shape[0] == 4
    assert not any(key.startswith("copy_gate_head.") for key in migrated["model"])
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from tokenizers import Tokenizer

    model = Brain3BlockLM(BlockLMConfig(**migrated["config"]))
    model.load_state_dict(migrated["model"], strict=True)
    import torch

    with torch.no_grad():
        logits = model.language_logits(torch.tensor([[1, 2, 3]]))
    assert torch.isfinite(logits).all()


def test_carry_thought_continues_the_same_timeline():
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig, ThoughtState

    model = Brain3BlockLM(BlockLMConfig(
        vocab_size=64, dim=16, conv_channels=8, ticks=2, n_anchors=4,
        context_residual_dilations=(), cognitive_expansion_blocks=1,
        cognitive_expansion_hidden=8, plastic_newborn_max=8)).eval()
    tokens = torch.randint(1, 60, (1, 20))
    state = torch.randn(1, 16)
    carry = ThoughtState(
        state=state,
        content=torch.randn(1, 16),
        query=torch.nn.functional.normalize(torch.randn(1, 16), dim=-1),
        history_mean=torch.randn(1, 16),
        keys=torch.randn(1, 3, 16),
        values=torch.randn(1, 3, 16),
        ticks_done=5,
        progress_log=(torch.tensor(0.5),),
        progress_dropped=2,
    )
    output = model.reasoning_logits(tokens, anchors=[10], ticks=2,
                                    carry_thought=carry)
    assert tuple(output["logits"].shape) == (1, 1, 64)
    assert torch.isfinite(output["logits"]).all()
    thought = output["thought"]
    assert thought.ticks_done == 7
    assert len(thought.progress_log) == 3
    assert thought.progress_dropped == 2
    assert thought.history_mean.shape == (1, 1, 16)


def test_verify_answer_is_deterministic():
    from brain3.verifiable_reward import verify_answer

    task = {"answer": "24"}
    assert verify_answer(task, "24")
    assert verify_answer(task, "答案是 24。")
    assert not verify_answer(task, "42")


def test_reward_step_updates_the_self_model(tmp_path):
    from brain3.learning_stages import LearningStage
    from brain3.verifiable_reward import reward_step

    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    import json as _json
    import random as _random

    from tokenizers import Tokenizer
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.continuous import Brain3Runtime

    task = _json.loads(Path(tasks_path).read_text(encoding="utf-8").splitlines()[0])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"], strict=True)
    runtime = Brain3Runtime(
        model, tokenizer, None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False, ticks=2)
    loss, stats = reward_step(runtime, task, _random.Random(0),
                              device="cpu", stage=LearningStage.DIALOGUE_POSTTRAINING,
                              candidates=2, max_new=4)
    assert torch.isfinite(loss)
    assert stats["candidates"] == 2
    assert stats["teacher_positive"] is True


def test_reasoning_loop_rejects_memory_every_without_store(tmp_path):
    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    try:
        train_reasoning_loop(
            {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
            recovery_mode="fresh_optimizer",
            tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=1,
            save_every=0, validate_every=0, replay_blocks=None, lr=1e-3,
            amp="off", memory_every=2)
    except ValueError as exc:
        assert "memory" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("missing memory store must fail loudly")


def test_reasoning_loop_advances_seen_tokens(tmp_path):
    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    before = torch.load(checkpoint, map_location="cpu", weights_only=False)["seen_tokens"]
    train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=2,
        save_every=0, validate_every=0, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=2)
    after = torch.load(checkpoint, map_location="cpu", weights_only=False)["seen_tokens"]
    assert after > before


def test_migration_preserves_the_tokenizer_hash_without_a_path(tmp_path):
    from brain3.migrate_checkpoint import migrate_checkpoint

    checkpoint, _tokenizer_path, _tasks_path = make_setup(tmp_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state["model"] = {key: value for key, value in state["model"].items()
                      if not key.startswith("copy_gate_head.")}
    state["model"]["cognitive_stop_head.weight"] = state["model"]["cognitive_stop_head.weight"][:1]
    state["model"]["cognitive_stop_head.bias"] = state["model"]["cognitive_stop_head.bias"][:1]
    old_path = tmp_path / "old.pt"
    torch.save(state, old_path)
    new_path = tmp_path / "new.pt"
    migrate_checkpoint(old_path, new_path)
    migrated = torch.load(new_path, map_location="cpu", weights_only=False)
    assert migrated["tokenizer_hash"] == state.get("tokenizer_hash")

def _memory_runtime(directory, *, ticks=1):
    """A tiny live runtime bound to an EMPTY fact store."""
    from tokenizers import Tokenizer

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.continuous import Brain3Runtime
    from brain3.persistent_memory import PersistentMemoryStore

    directory.mkdir(parents=True, exist_ok=True)
    checkpoint, tokenizer_path, _tasks = make_setup(directory)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"], strict=True)
    model.train()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    runtime = Brain3Runtime(
        model, tokenizer, None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False, ticks=ticks, max_new_tokens=4)
    store = PersistentMemoryStore(directory / "facts.db", create=True)
    runtime.bind_memory(store, partition="memory_stream")
    return runtime, model, store


def test_memory_event_stream_preserves_original_order_and_sessions():
    from brain3.reasoning_training import memory_event_stream

    row = {"sample_id": "row0", "events": [
        {"event_id": "e1", "session_id": "s1", "observed_time": "t1",
         "role": "user", "content": "第一条要求", "train_target": False,
         "valid_at": 1_900_000_000},
        {"event_id": "e2", "session_id": "s1", "observed_time": "t2",
         "role": "user", "content": "第二条要求"},
        {"event_id": "e3", "session_id": "s2", "observed_time": "t3",
         "role": "assistant", "content": "好的", "train_target": True},
        {"event_id": "e4", "session_id": "s2", "observed_time": "t4",
         "role": "tool", "content": "工具返回 42"},
    ]}
    events = memory_event_stream(row)
    assert [event.event_id for event in events] == ["e1", "e2", "e3", "e4"]
    assert [event.role for event in events] == ["user", "user", "assistant", "tool"]
    assert [event.session_id for event in events] == ["s1", "s1", "s2", "s2"]
    assert [event.observed_time for event in events] == ["t1", "t2", "t3", "t4"]
    assert [event.train_target for event in events] == [False, False, True, False]
    assert [event.valid_at for event in events] == [1_900_000_000, None, None, None]
    # Two consecutive user events stay consecutive: no pairing, no reordering.
    assert events[0].content == "第一条要求"
    for bad, message in (
        ({"sample_id": "b1", "events": [{"event_id": "e", "role": "user",
                                          "content": "  "}]}, "empty content"),
        ({"sample_id": "b2", "events": [{"event_id": "", "role": "user",
                                          "content": "x"}]}, "event_id"),
        ({"sample_id": "b3", "events": [{"event_id": "e", "role": "user", "content": "x"},
                                         {"event_id": "e", "role": "user",
                                          "content": "y"}]}, "repeats"),
        ({"sample_id": "b4", "events": [{"event_id": "e", "role": "narrator",
                                          "content": "x"}]}, "unknown role"),
        ({"sample_id": "b5", "events": []}, "no events"),
        ({"sample_id": "b6", "events": [{"event_id": "e", "role": "user",
                                          "content": "x", "valid_at": -1}]},
         "valid_at"),
        ({"sample_id": "b7", "events": [{"event_id": "e", "role": "user",
                                          "content": "x", "valid_at": True}]},
         "valid_at"),
    ):
        try:
            memory_event_stream(bad)
        except ValueError as exc:
            assert message in str(exc) or bad["sample_id"] in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError(f"invalid stream accepted: {bad}")


def test_memory_events_preserve_valid_at_and_count_only_ids_entering_f(tmp_path):
    """The row count follows the runtime entrance, including serialization."""
    from brain3.reasoning_training import consume_memory_row

    runtime, _model, _store = _memory_runtime(tmp_path / "f_count")
    seen = {"user": [], "assistant": []}
    original_event = runtime.observe_event
    original_assistant = runtime.observe_assistant

    def record_event(role, content, **kwargs):
        seen["user"].append(kwargs.get("valid_at"))
        return original_event(role, content, **kwargs)

    def record_assistant(content, **kwargs):
        seen["assistant"].append(kwargs.get("valid_at"))
        return original_assistant(content, **kwargs)

    runtime.observe_event = record_event
    runtime.observe_assistant = record_assistant
    row = {"sample_id": "f_count", "events": [
        {"event_id": "e1", "session_id": "s1", "observed_time": "t0",
         "role": "user", "content": "记住预算 3000 元", "valid_at": 10},
        {"event_id": "e2", "session_id": "s2", "observed_time": "t1",
         "role": "assistant", "content": "先前的说明", "valid_at": 20},
        {"event_id": "e3", "session_id": "s2", "observed_time": "t2",
         "role": "user", "content": "预算是多少？", "valid_at": 30},
        {"event_id": "e4", "session_id": "s2", "observed_time": "t3",
         "role": "assistant", "content": "预算是 3000 元。", "train_target": True,
         "valid_at": 40},
    ]}
    from brain3.reasoning_training import memory_event_stream
    assert [event.valid_at for event in memory_event_stream(row)] == [10, 20, 30, 40]
    events = consume_memory_row(runtime, row)

    assert seen["user"] == [10, 30]
    assert seen["assistant"] == [20]
    assert runtime._observation_log[-1]["event_id"] == "e4"
    assert runtime._observation_log[-1]["valid_at"] == 40
    # _advance_tokens is the sole F entrance.  The assistant EOS target is not
    # observed, so it is absent from both the timeline and this counter.
    assert events["tokens"] == len(runtime._timeline_ids)
    assert events["tokens"] > sum(
        len(runtime.tokenizer.encode(event["content"]).ids)
        for event in row["events"])


def test_future_event_is_not_visible_before_observation(tmp_path):
    before, _model_before, _store_before = _memory_runtime(tmp_path / "before")
    after, _model_after, _store_after = _memory_runtime(tmp_path / "after")
    for runtime in (before, after):
        runtime.observe_event("user", "先聊一下今天的天气", session_id="s1",
                              observed_time="t0")
    early = before.recall_for("预算是多少")
    assert early is None or not early.candidates
    after.observe_event("user", "我的预算是3000元", session_id="s1",
                        observed_time="t1", remember_fact=True)
    later = after.recall_for("预算是多少")
    assert later is not None and later.candidates
    assert any("3000" in candidate.text for candidate in later.candidates)
    # The runtime that has not observed the fact still cannot read it.
    still_early = before.recall_for("预算是多少")
    assert still_early is None or not still_early.candidates


def test_unpaired_user_and_tool_events_advance_the_timeline(tmp_path):
    runtime, _model, store = _memory_runtime(tmp_path)
    runtime.observe_event("user", "第一条消息", session_id="s1", observed_time="t0")
    content_before = runtime.thought.content.detach().clone()
    event_tick = runtime.event_tick
    ticks_before = runtime.thought.ticks_done
    version_before = store.latest_version
    runtime.observe_event("tool", "工具返回 42", session_id="s1",
                          observed_time="t1", remember_fact=False)
    assert runtime.event_tick == event_tick + 1
    assert runtime._last_session == "s1"
    assert runtime.thought.content.shape == content_before.shape
    assert not torch.allclose(runtime.thought.content, content_before)
    # A tool result is not a user assertion: nothing was committed to the store.
    assert store.latest_version == version_before
    runtime.observe_assistant("补充说明", session_id="s1", observed_time="t2")
    assert runtime._last_observed is not None
    assert runtime._last_observed[1] == "assistant"
    assert runtime._last_session == "s1"
    # Every observed event now advances the same F, so it must increase the
    # committed tick count; train_target only controls supervision.
    assert runtime.thought.ticks_done > ticks_before
    runtime.observe_event("user", "记住这条", session_id="s1",
                          observed_time="t3", remember_fact=True)
    assert store.latest_version == version_before + 1


def test_learn_response_uses_the_last_observed_event(tmp_path):
    runtime, _model, _store = _memory_runtime(tmp_path)
    runtime.observe_event("user", "我的预算是3000元", session_id="s1",
                          observed_time="t1", remember_fact=True)
    first = runtime.learn_response("好的，记住了", session_id="s1")
    runtime.observe_event("user", "我的预算是2000元", session_id="s1",
                          observed_time="t2", remember_fact=True)
    second = runtime.learn_response("好的，记住了", session_id="s1")
    assert first.loss is not None and second.loss is not None
    assert not torch.allclose(first.loss, second.loss)
    assert tuple(first.recalled) != tuple(second.recalled)
    # The response may only follow a user/tool event.
    runtime.observe_assistant("我自己说过的话", session_id="s1")
    try:
        runtime.learn_response("回答", session_id="s1")
    except RuntimeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("a response must not follow an assistant event")


def test_credit_spans_default_to_the_row_and_merge_when_declared():
    from brain3.reasoning_training import memory_credit_spans, memory_event_stream

    row = {"sample_id": "span0", "events": [
        {"event_id": "e1", "session_id": "s1", "role": "user", "content": "事实一"},
        {"event_id": "e2", "session_id": "s1", "role": "user", "content": "问题二"},
        {"event_id": "e3", "session_id": "s1", "role": "assistant",
         "content": "回答三", "train_target": True},
        {"event_id": "e4", "session_id": "s1", "role": "assistant",
         "content": "回答四", "train_target": True},
    ]}
    events = memory_event_stream(row)
    spans, source = memory_credit_spans(events, row)
    assert source == "row_default"
    assert [(span.start_index, span.end_index) for span in spans] == [(0, 3)]
    declared = dict(row, credit_spans=[
        {"start_event_id": "e1", "target_event_id": "e3"},
        {"start_event_id": "e2", "target_event_id": "e4"},
    ])
    spans, source = memory_credit_spans(events, declared)
    assert source == "declared"
    # Overlapping spans merge; no event is credited twice and no step can sit
    # inside a declared dependency.
    assert [(span.start_index, span.end_index) for span in spans] == [(0, 3)]
    for bad in (
        [{"start_event_id": "missing", "target_event_id": "e3"}],
        [{"start_event_id": "e3", "target_event_id": "e1"}],
        [{"start_event_id": "e1"}],
    ):
        try:
            memory_credit_spans(events, dict(row, credit_spans=bad))
        except ValueError:
            continue
        raise AssertionError(f"invalid credit span accepted: {bad}")


def test_declared_span_keeps_the_graph_and_outside_events_are_constants(tmp_path):
    from brain3.reasoning_training import consume_memory_row

    runtime, model, _store = _memory_runtime(tmp_path / "span")
    row = {"sample_id": "span1", "credit_spans": [
        {"start_event_id": "e2", "target_event_id": "e5"}],
        "events": [
            {"event_id": "e1", "session_id": "s1", "observed_time": "t0",
             "role": "user", "content": "背景：先把草稿写完。"},
            {"event_id": "e2", "session_id": "s1", "observed_time": "t1",
             "role": "user", "content": "字数要求是多少？"},
            {"event_id": "e3", "session_id": "s1", "observed_time": "t2",
             "role": "assistant", "content": "1500 到 1800 字。", "train_target": True},
            {"event_id": "e4", "session_id": "s1", "observed_time": "t3",
             "role": "user", "content": "为什么要这个字数？"},
            {"event_id": "e5", "session_id": "s1", "observed_time": "t4",
             "role": "assistant", "content": "因为老师要求。", "train_target": True},
        ]}
    states = {}
    original_observe = runtime.observe_event

    def recording_observe(role, content, **kwargs):
        original_observe(role, content, **kwargs)
        states[content] = runtime.thought.state

    original_learn = runtime.learn_response

    def recording_learn(text, **kwargs):
        result = original_learn(text, **kwargs)
        states[text] = runtime.thought.state
        return result

    runtime.observe_event = recording_observe
    runtime.learn_response = recording_learn
    stats = consume_memory_row(runtime, row)
    assert stats["credit_span_source"] == "declared"
    assert stats["spans"][0][2] == 4
    assert stats["dialogue_count"] == 2
    # Events before the span only advance the timeline as constants.
    assert not states["背景：先把草稿写完。"].requires_grad
    first_reply = states["1500 到 1800 字。"]
    assert first_reply.requires_grad
    first_reply.retain_grad()
    stats["loss"].backward()
    assert first_reply.grad is not None
    assert float(first_reply.grad.abs().sum()) > 0.0
    assert any(parameter.grad is not None
               and float(parameter.grad.abs().sum()) > 0.0
               for parameter in model.parameters())
    # The span boundary detached, so the next span starts from a value.
    assert not runtime.thought.state.requires_grad


def test_activation_recompute_matches_the_direct_forward_and_writes_once(
        tmp_path, monkeypatch):
    from brain3 import continuous, dialogue_memory
    from brain3.reasoning_training import consume_memory_row

    row = {"sample_id": "recompute", "events": [
        {"event_id": "e1", "session_id": "s1", "observed_time": "t0",
         "role": "user", "content": "老师要求正文1500到1800字。"},
        {"event_id": "e2", "session_id": "s1", "observed_time": "t1",
         "role": "user", "content": "字数要求是多少？"},
        {"event_id": "e3", "session_id": "s1", "observed_time": "t2",
         "role": "assistant", "content": "1500 到 1800 字。", "train_target": True},
    ]}

    def run(directory):
        # Identical initial weights for both variants: the checkpoint fixture is
        # created from a freshly initialised tiny model.
        torch.manual_seed(20261026)
        runtime, model, _store = _memory_runtime(directory)
        stats = consume_memory_row(runtime, row)
        writes_after_forward = calls["count"]
        stats["loss"].backward()
        writes_after_backward = calls["count"]
        grads = {name: parameter.grad.detach().clone()
                 for name, parameter in model.named_parameters()
                 if parameter.grad is not None}
        return (float(stats["loss"].detach()), grads,
                writes_after_forward, writes_after_backward)

    calls = {"count": 0}
    original_write = dialogue_memory.write_dialogue_facts

    def counting_write(*args, **kwargs):
        calls["count"] += 1
        return original_write(*args, **kwargs)

    monkeypatch.setattr(dialogue_memory, "write_dialogue_facts", counting_write)
    checkpointed_loss, checkpointed_grads, forward_writes, backward_writes = run(
        tmp_path / "checkpointed")
    user_events = sum(1 for event in row["events"] if event["role"] == "user")
    assert forward_writes == user_events
    # A recompute must not repeat the SQLite side effect of the span.
    assert backward_writes == forward_writes
    monkeypatch.setattr(continuous, "_recompute_forward",
                        lambda function, *tensors: function(*tensors))
    direct_loss, direct_grads, direct_writes, _ = run(tmp_path / "direct")
    assert direct_writes == 2 * user_events
    assert abs(checkpointed_loss - direct_loss) < 1e-4
    assert set(checkpointed_grads) == set(direct_grads)
    worst = max(float((checkpointed_grads[name] - direct_grads[name]).abs().max())
                for name in checkpointed_grads)
    # Recompute must reproduce the same forward: a repeated SQLite write or a
    # clock advance would show up here as a numerical difference.
    assert worst < 1e-4, worst


# ==================== A13/A14/A15: real updates, autocast, complete restore ====================

def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def test_update_counter_matches_optimizer_steps_and_skips_do_not_count(
        tmp_path, monkeypatch):
    """The real update counter equals optimizer.step calls (A13/A14).

    A simulated AMP skip performs the whole forward/backward attempt but no
    step; neither the returned counter nor the checkpoint may count it.
    """
    from brain3 import reasoning_training as training
    from brain3.optim import DMLFriendlyAdamW

    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    base_step = int(_load(checkpoint)["global_step"])
    calls = {"steps": 0, "attempts": 0}
    original_step = DMLFriendlyAdamW.step

    def counting_step(self, *args, **kwargs):
        calls["steps"] += 1
        return original_step(self, *args, **kwargs)

    monkeypatch.setattr(DMLFriendlyAdamW, "step", counting_step)
    original_helper = training._optimizer_step

    def skipping(optimizer):
        calls["attempts"] += 1
        if calls["attempts"] == 2:
            # Simulated AMP skip: the attempt happened, the step did not.
            return False
        return original_helper(optimizer)

    monkeypatch.setattr(training, "_optimizer_step", skipping)
    result = train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=3,
        save_every=0, validate_every=0, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=2, seed=7)
    assert calls["attempts"] == 4
    assert calls["steps"] == 3
    assert result["optimizer_steps"] == calls["steps"] == 3
    assert result["attempted_updates"] == 4
    assert result["global_update"] == base_step + 3
    saved = _load(checkpoint)
    assert saved["global_step"] == base_step + 3
    assert saved["training_state"]["global_update"] == base_step + 3
    assert saved["training_state"]["tokenizer_tokens"] == saved["seen_tokens"]


def test_resume_reproduces_the_next_update_and_rng(tmp_path):
    """Save/restore gives the same next batch and the same next loss (A15)."""
    source, tokenizer_path, tasks_path = make_setup(tmp_path)
    direct = tmp_path / "direct.pt"
    segmented = tmp_path / "segmented.pt"
    direct.write_bytes(source.read_bytes())
    segmented.write_bytes(source.read_bytes())
    direct_log = tmp_path / "direct.jsonl"
    train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=direct,
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=3,
        save_every=2, validate_every=2, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=4, seed=99, log_path=direct_log,
        recovery_mode="fresh_optimizer")
    train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=segmented,
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=2,
        save_every=2, validate_every=2, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=4, seed=99, recovery_mode="fresh_optimizer")
    resumed_log = tmp_path / "resumed.jsonl"
    train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=segmented,
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=1,
        save_every=2, validate_every=2, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=4, seed=99, log_path=resumed_log)
    direct_steps = [json.loads(line) for line in
                    direct_log.read_text(encoding="utf-8").splitlines()]
    direct_steps = [event for event in direct_steps if event["event"] == "step"]
    resumed_steps = [json.loads(line) for line in
                     resumed_log.read_text(encoding="utf-8").splitlines()]
    resumed_steps = [event for event in resumed_steps if event["event"] == "step"]
    assert len(direct_steps) == 3 and len(resumed_steps) == 1
    # Same data position (same task draw) and same weights/optimizer state:
    # the third uninterrupted update and the first resumed update must agree.
    assert abs(direct_steps[2]["loss"] - resumed_steps[0]["loss"]) < 1e-6
    assert direct_steps[2]["ticks"] == resumed_steps[0]["ticks"]
    a = _load(direct)["training_state"]
    b = _load(segmented)["training_state"]
    assert a["global_update"] == b["global_update"]
    assert a["tokenizer_tokens"] == b["tokenizer_tokens"]
    # The next row is drawn from the trainer Random: identical state means the
    # next batch is identical, not merely "some later batch".
    assert a["rng"]["trainer"] == b["rng"]["trainer"]
    assert a["row_order"] == b["row_order"]
    assert a["recovery_mode"] == b["recovery_mode"] == "exact_resume"
    assert a["optimizer_start_update"] == b["optimizer_start_update"] == 5
    assert direct_steps[2]["update"]["learning_rate"] == pytest.approx(3e-5)
    assert resumed_steps[0]["update"]["learning_rate"] == pytest.approx(3e-5)
    direct_state, resumed_state = _load(direct), _load(segmented)
    for name, value in direct_state["model"].items():
        assert torch.equal(value, resumed_state["model"][name]), name
    for index, state in direct_state["optimizer"]["state"].items():
        other = resumed_state["optimizer"]["state"][index]
        assert state["step"] == other["step"]
        assert torch.equal(state["exp_avg"], other["exp_avg"])
        assert torch.equal(state["exp_avg_sq"], other["exp_avg_sq"])


def test_save_failure_exits_the_trainer_before_any_evaluation(
        tmp_path, monkeypatch):
    """A failed save must stop the run; the old file is not evaluated (A15)."""
    from brain3 import checkpoint as checkpoint_module

    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    base_step = int(_load(checkpoint)["global_step"])
    log_path = tmp_path / "log.jsonl"

    def failing_save(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint_module, "save_ckpt", failing_save)
    with pytest.raises(OSError, match="disk full"):
        train_reasoning_loop(
            {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
            recovery_mode="fresh_optimizer",
            tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=2,
            save_every=1, validate_every=1, replay_blocks=None, lr=1e-3,
            amp="off", max_ticks=2, log_path=log_path)
    events = [json.loads(line) for line in
              log_path.read_text(encoding="utf-8").splitlines()]
    assert not [event for event in events if event["event"] == "validate"]
    # The previous checkpoint was not replaced by the unverified write.
    assert int(_load(checkpoint)["global_step"]) == base_step
    assert "training_state" not in _load(checkpoint)


def test_memory_update_records_store_identity_and_credit_boundary(tmp_path):
    """The memory position (identity/version/credit spans) reaches the file."""
    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    rows_path = _memory_fixture(tmp_path)
    train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=1,
        save_every=1, validate_every=0, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=2, memory_rows_path=rows_path,
        memory_every=1, memory_ticks=1)
    saved = _load(checkpoint)["training_state"]
    assert saved["memory"]["identity"]
    assert saved["memory"]["version"] >= 1
    assert saved["credit_spans"]["source"] == "row_default"
    assert saved["credit_spans"]["spans"]
    assert saved["live_state"] is None
    assert saved["memory"]["scope"] == "completed_row_evidence_only"
    assert saved["resume_boundary"]["next_memory_row"] == "empty_store_and_fresh_timeline"
    assert saved["memory_cursor"] == 1
    assert saved["row_order"]["memory_rows"] == 1


def test_replay_autocast_wraps_the_real_forward_and_backward(tmp_path, monkeypatch):
    """autocast must contain the replay forward/backward, not just a counter."""
    import numpy as np

    from brain3 import train_block

    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    replay_path = tmp_path / "replay.npy"
    np.save(replay_path, np.random.RandomState(0).randint(
        0, 32, size=(4, 8)).astype(np.int64))
    seen = {}
    original = train_block.dense_lm_streamed_backward

    def recording(model, tokens, **kwargs):
        seen["cpu_autocast"] = bool(torch.is_autocast_enabled("cpu"))
        return original(model, tokens, **kwargs)

    monkeypatch.setattr(train_block, "dense_lm_streamed_backward", recording)
    result = train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=1,
        save_every=1, validate_every=0, replay_blocks=replay_path,
        replay_every=1, lr=1e-3, amp="bf16", max_ticks=2)
    assert seen.get("cpu_autocast") is True
    assert result["optimizer_steps"] == 1
    assert result["global_update"] == int(_load(checkpoint)["global_step"])


def test_an_unfittable_credit_span_is_reported_not_shortened(tmp_path):
    from brain3.reasoning_training import consume_memory_row

    runtime, _model, _store = _memory_runtime(tmp_path / "oom")
    row = {"sample_id": "oom", "events": [
        {"event_id": "e1", "session_id": "s1", "observed_time": "t0",
         "role": "user", "content": "先记一条。"},
        {"event_id": "e2", "session_id": "s1", "observed_time": "t1",
         "role": "user", "content": "问题是什么？"},
        {"event_id": "e3", "session_id": "s1", "observed_time": "t2",
         "role": "assistant", "content": "回答。", "train_target": True},
    ]}

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("simulated CUDA out of memory")

    runtime.learn_response = out_of_memory
    try:
        consume_memory_row(runtime, row)
    except RuntimeError as exc:
        message = str(exc)
        assert "does not fit" in message
        assert "longest 3 events" in message, message
        assert "NOT shortened" in message
    else:  # pragma: no cover
        raise AssertionError("an un-fittable span must stop the update")


def test_memory_update_records_the_dialogue_term_counts(tmp_path):
    from brain3.reasoning_training import consume_memory_row

    runtime, _model, _store = _memory_runtime(tmp_path / "terms")
    row = {"sample_id": "terms", "events": [
        {"event_id": "e1", "session_id": "s1", "observed_time": "t0",
         "role": "user", "content": "老师要求正文1500到1800字。"},
        {"event_id": "e2", "session_id": "s1", "observed_time": "t1",
         "role": "assistant", "content": "1500 到 1800 字。", "train_target": True},
    ]}
    stats = consume_memory_row(runtime, row)
    term = stats["terms"]["dialogue"]
    # A13 counts VALID TARGETS (answer tokens + EOS), not supervised turns: a
    # target's mean must be its own sum divided by its own token count.
    assert term["count"] == len(runtime.tokenizer.encode("1500 到 1800 字。").ids) + 1
    assert abs(term["mean"] - float(stats["loss"].detach())) < 1e-6
    assert abs(term["sum"] / term["count"] - term["mean"]) < 1e-6


def test_runtime_returns_per_target_loss_sums_and_counts(tmp_path):
    """The runtime forms differentiable sums/counts; the trainer owns weights."""
    runtime, _model, _store = _memory_runtime(tmp_path / "runtime_terms")
    runtime.observe_event("user", "我的预算是3000元", session_id="s1",
                          observed_time="t1", remember_fact=True)
    response = runtime.learn_response("好的，记住了", session_id="s1")
    dialogue = response.terms["dialogue"]
    assert torch.is_tensor(dialogue["sum"]) and dialogue["sum"].requires_grad
    assert dialogue["count"] == len(
        runtime.tokenizer.encode("好的，记住了").ids) + 1  # + EOS target
    assert abs(float(dialogue["sum"]) / dialogue["count"]
               - float(response.loss)) < 1e-6

    runtime.reset_thought()
    turn = runtime.learn_turn("你好", "你好呀", session_id="s1")
    assert set(turn.terms) == {"dialogue", "stop"}
    for name, term in turn.terms.items():
        assert torch.is_tensor(term["sum"]) and term["sum"].requires_grad, name
        assert int(term["count"]) > 0
    # learn_turn.loss is the mean dialogue CE (the runtime's contract); the
    # weighted objective belongs to the trainer and includes the stop term.
    dialogue_term = turn.terms["dialogue"]
    dialogue_mean = float(dialogue_term["sum"] / dialogue_term["count"])
    assert abs(dialogue_mean - float(turn.loss.detach())) < 1e-6
    from brain3.reasoning_training import _merge_objective_terms

    weighted = float(_merge_objective_terms(turn.terms).detach())
    assert weighted != dialogue_mean


def test_merge_objective_terms_normalizes_each_target_by_its_own_count():
    from brain3.reasoning_training import OBJECTIVE_WEIGHTS, _merge_objective_terms

    terms = {
        "dialogue": {"sum": torch.tensor(6.0), "count": 3},
        "stop": {"sum": torch.tensor(2.0), "count": 4},
    }
    merged = float(_merge_objective_terms(terms))
    expected = (OBJECTIVE_WEIGHTS["dialogue"] * 6.0 / 3
                + OBJECTIVE_WEIGHTS["stop"] * 2.0 / 4)
    assert abs(merged - expected) < 1e-6
    try:
        _merge_objective_terms({"mystery": {"sum": torch.tensor(1.0), "count": 1}})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("an unknown objective target must be rejected")
    try:
        _merge_objective_terms({})
    except RuntimeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("an empty objective must not be stepped")


def test_memory_update_logs_terms_and_one_real_update(tmp_path):
    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    rows_path = _memory_fixture(tmp_path)
    log_path = tmp_path / "log.jsonl"
    result = train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=1,
        save_every=0, validate_every=0, replay_blocks=None, lr=1e-3,
        amp="off", max_ticks=2, log_path=log_path,
        memory_rows_path=rows_path, memory_every=1, memory_ticks=1)
    assert result["optimizer_steps"] == 1
    events = [json.loads(line) for line in
              log_path.read_text(encoding="utf-8").splitlines()]
    memory = [event for event in events if event.get("kind") == "memory"]
    assert len(memory) == 1
    term = memory[0]["terms"]["dialogue"]
    assert term["count"] >= 1
    assert abs(term["mean"] - term["sum"] / term["count"]) < 1e-6
    assert memory[0]["update"]["applied"] is True
    assert memory[0]["update"]["global_update"] == result["global_update"]



def test_memory_update_includes_language_replay_in_the_same_step(tmp_path):
    import numpy as np

    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    rows_path = _memory_fixture(tmp_path)
    replay_path = tmp_path / "replay_mix.npy"
    np.save(replay_path, np.random.RandomState(0).randint(
        0, 32, size=(2, 8)).astype(np.int64))
    log_path = tmp_path / "mix_log.jsonl"
    result = train_reasoning_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        recovery_mode="fresh_optimizer",
        tasks_path=tasks_path, tokenizer_path=tokenizer_path, updates=1,
        save_every=0, validate_every=0, replay_blocks=replay_path,
        replay_every=1, lr=1e-3, amp="off", max_ticks=2,
        log_path=log_path, memory_rows_path=rows_path,
        memory_every=1, memory_ticks=1, memory_window=2)
    events = [json.loads(line) for line in
              log_path.read_text(encoding="utf-8").splitlines()]
    memory_steps = [event for event in events if event.get("kind") == "memory"]
    assert memory_steps, events
    step = memory_steps[0]
    assert step["language_loss"] is not None
    assert float(step["language_loss"]) >= 0.0
    assert int(step["replay_tokens"]) == 8
    # One update contains both objectives and clips/steps exactly once.
    assert result["optimizer_steps"] == 1


def test_formal_memory_course_consumes_the_stop_objective(tmp_path):
    from brain3.reasoning_training import consume_memory_row

    runtime, _model, _store = _memory_runtime(tmp_path / "stop_course")
    row = {"sample_id": "stop_course", "events": [
        {"event_id": "e1", "session_id": "s1", "observed_time": "t0",
         "role": "user", "content": "预算三千块。"},
        {"event_id": "e2", "session_id": "s1", "observed_time": "t1",
         "role": "assistant", "content": "记住了。", "train_target": True},
    ]}
    stats = consume_memory_row(runtime, row)
    assert "dialogue" in stats["terms"]
    assert "stop" in stats["terms"], (
        "the formal event course must return stop supervision, not only dialogue")
    assert int(stats["terms"]["stop"]["count"]) > 0
    assert stats["terms"]["stop"]["sum"].requires_grad


def test_legacy_checkpoint_cannot_silently_enter_the_current_course(tmp_path, monkeypatch):
    from brain3 import block_lm

    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)

    def no_model_allocation(*args, **kwargs):
        raise AssertionError("admission must reject before constructing the model")

    monkeypatch.setattr(block_lm, "Brain3BlockLM", no_model_allocation)
    with pytest.raises(ValueError, match="explicit.*fresh_optimizer"):
        train_reasoning_loop(
            {}, checkpoint_path=checkpoint, tasks_path=tasks_path,
            tokenizer_path=tokenizer_path, updates=1)


def test_wrong_tokenizer_is_rejected_even_for_explicit_adoption(tmp_path, monkeypatch):
    from brain3 import block_lm

    checkpoint, tokenizer_path, tasks_path = make_setup(tmp_path)
    state = _load(checkpoint)
    state["tokenizer_hash"] = "0" * 64
    torch.save(state, checkpoint)

    def no_model_allocation(*args, **kwargs):
        raise AssertionError("wrong-tokenizer weights must not reach a forward")

    monkeypatch.setattr(block_lm, "Brain3BlockLM", no_model_allocation)
    with pytest.raises(ValueError, match="tokenizer identity"):
        train_reasoning_loop(
            {}, checkpoint_path=checkpoint, tasks_path=tasks_path,
            tokenizer_path=tokenizer_path, updates=1,
            recovery_mode="fresh_optimizer")


@pytest.mark.parametrize("changed", ["tasks_sha256", "replay_sha256", "code",
                                      "schedule", "objective", "optimizer", "forward"])
def test_exact_resume_refuses_changed_course_identity(changed):
    import copy
    from brain3.reasoning_training import (
        TRAINING_CONTRACT_SCHEMA, _admit_training_contract, _contract_signature,
    )

    contract = {"schema": TRAINING_CONTRACT_SCHEMA, "tasks_sha256": "a" * 64,
                "replay_sha256": "b" * 64, "code": {"continuous.py": "c" * 64},
                "schedule": {"memory_every": 2}, "objective": {"copy": 0.5},
                "optimizer": {"peak_lr": 2e-7}, "forward": {"amp": "bf16"}}
    contract["signature"] = _contract_signature(contract)
    current = copy.deepcopy(contract)
    current[changed] = "changed"
    current["signature"] = _contract_signature(current)
    with pytest.raises(ValueError, match="contract changed"):
        _admit_training_contract({"row_order": contract}, current, None)
    with pytest.raises(ValueError, match="only adopts.*once"):
        _admit_training_contract({"row_order": contract}, contract, "fresh_optimizer")


def test_exact_adam_refuses_lost_parameter_moments():
    from brain3.optim import DMLFriendlyAdamW
    from brain3.reasoning_training import _validate_exact_adam

    model = torch.nn.Linear(2, 1)
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=1e-3)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    names = [name for name, _ in model.named_parameters()]
    checkpoint = {"param_names": names, "optimizer": optimizer.state_dict()}
    saved = {"global_update": 6, "optimizer_start_update": 5,
             "optimizer_state_parameter_names": names}
    _validate_exact_adam(checkpoint, model, saved)
    checkpoint["optimizer"]["state"].pop(1)
    with pytest.raises(ValueError, match="inventory differs"):
        _validate_exact_adam(checkpoint, model, saved)
