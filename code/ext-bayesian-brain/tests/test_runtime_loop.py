"""The one runtime is the one loop: training, evaluation and entity share it."""
from __future__ import annotations

import inspect
from dataclasses import fields, replace

import pytest
import torch

from brain3.continuous import Brain3Runtime
from brain3.learning_stages import LearningStage


def make_runtime(tmp_path, *, with_store=False):
    from tokenizers import Tokenizer

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from tests.test_reasoning_training import make_setup

    checkpoint, tokenizer_path, _tasks = make_setup(tmp_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"], strict=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # The shared course fixture maps all Chinese to <unk>. Give runtime causal
    # counterfactuals real token identities without enlarging the tiny model.
    tokenizer.add_tokens(list("你好呀再见小梦用户：\n预算三千块改成两八多少记住了"))
    runtime = Brain3Runtime(
        model, tokenizer, None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False, ticks=2, max_new_tokens=4,
        user_id="u1", started_at="2027-03-02T10:00:00")
    store = None
    if with_store:
        from brain3.dialogue_memory import write_dialogue_facts
        from brain3.persistent_memory import PersistentMemoryStore

        store = PersistentMemoryStore(tmp_path / "runtime_facts.db", create=True)
        write_dialogue_facts(
            store,
            [{"sample_id": "seed", "events": [
                {"event_id": "seed_1", "session_id": "s0",
                 "observed_time": "2027-03-01T10:00:00", "role": "user",
                 "content": "老师要求正文1500到1800字。", "train_target": False}]}],
            tokenizer, tokenizer_sha256=runtime.tokenizer_sha256, partition="live")
        runtime.bind_memory(store)
    return runtime, tokenizer, model, store


def matching_runtime(runtime):
    """An independent live timeline with exactly the same F and token identity."""
    return Brain3Runtime(
        runtime.core, runtime.tokenizer, runtime.sensory,
        learning_stage=runtime.learning_stage,
        sensory_trained=runtime.sensory_trained, ticks=runtime.ticks,
        max_new_tokens=runtime.max_new_tokens, user_id=runtime.user_id,
        started_at=runtime.started_at,
        tokenizer_sha256=runtime.tokenizer_sha256)


def assert_nested_equal(left, right, *, exact=False):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        torch.testing.assert_close(
            left, right, rtol=0.0 if exact else 1e-5,
            atol=0.0 if exact else 1e-6)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key], exact=exact)
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b, exact=exact)
    else:
        assert left == right


def assert_same_timeline(left, right):
    assert left._timeline_ids == right._timeline_ids
    assert left._last_session == right._last_session
    for field in fields(left.thought):
        assert_nested_equal(getattr(left.thought, field.name),
                            getattr(right.thought, field.name))


def force_speech(model, body, *, prefix_length, observations):
    """Force only sampled logits; preserve the real F and all committed state."""
    from brain3.dialogue_training import EOS_ID

    original = model.token_step
    original_readout = model.thought_readout
    committed = []

    def recording(state, history_mean, query, token_ids, **kwargs):
        readout = original(state, history_mean, query, token_ids, **kwargs)
        assert kwargs.get("return_readout") and isinstance(readout, dict)
        committed.append(int(token_ids[0, 0]))
        return readout

    def forced(thought, **kwargs):
        readout = original_readout(thought, **kwargs)
        if readout["logits"] is not None:
            position = thought.ticks_done - observations - prefix_length
            target = body[position] if 0 <= position < len(body) else EOS_ID
            readout = dict(readout)
            logits = torch.full_like(readout["logits"], -100.0)
            logits[..., target] = 100.0
            readout["logits"] = logits
            readout["self_logits"] = torch.full(
                (thought.state.shape[0], 4), -100.0, device=thought.state.device)
        return readout

    model.token_step = recording
    model.thought_readout = forced

    def restore():
        model.token_step = original
        model.thought_readout = original_readout

    return restore, committed


def test_serialisation_matches_the_dialogue_course(tmp_path):
    from brain3.dialogue_training import stream_tokens_and_labels

    runtime, tokenizer, _model, _store = make_runtime(tmp_path)
    row = {"user_id": "u1", "sessions": [{"session_id": "s1",
                                         "started_at": "2027-03-02T10:00:00"}],
           "events": [
               {"event_id": "e1", "session_id": "s1",
                "observed_time": "2027-03-02T10:00:00", "role": "user",
                "content": "你好", "train_target": False},
               {"event_id": "e2", "session_id": "s1",
                "observed_time": "2027-03-02T10:00:00", "role": "assistant",
                "content": "你好呀", "train_target": True}]}
    expected, _labels = stream_tokens_and_labels(tokenizer, row)
    ids = runtime._dialogue_event_ids("user", "你好", session_id="s1")
    ids += runtime._dialogue_event_ids("assistant", "你好呀", session_id="s1")
    assert ids == expected


def test_teacher_forced_turn_keeps_final_state_and_graph(tmp_path):
    runtime, tokenizer, model, _store = make_runtime(tmp_path)
    model.train()
    first = runtime.learn_turn("你好", "你好呀", session_id="s1")
    assert first.loss is not None and first.loss.requires_grad
    assert runtime.thought is not None and runtime.thought.state.requires_grad
    # Every observed event advances F, then the assistant cue and each spoken
    # token commit one more transition. The exact count includes the observed
    # user tokens now; the invariant is that it grows and the graph survives.
    first_ticks = int(runtime.thought.ticks_done)
    assert first_ticks > 0
    before = float(runtime.thought.state.detach().norm())
    second = runtime.learn_turn("今天天气怎么样", "还不错", session_id="s1")
    second.loss.backward()
    assert any(parameter.grad is not None and
               float(parameter.grad.abs().sum()) > 0.0
               for parameter in model.parameters())
    assert runtime.thought.ticks_done > first_ticks
    assert float(runtime.thought.state.detach().norm()) != before


def test_each_turn_recalls_and_writes_back_into_the_same_store(tmp_path):
    runtime, _tokenizer, model, store = make_runtime(tmp_path, with_store=True)
    model.train()
    first = runtime.learn_turn("老师要求正文1500到1800字。", "记住了",
                               session_id="s1")
    assert first.recalled
    assert runtime.thought.recalled_keys is not None
    runtime.learn_turn("字数要求是多少？", "1500到1800字", session_id="s1")
    assert runtime.view is not None and runtime.thought.ticks_done > 0
    # Written through the SAME store the recall reads.
    from brain3.dialogue_memory_training import dialogue_memory_view
    view = dialogue_memory_view(store, "live")
    candidates = store.candidates(
        view, list(runtime.tokenizer.encode("字数要求").ids),
        stage=LearningStage.DIALOGUE_POSTTRAINING)
    assert candidates


def test_observe_event_preserves_valid_at_in_timeline_and_memory(tmp_path):
    runtime, _tokenizer, _model, store = make_runtime(tmp_path, with_store=True)
    runtime.observe_event(
        "user", "预算三千块", session_id="s1", event_id="valid_1",
        observed_time="2027-03-02T10:00:00", valid_at=1_900_000_000,
        remember_fact=True)

    assert runtime.latest_observation.valid_at == 1_900_000_000
    assert runtime._observation_log[-1]["valid_at"] == 1_900_000_000
    stored = store.connection.execute(
        "SELECT valid_at FROM evidence_objects WHERE "
        "json_extract(source_metadata_json,'$.source_event_id')=?",
        ("valid_1",)).fetchall()
    assert stored and {row[0] for row in stored} == {1_900_000_000}


def test_say_turn_uses_the_same_loop_and_keeps_the_timeline(tmp_path):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path)
    result = runtime.say_turn("你好", session_id="s1")
    assert isinstance(result.reply, str)
    assert runtime.thought is not None and runtime.thought.ticks_done > 0
    assert runtime.thought.state.requires_grad is False
    second = runtime.say_turn("再说一句", session_id="s1")
    assert isinstance(second.reply, str)


def test_snapshot_restores_the_whole_state_and_segmented_run_matches(tmp_path):
    runtime, tokenizer, model, _store = make_runtime(tmp_path)
    model.eval()
    runtime.observe_message("你好", session_id="s1")
    snapshot = tmp_path / "runtime.pt"
    runtime.save(snapshot)
    restored = Brain3Runtime(
        model, tokenizer, None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False, ticks=2, max_new_tokens=4,
        user_id="u1", started_at="2027-03-02T10:00:00")
    restored.restore(snapshot)
    assert torch.allclose(restored.thought.state, runtime.thought.state)
    assert torch.allclose(restored.thought.history_mean, runtime.thought.history_mean)
    assert restored.thought.ticks_done == runtime.thought.ticks_done
    assert restored._header_sent == runtime._header_sent
    uninterrupted = runtime.say_turn("今天怎么样", session_id="s1")
    segmented = restored.say_turn("今天怎么样", session_id="s1")
    assert segmented.reply == uninterrupted.reply
    assert torch.allclose(restored.thought.state, runtime.thought.state)


def test_snapshot_carries_the_recalled_working_memory(tmp_path):
    runtime, tokenizer, model, store = make_runtime(tmp_path, with_store=True)
    model.train()
    runtime.learn_turn("老师要求正文1500到1800字。", "记住了", session_id="s1")
    recalled_ids = tuple(runtime.thought.recalled_evidence_ids)
    assert recalled_ids
    snapshot = tmp_path / "runtime_memory.pt"
    runtime.save(snapshot)
    restored = Brain3Runtime(
        model, tokenizer, None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False, ticks=2, max_new_tokens=4,
        user_id="u1", started_at="2027-03-02T10:00:00")
    restored.bind_memory(store)
    restored.restore(snapshot)
    assert tuple(restored.thought.recalled_evidence_ids) == recalled_ids
    assert restored.thought.recalled_keys is not None
    assert torch.allclose(restored.thought.recalled_keys,
                          runtime.thought.recalled_keys)
    assert restored.thought.pre_recall_query is not None


def test_teacher_forced_turns_keep_cross_turn_credit(tmp_path):
    runtime, _tokenizer, model, _store = make_runtime(tmp_path)
    model.train()
    runtime.teacher_forced("你好", "你好呀")
    first_state = runtime.thought.state
    first_state.retain_grad()
    second = runtime.teacher_forced("再见", "再见")
    before_backward = runtime.snapshot()
    # Only the later event owns this loss: a gradient on the earlier boundary
    # proves cross-event credit rather than two unrelated local objectives.
    loss = torch.nn.functional.cross_entropy(second["logits"], second["target"])
    loss.backward()
    assert first_state.grad is not None
    assert torch.isfinite(first_state.grad).all()
    assert float(first_state.grad.abs().sum()) > 0.0
    assert_nested_equal(runtime.snapshot(), before_backward, exact=True)
    assert runtime.thought.ticks_done > 0
    assert any(
        parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0
        for parameter in model.parameters())

def test_speech_commits_one_state_per_spoken_token(tmp_path):
    from brain3.dialogue_training import ASSISTANT_PREFIX, EOS_ID

    runtime, tokenizer, model, _store = make_runtime(tmp_path)
    committed = []
    original = model.token_step

    def recording(state, history_mean, query, token_ids, **kwargs):
        output = original(state, history_mean, query, token_ids, **kwargs)
        committed.append(int(token_ids[0, 0]))
        return output

    model.token_step = recording
    result = runtime.say_turn("你好", session_id="s1")
    expected_runtime = matching_runtime(runtime)
    observed = expected_runtime._dialogue_event_ids("user", "你好", session_id="s1")
    cue = tokenizer.encode(ASSISTANT_PREFIX).ids
    body = [row["token"] for row in runtime.last_speech_trace
            if row["token"] != EOS_ID]
    assert committed == observed + cue + body
    assert runtime._timeline_ids == committed
    assert tokenizer.decode(body).strip() == result.reply
    assert len(committed) == result.ticks_done
    assert runtime.thought.ticks_done == len(committed)


def test_teacher_forced_positions_replay_the_generation_transitions(tmp_path):
    from brain3.dialogue_training import ASSISTANT_PREFIX

    runtime, tokenizer, model, _store = make_runtime(tmp_path)
    model.eval()
    replay = matching_runtime(runtime)
    runtime.observe_message("你好", session_id="s1")
    replay.observe_message("你好", session_id="s1")
    data = runtime._response_forward(runtime._timeline_ids, "你好呀", None)
    prefix = tokenizer.encode(ASSISTANT_PREFIX).ids
    body = tokenizer.encode("你好呀").ids
    rows = []
    for token in prefix + body:
        rows.extend(replay._advance_tokens([token], readouts=True))
    replayed = torch.stack(
        [row["logits"][:, 0] for row in rows[len(prefix) - 1:]],
        dim=1).reshape_as(data["logits"])
    assert replayed.shape == data["logits"].shape
    torch.testing.assert_close(replayed, data["logits"], atol=1e-6, rtol=1e-5)
    assert_same_timeline(runtime, replay)


def test_token_step_commits_the_state_each_step(tmp_path):
    runtime, _tokenizer, model, _store = make_runtime(tmp_path)
    model.eval()
    vocab = int(model.config.vocab_size)
    tokens = torch.randint(1, vocab, (1, 10))
    thought = model.begin_thought(tokens)
    device = tokens.device
    first_state, _, _, _ = model.token_step(
        thought.state, thought.history_mean, thought.query,
        tokens[:, 0:1], context_ids=tokens[:, :1], memory=thought)
    assert not torch.allclose(first_state, thought.state)
    # Two different second tokens must produce two different third states: the
    # second token was really committed, not skipped back to the turn start.
    same, _, _, _ = model.token_step(
        first_state, thought.history_mean, thought.query,
        tokens[:, 1:2], context_ids=tokens[:, :2], memory=thought)
    wrong = torch.tensor([[int(tokens[0, 8])]], dtype=torch.long, device=device)
    other_state, other_hist, other_query, _ = model.token_step(
        first_state, thought.history_mean, thought.query,
        wrong, context_ids=torch.cat((tokens[:, :1], wrong), dim=1),
        memory=thought)
    same_next, _, _, _ = model.token_step(
        same, thought.history_mean, thought.query,
        tokens[:, 2:3], context_ids=tokens[:, :3], memory=thought)
    other_next, _, _, _ = model.token_step(
        other_state, other_hist, other_query,
        tokens[:, 2:3], context_ids=torch.cat((torch.cat((tokens[:, :1], wrong),
                                                        dim=1), tokens[:, 2:3]), dim=1),
        memory=thought)
    assert not torch.allclose(same_next, other_next)


def test_eos_ends_speech_without_touching_the_state(tmp_path):
    from brain3.dialogue_training import ASSISTANT_PREFIX, EOS_ID

    runtime, tokenizer, model, _store = make_runtime(tmp_path)
    control = matching_runtime(runtime)
    observed = matching_runtime(runtime)._dialogue_event_ids(
        "user", "你好", session_id="s1")
    prefix = tokenizer.encode(ASSISTANT_PREFIX).ids
    restore, committed = force_speech(
        model, [], prefix_length=len(prefix), observations=len(observed))
    result = runtime.say_turn("你好", session_id="s1")
    restore()
    control.teacher_forced("你好", "", session_id="s1")
    assert result.reply == ""
    assert runtime.last_speech_trace[-1]["token"] == EOS_ID
    assert committed == observed + prefix
    assert runtime.thought.ticks_done == len(committed)
    assert_same_timeline(runtime, control)

def test_token_step_matches_the_parallel_anchor_readout(tmp_path):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path)
    model = runtime.core
    model.eval()
    vocab = int(model.config.vocab_size)
    tokens = torch.randint(1, vocab, (1, 12))
    position = 7
    carry = model.begin_thought(tokens[:, :position + 1])
    parallel = model.reasoning_logits(
        tokens, anchors=[position], ticks=1, carry_thought=carry)
    _state, _history, _query, logits = model.token_step(
        carry.state, carry.history_mean, carry.query,
        tokens[:, position:position + 1],
        context_ids=tokens[:, :position + 1], memory=carry)
    # Same committed history and the same readout: the per-token entity path and
    # the parallel anchor path must agree at the position they share.
    difference = float((logits - parallel["logits"]).abs().max())
    assert difference < 1e-5, difference


def test_learning_objective_supervises_the_stop_channel_only(tmp_path):
    runtime, _tokenizer, model, _store = make_runtime(tmp_path)
    model.train()
    vocab = int(model.config.vocab_size)
    original = model.token_step

    def fake_token_step(state, history_mean, query, token_ids, **kwargs):
        readout = original(state, history_mean, query, token_ids, **kwargs)
        batch = int(token_ids.shape[0])
        device = token_ids.device
        if readout["logits"] is None:
            return readout
        # A loud recall-gate channel must NOT be the supervision target.
        self_logit = torch.tensor(
            [[0.0, 0.0, 0.0, 100.0]], device=device, requires_grad=True)
        return {**readout,
                "logits": torch.zeros(batch, 1, vocab, device=device),
                "self_logits": self_logit}

    model.token_step = fake_token_step
    result = runtime.learn_turn("你好", "你好呀", session_id="s1")
    import math

    expected = math.log(vocab)
    assert abs(float(result.loss.detach()) - expected) < 1e-4
    stop = result.terms["stop"]
    assert abs(float(stop["sum"].detach()) / stop["count"] - math.log(2.0)) < 1e-4


def test_remember_turn_advances_the_memory_clock(tmp_path):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path, with_store=True)
    runtime.learn_turn("预算三千块", "记住了", session_id="s1")
    runtime.learn_turn("预算改成两千八", "好", session_id="s3")
    recalled = runtime.recall_for("预算现在多少")
    assert recalled is not None
    observed = {}
    for candidate in recalled.candidates:
        for key in ("三千", "两千八"):
            if key in candidate.text:
                observed[key] = candidate.observed_at
    assert set(observed) == {"三千", "两千八"}
    assert observed["两千八"] > observed["三千"]

def test_state_stays_inside_the_configured_radius_every_tick(tmp_path):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path)
    model = runtime.core
    vocab = int(runtime.core.config.vocab_size)
    tokens = torch.randint(1, vocab, (1, 24))
    thought = model.begin_thought(tokens)
    radius = float(model.config.state_radius)
    drive_radius = float(model.config.drive_radius)
    for _ in range(6):
        step = model.cognitive_step(thought)
        assert step["state_norm"] <= radius + 1e-4
        assert step["drive_norm"] <= drive_radius + 1e-4
        assert float(thought.state.norm()) <= radius + 1e-4
        # Content is a recorded magnitude, not a positivity invariant: a tiny
        # random model may legitimately produce an all-zero encoder output.
        assert step["content_norm"] >= 0.0
        assert torch.isfinite(torch.tensor(step["content_norm"]))


def test_projection_rescales_an_out_of_range_state(tmp_path):
    from brain3.block_lm import BlockLMConfig, Brain3BlockLM

    runtime, _tokenizer, _model, _store = make_runtime(tmp_path)
    model = runtime.core
    model.config.state_radius = 2.0
    vocab = int(model.config.vocab_size)
    thought = model.begin_thought(torch.randint(1, vocab, (1, 16)))
    direction = torch.randn_like(thought.state)
    thought.state = direction * (50.0 / float(direction.norm()))
    assert float(thought.state.norm()) > 2.0
    model.cognitive_step(thought)
    assert float(thought.state.norm()) <= 2.0 + 1e-4
    assert isinstance(model.config, BlockLMConfig)


def test_content_beyond_the_hard_cap_stops_the_update(tmp_path):
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig, ContentOutOfBounds

    model = Brain3BlockLM(BlockLMConfig(
        vocab_size=32, dim=16, conv_channels=4, ticks=2, n_anchors=2,
        context_residual_dilations=(), content_radius=1e-9)).eval()
    thought = model.begin_thought(torch.randint(1, 32, (1, 8)))
    # Deterministic non-zero content: the cap must be checked against the real
    # magnitude, not against whatever this random initialisation produced.
    thought.content = thought.content + 1.0
    assert float(thought.content.norm()) > 1e-9
    try:
        model.cognitive_step(thought)
    except ContentOutOfBounds as exc:
        assert "content_radius" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("an out-of-bound content magnitude must stop the tick")


def test_history_background_uses_the_configured_decay(tmp_path):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path)
    model = runtime.core
    vocab = int(model.config.vocab_size)
    thought = model.begin_thought(torch.randint(1, vocab, (1, 12)))
    previous = thought.history_mean.detach().clone()
    model.cognitive_step(thought)
    decay = float(model.config.history_decay)
    assert decay == 0.9
    expected = previous * decay + thought.state.detach() * (1.0 - decay)
    assert torch.allclose(thought.history_mean, expected, atol=1e-5)


def test_radius_config_survives_a_roundtrip_and_a_runtime_restore(tmp_path):
    from dataclasses import asdict

    from brain3.block_lm import BlockLMConfig

    config = BlockLMConfig(vocab_size=32, dim=16, state_radius=12.5,
                           drive_radius=9.0, content_radius=7.0,
                           history_decay=0.8)
    restored = BlockLMConfig(**asdict(config))
    assert restored.state_radius == 12.5
    assert restored.drive_radius == 9.0
    assert restored.content_radius == 7.0
    assert restored.history_decay == 0.8

    runtime, tokenizer, model, _store = make_runtime(tmp_path)
    runtime.observe_message("你好", session_id="s1")
    snapshot = tmp_path / "runtime.pt"
    runtime.save(snapshot)
    data = torch.load(snapshot, map_location="cpu", weights_only=False)
    data["radii"]["state_radius"] = 32.0
    bad = tmp_path / "bad_runtime.pt"
    torch.save(data, bad)
    fresh = Brain3Runtime(
        model, tokenizer, None,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=False, ticks=2, max_new_tokens=4,
        user_id="u1", started_at="2027-03-02T10:00:00")
    try:
        fresh.restore(bad)
    except ValueError as exc:
        assert "state_radius" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("a snapshot with a different radius must be rejected")

def test_speech_trace_and_cloned_thought_are_independent(tmp_path):
    from brain3.continuous import SPEECH_TRACE_FIELDS

    runtime, _tokenizer, model, _store = make_runtime(tmp_path)
    with torch.no_grad():
        model.cognitive_stop_head.weight.zero_()
        model.cognitive_stop_head.bias[0] = -20
    runtime.say_turn("你好", session_id="s1")
    assert runtime.last_speech_trace
    assert all(set(step) == SPEECH_TRACE_FIELDS
               and "token" in step and "stop" in step
               for step in runtime.last_speech_trace)
    assert all(step["vocab_probability"] is not None
               and step["copy_probability"] == 0.0
               and step["mixed_probability"] == pytest.approx(step["vocab_probability"])
               and step["copy_sources"] == []
               for step in runtime.last_speech_trace)
    clone = runtime.clone_thought()
    two = clone.state * 2
    clone.state = two
    assert not torch.allclose(clone.state, runtime.thought.state)
    clone2 = runtime.clone_thought()
    assert torch.allclose(clone2.state, runtime.thought.state)


def test_copy_attention_nll_uses_probabilities_not_second_softmax():
    from brain3.continuous import copy_attention_nll

    alpha = torch.tensor([[0.9, 0.1]])
    match = torch.tensor([[True, False]])
    loss = float(copy_attention_nll(alpha, match))
    assert abs(loss - (-torch.log(torch.tensor(0.9)).item())) < 1e-6
    both = float(copy_attention_nll(alpha, torch.tensor([[True, True]])))
    assert abs(both) < 1e-6


def test_copy_keys_channel_roundtrip(tmp_path):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path, with_store=True)
    runtime.remember_turn("预算先按三千块来。", session_id="s1")
    runtime.learn_turn("预算多少", "两千八。")
    thought = runtime.thought
    keys = thought.recalled_keys
    assert keys is not None, "learn_turn must recall at least one evidence transition"
    copy_keys = keys * 0.5 + 0.1
    runtime.core.attach_recalled_memory(
        thought, keys, thought.recalled_values, thought.recalled_evidence_ids,
        stage=runtime.learning_stage, copy_keys=copy_keys)
    assert thought.recalled_copy_keys is not None
    assert torch.allclose(thought.recalled_copy_keys, copy_keys)
    clone = runtime.clone_thought()
    assert clone.recalled_copy_keys is not None
    runtime.core.clear_recalled_memory(thought)
    assert thought.recalled_copy_keys is None


def test_entity_path_always_supplies_context_and_memory(tmp_path):
    """Training and generation may only use the entity transition (A11)."""
    runtime, _tokenizer, model, _store = make_runtime(tmp_path)
    calls = []
    original = model.token_step

    def recording(state, history_mean, query, token_ids, **kwargs):
        calls.append(dict(kwargs))
        return original(state, history_mean, query, token_ids, **kwargs)

    model.token_step = recording
    runtime.learn_turn("你好", "你好呀", session_id="s1")
    runtime.say_turn("再见", session_id="s1")
    assert calls
    for kwargs in calls:
        assert kwargs.get("context_ids") is not None
        assert kwargs.get("memory") is not None
    # The private entity helper itself refuses a missing half of the contract:
    # there is no entity path that silently degrades to a probe transition.
    thought = runtime.thought
    with pytest.raises(ValueError, match="context_ids"):
        runtime._entity_token_step(thought.state, thought.history_mean,
                                   thought.query, 1, None, thought, None)
    with pytest.raises(ValueError, match="memory"):
        runtime._entity_token_step(thought.state, thought.history_mean,
                                   thought.query, 1, [1, 2], None, None)


def test_default_token_step_is_a_degenerate_probe_not_the_entity_path(tmp_path):
    """The keyword defaults are explicitly NOT equivalent entity inputs (A11).

    This test is labelled degenerate on purpose: it asserts that omitting
    ``context_ids``/``memory`` changes the transition, so a default call may
    never be reported as the entity's logits.
    """
    from brain3.block_lm import Brain3BlockLM

    runtime, _tokenizer, _model, _store = make_runtime(tmp_path)
    model = runtime.core
    model.eval()
    assert "DEGENERATE" in inspect.getdoc(Brain3BlockLM.token_step)
    assert "not legal" in inspect.getdoc(Brain3BlockLM.token_step)
    vocab = int(model.config.vocab_size)
    tokens = torch.randint(1, vocab, (1, 9))
    thought = model.begin_thought(tokens)
    with torch.no_grad():
        degenerate = model.token_step(
            thought.state, thought.history_mean, thought.query,
            tokens[:, 8:9])
        entity = model.token_step(
            thought.state, thought.history_mean, thought.query,
            tokens[:, 8:9], context_ids=tokens, memory=thought)
    assert not torch.allclose(degenerate[0], entity[0])
    assert not torch.allclose(degenerate[3], entity[3])


def test_truncated_speech_commits_the_last_spoken_token(tmp_path):
    """A spoken token is part of the timeline even when generation is cut."""
    from brain3.dialogue_training import ASSISTANT_PREFIX

    runtime, tokenizer, model, _store = make_runtime(tmp_path)
    control = matching_runtime(runtime)
    observed = matching_runtime(runtime)._dialogue_event_ids(
        "user", "你好", session_id="s1")
    prefix = tokenizer.encode(ASSISTANT_PREFIX).ids
    body = tokenizer.encode("你好呀").ids
    assert len(body) == 3 and len(set(body)) == 3
    restore, committed = force_speech(
        model, body, prefix_length=len(prefix), observations=len(observed))
    result = runtime.say_turn("你好", session_id="s1", max_new_tokens=3)
    restore()
    control.teacher_forced("你好", "你好呀", session_id="s1")
    assert committed == observed + prefix + body
    assert result.ticks_done == runtime.thought.ticks_done == len(committed)
    assert tokenizer.decode(body).strip() == result.reply
    assert runtime._timeline_ids[-1] == body[-1]
    assert_same_timeline(runtime, control)





def test_precomputed_content_matches_the_context_encoding(tmp_path):
    runtime, _tokenizer, model, _store = make_runtime(tmp_path)
    model.eval()
    context = torch.tensor([[1, 5, 7, 9, 11, 13]], dtype=torch.long)
    token = context[:, -1:]
    device = model.encoder.embedding.weight.device
    context = context.to(device)
    token = token.to(device)
    dim = int(model.config.dim)
    state = torch.randn(1, dim, device=device)
    history = torch.randn(1, dim, device=device)
    query = torch.nn.functional.normalize(torch.randn(1, dim, device=device), dim=-1)
    with torch.no_grad():
        content = model.encode_causal_positions(context, [context.shape[1] - 1])
        from_context = model.token_step(state, history, query, token,
                                        context_ids=context)
        from_content = model.token_step(state, history, query, token,
                                        context_ids=context, content=content)
    for left, right in zip(from_context, from_content):
        assert torch.allclose(left, right, atol=1e-6, rtol=1e-5)


def test_learn_response_returns_the_stop_objective(tmp_path):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path, with_store=True)
    runtime.observe_event("user", "预算三千块", session_id="s1",
                          observed_time="2027-03-01T20:00:00", remember_fact=True)
    result = runtime.learn_response("记住了", session_id="s1")
    assert "dialogue" in result.terms
    assert "stop" in result.terms, "the formal event course must consume stop supervision"
    assert int(result.terms["stop"]["count"]) > 0
    assert result.terms["stop"]["sum"].requires_grad


def test_generation_commits_the_user_fact_before_recall(tmp_path):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path, with_store=True)
    seen = {}
    original = runtime.recall_for

    def spy(text):
        seen["store_version_at_recall"] = (
            None if runtime.store is None else int(runtime.store.latest_version))
        return original(text)

    runtime.recall_for = spy
    runtime.say_turn("预算三千块", session_id="s1", max_new_tokens=1)
    assert seen.get("store_version_at_recall") is not None
    assert seen["store_version_at_recall"] >= 1, (
        "the current user fact must be readable before the response reads memory")


def test_first_observation_commits_each_real_token_without_padding(tmp_path):
    from brain3.continuous import Observation

    runtime, tokenizer, model, _store = make_runtime(tmp_path)
    control = matching_runtime(runtime)
    one = tokenizer.encode("你").ids
    assert len(one) == 1
    calls = []
    original = model.token_step

    def recording(state, history_mean, query, token_ids, **kwargs):
        calls.append((token_ids.tolist(), kwargs["context_ids"].tolist(),
                      int(kwargs["memory"].keys.shape[1])))
        return original(state, history_mean, query, token_ids, **kwargs)

    model.token_step = recording
    runtime.observe(Observation("first", "你"))
    runtime.observe(Observation("second", "好呀"))
    model.token_step = original
    control.observe(Observation("combined", "你好呀"))
    expected = tokenizer.encode("你好呀").ids
    assert [entry[0][0][0] for entry in calls] == expected
    assert [entry[1][0] for entry in calls] == [
        expected[:position + 1] for position in range(len(expected))]
    assert [entry[2] for entry in calls] == [0, 1, 2]
    assert runtime.thought.ticks_done == 3
    assert runtime._timeline_ids == expected
    assert_same_timeline(runtime, control)


@pytest.mark.parametrize("response_session", ["s1", "s2"])
def test_unsupervised_assistant_matches_teacher_state_with_recall(
        tmp_path, response_session):
    from brain3.dialogue_training import ASSISTANT_PREFIX, EOS_ID

    runtime, tokenizer, model, store = make_runtime(tmp_path, with_store=True)
    observed = matching_runtime(runtime)
    observed.bind_memory(store)
    try:
        with torch.no_grad():
            for subject in (runtime, observed):
                subject.observe_event(
                    "user", "预算多少", session_id="s1", event_id="question_1")
            runtime.learn_response(
                "你好呀", session_id=response_session,
                observed_time="2027-03-03T09:00:00+00:00",
                event_id="response_1")
            observed.observe_assistant(
                "你好呀", session_id=response_session,
                observed_time="2027-03-03T09:00:00+00:00",
                event_id="response_1")
        assert runtime.thought.recalled_keys is not None
        assert_same_timeline(runtime, observed)
        assert runtime._last_observed == observed._last_observed
        assert runtime.event_tick == observed.event_tick == 2
        assert runtime.latest_observation == observed.latest_observation
        suffix = (tokenizer.encode(ASSISTANT_PREFIX).ids +
                  tokenizer.encode("你好呀").ids)
        assert runtime._timeline_ids[-len(suffix):] == suffix
        assert EOS_ID not in suffix
    finally:
        store.close()


def test_failed_cross_session_response_rolls_back_event_ledger(tmp_path, monkeypatch):
    runtime, _tokenizer, _model, _store = make_runtime(tmp_path)
    runtime.observe_event("user", "预算多少", session_id="s1", event_id="question_1")
    before = runtime.snapshot()
    original = runtime._response_forward

    def late_failure(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("synthetic late response failure")

    monkeypatch.setattr(runtime, "_response_forward", late_failure)
    with pytest.raises(RuntimeError, match="synthetic late response failure"):
        runtime.learn_response("你好呀", session_id="s2", event_id="response_1")
    assert_nested_equal(runtime.snapshot(), before, exact=True)
