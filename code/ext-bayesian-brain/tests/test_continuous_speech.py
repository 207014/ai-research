"""Interruptible speech reads and commits the one live recurrent timeline."""
from __future__ import annotations

from copy import deepcopy
import hashlib

import pytest
import torch

from brain3.continuous import SESSION_MARKER, SPEECH_TRACE_FIELDS
from brain3.dialogue_training import ASSISTANT_PREFIX, EOS_ID
from tests.test_runtime_loop import (
    assert_nested_equal,
    assert_same_timeline,
    make_runtime,
    matching_runtime,
)


def force_readout(monkeypatch, model, choose):
    """Control the next sampled token while keeping every real F transition."""
    original = model.thought_readout
    seen = []

    def forced(thought, **kwargs):
        result = original(thought, **kwargs)
        if result["logits"] is not None:
            seen.append((thought.state.detach().clone(), thought.ticks_done))
            target = choose(thought)
            result = dict(result)
            result["logits"] = torch.full_like(result["logits"], -100.0)
            result["logits"][..., target] = 100.0
            result["self_logits"] = torch.full_like(result["self_logits"], -100.0)
        return result

    monkeypatch.setattr(model, "thought_readout", forced)
    return seen


def test_speech_uses_intervening_thought_and_observation_without_replaying_prefix(tmp_path, monkeypatch):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    token = tokenizer.token_to_id("你")
    seen = force_readout(monkeypatch, model, lambda _thought: token)
    runtime.observe_message("你好", session_id="s1")
    prefix = tokenizer.encode(ASSISTANT_PREFIX).ids
    start = len(runtime._timeline_ids)
    first = runtime.say_next()
    assert runtime._timeline_ids[start:] == prefix + [token]

    runtime.think_one()
    current_state = runtime.thought.state.detach().clone()
    current_ticks = runtime.thought.ticks_done
    start = len(runtime._timeline_ids)
    second = runtime.say_next()
    assert second.event_id == first.event_id
    assert runtime._timeline_ids[start:] == [token]
    torch.testing.assert_close(seen[-1][0], current_state, rtol=0.0, atol=0.0)
    assert seen[-1][1] == current_ticks
    assert runtime.thought.ticks_done == current_ticks + 1

    runtime.observe_message("改成两千", session_id="s1")
    assert runtime._speech_event_id is None
    assert runtime._observation_log[-2]["text"] == second.text
    observed_ticks = runtime.thought.ticks_done
    start = len(runtime._timeline_ids)
    third = runtime.say_next()
    assert third.event_id != first.event_id
    assert runtime._timeline_ids[start:] == prefix + [token]
    assert seen[-1][1] == observed_ticks + len(prefix)
    assert [row["source"] for row in runtime._observation_log] == [
        "user_assertion", "endogenous", "user_assertion", "endogenous"]
    assert len(seen) == 3


@pytest.mark.parametrize("provided_generator", [False, True])
def test_failed_token_preserves_emitted_prefix_and_sampling_rng(tmp_path, monkeypatch, provided_generator):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    token = tokenizer.token_to_id("你")
    force_readout(monkeypatch, model, lambda _thought: token)
    runtime.observe_message("你好", session_id="s1")
    emitted = runtime.say_next()
    before = runtime.snapshot()
    generator = torch.Generator().manual_seed(731) if provided_generator else None
    rng_before = (torch.get_rng_state() if generator is None else generator.get_state()).clone()
    advance = runtime._advance_tokens

    def fail_after_candidate_commit(ids, **kwargs):
        result = advance(ids, **kwargs)
        if ids == [token]:
            raise RuntimeError("injected token commit failure")
        return result

    monkeypatch.setattr(runtime, "_advance_tokens", fail_after_candidate_commit)
    with pytest.raises(RuntimeError, match="injected token commit failure"):
        runtime.say_next(temperature=1.0, generator=generator)
    assert_nested_equal(runtime.snapshot(), before, exact=True)
    rng_after = torch.get_rng_state() if generator is None else generator.get_state()
    assert torch.equal(rng_after, rng_before)
    assert runtime._last_observed[2] == emitted.text

    monkeypatch.setattr(runtime, "_advance_tokens", advance)
    continued = runtime.say_next(temperature=1.0, generator=generator)
    assert continued.event_id == emitted.event_id and continued.token_id == token
    assert runtime._timeline_ids == before["thought"]["timeline_ids"] + [token]


def test_mid_speech_snapshot_continues_greedily_without_another_prefix(tmp_path, monkeypatch):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    token = tokenizer.token_to_id("你")
    force_readout(monkeypatch, model, lambda _thought: token)
    runtime.observe_message("你好", session_id="s1")
    first = runtime.say_next()
    path = runtime.save(tmp_path / "mid_speech.pt")
    restored = matching_runtime(runtime).restore(path)
    assert restored._speech_event_id == first.event_id
    assert_nested_equal(restored.last_speech_trace, runtime.last_speech_trace, exact=True)
    for _ in range(2):
        runtime.think_one()
        restored.think_one()
        assert runtime.say_next() == restored.say_next()
        assert_same_timeline(runtime, restored)
    assert runtime._speech_event_id == first.event_id
    before_finish = runtime.thought.state.detach().clone()
    tokens = list(runtime._timeline_ids)
    runtime.finish_speech()
    assert runtime._speech_event_id is None and runtime._timeline_ids == tokens
    torch.testing.assert_close(runtime.thought.state, before_finish, rtol=0.0, atol=0.0)


def test_say_turn_failure_rolls_back_the_unreturned_response_only(tmp_path, monkeypatch):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    token = tokenizer.token_to_id("你")
    force_readout(monkeypatch, model, lambda _thought: token)
    observed = matching_runtime(runtime)
    observed._stream_id = runtime._stream_id
    with torch.no_grad():
        observed.observe_event("user", "你好", session_id="s1", remember_fact=True)
    advance = runtime._advance_tokens
    spoken = 0

    def fail_on_second_body_token(ids, **kwargs):
        nonlocal spoken
        result = advance(ids, **kwargs)
        if ids == [token]:
            spoken += 1
            if spoken == 2:
                raise RuntimeError("injected aggregate response failure")
        return result

    monkeypatch.setattr(runtime, "_advance_tokens", fail_on_second_body_token)
    with pytest.raises(RuntimeError, match="injected aggregate response"):
        runtime.say_turn("你好", session_id="s1", max_new_tokens=3)
    assert spoken == 2
    assert_same_timeline(runtime, observed)
    assert_nested_equal(runtime.snapshot(), observed.snapshot(), exact=True)
    assert runtime.latest_observation.text == "你好"
    assert runtime.latest_observation.source == "user_assertion"
    assert runtime._speech_event_id is None


@pytest.mark.parametrize("forgery", [
    "cursor", "trace_token", "trace_probability", "trace_copy_probability", "whitespace"
])
def test_forged_mid_speech_metadata_is_rejected_atomically(tmp_path, monkeypatch, forgery):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    token = tokenizer.token_to_id("你")
    force_readout(monkeypatch, model, lambda _thought: token)
    runtime.observe_message("你好", session_id="s1")
    runtime.say_next()
    before = runtime.snapshot()
    forged = deepcopy(before)
    if forgery == "cursor":
        forged["dialogue"]["speech_event_id"] = forged["observation_log"][0]["event_id"]
    elif forgery == "trace_token":
        forged["dialogue"]["last_speech_trace"][0]["token"] = tokenizer.token_to_id("好")
    elif forgery == "trace_probability":
        forged["dialogue"]["last_speech_trace"][0]["stop"] = float("nan")
    elif forgery == "trace_copy_probability":
        forged["dialogue"]["last_speech_trace"][0]["copy_probability"] = 1.5
    else:
        text = " " + forged["latest_observation"]["text"]
        forged["latest_observation"]["text"] = text
        forged["observation_log"][-1]["text"] = text
        forged["dialogue"]["last_observed"]["content"] = text
    path = tmp_path / "forged.pt"
    torch.save(forged, path)
    with pytest.raises(ValueError, match="speech"):
        runtime.restore(path)
    assert_nested_equal(runtime.snapshot(), before, exact=True)


def test_failed_observation_restores_the_open_speech_segment(tmp_path, monkeypatch):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    force_readout(monkeypatch, model, lambda _thought: tokenizer.token_to_id("你"))
    runtime.observe_message("你好", session_id="s1")
    emitted = runtime.say_next()
    before = runtime.snapshot()
    record = runtime._record_dialogue_event

    def fail_after_observation(*args, **kwargs):
        record(*args, **kwargs)
        raise RuntimeError("injected observation record failure")

    monkeypatch.setattr(runtime, "_record_dialogue_event", fail_after_observation)
    with pytest.raises(RuntimeError, match="injected observation"):
        runtime.observe_message("改成两千", session_id="s1")
    assert_nested_equal(runtime.snapshot(), before, exact=True)
    assert runtime._speech_event_id == emitted.event_id
    monkeypatch.setattr(runtime, "_record_dialogue_event", record)
    assert runtime.say_next().event_id == emitted.event_id


@pytest.mark.parametrize("nonfinite", ["logits", "self_logits"])
def test_nonfinite_speech_readout_rolls_back_a_new_segment(tmp_path, monkeypatch, nonfinite):
    runtime, _tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    runtime.observe_message("你好", session_id="s1")
    before = runtime.snapshot()
    original = model.thought_readout

    def corrupted(thought, **kwargs):
        result = original(thought, **kwargs)
        if result["logits"] is not None:
            result = dict(result)
            result[nonfinite] = result[nonfinite].clone()
            result[nonfinite].reshape(-1)[0] = float("nan")
        return result

    monkeypatch.setattr(model, "thought_readout", corrupted)
    with pytest.raises(ValueError, match="nonfinite"):
        runtime.say_next()
    assert_nested_equal(runtime.snapshot(), before, exact=True)
    assert runtime._speech_event_id is None


def test_probe_origin_clone_preserves_open_cursor_and_reset_clears_it(tmp_path, monkeypatch):
    from tools.eval_structured import ProbeOrigin, clone_runtime

    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    force_readout(monkeypatch, model, lambda _thought: tokenizer.token_to_id("你"))
    runtime.observe_message("你好", session_id="s1")
    emitted = runtime.say_next()
    origin = ProbeOrigin.capture(runtime)
    clone = clone_runtime(runtime, origin)
    assert clone._speech_event_id == origin.speech_event_id == emitted.event_id
    assert_nested_equal(clone.last_speech_trace, runtime.last_speech_trace, exact=True)
    assert clone.last_speech_trace is not runtime.last_speech_trace
    assert clone.last_speech_trace[0] is not runtime.last_speech_trace[0]
    assert_same_timeline(clone, runtime)
    assert clone.say_next() == runtime.say_next()
    assert_same_timeline(clone, runtime)
    reset = clone_runtime(runtime, origin, reset_state=True)
    assert reset.thought is None and reset._timeline_ids == []
    assert reset._speech_event_id is None and reset.last_speech_trace == []
    assert runtime._speech_event_id == emitted.event_id


def test_session_switch_inserts_one_marker_and_preserves_the_carried_state(tmp_path, monkeypatch):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    token = tokenizer.token_to_id("你")
    force_readout(monkeypatch, model, lambda _thought: token)
    runtime.observe_message("你好", session_id="s1")
    first = runtime.say_next()
    reference = matching_runtime(runtime).restore(runtime.save(tmp_path / "session_speech.pt"))
    observed_time = "2026-10-26T12:00:00"
    before = len(runtime._timeline_ids)
    second = runtime.say_next(session_id="s2", observed_time=observed_time)
    marker = tokenizer.encode(SESSION_MARKER.format(observed_time=observed_time)).ids
    prefix = tokenizer.encode(ASSISTANT_PREFIX).ids
    assert runtime._timeline_ids[before:] == marker + prefix + [token]
    assert second.event_id != first.event_id and runtime._last_session == "s2"
    with torch.no_grad():
        reference.observe_assistant("你", session_id="s2", observed_time=observed_time)
    assert_same_timeline(runtime, reference)


def test_recalled_token_provenance_roundtrips_and_live_readout_tracks_replacement(tmp_path, monkeypatch):
    runtime, tokenizer, model, store = make_runtime(tmp_path, with_store=True)
    model.eval()
    token = tokenizer.token_to_id("你")
    try:
        force_readout(monkeypatch, model, lambda _thought: token)
        runtime.observe_message("预算多少", session_id="s1")
        runtime.say_next()
        recalled_ids = runtime.thought.recalled_token_ids
        assert recalled_ids and len(recalled_ids) == runtime.thought.recalled_keys.shape[1]
        clone = runtime.clone_thought()
        assert clone.recalled_token_ids == recalled_ids
        assert clone.recalled_keys.data_ptr() != runtime.thought.recalled_keys.data_ptr()
        restored = matching_runtime(runtime)
        restored.bind_memory(store)
        restored.restore(runtime.save(tmp_path / "memory_speech.pt"))
        assert_same_timeline(runtime, restored)
        assert restored.thought.recalled_token_ids == recalled_ids
        readout = model.thought_readout(restored.thought)
        assert tuple(readout["copy_evidence_ids"].tolist()) == recalled_ids

        # Replace the active bank with another explicitly aligned bank of the
        # same size: a stale per-utterance copy-ID capture must not survive it.
        thought = restored.thought
        replacement_ids = tuple(token for _ in recalled_ids)
        assert replacement_ids != recalled_ids
        model.attach_recalled_memory(
            thought, thought.recalled_keys, thought.recalled_values,
            thought.recalled_evidence_ids, stage=runtime.learning_stage,
            copy_keys=thought.recalled_copy_keys, token_ids=replacement_ids,
            memory_version=thought.memory_version,
            representation=thought.memory_representation)
        readout = model.thought_readout(thought)
        assert tuple(readout["copy_evidence_ids"].tolist()) == replacement_ids
        expected = model.thought_readout(restored.thought)
        emitted = restored.say_next()
        assert emitted.token_id == token
        assert restored.thought.recalled_token_ids == replacement_ids
        trace = restored.last_speech_trace[-1]
        assert set(trace) == SPEECH_TRACE_FIELDS
        assert trace["token"] == token
        assert trace["vocab_probability"] == pytest.approx(
            float(expected["vocab_probs"][0, 0, token]))
        assert trace["copy_probability"] == pytest.approx(
            float(expected["copy_probs"][0, 0, token]))
        assert trace["mixed_probability"] == pytest.approx(
            float(expected["mixed_probs"][0, 0, token]))
        assert trace["copy_gate"] == pytest.approx(float(expected["copy_gate"].reshape(-1)[0]))
        assert sum(source["attention"] for source in trace["copy_sources"]) == pytest.approx(
            trace["copy_probability"])
        assert all(source["token"] == token
                   and source["evidence_id"] == restored.thought.recalled_evidence_ids[source["index"]]
                   for source in trace["copy_sources"])

        # A historical DirectML scatter trace can retain all source attention
        # while its recorded copy distribution contains only one duplicate-ID
        # write. Restore must preserve both observations without reconciling
        # either against the new implementation.
        historical = restored.snapshot()
        old_copy = deepcopy(trace)
        old_copy.pop("copy_aggregation")
        assert len(old_copy["copy_sources"]) > 1
        old_copy["copy_probability"] = old_copy["copy_sources"][0]["attention"]
        old_copy["mixed_probability"] = (
            (1.0 - old_copy["copy_gate"]) * old_copy["vocab_probability"]
            + old_copy["copy_gate"] * old_copy["copy_probability"]
        )
        historical["dialogue"]["last_speech_trace"][-1] = old_copy
        historical_path = tmp_path / "historical_duplicate_copy.pt"
        torch.save(historical, historical_path)
        restored.restore(historical_path)
        restored_trace = restored.last_speech_trace[-1]
        assert restored_trace["copy_probability"] == pytest.approx(
            old_copy["copy_probability"])
        assert sum(source["attention"] for source in restored_trace["copy_sources"])
        assert sum(source["attention"] for source in restored_trace["copy_sources"]) > (
            restored_trace["copy_probability"])
        assert restored_trace["copy_sources"] == old_copy["copy_sources"]
        thought = restored.thought
        model.clear_recalled_memory(thought)
        assert thought.recalled_token_ids == ()
        assert model.thought_readout(thought)["copy_evidence_ids"] is None
        restored.reset_thought()
        assert restored._speech_event_id is None and restored.last_speech_trace == []
        with pytest.raises(RuntimeError, match="observe"):
            restored.say_next()
    finally:
        store.close()


def test_legacy_speech_trace_restores_with_unknown_attribution(tmp_path, monkeypatch):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    force_readout(monkeypatch, model, lambda _thought: tokenizer.token_to_id("你"))
    runtime.observe_message("你好", session_id="s1")
    runtime.say_next()
    snapshot = runtime.snapshot()
    snapshot["dialogue"]["last_speech_trace"] = [
        {"token": item["token"], "stop": item["stop"]}
        for item in snapshot["dialogue"]["last_speech_trace"]
    ]
    path = tmp_path / "legacy_trace.pt"
    torch.save(snapshot, path)

    restored = matching_runtime(runtime).restore(path)
    assert len(restored.last_speech_trace) == len(snapshot["dialogue"]["last_speech_trace"])
    assert all(set(item) == SPEECH_TRACE_FIELDS
               and item["vocab_probability"] is None
               and item["copy_probability"] is None
               and item["mixed_probability"] is None
               and item["copy_gate"] is None
               and item["copy_sources"] is None
               for item in restored.last_speech_trace)


def test_cumulative_byte_decode_keeps_spaces_and_incomplete_characters(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    runtime, _tokenizer, model, _ = make_runtime(tmp_path)
    model.eval()
    # These byte-alphabet tokens spell a space followed by UTF-8 for 你.
    tokenizer = Tokenizer(models.BPE(
        {"<pad>": 0, "<unk>": 1, "<s>": 2, "<sep>": 3, "</s>": EOS_ID,
         "Ġ": 5, "ä": 6, "½": 7, "ł": 8}, [], unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    runtime.tokenizer = tokenizer
    runtime.tokenizer_sha256 = hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()
    output_ids = [5, 6, 7, 8]
    targets = iter(output_ids + [EOS_ID])
    force_readout(monkeypatch, model, lambda _thought: next(targets))
    runtime.observe_message("你好", session_id="s1")
    steps = [runtime.say_next() for _ in output_ids]
    assert [item.text for item in steps] == [
        tokenizer.decode(output_ids[:length]) for length in range(1, 5)]
    assert steps[0].text == " " and steps[-1].text == " 你"
    assert "".join(tokenizer.decode([item]) for item in output_ids) != steps[-1].text
    restored = matching_runtime(runtime).restore(runtime.save(tmp_path / "byte_speech.pt"))
    assert restored._last_observed[2] == " 你"
    assert_same_timeline(runtime, restored)
    before_stop = runtime.thought.state.detach().clone()
    ticks = runtime.thought.ticks_done
    stop = runtime.say_next()
    assert stop.stopped and stop.token_id is None and stop.text == " 你"
    assert runtime.thought.ticks_done == ticks
    torch.testing.assert_close(runtime.thought.state, before_stop, rtol=0.0, atol=0.0)
