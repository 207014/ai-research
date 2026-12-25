"""The per-tick evidence chain that belongs to the ThoughtState itself.

`last_progress` is evidence for exactly one tick and is overwritten by the next
one, so a thought that ran out of burst budget used to resume with its decision
history blank. These tests pin the replacement: the chain is written by every
tick of F, it is bounded, what the bound discards is reported rather than
silent, and it survives both ways a thought is carried forward -- a context
refresh and a runtime snapshot.
"""
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from brain3.block_lm import (PROGRESS_LOG_LIMIT, BlockLMConfig, Brain3BlockLM,
                             ThoughtState, progress_sequence)
from brain3.continuous import Brain3Runtime
from brain3.learning_stages import LearningStage

TOKENS = torch.tensor([[3, 7, 9, 11, 4, 4, 12, 20, 5, 13]], dtype=torch.long)


def tiny() -> Brain3BlockLM:
    torch.manual_seed(11)
    return Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=12,
                                       dilations=(1, 2), ticks=2, n_anchors=4))


def runtime(net: Brain3BlockLM, thought: ThoughtState) -> Brain3Runtime:
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    live = Brain3Runtime(net, tokenizer, None, learning_stage=LearningStage.FOUNDATION_PRETRAINING,
                         sensory_trained=False)
    live.checkpoint_sha256 = "a" * 64
    live.thought = thought
    return live


# ---- the chain is written by F itself, not by one caller -----------------

def test_every_tick_of_f_feeds_the_chain_whatever_path_it_came_from():
    net = tiny()
    direct = net.begin_thought(TOKENS)
    for _ in range(4):
        net.thought_tick(direct)
    assert len(direct.progress_log) == 4 == direct.ticks_done
    assert list(progress_sequence(direct)) == [
        float(item.detach().mean()) for item in direct.progress_log]
    # The same four ticks through the public reasoning path, not a loop.
    batched = net.reasoning_logits(TOKENS, anchors=[2, 5, 8], ticks=4)
    assert batched["anchors"] == [2, 5, 8]


def test_recording_a_tick_costs_no_host_synchronisation_in_training():
    """A detached device-side scalar, so the graph is neither kept nor read."""
    net = tiny()
    live = net.begin_thought(TOKENS)
    net.thought_tick(live)
    (entry,) = live.progress_log
    assert entry.ndim == 0 and not entry.requires_grad and entry.grad_fn is None
    assert entry.device == live.state.device


def test_the_chain_belongs_to_the_thought_not_to_the_call_that_ticked():
    net = tiny()
    thought = net.begin_thought(TOKENS)
    for _ in range(3):
        net.thought_tick(thought)
    held = thought.progress_log
    net.cognitive_step(thought)
    assert thought.progress_log[:3] == held
    assert len(thought.progress_log) == 4


# ---- the bound, and the fact that it is a bound -------------------------

def test_the_chain_is_capped_and_counts_what_it_dropped():
    net = tiny()
    thought = net.begin_thought(TOKENS)
    for _ in range(PROGRESS_LOG_LIMIT + 7):
        net.thought_tick(thought)
    assert len(thought.progress_log) == PROGRESS_LOG_LIMIT
    assert thought.progress_dropped == 7
    # Exactly one host read for the whole window, whatever its length.
    assert len(progress_sequence(thought)) == PROGRESS_LOG_LIMIT
    assert progress_sequence(thought)[-1] == float(thought.last_progress.mean())


def test_an_untouched_thought_reports_no_evidence_and_drops_nothing():
    net = tiny()
    thought = net.begin_thought(TOKENS)
    assert thought.progress_log == () and thought.progress_dropped == 0
    assert progress_sequence(thought) == ()


# ---- carrying the chain forward ------------------------------------------

def test_a_snapshot_round_trip_keeps_the_evidence_chain(tmp_path):
    net = tiny()
    live = net.begin_thought(TOKENS)
    for _ in range(5):
        net.thought_tick(live)
    for _ in range(PROGRESS_LOG_LIMIT):        # overflow the window on purpose
        net.thought_tick(live)
    assert live.progress_dropped > 0

    runtime(net, live).save(tmp_path / "runtime.pt")
    restored = runtime(tiny(), None).restore(tmp_path / "runtime.pt")
    assert restored.thought.progress_dropped == live.progress_dropped
    assert torch.equal(torch.stack(restored.thought.progress_log),
                       torch.stack(live.progress_log))
    assert progress_sequence(restored.thought) == progress_sequence(live)
    assert restored.thought.ticks_done == live.ticks_done
    assert torch.equal(restored.thought.history_mean, live.history_mean)
    assert torch.equal(restored.thought.last_progress, live.last_progress)


def test_a_restored_thought_keeps_accumulating_one_chain(tmp_path):
    net = tiny()
    live = net.begin_thought(TOKENS)
    for _ in range(3):
        net.thought_tick(live)
    before = progress_sequence(live)
    runtime(net, live).save(tmp_path / "runtime.pt")

    restored = runtime(tiny(), None).restore(tmp_path / "runtime.pt")
    net.thought_tick(restored.thought)
    assert restored.thought.ticks_done == 4
    assert progress_sequence(restored.thought)[:3] == before
    assert len(progress_sequence(restored.thought)) == 4


def test_a_snapshot_without_the_chain_restores_an_honest_empty_one(tmp_path):
    """Older snapshots stay readable, and invent no evidence they never had."""
    net = tiny()
    live = net.begin_thought(TOKENS)
    for _ in range(3):
        net.thought_tick(live)
    old = runtime(net, live).snapshot()
    del old["thought"]["progress_log"], old["thought"]["progress_dropped"]
    torch.save(old, tmp_path / "legacy.pt")

    restored = runtime(tiny(), None).restore(tmp_path / "legacy.pt")
    assert restored.thought.progress_log == ()
    assert restored.thought.progress_dropped == 0
    assert restored.thought.ticks_done == 3
    assert torch.equal(restored.thought.history_mean, live.history_mean)


def test_a_snapshot_needs_a_live_thought():
    with pytest.raises(RuntimeError, match="no live ThoughtState"):
        runtime(tiny(), None).snapshot()
