"""The block packer is where a shortcut could hide, so it is tested adversarially.

The design rule this file exists to defend: **every item gets its own batch row**,
so no item can see another item's text at all.  The first version packed items
along the sequence axis and a test measured the damage -- tampering a
neighbouring item's answer token moved this item's logits by 63% of the effect it
had on its own owner.  The intra-item `allowed_memory` mask that was supposed to
prevent this was never passed anywhere (`reasoning_logits` has no such argument),
and even if it had been, it could only have blocked retrieval: the encoder is a
causal conv with a 4296-wide receptive field, so the leak was never only about
retrieval.

So the tests below assert *exact* independence, which is now true and was not
true before, and they pin the shared anchor index, which is what makes batching
possible at all.
"""
import math

import pytest
import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.binding_train import (
    FILLER_SENTENCE, BindingBlock, binding_loss, build_block,
)
from brain3.contrastive_binding import BLANK, BindingItem, build_inventory

PAD_ID = 1


class CharTokenizer:
    """One token per Chinese character, offset so ids stay inside a tiny vocab."""

    def __init__(self, offset: int = 5) -> None:
        self.offset = offset

    def encode(self, text: str):
        return [self.offset + (ord(char) % 50) for char in text]

    def head(self, text: str):
        return self.encode(text)[0] if text else []


def tiny() -> Brain3BlockLM:
    torch.manual_seed(29)
    model = Brain3BlockLM(
        BlockLMConfig(vocab_size=64, dim=8, conv_channels=12, dilations=(1, 2),
                      ticks=2, n_anchors=4)
    )
    model.eval()
    return model


@pytest.fixture(scope="module")
def inventory():
    return build_inventory()


@pytest.fixture(scope="module")
def tokenizer():
    return CharTokenizer()


def block_for(inventory, tokenizer, **kwargs) -> BindingBlock:
    return build_block(inventory, tokenizer.encode, pad_id=PAD_ID, **kwargs)


def logits_at(model, block: BindingBlock) -> torch.Tensor:
    out = model.reasoning_logits(block.tokens, anchors=[block.anchor], ticks=1)
    return out["logits"][:, 0, :].detach().clone()


# ---- the block is well formed ---------------------------------------------

def test_every_item_becomes_its_own_row(inventory, tokenizer):
    block = block_for(inventory, tokenizer)
    assert len(block) == len(inventory)
    assert set(block.item_ids) == {item.item_id for item in inventory}


def test_the_anchor_index_is_inside_every_row(inventory, tokenizer):
    """`reasoning_logits` takes one anchor list for all rows, so it must hold."""
    block = block_for(inventory, tokenizer)
    assert 0 <= block.anchor < block.tokens.shape[1]
    assert len(set(block.item_ids)) == len(block)


def test_each_row_carries_its_own_answer_head(inventory, tokenizer):
    """The answer sits one past the anchor, which is what the anchor predicts."""
    block = block_for(inventory, tokenizer)
    by_id = {item.item_id: item for item in inventory}
    for row, item_id in enumerate(block.item_ids):
        item = by_id[item_id]
        assert block.tokens[row, block.anchor + 1].item() == tokenizer.head(item.answer), item_id


def test_rows_share_one_width(inventory, tokenizer):
    block = block_for(inventory, tokenizer)
    assert block.tokens.shape[0] == len(block)
    assert block.tokens.shape[1] > block.anchor


def test_max_rows_bounds_the_batch(inventory, tokenizer):
    """A subset, deliberately not the first N: rows move every step."""
    block = build_block(inventory, tokenizer.encode, pad_id=PAD_ID, max_rows=10)
    assert len(block) == 10
    assert set(block.item_ids) <= {item.item_id for item in inventory}


def test_an_empty_inventory_is_refused(tokenizer):
    with pytest.raises(ValueError, match="no items"):
        build_block([], tokenizer.encode, pad_id=PAD_ID)


def test_every_candidate_head_is_inside_the_model_vocabulary(inventory, tokenizer):
    block = block_for(inventory, tokenizer)
    for ids in block.candidate_ids:
        assert all(0 <= i < 64 for i in ids), ids


def test_candidate_lists_that_share_a_head_are_refused():
    item = BindingItem(item_id="x0", family="state_update",
                       context=f"甲有2个苹果。甲现在有{BLANK}个苹果。",
                       answer="2", candidates=("2", "12"))

    class Colliding:
        def encode(self, text):
            return [7] if text in ("2", "12") else [1 + len(text)]

    with pytest.raises(ValueError, match="share a first token"):
        build_block([item], Colliding().encode, pad_id=PAD_ID)


# ---- the property the redesign exists for ---------------------------------

def test_one_row_cannot_influence_another(inventory, tokenizer):
    """Exact, and now genuinely true: the encoder never mixes batch rows.

    On the sequence-packed version this failed at 63% of the owner's effect, and
    no mask could have fixed it, because the conv and not the retrieval was the
    channel.
    """
    model = tiny()
    block = build_block(inventory[:6], tokenizer.encode, pad_id=PAD_ID)
    baseline = logits_at(model, block)

    for victim in range(len(block)):
        tampered = block.tokens.clone()
        tampered[victim, block.anchor] = (tampered[victim, block.anchor].item() + 5) % 60
        altered = logits_at(
            model, BindingBlock(**{**block.__dict__, "tokens": tampered})
        )
        # The owner of that position must notice ...
        assert not torch.equal(baseline[victim], altered[victim]), victim
        # ... and nobody else may.
        for row in range(len(block)):
            if row != victim:
                assert torch.equal(baseline[row], altered[row]), (victim, row)


def test_the_padding_comes_only_from_the_constant_filler(inventory, tokenizer):
    """Filler derived from the item would become the feature the model learns.

    Rows need different amounts of padding to share one anchor, so the padded
    runs are not identical between rows and must not be: the property is that
    each row's padding is exactly the constant sentence, cycled to that row's
    needed length, and that it never contains anything item-specific.
    """
    from brain3.binding_train import _filler_run

    block = block_for(inventory, tokenizer)
    by_id = {item.item_id: item for item in inventory}
    filler_ids = tokenizer.encode(FILLER_SENTENCE)
    assert filler_ids
    for row, item_id in enumerate(block.item_ids[:6]):
        body = tokenizer.encode(by_id[item_id].prefix)
        padding = len(block.tokens[row, :block.anchor + 1]) - len(body)
        expected = _filler_run(tokenizer.encode, padding) + body
        assert block.tokens[row, : block.anchor + 1].tolist() == expected, item_id
        assert padding >= 0, item_id


# ---- the loss ------------------------------------------------------------

def test_the_loss_is_bounded_by_log_k(inventory, tokenizer):
    """The check that caught the first version softmaxing the whole vocabulary."""
    model = tiny()
    block = block_for(inventory, tokenizer)
    loss, stats = binding_loss(model, block, ticks=1)
    max_k = max(len(ids) for ids in block.candidate_ids)
    assert loss.item() <= math.log(max_k) + 1e-4, (loss.item(), max_k)
    assert loss.item() > 0.0
    assert stats["items"] == len(block)
    assert 0.0 <= stats["binding_accuracy"] <= 1.0


def test_zero_ticks_is_refused(inventory, tokenizer):
    model = tiny()
    block = block_for(inventory, tokenizer)
    with pytest.raises(ValueError, match="ticks must be positive"):
        binding_loss(model, block, ticks=0)


def test_the_loss_backpropagates_into_the_encoder_the_retrieval_and_the_head(inventory, tokenizer):
    """A training loss that reaches no parameter is not a training loss."""
    torch.manual_seed(5)
    model = Brain3BlockLM(
        BlockLMConfig(vocab_size=64, dim=8, conv_channels=12, dilations=(1, 2),
                      ticks=2, n_anchors=4)
    )
    block = build_block(inventory[:8], tokenizer.encode, pad_id=PAD_ID)
    loss, _ = binding_loss(model, block, ticks=1)
    loss.backward()
    # `backward` fills `.grad`; it does not move `.weight`.  Checking the weights
    # would have been checking that no optimiser ran, which is a statement about
    # the test rather than about the loss.
    for name, parameter in (
        ("lm_head", model.lm_head.weight),
        ("liquid.drive", model.liquid.drive.weight),
        ("context_memory.key", model.context_memory.key.weight),
        ("encoder.proj", model.encoder.proj.weight),
    ):
        grad = parameter.grad
        assert grad is not None, name
        assert float(grad.abs().sum()) > 0.0, name


def test_the_query_projection_only_learns_from_the_second_tick(inventory, tokenizer):
    """A property of `reasoning_logits`, pinned because it changes what to train.

    The reasoning path seeds its first query from the *token address*
    (`context_memory.key` on the anchor's embedding), so the `query` projection
    is not in the graph at one tick; it enters through `next_query` at the end of
    the first `cognitive_step` and is read by the second.  Measured here rather
    than assumed: gradient is absent at 1 tick and present at 2.
    """
    grads = {}
    for ticks in (1, 2):
        torch.manual_seed(5)
        model = Brain3BlockLM(
            BlockLMConfig(vocab_size=64, dim=8, conv_channels=12, dilations=(1, 2),
                          ticks=2, n_anchors=4)
        )
        block = build_block(inventory[:8], tokenizer.encode, pad_id=PAD_ID)
        loss, _ = binding_loss(model, block, ticks=ticks)
        loss.backward()
        grad = model.query.weight.grad
        grads[ticks] = None if grad is None else float(grad.abs().sum())
    assert grads[1] is None, grads
    assert grads[2] is not None and grads[2] > 0.0, grads


def test_telemetry_describes_the_block_it_ran_on(inventory, tokenizer):
    model = tiny()
    block = build_block(inventory[:9], tokenizer.encode, pad_id=PAD_ID)
    _, stats = binding_loss(model, block, ticks=2)
    assert stats["ticks"] == 2
    assert stats["binding_rows"] == 9
    assert stats["binding_block_tokens"] == int(block.tokens.numel())


# ---- row identity must carry no information about the item ----------------

def test_rows_are_reshuffled_every_step(inventory, tokenizer):
    """The defect this pins cost a whole falsification run.

    With rows in inventory order, row 17 was always the same item and the model
    memorised "row 17 answers Y": `binding_accuracy` reached a flat 1.0000 with
    margin +5.07 and loss 0.023, from a 0.2785 zero-point on the same items.
    Seventy-nine items in a fixed row order is a lookup table.
    """
    first = build_block(inventory, tokenizer.encode, pad_id=PAD_ID, step_index=0)
    second = build_block(inventory, tokenizer.encode, pad_id=PAD_ID, step_index=1)
    assert first.item_ids != second.item_ids


def test_every_item_visits_many_different_rows_across_steps(inventory, tokenizer):
    """The property that actually prevents memorisation, stated correctly.

    "Never the same row twice in a row" is stronger than a stride walk can give
    and stronger than needed.  What matters is that row number carries no
    information about the item, which means each item has to move around: an item
    pinned to one row is a lookup key.  So the check is that every item occupies
    several distinct rows over a handful of steps.
    """
    placements: dict[str, set[int]] = {}
    for step in range(12):
        block = build_block(inventory, tokenizer.encode, pad_id=PAD_ID, step_index=step)
        for row, item_id in enumerate(block.item_ids):
            placements.setdefault(item_id, set()).add(row)
    pinned = {item_id: rows for item_id, rows in placements.items() if len(rows) < 3}
    assert not pinned, sorted(pinned)[:8]


def test_every_step_is_a_permutation_of_the_whole_inventory(inventory, tokenizer):
    expected = sorted(item.item_id for item in inventory)
    for step in range(8):
        block = build_block(inventory, tokenizer.encode, pad_id=PAD_ID, step_index=step)
        assert sorted(block.item_ids) == expected, step


def test_the_reshuffle_is_reproducible_from_the_step_index(inventory, tokenizer):
    """A run has to replay exactly, so this cannot be a random permutation."""
    first = build_block(inventory, tokenizer.encode, pad_id=PAD_ID, step_index=11)
    again = build_block(inventory, tokenizer.encode, pad_id=PAD_ID, step_index=11)
    assert first.item_ids == again.item_ids


def test_reshuffling_does_not_break_the_shared_anchor(inventory, tokenizer):
    """Rows move; the answer index must not."""
    widths = {
        build_block(inventory, tokenizer.encode, pad_id=PAD_ID, step_index=step).anchor
        for step in range(8)
    }
    assert len(widths) == 1, widths


def test_a_truncated_block_is_still_a_subset_after_reshuffling(inventory, tokenizer):
    block = build_block(inventory, tokenizer.encode, pad_id=PAD_ID,
                        max_rows=10, step_index=3)
    assert len(block) == 10
    assert set(block.item_ids) <= {item.item_id for item in inventory}


# ---- the anchor must predict the blank, not the token after it ------------

def test_the_anchor_is_the_last_prefix_token_not_the_answer(inventory, tokenizer):
    """The bug that made this a copy task.

    `encode_causal_positions` returns features AT a position, and a causal LM's
    logits at position p predict token p+1.  Putting the anchor on the answer
    token itself let the answer into the anchor's own input and turned the whole
    objective into "repeat what you just read", which reaches a flat 1.0000 with
    margin +7 in a couple of hundred steps.
    """
    block = block_for(inventory, tokenizer)
    by_id = {item.item_id: item for item in inventory}
    for row, item_id in enumerate(block.item_ids):
        answer = by_id[item_id].answer
        head = tokenizer.head(answer)
        assert block.tokens[row, block.anchor + 1].item() == head, item_id
        assert block.tokens[row, block.anchor].item() != head, item_id


def test_changing_the_answer_does_not_move_the_anchor_logits(inventory, tokenizer):
    """Direct proof that the anchor cannot see the answer it is asked to predict."""
    model = tiny()
    block = build_block(inventory[:6], tokenizer.encode, pad_id=PAD_ID)
    baseline = logits_at(model, block)
    tampered = block.tokens.clone()
    for row in range(len(block)):
        tampered[row, block.anchor + 1] = (tampered[row, block.anchor + 1].item() + 7) % 60
    altered = logits_at(
        model, BindingBlock(**{**block.__dict__, "tokens": tampered})
    )
    for row in range(len(block)):
        assert torch.equal(baseline[row], altered[row]), row


def test_the_anchor_is_the_same_index_for_every_row(inventory, tokenizer):
    """Shared anchor is what lets one call score every row."""
    block = block_for(inventory, tokenizer)
    assert 0 <= block.anchor < block.tokens.shape[1]
    assert block.anchor >= 1
