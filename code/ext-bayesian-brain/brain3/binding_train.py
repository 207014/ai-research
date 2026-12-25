"""Train on contrastive binding items: the loss is the ruler's own question.

`brain3/contrastive_binding.py` decides *what* is asked.  This module decides how
an item becomes gradient, and the two are deliberately the same shape: the
objective is a k-way cross-entropy over an item's candidate heads, which is
exactly the quantity `brain3/foundation_competency.py` reports as accuracy.  A
gate that measures something training is not optimising is a gate watching a
different number drift, and this project has already spent a night finding that
out the hard way.

Why the reasoning path and not the dense one
--------------------------------------------

A dense next-token loss at the blank would let the model answer from the local
n-gram context, which is precisely the shortcut the inventory is built to deny
it.  Running the anchor through `reasoning_logits` puts the decision through
retrieval and the recurrent F, so the only way to lower this loss is to bind the
evidence.  Measured peak is 1-2 ticks, so the tick count here is small and fixed;
this is not where the deep ladder's budget belongs.

Why every item gets its own batch row
-------------------------------------

The first version packed all items into one long sequence.  That is wrong, and a
test found how wrong rather than how much: tampering a neighbouring item's answer
token moved this item's logits by **63% of the effect it had on its owner**.

The intra-item `allowed_memory` mask was never any help, for two independent
reasons.  `reasoning_logits` does not accept an `allowed_memory` argument at all,
so the mask that had been built was simply not reaching the model.  And even if
it did, it would only have blocked *retrieval* across items -- the encoder is a
causal convolution with a 4296-wide receptive field, so a later anchor still sees
an earlier item's token through the conv, and no separator width removes that.

So items go on the **batch** axis instead: row *i* is one item and nothing else.
The encoder never mixes rows, and the causal bank `reasoning_logits` already
builds is per row, and therefore already the correct intra-item mask.

**Rows must still be reshuffled every step, and this was learned the expensive
way.**  Removing content leakage between rows does not remove *position*
leakage.  With rows taken in inventory order, row 17 is always the same item, and
the model can memorise "row 17 answers Y" -- which it did, in about two hundred
steps: `binding_accuracy` went to a flat 1.0000 with margin +5.07 and loss 0.023,
from a 0.2785 zero-point on the very same items.  Seventy-nine items and a fixed
row order is a lookup table, not a comprehension task.

So `step_index` permutes which item lands in which row.  The permutation is a
stride walk rather than a random shuffle, so a run replays exactly, and it differs
between steps, so row identity carries no information at all.

Making the anchors line up
--------------------------

`reasoning_logits` takes one anchor list shared by every row, so all items in a
block must place their answer at the same index.  Rather than pad (left padding
puts a run of constant tokens in front of the text, and right padding desynchronises
the anchors), each prefix is extended to a common length with the **same** filler
sentence repeated, so the filler tokenises identically for every item and the
anchor lands on one index.  The filler is constant text, which is exactly why it
carries no information about any item.

What this module does *not* do: it does not score, evaluate, or report.  Scoring
lives in the §7.0 battery, which stays a separate program.  Training on an
instrument and measuring with it in the same process is how a gate starts
grading itself.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import torch

from brain3.contrastive_binding import BindingItem

#: Prepended to every context until all prefixes share one token length.  It has
#: to be constant text: anything item-specific here would become the feature the
#: model learns instead of the evidence.
FILLER_SENTENCE = "以下记录供核对使用。"

#: Characters after which a suffix is truncated.  Long filler in the suffix
#: position would only add positions the anchor can never see.
MAX_SUFFIX_CHARS = 8


@dataclass(frozen=True)
class BindingBlock:
    """One step's items as parallel batch rows with a shared answer position."""

    tokens: torch.Tensor            # [B, T] int64
    anchor: int                    # answer position, identical for every row
    candidate_ids: tuple[tuple[int, ...], ...]  # per row, in candidate order
    gold_index: tuple[int, ...]
    item_ids: tuple[str, ...]
    families: tuple[str, ...]
    prefix_chars: int

    def __len__(self) -> int:
        return self.tokens.shape[0]


def _candidate_ids(item: BindingItem, encode) -> tuple[int, ...]:
    """First token of each candidate, in candidate order.

    Only the head is ever compared, so only the head has to exist -- the same
    restriction the §7.0 battery settled on after measuring that the real 128k
    vocabulary keeps just 15.9% of natural Chinese candidates whole.
    """
    ids = []
    for candidate in item.candidates:
        head = encode(candidate)
        if not head:
            raise ValueError(f"{item.item_id}: candidate {candidate!r} has no tokens")
        ids.append(head[0])
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"{item.item_id}: candidates share a first token, so the head cannot "
            "discriminate; drop it via contrastive_binding validation"
        )
    return tuple(ids)


def _filler_run(encode, needed: int) -> list[int]:
    """`needed` tokens drawn from the constant filler sentence, cycled.

    Token-level rather than character-level, because characters are not tokens:
    padding to a character count produced prefixes of differing *token* lengths,
    which desynchronised the shared anchor and silently scored the wrong
    position.  The run is constant text, which is the whole reason it is safe.
    """
    unit = encode(FILLER_SENTENCE)
    if not unit:
        raise ValueError("the filler sentence must tokenise to something")
    return [unit[index % len(unit)] for index in range(needed)]


def _permuted(items: Sequence[BindingItem], step_index: int,
              max_rows: int | None) -> list[BindingItem]:
    """Which items land in which rows, reshuffled every step.

    A stride walk from a step-dependent offset, not a random permutation: it has
    to be reproducible from the step index alone so a run can be replayed, and it
    has to differ between steps so a row carries no information about its item.
    Both matter here -- the first version kept inventory order and the model
    memorised 79 answers by row number.
    """
    total = len(items)
    if total == 0:
        return []
    # Start and stride come from a hash of the step index, not from arithmetic on
    # it.  Both earlier attempts used arithmetic, and both failed the same way:
    # with `stride` and `start` linear in the step index, one row absorbs the
    # whole variation and some item sits in it forever.  With `stride = start+1`
    # the LAST item was pinned to the LAST row for all forty steps measured;
    # with two different multipliers, `3 + 2r == 0 (mod 79)` pinned one item to
    # row 38 at every step.  A hash has no such structure by construction, and it
    # stays reproducible from the step index alone, which a random permutation
    # would not.
    seed = int(hashlib.sha256(str(int(step_index)).encode()).hexdigest()[:16], 16)
    start = seed % total
    stride = 1 + (seed // total) % max(1, total - 1) if total > 1 else 1
    stride = stride % total or 1
    while _gcd(stride, total) != 1:
        stride = stride % total + 1
    order = [(start + index * stride) % total for index in range(total)]
    picked = order[: max_rows] if max_rows else order
    return [items[index] for index in picked]


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def build_block(
    items: Sequence[BindingItem],
    encode,
    *,
    pad_id: int,
    max_rows: int | None = None,
    step_index: int = 0,
) -> BindingBlock:
    """Lay items out as parallel rows with one shared answer position.

    `max_rows` bounds the batch for memory; rows are taken in inventory order so
    a truncated block is a prefix of the same sequence every run, not a random
    subset that would make two runs incomparable.
    """
    if not items:
        raise ValueError("no items to pack")
    chosen = _permuted(items, step_index, max_rows)

    bodies = [encode(item.prefix) for item in chosen]
    for item, body in zip(chosen, bodies):
        if not body:
            raise ValueError(f"{item.item_id}: the prefix encoded to nothing")
    longest = max(len(body) for body in bodies)
    suffix_width = max(
        len(encode(item.suffix[:MAX_SUFFIX_CHARS])) for item in chosen
    )
    total = longest + 1 + suffix_width

    rows: list[list[int]] = []
    candidate_ids: list[tuple[int, ...]] = []
    gold_index: list[int] = []
    item_ids: list[str] = []
    families: list[str] = []
    for item, body in zip(chosen, bodies):
        ids = _candidate_ids(item, encode)
        head = _filler_run(encode, longest - len(body)) + body
        if len(head) != longest:
            raise RuntimeError(
                f"{item.item_id}: padded prefix is {len(head)} tokens, expected {longest}"
            )
        suffix = encode(item.suffix[:MAX_SUFFIX_CHARS])
        rows.append(head + [ids[item.answer_position]] + suffix
                    + [pad_id] * (total - longest - 1 - len(suffix)))
        candidate_ids.append(ids)
        gold_index.append(item.answer_position)
        item_ids.append(item.item_id)
        families.append(item.family)

    # The anchor is the LAST PREFIX TOKEN, not the blank.
    #
    # `encode_causal_positions` returns the features AT a position, and a causal
    # LM's logits at position p predict token p+1.  So the row is laid out as
    # [filler + prefix][answer][suffix][pad], the answer sits at index
    # `longest`, and the anchor has to be `longest - 1` for its logits to predict
    # the answer at all.
    #
    # The first version set `anchor = longest`, which put the anchor ON the
    # answer token.  The causal conv then sees the answer inside the anchor's own
    # input, and the task silently became "repeat the token you just read" --
    # perfectly learnable, and it reached a flat accuracy of 1.0000 with margin
    # +7 within a couple of hundred steps.  Reshuffling rows did nothing, because
    # the leak was never the rows.  The row-identity fix it looked like was real
    # and worth keeping; it just was not the cause.
    return BindingBlock(
        tokens=torch.tensor(rows, dtype=torch.long),
        anchor=longest - 1,
        candidate_ids=tuple(candidate_ids),
        gold_index=tuple(gold_index),
        item_ids=tuple(item_ids),
        families=tuple(families),
        prefix_chars=longest,
    )


def binding_loss(
    model,
    block: BindingBlock,
    *,
    ticks: int,
    retrieval_mode: str = "full",
) -> tuple[torch.Tensor, dict]:
    """k-way cross-entropy over each item's candidate heads, plus telemetry.

    The softmax runs over **this item's candidates**, not the 128k vocabulary.
    The first version took `log_softmax` of the full logits row and then selected
    the candidates, which is a different loss -- one bounded by the vocabulary
    rather than by log(k) -- and it can be driven down by making every *other*
    token unlikely, which is not discrimination at all.  A test that checked the
    loss against log(k) is what caught it.
    """
    if int(ticks) <= 0:
        raise ValueError("ticks must be positive")
    device = block.tokens.device
    output = model.reasoning_logits(
        block.tokens, anchors=[block.anchor], ticks=int(ticks),
        retrieval_mode=retrieval_mode, collect_depths=False,
    )
    logits = output["logits"][:, 0, :]            # [rows, vocab]
    losses = []
    correct = 0
    margins: list[float] = []
    for row, ids in enumerate(block.candidate_ids):
        index = torch.tensor(ids, device=device)
        row_log_probs = torch.log_softmax(logits[row].index_select(0, index), dim=-1)
        target = int(block.gold_index[row])
        losses.append(-row_log_probs[target])
        correct += int(int(row_log_probs.argmax().item()) == target)
        rival = max(
            float(row_log_probs[position].item())
            for position in range(len(ids)) if position != target
        )
        margins.append(float(row_log_probs[target].item()) - rival)
    loss = torch.stack(losses).mean()
    return loss, {
        "items": len(block),
        "ticks": int(ticks),
        "binding_accuracy": correct / max(1, len(block)),
        "binding_margin": sum(margins) / max(1, len(margins)),
        "binding_rows": len(block),
        "binding_block_tokens": int(block.tokens.numel()),
    }


__all__ = ["FILLER_SENTENCE", "MAX_SUFFIX_CHARS", "BindingBlock", "binding_loss", "build_block"]
