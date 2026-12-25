"""Does the unbounded supply really remove the thing that made 79 items work?

The measurement that created this module: trained items 1.0000, unseen items
0.1538 against a 0.2628 chance floor.  A finite set is learnable by heart.  These
tests are about the *supply*, not about the model, and they are the ones that
would fail if someone quietly narrowed the pools back down.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.binding_supply import SEEN_CAPACITY, BindingSupply, draw_supply  # noqa: E402
from brain3.contrastive_binding import (  # noqa: E402
    FAMILIES, answer_position_balance, build_inventory, shortcut_report,
)


def _make_encode() -> Callable[[str], list[int]]:
    """A stand-in with the 128k vocabulary's two properties that matter here.

    * every run of one to three digits is a **single** token -- so "5", "50" and
      "47" have three different first tokens, and numeric candidates can never
      collide.  A character-at-a-time stand-in gets this wrong and reports a
      collision between "5" and "50", which would make the supply look broken
      when it is not;
    * a name splits at its surname, so distinct surnames differ on the first
      token.

    A real 128k tokenizer file would make the test depend on that artefact; a
    character tokenizer would make it pass or fail for the wrong reason.  This
    reproduces only the two properties `binding_train._candidate_ids` relies on.
    """
    table: dict[str, int] = {}
    counter = [0x40000]

    def encode(text: str) -> list[int]:
        ids: list[int] = []
        index = 0
        while index < len(text):
            char = text[index]
            if char.isascii() and char.isdigit():
                run = text[index:index + 3]
                index += len(run)
            else:
                run = char
                index += 1
            if run not in table:
                counter[0] += 1
                table[run] = counter[0]
            ids.append(table[run])
        return ids or [table.setdefault("\x00", 0)]

    return encode


def test_a_drawn_batch_passes_every_build_time_contract():
    items = draw_supply(79, seed=7, encode=_make_encode())
    report = shortcut_report(items)
    assert report["contract_holds"], report["overall"]
    assert report["gold_never_locally_favoured"], report["overall"]
    assert answer_position_balance(items)["uniform_within_one_item"]


def test_the_answer_slot_is_balanced_every_single_batch_not_only_on_average():
    """One skewed batch is enough to teach "always answer here".

    Balancing over a whole course would average the skew away while still
    training the shortcut for hundreds of consecutive steps, so the balance has
    to hold inside each batch.
    """
    supply = BindingSupply(seed=11, encode=_make_encode())
    for step in range(40):
        items = supply.draw(79)
        assert answer_position_balance(items)["uniform_within_one_item"], step


def test_the_family_mix_matches_the_frozen_inventory_so_the_objective_does_not_move():
    supply = BindingSupply(seed=3, encode=_make_encode())
    drawn = supply.draw(790)
    frozen = build_inventory()
    frozen_counts = {family: sum(i.family == family for i in frozen)
                     for family in FAMILIES}
    for family in FAMILIES:
        got = sum(i.family == family for i in drawn) / len(drawn)
        want = frozen_counts[family] / len(frozen)
        assert abs(got - want) < 0.02, (family, got, want)


def test_nothing_repeats_inside_the_window_across_many_batches():
    """The whole point.  A repeat is a chance to memorise instead of to learn."""
    supply = BindingSupply(seed=5, encode=_make_encode())
    seen: set[str] = set()
    for _ in range(12):
        for item in supply.draw(79):
            assert item.context not in seen, item.context
            seen.add(item.context)
    assert len(seen) == 12 * 79


def test_the_repeat_rate_of_emitted_items_is_reported_not_asserted():
    supply = BindingSupply(seed=5, encode=_make_encode())
    for _ in range(12):
        supply.draw(79)
    report = supply.report_dict()
    assert "repeat_rate_of_emitted" in report
    assert report["emitted"] == 12 * 79
    assert report["repeat_rate_of_emitted"] >= 0.0


def test_the_stream_is_a_pure_function_of_the_seed():
    """The run's evidence is the item stream, so the stream must be replayable."""
    first = [i.context for i in draw_supply(79, seed=1234, encode=_make_encode())]
    second = [i.context for i in draw_supply(79, seed=1234, encode=_make_encode())]
    assert first == second
    other = [i.context for i in draw_supply(79, seed=1235, encode=_make_encode())]
    assert first != other


def test_the_pools_are_large_enough_that_a_course_cannot_exhaust_them():
    """A course draws ~200k binding items; distinct contexts must far exceed it.

    Checked by sampling rather than by counting the cross product, because the
    filters reject some draws and the cross product would overstate what is
    reachable.
    """
    supply = BindingSupply(seed=9, encode=_make_encode())
    distinct: set[str] = set()
    for _ in range(40):
        distinct.update(item.context for item in supply.draw(79))
    # 40 batches is a sample; the seen window is what actually bounds repeats.
    assert len(distinct) == 40 * 79
    assert SEEN_CAPACITY > 200_000
    assert supply.report_dict()["rejected_repeat"] == 0


def test_state_update_still_states_the_stale_number_twice_and_never_the_answer():
    """The contract that made this family a composition rather than a lookup.

    If the answer string ever appeared in the context, a frequency model would
    have a real signal to find and the family would degrade into a lookup.
    """
    from brain3.binding_supply import _draw_state_update
    import random

    for seed in range(300):
        item = _draw_state_update(random.Random(seed), "t")
        assert item is not None
        counts = item.local_counts()
        assert counts[item.answer] == 0, item.context
        # The stale base is stated twice, so local evidence points at it.
        stale = [c for c in item.candidates if c != item.answer][0]
        assert counts[stale] >= 2, item.context


def test_a_head_collision_is_skipped_rather_than_emitted():
    """The packer raises on colliding heads; the supply must filter first.

    The encoder collapses every **two-character** candidate to one token, which
    is what an inconsistent digit tokenizer would do -- "47" and "63" would
    share a head.  Half the numeric draws are then unusable while single-digit
    draws still pass, so this is the case worth testing: the rejection path
    fires and the supply carries on.  An encoder that collapses *everything*
    would only prove that it eventually fails loudly.
    """
    base = _make_encode()

    def encode(text: str) -> list[int]:
        return [7] if len(text) == 2 else base(text)

    supply = BindingSupply(seed=2, encode=encode, attempts_per_item=4000)
    items = supply.draw(36)
    assert len(items) == 36
    report = supply.report_dict()
    assert report["rejected_head_collision"] > 0
    assert report["emitted"] == 36


def test_an_unusable_item_pool_fails_loudly_instead_of_emitting_a_broken_batch():
    """Every candidate collapsed to one token means no item can ever be packed.

    `binding_train._candidate_ids` would raise thousands of times an hour on such
    a batch, so refusing loudly here is the whole point of filtering at draw
    time rather than at pack time.
    """
    supply = BindingSupply(seed=2, encode=lambda text: [0], attempts_per_item=50)
    try:
        supply.draw(12)
    except RuntimeError as error:
        assert "could not fill one item" in str(error)
        return
    raise AssertionError("an unfilterable pool should refuse rather than emit")


def test_an_empty_row_count_is_refused_rather_than_silently_returning_nothing():
    supply = BindingSupply(seed=1, encode=_make_encode())
    try:
        supply.draw(0)
    except ValueError:
        return
    raise AssertionError("draw(0) should be refused")


def test_this_module_imports_no_corpus_reader_so_the_claim_is_a_fact():
    """The docstring claims it is not the memory bridge.

    Checking the prose for a path would only prove the prose changed, so this
    reads the import graph instead: if a corpus or memory reader ever gets wired
    in here, the module stops being the half that can be measured without
    memory, and that has to be a deliberate act.
    """
    import ast

    tree = ast.parse((ROOT / "brain3" / "binding_supply.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    allowed = {
        "__future__", "hashlib", "random", "collections", "dataclasses",
        "typing", "brain3",
    }
    assert imported <= allowed, imported - allowed
    assert "torch" not in imported
