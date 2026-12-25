"""The gate that would have caught the 78-item resample.

That set shipped with `always_first` at 1.0000 -- every gold in slot A -- and its
0.1538 was printed next to a 0.2628 chance floor and read as "worse than chance".
On a paper where every answer is A, a model that never picks A scores zero
whatever it knows, so the number measured the set, not the model.

The root cause was not a missing rotation.  It was a hand-written second copy of
the three generators, kept in step by hand, and it drifted.  These tests cover
both halves of that fix: the resample now comes from the real supply, and a set
this tool reports is refused unless it can measure what it claims to.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from binding_holdout import (  # noqa: E402
    RESAMPLE_SEED, held_out_inventory, require_scorable,
)
from brain3.binding_holdout_other import different_generator_inventory  # noqa: E402
from brain3.contrastive_binding import (  # noqa: E402
    BindingItem, build_inventory, shortcut_report,
)


def _positions(items) -> dict[int, int]:
    counts: dict[int, int] = {}
    for item in items:
        counts[item.answer_position] = counts.get(item.answer_position, 0) + 1
    return counts


def test_the_resampled_set_does_not_put_every_answer_in_one_slot():
    """The exact defect: all seventy-eight golds sat in slot A."""
    items = held_out_inventory()
    positions = _positions(items)
    assert len(positions) > 1, positions
    assert min(positions.values()) > 0, positions
    assert require_scorable("resampled", items)["answer_position"][
        "uniform_within_one_item"]


def test_the_resample_comes_from_the_real_supply_so_it_cannot_drift_again():
    """"A resample of the training generator" must be *produced by* it.

    A hand-written copy can be re-introduced by anyone; what stops it is that the
    resample now shares the supply's own code path, so a contract added to the
    supply cannot be missing from this set.
    """
    from brain3.binding_supply import BindingSupply

    assert held_out_inventory() == BindingSupply(
        seed=RESAMPLE_SEED, encode=None).draw(len(build_inventory()))


def test_the_gate_refuses_a_set_whose_answers_are_all_in_one_slot():
    """The gate is the point, so it is tested against the shape that broke it."""
    gold_first = [
        BindingItem(item_id=f"x{index:03d}", family="state_update",
                    context=f"甲有{index + 2}个橘子。乙给了甲3个橘子。甲现在有＿个橘子。",
                    answer=str(index + 5),
                    candidates=(str(index + 5), str(index + 2), str(index + 3),
                                str(index + 4)))
        for index in range(8)
    ]
    assert all(item.answer_position == 0 for item in gold_first)
    with pytest.raises(SystemExit) as failure:
        require_scorable("all-A", gold_first)
    assert "not balanced" in str(failure.value)
    # And the reason is spelled out, because "not balanced" alone would not tell
    # a reader why an unbalanced set invalidates an accuracy number.
    assert "never picks one slot" in str(failure.value)


def test_the_gate_refuses_a_set_the_frequency_shortcut_can_solve():
    assert "frequency shortcut" in _refusal_for_a_frequency_solvable_set()


def _refusal_for_a_frequency_solvable_set() -> str:
    """A set whose gold is simply the candidate repeated most often.

    The gold has to stay out of the blank -- writing the answer where the blank
    belongs fails the item's own shape check, which is a different defect and
    would not test this gate at all.
    """
    items = [
        BindingItem(item_id=f"f{index:03d}", family="state_update",
                    context=(f"甲有{index + 2}个橘子。"
                             f"乙也给了甲{index + 2}个橘子。甲现在有＿个橘子。"),
                    answer=str(index + 2),
                    candidates=(str(index + 2), "97", "98", "99"))
        for index in range(8)
    ]
    assert all(item.shortcut_pick() == item.answer for item in items)
    assert shortcut_report(items)["contract_holds"] is False
    with pytest.raises(SystemExit) as failure:
        require_scorable("frequency-solvable", items)
    return str(failure.value)


def test_every_set_the_tool_reports_passes_the_same_gate():
    """All three, with the same specification -- so they are comparable."""
    sets = {
        "training inventory": build_inventory(),
        "resampled": held_out_inventory(),
        "different-generator": different_generator_inventory(0),
    }
    reports = {name: require_scorable(name, items)
               for name, items in sets.items()}
    chances = {round(report["overall"]["chance"], 6)
               for report in reports.values()}
    assert len(chances) == 1, chances
    for name, report in reports.items():
        assert report["contract_holds"], name
        assert report["gold_never_locally_favoured"], name
        assert report["overall"]["shortcut_accuracy"] == 0.0, name


def test_the_resample_shares_no_context_with_the_training_inventory():
    trained = {item.context for item in build_inventory()}
    assert not ({item.context for item in held_out_inventory()} & trained)
