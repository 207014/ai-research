"""The cross-generator holdout has to be a *different generator*, provably.

The measurement that needs it: 1.0000 on the trained items, 0.1538 on a
resample of the same templates.  A resample cannot distinguish "learned no skill"
from "learned my three templates", so a resample is not a holdout for the
question being asked.  These tests are what make this set a holdout rather than a
fourth template.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.binding_holdout_other import (  # noqa: E402
    _HOLDOUT_ONLY_MARKERS, different_generator_inventory, structural_difference_report,
)
from brain3.binding_supply import BindingSupply  # noqa: E402
from brain3.contrastive_binding import (  # noqa: E402
    FAMILIES, answer_position_balance, shortcut_report,
)


def _training_sample(rows: int = 400) -> list:
    return BindingSupply(seed=1).draw(rows)


def test_the_holdout_passes_the_same_contracts_the_training_supply_passes():
    """A low score must not be explainable by the item being malformed."""
    items = different_generator_inventory(0)
    report = shortcut_report(items)
    assert report["contract_holds"], report["overall"]
    assert report["gold_never_locally_favoured"], report["overall"]
    assert report["overall"]["shortcut_accuracy"] == 0.0
    assert answer_position_balance(items)["uniform_within_one_item"]


def test_every_holdout_only_marker_is_absent_from_every_training_item():
    """This is the load-bearing claim: training could not have taught these.

    If any marker appeared in a training item, the holdout would share an
    operation with training and a high score would be uninformative.
    """
    report = structural_difference_report(different_generator_inventory(0),
                                         _training_sample())
    assert report["every_marker_absent_from_training"], report["markers_in_training"]
    assert report["every_marker_present_in_holdout"], report["markers_in_holdout"]
    assert set(report["markers_in_training"]) == set(_HOLDOUT_ONLY_MARKERS)


def test_the_holdout_shares_no_context_with_the_training_supply():
    report = structural_difference_report(different_generator_inventory(0),
                                         _training_sample())
    assert report["shared_contexts_with_training"] == []


def test_the_quantifier_family_answer_moved_so_a_constant_cannot_score():
    """Training's quantifier family has exactly one answer.

    So any holdout item whose answer differs cannot be answered by having
    memorised that family -- and a model that learned the constant scores zero
    here rather than at chance, which is a much sharper signal.
    """
    report = structural_difference_report(different_generator_inventory(0),
                                         _training_sample())
    assert report["training_quantifier_answers"] == ["不能推出"]
    assert report["holdout_quantifier_answers"] == ["可以推出"]
    assert report["quantifier_answer_moved"]


def test_the_role_cue_that_solves_the_training_family_does_not_appear_in_the_holdout():
    """The structural difference, stated as a cue rather than as name order.

    My first attempt asserted it was about *which name comes first*, and the data
    said otherwise: in the training family the gold is the second name mentioned
    and the third never appears at all, so "first name" was never the rule.  The
    cue that actually solves the training family is the one before 对 -- the
    speaker.  In this holdout the cue is the one after 被 -- the actor -- and 对
    never occurs.  So a model that learned the training cue scores at zero here
    rather than at chance, which is a far sharper signal.
    """
    training = [i for i in _training_sample(200)
                if i.family == "coreference_recency_trap"]
    holdout = [i for i in different_generator_inventory(0)
               if i.family == "coreference_recency_trap"]
    assert training and holdout

    def before(item, marker: str) -> bool:
        at = item.context.find(marker)
        return item.context[max(0, at - len(item.answer)):at] == item.answer

    def after(item, marker: str) -> bool:
        at = item.context.find(marker) + len(marker)
        return item.context[at:at + len(item.answer)] == item.answer

    # Every training item is solved by "the name just before 对".
    assert all(before(item, "对") for item in training)
    # Every holdout item is solved by "the name just after 被", and has no 对.
    assert all("对" not in item.context for item in holdout)
    assert all(after(item, "被") for item in holdout)
    # And the two cues are genuinely disjoint, not two descriptions of one rule.
    assert not any(after(item, "对") for item in training)


def test_the_two_steps_really_are_reversible_in_the_holdout_family():
    """Training states base then adds; the holdout subtracts then doubles."""
    holdout = [i for i in different_generator_inventory(0)
               if i.family == "state_update"]
    training = _training_sample(200)
    training_state = [i for i in training if i.family == "state_update"]
    assert holdout and training_state
    assert all("减" in item.context for item in holdout)
    # The multiplier is stated in words and varies between double and triple.  It
    # has to: with a fixed `* 2` the gold is even *by construction*, so "pick the
    # even candidate" was a perfect oracle scoring 1.000.
    assert all("倍" in item.context for item in holdout)
    assert {"双倍", "三倍"} <= {token for item in holdout
                                for token in ("双倍", "三倍") if token in item.context}
    assert not any("减" in item.context or "倍" in item.context
                   for item in training_state)


def test_the_holdout_is_reproducible_from_its_seed():
    first = [i.context for i in different_generator_inventory(0)]
    second = [i.context for i in different_generator_inventory(0)]
    assert first == second
    assert first != [i.context for i in different_generator_inventory(1)]


def test_the_holdout_covers_all_three_families_in_the_training_proportion():
    holdout = different_generator_inventory(0)
    training = _training_sample(200)
    for family in FAMILIES:
        got = sum(i.family == family for i in holdout) / len(holdout)
        want = sum(i.family == family for i in training) / len(training)
        assert abs(got - want) < 0.02, (family, got, want)


def test_a_holdout_item_with_no_quoted_claim_would_be_merely_unpoliced():
    """The defect this module already fixed once, pinned so it stays fixed.

    All three verdict strings occurring zero times is not "hard", it is
    *unmeasured*: every local count ties and the shortcut falls back to
    candidate order, so the item cannot distinguish binding from position.
    """
    from brain3.contrastive_binding import BindingItem

    bad = BindingItem(
        item_id="bad", family="quantifier_binding",
        context=f"甲组的情况核对过了。结论是{'＿'}。",
        answer="可以推出", candidates=("可以推出", "不能推出", "必须推出"),
    )
    counts = bad.local_counts()
    assert all(counts[c] == 0 for c in bad.candidates)
    # The tie-break then lands on candidate order, so "always answer first"
    # scores 1.0000 on such a set: measured 0.143 across the whole inventory in
    # an earlier version, and 0.000 once every item quoted a claim.
    assert bad.shortcut_pick() == bad.candidates[0]
    # Every holdout item must NOT look like this.
    for item in different_generator_inventory(0):
        if item.family != "quantifier_binding":
            continue
        counts = item.local_counts()
        assert any(counts[c] > counts[item.answer]
                   for c in item.candidates if c != item.answer), item.context
