"""A contrastive training set that a frequency model can pass is not a training set.

Every test here exists because the contract caught a real defect while the
inventory was being written.  The coreference family quoted the referent's own
name inside the question, which wrote the answer into the prompt a third time,
made the local counts tie, and let the tie-break land on the gold -- the
frequency shortcut scored **100%** on that family while the set still looked
fine.  The quantifier family had the opposite failure: all three candidates
occurred zero times, so it was merely unpoliced rather than actively misleading.

So the tests are mostly about the checks firing, not about the items reading
nicely.  An item set that cannot be defended has to stop the run, because a run
that quietly teaches frequency looks exactly like a healthy run from the loss
curve.
"""
from collections import Counter

import pytest

from brain3.contrastive_binding import (
    BLANK, FAMILIES, BindingItem, answer_position_balance, build_inventory,
    inventory_sha256, shortcut_report, validate,
)


@pytest.fixture(scope="module")
def inventory():
    return build_inventory()


def _item(**kwargs) -> BindingItem:
    base = dict(
        item_id="t0", family="state_update",
        context=f"甲有2个苹果。甲又买了2个苹果。甲现在有{BLANK}个苹果。",
        answer="4", candidates=("4", "2", "3"),
    )
    base.update(kwargs)
    return BindingItem(**base)


# ---- the contract that makes this worth training on ------------------------

def test_the_frequency_shortcut_scores_zero_not_merely_below_chance(inventory):
    """Zero, not 0.29.  Below chance would still be noise the model could ride."""
    report = shortcut_report(inventory)
    assert report["overall"]["shortcut_accuracy"] == 0.0, report["overall"]


def test_no_family_is_frequency_solvable(inventory):
    """A set can pass on average while one family is still frequency-solvable."""
    report = shortcut_report(inventory)
    for family, row in report["per_family"].items():
        assert row["shortcut_accuracy"] == 0.0, (family, row)
        assert row["shortcut_below_chance"], (family, row)


def test_every_item_has_a_distractor_the_context_mentions_more_often(inventory):
    """Not merely "the gold is absent" -- something wrong must be *more* frequent.

    An item where every candidate occurs zero times is passed by any strategy,
    so it polices nothing.  What has to hold is that local statistics point away
    from the truth.
    """
    for item in inventory:
        counts = item.local_counts()
        gold = counts[item.answer]
        assert any(
            counts[c] > gold for c in item.candidates if c != item.answer
        ), (item.item_id, counts)


def test_the_shortcut_actually_loses_to_always_first_on_this_set(inventory):
    """Both trivial policies are at chance; only frequency is at zero."""
    report = shortcut_report(inventory)
    assert report["overall"]["always_first"] > report["overall"]["shortcut_accuracy"]


def test_always_first_sits_on_chance(inventory):
    overall = shortcut_report(inventory)["overall"]
    gap = abs(overall["always_first"] - overall["chance"]) * overall["items"]
    assert gap <= 1.0, overall


def test_answer_position_is_balanced(inventory):
    assert answer_position_balance(inventory)["uniform_within_one_item"]


# ---- the contract has teeth -----------------------------------------------

def test_a_set_where_the_gold_is_the_frequent_candidate_is_rejected():
    """Rebuild the defect the contract exists to catch."""
    rigged = [
        BindingItem(item_id=f"r{i}", family="state_update",
                    context=f"甲有2个苹果。甲又买了2个苹果。甲现在有{BLANK}个苹果。",
                    answer="2", candidates=("3", "2", "5"))
        for i in range(9)
    ]
    with pytest.raises(RuntimeError, match="teach token frequency"):
        validate(rigged)


def test_a_set_with_no_frequency_signal_at_all_is_rejected():
    """The quantifier family's original failure: nothing to be biased by."""
    rigged = [
        BindingItem(item_id=f"q{i}", family="quantifier_binding",
                    context=f"甲班都通过了考试。按照这句话，能不能说“有人通过了考试”？答案：{BLANK}。",
                    answer="不能推出", candidates=("不能推出", "可以推出", "必须推出"))
        for i in range(9)
    ]
    with pytest.raises(RuntimeError, match="teach token frequency"):
        validate(rigged)


def test_a_set_whose_answer_is_always_first_is_rejected():
    rigged = [
        BindingItem(item_id=f"p{i}", family="state_update",
                    context=f"甲有2个苹果。甲又买了3个苹果。甲现在有{BLANK}个苹果。",
                    answer="5", candidates=("5", "2", "3"))
        for i in range(7)
    ]
    with pytest.raises(RuntimeError, match="not balanced"):
        validate(rigged)


# ---- items are well formed -------------------------------------------------

def test_every_item_holds_one_blank_with_a_reachable_answer(inventory):
    for item in inventory:
        assert item.context.count(BLANK) == 1, item.item_id
        assert item.answer in item.candidates, item.item_id
        assert len(set(item.candidates)) == len(item.candidates), item.item_id
        assert len(item.candidates) >= 2, item.item_id
        assert item.family in FAMILIES, item.item_id


def test_all_three_families_are_present(inventory):
    counts = Counter(item.family for item in inventory)
    assert set(counts) == set(FAMILIES)
    for family in FAMILIES:
        assert counts[family] >= 12, (family, counts)


def test_item_ids_are_unique(inventory):
    ids = [item.item_id for item in inventory]
    assert len(set(ids)) == len(ids)


def test_prefix_and_suffix_partition_the_context(inventory):
    for item in inventory:
        head, blank, tail = item.context.partition(BLANK)
        assert blank == BLANK
        assert item.prefix == head and item.suffix == tail
        assert head.strip() and tail.strip(), item.item_id


# ---- the state_update labels are arithmetically right ---------------------

def test_state_update_answers_are_the_sum_the_context_states(inventory):
    """Check the arithmetic rather than trusting the generator."""
    import re

    checked = 0
    for item in inventory:
        if item.family != "state_update":
            continue
        numbers = [int(n) for n in re.findall(r"(\d+)个", item.prefix)]
        # The same state is stated twice, then one event changes it.
        base, add = numbers[0], numbers[-1]
        assert numbers[1] == base, (item.item_id, numbers)
        assert item.answer == str(base + add), (item.item_id, base, add, item.answer)
        # And the stale value is the one written twice, which is what makes the
        # frequency shortcut pick it.
        assert item.prefix.count(f"{base}个") >= 2, item.item_id
        assert item.answer not in item.prefix, item.item_id
        checked += 1
    assert checked >= 20


def test_coreference_answer_is_the_quotes_speaker_and_is_not_the_frequent_name(inventory):
    for item in inventory:
        if item.family != "coreference_recency_trap":
            continue
        counts = item.local_counts()
        # The question must not name the referent; that was the original defect.
        assert f"“{item.answer}”" not in item.context, item.item_id
        assert counts[item.answer] < max(
            counts[c] for c in item.candidates if c != item.answer
        ), (item.item_id, counts)


def test_quantifier_answer_is_never_the_quoted_claim(inventory):
    for item in inventory:
        if item.family != "quantifier_binding":
            continue
        assert item.answer == "不能推出", item.item_id
        counts = item.local_counts()
        assert counts["不能推出"] == 0, item.item_id
        assert max(counts.values()) > 0, item.item_id


# ---- frozen by content ----------------------------------------------------

def test_the_inventory_is_deterministic(inventory):
    assert inventory_sha256(build_inventory()) == inventory_sha256(inventory)


def test_changing_one_item_changes_the_digest(inventory):
    first = inventory[0]
    others = [i for i in inventory if i.item_id != first.item_id]
    rigged = [BindingItem(item_id=first.item_id, family=first.family,
                          context=first.context, answer=first.answer,
                          candidates=tuple(reversed(first.candidates)))] + others
    assert inventory_sha256(rigged) != inventory_sha256(inventory)


def test_validate_returns_the_whole_report(inventory):
    report = validate(inventory)
    assert report["contract_holds"] is True
    assert report["gold_never_locally_favoured"] is True
    assert report["schema"] == "brain3-contrastive-binding"
    assert report["inventory_sha256"] == inventory_sha256(inventory)


# ---- construction errors are loud -----------------------------------------

def test_two_blanks_are_rejected():
    with pytest.raises(ValueError, match="exactly one blank"):
        _item(context=f"甲有2个{BLANK}苹果。甲现在有{BLANK}个苹果。")


def test_an_unreachable_answer_is_rejected():
    with pytest.raises(ValueError, match="not among the candidates"):
        _item(answer="9")


def test_a_duplicate_candidate_is_rejected():
    with pytest.raises(ValueError, match="duplicate candidate"):
        _item(candidates=("4", "4"))


def test_an_unknown_family_is_rejected():
    with pytest.raises(ValueError, match="unknown family"):
        _item(family="telepathy")


def test_a_blank_at_the_start_is_rejected():
    with pytest.raises(ValueError, match="either end"):
        _item(context=f"{BLANK}个苹果。甲又买了2个苹果。")


def test_the_verdict_is_measured_against_chance_not_against_the_other_set():
    """A model that learned nothing must not be labelled `memorised_strings`.

    This is the exact failure the anchor fix exposed.  Trained scored 0.3038
    against a 0.3049 chance floor and held-out scored 0.1282 against 0.2628;
    the old gap rule saw 0.176 and announced memorisation, while the trained
    number was at chance and the held-out number was *below* it.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from binding_holdout import verdict_for

    # Every reading carries `items`, because "above chance" is two standard
    # errors and the standard error depends on the sample size.
    learned_nothing = {"binding_accuracy": 0.1282, "chance": 0.2628, "items": 78}
    assert verdict_for(
        {"binding_accuracy": 0.3038, "chance": 0.3049, "items": 79}, learned_nothing
    ) == "nothing_learned_at_the_correct_anchor"

    assert verdict_for(
        {"binding_accuracy": 0.98, "chance": 0.3049, "items": 79}, learned_nothing
    ) == "memorised_strings"

    assert verdict_for(
        {"binding_accuracy": 0.80, "chance": 0.3049, "items": 79},
        {"binding_accuracy": 0.72, "chance": 0.3049, "items": 79},
    ) == "generalises_past_the_training_items"


def test_no_failure_is_named_unless_the_set_that_supports_it_is_above_chance():
    """The second version of this rule named a failure nothing supported.

    Measured on step 1,115,782: trained 1.0000 (chance 0.3049), the resample
    0.1538 (chance 0.2628) and the different-generator set 0.2278 (chance
    0.3049).  Both unseen sets were **below** chance, and the verdict announced
    `learned_the_templates_not_the_skill`.  Scoring below chance on every unseen
    set is not evidence of learning anything.
    """
    from binding_holdout import verdict_for

    trained = {"binding_accuracy": 1.0, "chance": 0.3049, "items": 79}
    below = {"binding_accuracy": 0.1538, "chance": 0.2628, "items": 78}
    also_below = {"binding_accuracy": 0.2278, "chance": 0.3049, "items": 79}
    assert verdict_for(trained, below, also_below) == "memorised_strings"
    # And the templates verdict needs the resample to actually be above chance.
    above = {"binding_accuracy": 0.72, "chance": 0.3049, "items": 79}
    assert verdict_for(trained, above, also_below) == "learned_the_templates_not_the_skill"
    assert verdict_for(trained, above,
                       {"binding_accuracy": 0.80, "chance": 0.3049, "items": 79}
                       ) == "generalises_past_the_training_items"
    # A third argument must never rescue a trained set that is at chance.
    assert verdict_for({"binding_accuracy": 0.30, "chance": 0.3049, "items": 79},
                       {"binding_accuracy": 0.90, "chance": 0.3049, "items": 79},
                       {"binding_accuracy": 0.90, "chance": 0.3049, "items": 79}
                       ) == "nothing_learned_at_the_correct_anchor"


# ------------------------------------------------------- the supply plan key


def test_the_supply_key_defaults_to_frozen_so_a_pre_existing_plan_means_the_same():
    """A plan written before the supply existed must keep its exact meaning.

    Defaulting the new key to ``unbounded`` would silently change what an
    already-written course trains on, and the only symptom would be a different
    accuracy curve with nothing in the plan to explain it.
    """
    from brain3.pretraining import (
        BINDING_SUPPLY_FROZEN, BINDING_SUPPLY_UNBOUNDED, contrastive_binding_plan,
    )

    base = {"every_n_reasoning_steps": 2, "rows": 79, "ticks": 2}
    resolved = contrastive_binding_plan({"contrastive_binding": dict(base)})
    assert resolved["supply"] == BINDING_SUPPLY_FROZEN
    explicit = contrastive_binding_plan(
        {"contrastive_binding": {**base, "supply": BINDING_SUPPLY_FROZEN}})
    assert explicit == resolved
    assert BINDING_SUPPLY_UNBOUNDED != BINDING_SUPPLY_FROZEN


def test_an_unknown_supply_is_refused_rather_than_defaulted():
    from brain3.pretraining import contrastive_binding_plan

    try:
        contrastive_binding_plan({"contrastive_binding": {
            "every_n_reasoning_steps": 2, "supply": "infinite"}})
    except ValueError as error:
        assert "supply" in str(error)
        return
    raise AssertionError("an unknown supply value must be refused")


def test_frozen_and_unbounded_supply_are_different_objectives():
    """Their learning rate evidence must never be compared as one objective.

    The frozen seventy-nine measured 1.0000 on themselves and 0.1538 on unseen
    items.  An unbounded stream is a different loss contract, so a run on one
    cannot be used to argue for a learning rate on the other.
    """
    from brain3.pretraining_policy import foundation_objective_identity

    base = {
        'identity': '0' * 64, 'language_ratio': 4,
        'reasoning_adaptive_ticks': [1, 2, 3, 4, 6, 8],
        'reasoning_depth_weights': [5, 4, 4, 3, 2, 2],
        'reasoning_uncertainty_power': 2.0,
        'reasoning_rejection_window_tokens': 4,
        'reasoning_rejection_weight': .2,
        'reasoning_rejection_min_gain_ce': .05,
        'contrastive_binding': {
            'every_n_reasoning_steps': 2, 'rows': 79, 'ticks': 2,
            'loss_weight': 1.0, 'supply': 'frozen_inventory'},
    }
    frozen = foundation_objective_identity(base)
    unbounded = foundation_objective_identity({
        **base, 'contrastive_binding': {**base['contrastive_binding'],
                                        'supply': 'unbounded'}})
    assert frozen != unbounded


def test_above_chance_is_two_standard_errors_not_a_fixed_margin():
    """The third version of the verdict rule, and the noise it was ignoring.

    On 79 items the standard error of accuracy is 0.0518.  A fixed
    `chance + 0.02` margin therefore accepts anything inside the noise: measured,
    the resample scored 0.3544 against a 0.3049 floor, a gap of 0.0495 that is
    **z = +0.96**, and the tool announced `learned_the_templates_not_the_skill`
    on a difference it could not tell from zero.

    The margin is now derived from the sample size, and a large-n set gets a
    correspondingly tighter one -- which a fixed threshold can never do.
    """
    from binding_holdout import Z_THRESHOLD, verdict_for, z_against_chance

    assert Z_THRESHOLD == 2.0
    inside_noise = {"binding_accuracy": 0.3544, "chance": 0.3049, "items": 79}
    assert abs(z_against_chance(inside_noise) - 0.96) < 0.02, z_against_chance(inside_noise)

    trained = {"binding_accuracy": 1.0, "chance": 0.3049, "items": 79}
    assert verdict_for(trained, inside_noise,
                       {"binding_accuracy": 0.2278, "chance": 0.3049, "items": 79}
                       ) == "memorised_strings"

    # A real result is still named.
    genuine = {"binding_accuracy": 0.70, "chance": 0.3049, "items": 79}
    assert verdict_for(trained, genuine,
                       {"binding_accuracy": 0.2278, "chance": 0.3049, "items": 79}
                       ) == "learned_the_templates_not_the_skill"

    # The threshold tightens as the sample grows, which a fixed margin cannot do:
    # +0.05 is noise at n=79 and a result at n=4000.
    small = {"binding_accuracy": 0.3544, "chance": 0.3049, "items": 79}
    large = {"binding_accuracy": 0.3049 + 0.05, "chance": 0.3049, "items": 4000}
    assert z_against_chance(small) < Z_THRESHOLD
    assert z_against_chance(large) > Z_THRESHOLD
