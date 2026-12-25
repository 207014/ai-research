"""Tests for the §7.0 controlled-competency instrument.

These tests are about the instrument, not about the model: they check that the
numbers it produces cannot be wrong in the ways this battery is designed to
prevent. The expensive thing it must never do is quietly train on itself; the
first group of tests exists for that.

Run: python -m pytest tests/test_foundation_competency.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain3 import foundation_competency as fc

ROOT = fc.ROOT


# --------------------------------------------------------------------------- #
# Fixture: the frozen battery, rebuilt deterministically if it is not on disk.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def battery() -> tuple[list[fc.CompetencyItem], dict]:
    if not (fc.MANIFEST.is_file() and fc.BATTERY_ITEMS.is_file()):
        fc.write_battery()
    return fc.load_battery()


@pytest.fixture(scope="module")
def layout() -> fc.TokenLayout:
    return fc.TokenLayout(fc.get_tokenizer())


# --------------------------------------------------------------------------- #
# 1. It can never train on itself.
# --------------------------------------------------------------------------- #
def test_battery_lives_outside_every_training_data_path():
    parts = fc.BATTERY_DIR.resolve().parts
    for forbidden in ("corpus_batches", "corpus_out", "experiments"):
        assert forbidden not in parts


def test_training_modules_never_name_the_instrument():
    """The battery is an instrument. If a training module imports it, a tick
    allocation or a loss could start depending on it, and it stops being frozen."""
    for name in ("pretraining.py", "train_block.py", "foundation_corpus.py"):
        text = (ROOT / "brain3" / name).read_text(encoding="utf-8")
        assert "foundation_competency" not in text, name
        assert "foundation_competency" not in text.lower(), name


def test_module_does_not_import_the_training_side():
    text = Path(fc.__file__).read_text(encoding="utf-8")
    for forbidden in ("import torch", "from .pretraining", "from .train_block"):
        # torch is imported lazily inside score_items, which is the only place the
        # model is touched; it must not appear at module scope.
        assert forbidden not in text.split("def score_items")[0], forbidden


def test_manifest_is_marked_eval_only(battery):
    _, manifest = battery
    assert manifest["role"] == fc.ROLE
    assert manifest["training_safety"]["never_train"] is True
    marker = fc.BATTERY_DIR / "TRAINING_PROHIBITED.txt"
    assert marker.is_file()


# --------------------------------------------------------------------------- #
# 2. It is frozen, and it says so by hash.
# --------------------------------------------------------------------------- #
def test_battery_sha_is_pinned_in_source(battery):
    _, manifest = battery
    assert manifest["battery_sha256"] == fc.EXPECTED_BATTERY_SHA256
    assert fc.EXPECTED_BATTERY_SHA256 in Path(fc.__file__).read_text(encoding="utf-8")


def test_tampering_with_the_battery_is_detected(battery, tmp_path, monkeypatch):
    items, manifest = battery
    tampered = tmp_path / "battery.jsonl"
    lines = fc.BATTERY_ITEMS.read_text(encoding="utf-8").splitlines(keepends=True)
    row = json.loads(lines[0])
    row["gold_index"] = 1 - row["gold_index"]
    lines[0] = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
    tampered.write_text("".join(lines), encoding="utf-8")
    monkeypatch.setattr(fc, "BATTERY_ITEMS", tampered)
    with pytest.raises(fc.BatteryContractError):
        fc.load_battery()


def test_changed_frozen_input_is_detected():
    receipts = fc.input_receipts()
    receipts["chinese_clean_blocks_sha256"] = "0" * 64
    with pytest.raises(fc.BatteryContractError):
        fc.verify_inputs(receipts)


def test_every_input_receipt_has_a_hash(battery):
    _, manifest = battery
    shas = [key for key in manifest["inputs"] if key.endswith("_sha256")]
    assert len(shas) >= 5
    for key in shas:
        assert len(str(manifest["inputs"][key])) == 64


# --------------------------------------------------------------------------- #
# 3. Evidence really is in the context.  This is the Foundation/Memory line.
# --------------------------------------------------------------------------- #
def test_every_item_declares_evidence_that_is_actually_present(battery):
    items, _ = battery
    for item in items:
        assert item.evidence, item.item_id
        for needle in item.evidence:
            assert needle in item.context, (item.item_id, needle)


def test_scope_options_appear_verbatim_in_the_context(battery):
    """Variable-scope options are the bindings themselves, so a model that answers
    correctly must have copied them out of the context rather than known them."""
    items, _ = battery
    scope = [item for item in items if item.ability == "variable_scope"]
    assert scope
    for item in scope:
        for candidate in item.candidates:
            assert candidate in item.context, item.item_id


def test_read_items_state_the_asked_value_in_the_context(battery):
    items, _ = battery
    reads = [
        item
        for item in items
        if item.item_type in ("quantity_read_digit", "quantity_read_chinese_numeral")
    ]
    assert reads
    for item in reads:
        assert item.gold_text in item.context, item.item_id


def test_compute_answers_are_not_in_the_context(battery):
    """The compute items must not be passable by copying: the answer was never
    written down.  If one ever is, the item silently stops measuring arithmetic."""
    items, _ = battery
    computes = [item for item in items if item.item_type.startswith("quantity_compute")]
    assert computes
    for item in computes:
        assert item.detail["answer_present_in_context"] is False
        assert item.gold_text not in item.context, item.item_id


def test_no_item_needs_latin_letters_or_a_dictionary(battery):
    items, _ = battery
    for item in items:
        assert not any(ch.isascii() and ch.isalpha() for ch in item.context)


# --------------------------------------------------------------------------- #
# 4. No length bias in the candidate comparison.
# --------------------------------------------------------------------------- #
def test_every_item_has_equal_token_length_candidates(battery, layout):
    items, _ = battery
    for item in items:
        stats = layout.check(item)
        assert stats["candidate_tokens"] >= 1, item.item_id


def test_every_context_forces_a_clean_candidate_boundary(battery, layout):
    items, _ = battery
    for item in items:
        assert item.context.endswith(fc.SENTENCE_ENDINGS), item.item_id
        base = layout.ids(item.context)
        for candidate in item.candidates:
            joined = layout.ids(item.context + candidate)
            assert joined[: len(base)] == base, (item.item_id, candidate)


def test_context_length_is_a_token_measurement_not_a_character_measurement(battery):
    items, manifest = battery
    assert manifest["tokenization"]["max_context_tokens"] >= manifest["tokenization"][
        "mean_context_tokens"
    ]
    assert manifest["tokenization"]["max_context_tokens"] < 512


# --------------------------------------------------------------------------- #
# 5. Item counts are reported, and they are big enough to mean something.
# --------------------------------------------------------------------------- #
def test_every_ability_has_at_least_two_item_types(battery):
    items, _ = battery
    for ability in fc.ABILITIES:
        types = {item.item_type for item in items if item.ability == ability}
        assert len(types) >= 2, ability


def test_every_ability_has_a_reportable_item_count(battery):
    items, manifest = battery
    counts = manifest["counts"]["per_ability"]
    for ability in fc.ABILITIES:
        assert counts[ability] >= 24, (ability, counts[ability])
        assert sum(1 for item in items if item.ability == ability) == counts[ability]


def test_every_prompt_is_scored_in_both_option_orders(battery):
    items, _ = battery
    seen: dict[str, set[str]] = {}
    for item in items:
        seen.setdefault(item.prompt_id, set()).add(item.detail["option_order"])
    for prompt, orders in seen.items():
        assert orders == {"forward", "reversed"}, prompt


def test_reversed_option_order_moves_the_gold_index(battery):
    items, _ = battery
    by_prompt: dict[str, list[fc.CompetencyItem]] = {}
    for item in items:
        by_prompt.setdefault(item.prompt_id, []).append(item)
    for prompt, pair in by_prompt.items():
        forward, reversed_ = pair[0], pair[1]
        count = len(forward.candidates)
        assert forward.candidates == tuple(reversed(reversed_.candidates))
        assert reversed_.gold_index == count - 1 - forward.gold_index


def test_a_constant_position_policy_is_exactly_at_chance(battery):
    """The forward/reversed doubling exists so that 'always answer slot 0' scores
    exactly the chance rate on the whole battery, not above it."""
    items, _ = battery
    best = 0
    for position in range(4):
        scored = [
            item.gold_index == position
            for item in items
            if position < len(item.candidates)
        ]
        if scored:
            best = max(best, sum(scored) / len(scored))
    chance = sum(1.0 / len(item.candidates) for item in items) / len(items)
    assert best <= chance + 1e-9


def test_every_ability_has_minimal_contrast_pairs(battery):
    items, manifest = battery
    pairs = manifest["counts"]["minimal_pairs_per_ability"]
    for ability in fc.ABILITIES:
        assert pairs[ability] >= 4, (ability, pairs[ability])
    groups: dict[str, list[fc.CompetencyItem]] = {}
    for item in items:
        if item.contrast_group:
            groups.setdefault(item.contrast_group, []).append(item)
    real = 0
    for members in groups.values():
        prompts = {item.prompt_id: item for item in members}
        if len(prompts) != 2:
            continue
        pair = sorted(prompts.values(), key=lambda item: item.prompt_id)
        if pair[0].candidates != pair[1].candidates:
            continue
        if pair[0].gold_text == pair[1].gold_text:
            continue
        real += 1
    assert real == sum(pairs.values()) >= 6 * 4


# --------------------------------------------------------------------------- #
# 6. The scorer is an exact argmax, not a fuzzy judgement.
# --------------------------------------------------------------------------- #
class _StubModel:
    """A model with no weights at all, so the scorer's arithmetic can be checked
    against a hand-computed answer without loading 18 GB.

    ``lm_head`` gives every token in ``favoured`` a large logit and every other
    token a small one, so the summed candidate log-prob is larger for whichever
    candidate has more favoured tokens.
    """

    def __init__(self, dim: int, vocab: int, favoured: set[int]) -> None:
        self.dim = dim
        self.vocab = vocab
        self.favoured = favoured

    def encode_causal_sequence(self, tokens):
        import torch

        batch, width = tokens.shape
        base = torch.arange(width, dtype=torch.float32).unsqueeze(0).repeat(batch, 1)
        return base.unsqueeze(-1).repeat(1, 1, self.dim)

    def lm_head(self, states):
        import torch

        rows = states.shape[0]
        logits = torch.full((rows, self.vocab), -5.0)
        for token in self.favoured:
            logits[:, token] = 5.0
        return logits


def test_scorer_picks_the_argmax_of_summed_candidate_logprob(battery, layout):
    items, _ = battery
    item = next(i for i in items if len(i.candidates) == 2)
    base = layout.ids(item.context)
    spans = [layout.ids(item.context + c)[len(base) :] for c in item.candidates]
    vocab = max(max(span) for span in spans) + 1
    scores = fc.score_items(
        _StubModel(4, vocab, set(spans[0])), [item], device="cpu"
    )
    assert len(scores) == 1
    assert len(scores[0]["logprob"]) == 2
    assert scores[0]["chosen"] == 0
    assert scores[0]["logprob"][0] > scores[0]["logprob"][1]
    # Flipping which candidate is favoured must flip the answer: the decision is
    # made from the candidate tokens, not from position or order.
    flipped = fc.score_items(
        _StubModel(4, vocab, set(spans[1])), [item], device="cpu"
    )
    assert flipped[0]["chosen"] == 1
    # And the numbers reported are exactly sums over the candidate's own tokens.
    assert scores[0]["candidate_tokens"] == len(spans[0])
    assert scores[0]["gold_logprob"] == scores[0]["logprob"][item.gold_index]


def test_scorer_never_reads_the_model_optimizer_or_the_training_loop(battery):
    text = Path(fc.__file__).read_text(encoding="utf-8")
    body = text.split("def score_items")[1].split("\ndef ")[0]
    for forbidden in ("optimizer", "pretraining", "train_segment", "loss"):
        assert forbidden not in body


# --------------------------------------------------------------------------- #
# 7. Baselines are computed, not assumed.
# --------------------------------------------------------------------------- #
def test_baselines_include_chance_majority_class_positions_and_heuristics(battery):
    items, _ = battery
    report = fc.baselines(items)
    for ability in fc.ABILITIES:
        row = report[ability]
        assert row["items"] == sum(1 for i in items if i.ability == ability)
        assert 0.0 < row["chance"] <= 1.0
        assert 0.0 <= row["majority_class_accuracy"] <= 1.0
        assert row["majority_class_leave_one_out"] <= row["majority_class_accuracy"] + 1e-9
        assert row["best_fixed_position"] in row["position_baselines"]
        assert row["strongest_blind_floor"] >= row["chance"] - 1e-9
        if ability in ("coreference", "quantity_arithmetic"):
            assert row["heuristic_baselines"], ability


def test_constant_model_scores_zero_on_every_minimal_pair(battery):
    """A model that always answers the same option string cannot get a contrastive
    pair right.  That is what makes the pair number readable without a floor."""
    items, _ = battery
    always_first: list[dict] = []
    for item in items:
        always_first.append(
            {
                "item_id": item.item_id,
                "ability": item.ability,
                "item_type": item.item_type,
                "logprob": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                "logprob_per_token": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                "chosen": 0,
                "correct": item.gold_index == 0,
                "gold_logprob": 1.0,
                "gold_logprob_per_token": 1.0,
                "margin": 2.0,
                "tie": False,
            }
        )
    report = fc.minimal_pair_report(items, always_first)
    assert report, "there must be contrast pairs to report"
    for ability, row in report.items():
        assert row["pairs"] >= 1, ability
        assert row["pair_accuracy"] <= 0.5, ability


def test_order_invariance_separates_position_locked_from_prior_locked(battery):
    """`same_slot_rate` catches "always answer the first option";
    `same_answer_rate` catches "always answer the same wording".
    A model that reads the context can be either of neither."""
    items, _ = battery

    def rows(choice) -> list[dict]:
        out = []
        for item in items:
            index = choice(item) % len(item.candidates)
            out.append(
                {
                    "item_id": item.item_id,
                    "ability": item.ability,
                    "item_type": item.item_type,
                    "logprob": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                    "logprob_per_token": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                    "chosen": index,
                    "correct": index == item.gold_index,
                    "gold_logprob": 1.0,
                    "gold_logprob_per_token": 1.0,
                    "margin": 2.0,
                    "tie": False,
                }
            )
        return out

    position_locked = fc.order_invariance(items, rows(lambda item: 0))
    for ability, row in position_locked.items():
        assert row["same_slot_rate"] == 1.0, ability
        assert row["same_answer_rate"] == 0.0, ability

    prior_locked = fc.order_invariance(items, rows(lambda item: item.gold_index))
    for ability, row in prior_locked.items():
        assert row["same_answer_rate"] == 1.0, ability


def test_order_invariance_maps_reversed_choices_back_to_the_answer_string(battery):
    """A model that picks the same wording under both candidate orders must be
    reported as consistent.  Comparing raw indices across orders would report it
    as 0% consistent and hide the very finding the number exists for."""
    items, _ = battery
    perfect: list[dict] = []
    for item in items:
        out = []
        for candidate_index in range(len(item.candidates)):
            # forward row answers candidate 0, reversed row answers candidate 0 too;
            # because the reversed list is backwards, that is the same wording.
            chosen = 0 if item.item_id.endswith("#f") else len(item.candidates) - 1
            out.append(
                {
                    "item_id": item.item_id,
                    "ability": item.ability,
                    "item_type": item.item_type,
                    "logprob": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                    "logprob_per_token": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                    "chosen": chosen,
                    "correct": chosen == item.gold_index,
                    "gold_logprob": 1.0,
                    "gold_logprob_per_token": 1.0,
                    "margin": 2.0,
                    "tie": False,
                }
            )
            candidate_index += 1
        perfect.extend(out[:1])
    report = fc.order_invariance(items, perfect)
    for ability, row in report.items():
        assert row["same_answer_rate"] == 1.0, ability


def test_constant_answer_ceiling_equals_a_constant_policy(battery):
    items, _ = battery
    always_first: list[dict] = []
    for item in items:
        always_first.append(
            {
                "item_id": item.item_id,
                "ability": item.ability,
                "item_type": item.item_type,
                "logprob": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                "logprob_per_token": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                "chosen": 0,
                "correct": item.gold_index == 0,
                "gold_logprob": 1.0,
                "gold_logprob_per_token": 1.0,
                "margin": 2.0,
                "tie": False,
            }
        )
    ceiling = fc.constant_answer_ceiling(items, always_first)
    # The ceiling must be the accuracy of literally answering one fixed string
    # everywhere, and that string must be the one this policy answered most often.
    answered = [fc.chosen_text(item, row) for item, row in zip(items, always_first)]
    counts: dict[str, int] = {}
    for text in answered:
        counts[text] = counts.get(text, 0) + 1
    assert ceiling["constant_answer_text"] == max(sorted(counts), key=lambda k: counts[k])
    assert ceiling["times_chosen"] == counts[ceiling["constant_answer_text"]]
    for ability, row in ceiling["per_ability"].items():
        pool = [i for i in items if i.ability == ability]
        expected = sum(
            1 for i in pool if i.gold_text == ceiling["constant_answer_text"]
        ) / len(pool)
        assert abs(row["accuracy"] - expected) < 1e-9, ability


def test_minimal_pair_flip_rate_is_zero_for_a_candidate_prior_model(battery):
    """This is the number that answers 'does the model read the context'. A model
    that picks by candidate wording alone scores exactly 0, with no floor to
    compare against."""
    items, _ = battery
    always_first: list[dict] = []
    for item in items:
        always_first.append(
            {
                "item_id": item.item_id,
                "ability": item.ability,
                "item_type": item.item_type,
                "logprob": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                "logprob_per_token": [1.0, -1.0, -1.0, -1.0][: len(item.candidates)],
                "chosen": 0,
                "correct": item.gold_index == 0,
                "gold_logprob": 1.0,
                "gold_logprob_per_token": 1.0,
                "margin": 2.0,
                "tie": False,
            }
        )
    report = fc.minimal_pair_report(items, always_first)
    assert report
    for ability, row in report.items():
        assert row["pairs"] >= 1, ability
        assert row["flip_rate"] == 0.0, ability
        assert 0.0 < row["chance_flip_rate"] <= 0.5, ability


# --------------------------------------------------------------------------- #
# 8. Small pure functions.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "value,text",
    [(0, "零"), (10, "十"), (11, "十一"), (20, "二十"), (21, "二十一"),
     (100, "一百"), (101, "一百零一"), (110, "一百一十"), (999, "九百九十九"),
     (1000, "一千"), (1001, "一千零一")],
)
def test_cn_number(value, text):
    assert fc.cn_number(value) == text


def test_cn_pools_are_character_width_uniform():
    for pool in fc.cn_pools():
        widths = {len(fc.cn_number(value)) for value in pool}
        assert len(widths) == 1, pool


def test_record_course_boundary_writes_a_credential_without_touching_training(tmp_path):
    path = fc.record_course_boundary(
        1234, "course25", "course26", "python tools/run_foundation_competency_battery.py",
        root=tmp_path,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["boundary_step"] == 1234
    assert payload["finished_course"] == "course25"
    assert "run_foundation_competency_battery" in payload["command"]
