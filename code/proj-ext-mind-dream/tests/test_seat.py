"""Trial-return learning, lazy full-support draws, and honest seat restoration."""

import copy
import json
import math

import numpy as np
import pytest

from seed.seat import Seat, SeatRegistry


POSITION = ("connect", 3, 7)


class TestSeat:
    def test_initialization(self):
        seat = Seat(POSITION, "connect")
        assert seat.position == POSITION
        assert seat.family == "connect"
        assert seat.lifetime_trials == seat.lifetime_accepts == 0
        assert seat.lifetime_credit == seat.lifetime_abs_credit == 0.0
        assert seat.lifetime_return == 0.0
        assert seat.return_samples == 0
        assert seat.recent_avg_delta == 0.0
        assert seat.sampling_weight == 1.0

    def test_trial_records_value_and_activity_separately(self):
        seat = Seat(POSITION, "connect")
        seat.update_after_trial(True, 0.5, -2.0, 1.5, 0.3)
        assert seat.lifetime_trials == seat.lifetime_accepts == 1
        assert seat.lifetime_credit == -2.0
        assert seat.lifetime_abs_credit == 2.0
        assert seat.lifetime_return == 0.5
        assert seat.return_samples == 1
        assert seat.lifetime_r_eff == 1.5
        assert seat.lifetime_error == 0.3
        assert seat.recent_trials == seat.recent_accepts == 1
        assert seat.recent_avg_delta == pytest.approx(0.05)
        expected = 0.5 + 0.5 * math.tanh((0.5 + 0.05) / 2) + 0.1
        assert seat.sampling_weight == pytest.approx(expected)

    @pytest.mark.parametrize("delta", [-0.5, 0.0, 0.5])
    def test_raw_gradient_sign_and_magnitude_do_not_determine_value(self, delta):
        negative = Seat(POSITION, "connect")
        positive = Seat(POSITION, "connect")
        for _ in range(10):
            negative.update_after_trial(True, delta, -1000.0, 0.1, 0.8)
            positive.update_after_trial(True, delta, 1.0, 0.1, 0.8)
        assert negative.lifetime_credit != positive.lifetime_credit
        assert negative.lifetime_abs_credit != positive.lifetime_abs_credit
        assert negative.lifetime_return == positive.lifetime_return
        assert negative.sampling_weight == positive.sampling_weight

    def test_delta_sign_reverses_preference_with_identical_gradients(self):
        good, neutral, bad = [Seat(POSITION, "connect") for _ in range(3)]
        for _ in range(10):
            good.update_after_trial(False, 1.0, -50.0, 1.0, 0.1)
            neutral.update_after_trial(True, 0.0, -50.0, 1.0, 0.1)
            bad.update_after_trial(True, -1.0, -50.0, 1.0, 0.1)
        assert good.sampling_weight > neutral.sampling_weight > bad.sampling_weight
        assert good.lifetime_return == 10.0
        assert bad.lifetime_return == -10.0
        # An accepted label is not a return measurement, either.
        assert good.lifetime_accepts == 0
        assert bad.lifetime_accepts == 10

    def test_recent_delta_changes_preference_even_if_lifetime_return_matches(self):
        improving, worsening = [Seat(POSITION, "connect") for _ in range(2)]
        for delta in (-1.0, -1.0, 1.0, 1.0):
            improving.update_after_trial(True, delta, 0.0, 0.0, 0.0)
            worsening.update_after_trial(True, -delta, 0.0, 0.0, 0.0)
        assert improving.lifetime_return == worsening.lifetime_return == 0.0
        assert improving.recent_avg_delta > worsening.recent_avg_delta
        assert improving.sampling_weight > worsening.sampling_weight

    def test_neutral_bonus_depends_on_return_sample_count_not_activity(self):
        seat = Seat(POSITION, "connect")
        weights = []
        for index in range(100):
            seat.update_after_trial(True, 0.0, 10000.0, 0.0, 0.0)
            if index in (0, 9, 99):
                weights.append(seat.sampling_weight)
        assert weights == pytest.approx([0.6, 0.52, 0.502])
        assert seat.lifetime_return == 0.0
        assert seat.return_samples == 100

    def test_negative_return_keeps_a_positive_floor(self):
        seat = Seat(POSITION, "disconnect")
        for _ in range(100):
            seat.update_after_trial(False, -1000.0, 1000.0, 0.0, 1.0)
        assert seat.sampling_weight == 0.01


class TestSeatRegistry:
    def test_get_or_create_is_idempotent(self):
        registry = SeatRegistry(seed=42)
        seat = registry.get_or_create_seat(POSITION, "connect")
        assert registry.get_or_create_seat(POSITION, "other") is seat
        assert seat.family == "connect"
        assert len(registry.seats) == 1
        assert registry._total_trials == 0

    def test_defensive_trial_creation_and_delta_scale(self):
        registry = SeatRegistry(seed=42)
        registry.update_seat_after_trial(POSITION, True, 0.5, 9999.0, 1.0, 0.2)
        seat = registry.seats[POSITION]
        assert seat.family == "unknown"
        assert seat.lifetime_trials == seat.return_samples == registry._total_trials == 1
        assert seat.lifetime_return == 0.5
        assert registry._delta_scale == pytest.approx(0.025)
        registry.update_seat_after_trial(POSITION, False, -0.2, -9999.0, 1.0, 0.2)
        assert registry._delta_scale == pytest.approx(0.95 * 0.025 + 0.05 * 0.2)
        assert seat.lifetime_return == pytest.approx(0.3)
        assert seat.lifetime_credit == 0.0
        assert seat.lifetime_abs_credit == 19998.0

    @pytest.mark.parametrize("credit", [-10000.0, 0.0, 10000.0])
    def test_on_the_job_credit_does_not_change_proposal_value(self, credit):
        registry = SeatRegistry(seed=42)
        registry.update_seat_after_trial(POSITION, True, 0.0, 0.0, 0.0, 0.0)
        before = registry.to_dict()
        for _ in range(5):
            registry.add_lifetime_credit(POSITION, credit)
        after = registry.to_dict()
        key = str(POSITION)
        assert after["seats"][key]["lifetime_credit"] == 5 * credit
        assert after["seats"][key]["lifetime_abs_credit"] == 5 * abs(credit)
        for field in ("lifetime_credit", "lifetime_abs_credit"):
            after["seats"][key][field] = before["seats"][key][field]
        assert after == before  # Includes weight, return counts, scale and RNG.

    def test_activity_does_not_allocate_unknown_positions(self):
        registry = SeatRegistry()
        registry.add_lifetime_credit(POSITION, 1000.0)
        assert registry.seats == {}
        assert registry._total_trials == 0
        assert registry._delta_scale == 0.0

    def test_delta_scale_and_weights_ignore_raw_gradient_stream(self):
        a, b = SeatRegistry(), SeatRegistry()
        for delta in (0.0, 0.02, -0.01, 0.04, -0.03):
            a.update_seat_after_trial(POSITION, True, delta, -10000.0, 0.0, 0.0)
            b.update_seat_after_trial(POSITION, True, delta, 10000.0, 0.0, 0.0)
            a.add_lifetime_credit(POSITION, -999.0)
            assert a._delta_scale == b._delta_scale
            assert a.seats[POSITION].sampling_weight == b.seats[POSITION].sampling_weight

    def test_normalization_tracks_the_actual_return_scale(self):
        a, b = SeatRegistry(), SeatRegistry()
        for delta in (0.0, 0.02, -0.01, 0.04, -0.03):
            a.update_seat_after_trial(POSITION, True, delta, 1000.0, 0.0, 0.0)
            b.update_seat_after_trial(POSITION, True, delta * 1e-9, -1.0, 0.0, 0.0)
            assert b._delta_scale == pytest.approx(a._delta_scale * 1e-9, rel=1e-12, abs=0)
            assert a.seats[POSITION].sampling_weight == pytest.approx(b.seats[POSITION].sampling_weight)

    def test_sampling_allocates_only_the_chosen_position(self, monkeypatch):
        registry = SeatRegistry()
        candidates = [("connect", 0, uid) for uid in range(1000)]
        calls = []
        original = registry.get_or_create_seat

        def record(position, family):
            calls.append((position, family))
            return original(position, family)

        monkeypatch.setattr(registry, "get_or_create_seat", record)
        chosen = registry.sample_position_by_weight(candidates, "connect", unit=0.4325)
        assert chosen == candidates[432]
        assert calls == [(chosen, "connect")]
        assert list(registry.seats) == [chosen]
        assert registry.seats[chosen].lifetime_trials == 0

    def test_all_untried_positions_have_weight_one(self):
        registry = SeatRegistry()
        candidates = [("connect", 0, 1), ("connect", 0, 2)]
        seat = registry.get_or_create_seat(candidates[0], "connect")
        seat.sampling_weight = 1000.0  # No trials: this must not bias selection.
        assert registry.sample_position_by_weight(candidates, unit=0.49) == candidates[0]
        assert registry.sample_position_by_weight(candidates, unit=0.51) == candidates[1]

    def test_exact_mixed_probabilities_and_family_labels(self):
        registry = SeatRegistry()
        candidates = [("parameter", "nodes", uid, "bias") for uid in range(3)]
        for position, weight in zip(candidates, (1.0, 3.0, 6.0)):
            seat = registry.get_or_create_seat(position, "old_label")
            seat.lifetime_trials = 1
            seat.sampling_weight = weight
        # eps=.3 -> p=(.17, .31, .52). No candidate is filtered by its label.
        for unit, expected in ((0.169, 0), (0.171, 1), (0.479, 1), (0.481, 2), (0.999, 2)):
            assert registry.sample_position_by_weight(
                candidates, "parameter", unit=unit, exploration=0.3) == candidates[expected]
        assert all(seat.family == "parameter" for seat in registry.seats.values())

    def test_family_filter_only_relabels_selected_seat(self):
        registry = SeatRegistry()
        candidates = [("connect", 0, 1), ("disconnect", 0, 1)]
        first = registry.get_or_create_seat(candidates[0], "connect")
        second = registry.get_or_create_seat(candidates[1], "disconnect")
        assert registry.sample_position_by_weight(candidates, "connect", unit=0.75) == candidates[1]
        assert first.family == second.family == "connect"
        second.family = "other"
        registry.sample_position_by_weight(candidates, "new_label", unit=0.25)
        assert first.family == "new_label"
        assert second.family == "other"  # Unselected seats are not relabeled.

    def test_full_support_even_for_zero_weight_and_mismatched_families(self):
        registry = SeatRegistry()
        candidates = [("connect", 0, uid) for uid in range(4)]
        for position, weight in zip(candidates, (0.0, 1000.0, 0.0, 0.0)):
            seat = registry.get_or_create_seat(position, "unrelated")
            seat.lifetime_trials = 1
            seat.sampling_weight = weight
        units = (0.025, 0.475, 0.925, 0.975)  # p=(.05, .85, .05, .05).
        assert [registry.sample_position_by_weight(
            candidates, "connect", unit=unit, exploration=0.2) for unit in units] == candidates
        # eps=1 is uniform irrespective of the same extreme weights.
        assert [registry.sample_position_by_weight(
            candidates, unit=(i + 0.5) / 4, exploration=1.0) for i in range(4)] == candidates

    def test_all_zero_weights_have_a_uniform_fallback(self):
        registry = SeatRegistry()
        candidates = [("connect", 0, uid) for uid in range(2)]
        for position in candidates:
            seat = registry.get_or_create_seat(position, "connect")
            seat.lifetime_trials = 1
            seat.sampling_weight = 0.0
        assert registry.sample_position_by_weight(candidates, unit=0.25) == candidates[0]
        assert registry.sample_position_by_weight(candidates, unit=0.75) == candidates[1]

    def test_supplied_unit_does_not_advance_rng(self):
        registry = SeatRegistry(seed=17)
        candidates = [("connect", 0, uid) for uid in range(4)]
        state = copy.deepcopy(registry._rng.bit_generator.state)
        assert registry.sample_position_by_weight(candidates, unit=0.625) == candidates[2]
        assert registry._rng.bit_generator.state == state
        control = np.random.default_rng(17)
        expected_index = int(control.random() * len(candidates))
        assert registry.sample_position_by_weight(candidates) == candidates[expected_index]
        assert registry._rng.bit_generator.state == control.bit_generator.state

    @pytest.mark.parametrize("kwargs", [
        {"unit": -0.1}, {"unit": 1.0}, {"unit": float("nan")},
        {"exploration": -0.1}, {"exploration": 1.1}, {"exploration": float("nan")},
    ])
    def test_invalid_draw_arguments_do_not_allocate_or_advance_rng(self, kwargs):
        registry = SeatRegistry()
        before = registry.to_dict()
        with pytest.raises(ValueError):
            registry.sample_position_by_weight([POSITION], **kwargs)
        assert registry.to_dict() == before

    def test_empty_candidates_raise(self):
        with pytest.raises(ValueError, match="candidate_positions cannot be empty"):
            SeatRegistry().sample_position_by_weight([])

    def test_nonfinite_delta_does_not_record_a_trial(self):
        registry = SeatRegistry()
        before = registry.to_dict()
        with pytest.raises(ValueError, match="trial delta must be finite"):
            registry.update_seat_after_trial(POSITION, True, float("nan"), 0.0, 0.0, 0.0)
        assert registry.to_dict() == before


class TestSeatPersistenceAndAnalysis:
    def test_restore_preserves_returns_and_rng_continuation(self):
        registry = SeatRegistry(seed=17)
        candidates = [POSITION, ("disconnect", 3, 7)]
        for position, delta in zip(candidates, (0.5, -0.5)):
            registry.update_seat_after_trial(position, True, delta, -10.0, 1.0, 0.2)
        registry.sample_position_by_weight(candidates)
        restored = SeatRegistry.from_dict(json.loads(json.dumps(registry.to_dict())))
        assert restored.to_dict() == registry.to_dict()
        for _ in range(10):
            assert restored.sample_position_by_weight(candidates) == registry.sample_position_by_weight(candidates)
        assert restored.to_dict() == registry.to_dict()

    @pytest.mark.parametrize("has_abs_credit", [False, True])
    def test_actual_legacy_shape_loads_without_fabricating_return_history(self, has_abs_credit):
        legacy_position = (3, 7, "edge")
        seat_data = {
            "position": list(legacy_position), "family": "connect",
            "lifetime_trials": 8, "lifetime_accepts": 5, "lifetime_credit": 40.0,
            "lifetime_r_eff": 9.0, "lifetime_error": 2.0,
            "recent_window_size": 32, "recent_trials": 8, "recent_accepts": 5,
            "recent_avg_delta": 0.125, "sampling_weight": 1.099,
        }
        if has_abs_credit:
            seat_data["lifetime_abs_credit"] = 70.0
        legacy = {
            "seed": 7, "rng_state": np.random.default_rng(7).bit_generator.state,
            "total_trials": 8, "credit_scale": 100.0,
            "seats": {str(legacy_position): seat_data},
        }
        registry = SeatRegistry.from_dict(json.loads(json.dumps(legacy)))
        seat = registry.seats[legacy_position]
        assert POSITION not in registry.seats  # No guessed index -> UID migration.
        assert seat.lifetime_trials == 8
        assert seat.lifetime_accepts == 5
        assert seat.lifetime_credit == 40.0
        assert seat.lifetime_abs_credit == (70.0 if has_abs_credit else 0.0)
        assert seat.recent_avg_delta == 0.125  # Genuine old EMA is preserved.
        assert seat.lifetime_return == 0.0
        assert seat.return_samples == 0
        assert seat.sampling_weight == 1.0  # Old gradient-derived weight is invalid.
        assert registry._delta_scale == 0.0
        restored = SeatRegistry.from_dict(json.loads(json.dumps(registry.to_dict())))
        assert restored.to_dict() == registry.to_dict()
        restored.update_seat_after_trial(legacy_position, False, -0.2, 1000.0, 0.0, 0.0)
        updated = restored.seats[legacy_position]
        assert updated.lifetime_trials == 9
        assert updated.return_samples == 1
        assert updated.lifetime_return == -0.2
        assert restored._delta_scale == pytest.approx(0.01)

    def test_top_seats_sort_by_returns_not_raw_gradients(self):
        registry = SeatRegistry()
        for uid in range(10):
            seat = registry.get_or_create_seat(("connect", uid, uid + 1), "connect")
            delta = (uid - 5) / 10
            for _ in range(3):
                seat.update_after_trial(True, delta, -100.0 * delta, 1.0, 0.1)
        top = registry.get_top_seats(top_k=3)
        assert [seat.position for seat in top] == [("connect", uid, uid + 1) for uid in (9, 8, 7)]
        assert all(seat.lifetime_return > 0 and seat.lifetime_credit < 0 for seat in top)

    def test_family_and_weight_statistics(self):
        registry = SeatRegistry()
        weights = [0.5, 1.0, 1.5, 2.0, 10.0]
        for uid, weight in enumerate(weights):
            seat = registry.get_or_create_seat(("connect", uid, uid + 1), "connect")
            seat.sampling_weight = weight
        family = registry.get_family_stats()["connect"]
        assert family["count"] == 5
        assert family["avg_weight"] == pytest.approx(np.mean(weights))
        assert family["std_weight"] == pytest.approx(np.std(weights))
        distribution = registry.get_weight_distribution()
        assert distribution["count"] == 5
        assert distribution["mean"] == pytest.approx(np.mean(weights))
        assert distribution["min"] == 0.5
        assert distribution["max"] == 10.0
        assert distribution["p50"] == 1.5
        assert distribution["p99"] == pytest.approx(9.68)

    def test_empty_registry_statistics(self):
        registry = SeatRegistry()
        assert registry.get_family_stats() == {}
        assert registry.get_top_seats() == []
        assert all(value == 0 for value in registry.get_weight_distribution().values())
        assert registry.memory_estimate_mb() == 0.0

    def test_memory_estimate_scales_with_allocated_seats(self):
        registry = SeatRegistry()
        registry.get_or_create_seat(POSITION, "connect")
        per_seat = registry.memory_estimate_mb()
        registry.get_or_create_seat(("disconnect", 3, 7), "disconnect")
        assert registry.memory_estimate_mb() == 2 * per_seat
