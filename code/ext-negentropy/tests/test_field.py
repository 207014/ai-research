from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment import ExperimentConfig, _event_target, _weather_mix, fixed_char_ngram_features, EVENTS  # noqa: E402
from inverse_entropy_field import FieldConfig, InverseEntropyField  # noqa: E402


def test_fixed_step_has_no_conditional_control_flow() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(InverseEntropyField.step)))
    forbidden = (ast.If, ast.IfExp, ast.Match, ast.Try, ast.BoolOp)
    assert not [node for node in ast.walk(tree) if isinstance(node, forbidden)]


def test_state_and_fields_change_under_a_continuous_stream() -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, time_scales=(0.5, 2.0, 8.0))
    field = InverseEntropyField(config, seed=11)
    initial_q = field.Q.copy()
    initial_g = field.G.copy()
    initial_r = field.R.copy()
    input_feature = fixed_char_ngram_features("工具状态：门关闭，打开门", config.input_dim)
    target = np.eye(config.vocab_size, dtype=np.float64)[3]
    metrics = []
    for _ in range(240):
        metrics.append(field.step(input_feature, target))
    assert not np.allclose(field.Q, initial_q)
    assert not np.allclose(field.G, initial_g)
    assert not np.allclose(field.R, initial_r)
    assert all(np.isfinite(list(item.values())).all() for item in metrics)


def test_structure_field_has_direct_recurrent_effect_when_baseline_is_zero() -> None:
    config = FieldConfig(
        vocab_size=8,
        input_dim=12,
        state_dim=16,
        open_forcing_gain=0.0,
        open_drive_gain=0.0,
    )
    baseline = InverseEntropyField(config, seed=7)
    structured = InverseEntropyField(config, seed=7)
    for field in (baseline, structured):
        field.W.fill(0.0)
        field.K.fill(0.0)
        field.A.fill(0.0)
        field.s.fill(0.0)
        field.s[0] = 1.0
    structured.G[0, 0] = 2.0
    zero_input = np.zeros(config.input_dim)
    zero_feedback = np.zeros(config.vocab_size)

    baseline.step(zero_input, zero_feedback)
    structured.step(zero_input, zero_feedback)

    assert not np.allclose(baseline.s, structured.s)


def test_single_fixed_association_becomes_behaviorally_available() -> None:
    config = FieldConfig(vocab_size=8, input_dim=48, state_dim=64)
    field = InverseEntropyField(config, seed=0)
    input_feature = fixed_char_ngram_features("用户：你好。请简短回应。", config.input_dim)
    target = np.eye(config.vocab_size, dtype=np.float64)[3]

    for _ in range(500):
        field.step(input_feature, target)

    assert field.last_action[3] > 0.75


def test_delayed_feedback_updates_the_action_state_it_belongs_to() -> None:
    config = FieldConfig(
        vocab_size=8,
        input_dim=12,
        state_dim=16,
        time_scales=(0.5, 2.0, 8.0),
        delay_steps=4,
        tau_feedback=0.05,
        feedback_drive_gain=0.0,
    )
    first = InverseEntropyField(config, seed=23)
    second = InverseEntropyField(config, seed=23)
    input_feature = fixed_char_ngram_features("用户：你好", config.input_dim)
    neutral_feedback = np.full(config.vocab_size, 1.0 / config.vocab_size)
    first_feedback = np.eye(config.vocab_size, dtype=np.float64)[0]
    second_feedback = np.zeros(config.vocab_size, dtype=np.float64)

    for _ in range(config.delay_steps):
        first.step(input_feature, neutral_feedback)
        second.step(input_feature, neutral_feedback)
    assert np.allclose(first.Q, second.Q)

    first.step(input_feature, first_feedback)
    second.step(input_feature, second_feedback)

    assert np.allclose(first.last_action, second.last_action)
    assert not np.allclose(first.Q, second.Q)


def test_initial_feedback_uses_a_continuous_neutral_action_prior() -> None:
    config = FieldConfig(
        vocab_size=8,
        input_dim=12,
        state_dim=16,
        time_scales=(0.5, 2.0, 8.0),
        tau_feedback=0.05,
    )
    first = InverseEntropyField(config, seed=37)
    second = InverseEntropyField(config, seed=37)
    input_feature = fixed_char_ngram_features("用户：你好", config.input_dim)
    neutral_feedback = np.full(config.vocab_size, 1.0 / config.vocab_size)
    first_feedback = np.eye(config.vocab_size, dtype=np.float64)[0]
    second_feedback = np.zeros(config.vocab_size, dtype=np.float64)

    first_metrics = first.step(input_feature, first_feedback)
    second_metrics = second.step(input_feature, second_feedback)

    assert np.allclose(first.last_action, second.last_action)
    assert np.allclose(first.s, second.s)
    assert np.allclose(first.Q, second.Q)
    assert not np.isclose(first_metrics["action_energy"], second_metrics["action_energy"])
    assert not np.allclose(first.y, second.y)


def test_current_context_is_consumed_before_same_step_output() -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, tau_input=0.05)
    first = InverseEntropyField(config, seed=23)
    second = InverseEntropyField(config, seed=23)
    first_input = np.eye(config.input_dim, dtype=np.float64)[0]
    second_input = np.eye(config.input_dim, dtype=np.float64)[1]
    feedback = np.full(config.vocab_size, 1.0 / config.vocab_size)

    first.step(first_input, feedback)
    second.step(second_input, feedback)

    assert not np.array_equal(first.last_action, second.last_action)


def test_continuous_input_context_survives_into_a_later_same_input() -> None:
    config = FieldConfig(
        vocab_size=8,
        input_dim=12,
        state_dim=16,
        tau_input=0.05,
        tau_context=0.50,
        open_forcing_gain=0.0,
        open_drive_gain=0.0,
    )
    first = InverseEntropyField(config, seed=71)
    second = InverseEntropyField(config, seed=71)
    feedback = np.full(config.vocab_size, 1.0 / config.vocab_size)
    first_byte = first.input_codes[:, 0]
    second_byte = second.input_codes[:, 1]
    shared_byte = first.input_codes[:, 2]

    first.step(first_byte, feedback)
    second.step(second_byte, feedback)
    first.step(shared_byte, feedback)
    second.step(shared_byte, feedback)

    assert not np.allclose(first.input_context, second.input_context)
    assert not np.allclose(first.s, second.s)


def test_delayed_feedback_learning_uses_saved_action_state() -> None:
    config = FieldConfig(
        vocab_size=8,
        input_dim=12,
        state_dim=16,
        time_scales=(0.5, 2.0, 8.0),
        delay_steps=2,
        tau_feedback=0.05,
        feedback_drive_gain=0.0,
    )
    first = InverseEntropyField(config, seed=29)
    second = InverseEntropyField(config, seed=29)
    input_feature = fixed_char_ngram_features("用户：你好", config.input_dim)
    neutral_feedback = np.full(config.vocab_size, 1.0 / config.vocab_size)
    first_feedback = np.eye(config.vocab_size, dtype=np.float64)[0]
    second_feedback = np.eye(config.vocab_size, dtype=np.float64)[4]

    first.step(input_feature, neutral_feedback)
    second.step(input_feature, neutral_feedback)
    first.step(input_feature, neutral_feedback)
    second.step(input_feature, neutral_feedback)
    assert np.allclose(first.Q, second.Q)

    first.step(input_feature, first_feedback)
    second.step(input_feature, second_feedback)

    assert np.allclose(first.last_action, second.last_action)
    assert not np.allclose(first.Q, second.Q)


def test_delayed_input_output_plasticity_uses_saved_input() -> None:
    config = FieldConfig(
        vocab_size=8,
        input_dim=12,
        state_dim=16,
        delay_steps=2,
        tau_input=0.05,
        tau_context=0.05,
        tau_feedback=0.05,
        input_drive_gain=0.0,
        feedback_drive_gain=0.0,
        open_forcing_gain=0.0,
        open_drive_gain=0.0,
        lambda_q=0.0,
        eta_q=0.0,
        lambda_output_bias=0.0,
        eta_output_bias=0.0,
        lambda_input_output=0.0,
        eta_input_output=1.0,
    )
    first = InverseEntropyField(config, seed=47)
    second = InverseEntropyField(config, seed=47)
    neutral = np.full(config.vocab_size, 1.0 / config.vocab_size)
    target = np.eye(config.vocab_size, dtype=np.float64)[3]
    first_input = first.input_codes[:, 0]
    second_input = second.input_codes[:, 1]
    shared_input = first.input_codes[:, 2]

    first.step(first_input, neutral)
    second.step(second_input, neutral)
    first.step(shared_input, neutral)
    second.step(shared_input, neutral)
    first.step(shared_input, target)
    second.step(shared_input, target)

    assert not np.allclose(first.B, second.B)


def test_input_prediction_uses_current_input_and_delayed_state() -> None:
    config = FieldConfig(
        vocab_size=8,
        input_dim=12,
        state_dim=16,
        delay_steps=4,
        tau_input=0.05,
    )
    field = InverseEntropyField(config, seed=5)
    feedback = np.zeros(config.vocab_size)
    input_feature = np.zeros(config.input_dim)
    input_feature[0] = 1.0
    field.s[0] = 1.0
    field.P.fill(0.0)
    field.P[0, 0] = 1.0

    metrics = field.step(input_feature, feedback)

    assert metrics["prediction_energy"] < 1.0e-10


def test_late_feedback_updates_conductance_through_saved_eligibility() -> None:
    config = FieldConfig(
        vocab_size=8,
        input_dim=12,
        state_dim=16,
        time_scales=(0.5, 2.0, 8.0),
        delay_steps=2,
        tau_feedback=0.05,
        feedback_drive_gain=0.0,
    )
    first = InverseEntropyField(config, seed=43)
    second = InverseEntropyField(config, seed=43)
    input_feature = fixed_char_ngram_features("工具状态：门关闭", config.input_dim)
    no_feedback = np.zeros(config.vocab_size)
    first_feedback = np.eye(config.vocab_size, dtype=np.float64)[1]
    second_feedback = np.eye(config.vocab_size, dtype=np.float64)[6]

    for _ in range(config.delay_steps):
        first.step(input_feature, no_feedback)
        second.step(input_feature, no_feedback)
    assert np.linalg.norm(first.eligibility_k_history[0]) > 0.0
    assert np.allclose(first.K, second.K)

    first.step(input_feature, first_feedback)
    second.step(input_feature, second_feedback)

    assert not np.allclose(first.K, second.K)


def test_one_seed_replays_and_state_restore_preserves_trajectory() -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, time_scales=(0.5, 2.0, 8.0))
    first = InverseEntropyField(config, seed=19)
    second = InverseEntropyField(config, seed=19)
    input_feature = fixed_char_ngram_features("用户：天空是什么颜色？", config.input_dim)
    target = np.eye(config.vocab_size, dtype=np.float64)[6]
    for _ in range(80):
        metrics_first = first.step(input_feature, target)
        metrics_second = second.step(input_feature, target)
    assert first.last_token == second.last_token
    assert np.allclose(first.s, second.s)
    assert np.allclose(first.G, second.G)
    assert metrics_first == metrics_second

    restored = InverseEntropyField(config, seed=99)
    restored.load_state_dict(first.state_dict())
    next_first = first.step(input_feature, target)
    next_restored = restored.step(input_feature, target)
    assert first.last_token == restored.last_token
    assert np.allclose(first.Q, restored.Q)
    assert next_first == next_restored


def test_frozen_replay_keeps_conductances_but_state_still_evolves() -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, delay_steps=2)
    field = InverseEntropyField(config, seed=41)
    input_feature = fixed_char_ngram_features("冻结重放", config.input_dim)
    feedback = np.eye(config.vocab_size, dtype=np.float64)[2]
    for _ in range(40):
        field.step(input_feature, feedback)
    before = field.parameter_digest()
    state_before = field.s.copy()
    for _ in range(8):
        field.step_frozen(input_feature, feedback)
    assert field.parameter_digest() == before
    assert not np.allclose(field.s, state_before)


def test_checkpoint_reload_preserves_parameter_identity_and_next_step(tmp_path) -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, delay_steps=2)
    field = InverseEntropyField(config, seed=53)
    input_feature = fixed_char_ngram_features("重载后继续", config.input_dim)
    feedback = np.eye(config.vocab_size, dtype=np.float64)[5]
    for _ in range(30):
        field.step(input_feature, feedback)
    path = tmp_path / "field.pkl"
    field.save_checkpoint(path)
    restored = InverseEntropyField.from_checkpoint(path)
    assert restored.parameter_digest() == field.parameter_digest()
    first = field.step_frozen(input_feature, feedback)
    second = restored.step_frozen(input_feature, feedback)
    assert first == second
    assert np.allclose(field.s, restored.s)
    assert np.allclose(field.last_action, restored.last_action)


def test_checkpoint_schema_rejects_pre_context_state(tmp_path) -> None:
    config = FieldConfig(vocab_size=8, input_dim=12, state_dim=16, delay_steps=2)
    field = InverseEntropyField(config, seed=59)
    path = tmp_path / "legacy.pkl"
    field.save_checkpoint(path)
    import pickle

    with path.open("rb") as handle:
        payload = pickle.load(handle)
    payload["schema"] = "inverse-entropy-field-checkpoint/v1"
    payload["state"].pop("input_context")
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)

    try:
        InverseEntropyField.from_checkpoint(path)
    except ValueError as error:
        assert "unsupported" in str(error) or "input-context" in str(error)
    else:
        raise AssertionError("legacy checkpoint must not be accepted as the current field")


def test_corrected_target_changes_smoothly_without_stage_switch() -> None:
    event = EVENTS[1]
    config = ExperimentConfig(steps=1000, weather_drift_center=0.58, weather_drift_width=0.09)
    weights = np.asarray([_weather_mix(t, config) for t in np.linspace(0.0, 1.0, 1001)])
    targets = np.stack([_event_target(event, weight) for weight in weights])
    assert np.all(np.diff(weights) > 0.0)
    assert np.all(np.diff(targets[:, 1]) < 0.0)
    assert np.all(np.diff(targets[:, 2]) > 0.0)
    assert np.allclose(np.sum(targets, axis=1), 1.0)


def test_character_features_are_deterministic_and_text_sensitive() -> None:
    first = fixed_char_ngram_features("用户：你好", 32)
    repeated = fixed_char_ngram_features("用户：你好", 32)
    other = fixed_char_ngram_features("工具状态：门关闭", 32)
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, other)
    assert np.isclose(np.linalg.norm(first), 1.0)

