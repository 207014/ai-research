"""Run a single-model continuous-stream experiment for the inverse-entropy field."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from inverse_entropy_field import FieldConfig, InverseEntropyField


LABELS = (
    "greet",
    "weather_sunny",
    "weather_cloudy",
    "tool_open",
    "tool_open_ack",
    "correction_ack",
    "sky_blue",
    "task_done",
)
LABEL_TO_INDEX = {name: index for index, name in enumerate(LABELS)}
ENVIRONMENT_RESPONSES = (
    "系统回执：收到问候。",
    "环境回执：天气晴朗。",
    "环境回执：天气多云。",
    "工具回执：门已打开。",
    "工具回执：开门结果已确认。",
    "交互回执：已收到用户纠正。",
    "环境回执：天空呈蓝色。",
    "任务回执：操作已经完成。",
)


@dataclass(frozen=True)
class ExperimentConfig:
    steps: int = 8400
    event_hold_steps: int = 12
    seeds: tuple[int, ...] = (0, 1, 2)
    record_every: int = 1
    output_dir: str = "artifacts"
    weather_drift_center: float = 0.58
    weather_drift_width: float = 0.09
    action_feedback_gain: float = 0.18


@dataclass(frozen=True)
class StreamEvent:
    prompt: str
    label_before: str
    label_after: str
    transition_weight: float
    retention_probe: float


EVENTS = (
    StreamEvent("用户：你好。请简短回应。", "greet", "greet", 0.0, 1.0),
    StreamEvent("用户：北京天气怎么样？", "weather_sunny", "weather_cloudy", 1.0, 0.0),
    StreamEvent("工具状态：门关闭。任务：打开门。", "tool_open", "tool_open", 0.0, 1.0),
    StreamEvent("工具回执：门已经打开。", "tool_open_ack", "tool_open_ack", 0.0, 1.0),
    StreamEvent("用户纠正：天气不是晴天，是多云。", "correction_ack", "correction_ack", 0.0, 0.0),
    StreamEvent("用户：天空是什么颜色？", "sky_blue", "sky_blue", 0.0, 1.0),
    StreamEvent("任务进展：开门步骤已经完成。", "task_done", "task_done", 0.0, 1.0),
)


def fixed_char_ngram_features(text: str, dimension: int) -> np.ndarray:
    """Deterministic signed Unicode n-gram hashing with relative positions."""
    features = np.zeros(dimension, dtype=np.float64)
    for width in (1, 2, 3, 4):
        for start in range(max(len(text) - width + 1, 0)):
            relative_position = len(text) - start - width
            gram = bytes((width,)) + b"".join(
                ord(character).to_bytes(4, "little")
                for character in text[start : start + width]
            )
            gram += relative_position.to_bytes(4, "little")
            digest = hashlib.blake2b(gram, digest_size=8, person=b"InvEntropy").digest()
            value = int.from_bytes(digest, "little", signed=False)
            index = value % dimension
            sign = 1.0 - 2.0 * float((value >> 63) & 1)
            features[index] += sign / width
    norm = float(np.linalg.norm(features))
    return features / np.sqrt(norm * norm + 1.0e-24)


def _one_hot(label: str) -> np.ndarray:
    value = np.zeros(len(LABELS), dtype=np.float64)
    value[LABEL_TO_INDEX[label]] = 1.0
    return value


def _normalise(value: np.ndarray) -> np.ndarray:
    return value / np.sqrt(float(value @ value) + 1.0e-24)


def _cross_entropy(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(-np.sum(target * np.log(np.maximum(prediction, 1.0e-12))))


def _weather_mix(time_fraction: float, config: ExperimentConfig) -> float:
    return float(
        0.5
        + 0.5
        * np.tanh(
            (time_fraction - config.weather_drift_center)
            / np.sqrt(config.weather_drift_width**2 + 1.0e-18)
        )
    )


def _event_target(event: StreamEvent, transition: float) -> np.ndarray:
    before = _one_hot(event.label_before)
    after = _one_hot(event.label_after)
    weight = transition * event.transition_weight
    return (1.0 - weight) * before + weight * after


def _fixed_delay(values: np.ndarray, delay_steps: int) -> np.ndarray:
    """Shift a continuous target stream by a fixed number of integration steps."""
    delayed = np.zeros_like(values)
    if len(values) > delay_steps:
        delayed[delay_steps:] = values[:-delay_steps]
    return delayed


def run_seed(seed: int, experiment: ExperimentConfig, field_config: FieldConfig) -> dict[str, object]:
    field = InverseEntropyField(field_config, seed=seed)
    text_features = np.stack(
        [fixed_char_ngram_features(event.prompt, field.input_dim) for event in EVENTS]
    )
    environment_response = np.stack(
        [
            fixed_char_ngram_features(text, field.input_dim)
            for text in ENVIRONMENT_RESPONSES
        ],
        axis=1,
    )
    response_history = np.zeros(
        (field.config.delay_steps, field.input_dim), dtype=np.float64
    )
    response_cursor = 0
    late_start = int(experiment.steps * 0.80)
    late_state_sum = np.zeros((len(EVENTS), field.state_dim), dtype=np.float64)
    late_centered_state_sum = np.zeros((len(EVENTS), field.state_dim), dtype=np.float64)
    late_state_count = np.zeros(len(EVENTS), dtype=np.float64)
    rows: list[dict[str, float | str]] = []

    event_indices = np.asarray(
        [
            (time_index // experiment.event_hold_steps) % len(EVENTS)
            for time_index in range(experiment.steps)
        ],
        dtype=np.int64,
    )
    transitions = np.asarray(
        [
            _weather_mix(time_index / max(experiment.steps - 1, 1), experiment)
            for time_index in range(experiment.steps)
        ],
        dtype=np.float64,
    )
    target_stream = np.stack(
        [
            _event_target(EVENTS[event_index], transition)
            for event_index, transition in zip(event_indices, transitions)
        ]
    )
    feedback_stream = _fixed_delay(target_stream, field.config.delay_steps)

    for time_index in range(experiment.steps):
        event_index = int(event_indices[time_index])
        event = EVENTS[event_index]
        transition = float(transitions[time_index])
        target = target_stream[time_index]
        input_feature = _normalise(
            text_features[event_index]
            + experiment.action_feedback_gain * response_history[response_cursor]
        )
        field.step(input_feature, feedback_stream[time_index])
        current_metrics = field.metrics()
        if time_index >= late_start:
            late_state_sum[event_index] += field.s
            late_centered_state_sum[event_index] += field.s - field.state_mean
            late_state_count[event_index] += 1.0
        prediction = field.last_action.copy()
        sampled_index = field.last_token
        response_history[response_cursor] = environment_response[:, sampled_index]
        response_cursor = (response_cursor + 1) % field.config.delay_steps
        target_index = int(np.argmax(target))
        probe_loss = _cross_entropy(target, prediction)
        if time_index % experiment.record_every == 0:
            rows.append(
                {
                    "step": float(time_index),
                    "event_index": float(event_index),
                    "event_prompt": event.prompt,
                    "target_label": LABELS[target_index],
                    "sampled_label": LABELS[sampled_index],
                    "sample_match": float(sampled_index == target_index),
                    "probe_loss": probe_loss,
                    "target_probability": float(prediction @ target),
                    "transition": transition,
                    "retention_probe": event.retention_probe,
                    **current_metrics,
                }
            )

    columns = {
        name: np.asarray([row[name] for row in rows], dtype=np.float64)
        for name in rows[0]
        if isinstance(rows[0][name], (int, float))
    }
    early_end = max(int(experiment.steps * 0.10), 1)
    unchanged_probe_mask = (columns["retention_probe"] > 0.5) & (columns["step"] >= late_start)
    weather_mask = columns["event_index"] == 1.0
    weather_early_mask = weather_mask & (columns["transition"] < 0.10)
    weather_late_mask = weather_mask & (columns["transition"] > 0.90)
    field_norms = np.column_stack(
        [columns[name] for name in ("k_norm", "w_norm", "p_norm", "q_norm", "a_norm", "g_norm", "r_norm")]
    )
    numeric_values = np.column_stack(list(columns.values()))
    late_state_means = late_state_sum / late_state_count[:, None]
    late_state_means /= np.sqrt(
        np.sum(late_state_means * late_state_means, axis=1, keepdims=True)
        + field.config.epsilon
    )
    late_centered_state_means = late_centered_state_sum / late_state_count[:, None]
    late_centered_state_means /= np.sqrt(
        np.sum(late_centered_state_means * late_centered_state_means, axis=1, keepdims=True)
        + field.config.epsilon
    )
    state_cosine = late_state_means @ late_state_means.T
    centered_state_cosine = late_centered_state_means @ late_centered_state_means.T
    off_diagonal = ~np.eye(len(EVENTS), dtype=bool)
    input_cosine = text_features @ text_features.T
    input_cosine_off_diagonal = input_cosine[off_diagonal]
    state_cosine_off_diagonal = state_cosine[off_diagonal]
    centered_state_cosine_off_diagonal = centered_state_cosine[off_diagonal]
    late_event_metrics = {
        LABELS[index]: {
            "loss": float(np.mean(columns["probe_loss"][(columns["event_index"] == index) & (columns["step"] >= late_start)])),
            "target_probability": float(np.mean(columns["target_probability"][(columns["event_index"] == index) & (columns["step"] >= late_start)])),
            "sample_match": float(np.mean(columns["sample_match"][(columns["event_index"] == index) & (columns["step"] >= late_start)])),
        }
        for index in range(len(EVENTS))
    }
    summary = {
        "seed": seed,
        "steps": experiment.steps,
        "finite": bool(np.isfinite(numeric_values).all()),
        "uniform_baseline_cross_entropy": float(np.log(field.vocab_size)),
        "online_cross_entropy_first10": float(np.mean(columns["probe_loss"][:early_end])),
        "online_cross_entropy_last10": float(np.mean(columns["probe_loss"][-early_end:])),
        "online_cross_entropy_change": float(
            np.mean(columns["probe_loss"][-early_end:])
            - np.mean(columns["probe_loss"][:early_end])
        ),
        "unchanged_probe_loss_late": float(np.mean(columns["probe_loss"][unchanged_probe_mask])),
        "unchanged_probe_target_probability_late": float(
            np.mean(columns["target_probability"][unchanged_probe_mask])
        ),
        "unchanged_probe_sample_match_late": float(np.mean(columns["sample_match"][unchanged_probe_mask])),
        "weather_loss_early": float(np.mean(columns["probe_loss"][weather_early_mask])),
        "weather_loss_late": float(np.mean(columns["probe_loss"][weather_late_mask])),
        "mean_output_entropy": float(np.mean(columns["output_entropy"])),
        "late_output_entropy": float(np.mean(columns["output_entropy"][-early_end:])),
        "effective_dimension_mean": float(np.mean(columns["effective_dimension"])),
        "effective_dimension_late": float(np.mean(columns["effective_dimension"][-early_end:])),
        "effective_dimension_min": float(np.min(columns["effective_dimension"])),
        "state_energy_max": float(np.max(columns["state_energy"])),
        "field_norm_max": float(np.max(field_norms)),
        "soft_topology_mean": float(np.mean(columns["soft_topology_mean"])),
        "late_soft_topology_mean": float(np.mean(columns["soft_topology_mean"][-early_end:])),
        "max_prompt_cosine": float(np.max(input_cosine_off_diagonal)),
        "max_late_event_state_cosine": float(np.max(state_cosine_off_diagonal)),
        "mean_late_event_state_cosine": float(np.mean(state_cosine_off_diagonal)),
        "max_late_centered_event_state_cosine": float(
            np.max(centered_state_cosine_off_diagonal)
        ),
        "mean_late_centered_event_state_cosine": float(
            np.mean(centered_state_cosine_off_diagonal)
        ),
        "late_event_metrics": late_event_metrics,
        "self_model_energy_first10": float(np.mean(columns["self_model_energy"][:early_end])),
        "self_model_energy_last10": float(np.mean(columns["self_model_energy"][-early_end:])),
    }
    return {"summary": summary, "rows": rows, "field_config": field.config_dict()}


def _write_trace(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_trace(path: Path, rows: list[dict[str, float | str]]) -> None:
    numeric = {
        name: np.asarray([row[name] for row in rows], dtype=np.float64)
        for name in rows[0]
        if isinstance(rows[0][name], (int, float))
    }
    figure, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
    axes[0].plot(numeric["step"], numeric["probe_loss"], alpha=0.24, label="online cross-entropy")
    axes[0].plot(numeric["step"], numeric["action_energy"], alpha=0.7, label="delayed action mismatch")
    axes[0].set_ylabel("behavior loss")
    axes[0].legend()
    axes[1].plot(numeric["step"], numeric["effective_dimension"], label="state participation ratio")
    axes[1].plot(numeric["step"], numeric["output_entropy"], label="output entropy")
    axes[1].set_ylabel("organization")
    axes[1].legend()
    axes[2].plot(numeric["step"], numeric["self_model_energy"], label="self-model residual")
    axes[2].plot(numeric["step"], numeric["soft_topology_mean"], label="soft-topology change")
    axes[2].set_ylabel("self / structure")
    axes[2].legend()
    axes[3].plot(numeric["step"], numeric["k_norm"], label="K")
    axes[3].plot(numeric["step"], numeric["w_norm"], label="W")
    axes[3].plot(numeric["step"], numeric["g_norm"], label="G topology field")
    axes[3].set_ylabel("field norm")
    axes[3].set_xlabel("fixed Euler integration step")
    axes[3].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main() -> None:
    experiment = ExperimentConfig()
    field_config = FieldConfig(
        vocab_size=len(LABELS),
        input_dim=128,
        state_dim=96,
        target_effective_dimension=16.0,
        open_forcing_gain=0.32,
        structural_gain=0.55,
    )
    output_dir = Path(experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [run_seed(seed, experiment, field_config) for seed in experiment.seeds]
    summaries = [result["summary"] for result in results]
    for result in results:
        seed = int(result["summary"]["seed"])
        _write_trace(output_dir / f"trace_seed_{seed}.csv", result["rows"])
        _plot_trace(output_dir / f"trace_seed_{seed}.png", result["rows"])
    payload = {
        "experiment": asdict(experiment),
        "field": asdict(field_config),
        "stream_events": [asdict(event) for event in EVENTS],
        "summaries": summaries,
        "interpretation": {
            "model_count": 1,
            "pretrained_weights": False,
            "representation": "fixed Unicode character n-gram hashing",
            "stream": "interleaved dialogue, tool command/result, correction, and task progress",
            "weather_correction": "smooth target-distribution drift, not a model stage switch",
            "claim": "small-mechanism experiment only; not natural-language competence or general intelligence",
        },
    }
    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

