"""Brain3-derived insight probe for the one-field inverse-entropy model.

The historical Brain3 work separates four shells: frequency, local co-occurrence,
long-range binding, and abstraction.  This experiment measures the first three
without creating a second model.  A binding episode presents a cue, distractor
bytes, and a shared query; the answer at the query is the earlier cue.  Training
uses the same delayed feedback path as the field.  Frozen held-out episodes
withdraw feedback and change the distractor composition, so a positive result
would require evidence to have been internalized rather than copied.

The receipt deliberately calls this an insight *candidate* only when held-out
binding beats chance after feedback withdrawal and all counterfactual cues are
separated.  A local loss decrease or a parameter change alone is not a result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from inverse_entropy_field import FieldConfig, InverseEntropyField


@dataclass(frozen=True)
class InsightConfig:
    vocab_size: int = 16
    input_dim: int = 24
    state_dim: int = 48
    delay_steps: int = 8
    train_episodes: int = 12_000
    heldout_episodes: int = 2_000
    trace_every: int = 100
    seed: int = 7
    output_dir: str = "artifacts/insight_20261028"


@dataclass(frozen=True)
class BindingEpisode:
    cue: int
    distractors: tuple[int, ...]

    def tokens(self, delay_steps: int) -> tuple[int, ...]:
        reset = 0
        query = 11
        end = 12
        # Post-query padding lets the ordinary delayed feedback ring deliver the
        # query target inside this episode. It is data, not a special update.
        return (reset, self.cue, *self.distractors, query, self.cue, end,
                *(reset for _ in range(delay_steps)))


CUES = (1, 2, 3, 4)
DISTRACTORS = (5, 6, 7, 8, 9, 10)
QUERY = 11
NO_FEEDBACK = None


def field_config(config: InsightConfig) -> FieldConfig:
    """Use the current long-stream conductance settings on a small alphabet."""
    return FieldConfig(
        vocab_size=config.vocab_size,
        input_dim=config.input_dim,
        state_dim=config.state_dim,
        time_scales=(1.0, 16.0, 128.0),
        dt=0.05,
        tau_input=0.10,
        tau_context=0.50,
        tau_feedback=0.05,
        tau_readout=16.0,
        delay_steps=config.delay_steps,
        input_drive_gain=4.0,
        lambda_q=0.001,
        eta_q=3.0,
        lambda_output_bias=0.001,
        eta_output_bias=0.35,
        lambda_input_output=0.01,
        eta_input_output=0.10,
        target_effective_dimension=12.0,
        open_forcing_gain=0.24,
        structural_gain=0.45,
    )


def _source_fingerprint() -> str:
    digest = hashlib.sha256()
    for name in ("inverse_entropy_field.py", "insight_experiment.py"):
        path = Path(__file__).with_name(name)
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _feedback_for_step(
    sequence: tuple[int, ...],
    index: int,
    delay_steps: int,
    vocab_size: int,
) -> np.ndarray:
    feedback = np.zeros(vocab_size, dtype=np.float64)
    if index >= delay_steps:
        delayed_target = sequence[index - delay_steps + 1]
        feedback[delayed_target] = 1.0
    return feedback


def advance_episode(
    field: InverseEntropyField,
    episode: BindingEpisode,
    *,
    learning: bool,
    teacher_feedback: bool,
) -> dict[str, Any]:
    """Advance one ordinary token sequence and report its query binding."""
    sequence = episode.tokens(field.config.delay_steps)
    query_probability = 0.0
    query_prediction = -1
    query_target = -1
    surface_losses: list[float] = []
    query_seen = False
    advance = field.step if learning else field.step_frozen
    for index, input_token in enumerate(sequence[:-1]):
        target_token = sequence[index + 1]
        feedback = (
            _feedback_for_step(sequence, index, field.config.delay_steps, field.vocab_size)
            if teacher_feedback else np.zeros(field.vocab_size, dtype=np.float64)
        )
        metrics = advance(field.input_codes[:, input_token], feedback)
        prediction = field.last_action.copy()
        surface_losses.append(-float(np.log(max(float(prediction[target_token]), 1.0e-12))))
        if input_token == QUERY and not query_seen:
            query_seen = True
            query_probability = float(prediction[target_token])
            query_prediction = int(np.argmax(prediction))
            query_target = int(target_token)
    if not query_seen:
        raise AssertionError("binding episode did not contain a query")
    return {
        "query_probability": query_probability,
        "query_prediction": query_prediction,
        "query_target": query_target,
        "query_correct": int(query_prediction == query_target),
        "surface_cross_entropy": float(np.mean(surface_losses)),
        "metrics": field.metrics(),
    }


def _make_train_episode(rng: np.random.Generator, index: int) -> BindingEpisode:
    cue = int(CUES[index % len(CUES)])
    length = int(rng.integers(1, 5))
    distractors = tuple(int(value) for value in rng.choice(DISTRACTORS, size=length, replace=True))
    return BindingEpisode(cue=cue, distractors=distractors)


def _make_heldout_episode(rng: np.random.Generator, index: int) -> BindingEpisode:
    cue = int(CUES[index % len(CUES)])
    # Longer, independently sampled distractor strings are not present in the
    # training length range.  The query and the cue semantics stay fixed.
    distractors = tuple(int(value) for value in rng.choice(DISTRACTORS, size=6, replace=True))
    return BindingEpisode(cue=cue, distractors=distractors)


def _moving_jump(values: list[int], window: int = 200) -> float:
    if len(values) < 2 * window:
        return 0.0
    array = np.asarray(values, dtype=np.float64)
    jumps = np.abs(array[window:] - array[:-window])
    return float(np.max(jumps))


def _counterfactual(field: InverseEntropyField) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for cue in CUES:
        episode = BindingEpisode(cue=cue, distractors=(5, 6, 7, 8, 9, 10))
        reading = advance_episode(field, episode, learning=False, teacher_feedback=False)
        result.append(
            {
                "cue": cue,
                "query_probability": reading["query_probability"],
                "query_prediction": reading["query_prediction"],
                "query_correct": reading["query_correct"],
            }
        )
    return result


def _shell_baselines(
    train_episodes: list[BindingEpisode],
    heldout_episodes: list[BindingEpisode],
    vocab_size: int,
) -> dict[str, float]:
    """Compute the frequency and local-transition rulers for the query.

    The query token is deliberately shared by all episodes.  A shell-1 table
    therefore sees the same query every time and can only return its majority
    cue; it cannot bind the current cue through the distractors.  Reporting
    this floor prevents a model from being credited for a shell-2 result while
    it is still below a trivial local table.
    """
    train_targets = np.asarray([episode.cue for episode in train_episodes], dtype=np.int64)
    heldout_targets = np.asarray([episode.cue for episode in heldout_episodes], dtype=np.int64)
    counts = np.bincount(train_targets, minlength=vocab_size).astype(np.float64)
    probabilities = (counts + 1.0) / float(np.sum(counts) + vocab_size)
    unigram_prediction = int(np.argmax(probabilities))
    shell0_ce = float(-np.log(probabilities[heldout_targets]).mean())

    # The only local predecessor at the query is QUERY itself.  This is the
    # exact shell-1 conditional table for the task, with Laplace smoothing.
    local_counts = counts.copy()
    local_probabilities = (local_counts + 1.0) / float(np.sum(local_counts) + vocab_size)
    shell1_prediction = int(np.argmax(local_probabilities))
    shell1_ce = float(-np.log(local_probabilities[heldout_targets]).mean())
    return {
        "shell0_query_cross_entropy": shell0_ce,
        "shell0_query_top1": float(np.mean(heldout_targets == unigram_prediction)),
        "shell1_query_cross_entropy": shell1_ce,
        "shell1_query_top1": float(np.mean(heldout_targets == shell1_prediction)),
        "shell1_query_majority_token": float(shell1_prediction),
    }


def run(config: InsightConfig) -> dict[str, Any]:
    rng = np.random.default_rng(config.seed)
    model_config = field_config(config)
    field = InverseEntropyField(model_config, seed=config.seed)
    trace: list[dict[str, Any]] = []
    train_query_correct: list[int] = []
    train_surface_loss: list[float] = []
    train_episodes: list[BindingEpisode] = []

    for index in range(config.train_episodes):
        episode = _make_train_episode(rng, index)
        train_episodes.append(episode)
        reading = advance_episode(
            field,
            episode,
            learning=True,
            teacher_feedback=True,
        )
        train_query_correct.append(int(reading["query_correct"]))
        train_surface_loss.append(float(reading["surface_cross_entropy"]))
        if (index + 1) % config.trace_every == 0:
            metrics = reading["metrics"]
            trace.append(
                {
                    "episode": index + 1,
                    "phase": "train",
                    "query_accuracy_window": float(np.mean(train_query_correct[-config.trace_every:])),
                    "surface_cross_entropy_window": float(np.mean(train_surface_loss[-config.trace_every:])),
                    "q_norm": metrics["q_norm"],
                    "b_norm": metrics["b_norm"],
                    "state_energy": metrics["state_energy"],
                    "effective_dimension": metrics["effective_dimension"],
                    "output_entropy": metrics["output_entropy"],
                }
            )

    train_state = field.state_dict()
    train_digest = field.parameter_digest()
    frozen = InverseEntropyField(model_config, seed=config.seed + 1_000_003)
    frozen.load_state_dict(train_state)
    heldout_readings: list[dict[str, Any]] = []
    heldout_episodes: list[BindingEpisode] = []
    for index in range(config.heldout_episodes):
        episode = _make_heldout_episode(rng, index)
        heldout_episodes.append(episode)
        reading = advance_episode(
            frozen,
            episode,
            learning=False,
            teacher_feedback=False,
        )
        heldout_readings.append(reading)
        if (index + 1) % config.trace_every == 0:
            metrics = reading["metrics"]
            trace.append(
                {
                    "episode": config.train_episodes + index + 1,
                    "phase": "frozen_heldout_withdrawn",
                    "query_accuracy_window": float(
                        np.mean([row["query_correct"] for row in heldout_readings[-config.trace_every:]])
                    ),
                    "surface_cross_entropy_window": float(
                        np.mean([row["surface_cross_entropy"] for row in heldout_readings[-config.trace_every:]])
                    ),
                    "q_norm": metrics["q_norm"],
                    "b_norm": metrics["b_norm"],
                    "state_energy": metrics["state_energy"],
                    "effective_dimension": metrics["effective_dimension"],
                    "output_entropy": metrics["output_entropy"],
                }
            )

    heldout_accuracy = float(np.mean([row["query_correct"] for row in heldout_readings]))
    heldout_probability = float(np.mean([row["query_probability"] for row in heldout_readings]))
    shell_baselines = _shell_baselines(train_episodes, heldout_episodes, model_config.vocab_size)
    chance = 1.0 / model_config.vocab_size
    standard_error = float(np.sqrt(chance * (1.0 - chance) / max(config.heldout_episodes, 1)))
    shell1_error = float(
        np.sqrt(
            shell_baselines["shell1_query_top1"]
            * (1.0 - shell_baselines["shell1_query_top1"])
            / max(config.heldout_episodes, 1)
        )
    )
    counterfactual = _counterfactual(frozen)
    counterfactual_separation = len({row["query_prediction"] for row in counterfactual})
    heldout_beats_chance = heldout_accuracy > chance + 2.0 * standard_error
    heldout_beats_shell1 = heldout_accuracy > (
        shell_baselines["shell1_query_top1"] + 2.0 * shell1_error
    )
    candidate_insight = bool(
        heldout_beats_chance
        and heldout_beats_shell1
        and frozen.parameter_digest() == train_digest
        and counterfactual_separation == len(CUES)
    )
    result = {
        "schema": "inverse-entropy-insight-probe/v1",
        "source_fingerprint": _source_fingerprint(),
        "config": asdict(config),
        "field_config": frozen.config_dict(),
        "historical_principles": {
            "shell_0": "token frequency",
            "shell_1": "local co-occurrence",
            "shell_2": "long-range binding whose answer depends on earlier evidence",
            "grokking": "shell 1 can improve invisibly while shell 2 still loses every argmax; an external transition can therefore look sudden",
            "holdout": "unseen distractor compositions separate binding from memorized strings",
            "evidence_withdrawal": "frozen heldout episodes use zero feedback and no parameter updates",
            "counterevidence_gate": "counterfactual cues must produce distinct correct outputs before a candidate insight is named",
        },
        "train": {
            "episodes": config.train_episodes,
            "query_accuracy": float(np.mean(train_query_correct)),
            "surface_cross_entropy": float(np.mean(train_surface_loss)),
            "query_accuracy_last_window": float(np.mean(train_query_correct[-config.trace_every:])),
            "parameter_digest": train_digest,
        },
        "frozen_heldout_withdrawn": {
            "episodes": config.heldout_episodes,
            "query_accuracy": heldout_accuracy,
            "query_probability": heldout_probability,
            "chance": chance,
            "two_standard_error_threshold": chance + 2.0 * standard_error,
            "beats_chance": bool(heldout_beats_chance),
            "beats_shell1": bool(heldout_beats_shell1),
            "parameter_digest": frozen.parameter_digest(),
            "parameter_digest_unchanged": frozen.parameter_digest() == train_digest,
        },
        "shell_baselines": shell_baselines,
        "counterfactual": counterfactual,
        "counterfactual_prediction_separation": counterfactual_separation,
        "max_moving_query_jump": _moving_jump(train_query_correct),
        "final_field_metrics": frozen.metrics(),
        "candidate_insight": candidate_insight,
        "interpretation": (
            "A candidate insight requires frozen heldout binding above chance, "
            "feedback withdrawal, unchanged parameters, and counterfactual separation. "
            "Local surface loss or a sudden train accuracy jump alone is insufficient."
        ),
    }
    return {"result": result, "trace": trace}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the same-field Brain3-derived insight probe")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-episodes", type=int, default=InsightConfig.train_episodes)
    parser.add_argument("--heldout-episodes", type=int, default=InsightConfig.heldout_episodes)
    args = parser.parse_args()
    config = InsightConfig(
        train_episodes=args.train_episodes,
        heldout_episodes=args.heldout_episodes,
        output_dir=args.output_dir or InsightConfig.output_dir,
    )
    payload = run(config)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "insight_result.json").write_text(
        json.dumps(payload["result"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "insight_trace.json").write_text(
        json.dumps(payload["trace"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["result"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
