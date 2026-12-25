"""Objective measurement of whether retained experience changed behaviour.

This module exists because :class:`~xiaomeng.learning.human_learning.HumanLearningEvaluator`
requires ``behavior_change_observed`` and ``restart_recovered`` but no code in
the project derived them: production always passed the ``False`` defaults, so
``LEARNED`` was reachable only when a test asserted it.

The measurement follows the human reference rather than a machine-learning
loss curve.  A person who has learned an action/outcome relation demonstrably

1. **changes what they do** -- stops repeating actions that do nothing and
   favours actions that produce the intended effect;
2. **becomes more accurate** -- their expectation for the same situation
   improves;
3. **remembers** -- after other experiences intervene, they still use the
   relation;
4. **keeps it across sleep** -- a restart does not erase it.

A behaviour shift alone is *not* learning: random drift also changes the
action distribution.  The measurement therefore requires a shift **together
with** either improved prediction error or delayed reuse whose success rate
did not regress.

Everything here is a pure function over immutable episodes that the complete
runtime already persists.  No new sensing, no synthetic data, and no manual
labelling is introduced.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from xiaomeng.episodes.repository import LearningEpisode

# Conservative defaults.  When the data cannot support a conclusion the
# measurement must refuse to claim a change rather than relax its thresholds.
DEFAULT_MIN_SAMPLES = 6
DEFAULT_MIN_DISTANCE = 0.15
DEFAULT_MIN_ERROR_IMPROVEMENT = 0.10
DEFAULT_DRIFT_TOLERANCE = 0.50

# The explicit states of the parameter-level evidence channel.  The channel is
# independent of the selection-shift/verified-success channel above; a missing or
# incomplete parameter evaluation must never be coerced into the numeric 0/False
# that a success-rate threshold could accidentally accept.
PARAMETER_EVIDENCE_NOT_MEASURED = "not_measured"
PARAMETER_EVALUATION_SCHEMA = "dn-parameter-evaluation-v1"
PARAMETER_EVIDENCE_STATES = (
    "missing",
    "unverified",
    "misaligned",
    "no_unseen",
    "count_mismatch",
    "leakage_unmeasured",
    "leakage_detected",
    "not_accepted",
    "measured",
)


def _parameter_artifact_hash(data: Mapping[str, Any]) -> str:
    """Recompute the content hash of a persisted parameter-evaluation artifact.

    The hash covers everything except the ``content_hash`` field itself, so any
    tampering with rows, bindings, or counts changes the recomputed hash.
    """
    canonical = {key: value for key, value in data.items() if key != "content_hash"}
    import hashlib
    import json as _json
    return hashlib.sha256(
        _json.dumps(canonical, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ParameterPredictionEvidence:
    """Verification outcome of an independent parameter-level evaluation.

    **This object cannot be made sufficient by filling in fields.**  Its public
    constructor yields ``state='unverified'`` / ``evidence_sufficient=False``
    regardless of the values supplied; only
    :meth:`verify_persisted` — which actually loads the persisted candidate
    record, recomputes the evaluation report's content hash, checks the
    candidate/manifest/generation/acceptance/leakage bindings, and recomputes the
    raw parameter error from the persisted rows — can reach ``measured``.
    There is no bypass flag.

    States (all non-``measured`` states are ``evidence_sufficient=False``):

    * ``missing``            -- no evaluation was supplied at all;
    * ``unverified``         -- artifacts are absent, unreadable, hash-mismatched
                                or missing a required binding (including "the run
                                report carries no parameter data");
    * ``misaligned``         -- the evaluation is not bound to the expected
                                declared action schema digest;
    * ``no_unseen``          -- zero unseen parameter combinations were measured;
    * ``count_mismatch``     -- declared counts contradict the raw rows;
    * ``leakage_unmeasured`` -- leakage was not measured (``None``);
    * ``leakage_detected``   -- leakage was measured and detected (``True``);
    * ``not_accepted``       -- the independent evaluation did not pass acceptance;
    * ``measured``           -- every check above passed on persisted artifacts.

    ``parameter_error`` / ``baseline_error`` are **recomputed** sums of the raw
    per-combination rows, never a caller-supplied claim.  Nothing is inferred from
    ``action_key``, generation, node count, or any other incidental identity.
    """

    # Audit outputs (set by the verifier; inert on direct construction).
    parameter_error: float | None = None
    baseline_error: float | None = None
    candidate_ref: str | None = None
    report_hash: str | None = None
    manifest_hash: str | None = None
    generation: str | None = None
    action_schema_digest: str | None = None
    evaluated_combinations: int = 0
    unseen_combinations: int = 0
    reason: str = ""
    # Outcome/proof are init=False: a normal constructor can never assert them.
    _outcome: str = field(default="unverified", init=False, repr=False)
    _verified_hashes: tuple[str, str] | None = field(
        default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("parameter_error", "baseline_error"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number or None")
            object.__setattr__(self, name, float(value))
        for name in ("evaluated_combinations", "unseen_combinations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("candidate_ref", "report_hash", "manifest_hash",
                     "generation", "action_schema_digest"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None")
            if isinstance(value, str):
                object.__setattr__(self, name, value.strip())
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")

    @classmethod
    def _make(cls, outcome: str, **fields: Any) -> "ParameterPredictionEvidence":
        if outcome not in PARAMETER_EVIDENCE_STATES:
            raise ValueError(f"unknown parameter evidence outcome {outcome!r}")
        verified = fields.pop("_verified_hashes", None)
        evidence = cls(**fields)
        object.__setattr__(evidence, "_outcome", outcome)
        object.__setattr__(evidence, "_verified_hashes", verified)
        return evidence

    @property
    def state(self) -> str:
        return self._outcome

    @property
    def evidence_sufficient(self) -> bool:
        """``True`` only after a persisted-artifact verification reached ``measured``."""
        return self._outcome == "measured" and self._verified_hashes is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "evidence_sufficient": self.evidence_sufficient,
            "parameter_error": self.parameter_error,
            "baseline_error": self.baseline_error,
            "candidate_ref": self.candidate_ref,
            "report_hash": self.report_hash,
            "manifest_hash": self.manifest_hash,
            "generation": self.generation,
            "action_schema_digest": self.action_schema_digest,
            "evaluated_combinations": self.evaluated_combinations,
            "unseen_combinations": self.unseen_combinations,
            "verified_run_hash": (None if self._verified_hashes is None
                                  else self._verified_hashes[0]),
            "verified_artifact_hash": (None if self._verified_hashes is None
                                       else self._verified_hashes[1]),
            "reason": self.reason,
        }

    @classmethod
    def verify_persisted(
        cls,
        *,
        candidate_path: Any,
        report_path: Any,
        parameter_evaluation_path: Any | None = None,
        expected_action_schema_digest: str | None = None,
    ) -> "ParameterPredictionEvidence":
        """Verify a parameter-level evaluation against persisted artifacts.

        Reads (1) the persisted candidate record, (2) the persisted evaluation
        report via :func:`load_verified_run` (content hash recomputed and
        enforced), and (3) a persisted parameter-evaluation artifact whose own
        content hash is recomputed and whose ``run_content_hash`` must bind to
        the verified report.  Acceptance passing, leakage explicitly ``False``,
        candidate/manifest/generation bindings, the expected action-schema
        digest, non-empty raw rows, at least one unseen combination, consistent
        counts, and finite non-negative errors are all required.  Any failure
        returns an ``evidence_sufficient=False`` object — never a fabricated pass.

        If the run report itself contains no parameter data (as with the current
        ``EvaluationRun`` schema), pass no ``parameter_evaluation_path`` and the
        channel stays ``unverified``; it is never inferred from other fields.
        """
        from pathlib import Path as _Path

        from xiaomeng.evaluation.runner import EvaluationEvidenceError, load_verified_run

        def fail(outcome: str, reason: str) -> "ParameterPredictionEvidence":
            return cls._make(outcome, reason=reason)

        candidate_path = _Path(candidate_path)
        report_path = _Path(report_path)
        try:
            import json as _json
            candidate = _json.loads(candidate_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return fail("unverified", f"candidate record unreadable: {exc}")
        if not isinstance(candidate, dict):
            return fail("unverified", "candidate record is not an object")
        candidate_id = candidate.get("candidate_id")
        lineage = candidate.get("lineage")
        params = lineage.get("generation_params") if isinstance(lineage, dict) else None
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            return fail("unverified", "candidate record has no candidate_id")
        if not isinstance(params, dict):
            return fail("unverified", "candidate has no lineage.generation_params binding")
        persisted_manifest = params.get("manifest_hash")
        persisted_generation = params.get("generation")
        if not isinstance(persisted_manifest, str) or not persisted_manifest.strip():
            return fail("unverified", "candidate has no persisted manifest_hash binding")
        if not isinstance(persisted_generation, str) or not persisted_generation.strip():
            return fail("unverified", "candidate has no persisted generation binding")

        try:
            run = load_verified_run(report_path)
        except EvaluationEvidenceError as exc:
            return fail("unverified", f"evaluation report failed integrity verification: {exc}")
        if run.candidate_id != candidate_id:
            return fail("unverified", "evaluation report candidate_id does not match the candidate")
        if run.manifest_hash != persisted_manifest:
            return fail("unverified", "evaluation report manifest does not bind to the candidate")
        if run.generation != persisted_generation:
            return fail("unverified", "evaluation generation does not bind to the candidate")
        if run.acceptance_passed is not True:
            return fail("not_accepted", "evaluation report has no passing acceptance verdict")
        if run.leakage_detected is None:
            return fail("leakage_unmeasured", "evaluation report leakage was not measured")
        if run.leakage_detected is True:
            return fail("leakage_detected", "evaluation report detected leakage")

        if parameter_evaluation_path is None:
            return fail(
                "unverified",
                "no persisted parameter-evaluation artifact was supplied; the verified "
                "run report carries no parameter data, so the parameter channel cannot "
                "be verified and stays insufficient")

        artifact_path = _Path(parameter_evaluation_path)
        try:
            import json as _json
            artifact = _json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return fail("unverified", f"parameter evaluation artifact unreadable: {exc}")
        if not isinstance(artifact, dict):
            return fail("unverified", "parameter evaluation artifact is not an object")
        stored_hash = artifact.get("content_hash")
        if not isinstance(stored_hash, str) or stored_hash != _parameter_artifact_hash(artifact):
            return fail("unverified", "parameter evaluation content hash mismatch")
        if artifact.get("schema") != PARAMETER_EVALUATION_SCHEMA:
            return fail("unverified", "unknown parameter evaluation artifact schema")
        if artifact.get("candidate_id") != candidate_id:
            return fail("unverified", "artifact candidate_id does not bind to the candidate")
        if artifact.get("manifest_hash") != persisted_manifest:
            return fail("unverified", "artifact manifest does not bind to the candidate")
        if artifact.get("generation") != persisted_generation:
            return fail("unverified", "artifact generation does not bind to the candidate")
        if artifact.get("run_content_hash") != run.content_hash:
            return fail("unverified", "artifact is not bound to this verified evaluation run")
        if artifact.get("acceptance_passed") is not True:
            return fail("not_accepted", "artifact acceptance verdict did not pass")
        if artifact.get("leakage_detected") is None:
            return fail("leakage_unmeasured", "artifact leakage was not measured")
        if artifact.get("leakage_detected") is not False:
            return fail("leakage_detected", "artifact detected leakage")
        artifact_schema = artifact.get("action_schema_digest")
        if expected_action_schema_digest is None:
            return fail(
                "misaligned",
                "no expected action schema digest was supplied; alignment cannot be verified")
        if artifact_schema != expected_action_schema_digest:
            return fail("misaligned", "artifact action schema digest does not match the expected contract")

        rows = artifact.get("rows")
        if not isinstance(rows, list) or not rows:
            return fail("unverified", "artifact has no raw parameter-evaluation rows")
        parameter_total = 0.0
        baseline_total = 0.0
        unseen_count = 0
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                return fail("unverified", f"artifact row {index} is not an object")
            for key in ("parameter_error", "baseline_error"):
                value = row.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) \
                        or not math.isfinite(float(value)) or float(value) < 0.0:
                    return fail(
                        "unverified",
                        f"artifact row {index} {key} must be a finite non-negative number")
            flag = row.get("unseen")
            if not isinstance(flag, bool):
                return fail("unverified", f"artifact row {index} unseen must be a boolean")
            parameter_total += float(row["parameter_error"])
            baseline_total += float(row["baseline_error"])
            if flag:
                unseen_count += 1
        if unseen_count < 1:
            return fail("no_unseen", "zero unseen parameter combinations were evaluated")
        declared_evaluated = artifact.get("evaluated_combinations")
        declared_unseen = artifact.get("unseen_combinations")
        if declared_evaluated != len(rows) or declared_unseen != unseen_count:
            return fail(
                "count_mismatch",
                f"declared counts ({declared_evaluated!r}, {declared_unseen!r}) contradict "
                f"the raw rows ({len(rows)}, {unseen_count})")
        return cls._make(
            "measured",
            reason=("persisted candidate + verified evaluation run + hash-bound raw "
                    "parameter rows all verified"),
            parameter_error=parameter_total,
            baseline_error=baseline_total,
            candidate_ref=candidate_id,
            report_hash=run.content_hash,
            manifest_hash=persisted_manifest,
            generation=persisted_generation,
            action_schema_digest=artifact_schema,
            evaluated_combinations=len(rows),
            unseen_combinations=unseen_count,
            _verified_hashes=(run.content_hash, stored_hash),
        )


def not_measured_parameter_evidence(
    reason: str = "no independent parameter-level evaluation was supplied",
) -> ParameterPredictionEvidence:
    """The explicit "not provided" state (``state='missing'``, sufficient False)."""
    return ParameterPredictionEvidence._make("missing", reason=reason)


@dataclass(frozen=True)
class _Window:
    """Immutable summary of one contiguous slice of experience."""

    size: int
    counts: Mapping[str, int]
    verified: int
    total: int

    @property
    def success_rate(self) -> float | None:
        return None if self.total == 0 else self.verified / self.total

    @property
    def action_counts(self) -> tuple[int, ...]:
        """Counts in canonical action-key order (for reporting)."""
        return tuple(self.counts[key] for key in sorted(self.counts))


@dataclass(frozen=True)
class BehaviorEvidence:
    """Measured (never asserted) evidence that experience changed behaviour."""

    early_action_counts: tuple[int, ...]
    late_action_counts: tuple[int, ...]
    action_distribution_distance: float
    delayed_reuse_count: int
    early_success_rate: float | None
    late_success_rate: float | None
    restart_recovered: bool
    behavior_change_observed: bool
    evidence_sufficient: bool
    reason: str
    # Independent parameter-level prediction-error channel.  Defaults describe
    # the "not supplied" state so older persisted/constructed records stay valid
    # and are read as **not measured** (never as a passing numeric 0).
    parameter_evidence_state: str = "missing"
    parameter_prediction_error: float | None = None
    parameter_baseline_error: float | None = None
    parameter_evidence_sufficient: bool = False
    parameter_evidence_reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "early_action_counts": list(self.early_action_counts),
            "late_action_counts": list(self.late_action_counts),
            "action_distribution_distance": self.action_distribution_distance,
            "delayed_reuse_count": self.delayed_reuse_count,
            "early_success_rate": self.early_success_rate,
            "late_success_rate": self.late_success_rate,
            "restart_recovered": self.restart_recovered,
            "behavior_change_observed": self.behavior_change_observed,
            "evidence_sufficient": self.evidence_sufficient,
            "reason": self.reason,
            "parameter_evidence_state": self.parameter_evidence_state,
            "parameter_prediction_error": self.parameter_prediction_error,
            "parameter_baseline_error": self.parameter_baseline_error,
            "parameter_evidence_sufficient": self.parameter_evidence_sufficient,
            "parameter_evidence_reason": self.parameter_evidence_reason,
        }


def _window(episodes: Sequence[LearningEpisode]) -> _Window:
    counts: dict[str, int] = {}
    verified = 0
    for episode in episodes:
        counts[episode.action_key] = counts.get(episode.action_key, 0) + 1
        if episode.verification_status == "VERIFIED":
            verified += 1
    return _Window(len(episodes), counts, verified, len(episodes))


def _distribution_distance(left: _Window, right: _Window) -> float:
    """Normalised L1 distance between two action distributions, in [0, 1].

    The two windows are aligned on the union of observed action keys; an
    action present in only one window contributes its full mass to the
    distance.  Returns 0.0 when either window is empty, so an empty window can
    never be mistaken for a strong change.
    """
    if left.size == 0 or right.size == 0:
        return 0.0
    keys = set(left.counts) | set(right.counts)
    return sum(
        abs(left.counts.get(key, 0) / left.size - right.counts.get(key, 0) / right.size)
        for key in keys
    ) / 2.0


def _success_delta(early: _Window, late: _Window) -> float:
    early_rate = early.success_rate
    late_rate = late.success_rate
    if early_rate is None or late_rate is None:
        return 0.0
    return late_rate - early_rate


def _delayed_reuse(episodes: Sequence[LearningEpisode]) -> int:
    """Verified later reuse of an action after other experience intervened.

    Mirrors the delayed-revisit notion already used by the human-learning
    evaluator, but counts only actions whose later use was independently
    verified.
    """
    count = 0
    last_index: dict[str, int] = {}
    for index, episode in enumerate(episodes):
        if episode.verification_status != "VERIFIED":
            continue
        key = episode.action_key
        previous = last_index.get(key)
        if previous is not None and index - previous > 1:
            count += 1
        last_index[key] = index
    return count


def measure_behavior_evidence(
    episodes: Sequence[LearningEpisode],
    *,
    restart_boundary: int | None = None,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    min_distance: float = DEFAULT_MIN_DISTANCE,
    min_error_improvement: float = DEFAULT_MIN_ERROR_IMPROVEMENT,
    drift_tolerance: float = DEFAULT_DRIFT_TOLERANCE,
    parameter_evidence: ParameterPredictionEvidence | None = None,
) -> BehaviorEvidence:
    """Measure whether retained experience changed later behaviour.

    ``episodes`` must be in observed order (the order the complete runtime
    recorded them).  ``restart_boundary`` is the index at which a restart
    occurred; it is used only to decide whether the subject still showed the
    change *after* the restart, never to weaken the main judgement.

    ``parameter_evidence`` is an **independent, optional** channel carrying the
    parameter-level prediction error measured by a separate evaluation.  It is
    reported verbatim in its own fields and can never upgrade
    ``behavior_change_observed`` or the selection-shift ``evidence_sufficient``
    flag; an absent/incomplete evaluation is recorded as its explicit
    non-measured state (never as numeric 0/False).  Only
    ``ParameterPredictionEvidence.state == 'measured'`` sets
    ``parameter_evidence_sufficient=True``.

    The result is deliberately conservative: insufficient data, a weak
    distribution shift, or a regression in verified success all produce
    ``behavior_change_observed=False`` with a human-readable ``reason``.
    """
    if parameter_evidence is not None \
            and not isinstance(parameter_evidence, ParameterPredictionEvidence):
        raise ValueError(
            "parameter_evidence must be a ParameterPredictionEvidence or None")
    if min_samples < 4:
        raise ValueError("min_samples must be at least 4")
    if not 0.0 < min_distance <= 1.0:
        raise ValueError("min_distance must be within (0, 1]")
    if not 0.0 <= min_error_improvement <= 1.0:
        raise ValueError("min_error_improvement must be within [0, 1]")
    if drift_tolerance < 0.0:
        raise ValueError("drift_tolerance cannot be negative")
    if restart_boundary is not None and not 0 < restart_boundary < len(episodes):
        raise ValueError("restart_boundary must index inside the episode sequence")

    parameter_channel = (parameter_evidence
                         if parameter_evidence is not None
                         else not_measured_parameter_evidence())
    parameter_reason = parameter_channel.reason
    if not parameter_reason:
        parameter_reason = (
            "independent parameter-level prediction error measured"
            if parameter_channel.evidence_sufficient
            else f"parameter evidence not sufficient: state={parameter_channel.state}")
    # Surface measured numbers only when the channel actually verified; an
    # unverified/fabricated object must never leak a numeric error that a
    # threshold could read.
    parameter_fields: dict[str, Any] = {
        "parameter_evidence_state": parameter_channel.state,
        "parameter_prediction_error": (parameter_channel.parameter_error
                                       if parameter_channel.evidence_sufficient else None),
        "parameter_baseline_error": (parameter_channel.baseline_error
                                     if parameter_channel.evidence_sufficient else None),
        "parameter_evidence_sufficient": parameter_channel.evidence_sufficient,
        "parameter_evidence_reason": parameter_reason,
    }

    ordered = tuple(episodes)
    half = len(ordered) // 2
    early = _window(ordered[:half])
    late = _window(ordered[half:])
    distance = _distribution_distance(early, late)
    delayed = _delayed_reuse(ordered)
    delta = _success_delta(early, late)

    # Enough observations on both sides of the split to compare at all.
    sufficient = (
        len(ordered) >= min_samples
        and early.size >= 3
        and late.size >= 3
    )
    if not sufficient:
        return BehaviorEvidence(
            early_action_counts=early.action_counts,
            late_action_counts=late.action_counts,
            action_distribution_distance=distance,
            delayed_reuse_count=delayed,
            early_success_rate=early.success_rate,
            late_success_rate=late.success_rate,
            restart_recovered=False,
            behavior_change_observed=False,
            evidence_sufficient=False,
            reason=(
                f"insufficient experience: {len(ordered)} episodes "
                f"(need >= {min_samples}, with >= 3 on each side)"
            ),
            **parameter_fields,
        )

    shifted = distance >= min_distance
    # Improvement is expressed through the verified outcome rate, which is the
    # only outcome signal the episode record carries.  A regression beyond the
    # drift tolerance vetoes the claim even if the distribution moved.
    improved = delta >= min_error_improvement
    regressed = delta <= -drift_tolerance
    remembered = delayed >= 1 and not regressed

    if regressed:
        observed = False
        reason = (
            f"behaviour drifted without learning: verified success fell by "
            f"{-delta:.3f} (tolerance {drift_tolerance:.2f})"
        )
    elif not shifted:
        observed = False
        reason = (
            f"action distribution barely changed (distance {distance:.3f} "
            f"< {min_distance:.2f})"
        )
    elif improved:
        observed = True
        reason = (
            f"selection changed (distance {distance:.3f}) and verified "
            f"success improved by {delta:.3f}"
        )
    elif remembered:
        observed = True
        reason = (
            f"selection changed (distance {distance:.3f}) and the subject "
            f"reused an action after {delayed} intervening verified experiences "
            "without regressing"
        )
    else:
        observed = False
        reason = (
            f"selection changed (distance {distance:.3f}) but neither verified "
            f"success improved (delta {delta:.3f} < {min_error_improvement:.2f}) "
            "nor was an action reused after intervening experience"
        )

    restart_recovered = False
    if restart_boundary is not None:
        post = _window(ordered[restart_boundary:])
        # The subject must still show the change after the restart, with enough
        # post-restart experience to judge it.
        if post.size >= 3 and observed and not regressed:
            restart_recovered = True
        elif post.size < 3:
            reason = f"{reason}; post-restart experience too short ({post.size})"

    return BehaviorEvidence(
        early_action_counts=early.action_counts,
        late_action_counts=late.action_counts,
        action_distribution_distance=distance,
        delayed_reuse_count=delayed,
        early_success_rate=early.success_rate,
        late_success_rate=late.success_rate,
        restart_recovered=restart_recovered,
        behavior_change_observed=observed,
        evidence_sufficient=True,
        reason=reason,
        **parameter_fields,
    )


__all__ = [
    "DEFAULT_DRIFT_TOLERANCE",
    "DEFAULT_MIN_DISTANCE",
    "DEFAULT_MIN_ERROR_IMPROVEMENT",
    "DEFAULT_MIN_SAMPLES",
    "PARAMETER_EVIDENCE_NOT_MEASURED",
    "PARAMETER_EVIDENCE_STATES",
    "PARAMETER_EVALUATION_SCHEMA",
    "BehaviorEvidence",
    "ParameterPredictionEvidence",
    "measure_behavior_evidence",
    "not_measured_parameter_evidence",
]
