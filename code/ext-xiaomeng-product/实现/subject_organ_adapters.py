"""Thin adapters connecting existing text organs to ``IntegratedSubject``.

The module contains no dialogue, retrieval, templates, or synthetic evaluation.
It derives only deterministic continuous text statistics and calls the existing
Memory, VariationalInference, Emotion, MetaCognition, MetaLearner, and
SelfModel APIs. Every adapter exposes a JSON-safe snapshot/restore contract.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from emotion import Emotion
from integrated_subject import ExpressionIntent, IntegratedSubject, SubjectEvent
from internal_language_cortex import InternalLanguageCortex, _has_output_integrity
from memory import Memory, Skill
from meta_learner import LearningEfficiency, MetaLearner
from metacognition import MetaCognition
from self_model import CapabilityAssessment, GrowthDataPoint, SelfModel
from variational_inference import VariationalInference
from intuition_ssm import IntuitionSSM, SSMConfig
from digital_neuron_graph import DigitalNeuronGraph
from emergent_language_growth import (
    ActivityEpisode,
    GrowthProposal,
    LanguageGrowthEngine,
)
from unified_experience_event import UnifiedExperienceEvent
from multimodal_growth_registry import MultimodalGrowthRegistry


SCHEMA = "subject_organ_adapters.v1"


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _plain(value.to_dict())
    return value


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(_plain(value), ensure_ascii=False,
                                     sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise TypeError("adapter state must be JSON-safe") from exc


def _text(event: SubjectEvent) -> str:
    if isinstance(event.content, str):
        return event.content
    if isinstance(event.content, Mapping) and isinstance(event.content.get("text"), str):
        return event.content["text"]
    return ""


def _boundary(event: SubjectEvent, name: str) -> Optional[dict[str, int]]:
    metadata = event.metadata if isinstance(event.metadata, Mapping) else {}
    nested = metadata.get("text_event")
    value = nested.get(name) if isinstance(nested, Mapping) else metadata.get(name)
    if isinstance(value, Mapping) and isinstance(value.get("start"), int) \
            and isinstance(value.get("end"), int):
        return {"start": value["start"], "end": value["end"]}
    return None


def _stream_context(value: Any) -> dict[str, dict[str, Any]]:
    """Return the language organ's durable per-stream text without interpretation."""
    if not isinstance(value, Mapping):
        return {}
    if isinstance(value.get("cortex"), Mapping):
        value = value["cortex"]
    organs = value.get("organs")
    if isinstance(organs, Mapping) and isinstance(organs.get("language_cortex"), Mapping):
        value = organs["language_cortex"]
        if isinstance(value.get("cortex"), Mapping):
            value = value["cortex"]
    streams = value.get("streams") if isinstance(value, Mapping) else None
    if not isinstance(streams, Mapping):
        return {}
    return {
        str(stream_id): {
            "last_sequence": int(stream.get("last_sequence", 0)),
            "text": stream.get("text", ""),
        }
        for stream_id, stream in streams.items()
        if isinstance(stream, Mapping) and isinstance(stream.get("text", ""), str)
    }


def _continuous_language_text(value: Any) -> Optional[str]:
    """Extract explicit text or ordered stream text, never a single candidate."""
    if isinstance(value, str):
        return value or None
    if not isinstance(value, Mapping):
        return None
    text = value.get("text")
    if isinstance(text, str) and text:
        return text
    streams = _stream_context(value)
    if streams:
        combined = "".join(item["text"] for item in streams.values())
        return combined or None
    content = value.get("content")
    if content is not value:
        return _continuous_language_text(content)
    return None


class AttentionAdapter:
    """Novelty, repetition, and boundary signals without semantic keywords."""

    def __init__(self) -> None:
        self._state = {
            "schema": SCHEMA + ".attention", "count": 0, "unique_units": 0,
            "last_unit": None, "last_boundary": None, "novelty": 1.0,
            "repeat": 0.0, "boundary": 0.0,
            "signals": {"novelty": 1.0, "repeat": 0.0, "boundary": 0.0},
        }
        self._counts: dict[str, int] = {}

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        unit = _text(event) or "<nontext>"
        previous = self._counts.get(unit, 0)
        self._counts[unit] = previous + 1
        boundary = _boundary(event, "sentence_boundary")
        boundary_signal = 1.0 if boundary is not None and boundary != self._state["last_boundary"] else 0.0
        count = self._state["count"] + 1
        novelty = 1.0 / (previous + 1.0)
        repeat = previous / float(count)
        self._state.update({
            "count": count, "unique_units": len(self._counts), "last_unit": unit,
            "last_boundary": boundary, "novelty": novelty, "repeat": repeat,
            "boundary": boundary_signal,
            "signals": {"novelty": novelty, "repeat": repeat,
                         "boundary": boundary_signal, "position": event.sequence},
        })
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return _json_copy({"state": self._state, "counts": self._counts})

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("state"), Mapping):
            raise ValueError("incomplete attention state")
        counts = snapshot.get("counts")
        if not isinstance(counts, Mapping) or any(not isinstance(v, int) or v < 0 for v in counts.values()):
            raise ValueError("invalid attention counts")
        state = _json_copy(snapshot["state"])
        if state.get("schema") != SCHEMA + ".attention":
            raise ValueError("unsupported attention state")
        self._state = state
        self._counts = {str(k): int(v) for k, v in counts.items()}
        return self.snapshot()


class BeliefAdapter:
    def __init__(self, engine: Optional[VariationalInference] = None) -> None:
        self.engine = engine or VariationalInference(n_layers=5, dim_per_layer=1, rho=0.15)
        self._state = {"schema": SCHEMA + ".belief", "count": 0, "last": None}

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        attention = ((state or {}).get("organs", {}).get("attention", {})
                     if isinstance(state, Mapping) else {})
        if isinstance(attention, Mapping) and isinstance(attention.get("state"), Mapping):
            attention = attention["state"]
        signal = attention.get("signals", {}) if isinstance(attention, Mapping) else {}
        text = _text(event)
        code = ord(text[0]) if text else 0
        observation = code % 4096 / 4096.0 + float(signal.get("novelty", 1.0)) * 0.25 \
            + float(signal.get("boundary", 0.0)) * 0.1
        result = self.engine.infer(float(observation))
        self._state = {"schema": SCHEMA + ".belief", "count": self._state["count"] + 1,
                       "last": _json_copy(result)}
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return _json_copy({"state": self._state, "engine": {
            "n_layers": self.engine.n_layers, "dim": self.engine.dim, "rho": self.engine.rho,
            "mu": self.engine.mu, "Pi": self.engine.Pi, "Pi_ref": self.engine.Pi_ref,
            "F_history": self.engine.F_history, "prev_F_ref": self.engine.prev_F_ref,
            "A_t_history": self.engine.A_t_history, "F_cal": self.engine.F_cal,
        }})

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("state"), Mapping):
            raise ValueError("incomplete belief state")
        state = _json_copy(snapshot["state"])
        engine = snapshot.get("engine")
        if state.get("schema") != SCHEMA + ".belief" or not isinstance(engine, Mapping):
            raise ValueError("unsupported belief state")
        shape = (self.engine.n_layers, self.engine.dim)
        if engine.get("n_layers") != shape[0] or engine.get("dim") != shape[1]:
            raise ValueError("belief engine shape mismatch")
        mu = np.asarray(engine.get("mu"), dtype=np.float64)
        pi = np.asarray(engine.get("Pi"), dtype=np.float64)
        if mu.shape != shape or pi.shape != shape:
            raise ValueError("incomplete belief parameters")
        pref = engine.get("Pi_ref")
        self.engine.mu, self.engine.Pi = mu, pi
        self.engine.Pi_ref = None if pref is None else np.asarray(pref, dtype=np.float64).reshape(shape)
        self.engine.F_history = [float(v) for v in engine.get("F_history", [])]
        self.engine.prev_F_ref = engine.get("prev_F_ref")
        self.engine.A_t_history = [float(v) for v in engine.get("A_t_history", [])]
        self.engine.F_cal = engine.get("F_cal")
        self._state = state
        return self.snapshot()


class AffectAdapter:
    def __init__(self, engine: Optional[Emotion] = None) -> None:
        self.engine = engine or Emotion(n_layers=5, alpha=0.1, lam=0.3)
        self._state = {"schema": SCHEMA + ".affect", "count": 0, "last": None}

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        belief = ((state or {}).get("organs", {}).get("belief", {})
                  if isinstance(state, Mapping) else {})
        if isinstance(belief, Mapping) and isinstance(belief.get("state"), Mapping):
            belief = belief["state"]
        last = belief.get("last", {}) if isinstance(belief, Mapping) else {}
        f_ref = float(last.get("F_ref", last.get("F", 0.0))) if isinstance(last, Mapping) else 0.0
        mu = np.asarray(last.get("mu", np.zeros((self.engine.n_layers, 1))), dtype=np.float64).ravel() \
            if isinstance(last, Mapping) else np.zeros(self.engine.n_layers)
        result = self.engine.update(f_ref, errors=mu[:self.engine.n_layers],
                                    Pi_ref=None)
        self._state = {"schema": SCHEMA + ".affect", "count": self._state["count"] + 1,
                       "last": _json_copy(result)}
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        engine = {"n_layers": self.engine.n_layers, "alpha": self.engine.alpha,
                  "lam": self.engine.lam, "beta_ref": self.engine.beta_ref,
                  "alpha_v": self.engine.alpha_v}
        for name in ("mood", "prev_F_ref", "F_ref_ema", "F_cal", "Pi_global", "Pi_base",
                     "Pi_ref", "surprise", "surprise_history", "A_t", "v", "sigma_est", "floor_count"):
            engine[name] = getattr(self.engine, name)
        return _json_copy({"state": self._state, "engine": engine})

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("state"), Mapping):
            raise ValueError("incomplete affect state")
        state, engine = _json_copy(snapshot["state"]), snapshot.get("engine")
        if state.get("schema") != SCHEMA + ".affect" or not isinstance(engine, Mapping):
            raise ValueError("unsupported affect state")
        n = self.engine.n_layers
        if engine.get("n_layers") != n:
            raise ValueError("affect engine shape mismatch")
        for name, dtype in (("v", np.float64), ("sigma_est", np.float64), ("floor_count", np.int64)):
            value = np.asarray(engine.get(name), dtype=dtype)
            if value.shape != (n,):
                raise ValueError("incomplete affect parameters")
            setattr(self.engine, name, value)
        for name in ("mood", "prev_F_ref", "F_ref_ema", "F_cal", "Pi_global", "Pi_base",
                     "Pi_ref", "surprise", "surprise_history", "A_t"):
            value = engine.get(name)
            if name == "Pi_ref":
                value = None if value is None else np.asarray(value, dtype=np.float64)
            setattr(self.engine, name, value if name == "Pi_ref" else _json_copy(value))
        self._state = state
        return self.snapshot()


class MemoryAdapter:
    def __init__(self, memory: Optional[Memory] = None) -> None:
        self.memory = memory or Memory()
        self._state = {"schema": SCHEMA + ".memory", "count": 0,
                       "last_wm": None, "last_store": None}

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        affect = ((state or {}).get("organs", {}).get("affect", {})
                  if isinstance(state, Mapping) else {})
        if isinstance(affect, Mapping) and isinstance(affect.get("state"), Mapping):
            affect = affect["state"]
        last_affect = affect.get("last", {}) if isinstance(affect, Mapping) else {}
        surprise = float(last_affect.get("surprise", 0.0)) if isinstance(last_affect, Mapping) else 0.0
        attention = ((state or {}).get("organs", {}).get("attention", {})
                     if isinstance(state, Mapping) else {})
        if isinstance(attention, Mapping) and isinstance(attention.get("state"), Mapping):
            attention = attention["state"]
        signals = attention.get("signals", {}) if isinstance(attention, Mapping) else {}
        observation = {"sequence": event.sequence, "source_length": len(_text(event)),
                       "novelty": float(signals.get("novelty", 0.0)),
                       "repeat": float(signals.get("repeat", 0.0)),
                       "boundary": float(signals.get("boundary", 0.0))}
        wm_ok = self.memory.wm_set("text:last", {"sequence": event.sequence,
                                                   "length": len(_text(event))})
        self._state["last_wm"] = {"status": "written" if wm_ok else "rejected",
                                   "result": bool(wm_ok)}
        stored = self.memory.store(observation, [], {"source": event.source,
                                                      "sequence": event.sequence}, surprise,
                                   dedup_key=f"{event.stream_id}:{event.sequence}")
        self._state.update({"count": self._state["count"] + 1,
                            "last_store": _json_copy(stored)})
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        data = self.memory.to_dict()
        data.update({"capacity": self.memory.capacity, "wm_slots": self.memory.wm_slots,
                     "skill_candidates": [s.to_dict() for s in self.memory.skill_candidates],
                     "history_surprise": list(self.memory.history_surprise),
                     "masks_packed": self.memory.masks_packed,
                     "type_sigs": self.memory.type_sigs,
                     "free_slots": list(self.memory._free_slots)})
        return _json_copy({"state": self._state, "memory": data})

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not all(k in snapshot for k in ("state", "memory")):
            raise ValueError("incomplete memory state")
        state, raw = _json_copy(snapshot["state"]), snapshot["memory"]
        if state.get("schema") != SCHEMA + ".memory" or not isinstance(raw, Mapping):
            raise ValueError("unsupported memory state")
        restored = Memory.from_dict(dict(raw))
        restored.capacity, restored.wm_slots = int(raw["capacity"]), int(raw["wm_slots"])
        restored.history_surprise.clear()
        restored.history_surprise.extend(float(v) for v in raw.get("history_surprise", []))
        restored.skill_candidates = [Skill.from_dict(v) for v in raw.get("skill_candidates", [])]
        masks, types = raw.get("masks_packed"), raw.get("type_sigs")
        restored.masks_packed = None if masks is None else np.asarray(masks, dtype=np.uint8)
        restored.type_sigs = None if types is None else np.asarray(types, dtype=np.uint8)
        if restored.masks_packed is not None and restored.masks_packed.shape != (len(restored.episodes), 32):
            raise ValueError("memory mask shape mismatch")
        if restored.type_sigs is not None and restored.type_sigs.shape != (len(restored.episodes), 7):
            raise ValueError("memory type signature shape mismatch")
        restored._free_slots = [int(v) for v in raw.get("free_slots", [])]
        # Restore the existing Memory instance in place. IntegratedSubject's
        # transaction backup and callers may retain this real organ reference.
        self.memory.__dict__.clear()
        self.memory.__dict__.update(restored.__dict__)
        self._state = state
        return self.snapshot()


class GoalsAdapter:
    def __init__(self, subject_id: str) -> None:
        self.subject_id = subject_id
        self._state = {"schema": SCHEMA + ".goals", "reading": 0,
                       "communication": 0, "current": "reading", "last_sequence": 0}

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        key = "reading" if event.source == "book" else "communication"
        self._state[key] += 1
        self._state.update({"current": key, "last_sequence": event.sequence})
        return self.snapshot()

    def form_expression_intent(self, state: Mapping[str, Any], event: SubjectEvent) -> ExpressionIntent:
        """Expose explicit perceived text only; goals never become language content."""
        stream_context = _stream_context(state)
        content = _continuous_language_text(state)
        revision = int(state.get("subject_revision", state.get("revision", 0)))
        return ExpressionIntent(
            self.subject_id, revision, content,
            {"source": event.source, "event_id": event.event_id,
             "stream_context": stream_context},
        )

    def snapshot(self) -> dict[str, Any]:
        return _json_copy(self._state)

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        state = _json_copy(snapshot)
        if state.get("schema") != SCHEMA + ".goals":
            raise ValueError("unsupported goals state")
        self._state = state
        return self.snapshot()


class MetaCognitionAdapter:
    def __init__(self) -> None:
        self.meta = MetaCognition()
        self.meta_learner = MetaLearner()
        self.self_model = SelfModel(identity="language_subject")
        self._state = {"schema": SCHEMA + ".metacognition", "count": 0,
                       "last_monitor": {}}

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        if event.source == "user":
            self.meta.record_user_correction(event.role == "correction")
        metadata = event.metadata if isinstance(event.metadata, Mapping) else {}
        failed = bool(metadata.get("failure", False))
        self.meta.record_failure() if failed else self.meta.record_success()
        memory_state = ((state or {}).get("organs", {}).get("memory", {})
                        if isinstance(state, Mapping) else {})
        if isinstance(memory_state, Mapping) and isinstance(memory_state.get("state"), Mapping):
            memory_state = memory_state["state"]
        if isinstance(memory_state, Mapping) and isinstance(memory_state.get("last_wm"), Mapping) \
                and memory_state["last_wm"].get("status") == "rejected":
            self.meta.record_wm_overflow()
        self.self_model.update_from_episode({"actions_count": 1, "goal_achieved": not failed,
                                             "was_exploration": event.source == "book"})
        monitor = self.meta.monitor()
        self.meta_learner.feed_monitor_data(
            consecutive_failures=monitor["consecutive_failures"],
            tool_failure_rate=monitor["tool_failure_rate"],
            user_correction_rate=monitor["user_correction_rate"])
        # Record measured counters only. This deliberately avoids the random
        # evaluate_learning_efficiency/propose_mutation methods.
        self.meta_learner.record_efficiency(
            schema_abstraction_time=float(self.self_model.experience_stats.total_episodes),
            schema_generalization_error=float(monitor["user_correction_rate"]),
            skill_improvement_rate=0.0 if failed else 1.0,
            distillation_valid_rate=1.0 - float(monitor["user_correction_rate"]))
        self._state.update({"count": self._state["count"] + 1,
                            "last_monitor": _json_copy(monitor)})
        return self.snapshot()

    @staticmethod
    def _self_model_snapshot(model: SelfModel) -> dict[str, Any]:
        return {"identity": model.identity, "current_state": model.current_state,
                "current_focus": model.current_focus, "preferences": model.preferences,
                "capabilities": {k: vars(v) for k, v in model.capabilities.items()},
                "experience_stats": vars(model.experience_stats),
                "growth": model.growth_trajectory.export_trajectory(),
                "known_domains": model.knowledge_map.get_known_domains(),
                "knowledge_gaps": model.knowledge_map.get_knowledge_gaps()}

    def _meta_learner_snapshot(self) -> dict[str, Any]:
        ml = self.meta_learner
        return {"config": {"ema_alpha": ml.ema_alpha, "degradation_threshold": ml.degradation_threshold,
                             "consecutive_cycles": ml.consecutive_cycles, "baseline_window": ml.baseline_window},
                "efficiency_history": [e.to_dict() for e in ml._efficiency_history],
                "ema": ml._ema, "baseline": ml._baseline, "baseline_established": ml._baseline_established,
                "consecutive_degraded": ml._consecutive_degraded,
                "last_cycle_was_degraded": ml._last_cycle_was_degraded,
                "learner_version": ml._learner_version, "versions": ml._versions,
                "adopted_candidates": ml._adopted_candidates,
                "proposed_candidate_ids": sorted(ml._proposed_candidate_ids),
                "rollback_history": list(ml._rollback_history), "trial_active": ml._trial_active,
                "trial_candidate_id": ml._trial_candidate_id,
                "trial_cycles_remaining": ml._trial_cycles_remaining,
                "trial_results": [e.to_dict() for e in ml._trial_results],
                "watch_cycles_remaining": ml._watch_cycles_remaining,
                "monitor": {"consecutive_failures": ml._consecutive_failures,
                             "tool_failure_rate": ml._tool_failure_rate,
                             "user_correction_rate": ml._user_correction_rate}}

    def snapshot(self) -> dict[str, Any]:
        meta = {"self_model": self.meta.self_model.to_dict(), "hyperparams": self.meta.hyperparams,
                "reflection_depth": self.meta._reflection_depth,
                "max_reflection_depth": self.meta._max_reflection_depth,
                "consecutive_failures": self.meta._consecutive_failures,
                "working_memory_overflow_count": self.meta._working_memory_overflow_count,
                "tool_calls_total": self.meta._tool_calls_total, "tool_calls_failed": self.meta._tool_calls_failed,
                "user_corrections": self.meta._user_corrections, "user_interactions": self.meta._user_interactions,
                "fitness_history": list(self.meta._fitness_history),
                "adopted_mutations": self.meta._adopted_mutations,
                "rejected_mutations": self.meta._rejected_mutations,
                "total_mutations_proposed": self.meta._total_mutations_proposed,
                "last_adoption_time": self.meta._last_adoption_time,
                "prev_state_hash": self.meta._prev_state_hash, "hash_streak": self.meta._hash_streak,
                "self_reflections": self.meta._self_reflections}
        return _json_copy({"state": self._state, "meta": meta,
                           "meta_learner": self._meta_learner_snapshot(),
                           "self_model": self._self_model_snapshot(self.self_model)})

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not all(k in snapshot for k in ("state", "meta", "meta_learner", "self_model")):
            raise ValueError("incomplete metacognition state")
        state, meta = _json_copy(snapshot["state"]), snapshot["meta"]
        if state.get("schema") != SCHEMA + ".metacognition" or not isinstance(meta, Mapping):
            raise ValueError("unsupported metacognition state")
        sm = meta.get("self_model")
        if not isinstance(sm, Mapping) or not isinstance(sm.get("state_estimate"), Mapping):
            raise ValueError("incomplete MetaCognition self model")
        self.meta.self_model.state_estimate = {str(k): tuple(v) for k, v in sm["state_estimate"].items()}
        self.meta.self_model.confidence = float(sm["confidence"])
        self.meta.self_model.capability_map = dict(sm.get("capability_map", {}))
        for attr in ("hyperparams", "reflection_depth", "max_reflection_depth", "consecutive_failures",
                     "working_memory_overflow_count", "tool_calls_total", "tool_calls_failed",
                     "user_corrections", "user_interactions", "fitness_history", "adopted_mutations",
                     "rejected_mutations", "total_mutations_proposed", "last_adoption_time",
                     "prev_state_hash", "hash_streak", "self_reflections"):
            if attr not in meta:
                raise ValueError("incomplete MetaCognition state")
            target = "_" + attr
            value = meta[attr]
            setattr(self.meta, target, deque(value, maxlen=2000) if attr == "fitness_history" else _json_copy(value))
        self._restore_self_model(snapshot["self_model"])
        self._restore_meta_learner(snapshot["meta_learner"])
        self._state = state
        return self.snapshot()

    def _restore_self_model(self, raw: Mapping[str, Any]) -> None:
        if not isinstance(raw, Mapping) or raw.get("identity") != self.self_model.identity:
            raise ValueError("self model identity mismatch")
        self.self_model.current_state, self.self_model.current_focus = raw.get("current_state", "idle"), raw.get("current_focus")
        self.self_model.preferences = dict(raw.get("preferences", {}))
        self.self_model.capabilities.clear()
        for key, value in raw.get("capabilities", {}).items():
            self.self_model.capabilities[key] = CapabilityAssessment(**dict(value))
        for key, value in raw.get("experience_stats", {}).items():
            if hasattr(self.self_model.experience_stats, key):
                setattr(self.self_model.experience_stats, key, value)
        self.self_model.growth_trajectory._history = [GrowthDataPoint(**dict(value)) for value in raw.get("growth", [])]
        for domain in raw.get("known_domains", []):
            self.self_model.knowledge_map.mark_known(domain, 0.0)
        for domain in raw.get("knowledge_gaps", []):
            self.self_model.knowledge_map.mark_gap(domain)

    def _restore_meta_learner(self, raw: Mapping[str, Any]) -> None:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("config"), Mapping):
            raise ValueError("incomplete MetaLearner state")
        config = raw["config"]
        ml = self.meta_learner
        if (ml.ema_alpha, ml.degradation_threshold, ml.consecutive_cycles, ml.baseline_window) != tuple(
                config[k] for k in ("ema_alpha", "degradation_threshold", "consecutive_cycles", "baseline_window")):
            raise ValueError("MetaLearner configuration mismatch")
        ml._efficiency_history = [LearningEfficiency(**dict(v)) for v in raw.get("efficiency_history", [])]
        ml._ema, ml._baseline = dict(raw["ema"]), dict(raw["baseline"])
        ml._baseline_established = bool(raw["baseline_established"])
        ml._consecutive_degraded = int(raw["consecutive_degraded"])
        ml._last_cycle_was_degraded = bool(raw["last_cycle_was_degraded"])
        ml._learner_version, ml._versions = str(raw["learner_version"]), list(raw["versions"])
        ml._adopted_candidates = list(raw["adopted_candidates"])
        ml._proposed_candidate_ids = set(raw["proposed_candidate_ids"])
        ml._rollback_history = deque(raw["rollback_history"], maxlen=1000)
        ml._trial_active, ml._trial_candidate_id = bool(raw["trial_active"]), raw["trial_candidate_id"]
        ml._trial_cycles_remaining, ml._watch_cycles_remaining = int(raw["trial_cycles_remaining"]), int(raw["watch_cycles_remaining"])
        ml._trial_results = [LearningEfficiency(**dict(v)) for v in raw["trial_results"]]
        monitor = raw["monitor"]
        ml._consecutive_failures = int(monitor["consecutive_failures"])
        ml._tool_failure_rate, ml._user_correction_rate = float(monitor["tool_failure_rate"]), float(monitor["user_correction_rate"])


class CheckpointLanguageCortex(InternalLanguageCortex):
    """InternalLanguageCortex with explicit checkpoint identity and abstention."""

    def __init__(self, model: Any = None, checkpoint: Optional[str] = None,
                 expression: Any = None) -> None:
        super().__init__(model=model, expression=expression)
        self.checkpoint = str(Path(checkpoint).resolve()) if checkpoint else None
        self.checkpoint_sha256 = _file_sha256(checkpoint) if checkpoint else None

    def snapshot(self) -> dict[str, Any]:
        return _json_copy({"cortex": super().snapshot(), "model_present": self._model is not None,
                           "checkpoint": self.checkpoint, "checkpoint_sha256": self.checkpoint_sha256})

    def _adopt_context_state(self, state: Optional[Mapping[str, Any]]) -> None:
        # The base cortex understands its own payload; this wrapper adds
        # checkpoint provenance around it for durable subject snapshots.
        if isinstance(state, Mapping):
            organ_state = state.get("organs", {}).get("language_cortex") \
                if isinstance(state.get("organs"), Mapping) else None
            if isinstance(organ_state, Mapping) and isinstance(organ_state.get("cortex"), Mapping):
                state = organ_state["cortex"]
            elif isinstance(state.get("cortex"), Mapping):
                state = state["cortex"]
        super()._adopt_context_state(state)

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("cortex"), Mapping):
            raise ValueError("incomplete language cortex state")
        expected = bool(snapshot.get("model_present"))
        if expected != (self._model is not None):
            raise ValueError("language model availability mismatch")
        if expected:
            if not self.checkpoint or snapshot.get("checkpoint") != self.checkpoint \
                    or snapshot.get("checkpoint_sha256") != self.checkpoint_sha256:
                raise ValueError("language checkpoint identity mismatch")
        super().restore(snapshot["cortex"])
        return self.snapshot()


def _file_sha256(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _ExplicitMiniLM:
    def __init__(self, checkpoint: str) -> None:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
        import torch
        from lm_model import CharTokenizer, MiniLM
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(raw, Mapping) or not isinstance(raw.get("vocab"), Mapping):
            raise ValueError("unsupported language checkpoint")
        tokenizer = CharTokenizer.from_dict(raw["vocab"])
        self.model = MiniLM(tokenizer, cfg=raw.get("cfg"), device="cpu")
        self.model.load(checkpoint)
        self.model_identity = hashlib.sha256(json.dumps(
            {"architecture": "self_built_minilm", "cfg": self.model.cfg,
             "vocab": tokenizer.to_dict()}, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False
        ).encode("utf-8")).hexdigest()
        self._last_raw_output: Any = None
        self._special_tokens = tuple(
            token for token in tokenizer.to_dict().get("itos", [])
            if isinstance(token, str) and token.startswith("<") and token.endswith(">")
        )

    @property
    def last_raw_output(self) -> Any:
        return self._last_raw_output

    @staticmethod
    def _subject_bridge(intent: Any, state: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        """Extract only the current plan-bound subject state for expression."""
        raw_intent = intent.to_dict() if callable(getattr(intent, "to_dict", None)) else intent
        if not isinstance(raw_intent, Mapping):
            return None
        plan_id = raw_intent.get("plan_id")
        subject_id = raw_intent.get("subject_id")
        revision = raw_intent.get("subject_revision", raw_intent.get("revision"))
        if not isinstance(plan_id, str) or len(plan_id) != 64:
            return None
        if not isinstance(subject_id, str) or not subject_id:
            return None
        if isinstance(state, Mapping):
            if state.get("subject_id") not in (None, subject_id):
                return None
            if state.get("subject_revision") not in (None, revision):
                return None
            plan = state.get("plan")
            if isinstance(plan, Mapping) and plan.get("plan_id") != plan_id:
                return None
        return {
            "plan_id": plan_id,
            "subject_id": subject_id,
            "subject_revision": revision,
            "goal_ref": raw_intent.get("goal_ref"),
            "belief_digest": raw_intent.get("belief_digest", ""),
            "memory_refs": raw_intent.get("memory_refs", ()),
            "evidence_refs": raw_intent.get("evidence_refs", ()),
            "topology_hash": raw_intent.get("topology_hash", ""),
            "intuition_state_ref": raw_intent.get("intuition_state_ref"),
            "action_intent": raw_intent.get("action_intent"),
            "expected_outcome": raw_intent.get("expected_outcome"),
        }

    @staticmethod
    def _call_generation(model: Any, candidate: str,
                         bridge: Optional[Mapping[str, Any]]) -> Any:
        kwargs = {
            "max_new_tokens": 48, "temperature": 0.7, "top_p": 0.9,
            "stop_at_eos": True, "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 4,
        }
        if bridge is not None:
            subject_method = getattr(model, "generate_subject", None)
            if callable(subject_method):
                return subject_method(candidate, subject_state=bridge, **kwargs)
            generate = getattr(model, "generate", None)
            if callable(generate):
                try:
                    inspect.signature(generate).bind(candidate, subject_state=bridge, **kwargs)
                except (TypeError, ValueError):
                    pass
                else:
                    return generate(candidate, subject_state=bridge, **kwargs)
        return model.generate(candidate, **kwargs)

    def express(self, intent: Any, state: Mapping[str, Any]) -> Optional[str]:
        # Prefer the owner's explicit intent content. If it is absent, use the
        # cortex's ordered per-stream text; never reduce input to candidate_text.
        intent_content = (intent.get("content") if isinstance(intent, Mapping)
                          else getattr(intent, "content", None))
        candidate = _continuous_language_text(intent_content)
        if not candidate:
            candidate = _continuous_language_text(state)
        if not candidate:
            return None
        bridge = self._subject_bridge(intent, state)
        result = self._call_generation(self.model, candidate, bridge)
        self._last_raw_output = result
        return result if _has_output_integrity(result, self._special_tokens) else None

    def train_on_corpus(self, texts: Any, **kwargs: Any) -> dict[str, Any]:
        """Explicitly delegate training to the injected internal model."""
        return self.model.train_on_corpus(texts, **kwargs)


def _training_segments(document: Any, block_size: int = 512) -> list[str]:
    """Keep ordered structural segments within the internal model context size."""
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 2:
        raise ValueError("block_size must be an integer >= 2")
    text = document.text
    segments: list[str] = []
    for boundary in document.paragraph_boundaries:
        paragraph = text[boundary.start:boundary.end]
        if not paragraph:
            continue
        for start in range(0, len(paragraph), block_size - 1):
            segment = paragraph[start:start + block_size - 1]
            if len(segment) >= 2:
                segments.append(segment)
    if not segments and len(text) >= 2:
        segments = [text[start:start + block_size - 1]
                    for start in range(0, len(text), block_size - 1)
                    if len(text[start:start + block_size - 1]) >= 2]
    return segments


def _manifest_config(config_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load only the caller-selected local manifest configuration."""
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    try:
        with path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest config must be a strict local JSON object") from exc
    allowed = {"lccc_train", "lccc_validation", "lccc_test", "naturalconv",
               "articles", "list", "limits"}
    if not isinstance(config, Mapping) or set(config) - allowed:
        raise ValueError("manifest config contains unsupported fields")
    if not any(config.get(key) for key in ("lccc_train", "naturalconv", "articles", "list")):
        raise ValueError("manifest config must select at least one training source")
    if not config.get("lccc_validation"):
        raise ValueError("manifest config requires lccc_validation")
    if not config.get("lccc_test"):
        raise ValueError("manifest config requires lccc_test")
    for key in ("lccc_train", "lccc_validation", "lccc_test", "naturalconv"):
        value = config.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a local path string or null")
    articles = config.get("articles", [])
    listed = config.get("list", [])
    if articles is None:
        articles = []
    if listed is None:
        listed = []
    if not isinstance(articles, list) or any(not isinstance(item, str) or not item.strip() for item in articles):
        raise ValueError("articles must be a list of local path strings")
    if not isinstance(listed, list) or any(not isinstance(item, str) or not item.strip() for item in listed):
        raise ValueError("list must be a list of local path strings")
    # ``list`` is an explicit article-list alias; combine it deterministically
    # with ``articles`` without scanning directories or expanding globs.
    config["articles"] = list(dict.fromkeys([*articles, *listed]))
    limits = config.get("limits", {})
    if limits is None:
        limits = {}
        config["limits"] = limits
    allowed_limits = {
        "max_dialogues_per_source", "max_lccc_train", "max_lccc_validation",
        "max_lccc_test", "max_naturalconv", "lccc_train_stride",
        "naturalconv_stride", "max_turn_chars", "sample_count", "max_new_tokens",
        "temperature", "top_p", "repetition_penalty", "no_repeat_ngram_size",
        "block_size", "lr", "warmup_steps",
        "early_stop_patience", "max_train_hours", "seed", "val_frac",
        "conditional_probes",
    }
    if not isinstance(limits, Mapping) or set(limits) - allowed_limits:
        raise ValueError("manifest limits contains unsupported fields")
    if "conditional_probes" in limits and not isinstance(limits["conditional_probes"], list):
        raise ValueError("limits.conditional_probes must be a list")
    return dict(config)


def _manifest_source_key(item: Any, config: Mapping[str, Any]) -> str:
    """Map a manifest item back to the explicit config source name."""
    source_id = str(getattr(item, "source_id", ""))
    for key in ("lccc_train", "lccc_validation", "lccc_test", "naturalconv"):
        selected = config.get(key)
        if selected and str(Path(selected).resolve()) == source_id:
            return key
    if isinstance(config.get("articles"), list):
        for selected in config["articles"]:
            if str(Path(selected).resolve()) == source_id:
                return f"articles:{Path(selected).name}"
    return source_id


def _manifest_segments(item: Any, block_size: int, tokenizer: Any = None) -> list[str]:
    """Render one experience, preserving boundaries and consecutive order."""
    from language_experience_manifest import DialogueExperience, render_for_language_cortex

    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 2:
        raise ValueError("block_size must be an integer >= 2")
    rendered = render_for_language_cortex(item)
    if isinstance(rendered, str):
        pieces = (rendered,)
    else:
        # Article paragraph boundaries remain present in their original text.
        # Pack adjacent paragraphs into consecutive model windows so hundreds
        # of short paragraphs do not outweigh dialogue merely by sample count.
        pieces = ("".join(rendered),)
    result: list[str] = []
    width = block_size - 1
    for piece in pieces:
        if not isinstance(piece, str) or not piece:
            continue
        if isinstance(item, DialogueExperience):
            units: list[str] = []
            cursor = 0
            while cursor < len(piece):
                marker = piece.find("<EOS>", cursor)
                if marker < 0:
                    units.extend(piece[cursor:])
                    break
                units.extend(piece[cursor:marker])
                units.append("<EOS>")
                cursor = marker + len("<EOS>")
        else:
            units = list(piece)
        # Token-aware consecutive windows prevent special markers from being
        # split and keep every model sample within block_size after BOS/EOS.
        if tokenizer is not None:
            token_units = [tokenizer.encode(unit) for unit in units]
            current: list[str] = []
            current_tokens = 0
            for unit, encoded in zip(units, token_units):
                if not encoded:
                    continue
                if current and current_tokens + len(encoded) > width:
                    if current_tokens >= 2:
                        result.append("".join(current))
                    current, current_tokens = [], 0
                if len(encoded) > width:
                    encoded = encoded[:width]
                    unit = tokenizer.decode(encoded)
                current.append(unit)
                current_tokens += len(encoded)
            if current and current_tokens >= 2:
                result.append("".join(current))
        else:
            for start in range(0, len(units), width):
                window = "".join(units[start:start + width])
                if len(units[start:start + width]) >= 2:
                    result.append(window)
    return result


def _candidate_test_metrics(model: Any, test_items: Sequence[Any], sample_count: int,
                            max_new_tokens: int, temperature: float, top_p: float,
                            repetition_penalty: float = 1.1,
                            no_repeat_ngram_size: int = 4) -> dict[str, Any]:
    """Generate only from prior-turn prefixes and report structural-only gates."""
    from language_experience_manifest import DialogueExperience

    records: list[dict[str, Any]] = []
    for item in test_items:
        if not isinstance(item, DialogueExperience) or len(item.turns) < 2:
            continue
        # Evaluate every accepted test dialogue; sample_count limits only the
        # returned raw samples, never which test cases are evaluated. The first
        # turn is the explicit context and the following turn is the candidate.
        prefix = item.turns[0] + "<EOS>"
        raw = model.generate(
            prefix, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, stop_at_eos=True,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if not isinstance(raw, str):
            raw = ""
        records.append({"dialog_id": item.dialog_id, "prefix": prefix, "raw": raw})

    special_leaks = 0
    structural_failures = 0
    repeated = 0
    seen: set[str] = set()
    for record in records:
        raw = record["raw"]
        # EOS is a legal stopping marker, but every other special token is a
        # leakage. Detect both standalone and embedded markers.
        has_special = any(marker != "<EOS>" for marker in re.findall(r"<[^>]+>", raw))
        if has_special:
            special_leaks += 1
        has_integrity = _has_output_integrity(raw)
        if not has_integrity:
            structural_failures += 1
        is_repeated = bool(raw and raw in seen) or not has_integrity
        if is_repeated:
            repeated += 1
        seen.add(raw)
    count = len(records)
    structure_rate = (count - structural_failures) / count if count else 0.0
    leak_rate = special_leaks / count if count else 0.0
    repeat_rate = repeated / count if count else 0.0
    return {
        "raw_samples": [record["raw"] for record in records[:sample_count]],
        "samples": records[:sample_count],
        "evaluated_test_count": count,
        "structure_complete_rate": structure_rate,
        "special_token_leakage_rate": leak_rate,
        "degenerate_repetition_rate": repeat_rate,
        "structural_gates_passed": bool(count) and structural_failures == 0
        and special_leaks == 0 and repeated == 0,
        "sample_count": min(count, sample_count),
    }


def _training_characters(items: Sequence[Any]) -> Counter:
    """Collect visible characters from training experiences only."""
    from language_experience_manifest import ArticleExperience, DialogueExperience

    counts: Counter = Counter()
    for item in items:
        if isinstance(item, DialogueExperience):
            for turn in item.turns:
                counts.update(turn)
        elif isinstance(item, ArticleExperience):
            counts.update(item.text)
    return counts


def _migrate_minilm_state(model: Any, old_state: Mapping[str, Any]) -> dict[str, int]:
    """Copy an old MiniLM into an expanded vocabulary without changing old ids."""
    import torch

    current = model.state_dict()
    copied = partial = 0
    for name, target in current.items():
        source = old_state.get(name)
        if not torch.is_tensor(source):
            continue
        source = source.to(dtype=target.dtype, device=target.device)
        if source.shape == target.shape:
            target.copy_(source)
            copied += 1
            continue
        if (name in {"token_emb.weight", "lm_head.weight"}
                and source.ndim == target.ndim == 2
                and source.shape[1] == target.shape[1]
                and source.shape[0] < target.shape[0]):
            target[:source.shape[0]].copy_(source)
            partial += 1
            continue
        raise ValueError(f"checkpoint parameter shape mismatch: {name}")
    model.load_state_dict(current)
    return {"copied": copied, "partial": partial}


def train_language_manifest_checkpoint(config_path: str, output_dir: str,
                                       init_checkpoint: str, epochs: int,
                                       batch_size: int, device: Optional[str]) -> dict[str, Any]:
    """Train a continued candidate from an explicit multi-source manifest."""
    from lm_model import CharTokenizer, MiniLM
    from language_experience_manifest import LanguageExperienceManifest

    config = _manifest_config(config_path)
    output_path = Path(output_dir).resolve()
    init_path = Path(init_checkpoint).resolve()
    if output_path.exists():
        raise FileExistsError("candidate output directory already exists")
    if not init_path.is_file():
        raise FileNotFoundError(str(init_path))
    if output_path == init_path.parent:
        raise ValueError("candidate output must be a new directory")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    limits = dict(config.get("limits") or {})
    manifest = LanguageExperienceManifest()
    fallback_limit = limits.get("max_dialogues_per_source")
    max_turn_chars = limits.get("max_turn_chars", 2100)
    if config.get("lccc_validation"):
        manifest.add_lccc(
            config["lccc_validation"], "validation",
            limits.get("max_lccc_validation", fallback_limit),
            max_turn_chars=max_turn_chars, reserve_evaluation=True,
        )
    if config.get("lccc_test"):
        manifest.add_lccc(
            config["lccc_test"], "test",
            limits.get("max_lccc_test", fallback_limit),
            max_turn_chars=max_turn_chars, reserve_evaluation=True,
        )
    if config.get("lccc_train"):
        manifest.add_lccc(
            config["lccc_train"], "train",
            limits.get("max_lccc_train", fallback_limit),
            max_turn_chars=max_turn_chars,
            sample_stride=int(limits.get("lccc_train_stride", 1)),
        )
    if config.get("naturalconv"):
        manifest.add_naturalconv(
            config["naturalconv"], "train",
            limits.get("max_naturalconv", fallback_limit),
            max_turn_chars=max_turn_chars,
            sample_stride=int(limits.get("naturalconv_stride", 1)),
        )
    for article_path in config.get("articles", []):
        manifest.add_article(article_path, "train")
    train_items = tuple(manifest.iter_training_experiences())
    validation_items = tuple(manifest.iter_validation_experiences())
    test_items = tuple(manifest.iter_test_experiences())
    if not train_items:
        raise ValueError("manifest has no accepted training experiences")
    if not test_items:
        raise ValueError("manifest has no accepted LCCC test experiences")

    import torch
    raw = torch.load(str(init_path), map_location="cpu", weights_only=False)
    if not isinstance(raw, Mapping) or set(("state", "cfg", "vocab")) - set(raw):
        raise ValueError("unsupported language checkpoint")
    if not all(isinstance(raw[key], Mapping) for key in ("state", "cfg", "vocab")):
        raise ValueError("unsupported language checkpoint")
    tokenizer = CharTokenizer.from_dict(raw["vocab"])
    original_vocab_size = tokenizer.vocab_size()
    char_counts = _training_characters(train_items)
    new_tokens = [char for char, _ in char_counts.most_common()
                  if char not in tokenizer._stoi]
    available = max(0, int(getattr(tokenizer, "_max_vocab", original_vocab_size))
                    - original_vocab_size)
    new_tokens = new_tokens[:available]
    tokenizer.extend_vocab(new_tokens)

    effective_cfg = dict(raw["cfg"])
    old_embedding = raw["state"].get("token_emb.weight")
    old_head = raw["state"].get("lm_head.weight")
    if (torch.is_tensor(old_embedding) and torch.is_tensor(old_head)
            and old_embedding.shape == old_head.shape
            and not torch.equal(old_embedding, old_head)):
        effective_cfg["tie_embedding"] = False
    model = MiniLM(tokenizer, cfg=effective_cfg, device=device)
    migration = _migrate_minilm_state(model, raw["state"])
    block_size = int(model.cfg["block_size"])

    train_texts: list[str] = []
    validation_texts: list[str] = []
    source_unknown = {key: 0 for key in
                      ("lccc_train", "naturalconv", "lccc_validation", "lccc_test")}
    source_unknown.update({f"articles:{Path(path).name}": 0 for path in config.get("articles", [])})
    source_segments = {key: 0 for key in source_unknown}
    unk_id = tokenizer.to_dict()["itos"].index("<UNK>")
    for item in train_items:
        key = _manifest_source_key(item, config)
        segments = _manifest_segments(item, block_size, tokenizer)
        train_texts.extend(segments)
        source_segments[key] = source_segments.get(key, 0) + len(segments)
        source_unknown[key] = source_unknown.get(key, 0) + sum(
            token_id == unk_id for segment in segments for token_id in tokenizer.encode(segment))
    for item in validation_items:
        key = _manifest_source_key(item, config)
        segments = _manifest_segments(item, block_size, tokenizer)
        validation_texts.extend(segments)
        source_segments[key] = source_segments.get(key, 0) + len(segments)
        source_unknown[key] = source_unknown.get(key, 0) + sum(
            token_id == unk_id for segment in segments for token_id in tokenizer.encode(segment))
    if not train_texts:
        raise ValueError("manifest has no trainable text segments")

    for item in test_items:
        key = _manifest_source_key(item, config)
        segments = _manifest_segments(item, block_size, tokenizer)
        source_segments[key] = source_segments.get(key, 0) + len(segments)
        source_unknown[key] = source_unknown.get(key, 0) + sum(
            token_id == unk_id for segment in segments for token_id in tokenizer.encode(segment))

    init_hash = _file_sha256(str(init_path))
    identity_payload = {"architecture": "self_built_minilm", "cfg": model.cfg,
                        "vocab": tokenizer.to_dict()}
    model_identity = hashlib.sha256(json.dumps(
        identity_payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    train_cfg = {key: limits[key] for key in
                 ("lr", "warmup_steps", "early_stop_patience", "max_train_hours", "seed", "val_frac")
                 if key in limits}
    train_cfg.update({"validation_texts": validation_texts})
    if "conditional_probes" in limits:
        train_cfg["conditional_probes"] = limits["conditional_probes"]
    model_result = model.train_on_corpus(
        train_texts, tokenizer=tokenizer,
        train_cfg={"max_epochs": epochs, "batch_size": batch_size, **train_cfg},
        save_dir=str(output_path), verbose=False,
    )
    if _file_sha256(str(init_path)) != init_hash:
        raise RuntimeError("initial checkpoint was modified during candidate training")

    sample_count = int(limits.get("sample_count", 10))
    if sample_count < 0:
        raise ValueError("limits.sample_count must be non-negative")
    test_metrics = _candidate_test_metrics(
        model, test_items, sample_count,
        int(limits.get("max_new_tokens", 32)),
        float(limits.get("temperature", 0.7)),
        float(limits.get("top_p", 0.9)),
        float(limits.get("repetition_penalty", 1.1)),
        int(limits.get("no_repeat_ngram_size", 4)),
    )
    return {
        "status": "TRAINED_CANDIDATE",
        "candidate_kind": "continued_candidate",
        "fresh_candidate": False,
        "config_path": str(Path(config_path).resolve()),
        "init_checkpoint": str(init_path),
        "init_checkpoint_sha256": init_hash,
        "init_checkpoint_hash": init_hash,
        "model_identity": model_identity,
        "model": model_result,
        "artifact_sha256": _file_sha256(model_result.get("saved_path"))
        if isinstance(model_result, Mapping) and model_result.get("saved_path")
        and Path(model_result["saved_path"]).is_file() else None,
        "original_vocab_size": original_vocab_size,
        "expanded_vocab_size": tokenizer.vocab_size(),
        "new_tokens_added": len(new_tokens),
        "migration": migration,
        "manifest": manifest.statistics(),
        "train_segments": len(train_texts),
        "validation_segments": len(validation_texts),
        "test_items": len(test_items),
        "unknown_token_counts": source_unknown,
        "unknown_tokens_by_source": source_unknown,
        "segments_by_source": source_segments,
        "semantic_understanding": False,
        "subject_learned": False,
        "requires_human_semantic_review": True,
        "structurally_eligible_for_review": bool(test_metrics["structural_gates_passed"]),
        "deployment_eligible": False,
        "structure_complete_rate": test_metrics["structure_complete_rate"],
        "special_token_leakage_rate": test_metrics["special_token_leakage_rate"],
        "degenerate_repetition_rate": test_metrics["degenerate_repetition_rate"],
        "structural_gates_passed": test_metrics["structural_gates_passed"],
        **test_metrics,
    }


def train_language_checkpoint(path: str, output_dir: str, *,
                              max_epochs: int = 1,
                              batch_size: int = 8,
                              lr: float = 3e-4,
                              device: Optional[str] = None,
                              init_checkpoint: Optional[str] = None) -> dict[str, Any]:
    """Train a new candidate on one explicitly selected local document.

    An explicit initialization checkpoint is loaded strictly with its own
    tokenizer and configuration. The source checkpoint is never used as the
    save target. Without one, this remains a clearly labelled fresh candidate.
    """
    from lm_model import CharTokenizer, create_lm
    from text_sense import read_document

    output_path = Path(output_dir).resolve()
    if output_path.exists():
        raise FileExistsError("candidate output directory already exists")
    init_path = Path(init_checkpoint).resolve() if init_checkpoint else None
    init_hash = _file_sha256(str(init_path)) if init_path else None
    if init_path is not None:
        if not init_path.is_file():
            raise FileNotFoundError(str(init_path))
        if output_path == init_path.parent:
            raise ValueError("candidate output must be a new directory")
        import torch
        from lm_model import MiniLM
        raw = torch.load(str(init_path), map_location="cpu", weights_only=False)
        if not isinstance(raw, Mapping) or set(("state", "cfg", "vocab")) - set(raw):
            raise ValueError("unsupported language checkpoint")
        if not isinstance(raw["state"], Mapping) or not isinstance(raw["cfg"], Mapping) \
                or not isinstance(raw["vocab"], Mapping):
            raise ValueError("unsupported language checkpoint")
        itos = raw["vocab"].get("itos")
        required_tokens = {"<PAD>", "<UNK>", "<BOS>", "<EOS>"}
        if not isinstance(itos, list) or len(itos) != len(set(itos)) \
                or not required_tokens.issubset(itos):
            raise ValueError("invalid checkpoint vocabulary")
        tokenizer = CharTokenizer.from_dict(raw["vocab"])
        model = MiniLM(tokenizer, cfg=dict(raw["cfg"]), device=device)
        model.load(str(init_path))
        candidate_kind = "continued_candidate"
    else:
        tokenizer = CharTokenizer()
        candidate_kind = "fresh_candidate"
        model = None

    document = read_document(path, source="book", role="input")
    block_size = int(model.cfg["block_size"]) if model is not None else 512
    segments = _training_segments(document, block_size=block_size)
    if not segments:
        raise ValueError("selected document has no trainable text segments")
    if model is None:
        tokenizer.build(segments)
        model = create_lm(tokenizer=tokenizer, device=device)

    unk_id = tokenizer.to_dict()["itos"].index("<UNK>")
    unknown_token_count = sum(
        token_id == unk_id
        for segment in segments
        for token_id in tokenizer.encode(segment)
    )
    identity_payload = {
        "architecture": "self_built_minilm",
        "cfg": model.cfg,
        "vocab": tokenizer.to_dict(),
    }
    model_identity = hashlib.sha256(json.dumps(
        identity_payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    result = model.train_on_corpus(
        segments,
        tokenizer=tokenizer,
        train_cfg={"max_epochs": max_epochs, "batch_size": batch_size, "lr": lr},
        save_dir=str(output_path),
        verbose=False,
    )
    if init_path is not None and _file_sha256(str(init_path)) != init_hash:
        raise RuntimeError("initial checkpoint was modified during candidate training")
    return {
        "status": "TRAINED_CANDIDATE",
        "document_id": document.document_id,
        "content_sha256": document.content_sha256,
        "segments": len(segments),
        "init_checkpoint": str(init_path) if init_path else None,
        "init_checkpoint_sha256": init_hash,
        "init_checkpoint_hash": init_hash,
        "model_identity": model_identity,
        "artifact_sha256": _file_sha256(result.get("saved_path"))
        if isinstance(result, Mapping) and result.get("saved_path")
        and Path(result["saved_path"]).is_file() else None,
        "candidate_kind": candidate_kind,
        "fresh_candidate": init_path is None,
        "unknown_token_count": unknown_token_count,
        "semantic_understanding": False,
        "subject_learned": False,
        "model": result,
    }


def _build_cortex(checkpoint: Optional[str],
                  expression: Optional[Callable[..., Any]] = None) -> CheckpointLanguageCortex:
    return CheckpointLanguageCortex(_ExplicitMiniLM(checkpoint), checkpoint,
                                    expression=expression) if checkpoint \
        else CheckpointLanguageCortex(expression=expression)


class IntuitionAdapter:
    """Expose SSM state/error without granting decision authority."""

    def __init__(self, subject_id: str, input_dim: int = 8, state_dim: int = 32) -> None:
        self.subject_id = subject_id
        self.ssm = IntuitionSSM(
            SSMConfig(input_dim=input_dim, state_dim=state_dim,
                      max_params=max(100_000, input_dim * state_dim + state_dim * state_dim + state_dim)),
            subject_id=subject_id,
        )
        self._state = {"schema": SCHEMA + ".intuition", "count": 0, "last": None}

    @staticmethod
    def _vector(event: SubjectEvent, width: int = 8) -> list[float]:
        text = _text(event)
        values = [0.0] * width
        for index, char in enumerate(text[:width]):
            values[index] = (ord(char) % 4096) / 4096.0
        return values

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        step = self.ssm.observe({
            "vector": self._vector(event),
            "metadata": {"source": event.source, "modality": "text",
                          "stream": event.stream_id, "sequence": event.sequence,
                          "subject_revision": event.revision},
        })
        self._state = {"schema": SCHEMA + ".intuition", "count": self._state["count"] + 1,
                       "last": step.to_dict()}
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return _json_copy({"state": self._state, "ssm": self.ssm.snapshot().to_dict()})

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("state"), Mapping):
            raise ValueError("incomplete intuition state")
        restored = IntuitionSSM.from_snapshot(snapshot.get("ssm", {}))
        if restored.subject_id != self.subject_id:
            raise ValueError("intuition subject identity mismatch")
        self.ssm = restored
        self._state = _json_copy(snapshot["state"])
        return self.snapshot()


class NeuralGraphAdapter:
    """Record modality-neutral activity; mutation remains subject-owned."""

    def __init__(self, subject_id: str, latent_dim: int = 8) -> None:
        self.subject_id = subject_id
        self.graph = DigitalNeuronGraph(subject_id=subject_id, latent_dim=latent_dim)
        self._state = {"schema": SCHEMA + ".neural_graph", "count": 0, "last_activity": None}

    @staticmethod
    def _vector(event: SubjectEvent, width: int = 8) -> list[float]:
        text = _text(event)
        values = [0.0] * width
        for index, char in enumerate(text[:width]):
            values[index] = (ord(char) % 4096) / 4096.0
        return values

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        digest = self.graph.observe_activity(
            self._vector(event), source=event.source,
            episode=str(event.metadata.get("transaction_id", event.event_id)),
        )
        self._state = {"schema": SCHEMA + ".neural_graph",
                       "count": self._state["count"] + 1, "last_activity": digest}
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return _json_copy({"state": self._state, "graph": self.graph.snapshot().as_dict()})

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("state"), Mapping):
            raise ValueError("incomplete neural graph state")
        restored = DigitalNeuronGraph.from_snapshot(snapshot.get("graph", {}))
        if restored.subject_id != self.subject_id:
            raise ValueError("neural graph subject identity mismatch")
        # Keep the graph identity stable because another optional organ may hold
        # the same subject-owned substrate reference.
        self.graph.__dict__.clear()
        self.graph.__dict__.update(restored.__dict__)
        self._state = _json_copy(snapshot["state"])
        return self.snapshot()


class MultimodalRegistryAdapter:
    """Register every modality while only the text gate may learn."""

    _SCHEMA = SCHEMA + ".multimodal_registry"

    def __init__(self, subject_id: str) -> None:
        self.subject_id = subject_id
        self.registry = MultimodalGrowthRegistry(subject_id)
        self._state = {"schema": self._SCHEMA, "count": 0, "last": None}

    def process(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        metadata = dict(event.metadata) if isinstance(event.metadata, Mapping) else {}
        modality = metadata.get("modality", "text")
        if not isinstance(modality, str) or not modality:
            raise ValueError("multimodal event modality is required")
        # The registry cursor is per modality. Preserve source stream/sequence
        # inside the bounded payload while using one contiguous subject stream so
        # book, user, and self text can coexist without overwriting one another.
        registry_sequence = self.registry.cursors.get(modality, 0) + 1
        payload_summary = {"text": _text(event)} if _text(event) else {"event_id": event.event_id}
        payload_summary.update({"source_stream": event.stream_id,
                                "source_sequence": event.sequence})
        unified = UnifiedExperienceEvent(
            source=event.source, modality=modality, stream_id=modality,
            sequence=registry_sequence, subject_id=self.subject_id,
            subject_revision=event.revision,
            episode_id=str(metadata.get("episode_id", event.transaction_id or event.event_id)),
            parent_event_ids=tuple(metadata.get("parent_event_ids", ())),
            payload_ref=metadata.get("payload_ref"),
            payload_summary=payload_summary,
            learning_enabled=self.registry.learning_enabled.get(modality, False),
            scope=str(metadata.get("scope", "subject")),
        )
        result = self.registry.submit(unified)
        self._state = {"schema": self._SCHEMA, "count": self._state["count"] + 1,
                       "last": {"event_id": result.event_id, "modality": result.modality,
                                "status": result.status, "sequence": result.sequence}}
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return _json_copy({"state": self._state, "registry": self.registry.snapshot()})

    def restore(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("state"), Mapping):
            raise ValueError("incomplete multimodal registry state")
        restored = MultimodalGrowthRegistry.from_snapshot(snapshot.get("registry", {}))
        if restored.subject_id != self.subject_id:
            raise ValueError("multimodal registry subject identity mismatch")
        self.registry.__dict__.clear()
        self.registry.__dict__.update(restored.__dict__)
        self._state = _json_copy(snapshot["state"])
        return self.snapshot()


class LanguageGrowthAdapter:
    """Buffer explicit text episodes and expose structure-only growth candidates.

    Perception can update only the candidate engine. The graph is changed solely
    by :meth:`submit_verified`, which delegates to the existing evidence and
    parent-revision gates in ``LanguageGrowthEngine``.
    """

    _SCHEMA = SCHEMA + ".language_growth"
    _MAX_BUFFER_UNITS = 512
    _MAX_UNIT_BYTES = 96

    def __init__(self, subject_id: str, *,
                 engine: Optional[LanguageGrowthEngine] = None,
                 graph: Optional[DigitalNeuronGraph] = None) -> None:
        self.subject_id = subject_id
        self.engine = engine or LanguageGrowthEngine(subject_id=subject_id)
        self.graph = graph or DigitalNeuronGraph(subject_id=subject_id, latent_dim=8)
        if self.engine.subject_id != subject_id or self.graph.subject_id != subject_id:
            raise ValueError("language growth subject identity mismatch")
        self._buffer: Optional[dict[str, Any]] = None
        self._stream_cursors: dict[str, dict[str, Any]] = {}
        self._subject_revision = 0
        self._unit_evidence: dict[str, set[str]] = {}
        self._graph_unit_ids: dict[str, str] = {}
        self._state = {
            "schema": self._SCHEMA, "processed_events": 0,
            "external_events": 0, "self_events": 0,
            "closed_episodes": 0, "last_episode": None,
            "last_candidates": [],
            "materialized_units": {},
        }

    @staticmethod
    def _metadata(event: SubjectEvent) -> Mapping[str, Any]:
        metadata = event.metadata if isinstance(event.metadata, Mapping) else {}
        nested = metadata.get("text_event")
        return nested if isinstance(nested, Mapping) else metadata

    @staticmethod
    def _range(value: Any, name: str) -> Optional[tuple[int, int]]:
        raw = value.get(name) if isinstance(value, Mapping) else None
        if isinstance(raw, Mapping):
            start, end = raw.get("start"), raw.get("end")
        elif isinstance(raw, (list, tuple)) and len(raw) == 2:
            start, end = raw
        else:
            return None
        if (isinstance(start, int) and not isinstance(start, bool)
                and isinstance(end, int) and not isinstance(end, bool)
                and 0 <= start <= end):
            return int(start), int(end)
        return None

    @staticmethod
    def _number(metadata: Mapping[str, Any], name: str, default: float = 0.0) -> float:
        value = metadata.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        value = float(value)
        return value if np.isfinite(value) and value >= 0.0 else default

    @staticmethod
    def _extract_prediction_error(state: Optional[Mapping[str, Any]]) -> Optional[float]:
        """Extract SSM prediction error L2 norm from intuition organ state."""
        if state is None or not isinstance(state, Mapping):
            return None
        organs = state.get("organs")
        if not isinstance(organs, Mapping):
            return None
        intuition = organs.get("intuition")
        if not isinstance(intuition, Mapping):
            return None
        inner_state = intuition.get("state")
        if not isinstance(inner_state, Mapping):
            return None
        last_step = inner_state.get("last")
        if not isinstance(last_step, Mapping):
            return None
        error = last_step.get("error")
        if not isinstance(error, (list, tuple)):
            return None
        try:
            import math
            return math.sqrt(sum(float(e) ** 2 for e in error))
        except (ValueError, TypeError):
            return None

    @classmethod
    def _bounded_unit(cls, value: str) -> str:
        encoded = value.encode("utf-8")
        if len(encoded) <= cls._MAX_UNIT_BYTES:
            return value
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _event_evidence(event: SubjectEvent) -> str:
        metadata = event.metadata if isinstance(event.metadata, Mapping) else {}
        supplied = metadata.get("evidence_ref")
        if isinstance(supplied, str) and supplied:
            encoded = supplied.encode("utf-8")
            return supplied if len(encoded) <= 256 else "sha256:" + hashlib.sha256(encoded).hexdigest()
        return hashlib.sha256(json.dumps({
            "subject_id": event.subject_id, "stream_id": event.stream_id,
            "sequence": event.sequence, "source": event.source,
            "role": event.role, "event_id": event.event_id,
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def _validate_event(self, event: SubjectEvent) -> None:
        if event.subject_id != self.subject_id:
            raise ValueError("language growth subject identity mismatch")
        if event.revision < self._subject_revision:
            raise ValueError("language growth subject revision regressed")
        cursor = self._stream_cursors.get(event.stream_id)
        if cursor is not None:
            if cursor["source"] != event.source or cursor["role"] != event.role:
                raise ValueError("language growth stream source or role changed")
            if event.sequence <= cursor["sequence"]:
                raise ValueError("language growth stream sequence regressed")
        self._stream_cursors[event.stream_id] = {
            "source": event.source, "role": event.role, "sequence": event.sequence,
        }
        self._subject_revision = max(self._subject_revision, event.revision)

    def _episode_key(self, event: SubjectEvent) -> dict[str, Any]:
        text_metadata = self._metadata(event)
        paragraph = self._range(text_metadata, "paragraph_boundary")
        document_id = text_metadata.get("document_id")
        content_sha256 = text_metadata.get("content_sha256")
        if document_id is not None and (not isinstance(document_id, str) or not document_id):
            raise ValueError("invalid TextSense document_id")
        if content_sha256 is not None and (not isinstance(content_sha256, str) or not content_sha256):
            raise ValueError("invalid TextSense content_sha256")
        return {
            "stream_id": event.stream_id, "source": event.source, "role": event.role,
            # Content identity is stable across temporary source paths; the path
            # remains available in the reading checkpoint, not in growth identity.
            "document_id": content_sha256 or document_id,
            "paragraph_boundary": paragraph,
            "transaction_id": None,
        }

    def _start_buffer(self, event: SubjectEvent, key: Mapping[str, Any], state: Optional[Mapping[str, Any]] = None) -> None:
        self._buffer = {
            **dict(key), "ordered_units": [], "unit_hashes": [], "event_refs": [],
            "first_sequence": event.sequence, "last_sequence": event.sequence,
            # Online residuals are diagnostic provenance, not candidate effects.
            "prediction_error_before": 0.0,
            "prediction_error_after": 0.0,
            "encoding_cost_before": 0.0,
            "encoding_cost_after": 0.0,
        }

    def _different_episode(self, key: Mapping[str, Any]) -> bool:
        if self._buffer is None:
            return False
        for name in ("stream_id", "source", "role", "document_id", "paragraph_boundary",
                     "transaction_id"):
            if self._buffer.get(name) != key.get(name):
                return True
        return False

    def _append(self, event: SubjectEvent, state: Optional[Mapping[str, Any]] = None) -> None:
        if self._buffer is None:
            raise RuntimeError("language growth episode buffer is absent")
        text = _text(event)
        if not text:
            return
        # The upstream TextSense contract already emits one explicit character
        # per event. A multi-character SubjectEvent remains one opaque unit;
        # splitting it here would be adapter-owned segmentation.
        units = (text,)
        if len(self._buffer["ordered_units"]) + len(units) > self._MAX_BUFFER_UNITS:
            raise ValueError("language growth episode unit budget exceeded")
        for unit in units:
            bounded = self._bounded_unit(unit)
            self._buffer["ordered_units"].append(bounded)
            self._buffer["unit_hashes"].append(hashlib.sha256(unit.encode("utf-8")).hexdigest())
        self._buffer["event_refs"].append(self._event_evidence(event))
        self._buffer["last_sequence"] = event.sequence

    @staticmethod
    def _unit_id(subject_id: str, opaque_unit: str) -> str:
        return hashlib.sha256(json.dumps(
            {"subject_id": subject_id, "opaque_unit": opaque_unit},
            ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()

    @staticmethod
    def _unit_latent(opaque_unit: str, width: int = 8) -> tuple[float, ...]:
        digest = hashlib.sha256(opaque_unit.encode("utf-8")).digest()
        return tuple((digest[index] / 255.0) * 2.0 - 1.0 for index in range(width))

    def _materialize_verified_units(self, activity: ActivityEpisode) -> None:
        """Create opaque source nodes only after independent episode evidence."""
        episode_ref = activity.independent_id
        for unit in set(activity.ordered_units):
            unit_id = self._unit_id(self.subject_id, unit)
            evidence = self._unit_evidence.setdefault(unit_id, set())
            evidence.add(episode_ref)
            if len(evidence) < 3 or unit_id in self._graph_unit_ids:
                continue
            refs = tuple(sorted(evidence))[:64]
            mutation = self.graph.propose_create(
                node_kind="opaque_language_unit:" + unit_id,
                latent_state=self._unit_latent(unit), scope=self.subject_id,
                lifecycle="VERIFIED", evidence_refs=refs[:2],
                support=refs, counterexamples=("unit-counterfactual:" + unit_id,),
                holdout_markers=("unit-holdout:" + unit_id,),
            )
            graph_digest = self.graph.commit_mutation(mutation)
            node = self.graph.nodes[-1]
            self._graph_unit_ids[unit_id] = node.node_id
            self._state.setdefault("materialized_units", {})[unit_id] = {
                "node_id": node.node_id, "mutation_id": graph_digest,
                "evidence_count": len(evidence),
            }

    def _close_episode(self) -> tuple[Any, ...]:
        raw, self._buffer = self._buffer, None
        if raw is None or not raw["ordered_units"]:
            return ()
        identity = {
            "subject_id": self.subject_id, "stream_id": raw["stream_id"],
            "source": raw["source"], "role": raw["role"],
            "document_id": raw["document_id"],
            "paragraph_boundary": raw["paragraph_boundary"],
            "transaction_id": raw["transaction_id"],
            "first_sequence": raw["first_sequence"], "last_sequence": raw["last_sequence"],
            "unit_hashes": raw["unit_hashes"],
        }
        episode_id = hashlib.sha256(json.dumps(
            identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        context_id = hashlib.sha256(json.dumps({
            "subject_id": self.subject_id, "stream_id": raw["stream_id"],
            "source": raw["source"], "role": raw["role"],
            "document_id": raw["document_id"],
            "paragraph_boundary": raw["paragraph_boundary"],
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        evidence_ref = hashlib.sha256(json.dumps(
            raw["event_refs"], ensure_ascii=False, sort_keys=True,
            separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        activity = ActivityEpisode(
            subject_id=self.subject_id, episode_id=episode_id,
            stream_id=raw["stream_id"], ordered_units=tuple(raw["ordered_units"]),
            context_id=context_id,
            prediction_error_before=raw["prediction_error_before"],
            prediction_error_after=raw["prediction_error_after"],
            encoding_cost_before=raw["encoding_cost_before"],
            encoding_cost_after=raw["encoding_cost_after"], evidence_ref=evidence_ref,
        )
        changed = self.engine.add_episode(activity)
        self._materialize_verified_units(activity)
        self._state["closed_episodes"] += 1
        self._state["last_episode"] = {
            **activity.content(), "fingerprint": activity.fingerprint,
            "ordered_units": list(activity.ordered_units[:16]),
            "unit_count": len(activity.ordered_units),
        }
        self._state["last_candidates"] = [item.candidate_id for item in changed]
        return changed

    def process(self, event: SubjectEvent,
                state: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        backup = self.snapshot()
        try:
            self._validate_event(event)
            if isinstance(state, Mapping):
                state_subject = state.get("subject_id")
                state_revision = state.get("subject_revision")
                if state_subject is not None and state_subject != self.subject_id:
                    raise ValueError("language growth staged subject identity mismatch")
                if state_revision is not None and state_revision != event.revision:
                    raise ValueError("language growth staged subject revision mismatch")
            metadata_revision = event.metadata.get("subject_revision")
            if metadata_revision is not None and metadata_revision != event.revision:
                raise ValueError("language growth event revision mismatch")
            self._state["processed_events"] += 1
            if event.source == "self":
                self._close_episode()
                self._state["self_events"] += 1
                return self.snapshot()
            self._state["external_events"] += 1
            key = self._episode_key(event)
            if self._different_episode(key):
                self._close_episode()
            if self._buffer is None:
                self._start_buffer(event, key, state)
            self._append(event, state)

            text_metadata = self._metadata(event)
            paragraph = self._range(text_metadata, "paragraph_boundary")
            char_end = text_metadata.get("char_end")
            paragraph_end = (paragraph is not None and isinstance(char_end, int)
                             and not isinstance(char_end, bool) and char_end == paragraph[1])
            if paragraph_end:
                self._close_episode()
            return self.snapshot()
        except Exception:
            self._restore_full(backup)
            raise

    def reset_episode(self, *, subject_id: Optional[str] = None,
                      subject_revision: Optional[int] = None,
                      discard: bool = False) -> tuple[Any, ...]:
        """Explicitly close the current episode, or discard only when requested."""
        self._check_owner(subject_id, subject_revision)
        if discard:
            self._buffer = None
            self._state["last_candidates"] = []
            return ()
        return self._close_episode()

    def record_compose_ablation(self, record: Any, *, subject_id: Optional[str] = None,
                                subject_revision: Optional[int] = None) -> None:
        """Record externally evaluated, candidate-specific holdout evidence only."""
        self._check_owner(subject_id, subject_revision)
        engine_backup = self.engine.snapshot().as_dict()
        try:
            self.engine.record_compose_ablation(record)
        except Exception:
            self._restore_engine(engine_backup)
            raise

    def propose(self, candidate_id: str, *, subject_id: Optional[str] = None,
                subject_revision: Optional[int] = None,
                graph_parent_revision: Optional[int] = None) -> GrowthProposal:
        self._check_owner(subject_id, subject_revision)
        parent = self.graph.revision if graph_parent_revision is None else graph_parent_revision
        if parent != self.graph.revision:
            raise ValueError("language growth graph parent revision mismatch")
        return self.engine.propose(candidate_id, graph_parent_revision=parent)

    def submit_verified(self, proposal: GrowthProposal, *, subject_id: Optional[str] = None,
                        subject_revision: Optional[int] = None) -> str:
        self._check_owner(subject_id, subject_revision)
        engine_backup = self.engine.snapshot().as_dict()
        graph_backup = self.graph.snapshot().as_dict()
        try:
            return self.engine.submit_verified(proposal, self.graph)
        except Exception:
            self._restore_engine(engine_backup)
            self._restore_graph(graph_backup)
            raise

    def _check_owner(self, subject_id: Optional[str], subject_revision: Optional[int]) -> None:
        if subject_id is not None and subject_id != self.subject_id:
            raise ValueError("language growth subject identity mismatch")
        if subject_revision is not None and (
                isinstance(subject_revision, bool) or not isinstance(subject_revision, int)
                or subject_revision != self._subject_revision):
            raise ValueError("language growth subject revision mismatch")

    def _restore_full(self, snapshot: Mapping[str, Any]) -> None:
        self.restore(snapshot, _atomic=False)

    def _restore_engine(self, raw: Mapping[str, Any]) -> None:
        restored = LanguageGrowthEngine.from_snapshot(raw, subject_id=self.subject_id)
        self.engine.__dict__.clear()
        self.engine.__dict__.update(restored.__dict__)

    def _restore_graph(self, raw: Mapping[str, Any]) -> None:
        restored = DigitalNeuronGraph.from_snapshot(raw)
        if restored.subject_id != self.subject_id:
            raise ValueError("language growth graph subject identity mismatch")
        self.graph.__dict__.clear()
        self.graph.__dict__.update(restored.__dict__)

    def snapshot(self) -> dict[str, Any]:
        buffer = None if self._buffer is None else _json_copy(self._buffer)
        return _json_copy({
            "state": self._state, "subject_id": self.subject_id,
            "subject_revision": self._subject_revision,
            "engine": self.engine.snapshot().as_dict(),
            "graph": self.graph.snapshot().as_dict(),
            "stream_cursors": self._stream_cursors, "buffer": buffer,
            "unit_evidence": {key: sorted(value) for key, value in self._unit_evidence.items()},
            "graph_unit_ids": self._graph_unit_ids,
        })

    def restore(self, snapshot: Mapping[str, Any], *, _atomic: bool = True) -> dict[str, Any]:
        if not isinstance(snapshot, Mapping) or snapshot.get("subject_id") != self.subject_id:
            raise ValueError("language growth subject identity mismatch")
        state = snapshot.get("state")
        revision = snapshot.get("subject_revision")
        cursors = snapshot.get("stream_cursors")
        buffer = snapshot.get("buffer")
        unit_evidence = snapshot.get("unit_evidence", {})
        graph_unit_ids = snapshot.get("graph_unit_ids", {})
        if (not isinstance(state, Mapping) or state.get("schema") != self._SCHEMA
                or isinstance(revision, bool) or not isinstance(revision, int) or revision < 0
                or not isinstance(cursors, Mapping)
                or not isinstance(unit_evidence, Mapping)
                or not isinstance(graph_unit_ids, Mapping)
                or (buffer is not None and not isinstance(buffer, Mapping))):
            raise ValueError("incomplete language growth state")
        full_backup = self.snapshot() if _atomic else None
        engine_backup = self.engine.snapshot().as_dict()
        graph_backup = self.graph.snapshot().as_dict()
        try:
            self._restore_engine(snapshot.get("engine", {}))
            self._restore_graph(snapshot.get("graph", {}))
            self._state = _json_copy(state)
            self._subject_revision = revision
            self._stream_cursors = _json_copy(cursors)
            self._buffer = None if buffer is None else _json_copy(buffer)
            self._unit_evidence = {
                str(unit_id): set(refs) for unit_id, refs in unit_evidence.items()
                if isinstance(refs, (list, tuple, set))
                and all(isinstance(ref, str) and ref for ref in refs)
            }
            if len(self._unit_evidence) != len(unit_evidence):
                raise ValueError("invalid language growth unit evidence")
            self._graph_unit_ids = {
                str(unit_id): str(node_id) for unit_id, node_id in graph_unit_ids.items()
                if isinstance(unit_id, str) and unit_id and isinstance(node_id, str) and node_id
            }
            if len(self._graph_unit_ids) != len(graph_unit_ids):
                raise ValueError("invalid language growth graph unit ids")
            if self.engine.subject_id != self.subject_id or self.graph.subject_id != self.subject_id:
                raise ValueError("language growth restored identity mismatch")
        except Exception:
            if full_backup is not None:
                try:
                    self.restore(full_backup, _atomic=False)
                except Exception:
                    pass
            else:
                self._restore_engine(engine_backup)
                self._restore_graph(graph_backup)
            raise
        return self.snapshot()


def build_language_subject(subject_id: Optional[str] = None,
                           checkpoint_paths: Optional[Mapping[str, Any]] = None,
                           lm_checkpoint: Optional[str] = None,
                           expression: Optional[Callable[..., Any]] = None,
                           include_growth_organs: bool = False,
                           **kwargs: Any) -> IntegratedSubject:
    """Build a subject from existing organs, or restore its subject checkpoint."""
    paths = dict(checkpoint_paths or {})
    lm_path = (lm_checkpoint or paths.get("lm_checkpoint") or paths.get("lm")
               or paths.get("language_cortex") or paths.get("language_model"))
    cortex = _build_cortex(str(lm_path) if lm_path else None, expression=expression)
    subject_path = paths.get("subject") or paths.get("state")
    resolved_id = subject_id or "language-subject"
    if subject_path:
        try:
            with open(subject_path, "r", encoding="utf-8") as stream:
                envelope = json.load(stream)
            saved_id = envelope.get("snapshot", {}).get("subject_id")
            if isinstance(saved_id, str) and saved_id:
                if subject_id is not None and subject_id != saved_id:
                    raise ValueError("subject checkpoint identity mismatch")
                resolved_id = saved_id
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("subject checkpoint cannot be inspected") from exc
    organs = {
        "attention": AttentionAdapter(), "language_cortex": cortex,
        "belief": BeliefAdapter(), "affect": AffectAdapter(),
        "memory": MemoryAdapter(), "goals": GoalsAdapter(resolved_id),
        "metacognition": MetaCognitionAdapter(),
    }
    if include_growth_organs:
        intuition = IntuitionAdapter(resolved_id)
        neural_graph = NeuralGraphAdapter(resolved_id)
        organs["intuition"] = intuition
        organs["neural_graph"] = neural_graph
        organs["language_growth"] = LanguageGrowthAdapter(
            resolved_id, graph=neural_graph.graph,
        )
        organs["multimodal_registry"] = MultimodalRegistryAdapter(resolved_id)
    subject = IntegratedSubject.restore(subject_path, organs) if subject_path else IntegratedSubject(resolved_id, organs)
    organs["goals"].subject_id = subject.subject_id
    subject.memory = organs["memory"].memory
    subject.variational_inference = organs["belief"].engine
    subject.emotion = organs["affect"].engine
    subject.meta_cognition = organs["metacognition"].meta
    subject.meta_learner = organs["metacognition"].meta_learner
    subject.self_model = organs["metacognition"].self_model
    subject.language_cortex = cortex
    return subject


LanguageCortexAdapter = CheckpointLanguageCortex
MetacognitionAdapter = MetaCognitionAdapter

__all__ = ["AffectAdapter", "AttentionAdapter", "BeliefAdapter", "CheckpointLanguageCortex",
           "GoalsAdapter", "LanguageCortexAdapter", "LanguageGrowthAdapter", "MemoryAdapter",
           "MetaCognitionAdapter", "MetacognitionAdapter", "build_language_subject",
           "train_language_checkpoint", "train_language_manifest_checkpoint"]
