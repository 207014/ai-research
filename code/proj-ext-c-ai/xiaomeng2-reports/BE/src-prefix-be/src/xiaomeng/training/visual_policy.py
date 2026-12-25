"""Generic visual-transition policy compiled from complete production recordings."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xiaomeng.continuous.continuous_contracts import MotionEstimate


@dataclass(frozen=True)
class PolicyPrototype:
    action: str
    feature_mean: tuple[float, ...]
    support: int
    source_episode_ids: tuple[str, ...]


class VisualTransitionPolicy:
    """Nearest-prototype policy over generic visual motion features.

    The policy has no environment object names, colors, coordinates, or rules.
    It can act only when a compiled candidate contains sufficient independent
    complete-production evidence.
    """

    def __init__(self, prototypes: tuple[PolicyPrototype, ...], candidate_id: str) -> None:
        self.prototypes = prototypes
        self.candidate_id = candidate_id

    @staticmethod
    def features(estimate: MotionEstimate, history: tuple[MotionEstimate, ...]) -> tuple[float, ...]:
        velocity = estimate.velocity_px_per_s or (0.0, 0.0)
        displacement = estimate.displacement_px or (0.0, 0.0)
        recent_change = sum(item.changed_fraction for item in history[-8:]) / max(1, len(history[-8:]))
        return (
            float(estimate.changed_fraction), float(displacement[0]), float(displacement[1]),
            float(velocity[0]), float(velocity[1]), float(recent_change), float(estimate.confidence),
        )

    def decide(self, estimate: MotionEstimate, history: tuple[MotionEstimate, ...]) -> tuple[str | None, float, str]:
        return self.decide_legal(estimate, history, None)

    def decide_legal(self, estimate: MotionEstimate, history: tuple[MotionEstimate, ...], allowed_actions: tuple[str, ...] | None) -> tuple[str | None, float, str]:
        if not self.prototypes:
            return None, 0.0, "no verified production policy candidate"
        current = self.features(estimate, history)
        ranked = []
        for prototype in self.prototypes:
            if allowed_actions is not None and prototype.action not in allowed_actions:
                continue
            distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(current, prototype.feature_mean)))
            ranked.append((distance, -prototype.support, prototype.action))
        if not ranked:
            return None, 0.0, "candidate has no currently legal action"
        ranked.sort()
        ranked.sort()
        distance, negative_support, action = ranked[0]
        confidence = min(1.0, max(0.0, (1.0 / (1.0 + distance)) * min(1.0, -negative_support / 3.0)))
        return action, confidence, f"candidate {self.candidate_id}; nearest verified visual prototype"

    @classmethod
    def load(cls, path: Path) -> "VisualTransitionPolicy":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        body = dict(data)
        stored_hash = body.pop("content_hash", None)
        canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if stored_hash != hashlib.sha256(canonical.encode("utf-8")).hexdigest():
            raise RuntimeError("policy candidate hash mismatch")
        prototypes = tuple(PolicyPrototype(item["action"], tuple(item["feature_mean"]), item["support"], tuple(item["source_episode_ids"])) for item in data["prototypes"])
        return cls(prototypes, data["candidate_id"])


class ManualEpisodeCompiler:
    """Compiles only complete continuous recordings into a policy candidate."""

    def compile(self, recording_root: Path, output_path: Path, *, minimum_independent_episodes: int = 3) -> Path:
        grouped: dict[str, list[tuple[tuple[float, ...], str]]] = {}
        sources: dict[str, set[str]] = {}
        rejected: list[str] = []
        for path in sorted(Path(recording_root).glob("snake-manual-*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if not self._valid_hash(data):
                raise RuntimeError(f"manual episode hash mismatch: {path.name}")
            episode_id = str(data["episode_id"])
            frames = [event for event in data["events"] if event.get("kind") == "frame" and event.get("motion")]
            failed_artifacts = [
                frame for frame in frames
                if frame.get("artifact_status") not in {None, "not_requested", "written"}
            ]
            actions = [event for event in data["events"] if event.get("kind") == "action_lifecycle" and event.get("status") in {"PENDING", "CHANGED"}]
            if not frames or not actions or failed_artifacts:
                rejected.append(episode_id)
                continue
            for action in actions:
                prior = [frame for frame in frames if int(frame["mono_ns"]) <= int(action["mono_ns"])]
                if prior:
                    motion = prior[-1]["motion"]
                else:
                    # A key onset may precede the first captured frame; bind to
                    # the nearest post-onset observation rather than inventing data.
                    following = [frame for frame in frames if int(frame["mono_ns"]) >= int(action["mono_ns"])]
                    if not following:
                        continue
                    motion = following[0]["motion"]
                feature = self._motion_feature(motion)
                name = str(action["direction"])
                grouped.setdefault(name, []).append((feature, episode_id))
                sources.setdefault(name, set()).add(episode_id)
        prototypes = []
        for action, samples in sorted(grouped.items()):
            episode_ids = sources[action]
            if len(episode_ids) < minimum_independent_episodes:
                continue
            width = len(samples[0][0])
            mean = tuple(sum(sample[0][index] for sample in samples) / len(samples) for index in range(width))
            prototypes.append({"action": action, "feature_mean": mean, "support": len(samples), "source_episode_ids": sorted(episode_ids)})
        if not prototypes:
            raise RuntimeError("no complete continuous training evidence met the promotion threshold")
        candidate_body = {
            "schema": "xiaomeng-generic-visual-policy-v1",
            "candidate_id": "visual-policy-" + hashlib.sha256(json.dumps(prototypes, sort_keys=True).encode()).hexdigest()[:24],
            "prototypes": prototypes,
            "rejected_incomplete_episode_ids": rejected,
            "minimum_independent_episodes": minimum_independent_episodes,
        }
        canonical = json.dumps(candidate_body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        candidate_body["content_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(candidate_body, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if output_path.exists() and output_path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("candidate output is immutable")
        output_path.write_text(encoded, encoding="utf-8")
        return output_path

    @staticmethod
    def _valid_hash(data: dict[str, Any]) -> bool:
        body = dict(data)
        stored = body.pop("content_hash", None)
        canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return stored == hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _motion_feature(motion: dict[str, Any]) -> tuple[float, ...]:
        displacement = motion.get("displacement_px") or (0.0, 0.0)
        velocity = motion.get("velocity_px_per_s") or (0.0, 0.0)
        return (float(motion.get("changed_fraction", 0.0)), float(displacement[0]), float(displacement[1]), float(velocity[0]), float(velocity[1]), float(motion.get("changed_fraction", 0.0)), float(motion.get("confidence", 0.0)))
