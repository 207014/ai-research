"""Compile complete production episodes into a generic visual policy candidate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from xiaomeng.environments.screen_contracts import FramePacket
from xiaomeng.continuous.motion_tracker import GenericMotionTracker
from .visual_policy import ManualEpisodeCompiler


class ProductionEpisodeCompiler:
    """Consumes the project's own episode/event/artifact tree, not a side fixture."""

    @staticmethod
    def _transition_feature(before: np.ndarray, after: np.ndarray, before_ns: int, after_ns: int) -> tuple[float, ...]:
        if before.shape != after.shape:
            raise ValueError("visual transition frame shapes differ")
        diff = np.max(np.abs(after[:, :, :3].astype(np.int16) - before[:, :, :3].astype(np.int16)), axis=2)
        mask = diff > 8
        changed = float(mask.mean())
        ys, xs = np.nonzero(mask)
        cx = float(xs.mean() / max(1, before.shape[1])) if len(xs) else 0.0
        cy = float(ys.mean() / max(1, before.shape[0])) if len(ys) else 0.0
        dt = max(1, after_ns - before_ns) / 1_000_000_000.0
        return (changed, cx, cy, changed / dt, float(diff.mean()) / 255.0, float(diff.std()) / 255.0, 1.0)

    def compile_many(self, project_roots: tuple[Path, ...], output_path: Path, *, minimum_independent_episodes: int = 3) -> Path:
        if not project_roots:
            raise ValueError("at least one complete project root is required")
        merged: list[tuple[Path, dict[str, Any], dict[str, dict[str, Any]]]] = []
        for root_value in project_roots:
            root = Path(root_value)
            event_map = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in (root / "events").glob("event-*.json")}
            for episode_path in sorted((root / "episodes").glob("episode-*.json")):
                merged.append((root, json.loads(episode_path.read_text(encoding="utf-8")), event_map))
        return self._compile_records(merged, output_path, minimum_independent_episodes)

    def compile(self, project_root: Path, output_path: Path, *, minimum_independent_episodes: int = 3) -> Path:
        return self.compile_many((Path(project_root),), output_path, minimum_independent_episodes=minimum_independent_episodes)

    def _compile_records(self, records, output_path: Path, minimum_independent_episodes: int) -> Path:
        if not records:
            raise RuntimeError("no complete project episodes were found")
        grouped: dict[str, list[tuple[tuple[float, ...], str]]] = {}
        source_ids: dict[str, set[str]] = {}
        rejected: list[str] = []
        source_roots: set[str] = set()
        for root, episode, event_map in records:
            source_roots.add(str(root.resolve()))
            boot_events = [event for event in event_map.values() if event.get("source") == "production_boot"]
            if not boot_events or any(event.get("payload", {}).get("surface") != "visible_local_window" for event in boot_events):
                rejected.append(episode.get("episode_id", "unknown") + ":non-visible-surface")
                continue
            if episode.get("verification_status") != "VERIFIED":
                rejected.append(episode.get("episode_id", "unknown"))
                continue
            event_ids = tuple(episode.get("source_event_ids", ()))
            events = [event_map.get(event_id) for event_id in event_ids]
            events = [event for event in events if event is not None]
            action_event = next((event for event in events if event.get("source") == "production_action"), None)
            before_event = next((event for event in events if event.get("source") == "production_observer_before"), None)
            after_event = next((event for event in events if event.get("source") == "production_observer_after"), None)
            if not action_event or not before_event or not after_event:
                rejected.append(episode["episode_id"])
                continue
            action = action_event.get("payload", {}).get("action")
            before_artifact = before_event.get("artifact") or {}
            after_artifact = after_event.get("artifact") or {}
            before_path, after_path = before_artifact.get("path"), after_artifact.get("path")
            if not action or not before_path or not after_path or not Path(before_path).exists() or not Path(after_path).exists():
                rejected.append(episode["episode_id"])
                continue
            before_pixels = np.load(before_path, allow_pickle=False)
            after_pixels = np.load(after_path, allow_pickle=False)
            feature = self._transition_feature(before_pixels, after_pixels, int(before_event["monotonic_ns"]), int(after_event["monotonic_ns"]))
            grouped.setdefault(str(action), []).append((feature, episode["episode_id"]))
            source_ids.setdefault(str(action), set()).add(episode["episode_id"])
        prototypes = []
        for action, samples in sorted(grouped.items()):
            if len(source_ids[action]) < minimum_independent_episodes:
                continue
            width = len(samples[0][0])
            mean = tuple(sum(item[0][index] for item in samples) / len(samples) for index in range(width))
            prototypes.append({"action": action, "feature_mean": mean, "support": len(samples), "source_episode_ids": sorted(source_ids[action])})
        if not prototypes:
            raise RuntimeError("no verified production episodes met policy compilation threshold")
        body = {"schema": "xiaomeng-generic-visual-policy-v1", "candidate_id": "visual-policy-production-" + hashlib.sha256(json.dumps(prototypes, sort_keys=True).encode()).hexdigest()[:24], "prototypes": prototypes, "rejected_episode_ids": rejected, "source_roots": sorted(source_roots), "minimum_independent_episodes": minimum_independent_episodes}
        canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        body["content_hash"] = hashlib.sha256(canonical.encode()).hexdigest()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if output_path.exists() and output_path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("production policy candidate is immutable")
        output_path.write_text(encoded, encoding="utf-8")
        return output_path
