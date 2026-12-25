"""Immutable Snake training snapshots with source and configuration hashes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from typing import Any


@dataclass(frozen=True)
class SnakeEpisodeSnapshot:
    episode_id: str
    seed: int
    config_hash: str
    phase: str
    events: tuple[dict[str, object], ...]
    code_generation: str = "bootstrap"
    model_generation: str = "none"
    memory_generation: str = "none"
    source_episode_ids: tuple[str, ...] = ()
    feature_schema: str = "none"

    @property
    def content_hash(self) -> str:
        data = {
            "episode_id": self.episode_id, "seed": self.seed, "config_hash": self.config_hash,
            "phase": self.phase, "events": self.events, "code_generation": self.code_generation,
            "model_generation": self.model_generation, "memory_generation": self.memory_generation,
            "source_episode_ids": self.source_episode_ids, "feature_schema": self.feature_schema,
        }
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            **self.__dict__,
            "events": list(self.events),
            "source_episode_ids": list(self.source_episode_ids),
            "content_hash": self.content_hash,
        }


class SnakeSnapshotStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, snapshot: SnakeEpisodeSnapshot) -> Path:
        path = self.root / f"{snapshot.episode_id}.json"
        encoded = json.dumps(snapshot.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("snapshot is immutable")
        if not path.exists(): path.write_text(encoded, encoding="utf-8")
        return path

    @staticmethod
    def config_hash(config: Any) -> str:
        return hashlib.sha256(json.dumps({"width": config.width, "height": config.height, "cell_px": config.cell_px, "initial_direction": config.initial_direction.value, "max_steps": config.max_steps}, sort_keys=True).encode()).hexdigest()
