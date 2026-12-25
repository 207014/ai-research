"""Frozen evaluation manifests for protected baseline and transfer holdout sets."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class EvaluationCase:
    """One immutable evaluation case with pre/post conditions and expected outcome."""
    case_id: str
    set_name: str  # protected_baseline | new_capability | transfer_holdout | hard_negative | recovery
    description: str
    pre_condition: dict[str, object]
    teaching_input: dict[str, object] | None  # None for baseline/holdout (no teaching)
    independent_attempt: dict[str, object]
    expected_outcome: dict[str, object]
    post_condition: dict[str, object]
    negative_control: bool = False  # True for keyword/random baseline
    
    @property
    def content_hash(self) -> str:
        """Immutable content hash for provenance."""
        canonical = {
            "case_id": self.case_id,
            "set_name": self.set_name,
            "description": self.description,
            "pre_condition": self.pre_condition,
            "teaching_input": self.teaching_input,
            "independent_attempt": self.independent_attempt,
            "expected_outcome": self.expected_outcome,
            "post_condition": self.post_condition,
            "negative_control": self.negative_control,
        }
        return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationManifest:
    """Immutable frozen manifest for one evaluation set."""
    manifest_id: str
    set_name: str
    frozen_at: int  # wall_time_ns
    generation: str
    cases: tuple[EvaluationCase, ...]
    metadata: dict[str, object] = field(default_factory=dict)
    
    @property
    def content_hash(self) -> str:
        """Hash of all case hashes for integrity."""
        case_hashes = tuple(c.content_hash for c in self.cases)
        canonical = {
            "manifest_id": self.manifest_id,
            "set_name": self.set_name,
            "frozen_at": self.frozen_at,
            "generation": self.generation,
            "case_hashes": case_hashes,
            "metadata": self.metadata,
        }
        return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    
    def to_dict(self) -> dict[str, object]:
        return {
            "manifest_id": self.manifest_id,
            "set_name": self.set_name,
            "frozen_at": self.frozen_at,
            "generation": self.generation,
            "cases": [
                {
                    "case_id": c.case_id,
                    "set_name": c.set_name,
                    "description": c.description,
                    "pre_condition": c.pre_condition,
                    "teaching_input": c.teaching_input,
                    "independent_attempt": c.independent_attempt,
                    "expected_outcome": c.expected_outcome,
                    "post_condition": c.post_condition,
                    "negative_control": c.negative_control,
                    "content_hash": c.content_hash,
                }
                for c in self.cases
            ],
            "metadata": self.metadata,
            "content_hash": self.content_hash,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, object]) -> EvaluationManifest:
        cases = tuple(
            EvaluationCase(
                case_id=c["case_id"],
                set_name=c["set_name"],
                description=c["description"],
                pre_condition=c["pre_condition"],
                teaching_input=c.get("teaching_input"),
                independent_attempt=c["independent_attempt"],
                expected_outcome=c["expected_outcome"],
                post_condition=c["post_condition"],
                negative_control=c.get("negative_control", False),
            )
            for c in data["cases"]
        )
        return cls(
            manifest_id=data["manifest_id"],
            set_name=data["set_name"],
            frozen_at=data["frozen_at"],
            generation=data["generation"],
            cases=cases,
            metadata=data.get("metadata", {}),
        )


class ManifestStore:
    """Immutable manifest storage with integrity verification."""
    
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
    
    def freeze(self, manifest: EvaluationManifest) -> Path:
        """Write immutable manifest; reject mutation."""
        path = self.root / f"{manifest.manifest_id}.json"
        encoded = json.dumps(manifest.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            if existing != encoded:
                raise RuntimeError(f"manifest {manifest.manifest_id} is immutable and cannot be changed")
        else:
            path.write_text(encoded, encoding="utf-8")
        return path
    
    def load(self, manifest_id: str) -> EvaluationManifest:
        """Load and verify manifest integrity."""
        path = self.root / f"{manifest_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"manifest {manifest_id} not found")
        data = json.loads(path.read_text(encoding="utf-8"))
        manifest = EvaluationManifest.from_dict(data)
        
        # Verify content hash matches
        stored_hash = data.get("content_hash")
        if stored_hash and stored_hash != manifest.content_hash:
            raise RuntimeError(f"manifest {manifest_id} integrity check failed")
        
        return manifest
    
    def list_manifests(self, set_name: str | None = None) -> list[str]:
        """List available manifest IDs, optionally filtered by set name."""
        manifests = []
        for path in self.root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if set_name is None or data.get("set_name") == set_name:
                    manifests.append(data["manifest_id"])
            except (json.JSONDecodeError, KeyError):
                continue
        return sorted(manifests)
