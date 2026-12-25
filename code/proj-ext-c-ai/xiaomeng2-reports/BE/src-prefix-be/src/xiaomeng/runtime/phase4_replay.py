"""Read-only, manifest-backed DN replay primitives for Phase 4.

This module never boots a body, writes a ledger, changes a graph, or creates
learning evidence. It only validates immutable inputs and performs in-memory
forward passes against an explicitly selected graph snapshot.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from xiaomeng.neural.compute_subgraph import ComputeSubgraph, SubgraphShape, compute_graph_path
from xiaomeng.neural.graph import DigitalNeuronGraph
from xiaomeng.neural.growth import DNErrorDrivenGrowth, DNTransitionEvidence
from xiaomeng.neural.action_parameters import ActionParameterSchema
from xiaomeng.modalities.vision.observation_encoding import encode_visual_observation
from xiaomeng.neural.dual_prediction import dn_input_vector, observation_bucket_means
from xiaomeng.events.models import CanonicalEvent
from xiaomeng.learning.adaptive_core import ErrorField


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ReplayInput:
    evidence_ref: str
    action_type: str
    parameters: Mapping[str, Any]
    before: tuple[float, ...]
    after: tuple[float, ...]
    before_artifact: Path
    after_artifact: Path


class Phase4Replay:
    """Validate one immutable manifest and provide graph-local forward methods."""

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = Path(manifest_path).resolve(strict=True)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != "phase4-common-input-manifest-v1":
            raise ValueError("unsupported common manifest schema")
        if self.manifest.get("task_learning_verified") is not False:
            raise ValueError("manifest must keep task_learning_verified=false")
        self.root = Path(self.manifest["source_root"]).resolve(strict=True)
        self._check_file("accepted_graph", "accepted_graph_sha256")
        self._check_file("genesis", "genesis_sha256")
        refs = tuple(self.manifest.get("episode_refs", ()))
        if not refs or len(refs) != len(set(refs)):
            raise ValueError("manifest must contain unique episode refs")
        self.inputs = tuple(self._load_input(ref) for ref in refs)
        expected = self.manifest.get("manifest_digest")
        body = dict(self.manifest); body.pop("manifest_digest", None)
        actual = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if expected != actual:
            raise ValueError("manifest digest mismatch")
        if self.manifest.get("episode_count") != len(self.inputs):
            raise ValueError("manifest episode count mismatch")
        source_path = Path(self.manifest["source_report"]).resolve(strict=True)
        if sha256_file(source_path) != self.manifest["source_report_sha256"]:
            raise ValueError("source report hash mismatch")
        source = json.loads(source_path.read_text(encoding="utf-8"))
        source_refs = [row["evidence_ref"] for row in source["predictions"]]
        if source_refs != [item.evidence_ref for item in self.inputs]:
            raise ValueError("manifest refs differ from source report")
        expected_graph = source["pre_registered"]["accepted_graph_hash"]
        if self.graph("accepted").snapshot().snapshot_hash != expected_graph:
            raise ValueError("accepted graph differs from source contract")
        if self.graph("genesis").snapshot().snapshot_hash == expected_graph:
            raise ValueError("genesis cannot replace accepted graph")

    def _check_file(self, path_key: str, digest_key: str) -> Path:
        path = Path(self.manifest[path_key]).resolve(strict=True)
        if self.root not in path.parents:
            raise ValueError(f"{path_key} escapes source root")
        if sha256_file(path) != self.manifest[digest_key]:
            raise ValueError(f"{path_key} digest mismatch")
        return path

    def _load_input(self, ref: str) -> ReplayInput:
        path = (self.root / ref).resolve(strict=True)
        if self.root not in path.parents or path.name != f"{Path(ref).stem}.json":
            raise ValueError(f"invalid episode ref: {ref}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        def event(event_id: str) -> dict[str, Any]:
            event_path = (self.root / "events" / f"{event_id}.json").resolve(strict=True)
            if event_path.parent != self.root / "events":
                raise ValueError(f"{ref}: event escapes root")
            value = json.loads(event_path.read_text(encoding="utf-8"))
            canonical = dict(value)
            expected_hash = canonical.pop("content_hash")
            restored = CanonicalEvent.from_dict(canonical)
            if restored.event_id != event_id or restored.content_hash != expected_hash:
                raise ValueError(f"{ref}: event identity or hash mismatch")
            return value
        keys = ("before_event_id", "action_event_id", "after_event_id", "verification_event_id")
        before_event, action_event, after_event, verification_event = (event(payload[key]) for key in keys)
        from dataclasses import asdict
        from xiaomeng.episodes.repository import EpisodeAssembler
        canonical_events = []
        for raw in (before_event, action_event, after_event, verification_event):
            content = dict(raw)
            content.pop("content_hash")
            canonical_events.append(CanonicalEvent.from_dict(content))
        rebuilt = EpisodeAssembler().assemble(
            before=canonical_events[0], action=canonical_events[1], after=canonical_events[2],
            verification=canonical_events[3], prediction_id=payload["prediction_id"],
            authorization_ref=payload["authorization_ref"], execution_ref=payload["execution_ref"],
            generation=payload["generation"], action_key=payload["action_key"],
            error_attribution=payload["error_attribution"])
        if json.loads(json.dumps(asdict(rebuilt))) != payload or rebuilt.episode_id != Path(ref).stem:
            raise ValueError(f"{ref}: episode reconstruction mismatch")
        action_payload = action_event.get("payload", {})
        def artifact(event_payload: Mapping[str, Any]) -> Path:
            value = (event_payload.get("artifact") or {}).get("path")
            if not value: raise ValueError(f"{ref}: missing frame artifact")
            result = Path(value).resolve(strict=True)
            if self.root not in result.parents: raise ValueError(f"{ref}: artifact escapes root")
            metadata = event_payload["artifact"]
            if result.stat().st_size != metadata["size_bytes"] or sha256_file(result) != metadata["sha256"]:
                raise ValueError(f"{ref}: artifact hash or size mismatch")
            if event_payload["payload"].get("color_order") != "BGRA":
                raise ValueError(f"{ref}: unsupported frame color order")
            return result
        return ReplayInput(
            evidence_ref=Path(ref).stem,
            action_type=str(action_payload.get("action_type") or ""),
            parameters=dict(action_payload.get("action_parameters") or {}),
            before=(), after=(), before_artifact=artifact(before_event), after_artifact=artifact(after_event))

    def _subgraph(self, graph: DigitalNeuronGraph) -> ComputeSubgraph:
        contract_path = Path(self.manifest["genesis"]).parent / "forward_contract.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        shape_data = dict(json.loads(Path(self.manifest["genesis"]).read_text(encoding="utf-8"))["shape"])
        digest = shape_data.pop("action_schema_digest")
        schema = ActionParameterSchema.from_dict(contract["action_schema"])
        if schema.digest() != digest: raise ValueError("action schema digest mismatch")
        shape = SubgraphShape(**shape_data, action_schema=schema)
        subgraph = ComputeSubgraph(subject_id=graph.subject_id, shape=shape, path=None)
        subgraph.adopt_graph(graph)
        return subgraph

    def graph(self, kind: str) -> DigitalNeuronGraph:
        if kind == "accepted":
            graph = DigitalNeuronGraph.restore(Path(self.manifest["accepted_graph"]))
            if graph.snapshot().snapshot_hash != self.manifest.get("accepted_graph_snapshot_hash", graph.snapshot().snapshot_hash):
                raise ValueError("accepted graph snapshot mismatch")
            return graph
        if kind == "genesis":
            payload = json.loads(Path(self.manifest["genesis"]).read_text(encoding="utf-8"))
            graph = DigitalNeuronGraph.from_snapshot(payload["snapshot"])
            if graph.snapshot().snapshot_hash != payload["graph_hash"]: raise ValueError("genesis graph hash mismatch")
            return graph
        raise ValueError(f"unknown graph kind: {kind}")

    def consume_feedback(self, cognition: Any, error: ErrorField, item: ReplayInput, *, enabled: bool) -> dict[str, Any]:
        before = cognition.feedback_snapshot()
        cognition.consume_error_feedback(error, item.action_type, item.parameters, enabled=enabled)
        after = cognition.feedback_snapshot()
        return {'enabled': enabled, 'before': before, 'after': after, 'error': error.to_dict()}

    def forward(self, kind: str, item: ReplayInput, parameters: Mapping[str, Any] | None = None) -> tuple[float, ...]:
        graph = self.graph(kind)
        subgraph = self._subgraph(graph)
        pixels = np.load(item.before_artifact, allow_pickle=False)
        values = encode_visual_observation(pixels, color_order="BGRA")
        inputs = dn_input_vector(values, subgraph.shape.input_dim)
        params = dict(item.parameters if parameters is None else parameters)
        result = subgraph.predict_with_parameters(inputs, item.action_type, params)
        if result is None: raise ValueError(f"{item.evidence_ref}: forward abstained")
        return tuple(float(x) for x in result.prediction)
