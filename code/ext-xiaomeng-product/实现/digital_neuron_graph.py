"""A modality-neutral, data-only growing topology substrate.

This module intentionally does not interpret activity or attach meaning to labels.  It
only stores fixed-width numeric states and validates explicit topology mutations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
from types import MappingProxyType


LIFECYCLES = frozenset({"CANDIDATE", "SHADOW", "VERIFIED", "RETIRED", "QUARANTINED"})
OPERATIONS = frozenset({"CREATE", "CONNECT", "COMPOSE", "COPY", "SPLIT", "MERGE", "RETIRE"})


class GraphError(ValueError):
    """Base class for rejected graph requests."""


class ValidationError(GraphError):
    pass


class BudgetExceeded(GraphError):
    pass


class RevisionConflict(GraphError):
    pass


def _json_value(value: Any) -> Any:
    """Return a deterministic JSON-safe representation, rejecting ambiguous values."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError("non-finite values are not JSON-safe")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationError("JSON object keys must be strings")
            result[key] = _json_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    raise ValidationError(f"value is not JSON-safe: {type(value).__name__}")


def _canonical(value: Any) -> str:
    return json.dumps(_json_value(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    return value


def _sequence(value: Any, name: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValidationError(f"{name} must be a sequence")
    return tuple(value)


def _vector(value: Any, name: str = "latent_state") -> tuple[float | int, ...]:
    values = _sequence(value, name)
    out = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValidationError(f"{name} must contain only numbers")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValidationError(f"{name} must contain finite numbers")
        out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class Lineage:
    parent: str | None = None
    children: tuple[str, ...] = field(default_factory=tuple)
    replaced_by: str | None = None

    def __post_init__(self) -> None:
        if self.parent is not None:
            _text(self.parent, "lineage.parent")
        children = tuple(_text(x, "lineage.children item") for x in self.children)
        if self.replaced_by is not None:
            _text(self.replaced_by, "lineage.replaced_by")
        object.__setattr__(self, "children", children)

    def as_dict(self) -> dict[str, Any]:
        return {"parent": self.parent, "children": list(self.children), "replaced_by": self.replaced_by}


@dataclass(frozen=True)
class NeuralNode:
    node_id: str
    node_kind: str
    latent_state: tuple[float | int, ...]
    activation: float = 0.0
    uncertainty: float = 1.0
    layer: int = 0
    timescale: float = 1.0
    lineage: Lineage = field(default_factory=Lineage)
    scope: str = "default"
    evidence_refs: tuple[str, ...] = field(default_factory=tuple)
    lifecycle: str = "CANDIDATE"
    created_revision: int = 0
    updated_revision: int = 0

    def __post_init__(self) -> None:
        _text(self.node_id, "node_id")
        _text(self.node_kind, "node_kind")
        object.__setattr__(self, "latent_state", _vector(self.latent_state))
        for name in ("activation", "uncertainty", "timescale"):
            number = getattr(self, name)
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(float(number)):
                raise ValidationError(f"{name} must be finite numeric")
        if not 0.0 <= float(self.activation) <= 1.0 or not 0.0 <= float(self.uncertainty) <= 1.0:
            raise ValidationError("activation and uncertainty must be between 0 and 1")
        if not isinstance(self.layer, int) or isinstance(self.layer, bool) or self.layer < 0:
            raise ValidationError("layer must be a non-negative integer")
        if float(self.timescale) <= 0:
            raise ValidationError("timescale must be positive")
        if not isinstance(self.lineage, Lineage):
            object.__setattr__(self, "lineage", Lineage(**dict(self.lineage)))
        _text(self.scope, "scope")
        refs = tuple(_text(x, "evidence_refs item") for x in self.evidence_refs)
        object.__setattr__(self, "evidence_refs", refs)
        if self.lifecycle not in LIFECYCLES:
            raise ValidationError("unsupported lifecycle")
        if not isinstance(self.created_revision, int) or self.created_revision < 0:
            raise ValidationError("created_revision must be non-negative integer")
        if not isinstance(self.updated_revision, int) or self.updated_revision < self.created_revision:
            raise ValidationError("updated_revision must be >= created_revision")
        if self.node_id != "pending" and self.node_id != _digest(self.content()):
            raise ValidationError("node_id must be sha256(canonical node content)")

    @property
    def parent(self) -> str | None:
        return self.lineage.parent

    @property
    def children(self) -> tuple[str, ...]:
        return self.lineage.children

    @property
    def replaced_by(self) -> str | None:
        return self.lineage.replaced_by

    def content(self) -> dict[str, Any]:
        # Stable identity excludes mutable tombstone state and replacement metadata.
        lineage = {"parent": self.lineage.parent, "children": list(self.lineage.children), "replaced_by": None}
        return {"node_kind": self.node_kind, "latent_state": list(self.latent_state),
                "activation": self.activation, "uncertainty": self.uncertainty, "layer": self.layer,
                "timescale": self.timescale, "lineage": lineage, "scope": self.scope,
                "evidence_refs": list(self.evidence_refs)}

    def as_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, **self.content(), "lifecycle": self.lifecycle,
                "created_revision": self.created_revision, "updated_revision": self.updated_revision}


@dataclass(frozen=True)
class NeuralEdge:
    edge_id: str
    source_node: str
    target_node: str
    edge_kind: str
    lifecycle: str = "CANDIDATE"
    scope: str = "default"
    evidence_refs: tuple[str, ...] = field(default_factory=tuple)
    created_revision: int = 0
    updated_revision: int = 0

    def __post_init__(self) -> None:
        for name in ("edge_id", "source_node", "target_node", "edge_kind", "scope"):
            _text(getattr(self, name), name)
        if self.source_node == self.target_node:
            raise ValidationError("self edges are not supported")
        if self.lifecycle not in LIFECYCLES:
            raise ValidationError("unsupported lifecycle")
        object.__setattr__(self, "evidence_refs", tuple(_text(x, "evidence_refs item") for x in self.evidence_refs))
        if not isinstance(self.created_revision, int) or self.created_revision < 0:
            raise ValidationError("created_revision must be non-negative integer")
        if not isinstance(self.updated_revision, int) or self.updated_revision < self.created_revision:
            raise ValidationError("updated_revision must be >= created_revision")
        if self.edge_id != "pending" and self.edge_id != _digest(self.content()):
            raise ValidationError("edge_id must be sha256(canonical edge content)")

    def content(self) -> dict[str, Any]:
        # Edge lifecycle is mutable; endpoints and explicit evidence define identity.
        return {"source_node": self.source_node, "target_node": self.target_node,
                "edge_kind": self.edge_kind, "scope": self.scope,
                "evidence_refs": list(self.evidence_refs)}

    def as_dict(self) -> dict[str, Any]:
        return {"edge_id": self.edge_id, **self.content(), "lifecycle": self.lifecycle,
                "created_revision": self.created_revision, "updated_revision": self.updated_revision}


@dataclass(frozen=True)
class TopologyMutation:
    operation: str
    expected_revision: int
    payload: Mapping[str, Any]
    evidence_refs: tuple[str, ...]
    support: tuple[Any, ...]
    counterexamples: tuple[Any, ...]
    holdout_markers: tuple[Any, ...]
    mutation_id: str = ""
    lifecycle: str = "CANDIDATE"

    def __post_init__(self) -> None:
        operation = _text(self.operation, "operation").upper()
        if operation not in OPERATIONS:
            raise ValidationError("unsupported operation")
        object.__setattr__(self, "operation", operation)
        if not isinstance(self.expected_revision, int) or self.expected_revision < 0:
            raise ValidationError("expected_revision must be non-negative integer")
        if not isinstance(self.payload, Mapping):
            raise ValidationError("payload must be a mapping")
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))
        object.__setattr__(self, "evidence_refs", tuple(_text(x, "evidence_refs item") for x in self.evidence_refs))
        for name in ("support", "counterexamples", "holdout_markers"):
            object.__setattr__(self, name, _sequence(getattr(self, name), name))
        if self.lifecycle not in LIFECYCLES:
            raise ValidationError("unsupported lifecycle")
        calculated = self.digest()
        if self.mutation_id and self.mutation_id != calculated:
            raise ValidationError("mutation_id does not match canonical content")
        object.__setattr__(self, "mutation_id", calculated)

    def canonical_content(self) -> dict[str, Any]:
        return {"operation": self.operation, "expected_revision": self.expected_revision,
                "payload": self.payload, "evidence_refs": list(self.evidence_refs),
                "support": list(self.support), "counterexamples": list(self.counterexamples),
                "holdout_markers": list(self.holdout_markers), "lifecycle": self.lifecycle}

    def digest(self) -> str:
        return _digest(self.canonical_content())

    @property
    def digest_id(self) -> str:
        return self.mutation_id


@dataclass(frozen=True)
class GraphSnapshot:
    schema_version: int
    subject_id: str
    revision: int
    latent_dim: int | None
    nodes: tuple[NeuralNode, ...]
    edges: tuple[NeuralEdge, ...]
    mutation_digests: tuple[str, ...]
    budgets: Mapping[str, int]
    snapshot_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.schema_version, int) or self.schema_version < 1:
            raise ValidationError("invalid snapshot schema_version")
        _text(self.subject_id, "subject_id")
        if not isinstance(self.revision, int) or self.revision < 0:
            raise ValidationError("snapshot revision must be non-negative integer")
        if self.latent_dim is not None and (not isinstance(self.latent_dim, int) or self.latent_dim < 0):
            raise ValidationError("invalid snapshot latent_dim")
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "edges", tuple(self.edges))
        object.__setattr__(self, "mutation_digests", tuple(self.mutation_digests))
        object.__setattr__(self, "budgets", MappingProxyType(dict(self.budgets)))
        _text(self.snapshot_hash, "snapshot_hash")

    def content(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "subject_id": self.subject_id,
                "revision": self.revision, "latent_dim": self.latent_dim,
                "nodes": [node.as_dict() for node in self.nodes],
                "edges": [edge.as_dict() for edge in self.edges],
                "mutation_digests": list(self.mutation_digests), "budgets": dict(self.budgets)}

    def as_dict(self) -> dict[str, Any]:
        return {**self.content(), "snapshot_hash": self.snapshot_hash}

    def verify(self) -> bool:
        return self.snapshot_hash == _digest(self.content())


class DigitalNeuronGraph:
    """Single-owner graph with compare-and-swap, budgeted atomic mutations."""

    schema_version = 1

    def __init__(self, *, subject_id: str = "default", latent_dim: int | None = None,
                 max_nodes: int = 10000, max_edges: int = 20000, max_mutations: int = 10000,
                 max_latent_values: int = 1000000, per_mutation_nodes: int = 100) -> None:
        self.subject_id = _text(subject_id, "subject_id")
        if latent_dim is not None and (not isinstance(latent_dim, int) or latent_dim < 0):
            raise ValidationError("latent_dim must be non-negative integer or None")
        self.latent_dim = latent_dim
        self._budgets = {"max_nodes": max_nodes, "max_edges": max_edges, "max_mutations": max_mutations,
                         "max_latent_values": max_latent_values, "per_mutation_nodes": per_mutation_nodes}
        if any(not isinstance(v, int) or v < 0 for v in self._budgets.values()):
            raise ValidationError("budgets must be non-negative integers")
        self._revision = 0
        self._nodes: dict[str, NeuralNode] = {}
        self._edges: dict[str, NeuralEdge] = {}
        self._mutation_digests: list[str] = []
        self._observations: list[dict[str, Any]] = []
        self._activity_dim: int | None = None

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def nodes(self) -> tuple[NeuralNode, ...]:
        return tuple(self._nodes.values())

    @property
    def edges(self) -> tuple[NeuralEdge, ...]:
        return tuple(self._edges.values())

    @property
    def active_nodes(self) -> tuple[NeuralNode, ...]:
        return tuple(n for n in self._nodes.values() if n.lifecycle == "VERIFIED")

    @property
    def active_edges(self) -> tuple[NeuralEdge, ...]:
        active = {n.node_id for n in self.active_nodes}
        return tuple(e for e in self._edges.values() if e.lifecycle == "VERIFIED" and e.source_node in active and e.target_node in active)

    def node(self, node_id: str) -> NeuralNode | None:
        return self._nodes.get(node_id)

    def edge(self, edge_id: str) -> NeuralEdge | None:
        return self._edges.get(edge_id)

    def observe_activity(self, vector: Sequence[float | int], *, source: str, episode: str) -> str:
        values = _vector(vector, "activity")
        _text(source, "source")
        _text(episode, "episode")
        if self._activity_dim is None:
            self._activity_dim = len(values)
        elif len(values) != self._activity_dim:
            raise ValidationError("activity vector width mismatch")
        record = {"subject_id": self.subject_id, "source": source, "episode": episode, "vector": list(values)}
        digest = _digest(record)
        self._observations.append({**record, "digest": digest})
        return digest

    def propose_mutation(self, operation: str, *, payload: Mapping[str, Any] | None = None,
                         expected_revision: int | None = None, evidence_refs: Sequence[str] = (),
                         support: Sequence[Any] = (), counterexamples: Sequence[Any] = (),
                         holdout_markers: Sequence[Any] = (), lifecycle: str = "CANDIDATE",
                         mutation_id: str = "") -> TopologyMutation:
        return TopologyMutation(operation=operation, expected_revision=self.revision if expected_revision is None else expected_revision,
                                 payload={} if payload is None else payload, evidence_refs=tuple(evidence_refs),
                                 support=tuple(support), counterexamples=tuple(counterexamples),
                                 holdout_markers=tuple(holdout_markers), mutation_id=mutation_id, lifecycle=lifecycle)

    def _validate_evidence(self, mutation: TopologyMutation) -> None:
        groups = [mutation.evidence_refs, mutation.support, mutation.counterexamples, mutation.holdout_markers]
        if any(not group for group in groups):
            raise ValidationError("independent evidence_refs, support, counterexamples, and holdout_markers are required")
        refs = list(mutation.evidence_refs)
        if len(refs) < 2 or len(set(refs)) != len(refs):
            raise ValidationError("at least two independent evidence_refs are required")
        if len({repr(x) for x in mutation.support}) != len(mutation.support):
            raise ValidationError("support items must be independent")
        _json_value(mutation.payload)
        for group in groups[1:]:
            _json_value(list(group))

    def validate_mutation(self, mutation: TopologyMutation) -> bool:
        if not isinstance(mutation, TopologyMutation):
            raise ValidationError("expected TopologyMutation")
        self._validate_evidence(mutation)
        if mutation.expected_revision != self.revision and mutation.mutation_id not in self._mutation_digests:
            raise RevisionConflict(f"expected revision {mutation.expected_revision}, current {self.revision}")
        payload = mutation.payload
        op = mutation.operation
        if op == "CREATE":
            self._node_from_spec(payload.get("node", payload), self.revision + 1, mutation)
        elif op == "CONNECT":
            self._edge_from_spec(payload, self.revision + 1, mutation)
        elif op in {"COMPOSE", "COPY", "SPLIT", "MERGE"}:
            if op == "COPY":
                source = _text(payload.get("source_node"), "source_node")
                if source not in self._nodes: raise ValidationError("copy source does not exist")
                self._node_from_spec(self._derived_spec(payload, source, mutation, parent=source), self.revision + 1, mutation)
            elif op == "COMPOSE":
                ids = tuple(payload.get("source_nodes", payload.get("input_nodes", ())))
                if len(ids) < 2 or any(x not in self._nodes for x in ids): raise ValidationError("compose requires existing source_nodes")
                self._node_from_spec(self._derived_spec(payload, ids[0], mutation, parent=None), self.revision + 1, mutation)
            elif op == "SPLIT":
                source = _text(payload.get("source_node"), "source_node")
                if source not in self._nodes: raise ValidationError("split source does not exist")
                specs = payload.get("nodes", payload.get("children"))
                if not isinstance(specs, Sequence) or isinstance(specs, (str, bytes)) or not specs: raise ValidationError("split requires nodes")
                if len(specs) > self._budgets["per_mutation_nodes"]: raise BudgetExceeded("per-mutation node budget exceeded")
                for spec in specs: self._node_from_spec(self._derived_spec(spec, source, mutation, parent=source), self.revision + 1, mutation)
            else:
                ids = tuple(payload.get("source_nodes", payload.get("input_nodes", ())))
                if len(ids) < 2 or any(x not in self._nodes for x in ids): raise ValidationError("merge requires existing source_nodes")
                self._node_from_spec(self._derived_spec(payload, ids[0], mutation, parent=None), self.revision + 1, mutation)
        elif op == "RETIRE":
            target = _text(payload.get("node_id", payload.get("source_node")), "node_id")
            if target not in self._nodes: raise ValidationError("retire target does not exist")
            if self._nodes[target].lifecycle == "RETIRED": raise ValidationError("node is already retired")
        return True

    def _node_from_spec(self, spec: Mapping[str, Any], revision: int, mutation: TopologyMutation, *, forced_lineage: Lineage | None = None) -> NeuralNode:
        if not isinstance(spec, Mapping): raise ValidationError("node spec must be a mapping")
        data = dict(spec)
        data.setdefault("evidence_refs", mutation.evidence_refs)
        data.setdefault("lifecycle", mutation.lifecycle)
        if forced_lineage is not None: data["lineage"] = forced_lineage
        if "lineage" in data and not isinstance(data["lineage"], Lineage): data["lineage"] = Lineage(**dict(data["lineage"]))
        node = NeuralNode(node_id=data.pop("node_id", "pending"), created_revision=revision, updated_revision=revision, **data)
        expected = _digest(node.content())
        if node.node_id == "pending": object.__setattr__(node, "node_id", expected)
        elif node.node_id != expected: raise ValidationError("node_id must be sha256(canonical node content)")
        if self.latent_dim is not None and len(node.latent_state) != self.latent_dim: raise ValidationError("latent_state width mismatch")
        return node

    def _edge_from_spec(self, spec: Mapping[str, Any], revision: int, mutation: TopologyMutation) -> NeuralEdge:
        data = dict(spec)
        data.setdefault("evidence_refs", mutation.evidence_refs)
        data.setdefault("lifecycle", mutation.lifecycle)
        data.pop("edge_id", None)
        edge = NeuralEdge(edge_id="pending", created_revision=revision, updated_revision=revision, **data)
        edge_id = _digest(edge.content())
        return NeuralEdge(edge_id=edge_id, created_revision=revision, updated_revision=revision,
                          lifecycle=edge.lifecycle, **edge.content())

    def _derived_spec(self, payload: Mapping[str, Any], source: str, mutation: TopologyMutation, parent: str | None = None) -> dict[str, Any]:
        spec = dict(payload.get("node", payload)) if isinstance(payload, Mapping) else {}
        for key in ("source_node", "source_nodes", "input_nodes", "nodes", "children", "node_id"):
            spec.pop(key, None)
        if parent is not None:
            spec["lineage"] = {"parent": parent, "children": [], "replaced_by": None}
        spec.setdefault("evidence_refs", mutation.evidence_refs)
        return spec

    def commit_mutation(self, mutation: TopologyMutation) -> str:
        digest = mutation.mutation_id if isinstance(mutation, TopologyMutation) else ""
        if digest in self._mutation_digests:
            return digest
        self.validate_mutation(mutation)
        if len(self._mutation_digests) >= self._budgets["max_mutations"]: raise BudgetExceeded("mutation budget exceeded")
        # Work entirely on copies; state is swapped only after all checks and operations pass.
        nodes = dict(self._nodes)
        edges = dict(self._edges)
        new_revision = self.revision + 1
        created_nodes = 0
        op, payload = mutation.operation, mutation.payload
        if op == "CREATE":
            node = self._node_from_spec(payload.get("node", payload), new_revision, mutation)
            if node.node_id in nodes: raise ValidationError("node already exists")
            nodes[node.node_id] = node; created_nodes = 1
        elif op == "CONNECT":
            edge = self._edge_from_spec(payload, new_revision, mutation)
            if edge.source_node not in nodes or edge.target_node not in nodes: raise ValidationError("edge endpoint does not exist")
            if edge.edge_id in edges: raise ValidationError("edge already exists")
            edges[edge.edge_id] = edge
        elif op in {"COPY", "COMPOSE", "SPLIT", "MERGE"}:
            if op == "COPY":
                source = payload["source_node"]; node = self._node_from_spec(self._derived_spec(payload, source, mutation, parent=source), new_revision, mutation)
                if node.node_id in nodes: raise ValidationError("copied node already exists")
                nodes[node.node_id] = node; created_nodes = 1
            elif op == "COMPOSE":
                ids = tuple(payload.get("source_nodes", payload.get("input_nodes", ()))); node = self._node_from_spec(self._derived_spec(payload, ids[0], mutation, parent=None), new_revision, mutation)
                if node.node_id in nodes: raise ValidationError("composed node already exists")
                nodes[node.node_id] = node; created_nodes = 1
            elif op == "SPLIT":
                source = payload["source_node"]; specs = payload.get("nodes", payload.get("children")); made = []
                for spec in specs:
                    node = self._node_from_spec(self._derived_spec(spec, source, mutation, parent=source), new_revision, mutation)
                    if node.node_id in nodes or node.node_id in made: raise ValidationError("split node already exists")
                    nodes[node.node_id] = node; made.append(node.node_id)
                created_nodes = len(made)
            else:
                ids = tuple(payload.get("source_nodes", payload.get("input_nodes", ()))); node = self._node_from_spec(self._derived_spec(payload, ids[0], mutation, parent=None), new_revision, mutation)
                if node.node_id in nodes: raise ValidationError("merged node already exists")
                nodes[node.node_id] = node; created_nodes = 1
                for old_id in ids:
                    old = nodes[old_id]
                    nodes[old_id] = NeuralNode(**{**old.as_dict(), "lifecycle": "RETIRED", "lineage": {**old.lineage.as_dict(), "replaced_by": node.node_id}, "updated_revision": new_revision})
                self._migrate_edges(edges, ids, node.node_id, new_revision)
        elif op == "RETIRE":
            target = payload.get("node_id", payload.get("source_node")); old = nodes[target]
            nodes[target] = NeuralNode(**{**old.as_dict(), "lifecycle": "RETIRED", "updated_revision": new_revision})
            for edge_id, edge in list(edges.items()):
                if edge.source_node == target or edge.target_node == target:
                    edges[edge_id] = NeuralEdge(**{**edge.as_dict(), "lifecycle": "RETIRED", "updated_revision": new_revision})
        if len(nodes) > self._budgets["max_nodes"] or len(edges) > self._budgets["max_edges"]: raise BudgetExceeded("node or edge budget exceeded")
        if created_nodes > self._budgets["per_mutation_nodes"]: raise BudgetExceeded("per-mutation node budget exceeded")
        latent_values = sum(len(n.latent_state) for n in nodes.values())
        if latent_values > self._budgets["max_latent_values"]: raise BudgetExceeded("latent value budget exceeded")
        # Ensure every operation's resulting graph is internally sound before swap.
        self._check_graph(nodes, edges)
        self._nodes, self._edges = nodes, edges
        self._revision = new_revision
        self._mutation_digests.append(digest)
        if self.latent_dim is None and nodes: self.latent_dim = len(next(iter(nodes.values())).latent_state)
        return digest

    @staticmethod
    def _migrate_edges(edges: dict[str, NeuralEdge], old_ids: Sequence[str], new_id: str, revision: int) -> None:
        old_set = set(old_ids)
        for edge_id, edge in list(edges.items()):
            if edge.source_node not in old_set and edge.target_node not in old_set: continue
            source = new_id if edge.source_node in old_set else edge.source_node
            target = new_id if edge.target_node in old_set else edge.target_node
            edges[edge_id] = NeuralEdge(**{**edge.as_dict(), "source_node": source, "target_node": target,
                                            "edge_id": "pending", "updated_revision": revision}) if source != target else NeuralEdge(**{**edge.as_dict(), "lifecycle": "RETIRED", "updated_revision": revision})
            if source != target:
                migrated = edges.pop(edge_id)
                new_edge_id = _digest(migrated.content())
                edges[new_edge_id] = NeuralEdge(**{**migrated.as_dict(), "edge_id": new_edge_id})

    @staticmethod
    def _check_graph(nodes: Mapping[str, NeuralNode], edges: Mapping[str, NeuralEdge]) -> None:
        for node_id, node in nodes.items():
            if node_id != _digest(node.content()): raise ValidationError("node stable ID invariant failed")
        for edge_id, edge in edges.items():
            if edge_id != _digest(edge.content()): raise ValidationError("edge stable ID invariant failed")
            if edge.source_node not in nodes or edge.target_node not in nodes: raise ValidationError("edge endpoint missing")
            if edge.lifecycle == "VERIFIED" and (nodes[edge.source_node].lifecycle != "VERIFIED" or nodes[edge.target_node].lifecycle != "VERIFIED"):
                raise ValidationError("verified edge cannot have inactive endpoint")

    def propose_create(self, *, node_kind: str, latent_state: Sequence[float | int], scope: str = "default", **evidence: Any) -> TopologyMutation:
        return self.propose_mutation("CREATE", payload={"node_kind": node_kind, "latent_state": list(latent_state), "scope": scope}, **evidence)

    def propose_connect(self, source_node: str, target_node: str, *, edge_kind: str, scope: str = "default", **evidence: Any) -> TopologyMutation:
        return self.propose_mutation("CONNECT", payload={"source_node": source_node, "target_node": target_node, "edge_kind": edge_kind, "scope": scope}, **evidence)

    def propose_copy(self, source_node: str, *, node_kind: str | None = None, latent_state: Sequence[float | int] | None = None, scope: str | None = None, **evidence: Any) -> TopologyMutation:
        source = self.node(source_node)
        if source is None: raise ValidationError("copy source does not exist")
        node = {"node_kind": source.node_kind if node_kind is None else node_kind,
                "latent_state": list(source.latent_state) if latent_state is None else list(latent_state),
                "scope": source.scope if scope is None else scope}
        return self.propose_mutation("COPY", payload={"source_node": source_node, "node": node}, **evidence)

    def propose_compose(self, source_nodes: Sequence[str], *, node_kind: str, latent_state: Sequence[float | int], scope: str = "default", **evidence: Any) -> TopologyMutation:
        if len(tuple(source_nodes)) < 2: raise ValidationError("compose requires at least two source nodes")
        return self.propose_mutation("COMPOSE", payload={"source_nodes": list(source_nodes), "node": {"node_kind": node_kind, "latent_state": list(latent_state), "scope": scope}}, **evidence)

    def propose_split(self, source_node: str, children: Sequence[Mapping[str, Any]], **evidence: Any) -> TopologyMutation:
        return self.propose_mutation("SPLIT", payload={"source_node": source_node, "nodes": list(children)}, **evidence)

    def propose_merge(self, source_nodes: Sequence[str], *, node_kind: str, latent_state: Sequence[float | int], scope: str = "default", **evidence: Any) -> TopologyMutation:
        if len(tuple(source_nodes)) < 2: raise ValidationError("merge requires at least two source nodes")
        return self.propose_mutation("MERGE", payload={"source_nodes": list(source_nodes), "node": {"node_kind": node_kind, "latent_state": list(latent_state), "scope": scope}}, **evidence)

    def propose_retire(self, node_id: str, **evidence: Any) -> TopologyMutation:
        return self.propose_mutation("RETIRE", payload={"node_id": node_id}, **evidence)

    def snapshot(self) -> GraphSnapshot:
        snap = GraphSnapshot(self.schema_version, self.subject_id, self.revision, self.latent_dim,
                             tuple(self._nodes.values()), tuple(self._edges.values()), tuple(self._mutation_digests), dict(self._budgets), "0" * 64)
        return GraphSnapshot(**{**snap.__dict__, "snapshot_hash": _digest(snap.content())})

    @classmethod
    def from_snapshot(cls, snapshot: GraphSnapshot | Mapping[str, Any]) -> "DigitalNeuronGraph":
        if isinstance(snapshot, Mapping): snapshot = cls._snapshot_from_dict(snapshot)
        if not isinstance(snapshot, GraphSnapshot) or not snapshot.verify(): raise ValidationError("snapshot hash mismatch or invalid snapshot")
        graph = cls(subject_id=snapshot.subject_id, latent_dim=snapshot.latent_dim, **snapshot.budgets)
        graph._revision = snapshot.revision; graph._nodes = {n.node_id: n for n in snapshot.nodes}; graph._edges = {e.edge_id: e for e in snapshot.edges}; graph._mutation_digests = list(snapshot.mutation_digests)
        graph._check_graph(graph._nodes, graph._edges)
        if len(graph._nodes) > graph._budgets["max_nodes"] or len(graph._edges) > graph._budgets["max_edges"]: raise ValidationError("snapshot exceeds budget")
        return graph

    @staticmethod
    def _snapshot_from_dict(data: Mapping[str, Any]) -> GraphSnapshot:
        try:
            nodes = tuple(NeuralNode(**{**item, "lineage": Lineage(**item.get("lineage", {})), "latent_state": tuple(item["latent_state"]), "evidence_refs": tuple(item.get("evidence_refs", ()))}) for item in data["nodes"])
            edges = tuple(NeuralEdge(**{**item, "evidence_refs": tuple(item.get("evidence_refs", ()))}) for item in data["edges"])
            return GraphSnapshot(data["schema_version"], data["subject_id"], data["revision"], data.get("latent_dim"), nodes, edges, tuple(data["mutation_digests"]), dict(data["budgets"]), data["snapshot_hash"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError("malformed snapshot") from exc

    def save(self, path: str | os.PathLike[str]) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical(self.snapshot().as_dict()).encode("utf-8")
        fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=str(destination.parent))
        try:
            with os.fdopen(fd, "wb") as handle: handle.write(payload); handle.flush(); os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)

    @classmethod
    def restore(cls, path: str | os.PathLike[str]) -> "DigitalNeuronGraph":
        try:
            with open(path, "rb") as handle: data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationError("cannot read snapshot") from exc
        return cls.from_snapshot(data)


# Short alias is useful to callers that refer to the substrate as Graph.
DigitalGraph = DigitalNeuronGraph

__all__ = ["DigitalNeuronGraph", "DigitalGraph", "NeuralNode", "NeuralEdge", "TopologyMutation", "GraphSnapshot", "Lineage", "GraphError", "ValidationError", "BudgetExceeded", "RevisionConflict", "LIFECYCLES", "OPERATIONS"]
