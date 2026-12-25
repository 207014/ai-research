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
OPERATIONS = frozenset({"CREATE", "CONNECT", "COMPOSE", "COPY", "SPLIT", "MERGE", "RETIRE", "TRANSITION"})

# §H2/S2 声明常量：预览轻克隆。取值即合同版本；未声明（None）＝今天的行为
# （逐位不变）：预览走 `snapshot()` + `from_snapshot()`，每次重算内容摘要
# （实测 0.158 s/次）并重跑一遍全量拓扑校验（实测 0.142 s/次）。
# 声明后，**只读预览**用的克隆改走 `preview_clone()`：按引用共享节点/边对象、
# 继承来源图的已验证集合与内容摘要，不重算摘要、不重跑全量校验；克隆被显式标记为
# `preview_only`，任何落盘（`save`）失败闭合。为什么这是安全的：节点/边是冻结
# dataclass、提交走 dict 副本，"克隆"与来源图共享的是**不可变**对象；而
# `from_snapshot` 的那两次重算保护的是"恢复一条不可信字节流"，预览克隆的来源是
# **本进程内已经验证过**的图，两者保护的对象不同。
PREVIEW_CLONE_POLICY = "preview-clone-no-rehash-v1"

# M-G1 deviation registry item 5: a general lifecycle TRANSITION operation
# (same node id, new lifecycle; the same node-replacement pattern RETIRE
# already uses).  Without it, CANDIDATE -> SHADOW -> VERIFIED progression of
# grown nodes could not be expressed on the topology.
_LEGAL_TRANSITIONS = {
    "CANDIDATE": frozenset({"SHADOW", "VERIFIED", "QUARANTINED", "RETIRED"}),
    "SHADOW": frozenset({"VERIFIED", "QUARANTINED", "RETIRED"}),
    "VERIFIED": frozenset({"RETIRED"}),
    "QUARANTINED": frozenset({"CANDIDATE", "RETIRED"}),
    "RETIRED": frozenset(),
}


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


def _check_edge_links(edge: NeuralEdge, nodes: Mapping[str, NeuralNode]) -> None:
    """边的**跨对象**不变式：端点存在，且 VERIFIED 边的两个端点必须 VERIFIED。

    这两个判据依赖其它对象（节点），因此不能随节点/边自身的内容摘要一起被
    "只校验一次"缓存下来：任何一次节点生命周期变化都必须重新检查受影响的边。
    """
    source = nodes.get(edge.source_node)
    target = nodes.get(edge.target_node)
    if source is None or target is None:
        raise ValidationError("edge endpoint missing")
    if edge.lifecycle == "VERIFIED" and (source.lifecycle != "VERIFIED"
                                         or target.lifecycle != "VERIFIED"):
        raise ValidationError("verified edge cannot have inactive endpoint")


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

    # Deviation registry (docs/architecture/m-g0-dn-growth-migration-spec.md §2):
    # 1) max_nodes/max_edges/max_mutations/max_latent_values default to None:
    #    None means no count ceiling; growth is governed by the unified storage
    #    budget instead of fixed numeric caps.  Explicit integers keep the
    #    original per-count validation (backward compatible).
    # 2) per_mutation_nodes stays a fixed integer: it is a single-mutation
    #    atomicity guardrail (never write half a graph), not a growth cap.
    # 3) storage_budget is an optional duck-typed meter exposing
    #    ``check(planned_bytes)``; when not injected, behavior is byte-identical
    #    to the source module.
    _UNBOUNDED_BUDGETS = ("max_nodes", "max_edges", "max_mutations", "max_latent_values")

    def __init__(self, *, subject_id: str = "default", latent_dim: int | None = None,
                 max_nodes: int | None = None, max_edges: int | None = None, max_mutations: int | None = None,
                 max_latent_values: int | None = None, per_mutation_nodes: int = 100,
                 storage_budget: Any | None = None) -> None:
        self.subject_id = _text(subject_id, "subject_id")
        if latent_dim is not None and (not isinstance(latent_dim, int) or latent_dim < 0):
            raise ValidationError("latent_dim must be non-negative integer or None")
        self.latent_dim = latent_dim
        self._budgets = {"max_nodes": max_nodes, "max_edges": max_edges, "max_mutations": max_mutations,
                         "max_latent_values": max_latent_values, "per_mutation_nodes": per_mutation_nodes}
        for key, value in self._budgets.items():
            if value is None and key in self._UNBOUNDED_BUDGETS:
                continue
            if not isinstance(value, int) or value < 0:
                raise ValidationError("budgets must be non-negative integers or None (unbounded)")
        if storage_budget is not None and not callable(getattr(storage_budget, "check", None)):
            raise ValidationError("storage_budget must expose a check(planned_bytes) method")
        self._storage_budget = storage_budget
        # 每个对象 canonical 编码的字节数缓存（只在注入了计量器时使用）。
        # 键是 node_id / edge_id，值只对**同一个对象**有效：对象被替换时
        # 身份比较失败，缓存条目会被重算（见 `_storage_estimate`）。
        self._node_bytes: dict[str, int] = {}
        self._edge_bytes: dict[str, int] = {}
        # "已校验"登记表：key -> **恰好那个**已被证明满足内容寻址不变式的对象。
        # 它是提交路径的信任基础（见 `_verify_incremental`），只在
        # `from_snapshot` 全量校验通过后、或提交校验通过并完成换状态后写入；
        # 它保存的是对象的引用而不是副本，所以不复制任何内容。
        self._verified_nodes: dict[str, NeuralNode] = {}
        self._verified_edges: dict[str, NeuralEdge] = {}
        self._revision = 0
        self._nodes: dict[str, NeuralNode] = {}
        self._edges: dict[str, NeuralEdge] = {}
        self._mutation_digests: list[str] = []
        self._observations: list[dict[str, Any]] = []
        self._activity_dim: int | None = None
        # §H2/S2（只读加速，默认关闭）：内容摘要缓存 + 预览标记。
        #   * `_digest_cache`：键 = (revision, len(mutation_digests))，值 = 内容摘要。
        #     只在 `enable_snapshot_digest_cache()` 之后写入；`commit_mutation` 显式清空。
        #     返回的摘要是**同一个值**（同一个 canonical 内容的 sha256），因此缓存命中
        #     与重算逐位相同；它省掉的只是重复计算（实测 0.158 s/次）。
        #   * `_preview_only`：预览克隆（`preview_clone`）标记；置位的图**绝不落盘**。
        self._digest_cache: tuple[tuple[int, int], str] | None = None
        self._digest_cache_enabled = False
        self._preview_only = False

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
        elif op == "TRANSITION":
            target = _text(payload.get("node_id"), "node_id")
            if target not in self._nodes: raise ValidationError("transition target does not exist")
            new_lifecycle = _text(payload.get("lifecycle"), "lifecycle").upper()
            if new_lifecycle not in LIFECYCLES: raise ValidationError("unsupported lifecycle")
            current = self._nodes[target].lifecycle
            if new_lifecycle == current: raise ValidationError("node is already in the target lifecycle")
            if new_lifecycle not in _LEGAL_TRANSITIONS[current]:
                raise ValidationError(f"illegal transition {current} -> {new_lifecycle}")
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
        max_mutations = self._budgets["max_mutations"]
        if max_mutations is not None and len(self._mutation_digests) >= max_mutations: raise BudgetExceeded("mutation budget exceeded")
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
        elif op == "TRANSITION":
            target = payload["node_id"]; old = nodes[target]
            new_lifecycle = str(payload["lifecycle"]).upper()
            nodes[target] = NeuralNode(**{**old.as_dict(), "lifecycle": new_lifecycle, "updated_revision": new_revision})
            if new_lifecycle != "VERIFIED":
                # A verified edge cannot have a non-verified endpoint; retire
                # touching verified edges exactly like RETIRE does.
                for edge_id, edge in list(edges.items()):
                    if edge.lifecycle == "VERIFIED" and (edge.source_node == target or edge.target_node == target):
                        edges[edge_id] = NeuralEdge(**{**edge.as_dict(), "lifecycle": "RETIRED", "updated_revision": new_revision})
        max_nodes, max_edges = self._budgets["max_nodes"], self._budgets["max_edges"]
        if (max_nodes is not None and len(nodes) > max_nodes) or (max_edges is not None and len(edges) > max_edges): raise BudgetExceeded("node or edge budget exceeded")
        if created_nodes > self._budgets["per_mutation_nodes"]: raise BudgetExceeded("per-mutation node budget exceeded")
        latent_values = sum(len(n.latent_state) for n in nodes.values())
        max_latent_values = self._budgets["max_latent_values"]
        if max_latent_values is not None and latent_values > max_latent_values: raise BudgetExceeded("latent value budget exceeded")
        # Deviation 3: optional storage-budget gate.  Estimate the canonical
        # bytes of the prospective state and ask the meter before swapping;
        # when no meter is injected this branch never runs.  The estimate is
        # byte-identical to the original whole-graph canonical encoding but is
        # assembled from per-object cached lengths, so the gate itself is no
        # longer an O(V+E) re-encoding of the whole graph.
        storage_pending = None
        if self._storage_budget is not None:
            estimated, node_overlay, edge_overlay = self._storage_estimate(nodes, edges)
            self._storage_budget.check(estimated)
            storage_pending = (node_overlay, edge_overlay)
        # Ensure every operation's resulting graph is internally sound before swap.
        changed_nodes, changed_edges = self._verify_incremental(nodes, edges)
        self._nodes, self._edges = nodes, edges
        self._revision = new_revision
        self._mutation_digests.append(digest)
        # §H2/S2：内容变了 ⇒ 摘要缓存立刻作废（键里也有 revision，这里是显式清空）。
        self._digest_cache = None
        self._record_verified(nodes, edges, changed_nodes, changed_edges)
        if storage_pending is not None:
            self._merge_storage_cache(nodes, edges, *storage_pending)
        if self.latent_dim is None and nodes: self.latent_dim = len(next(iter(nodes.values())).latent_state)
        return digest

    def _verify_incremental(self, nodes: Mapping[str, NeuralNode],
                            edges: Mapping[str, NeuralEdge]) -> tuple[set[str], set[str]]:
        """在换状态之前校验"本次提交后"的图，**只对新增/被替换的对象重算摘要**。

        为什么可以只校验一部分：`NeuralNode` / `NeuralEdge` 是**冻结** dataclass，
        正常赋值抛 `FrozenInstanceError`，内容不会原地改变；并且每个对象在
        **进入**图的那一刻就已经验过一次内容寻址身份：

        - `_node_from_spec` / `_edge_from_spec` 用构造函数创建对象，`__post_init__`
          强制 ``node_id == sha256(canonical(content()))``（``edge_id`` 同理）；
        - `from_snapshot`（恢复路径）对整张图走**全量** `_check_graph`，然后把
          每个对象登记进 `_verified_nodes` / `_verified_edges`。

        因此"已校验集合"是显式登记的：某个 key 上的对象如果与登记表里的**同一个
        对象**（``is``），它的身份就已经被证明过，无需重算；否则（新增、被替换、
        或有人往图里塞了外部对象）一律重新计算摘要并检查跨对象不变式。

        登记表**不随 `_nodes`/`_edges` 变化**，所以即使有人直接改写这两个内部
        字典（塞入一个 id 与内容不匹配的对象），身份比较也会失败并回退到全量
        校验，从而被拒绝。

        跨对象不变式（端点存在、VERIFIED 边端点必须 VERIFIED）不随对象自身内容
        缓存：只要本次提交**替换过**节点对象，就重新检查端点在那些节点上的边。

        返回本次新增/被替换的 key 集合，供调用方在换状态成功后登记。
        """
        verified_nodes, verified_edges = self._verified_nodes, self._verified_edges
        changed_nodes = {node_id for node_id, node in nodes.items()
                         if verified_nodes.get(node_id) is not node}
        for node_id, node in nodes.items():
            if node_id in changed_nodes and node_id != _digest(node.content()):
                raise ValidationError("node stable ID invariant failed")
        changed_edges: set[str] = set()
        for edge_id, edge in edges.items():
            if verified_edges.get(edge_id) is edge:
                if changed_nodes and (edge.source_node in changed_nodes
                                      or edge.target_node in changed_nodes):
                    _check_edge_links(edge, nodes)
                continue
            changed_edges.add(edge_id)
            if edge_id != _digest(edge.content()):
                raise ValidationError("edge stable ID invariant failed")
            _check_edge_links(edge, nodes)
        return changed_nodes, changed_edges

    def _record_verified(self, nodes: Mapping[str, NeuralNode],
                         edges: Mapping[str, NeuralEdge],
                         changed_nodes: set[str], changed_edges: set[str]) -> None:
        """换状态成功后登记本次校验通过的对象，并清掉已移出图的 key。

        只写增量（本次新增/被替换的 key），并且只登记**同一个**对象引用；不复制
        任何内容，也不重算任何摘要。边迁移会删除 key，所以按长度差清理。
        """
        for node_id in changed_nodes:
            self._verified_nodes[node_id] = nodes[node_id]
        if len(self._verified_nodes) != len(nodes):
            self._verified_nodes = {key: value for key, value in self._verified_nodes.items()
                                    if key in nodes}
        for edge_id in changed_edges:
            self._verified_edges[edge_id] = edges[edge_id]
        if len(self._verified_edges) != len(edges):
            self._verified_edges = {key: value for key, value in self._verified_edges.items()
                                    if key in edges}

    def _storage_estimate(self, nodes: Mapping[str, NeuralNode],
                          edges: Mapping[str, NeuralEdge]) -> tuple[int, dict[str, int], dict[str, int]]:
        """估计"本次提交后"整图的 canonical 字节数，返回 (字节数, 增量缓存)。

        数值与原实现**逐字节相同**：原实现是
        ``len(_canonical({"nodes": [...], "edges": [...]}).encode("utf-8"))``，而
        `_canonical` 是 ``json.dumps(..., sort_keys=True, separators=(",", ":"))``。
        顶层键排序后是 ``{"edges":[...],"nodes":[...]}``，列表元素就是每个对象的
        canonical 编码，所以整串长度 = 固定分隔符 + 各对象字节数之和。于是按对象
        缓存字节数即可得到完全相同的数字，不必每次重新编码整张图。

        缓存只在对象**身份未变**时复用；返回值不写回 `self`，调用方必须在提交
        成功之后才合并（失败变异不得污染任何状态）。
        """
        node_overlay: dict[str, int] = {}
        edge_overlay: dict[str, int] = {}
        node_total = 0
        for node_id, node in nodes.items():
            length = self._node_bytes.get(node_id)
            if length is None or self._verified_nodes.get(node_id) is not node:
                length = len(_canonical(node.as_dict()).encode("utf-8"))
                node_overlay[node_id] = length
            node_total += length
        edge_total = 0
        for edge_id, edge in edges.items():
            length = self._edge_bytes.get(edge_id)
            if length is None or self._verified_edges.get(edge_id) is not edge:
                length = len(_canonical(edge.as_dict()).encode("utf-8"))
                edge_overlay[edge_id] = length
            edge_total += length
        nodes_json = 2 if not nodes else node_total + len(nodes) + 1
        edges_json = 2 if not edges else edge_total + len(edges) + 1
        return (len('{"edges":') + edges_json + len(',"nodes":') + nodes_json + 1,
                node_overlay, edge_overlay)

    def _merge_storage_cache(self, nodes: Mapping[str, NeuralNode],
                             edges: Mapping[str, NeuralEdge],
                             node_overlay: dict[str, int],
                             edge_overlay: dict[str, int]) -> None:
        """提交成功后合并字节缓存；顺带清掉已被移出图的 key（边迁移会删键）。"""
        self._node_bytes.update(node_overlay)
        self._edge_bytes.update(edge_overlay)
        if len(self._node_bytes) != len(nodes):
            self._node_bytes = {key: value for key, value in self._node_bytes.items()
                                if key in nodes}
        if len(self._edge_bytes) != len(edges):
            self._edge_bytes = {key: value for key, value in self._edge_bytes.items()
                                if key in edges}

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
        """**全量**校验：对每个节点/边重算内容摘要并检查跨对象不变式。

        恢复路径（`from_snapshot`）与需要深度审计的调用方使用它；提交路径改用
        `_verify_incremental`（只重算新增/被替换的对象）。
        """
        for node_id, node in nodes.items():
            if node_id != _digest(node.content()): raise ValidationError("node stable ID invariant failed")
        for edge_id, edge in edges.items():
            if edge_id != _digest(edge.content()): raise ValidationError("edge stable ID invariant failed")
            _check_edge_links(edge, nodes)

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

    def enable_snapshot_digest_cache(self) -> None:
        """打开内容摘要缓存（§H2/S2 声明式的**只读加速**；幂等）。

        返回的摘要与不缓存时**逐位相同**：键是 `(revision, len(mutation_digests))`，
        而内容只在 `commit_mutation` 里被改写（那里同时显式清空缓存）。省掉的只是
        对同一份未变内容的重复 sha256（实测 0.158 s/次，真机一轮 16–46 次）。
        """
        self._digest_cache_enabled = True

    def _raw_snapshot(self) -> GraphSnapshot:
        """不含摘要的快照骨架（`snapshot()` 与摘要计算共用，避免递归）。"""
        return GraphSnapshot(self.schema_version, self.subject_id, self.revision,
                             self.latent_dim, tuple(self._nodes.values()),
                             tuple(self._edges.values()), tuple(self._mutation_digests),
                             dict(self._budgets), "0" * 64)

    def content_digest(self) -> str:
        """内容摘要（= `snapshot_hash` 的同一个值）。

        与 `snapshot().snapshot_hash` 逐位相同；声明摘要缓存（见上）时命中缓存，
        未声明时每次重算（与今天逐位相同的代价与结果）。
        """
        return self._content_digest()

    def _content_digest(self) -> str:
        """内容摘要（`snapshot_hash` 的唯一算法；可选缓存，见上）。"""
        key = (self._revision, len(self._mutation_digests))
        cached = self._digest_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        digest = _digest(self._raw_snapshot().content())
        if self._digest_cache_enabled:
            self._digest_cache = (key, digest)
        return digest

    def snapshot(self) -> GraphSnapshot:
        snap = self._raw_snapshot()
        return GraphSnapshot(**{**snap.__dict__, "snapshot_hash": self._content_digest()})

    @classmethod
    def preview_clone(cls, graph: "DigitalNeuronGraph") -> "DigitalNeuronGraph":
        """§H2/S2 的**预览专用**轻克隆（只读用途；绝不落盘、绝不当回滚目标）。

        与 `from_snapshot(graph.snapshot())` 的差别（就是省下来的两笔）：
          * 不重算内容摘要：直接继承来源图的 `snapshot_hash`（若来源图还没算过，
            克隆里的摘要在**第一次真的被问到时**才算，见 `_content_digest`）；
          * 不重跑 `_check_graph`：来源图在本进程里已经验证过，而"克隆"共享的是
            同一批冻结 dataclass 对象（不复制内容），重跑校验不提供任何隔离；
          * 继承 `_verified_nodes/_verified_edges`：提交路径的信任基础必须跟着走，
            否则克隆上的第一次提交会因"未验证"失败闭合（行为变差，不是变好）。

        失败闭合：克隆被标记 `preview_only`，`save()` 一律抛错；不继承 `storage_budget`
        （与今天的 `from_snapshot` 预览克隆一致：预览不计量、不落盘）。
        """
        if not isinstance(graph, DigitalNeuronGraph):
            raise ValidationError("preview_clone requires a DigitalNeuronGraph")
        clone = cls(subject_id=graph.subject_id, latent_dim=graph.latent_dim,
                    **graph._budgets)
        clone._revision = graph._revision
        clone._nodes = dict(graph._nodes)
        clone._edges = dict(graph._edges)
        clone._mutation_digests = list(graph._mutation_digests)
        clone._observations = list(graph._observations)
        clone._activity_dim = graph._activity_dim
        clone._verified_nodes = dict(graph._verified_nodes)
        clone._verified_edges = dict(graph._verified_edges)
        clone._digest_cache_enabled = graph._digest_cache_enabled
        clone._digest_cache = graph._digest_cache
        clone._preview_only = True
        return clone

    @classmethod
    def from_snapshot(cls, snapshot: GraphSnapshot | Mapping[str, Any]) -> "DigitalNeuronGraph":
        if isinstance(snapshot, Mapping): snapshot = cls._snapshot_from_dict(snapshot)
        if not isinstance(snapshot, GraphSnapshot) or not snapshot.verify(): raise ValidationError("snapshot hash mismatch or invalid snapshot")
        graph = cls(subject_id=snapshot.subject_id, latent_dim=snapshot.latent_dim, **snapshot.budgets)
        graph._revision = snapshot.revision; graph._nodes = {n.node_id: n for n in snapshot.nodes}; graph._edges = {e.edge_id: e for e in snapshot.edges}; graph._mutation_digests = list(snapshot.mutation_digests)
        graph._check_graph(graph._nodes, graph._edges)
        # 全量校验通过：把恢复出来的每个对象登记为"已校验"，作为后续增量提交
        # 的信任基础（登记的是同一批对象引用，不复制内容）。
        graph._verified_nodes = dict(graph._nodes)
        graph._verified_edges = dict(graph._edges)
        snap_max_nodes, snap_max_edges = graph._budgets["max_nodes"], graph._budgets["max_edges"]
        if (snap_max_nodes is not None and len(graph._nodes) > snap_max_nodes) or (snap_max_edges is not None and len(graph._edges) > snap_max_edges): raise ValidationError("snapshot exceeds budget")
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
        # §H2/S2：预览克隆**绝不落盘**（它不是可恢复的前沿，也不是回滚目标；
        # 落一份"只验证了引用共享"的图会把预览中间态变成一条可恢复的假前沿）。
        if self._preview_only:
            raise ValidationError(
                "preview-only graph must never be persisted: it shares objects with "
                "its source and carries the source's digest (see preview_clone)")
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
