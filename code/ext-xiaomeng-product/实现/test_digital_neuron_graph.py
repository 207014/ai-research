import ast
import hashlib
import json
import sys
from dataclasses import FrozenInstanceError, is_dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from digital_neuron_graph import (  # noqa: E402
    BudgetExceeded,
    DigitalNeuronGraph,
    GraphSnapshot,
    NeuralEdge,
    NeuralNode,
    RevisionConflict,
    ValidationError,
)


EVIDENCE = {
    "evidence_refs": ("ref-a", "ref-b"),
    "support": ("support-a",),
    "counterexamples": ("counter-a",),
    "holdout_markers": ("holdout-a",),
}


def create(graph, kind="kind-a", vector=(0.1, 0.2), lifecycle="CANDIDATE", **extra):
    payload = {"node_kind": kind, "latent_state": vector, **extra}
    mutation = graph.propose_mutation("CREATE", payload=payload, lifecycle=lifecycle, **EVIDENCE)
    graph.commit_mutation(mutation)
    return graph.nodes[-1]


def test_dataclasses_are_frozen_and_extensions_are_strings():
    for cls in (NeuralNode, NeuralEdge, GraphSnapshot):
        assert is_dataclass(cls)
        assert getattr(cls, "__dataclass_params__").frozen
    node = create(DigitalNeuronGraph(latent_dim=2))
    with pytest.raises(FrozenInstanceError):
        node.activation = 0.5


def test_stable_ids_are_sha256_of_canonical_content():
    graph = DigitalNeuronGraph(latent_dim=2)
    node = create(graph)
    expected = hashlib.sha256(
        json.dumps(node.content(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert node.node_id == expected
    graph2 = DigitalNeuronGraph(latent_dim=2)
    assert create(graph2).node_id == node.node_id


def test_node_and_edge_creation_without_implicit_activation():
    graph = DigitalNeuronGraph(latent_dim=2)
    first = create(graph, lifecycle="VERIFIED")
    second = create(graph, kind="kind-b", vector=(0.3, 0.4), lifecycle="VERIFIED")
    edge_mutation = graph.propose_mutation(
        "CONNECT",
        payload={"source_node": first.node_id, "target_node": second.node_id, "edge_kind": "relation-x"},
        lifecycle="VERIFIED",
        **EVIDENCE,
    )
    graph.commit_mutation(edge_mutation)
    assert len(graph.edges) == 1
    assert graph.active_edges[0].source_node == first.node_id


def test_compose_requires_cross_episode_evidence_and_does_not_interpret_vectors():
    graph = DigitalNeuronGraph(latent_dim=2)
    a, b = create(graph), create(graph, kind="kind-b", vector=(0.4, 0.5))
    mutation = graph.propose_compose(
        [a.node_id, b.node_id], node_kind="composed-kind", latent_state=(0.5, 0.6),
        **{**EVIDENCE, "evidence_refs": ("episode-1", "episode-2")},
    )
    graph.commit_mutation(mutation)
    composed = graph.nodes[-1]
    assert composed.node_kind == "composed-kind"
    assert composed.latent_state == (0.5, 0.6)
    invalid = graph.propose_compose(
        [a.node_id, b.node_id], node_kind="x", latent_state=(1, 2),
        evidence_refs=("only",), support=(), counterexamples=("c",), holdout_markers=("h",)
    )
    with pytest.raises(ValidationError):
        graph.commit_mutation(invalid)


def test_split_keeps_parent_immutable_and_links_children():
    graph = DigitalNeuronGraph(latent_dim=2)
    parent = create(graph)
    original = parent
    mutation = graph.propose_split(
        parent.node_id,
        [
            {"node_kind": "child-a", "latent_state": (0.2, 0.3)},
            {"node_kind": "child-b", "latent_state": (0.4, 0.5)},
        ],
        **EVIDENCE,
    )
    graph.commit_mutation(mutation)
    assert graph.node(parent.node_id) == original
    children = [n for n in graph.nodes if n.parent == parent.node_id]
    assert len(children) == 2
    assert all(child.lifecycle == "CANDIDATE" for child in children)


def test_merge_retires_sources_and_migrates_references():
    graph = DigitalNeuronGraph(latent_dim=2)
    a = create(graph, kind="a", lifecycle="VERIFIED")
    b = create(graph, kind="b", vector=(0.3, 0.4), lifecycle="VERIFIED")
    c = create(graph, kind="c", vector=(0.5, 0.6), lifecycle="VERIFIED")
    edge = graph.propose_mutation("CONNECT", payload={"source_node": a.node_id, "target_node": c.node_id, "edge_kind": "link"}, lifecycle="VERIFIED", **EVIDENCE)
    graph.commit_mutation(edge)
    merge = graph.propose_merge([a.node_id, b.node_id], node_kind="merged", latent_state=(0.2, 0.3), lifecycle="VERIFIED", **EVIDENCE)
    graph.commit_mutation(merge)
    merged = graph.nodes[-1]
    assert graph.node(a.node_id).lifecycle == "RETIRED"
    assert graph.node(b.node_id).replaced_by == merged.node_id
    migrated = [e for e in graph.edges if e.target_node == c.node_id]
    assert migrated and migrated[0].source_node == merged.node_id


def test_retire_closes_incident_active_edges_without_dangling_active_edges():
    graph = DigitalNeuronGraph(latent_dim=2)
    a, b = create(graph, lifecycle="VERIFIED"), create(graph, kind="b", lifecycle="VERIFIED")
    edge = graph.propose_mutation("CONNECT", payload={"source_node": a.node_id, "target_node": b.node_id, "edge_kind": "link"}, lifecycle="VERIFIED", **EVIDENCE)
    graph.commit_mutation(edge)
    retire = graph.propose_mutation("RETIRE", payload={"node_id": a.node_id}, **EVIDENCE)
    graph.commit_mutation(retire)
    assert graph.node(a.node_id).lifecycle == "RETIRED"
    assert all(e.lifecycle == "RETIRED" for e in graph.edges)
    assert not graph.active_edges


def test_budget_rejection_has_no_side_effects():
    graph = DigitalNeuronGraph(latent_dim=2, max_nodes=1)
    create(graph)
    before = graph.snapshot()
    mutation = graph.propose_mutation("CREATE", payload={"node_kind": "too-many", "latent_state": (1, 2)}, **EVIDENCE)
    with pytest.raises(BudgetExceeded):
        graph.commit_mutation(mutation)
    assert graph.snapshot() == before


def test_revision_cas_and_failed_validation_have_no_side_effects():
    graph = DigitalNeuronGraph(latent_dim=2)
    mutation = graph.propose_mutation("CREATE", payload={"node_kind": "x", "latent_state": (1, 2)}, **EVIDENCE)
    graph.commit_mutation(mutation)
    stale = graph.propose_mutation("CREATE", expected_revision=0, payload={"node_kind": "y", "latent_state": (2, 3)}, **EVIDENCE)
    before = graph.snapshot()
    with pytest.raises(RevisionConflict):
        graph.commit_mutation(stale)
    assert graph.snapshot() == before
    invalid = graph.propose_mutation("CONNECT", payload={"source_node": "missing", "target_node": "missing", "edge_kind": "x"}, **EVIDENCE)
    with pytest.raises(ValidationError):
        graph.commit_mutation(invalid)
    assert graph.snapshot() == before


def test_snapshot_roundtrip_and_corruption_rejection(tmp_path):
    graph = DigitalNeuronGraph(subject_id="subject-a", latent_dim=2)
    create(graph)
    snapshot = graph.snapshot()
    assert snapshot.verify()
    restored = DigitalNeuronGraph.from_snapshot(snapshot)
    assert restored.snapshot() == snapshot
    path = tmp_path / "graph.json"
    graph.save(path)
    assert DigitalNeuronGraph.restore(path).snapshot() == snapshot
    corrupted = snapshot.as_dict()
    corrupted["revision"] += 1
    with pytest.raises(ValidationError):
        DigitalNeuronGraph.from_snapshot(corrupted)


def test_replay_same_digest_is_idempotent():
    graph = DigitalNeuronGraph(latent_dim=2)
    mutation = graph.propose_mutation("CREATE", payload={"node_kind": "x", "latent_state": (1, 2)}, **EVIDENCE)
    digest = graph.commit_mutation(mutation)
    before = graph.snapshot()
    assert graph.commit_mutation(mutation) == digest
    assert graph.snapshot() == before


def test_subjects_are_isolated_and_activity_is_fixed_width():
    a, b = DigitalNeuronGraph(subject_id="a", latent_dim=2), DigitalNeuronGraph(subject_id="b", latent_dim=2)
    a.observe_activity((1, 2), source="s", episode="e")
    with pytest.raises(ValidationError):
        a.observe_activity((1, 2, 3), source="s", episode="e2")
    create(a)
    assert not b.nodes
    assert a.subject_id != b.subject_id


def test_no_forbidden_imports_or_semantic_vocabulary():
    source = Path(__file__).with_name("digital_neuron_graph.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = [node.names[0].name for node in ast.walk(tree) if isinstance(node, ast.Import) for _ in [0]]
    imports += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    forbidden = {"torch", "transformers", "numpy", "faiss", "conversation_handler", "audio", "vision"}
    assert not any(any(word in item.lower() for word in forbidden) for item in imports)
    for term in ("苹果", "敌人", "关键词", "语法"):
        assert term not in source
