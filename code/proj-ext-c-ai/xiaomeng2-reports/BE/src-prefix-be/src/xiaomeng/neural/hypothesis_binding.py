"""One-way hypothesis-to-topology binding (AdaptiveCore -> DigitalNeuronGraph).

AdaptiveCore stays the single authority for hypotheses; the binding layer
mirrors hypothesis-set changes onto DN nodes and never writes back.  Node
identity is content-addressed, so the same hypothesis parameters always yield
the same node.  Hypothesis identity rides inside ``evidence_refs`` (the only
free-form string slot a data-only node carries), which keeps the mapping
rebuildable from the graph snapshot alone after a crash -- no sidecar index.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from xiaomeng.learning.adaptive_core import (
    AdaptiveValidationError,
    HypothesisModel,
    HypothesisSet,
    HypothesisStatus,
)
from xiaomeng.neural.graph import DigitalNeuronGraph, ValidationError

NODE_KIND = "hypothesis"
_HYPOTHESIS_LAYER = 1  # T2 abstract layer
_HYPOTHESIS_TIMESCALE = 1.0

_STATUS_TO_LIFECYCLE = {
    HypothesisStatus.CANDIDATE: "CANDIDATE",
    HypothesisStatus.SHADOW: "SHADOW",
    HypothesisStatus.PUBLISHED: "VERIFIED",
    HypothesisStatus.REJECTED: "RETIRED",
    HypothesisStatus.QUARANTINED: "QUARANTINED",
}


class BindingError(RuntimeError):
    """Binding-layer failure; the learning loop must continue without it."""


def _marker(hypothesis_id: str) -> str:
    return f"hypothesis:{hypothesis_id}"


def _flatten(model: HypothesisModel) -> tuple[float, ...]:
    """Deterministic fixed-width numeric summary of a hypothesis model."""
    effects = model.action_effect
    out: list[float] = []
    for action_key in sorted(effects, key=lambda key: int(key)):
        dims = effects[action_key]
        for dim in sorted(dims):
            out.append(float(dims[dim]))
    return tuple(out)


class HypothesisBinding:
    """Mirror hypothesis-set changes onto DN nodes; never write back."""

    def __init__(self, graph: DigitalNeuronGraph, *, node_scope: str = NODE_KIND) -> None:
        if not isinstance(graph, DigitalNeuronGraph):
            raise TypeError("graph must be a DigitalNeuronGraph")
        self._graph = graph
        self._scope = node_scope

    # -- identity ----------------------------------------------------------------
    def node_id_of(self, hypothesis_id: str) -> str | None:
        marker = _marker(hypothesis_id)
        for node in self._graph.nodes:
            if marker in node.evidence_refs:
                return node.node_id
        return None

    # -- sync --------------------------------------------------------------------
    def sync_install(self, hypothesis_set: HypothesisSet | Mapping[str, Any],
                     *, evidence_refs: Sequence[str]) -> tuple[str, ...]:
        """CREATE one node per installed member; idempotent per member."""
        if isinstance(hypothesis_set, Mapping):
            hypothesis_set = HypothesisSet.from_dict(hypothesis_set)
        created: list[str] = []
        members = {member.hypothesis_id: member for member in hypothesis_set.members}
        for member in hypothesis_set.members:
            node_id = self.node_id_of(member.hypothesis_id)
            if node_id is not None:
                created.append(node_id)
                continue
            competitors = tuple(sorted(
                other_id for other_id in members if other_id != member.hypothesis_id))
            created.append(self._create_node(
                member,
                parent_node_id=None,
                evidence_refs=(
                    _marker(member.hypothesis_id),
                    f"hypothesis-set:{hypothesis_set.set_id}",
                    *evidence_refs),
                support=(f"set:{hypothesis_set.set_id}:{member.hypothesis_id}",),
                counterexamples=competitors,
                holdout_markers=(f"competition-revision:{hypothesis_set.competition_revision}",),
            ))
        return tuple(created)

    def sync_candidate_grown(self, *, child: HypothesisModel, repair_id: str,
                             episode_ref: str, prediction_ref: str | None = None) -> str:
        """CREATE the node for a candidate grown by a validated repair."""
        provenance = child.parameters.get("_provenance") or {}
        parent_id = provenance.get("parent_hypothesis_id")
        parent_node_id = None
        if parent_id is not None:
            parent_node_id = self.node_id_of(str(parent_id))
            if parent_node_id is None:
                raise BindingError(
                    f"parent hypothesis {parent_id} has no node yet; "
                    "sync_install must run before candidate growth")
        refs = [
            _marker(child.hypothesis_id),
            f"repair:{repair_id}",
            episode_ref,
        ]
        if prediction_ref is not None:
            refs.append(f"prediction:{prediction_ref}")
        return self._create_node(
            child,
            parent_node_id=parent_node_id,
            evidence_refs=tuple(refs),
            support=(episode_ref,),
            counterexamples=(f"repair:{repair_id}",),
            holdout_markers=(f"prediction:{prediction_ref}",),
        )

    def sync_schema_grown(self, *, child: HypothesisModel,
                          allocation_id: str, trigger_event_id: str,
                          episode_refs: Sequence[str] = ()) -> str:
        """CREATE the node for a CRP-grown schema candidate (M-G4).

        No parent (a new table, not a repair patch); the evidence refs
        carry the trigger token and the allocation id so the growth
        decision stays traceable from the graph snapshot alone.
        """
        refs = [
            _marker(child.hypothesis_id),
            f"crp:{allocation_id}",
            trigger_event_id,
        ]
        refs.extend(str(ref) for ref in episode_refs)
        return self._create_node(
            child,
            parent_node_id=None,
            evidence_refs=tuple(refs),
            support=(trigger_event_id,),
            counterexamples=(f"crp:{allocation_id}",),
            holdout_markers=(trigger_event_id,),
        )

    def sync_status(self, hypothesis_id: str, new_status: HypothesisStatus | str,
                    *, evidence_refs: Sequence[str],
                    support: Sequence[Any] = (),
                    counterexamples: Sequence[Any] = (),
                    holdout_markers: Sequence[Any] = ()) -> None:
        """TRANSITION the node lifecycle (same node id, mapped status)."""
        if isinstance(new_status, str):
            new_status = HypothesisStatus(new_status)
        node_id = self.node_id_of(hypothesis_id)
        if node_id is None:
            raise BindingError(f"hypothesis {hypothesis_id} has no node to transition")
        lifecycle = _STATUS_TO_LIFECYCLE[new_status]
        current = self._graph.node(node_id).lifecycle
        if current == lifecycle:
            return
        refs = (_marker(hypothesis_id), *evidence_refs)
        mutation = self._graph.propose_mutation(
            "TRANSITION",
            payload={"node_id": node_id, "lifecycle": lifecycle},
            evidence_refs=refs,
            support=tuple(support) or (f"status:{new_status.value}",),
            counterexamples=tuple(counterexamples) or (f"prior:{current}",),
            holdout_markers=tuple(holdout_markers) or (lifecycle,),
        )
        try:
            self._graph.commit_mutation(mutation)
        except (ValidationError, ValueError) as exc:
            raise BindingError(
                f"status transition {hypothesis_id} -> {lifecycle} rejected: {exc}") from exc

    # -- internals -----------------------------------------------------------------
    def _create_node(self, model: HypothesisModel, *, parent_node_id: str | None,
                     evidence_refs: tuple[str, ...],
                     support: tuple[Any, ...],
                     counterexamples: tuple[Any, ...],
                     holdout_markers: tuple[Any, ...]) -> str:
        latent = _flatten(model)
        if self._graph.latent_dim is not None and len(latent) != self._graph.latent_dim:
            raise BindingError(
                f"latent width mismatch: hypothesis {model.hypothesis_id} flattens to "
                f"{len(latent)} but graph latent_dim is {self._graph.latent_dim}")
        payload = {
            "node": {
                "node_kind": NODE_KIND,
                "latent_state": list(latent),
                "scope": self._scope,
                "layer": _HYPOTHESIS_LAYER,
                "timescale": _HYPOTHESIS_TIMESCALE,
                "lineage": {
                    "parent": parent_node_id,
                    "children": [],
                    "replaced_by": None,
                },
                "evidence_refs": list(evidence_refs),
            }
        }
        mutation = self._graph.propose_mutation(
            "CREATE", payload=payload,
            evidence_refs=evidence_refs,
            support=support,
            counterexamples=counterexamples,
            holdout_markers=holdout_markers)
        try:
            self._graph.commit_mutation(mutation)
        except (ValidationError, ValueError) as exc:
            raise BindingError(
                f"node creation for hypothesis {model.hypothesis_id} rejected: {exc}") from exc
        node_id = self.node_id_of(model.hypothesis_id)
        if node_id is None:
            raise BindingError(
                f"committed node for {model.hypothesis_id} cannot be found back")
        return node_id

    # -- persistence -----------------------------------------------------------------
    def save(self, path) -> None:
        """Persist the graph snapshot (binding state lives inside the nodes)."""
        self._graph.save(path)

    @classmethod
    def open(cls, path, *, node_scope: str = NODE_KIND) -> "HypothesisBinding":
        return cls(DigitalNeuronGraph.restore(path), node_scope=node_scope)


__all__ = ["BindingError", "HypothesisBinding", "NODE_KIND"]
