"""Genesis snapshot injection for the subject's DN topology.

The initial topology enters through GraphSnapshot + from_snapshot (never
commit_mutation: mutations require four evidence groups and genesis has no
evidence yet).  The genesis snapshot is persisted atomically (temp file +
fsync + os.replace, the same discipline as DigitalNeuronGraph.save) and the
genesis fact (subject_id, snapshot hash, schema_version, generation) is
recorded as a SYSTEM event in the EvidenceRuntime event store -- the durable
path proven by M2 -- so topology birth is auditable and replayable without
opening a side channel.  The P1 ledger itself is prediction-scoped; it is
deliberately not polluted with non-prediction facts.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

from xiaomeng.events.models import CanonicalEvent, Modality, OrganStatus
from xiaomeng.neural.graph import DigitalNeuronGraph
from xiaomeng.runtime.configuration import RuntimeConfig

GENESIS_NAME = "graph.genesis.json"
GENESIS_SOURCE = "neural_genesis"


def genesis_path(config: RuntimeConfig) -> Path:
    # The topology is a *subject-level* resource: it belongs to the one
    # continuing subject, not to any environment the subject happens to be
    # living in, so its path is deliberately environment-independent.  The
    # genesis fact is still filed once, in the event store of the environment
    # the subject was living in when the topology was born.
    return config.data_root / "neural" / GENESIS_NAME


def ensure_genesis(
    config: RuntimeConfig,
    *,
    subject_id: str = "xiaomeng-subject",
    evidence: object | None = None,
    environment_id: str | None = None,
    permission_scope: str = "desktop-local",
) -> DigitalNeuronGraph:
    """Load the genesis topology, or create + persist + record it once.

    ``environment_id`` is the derived identity of the environment the subject
    is living in when the topology is born.  It only labels the one genesis
    fact; it never forks the topology, the path, or the subject.  ``None``
    keeps the historical label so existing callers are unaffected.
    """
    path = genesis_path(config)
    if path.exists():
        # restore() verifies the snapshot hash before trusting any bytes.
        return DigitalNeuronGraph.restore(path)
    graph = DigitalNeuronGraph(subject_id=subject_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    # save() is atomic: temp file + fsync + os.replace.
    graph.save(path)
    if evidence is not None:
        event_store = getattr(evidence, "event_store", None)
        if event_store is not None:
            snapshot = graph.snapshot()
            event_store.append(CanonicalEvent(
                event_id=f"event-{uuid.uuid4().hex}",
                session_id=config.data_root.name,
                environment_id=("desktop" if environment_id is None
                                else str(environment_id)),
                modality=Modality.SYSTEM,
                source=GENESIS_SOURCE,
                monotonic_ns=time.monotonic_ns(),
                wall_time_ns=time.time_ns(),
                health=OrganStatus.AVAILABLE,
                artifact=None,
                payload={
                    "subject_id": snapshot.subject_id,
                    "snapshot_hash": snapshot.snapshot_hash,
                    "schema_version": snapshot.schema_version,
                    "generation": config.generation,
                    "genesis_path": path.name,
                },
                generation=config.generation,
                permission_scope=permission_scope,
            ))
    return graph


__all__ = ["GENESIS_NAME", "GENESIS_SOURCE", "ensure_genesis", "genesis_path"]
