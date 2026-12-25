"""Isolated feedback replay using the production bridge, cognition and Drive.

No device is attached. Historical frames are replayed as observations, not
redispatched actions. Source archives are copied before a core can append to
its retention log. Selection probes use detached Drive graphs, so probing does
not feed different visits or fatigue back into the matched-input experiment.

**ACTION-layer fact on this path.** This is the explicit historical/diagnostic
replay exception of ``AdaptiveCoreTransitionBridge.process``: the branch holds
no dispatch receipt at all (it replays archived frames of an already-settled
episode inside a process that never dispatched anything), so it declares
``historical_action_fact=True`` and keeps the historical pre-fix semantic
(``verification_status == "VERIFIED"`` as the ACTION-layer fact). That is a
declared exception, not a default: the bridge fails closed when a caller
neither supplies the real dispatch fact nor declares this.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path
from xiaomeng.runtime.configuration import RuntimeConfig
from typing import Any

import numpy as np

from xiaomeng.core.action_identity import canonical_action_digest
from xiaomeng.environments.screen_contracts import FramePacket
from xiaomeng.episodes.repository import LearningEpisode
from xiaomeng.learning.adaptive_core import AdaptiveCore
from xiaomeng.neural.drive import DriveSelector
from xiaomeng.neural.graph import DigitalNeuronGraph
from xiaomeng.runtime.core_bridge import AdaptiveCoreTransitionBridge
from xiaomeng.runtime.organs import OrganRegistry
from xiaomeng.runtime.phase4_replay import Phase4Replay, sha256_file
from xiaomeng.runtime.subject_cognition import SubjectCognition


def state_digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FeedbackReplayBranch:
    """A branch of a declared replay experiment, never a live subject fork."""

    def __init__(self, replay: Phase4Replay, root: Path, *,
                 checkpoint: dict[str, Any], registry: dict[str, Any],
                 graph_kind: str, feedback_enabled: bool,
                 stream_id: str, action_domain: tuple[str, ...]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.replay = replay
        self.enabled = feedback_enabled
        self.graph_kind = graph_kind
        core_state = copy.deepcopy(checkpoint["core"])
        retention = core_state.get("retention")
        if retention is not None:
            source = Path(retention["path"]).resolve(strict=True)
            if replay.root not in source.parents:
                raise ValueError("source core archive escapes source root")
            copied = self.root / "adaptive_core.archive.jsonl"
            shutil.copyfile(source, copied)
            if sha256_file(source) != sha256_file(copied):
                raise ValueError("archive copy digest mismatch")
            retention["path"] = str(copied.resolve())
        self.core = AdaptiveCore.from_dict(core_state)
        self.core.verify_archive()
        self.organ_registry = OrganRegistry.from_dict(copy.deepcopy(registry))
        self.core_action_domain = action_domain
        for name in ("novelty_baseline.json", "learning_evidence/transition_evidence.jsonl",
                     "neural/drive_graph.json"):
            source = replay.root / name
            if source.is_file():
                target = self.root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        self.cognition = SubjectCognition(
            core=self.core, config=RuntimeConfig(data_root=self.root),
            organ_registry=self.organ_registry, metadata=checkpoint["metadata"],
            schema_growth_enabled=False)
        self.drive = self.cognition.create_drive(self, trace_selections=True)
        self.subgraph = replay._subgraph(replay.graph(graph_kind))
        self.bridge = AdaptiveCoreTransitionBridge(
            self.core, stream_id=stream_id,
            environment_id=registry["identity"]["environment_id"],
            action_domain=action_domain, dn_subgraph=self.subgraph)
        self.bridge.attach_dn_hypothesis(self.subgraph)
        self.bridge.competition_enabled = feedback_enabled
        self.graph_hash = self.subgraph.graph.snapshot().snapshot_hash

    @property
    def evidence_pool(self):
        return self.cognition.evidence_view()

    def governed_memory_decision(self, **kwargs):
        # This matched-input experiment excludes governed-memory selection in
        # every arm; it must not append selection events to the source ledger.
        return None

    def state(self) -> dict[str, Any]:
        return self.cognition.feedback_snapshot()

    def selection_probe(self, tick: int) -> dict[str, Any]:
        graph = DigitalNeuronGraph.from_snapshot(self.cognition.drive_graph.snapshot())
        probe = DriveSelector(self, graph, self.cognition.precision, trace_selections=True)
        before = probe.action_memory()
        choice = probe.select(tick, self.core)
        return {"choice": choice, "trace": probe.last_selection_trace(),
                "memory_before": before}

    def step(self, item, tick: int, *, permute: bool = False) -> dict[str, Any]:
        episode_path = self.replay.root / "episodes" / f"{item.evidence_ref}.json"
        raw_episode = json.loads(episode_path.read_text(encoding="utf-8"))
        events = [json.loads((self.replay.root / "events" / f"{raw_episode[key]}.json")
                             .read_text(encoding="utf-8"))
                  for key in ("before_event_id", "after_event_id")]
        frames = [FramePacket(
            frame_id=event["payload"]["frame_id"], mono_ns=event["monotonic_ns"],
            pixels=np.load(event["artifact"]["path"], allow_pickle=False),
            source=event["source"], color_order=event["payload"]["color_order"])
                  for event in events]
        params = dict(item.parameters)
        if permute:
            if type(params.get("dx")) is not int or params["dx"] == 0:
                raise ValueError("registered negate-dx permutation is unavailable")
            params["dx"] = -params["dx"]
        before_state = self.state()
        preview = self.bridge.parameter_conditioned_preview(frames[0], item.action_type, params)
        if preview.get("status") != "computed":
            raise ValueError(f"replay preview unavailable: {preview}")
        result = self.bridge.process(
            frames[0], frames[1], action=item.action_type,
            prediction_id=f"feedback-replay:{tick}:{item.evidence_ref}",
            before_event_ref=events[0]["event_id"], before_event_sha256=events[0]["content_hash"],
            after_event_ref=events[1]["event_id"], after_event_sha256=events[1]["content_hash"],
            verification_status=raw_episode["verification_status"],
            # 历史/诊断 replay：本进程没有、也不可能有这次派发的器官回执（帧是从
            # 已结算 episode 的归档里读出来的，动作没有在这里重新派发）。因此显式
            # 声明这是历史路径，保留修复前的 ACTION 层语义；这不是默认行为——
            # 桥梁对"既不给事实也不声明"的调用失败闭合。
            historical_action_fact=True,
            action_type=item.action_type, parameters=params)
        self.cognition.consume_error_feedback(
            result.error, item.action_type, params, enabled=self.enabled)
        after_state = self.state()
        raw_episode["source_event_ids"] = tuple(raw_episode["source_event_ids"])
        episode = LearningEpisode(**raw_episode)
        # Evidence retains the historically executed identity even when the
        # diagnostic forward uses a counterfactual parameter value.
        self.cognition.append_evidence(
            episode=episode, action_index=self.core_action_domain.index(item.action_type),
            before_observation=result.before, after_observation=result.after,
            target_id=frames[0].source,
            action_id=canonical_action_digest(item.action_type, item.parameters))
        probe = self.selection_probe(tick)
        if self.subgraph.graph.snapshot().snapshot_hash != self.graph_hash:
            raise ValueError("fixed graph mutated during feedback replay")
        return {
            "tick": tick, "evidence_ref": item.evidence_ref,
            "action_type": item.action_type, "parameters": dict(item.parameters),
            "forward_parameters": params, "pre_observation_preview": preview,
            "before_observation": dict(result.before.values),
            "after_observation": dict(result.after.values),
            "error": result.error.to_dict(),
            "dn_prediction": None if result.dn_prediction is None else list(result.dn_prediction),
            "competition": None if result.competition is None else result.competition.as_record(),
            "feedback_enabled": self.enabled, "state_before": before_state,
            "state_after": after_state, "state_before_digest": state_digest(before_state),
            "state_after_digest": state_digest(after_state), "selection": probe,
            "evidence_pool_digest": state_digest(self.evidence_pool),
            "graph_hash": self.graph_hash,
        }

    def checkpoint_and_verify(self) -> dict[str, Any]:
        from xiaomeng.runtime.subject_state import SubjectStateStore
        store = SubjectStateStore(self.root / "subject" / "active.json",
                                  self.root / "subject" / "best-verified.json")
        metadata = self.cognition.checkpoint_fragment()
        metadata["organ_registry"] = self.organ_registry.to_dict()
        self.cognition.save_drive_graph()
        self.cognition.save_novelty()
        expected_state = self.state()
        expected_core = state_digest(self.core.to_dict())
        path = store.save_active(self.core, metadata=metadata)
        restored = store.load()
        if restored.core is None:
            raise ValueError("branch checkpoint failed to restore")
        try:
            if state_digest(restored.core.to_dict()) != expected_core:
                raise ValueError("branch core changed on checkpoint restore")
            cognition = SubjectCognition(
                core=restored.core, config=RuntimeConfig(data_root=self.root),
                organ_registry=OrganRegistry.from_dict(metadata["organ_registry"]),
                metadata=restored.metadata, schema_growth_enabled=False)
            cognition.create_drive(self, trace_selections=True)
            if cognition.feedback_snapshot() != expected_state:
                raise ValueError("branch feedback state changed on checkpoint restore")
            return {"status": "restored_equal", "checkpoint_sha256": sha256_file(path),
                    "core_digest": expected_core, "feedback_digest": state_digest(expected_state)}
        finally:
            restored.core.close()

    def close(self) -> None:
        self.core.close()
