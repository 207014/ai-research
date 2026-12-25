"""Single-source real-screen visual production runtime.

The runtime owns one DXGI producer, a latest-frame mailbox, the immutable
FramePacket contract, VisualLearnerV2, and a validated EventStream publisher.
It never falls back to synthetic frames and never feeds random GPU features.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import statistics
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from event_stream import EventStream, compute_hash, new_event, validate_event
from pixel_verifier import PixelVerifier
from screen_teaching_contracts import FramePacket
from visual_learner_v2 import VisualLearnerV2


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class VisualProductionError(RuntimeError):
    """The real-screen production chain cannot continue safely."""


@dataclass
class VisualTelemetry:
    captured: int = 0
    valid_new: int = 0
    processed: int = 0
    duplicate_polls: int = 0
    dropped_latest: int = 0
    capture_failures: int = 0
    sequence_gaps: int = 0
    processing_seconds: list[float] = field(default_factory=list)
    queue_age_seconds: list[float] = field(default_factory=list)
    stage_seconds: dict[str, list[float]] = field(default_factory=dict)
    started_mono_ns: int = 0
    stopped_mono_ns: int = 0

    def snapshot(self, now_ns: Optional[int] = None) -> dict[str, Any]:
        end = now_ns or self.stopped_mono_ns or time.monotonic_ns()
        elapsed = max(0.0, (end - self.started_mono_ns) / 1_000_000_000) if self.started_mono_ns else 0.0
        processing = tuple(self.processing_seconds)
        ages = tuple(self.queue_age_seconds)
        percentile = lambda values, q: (
            float(statistics.quantiles(values, n=100, method="inclusive")[q - 1])
            if len(values) >= 2 else (float(values[0]) if values else 0.0)
        )
        stage_latency = {}
        for name, values in sorted(self.stage_seconds.items()):
            sample = tuple(values)
            stage_latency[name] = {
                "count": len(sample),
                "mean": statistics.fmean(sample) if sample else 0.0,
                "p50": percentile(sample, 50),
                "p95": percentile(sample, 95),
                "p99": percentile(sample, 99),
            }
        return {
            "elapsed_seconds": elapsed,
            "captured": self.captured,
            "valid_new": self.valid_new,
            "processed": self.processed,
            "duplicate_polls": self.duplicate_polls,
            "dropped_latest": self.dropped_latest,
            "capture_failures": self.capture_failures,
            "sequence_gaps": self.sequence_gaps,
            "capture_fps": self.captured / elapsed if elapsed else 0.0,
            "valid_new_fps": self.valid_new / elapsed if elapsed else 0.0,
            "process_fps": self.processed / elapsed if elapsed else 0.0,
            "processing_latency_seconds": {
                "mean": statistics.fmean(processing) if processing else 0.0,
                "p50": percentile(processing, 50), "p95": percentile(processing, 95),
                "p99": percentile(processing, 99),
            },
            "queue_age_seconds": {
                "mean": statistics.fmean(ages) if ages else 0.0,
                "p95": percentile(ages, 95), "p99": percentile(ages, 99),
            },
            "stage_latency_seconds": stage_latency,
            "started_mono_ns": self.started_mono_ns,
            "stopped_mono_ns": self.stopped_mono_ns or None,
        }


class DxgiLatestSource:
    """One real DXGI source with source-frame duplicate detection."""

    def __init__(self, target_fps: int, *, initial_sequence: int = 0,
                 last_digest: Optional[str] = None):
        if isinstance(target_fps, bool) or not isinstance(target_fps, int) or target_fps <= 0:
            raise ValueError("target_fps must be a positive integer")
        try:
            import dxcam
        except ImportError as exc:
            raise VisualProductionError("dxcam is required for real-screen production") from exc
        self._camera = dxcam.create(output_idx=0, output_color="BGRA")
        self._camera.start(target_fps=target_fps, video_mode=True)
        if isinstance(initial_sequence, bool) or not isinstance(initial_sequence, int) or initial_sequence < 0:
            raise ValueError("initial_sequence must be a non-negative integer")
        if last_digest is not None and (not isinstance(last_digest, str) or len(last_digest) != 64):
            raise ValueError("last_digest must be a SHA-256 hex string or None")
        self._sequence = initial_sequence
        self._last_digest: Optional[str] = last_digest
        self._last_source_sequence = 0
        self.target_fps = target_fps

    def capture(self) -> Optional[FramePacket]:
        frame = self._camera.get_latest_frame()
        if frame is None:
            frame = self._camera.grab(new_frame_only=True)
        if frame is None:
            return None
        pixels = np.asarray(frame)
        if pixels.ndim != 3 or pixels.shape[2] < 4 or pixels.dtype != np.uint8:
            raise VisualProductionError("DXGI returned a non-BGRA uint8 frame")
        pixels = np.ascontiguousarray(pixels[:, :, :4], dtype=np.uint8)
        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        if digest == self._last_digest:
            return None
        self._last_digest = digest
        self._sequence += 1
        mono_ns = time.monotonic_ns()
        return FramePacket(
            frame_id=f"dxgi-{self._sequence:012d}-{digest[:16]}",
            mono_ns=mono_ns, pixels=pixels, source="dxgi-screen", color_order="BGRA",
        )

    def close(self) -> None:
        stop = getattr(self._camera, "stop", None)
        if callable(stop):
            stop()


class VisualProductionRuntime:
    """Run the one-producer/latest-only/V2/EventStream visual chain."""

    SCHEMA = "visual-production-runtime-v3"
    SNAPSHOT_STATE_KEY = "visual_state"

    def __init__(self, *, target_fps: int = 60, analysis_max_side: int = 320,
                 state_dir: str | os.PathLike[str], subject_runtime: Any = None,
                 use_gpu: bool = True):
        if isinstance(analysis_max_side, bool) or not isinstance(analysis_max_side, int) or analysis_max_side < 32:
            raise ValueError("analysis_max_side must be an integer >= 32")
        self.state_dir = Path(state_dir).resolve()
        self._event_path = self.state_dir / "visual_events.jsonl"
        self._event_count = 0
        self._event_head_hash: Optional[str] = None
        self._last_event: Optional[dict[str, Any]] = None
        self._subject = subject_runtime
        if self._subject is None:
            try:
                from acoustic_episode_store import AcousticEpisodeStore
                from multimodal_learning_runtime import MultimodalLearningRuntime
                self._subject = MultimodalLearningRuntime(
                    AcousticEpisodeStore(self.state_dir / "subject_audio"))
            except Exception as exc:
                raise VisualProductionError("subject visual consumer cannot be initialized") from exc
        if not callable(getattr(self._subject, "consume_visual_event", None)):
            raise VisualProductionError("subject visual consumer lacks consume_visual_event")
        self._subject_event_count = 0
        self._subject_last_frame_ref: Optional[str] = None
        self._snapshot_payload = self._read_snapshot()
        self._load_event_store()
        self._validate_snapshot_alignment()
        source_sequence, source_digest = self._restored_source_state()
        self.source = DxgiLatestSource(
            target_fps, initial_sequence=source_sequence, last_digest=source_digest)
        gabor_provider = None
        if use_gpu:
            from gpu_gabor_exact import create_default_provider
            gabor_provider = create_default_provider()
            if gabor_provider is None:
                raise VisualProductionError("OpenCL gabor provider unavailable or failed numeric probe")
        self.visual = VisualLearnerV2(analysis_max_side=analysis_max_side, analysis_mode="preview",
                                      gabor_provider=gabor_provider,
                                      compute_backend=gabor_provider)
        self._load_visual_state()
        self.events = EventStream(buffer_size=2000)
        self.telemetry = VisualTelemetry()
        self.telemetry.started_mono_ns = time.monotonic_ns()
        self._latest: Optional[FramePacket] = None
        self._latest_lock = threading.Lock()
        self._stop = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._process_thread: Optional[threading.Thread] = None
        self._actions_path = self.state_dir / "visual_actions.jsonl"
        self._action_verifications: list[dict[str, Any]] = []
        self._action_head_hash: Optional[str] = None
        self._load_action_store()
        self._last_processed_frame_id: Optional[str] = None
        self._last_source_sequence: Optional[int] = None
        self._last_seen_packet: Optional[FramePacket] = None
        self._open_actions: dict[str, FramePacket] = {}
        self._failure: Optional[str] = None
        self._visual_supports_stage_timings = "stage_timings" in inspect.signature(
            self.visual.feed_frame).parameters
        self._stopped = False
        self._checkpoint_interval = 10

    def _read_snapshot(self) -> Optional[dict[str, Any]]:
        snapshot_path = self.state_dir / "visual_runtime.json"
        if not snapshot_path.is_file():
            return None
        try:
            payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema") != self.SCHEMA:
                raise VisualProductionError("visual runtime snapshot schema is stale or invalid")
            return payload
        except VisualProductionError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise VisualProductionError("visual runtime snapshot cannot be restored") from exc

    def _restored_source_state(self) -> tuple[int, Optional[str]]:
        payload = self._snapshot_payload
        if payload is None:
            return 0, None
        source = payload.get("source_state")
        if not isinstance(source, dict):
            raise VisualProductionError("visual runtime snapshot has no source state")
        sequence = source.get("sequence")
        digest = source.get("last_digest")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise VisualProductionError("visual runtime snapshot has invalid source sequence")
        if digest is not None:
            if not isinstance(digest, str) or len(digest) != 64:
                raise VisualProductionError("visual runtime snapshot has invalid source digest")
            try:
                int(digest, 16)
            except ValueError as exc:
                raise VisualProductionError("visual runtime snapshot has invalid source digest") from exc
        return sequence, digest

    def _validate_snapshot_alignment(self) -> None:
        payload = self._snapshot_payload
        if payload is None:
            return
        if payload.get("event_count") != self._event_count:
            raise VisualProductionError("visual runtime snapshot is behind the visual event ledger")
        if payload.get("event_store_head") != self._event_head_hash:
            raise VisualProductionError("visual runtime snapshot head does not match the visual event ledger")
        snapshot_event = payload.get("last_event")
        if snapshot_event != self._last_event:
            raise VisualProductionError("visual runtime snapshot last event does not match the visual event ledger")
        source = payload.get("source_state")
        if not isinstance(source, dict):
            raise VisualProductionError("visual runtime snapshot has no source state")
        if self._last_event is None:
            return
        context = self._last_event.get("context")
        source_ref = self._last_event.get("source_ref")
        if not isinstance(context, dict) or not isinstance(source_ref, dict):
            raise VisualProductionError("visual event is missing source continuity fields")
        frame_id = context.get("frame_id")
        if not isinstance(frame_id, str) or not frame_id.startswith("dxgi-"):
            raise VisualProductionError("visual event has invalid source frame id")
        try:
            sequence = int(frame_id.split("-", 2)[1])
        except (IndexError, ValueError) as exc:
            raise VisualProductionError("visual event has invalid source sequence") from exc
        expected_digest = source_ref.get("frame_ref")
        if not isinstance(expected_digest, str) or not expected_digest.startswith("frame:"):
            raise VisualProductionError("visual event has invalid frame evidence reference")
        if not isinstance(source.get("sequence"), int) or source["sequence"] < sequence:
            raise VisualProductionError("visual snapshot source sequence regressed behind event ledger")
        last_digest = source.get("last_digest")
        if not isinstance(last_digest, str) or len(last_digest) != 64:
            raise VisualProductionError("visual snapshot source digest is missing")

        subject = payload.get("subject_consumer")
        if not isinstance(subject, dict):
            raise VisualProductionError("visual runtime snapshot has no subject consumer state")
        if subject.get("event_count") != self._event_count:
            raise VisualProductionError("subject consumer count does not match visual event ledger")
        if subject.get("last_frame_ref") != self._last_event["source_ref"]["frame_ref"]:
            raise VisualProductionError("subject consumer last frame does not match visual event ledger")

    def _load_visual_state(self) -> None:
        """Restore the V2 tracker only from a current, self-describing snapshot."""
        if self._snapshot_payload is None:
            return
        state = self._snapshot_payload.get(self.SNAPSHOT_STATE_KEY)
        if not isinstance(state, dict):
            raise VisualProductionError("visual runtime snapshot has no V2 state")
        try:
            self.visual.restore_state(state)
            state_total = state.get("total_frames")
            if (isinstance(state_total, bool) or not isinstance(state_total, int) or
                    state_total != self._event_count):
                raise VisualProductionError("visual runtime V2 frame count does not match event ledger")
        except VisualProductionError:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise VisualProductionError("visual runtime V2 state cannot be restored") from exc

    def _load_event_store(self) -> None:
        if not self._event_path.is_file():
            return
        previous = None
        try:
            for line_number, raw in enumerate(self._event_path.read_text(encoding="utf-8").splitlines(), 1):
                record = json.loads(raw)
                if not isinstance(record, dict) or set(record) != {"event", "previous_event_sha256", "record_sha256"}:
                    raise VisualProductionError(f"visual event record {line_number} is malformed")
                event = record["event"]
                if not isinstance(event, dict):
                    raise VisualProductionError(f"visual event {line_number} is not an object")
                ok, errors = validate_event(dict(event))
                if not ok or compute_hash(event) != event.get("hash"):
                    raise VisualProductionError(f"visual event {line_number} failed validation: {errors}")
                if record["previous_event_sha256"] != previous:
                    raise VisualProductionError(f"visual event {line_number} hash chain is broken")
                unsigned = {"event": event, "previous_event_sha256": previous}
                if record["record_sha256"] != hashlib.sha256(json.dumps(
                        unsigned, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest():
                    raise VisualProductionError(f"visual event {line_number} record hash mismatch")
                previous = record["record_sha256"]
                self._last_event = event
                self._event_count += 1
                try:
                    self._subject.consume_visual_event(event)
                except Exception as exc:
                    raise VisualProductionError(f"subject visual replay failed at event {line_number}") from exc
                self._subject_event_count += 1
                self._subject_last_frame_ref = event["source_ref"]["frame_ref"]
            self._event_head_hash = previous
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise VisualProductionError("visual event store cannot be restored") from exc

    def _persist_event(self, event: dict[str, Any], timings: Optional[dict[str, float]] = None) -> None:
        started = time.perf_counter()
        previous = self._event_head_hash
        unsigned = {"event": event, "previous_event_sha256": previous}
        record = {**unsigned, "record_sha256": hashlib.sha256(json.dumps(
            unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode("utf-8")).hexdigest()}
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self._event_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._event_head_hash = record["record_sha256"]
        self._event_count += 1
        if timings is not None:
            timings["persist_event"] = time.perf_counter() - started

    def _load_action_store(self) -> None:
        if not self._actions_path.is_file():
            return
        previous = None
        try:
            for line_number, raw in enumerate(self._actions_path.read_text(encoding="utf-8").splitlines(), 1):
                record = json.loads(raw)
                if not isinstance(record, dict) or set(record) != {"action", "previous_action_sha256", "record_sha256"}:
                    raise VisualProductionError(f"visual action record {line_number} is malformed")
                action = record["action"]
                if not isinstance(action, dict):
                    raise VisualProductionError(f"visual action {line_number} is not an object")
                if record["previous_action_sha256"] != previous:
                    raise VisualProductionError(f"visual action {line_number} hash chain is broken")
                unsigned = {"action": action, "previous_action_sha256": previous}
                if record["record_sha256"] != hashlib.sha256(json.dumps(
                        unsigned, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest():
                    raise VisualProductionError(f"visual action {line_number} record hash mismatch")
                previous = record["record_sha256"]
                self._action_verifications.append(action)
            self._action_head_hash = previous
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise VisualProductionError("visual action store cannot be restored") from exc

    def _persist_action_verification(self, action: dict[str, Any]) -> None:
        previous = self._action_head_hash
        unsigned = {"action": action, "previous_action_sha256": previous}
        record = {**unsigned, "record_sha256": hashlib.sha256(json.dumps(
            unsigned, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()}
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self._actions_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._action_head_hash = record["record_sha256"]
        self._action_verifications.append(action)

    @property
    def failure(self) -> Optional[str]:
        return self._failure

    def begin_action(self, action_id: str) -> dict[str, Any]:
        """Open an action evidence window anchored at the latest real frame.

        The action itself is executed by the environment/user; the visual
        runtime only binds evidence (before-frame, after-frame, pixel diff).
        """
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a non-empty string")
        with self._latest_lock:
            before = self._last_seen_packet
            if before is None:
                raise VisualProductionError("no real screen frame observed yet for action evidence")
            if action_id in self._open_actions:
                raise VisualProductionError(f"action {action_id!r} is already open")
            self._open_actions[action_id] = before
        return {"action_id": action_id, "before_frame_id": before.frame_id,
                "before_ref": before.evidence_ref, "opened": True}

    def complete_action(self, action_id: str) -> dict[str, Any]:
        """Verify the pixel change between the before-frame and the newest frame."""
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a non-empty string")
        with self._latest_lock:
            before = self._open_actions.get(action_id)
            if before is None:
                raise VisualProductionError(f"action {action_id!r} is not open")
            after = self._last_seen_packet
            if after is None:
                raise VisualProductionError("no real screen frame observed for action completion")
            verifier = PixelVerifier()
            result = verifier.verify(before, after)
            self._open_actions.pop(action_id)
        action = {
            "action_id": action_id,
            "before_frame_id": before.frame_id,
            "after_frame_id": after.frame_id,
            "before_ref": result.before_ref,
            "after_ref": result.after_ref,
            "changed_fraction": round(float(result.changed_fraction), 6),
            "changed_pixels": int(result.changed_pixels),
            "verified": bool(result.verified),
            "reason": result.reason,
            "evidence_ref": result.evidence_ref,
            "before_mono_ns": before.mono_ns,
            "after_mono_ns": after.mono_ns,
        }
        self._persist_action_verification(action)
        return action

    def actions(self, limit: int = 100) -> list[dict[str, Any]]:
        return list(reversed(self._action_verifications))[:limit]

    def start(self) -> None:
        if self._capture_thread is not None:
            raise VisualProductionError("visual runtime is already running")
        self._capture_thread = threading.Thread(target=self._capture_loop, name="visual-capture", daemon=False)
        self._process_thread = threading.Thread(target=self._process_loop, name="visual-process", daemon=False)
        self._capture_thread.start()
        self._process_thread.start()

    def run(self, seconds: float) -> dict[str, Any]:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0:
            raise ValueError("seconds must be positive")
        self.start()
        deadline = time.monotonic() + float(seconds)
        try:
            while time.monotonic() < deadline and not self._failure:
                time.sleep(0.2)
        finally:
            self.stop()
        if self._failure:
            raise VisualProductionError(self._failure)
        return self.snapshot()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._stop.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=5.0)
        if self._process_thread is not None:
            self._process_thread.join(timeout=5.0)
        self.source.close()
        self.telemetry.stopped_mono_ns = time.monotonic_ns()
        self._write_snapshot()

    def _capture_loop(self) -> None:
        period = 1.0 / self.source.target_fps
        next_tick = time.monotonic()
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                self.telemetry.captured += 1
                packet = self.source.capture()
                if packet is None:
                    self.telemetry.duplicate_polls += 1
                else:
                    self.telemetry.valid_new += 1
                    with self._latest_lock:
                        if self._latest is not None:
                            self.telemetry.dropped_latest += 1
                        self._latest = packet
                        self._last_seen_packet = packet
            except Exception as exc:
                self.telemetry.capture_failures += 1
                self._failure = f"capture failed: {type(exc).__name__}: {exc}"
                self._stop.set()
                break
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
            if time.perf_counter() - started > 0.5:
                self._failure = "capture loop exceeded 500ms safety bound"
                self._stop.set()

    def _process_loop(self) -> None:
        while not self._stop.is_set() or self._latest is not None:
            with self._latest_lock:
                packet = self._latest
                self._latest = None
            if packet is None:
                time.sleep(0.001)
                continue
            if packet.frame_id == self._last_processed_frame_id:
                continue
            self._last_processed_frame_id = packet.frame_id
            started = time.perf_counter()
            try:
                source_sequence = int(packet.frame_id.split("-", 2)[1])
                if self._last_source_sequence is not None and source_sequence > self._last_source_sequence + 1:
                    self.telemetry.sequence_gaps += source_sequence - self._last_source_sequence - 1
                self._last_source_sequence = source_sequence
                age = max(0.0, time.monotonic_ns() - packet.mono_ns) / 1_000_000_000
                self.telemetry.queue_age_seconds.append(age)
                stage_timings: dict[str, float] = {}
                feed = self.visual.feed_frame
                kwargs = {
                    "ts": packet.mono_ns / 1_000_000_000,
                    "color_patch": packet.pixels,
                    "color_order": "BGRA",
                }
                if self._visual_supports_stage_timings:
                    kwargs["stage_timings"] = stage_timings
                result = feed(packet.pixels, **kwargs)
                for name, duration in stage_timings.items():
                    self.telemetry.stage_seconds.setdefault(name, []).append(float(duration))
                if not isinstance(result, dict) or not isinstance(result.get("frame"), dict):
                    raise VisualProductionError("VisualLearnerV2 returned an invalid frame result")
                frame = result["frame"]
                event = new_event(
                    event_id=f"visual-{packet.frame_id}", modality="visual",
                    event_type="observation", source="external",
                    ts=time.time(), ts_mono=packet.mono_ns,
                    source_ref={"frame_ref": packet.evidence_ref,
                                                "frame_id": packet.frame_id,
                                                "mono_ns": packet.mono_ns},
                    features={"visual": frame},
                    context={"frame_id": packet.frame_id, "frame_mono_ns": packet.mono_ns},
                    meta={"processed_by": "VisualLearnerV2", "alignment_status": "monotonic"},
                )
                publish_result = self.events.publish(event)
                if not isinstance(publish_result, dict) or publish_result.get("ok") is not True:
                    errors = publish_result.get("errors", []) if isinstance(publish_result, dict) else []
                    raise VisualProductionError("EventStream rejected visual event: " + "; ".join(map(str, errors)))
                self._persist_event(event, stage_timings)
                try:
                    self._subject.consume_visual_event(event)
                except Exception as exc:
                    raise VisualProductionError("subject visual consumer rejected event") from exc
                self._subject_event_count += 1
                self._subject_last_frame_ref = packet.evidence_ref
                self._last_event = event
                self.telemetry.processed += 1
                self.telemetry.processing_seconds.append(time.perf_counter() - started)
                if self.telemetry.processed % self._checkpoint_interval == 0:
                    self._write_snapshot()

            except Exception as exc:
                self._failure = f"visual processing failed: {type(exc).__name__}: {exc}"
                self._stop.set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "telemetry": self.telemetry.snapshot(),
            "event_count": self._event_count,
            "event_store_head": self._event_head_hash,
            "last_event": self._last_event,
            "visual_state": self.visual.state_snapshot(),
            "source_state": {
                "sequence": self.source._sequence,
                "last_digest": self.source._last_digest,
            },
            "action_count": len(self._action_verifications),
            "subject_consumer": {
                "type": type(self._subject).__name__,
                "event_count": self._subject_event_count,
                "last_frame_ref": self._subject_last_frame_ref,
            },
            "gabor_backend": ("opencl-exact" if getattr(self.visual, "gabor_provider", None) is not None else "cpu"),
            "failure": self._failure,
        }

    def _write_snapshot(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        target = self.state_dir / "visual_runtime.json"
        payload = self.snapshot()
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="main.py --mode production-visual")
    parser.add_argument("--mode")
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--target-fps", type=int, default=60)
    parser.add_argument("--analysis-max-side", type=int, default=320)
    parser.add_argument("--no-gpu", action="store_true",
                        help="use the CPU gabor/harris reference path (default: OpenCL exact)")
    args = parser.parse_args(argv)
    from single_instance_guard import SingleInstanceGuard
    guard = SingleInstanceGuard(lock_dir=args.state_dir)
    acquired, message = guard.acquire_lock()
    if not acquired:
        print(json.dumps({"kind": "visual_production_start_rejected", "reason": message},
                         ensure_ascii=False, sort_keys=True), flush=True)
        return 2
    runtime = None
    try:
        runtime = VisualProductionRuntime(
            target_fps=args.target_fps, analysis_max_side=args.analysis_max_side,
            state_dir=args.state_dir, use_gpu=not args.no_gpu,
        )
        result = runtime.run(args.seconds)
        print(json.dumps({"kind": "visual_production_result", **result},
                         ensure_ascii=False, sort_keys=True), flush=True)
        return 0
    finally:
        if runtime is not None:
            if runtime.failure:
                print(json.dumps({"kind": "visual_production_failed", "reason": runtime.failure},
                                 ensure_ascii=False, sort_keys=True), flush=True)
            else:
                runtime.stop()
        guard.release_lock()


__all__ = ["VisualProductionError", "VisualTelemetry", "DxgiLatestSource", "VisualProductionRuntime", "main"]
