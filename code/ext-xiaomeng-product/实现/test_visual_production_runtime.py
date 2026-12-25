import sys
import types
import time

import numpy as np

import visual_production_runtime as runtime_module


class FakeCamera:
    def __init__(self):
        self.started = False
        self.calls = 0

    def start(self, target_fps, video_mode=True):
        assert target_fps == 30
        assert video_mode is True
        self.started = True

    def get_latest_frame(self):
        self.calls += 1
        frame = np.zeros((8, 8, 4), dtype=np.uint8)
        frame[:, :, 0] = self.calls % 2
        frame[:, :, 3] = 255
        return frame

    def grab(self, new_frame_only=True):
        return self.get_latest_frame()

    def stop(self):
        self.started = False


class FakeVisual:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.total_frames = 0

    def feed_frame(self, pixels, *, ts, color_patch, color_order, stage_timings=None):
        assert pixels.dtype == np.uint8
        assert color_order == "BGRA"
        assert color_patch is pixels
        self.total_frames += 1
        if stage_timings is not None:
            stage_timings["total"] = 0.0
        return {"frame": {
            "objects": [], "signature_64": [0.0] * 64,
            "change_magnitude": 0.0, "has_motion": False,
            "roi_count": 0, "gabor_stats": {}, "frame_ts": ts,
        }, "appeared": [], "disappeared": [], "moved": [],
                "total_frames": self.total_frames, "corner_count": 0}

    def state_snapshot(self):
        return {
            "schema": "fake-visual-state-v1",
            "total_frames": self.total_frames,
        }

    def restore_state(self, payload):
        assert payload["schema"] == "fake-visual-state-v1"
        self.total_frames = int(payload["total_frames"])


def test_visual_production_runtime_uses_latest_packet_and_publishes_event(monkeypatch, tmp_path):
    camera = FakeCamera()
    fake_dxcam = types.SimpleNamespace(create=lambda output_idx=0, output_color="BGRA": camera)
    monkeypatch.setitem(sys.modules, "dxcam", fake_dxcam)
    monkeypatch.setattr(runtime_module, "VisualLearnerV2", FakeVisual)

    runtime = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    result = runtime.run(0.15)

    assert result["failure"] is None
    assert result["event_count"] > 0
    telemetry = result["telemetry"]
    assert telemetry["captured"] >= telemetry["valid_new"] >= telemetry["processed"]
    assert telemetry["process_fps"] > 0
    assert telemetry["processing_latency_seconds"]["p95"] >= 0
    assert (tmp_path / "visual_runtime.json").is_file()
    assert (tmp_path / "visual_events.jsonl").is_file()
    restored = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    assert restored.snapshot()["event_count"] == result["event_count"]
    restored.stop()


class RecordingSubject:
    def __init__(self):
        self.events = []

    def consume_visual_event(self, event):
        self.events.append(event)
        return event


def test_visual_production_runtime_delivers_v2_once_to_subject(monkeypatch, tmp_path):
    camera = FakeCamera()
    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(
        create=lambda output_idx=0, output_color="BGRA": camera))
    monkeypatch.setattr(runtime_module, "VisualLearnerV2", FakeVisual)
    subject = RecordingSubject()

    runtime = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path,
        subject_runtime=subject, use_gpu=False)
    result = runtime.run(0.15)
    assert result["failure"] is None
    assert len(subject.events) == result["event_count"]
    assert result["subject_consumer"]["event_count"] == result["event_count"]
    assert result["subject_consumer"]["last_frame_ref"] == subject.events[-1]["source_ref"]["frame_ref"]
    assert runtime.visual.total_frames == result["event_count"]

    restored_subject = RecordingSubject()
    restored = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path,
        subject_runtime=restored_subject, use_gpu=False)
    try:
        assert len(restored_subject.events) == result["event_count"]
        assert restored.snapshot()["subject_consumer"]["event_count"] == result["event_count"]
        assert restored.visual.total_frames == result["event_count"]
    finally:
        restored.stop()


def test_visual_production_runtime_restarts_with_continuity(monkeypatch, tmp_path):
    camera = FakeCamera()
    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(
        create=lambda output_idx=0, output_color="BGRA": camera))
    monkeypatch.setattr(runtime_module, "VisualLearnerV2", FakeVisual)

    first = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    first_result = first.run(0.15)
    first.stop()
    assert first_result["event_count"] > 0

    restored = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    try:
        restored_snapshot = restored.snapshot()
        assert restored_snapshot["event_count"] == first_result["event_count"]
        restored.run(0.15)
        assert restored.snapshot()["event_count"] > first_result["event_count"]
    finally:
        restored.stop()


def test_visual_production_runtime_rejects_tampered_snapshot(monkeypatch, tmp_path):
    camera = FakeCamera()
    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(
        create=lambda output_idx=0, output_color="BGRA": camera))
    monkeypatch.setattr(runtime_module, "VisualLearnerV2", FakeVisual)

    runtime = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    runtime.run(0.15)
    runtime.stop()

    import json
    path = tmp_path / "visual_runtime.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["event_count"] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")

    try:
        runtime_module.VisualProductionRuntime(
            target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    except runtime_module.VisualProductionError as exc:
        assert "ledger" in str(exc)
    else:
        raise AssertionError("tampered snapshot was not rejected")


def test_visual_production_runtime_empty_state_restart(monkeypatch, tmp_path):
    camera = FakeCamera()
    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(
        create=lambda output_idx=0, output_color="BGRA": camera))
    monkeypatch.setattr(runtime_module, "VisualLearnerV2", FakeVisual)

    first = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    first.stop()

    restored = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    assert restored.snapshot()["event_count"] == 0
    restored.stop()


def test_visual_production_runtime_action_evidence_roundtrip(monkeypatch, tmp_path):
    class VariableCamera(FakeCamera):
        def __init__(self):
            super().__init__()
            self.variant = 0

        def get_latest_frame(self):
            self.calls += 1
            frame = np.zeros((8, 8, 4), dtype=np.uint8)
            # 每帧内容由调用号唯一决定（大幅变化），动作前后必然可辨
            frame[:, :, 0] = (self.calls * 40 + self.variant) % 256
            frame[:, :, 3] = 255
            return frame

    camera = VariableCamera()
    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(
        create=lambda output_idx=0, output_color="BGRA": camera))
    monkeypatch.setattr(runtime_module, "VisualLearnerV2", FakeVisual)

    runtime = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    try:
        runtime.start()
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and runtime.snapshot()["telemetry"]["processed"] == 0:
                time.sleep(0.05)
            opened = runtime.begin_action("act-1")
            assert opened["before_frame_id"].startswith("dxgi-")
            before_count = runtime.snapshot()["telemetry"]["processed"]
            camera.variant = 3  # 让后续帧像素变化
            while time.monotonic() < deadline:
                if runtime.snapshot()["telemetry"]["processed"] > before_count:
                    break
                time.sleep(0.05)
            action = runtime.complete_action("act-1")
            assert action["action_id"] == "act-1"
            assert action["verified"] is True
            assert action["evidence_ref"].startswith("pixel-diff:")
            assert len(runtime.actions()) == 1
        finally:
            runtime.stop()

        restored = runtime_module.VisualProductionRuntime(
            target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
        try:
            assert len(restored.actions()) == 1
            assert restored.actions()[0]["action_id"] == "act-1"
        finally:
            restored.stop()
    finally:
        runtime.stop()


def test_visual_production_runtime_action_fail_closed(monkeypatch, tmp_path):
    camera = FakeCamera()
    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(
        create=lambda output_idx=0, output_color="BGRA": camera))
    monkeypatch.setattr(runtime_module, "VisualLearnerV2", FakeVisual)

    runtime = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    try:
        runtime.run(0.1)
        try:
            runtime.complete_action("never-opened")
        except runtime_module.VisualProductionError as exc:
            assert "not open" in str(exc)
        else:
            raise AssertionError("completing an unknown action did not fail closed")
    finally:
        runtime.stop()


def test_visual_production_runtime_rejects_synthetic_or_invalid_frames(monkeypatch, tmp_path):
    class BadCamera(FakeCamera):
        def get_latest_frame(self):
            return np.zeros((8, 8, 3), dtype=np.uint8)

    camera = BadCamera()
    monkeypatch.setitem(sys.modules, "dxcam", types.SimpleNamespace(
        create=lambda output_idx=0, output_color="BGRA": camera))
    monkeypatch.setattr(runtime_module, "VisualLearnerV2", FakeVisual)

    runtime = runtime_module.VisualProductionRuntime(
        target_fps=30, analysis_max_side=32, state_dir=tmp_path, use_gpu=False)
    try:
        runtime.run(0.05)
    except runtime_module.VisualProductionError as exc:
        assert "BGRA" in str(exc)
    else:
        raise AssertionError("invalid real frame did not fail closed")
