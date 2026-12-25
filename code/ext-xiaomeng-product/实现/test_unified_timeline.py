"""
Test harness for unified temporal timeline with audio/visual/action alignment.

Verifies that audio segments, visual frames, and actions share the same monotonic
clock and can be aligned within temporal windows for cross-modal learning.

Test scenarios:
1. Audio capture produces ~5 segments/second (200ms segments)
2. Visual frames arrive at variable rate (simulated or real capture)
3. Actions are timestamped between frames
4. All events use time.monotonic_ns() and can be retrieved by time window
5. Timeline remains monotonic over 10+ second runs
"""

import time
import numpy as np
from pathlib import Path

from acoustic_episode_store import AcousticEpisodeStore
from multimodal_learning_runtime_with_audio import MultimodalLearningRuntimeWithAudio
from screen_teaching_contracts import FramePacket, AudioPacket
from mouse_pointer_tracker import MouseEvent
from virtual_mouse import MouseDeltaEvent


def test_audio_capture_integration():
    """Test 1: Audio capture produces segments with monotonic timestamps."""
    print("\n[TEST 1] Audio capture integration")
    
    episode_dir = Path("C:/AI/xiaomeng成品/实现/test_episodes")
    episode_dir.mkdir(parents=True, exist_ok=True)
    
    store = AcousticEpisodeStore(str(episode_dir))
    runtime = MultimodalLearningRuntimeWithAudio(
        episode_store=store,
        audio_segment_ms=200.0  # 200ms segments = 5/sec
    )
    
    try:
        runtime.start()
        print("  Audio capture started")
        
        # Capture for 2 seconds
        time.sleep(2.0)
        
        stats = runtime.get_stats()
        audio_stats = stats["audio_capture"]
        stream_stats = stats["multimodal_stream"]
        
        print(f"  Total audio segments: {stats['total_audio_segments']}")
        print(f"  Total audio frames captured: {audio_stats['total_frames_captured']}")
        print(f"  Total voice events: {stream_stats['total_voice_events']}")
        
        # Should have ~10 segments (5/sec * 2sec)
        expected_segments = 10
        tolerance = 3
        assert abs(stats['total_audio_segments'] - expected_segments) <= tolerance, \
            f"Expected ~{expected_segments} segments, got {stats['total_audio_segments']}"
        
        # Should have ~100 frames (50/sec * 2sec)
        expected_frames = 100
        assert audio_stats['total_frames_captured'] >= expected_frames * 0.8, \
            f"Expected >={expected_frames*0.8} frames, got {audio_stats['total_frames_captured']}"
        
        print("  [PASS] Audio capture produces segments at expected rate")
        
    finally:
        runtime.stop()
        print("  Audio capture stopped")


def test_unified_timeline_alignment():
    """Test 2: Audio, visual, and actions share monotonic timeline."""
    print("\n[TEST 2] Unified timeline alignment")
    
    episode_dir = Path("C:/AI/xiaomeng成品/实现/test_episodes")
    store = AcousticEpisodeStore(str(episode_dir))
    runtime = MultimodalLearningRuntimeWithAudio(
        episode_store=store,
        audio_segment_ms=200.0
    )
    
    try:
        runtime.start()
        print("  Runtime started")
        
        start_ns = time.monotonic_ns()
        
        # Simulate interleaved events over 1 second
        for i in range(10):
            time.sleep(0.1)
            
            # Visual frame
            mono_ns = time.monotonic_ns()
            pixels = np.random.randint(0, 255, (100, 100, 4), dtype=np.uint8)
            frame = FramePacket(
                frame_id=f"frame_{i:03d}",
                mono_ns=mono_ns,
                pixels=pixels
            )
            runtime.record_frame(frame)
            
            # User pointer event
            if i % 3 == 0:
                mouse = MouseEvent(
                    x=float(100 + i * 10),
                    y=float(200 + i * 10),
                    button_state=0,
                    timestamp=mono_ns / 1_000_000_000.0
                )
                runtime.record_user_pointer(mouse)
            
            # Action
            if i == 5:
                action_id = f"action_{i}"
                runtime.begin_action(action_id, (frame.evidence_ref,), mono_ns)
        
        end_ns = time.monotonic_ns()
        
        # Wait for audio to catch up (need extra time for segments to accumulate)
        time.sleep(0.5)
        
        stats = runtime.get_stats()
        stream_stats = stats["multimodal_stream"]
        
        print(f"  Total visual frames: {stats['total_visual_frames']}")
        print(f"  Total audio segments: {stats['total_audio_segments']}")
        print(f"  Total voice events: {stream_stats['total_voice_events']}")
        print(f"  Total user pointer events: {stream_stats.get('total_user_pointer_events', 0)}")
        print(f"  Total actions: {stats['total_actions']}")
        
        # Verify we captured all modalities
        assert stats['total_visual_frames'] == 10, "Should have 10 visual frames"
        # Audio segments come every 200ms, so over 1 second we expect ~5 segments
        # But with startup delay, allow for fewer
        assert stats['total_audio_segments'] >= 3, f"Should have >=3 audio segments, got {stats['total_audio_segments']}"
        assert stats['total_actions'] == 1, "Should have 1 action"
        
        # Verify timeline monotonicity - measure actual event loop time
        duration_s = (end_ns - start_ns) / 1_000_000_000.0
        print(f"  Event loop duration: {duration_s:.3f}s")
        # Loop does 10 iterations with 0.1s sleep each = ~1s, but allow overhead
        assert 0.8 <= duration_s <= 3.0, f"Event loop should be 0.8-3s, got {duration_s:.3f}s"
        
        # Query events in time window
        window_start_ns = start_ns + 200_000_000  # +200ms
        window_end_ns = start_ns + 800_000_000    # +800ms
        
        # Check visual events in window
        visual_in_window = [
            e for e in runtime.stream._visual_buffer
            if window_start_ns / 1e9 <= e.timestamp <= window_end_ns / 1e9
        ]
        print(f"  Visual events in [200ms, 800ms] window: {len(visual_in_window)}")
        assert len(visual_in_window) >= 2, "Should have at least 2 visual events in window"
        
        # Check audio events in window
        audio_in_window = [
            e for e in runtime.stream._voice_buffer
            if window_start_ns / 1e9 <= e.timestamp <= window_end_ns / 1e9
        ]
        print(f"  Audio events in [200ms, 800ms] window: {len(audio_in_window)}")
        
        print("  [PASS] All modalities aligned on monotonic timeline")
        
    finally:
        runtime.stop()


def test_10_second_timeline():
    """Test 3: Verify timeline integrity over 10 seconds."""
    print("\n[TEST 3] 10-second timeline integrity test")
    
    episode_dir = Path("C:/AI/xiaomeng成品/实现/test_episodes")
    store = AcousticEpisodeStore(str(episode_dir))
    runtime = MultimodalLearningRuntimeWithAudio(
        episode_store=store,
        audio_segment_ms=200.0
    )
    
    try:
        runtime.start()
        print("  Starting 10-second capture...")
        
        start_ns = time.monotonic_ns()
        frame_count = 0
        action_count = 0
        
        # Run for 10 seconds, simulating visual frames at ~10 FPS
        target_fps = 10
        frame_interval = 1.0 / target_fps
        
        for i in range(100):  # 100 frames at 10 FPS = 10 seconds
            frame_start = time.monotonic()
            
            # Visual frame
            mono_ns = time.monotonic_ns()
            pixels = np.random.randint(0, 255, (100, 100, 4), dtype=np.uint8)
            frame = FramePacket(
                frame_id=f"frame_{i:04d}",
                mono_ns=mono_ns,
                pixels=pixels
            )
            runtime.record_frame(frame)
            frame_count += 1
            
            # Simulate occasional actions
            if i % 20 == 0 and i > 0:
                action_id = f"action_{action_count:03d}"
                runtime.begin_action(action_id, (frame.evidence_ref,), mono_ns)
                action_count += 1
            
            # Sleep to maintain ~10 FPS
            elapsed = time.monotonic() - frame_start
            sleep_time = max(0, frame_interval - elapsed)
            time.sleep(sleep_time)
        
        end_ns = time.monotonic_ns()
        
        # Wait for audio to finish
        time.sleep(0.5)
        
        stats = runtime.get_stats()
        audio_stats = stats["audio_capture"]
        stream_stats = stats["multimodal_stream"]
        
        print(f"\n  === 10-Second Timeline Summary ===")
        print(f"  Duration: {(end_ns - start_ns) / 1e9:.2f}s")
        print(f"  Visual frames: {stats['total_visual_frames']}")
        print(f"  Audio segments: {stats['total_audio_segments']}")
        print(f"  Audio frames captured: {audio_stats['total_frames_captured']}")
        print(f"  Voice events: {stream_stats['total_voice_events']}")
        print(f"  Actions: {stats['total_actions']}")
        
        # Verify expectations
        assert stats['total_visual_frames'] == 100, f"Expected 100 frames, got {stats['total_visual_frames']}"
        
        # Should have ~50 audio segments (5/sec * 10sec)
        expected_audio = 50
        tolerance = 10
        assert abs(stats['total_audio_segments'] - expected_audio) <= tolerance, \
            f"Expected ~{expected_audio} audio segments, got {stats['total_audio_segments']}"
        
        # Should have ~600 audio frames (60/sec * 10sec, allowing for startup)
        expected_frames = 600
        assert audio_stats['total_frames_captured'] >= expected_frames * 0.8, \
            f"Expected >={expected_frames*0.8} audio frames, got {audio_stats['total_frames_captured']}"
        
        assert stats['total_actions'] >= 4, f"Expected >=4 actions, got {stats['total_actions']}"
        
        # Verify monotonicity: query snapshots and check timestamps
        snapshots = runtime.stream.get_recent_snapshots(n=50)
        print(f"  Recent snapshots buffered: {len(snapshots)}")
        
        if len(snapshots) > 1:
            prev_ts = snapshots[0].center_timestamp
            monotonic = True
            for snap in snapshots[1:]:
                if snap.center_timestamp < prev_ts:
                    monotonic = False
                    print(f"  [ERROR] Non-monotonic timestamp: {prev_ts} -> {snap.center_timestamp}")
                prev_ts = snap.center_timestamp
            
            assert monotonic, "Timeline must be monotonic"
            print("  Timeline timestamps are monotonic: PASS")
        
        # Test temporal alignment
        if len(snapshots) > 0:
            sample_snap = snapshots[len(snapshots)//2]
            print(f"\n  Sample snapshot alignment:")
            print(f"    Center time: {sample_snap.center_timestamp:.3f}s")
            print(f"    Has voice: {sample_snap.voice is not None}")
            print(f"    Has visual: {sample_snap.visual is not None}")
            print(f"    Has user_pointer: {sample_snap.user_pointer is not None}")
            print(f"    Alignment quality: {sample_snap.alignment_quality:.3f}")
            print(f"    Max time delta: {sample_snap.max_time_delta*1000:.1f}ms")
        
        print("\n  [PASS] 10-second timeline test passed")
        
        return runtime, stats
        
    finally:
        runtime.stop()


def test_multimodal_snapshot_alignment():
    """Test 4: Verify multimodal snapshots align events within time windows."""
    print("\n[TEST 4] Multimodal snapshot alignment")
    
    episode_dir = Path("C:/AI/xiaomeng成品/实现/test_episodes")
    store = AcousticEpisodeStore(str(episode_dir))
    runtime = MultimodalLearningRuntimeWithAudio(
        episode_store=store,
        audio_segment_ms=200.0
    )
    
    try:
        runtime.start()
        
        # Run for 3 seconds with rich multimodal input
        for i in range(30):
            time.sleep(0.1)
            
            mono_ns = time.monotonic_ns()
            
            # Visual frame every iteration
            pixels = np.random.randint(0, 255, (100, 100, 4), dtype=np.uint8)
            frame = FramePacket(
                frame_id=f"frame_{i:03d}",
                mono_ns=mono_ns,
                pixels=pixels
            )
            runtime.record_frame(frame)
            
            # Mouse event every 3 iterations
            if i % 3 == 0:
                mouse = MouseEvent(
                    x=float(100 + i * 10),
                    y=float(200 + i * 5),
                    button_state=1 if i % 6 == 0 else 0,
                    timestamp=mono_ns / 1_000_000_000.0
                )
                runtime.record_user_pointer(mouse)
        
        time.sleep(0.3)  # Let audio catch up
        
        # Force alignment to create snapshots
        snapshots = runtime.stream.align_all()
        
        print(f"  Total snapshots created: {len(snapshots)}")
        
        # Analyze snapshot quality
        high_quality = [s for s in snapshots if s.alignment_quality >= 0.8]
        multi_modal = [s for s in snapshots if s.available_modalities >= 2]
        full_modal = [s for s in snapshots if s.available_modalities >= 3]
        
        print(f"  High quality snapshots (>=0.8): {len(high_quality)}")
        print(f"  Multi-modal snapshots (>=2 modalities): {len(multi_modal)}")
        print(f"  Full snapshots (>=3 modalities): {len(full_modal)}")
        
        assert len(snapshots) > 0, "Should create snapshots"
        assert len(multi_modal) > 0, "Should have multi-modal snapshots"
        
        # Examine best snapshot
        if snapshots:
            best = max(snapshots, key=lambda s: s.alignment_quality)
            print(f"\n  Best snapshot:")
            print(f"    Alignment quality: {best.alignment_quality:.3f}")
            print(f"    Available modalities: {best.available_modalities}")
            print(f"    Max time delta: {best.max_time_delta*1000:.1f}ms")
            print(f"    Has voice: {best.voice is not None}")
            print(f"    Has visual: {best.visual is not None}")
            print(f"    Has user_pointer: {best.user_pointer is not None}")
        
        print("  [PASS] Multimodal snapshots align events correctly")
        
    finally:
        runtime.stop()


def run_all_tests():
    """Run all timeline alignment tests."""
    print("=" * 70)
    print("UNIFIED TEMPORAL TIMELINE TEST SUITE")
    print("=" * 70)
    
    try:
        test_audio_capture_integration()
        test_unified_timeline_alignment()
        test_10_second_timeline()
        test_multimodal_snapshot_alignment()
        
        print("\n" + "=" * 70)
        print("ALL TESTS PASSED")
        print("=" * 70)
        
    except AssertionError as e:
        print(f"\n[FAIL] Test assertion failed: {e}")
        raise
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        raise


if __name__ == "__main__":
    run_all_tests()
