"""
Simple direct test of audio capture integration.
"""

import time
import numpy as np
from pathlib import Path

from audio_capture_integration import AudioCaptureIntegration
from screen_teaching_contracts import AudioPacket


def test_direct_audio_capture():
    """Direct test of AudioCaptureIntegration without runtime wrapper."""
    print("\n[TEST] Direct audio capture integration")
    
    segments_received = []
    
    def on_segment(packet: AudioPacket):
        segments_received.append(packet)
        print(f"  Received segment: {packet.episode_id}, duration={(packet.end_mono_ns - packet.start_mono_ns)/1e6:.1f}ms, samples={len(packet.pcm)}")
    
    integration = AudioCaptureIntegration(segment_duration_ms=200.0)
    
    try:
        integration.start(on_segment=on_segment)
        print("  Audio capture started")
        
        # Capture for 2 seconds
        time.sleep(2.0)
        
        stats = integration.get_stats()
        print(f"\n  Stats:")
        print(f"    Total frames captured: {stats['total_frames_captured']}")
        print(f"    Total segments emitted: {stats['total_segments_emitted']}")
        print(f"    Segments received in callback: {len(segments_received)}")
        
        # Verify
        expected_segments = 10
        tolerance = 3
        assert abs(len(segments_received) - expected_segments) <= tolerance, \
            f"Expected ~{expected_segments} segments, got {len(segments_received)}"
        
        # Verify segment properties
        if segments_received:
            first = segments_received[0]
            print(f"\n  First segment:")
            print(f"    Episode ID: {first.episode_id}")
            print(f"    Duration: {(first.end_mono_ns - first.start_mono_ns)/1e6:.1f}ms")
            print(f"    Sample rate: {first.sample_rate}")
            print(f"    Samples: {len(first.pcm)}")
            print(f"    Expected samples: {int(0.2 * first.sample_rate)}")
            
            # Verify PCM duration matches timestamps
            expected_samples = int((first.end_mono_ns - first.start_mono_ns) / 1e9 * first.sample_rate)
            actual_samples = len(first.pcm)
            assert abs(actual_samples - expected_samples) <= 1, \
                f"Sample count mismatch: expected {expected_samples}, got {actual_samples}"
        
        print("\n  [PASS] Direct audio capture test passed")
        
    finally:
        integration.stop()
        print("  Audio capture stopped")


if __name__ == "__main__":
    test_direct_audio_capture()
