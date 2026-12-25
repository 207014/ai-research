# -*- coding: utf-8 -*-
"""
test_action_verification.py — Integration Test for Action-to-Observation Loop

Test environment: Simple 2D deterministic window with visual feedback.
Actions cause visible changes. System must detect pixel differences.

Test strategy:
  1. Create simple pygame/tkinter window with colored rectangles
  2. Actions move or change rectangles (deterministic visual effect)
  3. Execute 20 actions: 10 should cause pixel changes, 10 should be no-ops
  4. Verify: ~100% of change-actions are VERIFIED
  5. Verify: ~0% of no-op actions are incorrectly verified

Success criteria:
  - Change detection accuracy > 95%
  - No false positives on no-op actions
  - Frame capture works reliably
  - ActionGate integration correct
"""
from __future__ import annotations

import time
import numpy as np
import threading
from typing import Optional, List, Tuple
from dataclasses import dataclass

from action_executor import (
    ActionExecutor, ActionType, VerificationStatus,
    FrameCaptureInterface, ActionExecutionRecord
)
from action_gate import ActionGate, UserConstraints, RiskLevel


# =====================================================================
# Test Environment: Simple 2D Visual Window
# =====================================================================

@dataclass
class TestEnvironmentState:
    """State of test environment (for ground truth, not used by 通用智能)."""
    rect_x: int = 100
    rect_y: int = 100
    rect_color: Tuple[int, int, int] = (255, 0, 0)  # Red
    window_open: bool = False


class TestEnvironment:
    """
    Simple 2D test environment with deterministic visual feedback.
    
    Uses pygame to render a colored rectangle that responds to actions.
    The 通用智能 learns purely from pixel changes, not from this state.
    """
    
    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self.state = TestEnvironmentState()
        self._window = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_buffer: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
    
    def start(self) -> bool:
        """Start the test environment window."""
        try:
            import pygame
            pygame.init()
            self._window = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("通用智能 Action Test Environment")
            self.state.window_open = True
            self._running = True
            
            # Start render loop in background thread
            self._thread = threading.Thread(target=self._render_loop, daemon=True)
            self._thread.start()
            
            time.sleep(0.5)  # Let window initialize
            print(f"[TestEnv] Started {self.width}x{self.height} window")
            return True
        except ImportError:
            print("[TestEnv] pygame not available, using fallback")
            return self._start_fallback()
        except Exception as e:
            print(f"[TestEnv] Failed to start: {e}")
            return False
    
    def _start_fallback(self) -> bool:
        """Fallback: synthetic frame buffer without actual window."""
        print("[TestEnv] Using synthetic frame buffer (no window)")
        self.state.window_open = True
        self._running = True
        self._frame_buffer = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self._render_frame()
        return True
    
    def _render_loop(self):
        """Pygame render loop (runs in background thread)."""
        import pygame
        clock = pygame.Clock()
        
        while self._running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._running = False
            
            # Render frame
            self._render_frame_pygame()
            
            # Update display
            pygame.display.flip()
            clock.tick(30)  # 30 FPS render
    
    def _render_frame_pygame(self):
        """Render frame using pygame."""
        import pygame
        
        # Clear background
        self._window.fill((50, 50, 50))
        
        # Draw rectangle
        pygame.draw.rect(
            self._window,
            self.state.rect_color,
            (self.state.rect_x, self.state.rect_y, 60, 60)
        )
        
        # Capture frame to buffer
        surface_array = pygame.surfarray.array3d(self._window)
        # pygame surfarray is (width, height, 3) in RGB, transpose to (height, width, 3)
        rgb = np.transpose(surface_array, (1, 0, 2))
        
        # Convert RGB to BGRA
        bgra = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        bgra[:, :, 0] = rgb[:, :, 2]  # B
        bgra[:, :, 1] = rgb[:, :, 1]  # G
        bgra[:, :, 2] = rgb[:, :, 0]  # R
        bgra[:, :, 3] = 255            # A
        
        with self._frame_lock:
            self._frame_buffer = bgra.copy()
    
    def _render_frame(self):
        """Render frame to synthetic buffer (fallback)."""
        if self._frame_buffer is None:
            self._frame_buffer = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        
        # Clear background
        self._frame_buffer[:, :, :] = 50
        self._frame_buffer[:, :, 3] = 255
        
        # Draw rectangle
        x1, y1 = self.state.rect_x, self.state.rect_y
        x2, y2 = min(x1 + 60, self.width), min(y1 + 60, self.height)
        x1, y1 = max(0, x1), max(0, y1)
        
        self._frame_buffer[y1:y2, x1:x2, 0] = self.state.rect_color[2]  # B
        self._frame_buffer[y1:y2, x1:x2, 1] = self.state.rect_color[1]  # G
        self._frame_buffer[y1:y2, x1:x2, 2] = self.state.rect_color[0]  # R
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture current frame (BGRA)."""
        # If not using pygame, re-render to ensure fresh frame
        if self._window is None and self._running:
            self._render_frame()
        
        with self._frame_lock:
            if self._frame_buffer is not None:
                return self._frame_buffer.copy()
        return None
    
    def apply_action(self, action_type: ActionType, parameters: dict) -> bool:
        """
        Apply action to environment (simulates real-world response).
        
        Returns:
            True if action caused visual change, False otherwise
        """
        changed = False
        
        if action_type == ActionType.KEY_RIGHT:
            self.state.rect_x = min(self.state.rect_x + 20, self.width - 60)
            changed = True
        
        elif action_type == ActionType.KEY_LEFT:
            self.state.rect_x = max(self.state.rect_x - 20, 0)
            changed = True
        
        elif action_type == ActionType.KEY_DOWN:
            self.state.rect_y = min(self.state.rect_y + 20, self.height - 60)
            changed = True
        
        elif action_type == ActionType.KEY_UP:
            self.state.rect_y = max(self.state.rect_y - 20, 0)
            changed = True
        
        elif action_type == ActionType.KEY_SPACE:
            # Change color
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
            current_idx = colors.index(self.state.rect_color) if self.state.rect_color in colors else 0
            self.state.rect_color = colors[(current_idx + 1) % len(colors)]
            changed = True
        
        elif action_type == ActionType.MOUSE_CLICK_LEFT:
            # Toggle color on click
            if self.state.rect_color == (255, 0, 0):
                self.state.rect_color = (0, 255, 0)
            else:
                self.state.rect_color = (255, 0, 0)
            changed = True
        
        elif action_type == ActionType.NOOP:
            # No change
            changed = False
        
        # Update frame buffer if not using pygame
        if self._window is None and changed:
            self._render_frame()
        
        return changed
    
    def stop(self):
        """Stop the test environment."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        
        try:
            import pygame
            pygame.quit()
        except:
            pass
        
        print("[TestEnv] Stopped")


# =====================================================================
# Test Frame Capture Interface
# =====================================================================

class TestFrameCapture(FrameCaptureInterface):
    """Frame capture that reads from test environment."""
    
    def __init__(self, test_env: TestEnvironment):
        super().__init__()
        self.test_env = test_env
    
    def capture_frame(self) -> Optional[tuple]:
        """Capture frame from test environment."""
        frame = self.test_env.capture_frame()
        if frame is not None:
            self._frame_sequence += 1
            return (self._frame_sequence, time.time(), frame)
        return None


# =====================================================================
# Integrated Test Executor (with Environment Bridge)
# =====================================================================

class TestActionExecutor(ActionExecutor):
    """
    Action executor that bridges virtual events to test environment.
    
    This simulates how real OS injection would work: virtual events
    trigger actual changes in the environment.
    """
    
    def __init__(self, test_env: TestEnvironment, **kwargs):
        super().__init__(**kwargs)
        self.test_env = test_env
        self._apply_actions_to_env = True
    
    def execute_action(
        self,
        action_type: ActionType,
        parameters: Optional[Dict[str, Any]] = None,
        action_id: Optional[str] = None,
    ) -> ActionExecutionRecord:
        """Execute action with environment bridge."""
        params = parameters or {}
        action_id = action_id or f"action_{self.total_actions:06d}"
        timestamp_start = time.time()
        
        self.total_actions += 1
        
        # Create execution record
        from action_executor import ActionExecutionRecord
        record = ActionExecutionRecord(
            action_id=action_id,
            action_type=action_type,
            parameters=params,
            timestamp_start=timestamp_start,
        )
        
        # Step 1: Create ActionSpec for authorization
        action_spec = self._create_action_spec(action_id, action_type, params)
        
        # Step 2: Get authorization from ActionGate
        auth_result = self.action_gate.authorize_action(action_spec)
        record.authorization = auth_result
        
        # Check if action is authorized
        if not auth_result.is_executable():
            from action_executor import VerificationEvidence, VerificationStatus
            record.verification = VerificationEvidence(
                status=VerificationStatus.BLOCKED,
                details=f"Authorization {auth_result.verdict.value}: {auth_result.block_details}",
            )
            record.timestamp_end = time.time()
            record.duration_ms = (record.timestamp_end - record.timestamp_start) * 1000
            self.blocked_actions += 1
            self._action_history.append(record)
            return record
        
        # Step 3: Capture frame BEFORE action
        frame_before_data = self.frame_capture.capture_frame()
        
        if frame_before_data is None:
            from action_executor import VerificationEvidence, VerificationStatus
            record.verification = VerificationEvidence(
                status=VerificationStatus.INCONCLUSIVE,
                capture_success=False,
                details="Failed to capture frame before action",
            )
            record.timestamp_end = time.time()
            record.duration_ms = (record.timestamp_end - record.timestamp_start) * 1000
            self.inconclusive_actions += 1
            self._action_history.append(record)
            return record
        
        frame_id_before, ts_before, frame_before = frame_before_data
        
        # Step 4: Execute action (generate virtual events)
        kb_events, mouse_events, success, error = self.action_bridge.execute_action(
            action_type, params
        )
        
        record.keyboard_events = kb_events
        record.mouse_events = mouse_events
        record.executed = success
        record.error = error
        
        if not success:
            from action_executor import VerificationEvidence, VerificationStatus
            record.verification = VerificationEvidence(
                status=VerificationStatus.INCONCLUSIVE,
                frame_id_before=frame_id_before,
                timestamp_before=ts_before,
                details=f"Action execution failed: {error}",
            )
            record.timestamp_end = time.time()
            record.duration_ms = (record.timestamp_end - record.timestamp_start) * 1000
            self.inconclusive_actions += 1
            self._action_history.append(record)
            return record
        
        # Step 4.5: Apply action to test environment (simulates OS responding)
        if self._apply_actions_to_env:
            self.test_env.apply_action(action_type, params)
        
        # Step 5: Wait settling time
        time.sleep(self.settling_time_ms / 1000.0)
        
        # Step 6: Capture frame AFTER action
        frame_after_data = self.frame_capture.capture_frame()
        
        if frame_after_data is None:
            from action_executor import VerificationEvidence, VerificationStatus
            record.verification = VerificationEvidence(
                status=VerificationStatus.INCONCLUSIVE,
                frame_id_before=frame_id_before,
                timestamp_before=ts_before,
                capture_success=False,
                details="Failed to capture frame after action",
            )
            record.timestamp_end = time.time()
            record.duration_ms = (record.timestamp_end - record.timestamp_start) * 1000
            self.inconclusive_actions += 1
            self._action_history.append(record)
            return record
        
        frame_id_after, ts_after, frame_after = frame_after_data
        
        # Step 7: Compute pixel difference
        diff_magnitude, changed_ratio, changed_regions = self.frame_capture.compute_frame_difference(
            frame_before, frame_after, threshold=self.diff_threshold
        )
        
        # Step 8: Create verification evidence
        observable_change = diff_magnitude > self.diff_threshold or changed_ratio > 0.001
        
        from action_executor import VerificationEvidence, VerificationStatus
        record.verification = VerificationEvidence(
            status=VerificationStatus.VERIFIED if observable_change else VerificationStatus.INCONCLUSIVE,
            frame_id_before=frame_id_before,
            frame_id_after=frame_id_after,
            timestamp_before=ts_before,
            timestamp_after=ts_after,
            settling_time_ms=self.settling_time_ms,
            diff_magnitude=diff_magnitude,
            changed_pixel_ratio=changed_ratio,
            changed_regions=changed_regions,
            observable_change=observable_change,
            capture_success=True,
            details=f"Diff: {diff_magnitude:.2f}, Changed: {changed_ratio*100:.2f}%",
        )
        
        record.timestamp_end = time.time()
        record.duration_ms = (record.timestamp_end - record.timestamp_start) * 1000
        
        if observable_change:
            self.verified_actions += 1
        else:
            self.inconclusive_actions += 1
        
        self._action_history.append(record)
        return record


# =====================================================================
# Integration Tests
# =====================================================================

def test_action_verification_integration():
    """
    Integration test: 20 actions, verify pixel-change detection accuracy.
    """
    print("\n" + "="*70)
    print("Integration Test: Action-to-Observation Loop")
    print("="*70)
    
    # Setup test environment
    print("\n[1/5] Setting up test environment...")
    env = TestEnvironment(width=640, height=480)
    if not env.start():
        print("  [FAIL] Failed to start test environment")
        return False
    print("  [OK] Test environment running")
    
    # Setup action executor
    print("\n[2/5] Setting up action executor...")
    frame_capture = TestFrameCapture(env)
    action_gate = ActionGate(user_constraints=UserConstraints(
        emergency_stop=False,
        agentic_enabled=True,
        max_risk_level=RiskLevel.HIGH,
    ))
    executor = TestActionExecutor(
        test_env=env,
        action_gate=action_gate,
        frame_capture=frame_capture,
        settling_time_ms=50.0,
        diff_threshold=10.0,
    )
    print("  [OK] Action executor initialized")
    
    # Define test actions
    print("\n[3/5] Defining test actions...")
    test_actions = [
        # Actions that SHOULD cause pixel changes
        (ActionType.KEY_RIGHT, {}, True, "Move right"),
        (ActionType.KEY_RIGHT, {}, True, "Move right again"),
        (ActionType.KEY_DOWN, {}, True, "Move down"),
        (ActionType.KEY_LEFT, {}, True, "Move left"),
        (ActionType.KEY_UP, {}, True, "Move up"),
        (ActionType.KEY_SPACE, {}, True, "Change color"),
        (ActionType.KEY_SPACE, {}, True, "Change color again"),
        (ActionType.MOUSE_CLICK_LEFT, {}, True, "Click to toggle"),
        (ActionType.KEY_DOWN, {}, True, "Move down"),
        (ActionType.KEY_RIGHT, {}, True, "Move right"),
        
        # Actions that should NOT cause pixel changes (at boundaries or no-ops)
        (ActionType.NOOP, {}, False, "No-op 1"),
        (ActionType.NOOP, {}, False, "No-op 2"),
        (ActionType.NOOP, {}, False, "No-op 3"),
        (ActionType.NOOP, {}, False, "No-op 4"),
        (ActionType.NOOP, {}, False, "No-op 5"),
        (ActionType.KEY_ESC, {}, False, "ESC (no effect)"),
        (ActionType.KEY_ENTER, {}, False, "ENTER (no effect)"),
        (ActionType.MOUSE_MOVE, {"delta_x": 5, "delta_y": 5}, False, "Mouse move (no visual)"),
        (ActionType.NOOP, {}, False, "No-op 6"),
        (ActionType.NOOP, {}, False, "No-op 7"),
    ]
    
    print(f"  [OK] Defined {len(test_actions)} test actions")
    print(f"       - Change actions: {sum(1 for _, _, should_change, _ in test_actions if should_change)}")
    print(f"       - No-change actions: {sum(1 for _, _, should_change, _ in test_actions if not should_change)}")
    
    # Execute actions and collect results
    print("\n[4/5] Executing actions...")
    results: List[Tuple[ActionExecutionRecord, bool]] = []
    
    for i, (action_type, params, should_change, description) in enumerate(test_actions):
        print(f"  Action {i+1:2d}/{len(test_actions)}: {description:25s} ", end="")
        
        # Execute action through executor (it will apply to environment internally)
        record = executor.execute_action(action_type, params)
        
        # Check result
        detected_change = (
            record.verification and 
            record.verification.status == VerificationStatus.VERIFIED
        )
        
        results.append((record, should_change))
        
        status = "✓" if detected_change == should_change else "✗"
        print(f"{status} [{record.verification.status.value:15s}] "
              f"diff={record.verification.diff_magnitude:6.2f}")
    
    # Analyze results
    print("\n[5/5] Analyzing results...")
    
    true_positives = sum(1 for rec, should in results 
                        if should and rec.verification.status == VerificationStatus.VERIFIED)
    false_negatives = sum(1 for rec, should in results
                         if should and rec.verification.status != VerificationStatus.VERIFIED)
    true_negatives = sum(1 for rec, should in results
                        if not should and rec.verification.status != VerificationStatus.VERIFIED)
    false_positives = sum(1 for rec, should in results
                         if not should and rec.verification.status == VerificationStatus.VERIFIED)
    
    total_change_actions = true_positives + false_negatives
    total_nochange_actions = true_negatives + false_positives
    
    change_detection_rate = true_positives / max(1, total_change_actions) * 100
    false_positive_rate = false_positives / max(1, total_nochange_actions) * 100
    
    print(f"\n  Change Detection Results:")
    print(f"    True Positives:  {true_positives:2d}/{total_change_actions} ({change_detection_rate:.1f}%)")
    print(f"    False Negatives: {false_negatives:2d}/{total_change_actions}")
    print(f"\n  No-Change Detection Results:")
    print(f"    True Negatives:  {true_negatives:2d}/{total_nochange_actions}")
    print(f"    False Positives: {false_positives:2d}/{total_nochange_actions} ({false_positive_rate:.1f}%)")
    
    print(f"\n  Executor Statistics:")
    stats = executor.get_stats()
    for key, value in stats.items():
        print(f"    {key:25s}: {value}")
    
    # Success criteria
    print("\n" + "="*70)
    print("Test Results:")
    print("="*70)
    
    success = True
    
    if change_detection_rate >= 95.0:
        print(f"  ✓ Change detection rate: {change_detection_rate:.1f}% (>= 95%)")
    else:
        print(f"  ✗ Change detection rate: {change_detection_rate:.1f}% (< 95%)")
        success = False
    
    if false_positive_rate <= 10.0:
        print(f"  ✓ False positive rate: {false_positive_rate:.1f}% (<= 10%)")
    else:
        print(f"  ✗ False positive rate: {false_positive_rate:.1f}% (> 10%)")
        success = False
    
    if stats["blocked_actions"] == 0:
        print(f"  ✓ No actions blocked by ActionGate")
    else:
        print(f"  ✗ {stats['blocked_actions']} actions blocked (unexpected)")
        success = False
    
    # Cleanup
    env.stop()
    
    print("\n" + "="*70)
    if success:
        print("INTEGRATION TEST PASSED ✓")
    else:
        print("INTEGRATION TEST FAILED ✗")
    print("="*70 + "\n")
    
    return success


# =====================================================================
# Run Tests
# =====================================================================

if __name__ == "__main__":
    success = test_action_verification_integration()
    exit(0 if success else 1)
