# -*- coding: utf-8 -*-
"""
action_executor.py — 通用智能 Action-to-Observation Closed Loop

Core capabilities:
  1. Action space definition: safe, constrained action vocabulary
  2. Action bridge: convert high-level actions to VirtualKeyEvent/MouseDeltaEvent
  3. Pixel verification: capture before/after frames and compute visual difference
  4. ActionGate integration: enforce authorization before execution
  5. Zero game-state leakage: verification from pixels only

Design principles:
  - Virtual events by default; real OS injection only when explicitly enabled
  - Every action produces verification evidence from pixel changes
  - VERIFIED = observable pixel change; INCONCLUSIVE = no capture or no change
  - Action authorization through ActionGate (GRANTED required for execution)
  - Frame IDs track before/after state for causality learning
"""
from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Literal
from enum import Enum

from virtual_keyboard import VirtualKeyboard, KeyCode, VirtualKeyEvent
from virtual_mouse import VirtualMouse, MouseDeltaEvent
from action_gate import ActionGate, ActionSpec, AuthorizationResult, AuthorizationVerdict
from action_gate import RiskLevel, PermissionLevel


# =====================================================================
# Action Space Definition
# =====================================================================

class ActionType(str, Enum):
    """Safe, constrained action vocabulary for 通用智能 training."""
    # Keyboard actions (direction keys + basic control)
    KEY_UP = "key_up"
    KEY_DOWN = "key_down"
    KEY_LEFT = "key_left"
    KEY_RIGHT = "key_right"
    KEY_SPACE = "key_space"
    KEY_ENTER = "key_enter"
    KEY_ESC = "key_esc"
    
    # Mouse actions (relative movement + click)
    MOUSE_MOVE = "mouse_move"          # Relative delta movement
    MOUSE_CLICK_LEFT = "mouse_click_left"
    
    # No-op
    NOOP = "noop"


# =====================================================================
# Verification Evidence
# =====================================================================

class VerificationStatus(str, Enum):
    """Action verification outcome from pixel observation."""
    VERIFIED = "VERIFIED"              # Observable pixel change detected
    INCONCLUSIVE = "INCONCLUSIVE"      # No capture, no change, or failed
    BLOCKED = "BLOCKED"                # ActionGate denied execution


@dataclass
class VerificationEvidence:
    """Pixel-based verification evidence for an executed action.
    
    This is the ground truth for learning: did the action cause
    observable visual change?
    """
    status: VerificationStatus
    
    # Frame tracking
    frame_id_before: Optional[int] = None
    frame_id_after: Optional[int] = None
    timestamp_before: float = 0.0
    timestamp_after: float = 0.0
    settling_time_ms: float = 0.0
    
    # Visual difference metrics
    diff_magnitude: float = 0.0         # RMSE or mean absolute difference
    changed_pixel_ratio: float = 0.0    # Fraction of pixels changed
    changed_regions: List[tuple] = field(default_factory=list)  # [(x, y, w, h), ...]
    
    # Metadata
    observable_change: bool = False     # Primary learning signal
    capture_success: bool = False
    details: str = ""
    
    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "frame_id_before": self.frame_id_before,
            "frame_id_after": self.frame_id_after,
            "timestamp_before": self.timestamp_before,
            "timestamp_after": self.timestamp_after,
            "settling_time_ms": self.settling_time_ms,
            "diff_magnitude": float(self.diff_magnitude),
            "changed_pixel_ratio": float(self.changed_pixel_ratio),
            "changed_regions": list(self.changed_regions),
            "observable_change": self.observable_change,
            "capture_success": self.capture_success,
            "details": self.details,
        }


@dataclass
class ActionExecutionRecord:
    """Complete record of action execution with verification."""
    action_id: str
    action_type: ActionType
    parameters: Dict[str, Any]
    
    # Authorization
    authorization: Optional[AuthorizationResult] = None
    
    # Virtual events generated
    keyboard_events: List[VirtualKeyEvent] = field(default_factory=list)
    mouse_events: List[MouseDeltaEvent] = field(default_factory=list)
    
    # Verification evidence
    verification: Optional[VerificationEvidence] = None
    
    # Timing
    timestamp_start: float = 0.0
    timestamp_end: float = 0.0
    duration_ms: float = 0.0
    
    # Execution status
    executed: bool = False
    error: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "action_id": self.action_id,
            "action_type": self.action_type.value,
            "parameters": dict(self.parameters),
            "authorization": self.authorization.verdict.value if self.authorization else None,
            "keyboard_events": len(self.keyboard_events),
            "mouse_events": len(self.mouse_events),
            "verification": self.verification.to_dict() if self.verification else None,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "duration_ms": self.duration_ms,
            "executed": self.executed,
            "error": self.error,
        }


# =====================================================================
# Frame Capture Interface (Pixel Verification Bridge)
# =====================================================================

class FrameCaptureInterface:
    """
    Interface to frame capture system for pixel verification.
    
    This bridges to the 60 FPS GPU visual pipeline being built by the other agent.
    Coordinates on Frame packet format from capture_service.py.
    """
    
    def __init__(self, capture_service=None):
        """
        Args:
            capture_service: CaptureService instance (optional for now)
        """
        self._capture_service = capture_service
        self._frame_sequence = 0
    
    def capture_frame(self) -> Optional[tuple]:
        """
        Capture current screen frame.
        
        Returns:
            (frame_id, timestamp, bgra_ndarray) or None if capture failed
        """
        if self._capture_service is not None:
            # Use real capture service
            frame = self._capture_service.frame_ring.read_latest()
            if frame:
                return (frame.id, frame.ts / 1000.0, frame.bgra_buffer)
        
        # Fallback: try dxcam one-shot
        try:
            import dxcam
            camera = dxcam.create(output_color="BGRA")
            bgra = camera.grab()
            if bgra is not None:
                self._frame_sequence += 1
                return (self._frame_sequence, time.time(), bgra)
        except Exception:
            pass
        
        return None
    
    def compute_frame_difference(
        self,
        frame_before: np.ndarray,
        frame_after: np.ndarray,
        threshold: float = 5.0
    ) -> tuple:
        """
        Compute visual difference between two frames.
        
        Args:
            frame_before: BGRA frame before action
            frame_after: BGRA frame after action
            threshold: Pixel difference threshold for change detection
        
        Returns:
            (diff_magnitude, changed_ratio, changed_regions)
        """
        if frame_before is None or frame_after is None:
            return (0.0, 0.0, [])
        
        # Ensure same shape
        if frame_before.shape != frame_after.shape:
            h = min(frame_before.shape[0], frame_after.shape[0])
            w = min(frame_before.shape[1], frame_after.shape[1])
            frame_before = frame_before[:h, :w]
            frame_after = frame_after[:h, :w]
        
        # Convert to float for computation
        fb = frame_before.astype(np.float32)
        fa = frame_after.astype(np.float32)
        
        # Compute pixel-wise difference (ignore alpha channel)
        diff = np.abs(fb[:, :, :3] - fa[:, :, :3])
        diff_magnitude = float(np.sqrt(np.mean(diff ** 2)))
        
        # Changed pixel ratio
        changed_mask = np.any(diff > threshold, axis=2)
        changed_ratio = float(np.mean(changed_mask))
        
        # Find changed regions (bounding boxes)
        changed_regions = self._find_changed_regions(changed_mask)
        
        return (diff_magnitude, changed_ratio, changed_regions)
    
    def _find_changed_regions(self, mask: np.ndarray, min_size: int = 10) -> List[tuple]:
        """Find bounding boxes of changed regions."""
        if not np.any(mask):
            return []
        
        # Simple implementation: find contiguous regions
        # For now, return single bounding box of all changes
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        if not np.any(rows) or not np.any(cols):
            return []
        
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        
        w = x_max - x_min + 1
        h = y_max - y_min + 1
        
        if w >= min_size and h >= min_size:
            return [(int(x_min), int(y_min), int(w), int(h))]
        
        return []


# =====================================================================
# Action Bridge: High-Level Actions → Virtual Events
# =====================================================================

class ActionBridge:
    """
    Convert high-level action codes into VirtualKeyEvent / MouseDeltaEvent sequences.
    
    This is the translation layer from 通用智能's action space to the virtual
    input devices.
    """
    
    def __init__(self):
        self.virtual_keyboard = VirtualKeyboard()
        self.virtual_mouse = VirtualMouse()
    
    def execute_action(
        self,
        action_type: ActionType,
        parameters: Dict[str, Any]
    ) -> tuple:
        """
        Execute action and generate virtual events.
        
        Args:
            action_type: Action to execute
            parameters: Action parameters
        
        Returns:
            (keyboard_events, mouse_events, success, error_msg)
        """
        kb_events = []
        mouse_events = []
        error = None
        
        try:
            if action_type == ActionType.KEY_UP:
                kb_events = self.virtual_keyboard.tap_key(KeyCode.UP.value)
            
            elif action_type == ActionType.KEY_DOWN:
                kb_events = self.virtual_keyboard.tap_key(KeyCode.DOWN.value)
            
            elif action_type == ActionType.KEY_LEFT:
                kb_events = self.virtual_keyboard.tap_key(KeyCode.LEFT.value)
            
            elif action_type == ActionType.KEY_RIGHT:
                kb_events = self.virtual_keyboard.tap_key(KeyCode.RIGHT.value)
            
            elif action_type == ActionType.KEY_SPACE:
                kb_events = self.virtual_keyboard.tap_key(KeyCode.SPACE.value)
            
            elif action_type == ActionType.KEY_ENTER:
                kb_events = self.virtual_keyboard.tap_key(KeyCode.ENTER.value)
            
            elif action_type == ActionType.KEY_ESC:
                kb_events = self.virtual_keyboard.tap_key(KeyCode.ESC.value)
            
            elif action_type == ActionType.MOUSE_MOVE:
                delta_x = parameters.get("delta_x", 0.0)
                delta_y = parameters.get("delta_y", 0.0)
                evt = self.virtual_mouse.move(delta_x, delta_y)
                mouse_events = [evt] if evt else []
            
            elif action_type == ActionType.MOUSE_CLICK_LEFT:
                mouse_events = self.virtual_mouse.click("left")
            
            elif action_type == ActionType.NOOP:
                # No operation - no events generated
                pass
            
            else:
                error = f"Unknown action type: {action_type}"
                return ([], [], False, error)
            
            success = len(kb_events) > 0 or len(mouse_events) > 0 or action_type == ActionType.NOOP
            return (kb_events, mouse_events, success, None)
        
        except Exception as e:
            return ([], [], False, str(e))


# =====================================================================
# Action Executor (Main Integration)
# =====================================================================

class ActionExecutor:
    """
    通用智能 action execution with pixel-only verification.
    
    Core closed loop:
      1. Receive action from 通用智能
      2. Get authorization from ActionGate
      3. Capture frame BEFORE action
      4. Execute action (generate virtual events)
      5. Wait settling time
      6. Capture frame AFTER action
      7. Compute pixel difference
      8. Return verification evidence
    
    NO GAME STATE LEAKAGE: verification comes purely from captured
    screen pixels and visual feature comparison.
    """
    
    def __init__(
        self,
        *,
        action_gate: Optional[ActionGate] = None,
        frame_capture: Optional[FrameCaptureInterface] = None,
        real_injection_enabled: bool = False,
        settling_time_ms: float = 30.0,
        diff_threshold: float = 15.0,
    ):
        """
        Args:
            action_gate: ActionGate for authorization (default: permissive)
            frame_capture: Frame capture interface (default: FrameCaptureInterface)
            real_injection_enabled: Enable real OS injection (default: False, virtual only)
            settling_time_ms: Wait time after action for screen to settle
            diff_threshold: Frame difference threshold for "observable change"
        """
        self.action_gate = action_gate or ActionGate()
        self.frame_capture = frame_capture or FrameCaptureInterface()
        self.action_bridge = ActionBridge()
        self.real_injection_enabled = real_injection_enabled
        self.settling_time_ms = settling_time_ms
        self.diff_threshold = diff_threshold
        
        # Statistics
        self.total_actions = 0
        self.verified_actions = 0
        self.blocked_actions = 0
        self.inconclusive_actions = 0
        
        # Action history
        self._action_history: List[ActionExecutionRecord] = []
    
    def execute_action(
        self,
        action_type: ActionType,
        parameters: Optional[Dict[str, Any]] = None,
        action_id: Optional[str] = None,
    ) -> ActionExecutionRecord:
        """
        Execute action with full verification cycle.
        
        Args:
            action_type: Action to execute
            parameters: Action parameters
            action_id: Unique action identifier
        
        Returns:
            ActionExecutionRecord with verification evidence
        """
        params = parameters or {}
        action_id = action_id or f"action_{self.total_actions:06d}"
        timestamp_start = time.time()
        
        self.total_actions += 1
        
        # Create execution record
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
            # Action BLOCKED or NEEDS_CONFIRMATION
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
        
        # Step 5: Wait settling time
        time.sleep(self.settling_time_ms / 1000.0)
        
        # Step 6: Capture frame AFTER action
        frame_after_data = self.frame_capture.capture_frame()
        
        if frame_after_data is None:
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
    
    def _create_action_spec(
        self,
        action_id: str,
        action_type: ActionType,
        parameters: Dict[str, Any]
    ) -> ActionSpec:
        """Create ActionSpec for authorization."""
        # Map action type to risk/permission level
        if action_type in (ActionType.KEY_UP, ActionType.KEY_DOWN,
                          ActionType.KEY_LEFT, ActionType.KEY_RIGHT,
                          ActionType.KEY_SPACE):
            risk = RiskLevel.LOW
            perm = PermissionLevel.P1
        elif action_type in (ActionType.KEY_ENTER, ActionType.KEY_ESC):
            risk = RiskLevel.MEDIUM
            perm = PermissionLevel.P1
        elif action_type == ActionType.MOUSE_MOVE:
            risk = RiskLevel.LOW
            perm = PermissionLevel.P1
        elif action_type == ActionType.MOUSE_CLICK_LEFT:
            risk = RiskLevel.MEDIUM
            perm = PermissionLevel.P1
        else:
            risk = RiskLevel.LOW
            perm = PermissionLevel.P1
        
        return ActionSpec(
            action_id=action_id,
            action_type=action_type.value,
            parameters=parameters,
            expected_effect={"type": "pixel_change"},
            reversible=True,
            risk_level=risk,
            permission_level=perm,
            device_id="virtual_input",
        )
    
    def get_stats(self) -> dict:
        """Get execution statistics."""
        return {
            "total_actions": self.total_actions,
            "verified_actions": self.verified_actions,
            "blocked_actions": self.blocked_actions,
            "inconclusive_actions": self.inconclusive_actions,
            "verification_rate": (
                self.verified_actions / max(1, self.total_actions - self.blocked_actions)
            ),
        }
    
    def get_recent_actions(self, n: int = 10) -> List[ActionExecutionRecord]:
        """Get recent action records."""
        return self._action_history[-n:]


# =====================================================================
# Self-Test
# =====================================================================

def _test():
    """Self-test for ActionExecutor"""
    print("\n[TEST] action_executor.py — 通用智能 Action-to-Observation Loop")
    
    # T1: Create executor
    print("  T1: Create ActionExecutor")
    executor = ActionExecutor()
    assert executor.total_actions == 0
    print("  [PASS] Executor created")
    
    # T2: Execute keyboard action
    print("  T2: Execute keyboard action (KEY_UP)")
    record = executor.execute_action(ActionType.KEY_UP)
    assert record.executed or record.verification.status == VerificationStatus.BLOCKED
    assert record.authorization is not None
    print(f"  [PASS] Action executed: {record.verification.status.value}")
    
    # T3: Execute mouse action
    print("  T3: Execute mouse action (MOUSE_MOVE)")
    record = executor.execute_action(
        ActionType.MOUSE_MOVE,
        parameters={"delta_x": 10.0, "delta_y": 5.0}
    )
    assert record.executed or record.verification.status == VerificationStatus.BLOCKED
    print(f"  [PASS] Mouse action: {record.verification.status.value}")
    
    # T4: Statistics
    print("  T4: Check statistics")
    stats = executor.get_stats()
    assert stats["total_actions"] >= 2
    print(f"  [PASS] Stats: {stats['total_actions']} actions, "
          f"{stats['verified_actions']} verified")
    
    print("\n  [PASS] action_executor self-test complete (4 checks)")


if __name__ == "__main__":
    _test()
