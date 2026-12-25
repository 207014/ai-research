"""Optional Windows desktop I/O plugin; imported only by explicit runtime setup."""
from __future__ import annotations

import time
import ctypes
import ctypes.wintypes as wintypes
import os
import threading
from dataclasses import dataclass

import numpy as np

from xiaomeng.environments.screen_contracts import FramePacket, FrameSequence

from .adapter import DesktopFrame, DesktopInputRefused
from .windows_window_capture import ExternalWindowUnavailable, WindowsWindowCapture


class MONITORINFOEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32)]


class WindowsDesktopUnavailable(RuntimeError):
    pass


class WindowsDesktopRefused(DesktopInputRefused, WindowsDesktopUnavailable):
    """A ``WindowsDesktopUnavailable`` raised as a *refusal*, not a fault.

    Every raise site of this type is the backend's own containment/availability
    verdict (the declared window is not the foreground target, the coordinates
    are outside the authorized area) reached *before* pyautogui is called:
    nothing was injected, so ``DesktopEnvironmentAdapter.execute`` records the
    refusal and leaves the body usable instead of fail-closed stopping it.
    Faults (missing modules, blocked-held-input, a window operation that really
    failed) keep raising the base ``WindowsDesktopUnavailable`` and still stop
    the body permanently.
    """


def _validate_region(region: tuple[int, int, int, int]) -> None:
    if (
        not isinstance(region, tuple)
        or len(region) != 4
        or any(type(value) is not int for value in region)
        or region[2] <= 0
        or region[3] <= 0
    ):
        raise ValueError("allowed_region must be (x, y, width, height) with positive size")


@dataclass
class WindowsDesktopBackend:
    """Uses optional Pillow/pyautogui/pygetwindow dependencies and enforces target/region constraints."""

    target_process: str
    target_title: str
    allowed_region: tuple[int, int, int, int] | None = None
    target_process_id: int | None = None
    target_hwnd: int | None = None
    capture_scope: str = "window"
    display_id: str | None = None

    def __post_init__(self) -> None:
        if self.capture_scope not in {"desktop", "display", "window", "region"}:
            raise ValueError("capture_scope must be desktop, display, window, or region")
        if self.capture_scope == "display" and not self.display_id:
            raise ValueError("display capture requires display_id")
        if self.capture_scope == "region":
            if self.allowed_region is None:
                raise ValueError("region capture requires allowed_region")
            _validate_region(self.allowed_region)
        elif self.allowed_region is not None:
            _validate_region(self.allowed_region)
        if self.capture_scope == "window" and not (
            self.target_title.strip() or self.target_process_id or self.target_hwnd
        ):
            raise ValueError("window capture requires title, process id, or hwnd")
        self._continuous_capture: WindowsWindowCapture | None = None
        self._desktop_dxcam = None
        self._desktop_dxcam_module = None
        self._desktop_dxcam_key = None
        # Output descriptors are topology metadata; querying every frame
        # forces a DXGI COM round-trip and can easily consume several ms at
        # 60 Hz.  Keep a short lived cache and refresh it only once per
        # second (or when the requested region no longer fits).
        self._desktop_dxgi_outputs: tuple[tuple[int, int, tuple[int, int, int, int]], ...] = ()
        self._desktop_dxgi_outputs_at_ns = 0
        self._desktop_dxgi_factory = None
        self._last_capture_backend = "uninitialized"
        self._desktop_dxgi_frame_ticks: int | None = None
        self._desktop_dxcam_streams: dict[tuple[int, int], object] = {}
        self._desktop_dxcam_stream_regions: dict[tuple[int, int], tuple[int, int, int, int]] = {}
        # Track only the input this body actually pressed successfully.  A
        # release must never iterate a global keyboard/mouse key list: sending
        # key-up/mouse-up for input the user is holding is an unauthorized
        # disturbance, and a reboot/rebind must not forget what is still held.
        # select_target() re-runs __post_init__ after close(), so guard the
        # initialisation to preserve any release that is still outstanding.
        if not hasattr(self, "_pressed_keys"):
            self._pressed_keys: set[str] = set()
            self._pressed_buttons: set[str] = set()
            self._last_release_failures: tuple[str, ...] = ()
        # One lock serializes every input operation: containment check, real
        # press/move, held registration, and release.  A release (revoke,
        # emergency stop, rebind) therefore can never slip between a worker's
        # check and its registration and miss a key that was just pressed.
        # select_target() re-runs __post_init__ after close(), so guard it.
        if not hasattr(self, "_input_lock"):
            self._input_lock = threading.RLock()
            # Set when a failed release during rebind leaves input held: the
            # body stays closed to new input until a later release succeeds.
            self._input_blocked = False
        # A declared window stream is created only in window mode.  Desktop,
        # display and region modes must never accidentally narrow to a stale
        # title supplied by a previous selection.
        if self.capture_scope == "window" and self.allowed_region is None:
            try:
                self._continuous_capture = WindowsWindowCapture(
                    target_title=self.target_title,
                    target_process=self.target_process,
                    target_process_id=self.target_process_id,
                    target_hwnd=self.target_hwnd,
                )
            except (ExternalWindowUnavailable, ValueError):
                self._continuous_capture = None

    def select_target(
        self,
        *,
        capture_scope: str,
        target_title: str = "",
        target_process: str = "desktop",
        target_process_id: int | None = None,
        target_hwnd: int | None = None,
        allowed_region: tuple[int, int, int, int] | None = None,
        display_id: str | None = None,
    ) -> None:
        """Switch the one real capture body to a user-selected source.

        Selection is an in-place rebind: native streams are closed before the
        new source is resolved, so the subject keeps one body and never runs a
        parallel capture loop.  The caller is responsible for updating its
        permission policy atomically with this operation.
        """
        if capture_scope not in {"desktop", "display", "window", "region"}:
            raise ValueError("capture_scope must be desktop, display, window, or region")
        if capture_scope == "display" and not display_id:
            raise ValueError("display capture requires display_id")
        if capture_scope == "region":
            if allowed_region is None:
                raise ValueError("region capture requires allowed_region")
            _validate_region(allowed_region)
        elif allowed_region is not None:
            _validate_region(allowed_region)
        if capture_scope == "window" and not (
            str(target_title).strip() or target_process_id or target_hwnd
        ):
            raise ValueError("window capture requires title, process id, or hwnd")
        with self._input_lock:
            # Never rebind while input is still held: release first.  A release
            # is attempted before the native streams move so the old target's
            # held keys/buttons cannot be pressed into the new one.  If it
            # fails, the body keeps its old binding (now with native streams
            # closed) and refuses new input until a later release succeeds.
            failures = self._release_all_locked()
            if failures:
                self._input_blocked = True
                self._close_native()
                raise WindowsDesktopUnavailable(
                    f"target switch refused: input release incomplete ({len(failures)})")
            self._input_blocked = False
            self._close_native()
            self.capture_scope = capture_scope
            self.target_title = str(target_title)
            self.target_process = str(target_process)
            self.target_process_id = target_process_id
            self.target_hwnd = target_hwnd
            self.allowed_region = allowed_region
            self.display_id = display_id
            self.__post_init__()

    @staticmethod
    def available_displays() -> tuple[tuple[str, tuple[int, int, int, int]], ...]:
        """Enumerate current physical display bounds in virtual coordinates."""
        if os.name != "nt":
            return ()
        monitors: list[tuple[str, tuple[int, int, int, int]]] = []
        user32 = ctypes.windll.user32
        callback_type = ctypes.WINFUNCTYPE(
            ctypes.c_int, wintypes.HMONITOR, wintypes.HDC,
            ctypes.POINTER(wintypes.RECT), wintypes.LPARAM,
        )

        @callback_type
        def callback(handle, _dc, _rect, _data):
            info = MONITORINFOEXW()
            info.cbSize = ctypes.sizeof(info)
            if user32.GetMonitorInfoW(handle, ctypes.byref(info)):
                rect = info.rcMonitor
                bounds = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                    monitors.append((str(info.szDevice), bounds))
            return 1

        user32.EnumDisplayMonitors(0, 0, callback, 0)
        return tuple(monitors)

    def _modules(self):
        try:
            from PIL import ImageGrab
            import pyautogui
            import pygetwindow as gw
        except ImportError as exc:
            raise WindowsDesktopUnavailable("install Pillow, pyautogui, and pygetwindow to enable the Windows desktop plugin") from exc
        return ImageGrab, pyautogui, gw

    def _verify_foreground(self) -> tuple[bool, str]:
        """Verify the actual foreground window matches the declared target."""
        try:
            _, _, gw = self._modules()
            active = gw.getActiveWindow()
            if active is None:
                return False, "no active window"
            if self.target_title and self.target_title not in active.title:
                return False, f"foreground window '{active.title}' does not contain '{self.target_title}'"
            return True, active.title
        except Exception as e:
            return False, f"foreground verification failed: {e}"

    def _verify_declared_window(self) -> tuple[bool, str]:
        """Ensure control still targets the same declared HWND as capture."""
        if self.capture_scope in {"desktop", "display", "region"} and not (
            self.target_title.strip() or self.target_process_id or self.target_hwnd
        ):
            return True, self.capture_scope
        if self._continuous_capture is None:
            return self._verify_foreground()
        try:
            hwnd = self._continuous_capture._resolve_hwnd()
            if hwnd is None:
                return False, "declared window is unavailable"
            foreground = int(ctypes.windll.user32.GetForegroundWindow())
            if foreground != int(hwnd):
                title = self._continuous_capture._window_title(foreground) if foreground else ""
                return False, f"foreground window '{title}' is not the declared target"
            return True, self._continuous_capture._window_title(hwnd)
        except Exception as exc:
            return False, f"declared window verification failed: {exc}"

    def _verify_coordinates(self, x: int | None, y: int | None) -> tuple[bool, str]:
        """Check coordinates are within the currently authorized physical bounds."""
        if x is None or y is None:
            return True, "no coordinates"
        if self.capture_scope == "display":
            bounds = self._display_bbox(self.display_id)
            if bounds is None:
                return False, "selected display is unavailable"
            rx, ry, right, bottom = bounds
            if not (rx <= x < right and ry <= y < bottom):
                return False, f"coordinates ({x},{y}) outside selected display {self.display_id}"
            return True, "within selected display"
        if self.capture_scope == "window" and self._continuous_capture is not None:
            hwnd = self._continuous_capture._resolve_hwnd()
            bounds = self._continuous_capture._client_bbox(hwnd) if hwnd else None
            if bounds is None:
                return False, "declared window client area is unavailable"
            left, top, right, bottom = bounds
            if not (left <= x < right and top <= y < bottom):
                return False, f"coordinates ({x},{y}) outside window client area {bounds}"
            return True, "within window client area"
        if self.allowed_region is None:
            return True, "no region restriction"
        rx, ry, rw, rh = self.allowed_region
        if not (rx <= x < rx + rw and ry <= y < ry + rh):
            return False, f"coordinates ({x},{y}) outside region ({rx},{ry},{rw},{rh})"
        return True, "within region"

    def target_identity(self) -> tuple[str, str]:
        if self._continuous_capture is not None:
            return self._continuous_capture.target_identity()
        if self.capture_scope in {"desktop", "display", "region"} and not (
            self.target_title.strip() or self.target_process_id or self.target_hwnd
        ):
            return self.target_process, self.capture_scope if self.display_id is None else str(self.display_id)
        ok, title = self._verify_foreground()
        return self.target_process, title if ok else f"NOT_VERIFIED:{self.target_title}"

    @property
    def performance_metadata(self) -> dict[str, object]:
        """Expose measured capture path and authorization geometry for audits."""
        return {
            "capture_scope": self.capture_scope,
            "backend": self._last_capture_backend,
            "display_id": self.display_id,
            "allowed_region": self.allowed_region,
            "continuous_dxgi": self._desktop_dxcam is not None or bool(self._desktop_dxcam_streams),
            "active_streams": len(self._desktop_dxcam_streams) + (1 if self._desktop_dxcam is not None else 0),
        }

    def capture(self) -> DesktopFrame:
        if self._continuous_capture is not None and self.allowed_region is None:
            try:
                return self._continuous_capture.capture()
            except ExternalWindowUnavailable as exc:
                # A declared window source must never widen into a whole
                # desktop read when its real stream is unavailable.
                raise WindowsDesktopUnavailable(str(exc)) from exc
        ok, reason = self._verify_declared_window()
        if not ok:
            raise WindowsDesktopUnavailable(f"target verification failed: {reason}")
        
        # Desktop/display/region use the same latest-frame DXGI path whenever
        # the requested bounds fit one physical output.  This keeps capture
        # off the synchronous GDI/Pillow path at native resolution and lets
        # dxcam use the active GPU duplication surface.  A virtual desktop or
        # cross-output region has no single DXGI coordinate space and is
        # explicitly recorded as the real Pillow fallback.
        dxgi_bbox = None
        if self.capture_scope == "display":
            dxgi_bbox = self._display_bbox(self.display_id)
        elif self.capture_scope == "region" and self.allowed_region is not None:
            rx, ry, rw, rh = self.allowed_region
            dxgi_bbox = (rx, ry, rx + rw, ry + rh)
        elif self.capture_scope == "desktop":
            displays = self.available_displays()
            if len(displays) == 1:
                dxgi_bbox = displays[0][1]
            elif len(displays) > 1:
                native = None
                # A newly started DXGI output may need one compositor tick to
                # publish its first ring-buffer surface.  Retry briefly before
                # declaring the real multi-display path unavailable; otherwise
                # the first observation would unnecessarily fall back to GDI.
                for _ in range(3):
                    native = self._capture_dxgi_full_desktop(displays)
                    if native is not None:
                        break
                    time.sleep(0.005)
                if native is not None:
                    pixels, source, capture_id, sequence = native
                    self._last_capture_backend = "dxgi"
                    return DesktopFrame.from_owned_pixels(
                        pixels=pixels, monotonic_ns=time.monotonic_ns(),
                        target_id=f"{self.target_process}:desktop",
                        capture_id=capture_id, source_id=source,
                        sequence=sequence,
                    )
        if dxgi_bbox is not None:
            native = self._capture_dxgi_area(dxgi_bbox)
            if native is not None:
                pixels, source = native
                self._last_capture_backend = "dxgi"
                capture_id = (
                    f"{self.capture_scope}:dxgi:{self._desktop_dxgi_frame_ticks}"
                    if self._desktop_dxgi_frame_ticks is not None else None
                )
                # The present ticks belong to this exact duplication stream;
                # the stream key keeps another output/region incomparable.
                sequence = (
                    FrameSequence(
                        f"dxgi-present-ticks:{self._desktop_dxgi_stream_key()}",
                        int(self._desktop_dxgi_frame_ticks))
                    if self._desktop_dxgi_frame_ticks is not None else None
                )
                return DesktopFrame.from_owned_pixels(
                    pixels=pixels, monotonic_ns=time.monotonic_ns(),
                    target_id=f"{self.target_process}:{self.capture_scope}",
                    capture_id=capture_id,
                    source_id=source, sequence=sequence,
                )

        if self.capture_scope == "display":
            ImageGrab, _, _ = self._modules()
            bbox = self._display_bbox(self.display_id)
            if bbox is None:
                raise WindowsDesktopUnavailable("requested display is unavailable")
            image = ImageGrab.grab(bbox=bbox, all_screens=True)
            source = f"pillow:display:{self.display_id}"
        elif self.allowed_region:
            ImageGrab, _, _ = self._modules()
            rx, ry, rw, rh = self.allowed_region
            image = ImageGrab.grab(bbox=(rx, ry, rx + rw, ry + rh), all_screens=True)
            source = "pillow:bounded-region"
        else:
            ImageGrab, _, _ = self._modules()
            image = ImageGrab.grab(all_screens=True)
            source = "pillow:desktop"
        self._last_capture_backend = "pillow"
        
        rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        pixels = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]], dtype=np.uint8)
        if pixels.size == 0:
            raise WindowsDesktopUnavailable("desktop capture returned an empty frame")
        return DesktopFrame.from_owned_pixels(
            pixels=pixels,
            monotonic_ns=time.monotonic_ns(),
            target_id=f"{self.target_process}:{self.target_title}",
            source_id=source,
        )

    @staticmethod
    def _display_bbox(display_id: str | None) -> tuple[int, int, int, int] | None:
        """Return the current physical-pixel bounds for one Windows display."""
        monitors = list(WindowsDesktopBackend.available_displays())
        if not monitors:
            return None
        if display_id:
            for name, bounds in monitors:
                if name == display_id or name.endswith(str(display_id)):
                    return bounds
            # A stale display id after hot-unplug must be surfaced to the
            # lifecycle so it can pause/rebind, never silently move to the
            # first remaining monitor.
            return None
        return monitors[0][1]

    def capture_packet(self) -> FramePacket:
        """Expose the real desktop stream to the persistent visual organ."""
        frame = self.capture()
        return FramePacket.from_frozen_pixels(
            frame_id=frame.frame_id,
            mono_ns=frame.monotonic_ns,
            pixels=frame.pixels,
            source=frame.source_id,
            sequence=frame.sequence,
        )

    def _desktop_dxgi_stream_key(self) -> str:
        """The DXGI stream a desktop present tick belongs to."""
        key = self._desktop_dxcam_key
        if key is None:
            return "unbound"
        device_idx, output_idx, region = key
        return (f"dev{device_idx}:out{output_idx}:"
                f"{region[0]},{region[1]},{region[2]},{region[3]}")

    def _close_native(self) -> None:
        """Close native capture streams without touching tracked input state."""
        if self._continuous_capture is not None:
            self._continuous_capture.close()
        self._release_desktop_dxcam()

    def close(self) -> None:
        # Rebinding or teardown must not leave this body's keys/buttons held.
        # Release is best effort and is never gated on target/focus
        # verification; any failure stays observable through
        # last_release_failures and the still-registered held_inputs.
        with self._input_lock:
            try:
                self._release_all_locked()
            except Exception as exc:  # release_all is defensive but teardown must not fail
                self._last_release_failures = (f"release_all:{type(exc).__name__}:{exc}",)
            self._close_native()

    def _capture_dxgi_area(self, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, str] | None:
        """Capture one physical output region from DXGI using latest-frame exchange."""
        if os.name != "nt":
            return None
        left, top, right, bottom = bbox
        if right <= left or bottom <= top:
            return None
        try:
            if self._desktop_dxcam_module is None:
                import dxcam
                self._desktop_dxcam_module = dxcam
            now_ns = time.monotonic_ns()
            # Refresh output topology at most once per second.  A failed
            # lookup still triggers an immediate refresh so hot-plug and
            # display migration are observed without silently widening the
            # authorized region.
            if (not self._desktop_dxgi_outputs or
                    now_ns - self._desktop_dxgi_outputs_at_ns >= 1_000_000_000):
                factory = self._desktop_dxgi_factory
                if factory is None:
                    factory = getattr(self._desktop_dxcam_module, "__factory", None)
                    if factory is None:
                        factory = self._desktop_dxcam_module.DXFactory()
                    self._desktop_dxgi_factory = factory
                outputs_cache: list[tuple[int, int, tuple[int, int, int, int]]] = []
                for device_idx, outputs in enumerate(factory.outputs):
                    for output_idx, output in enumerate(outputs):
                        output.update_desc()
                        rect = output.desc.DesktopCoordinates
                        bounds = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                        if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                            outputs_cache.append((device_idx, output_idx, bounds))
                self._desktop_dxgi_outputs = tuple(outputs_cache)
                self._desktop_dxgi_outputs_at_ns = now_ns
            selected = next(
                ((device_idx, output_idx, bounds)
                 for device_idx, output_idx, bounds in self._desktop_dxgi_outputs
                 if bounds[0] <= left and bounds[1] <= top and bounds[2] >= right and bounds[3] >= bottom),
                None,
            )
            if selected is None:
                # The cached topology may be stale after a monitor change.
                self._desktop_dxgi_outputs = ()
                self._release_desktop_dxcam()
                return None
            device_idx, output_idx, bounds = selected
            region = (left - bounds[0], top - bounds[1], right - bounds[0], bottom - bounds[1])
            key = (device_idx, output_idx, region)
            if self._desktop_dxcam is None or self._desktop_dxcam_key != key:
                self._release_desktop_dxcam()
                try:
                    self._desktop_dxcam = self._desktop_dxcam_module.create(
                        device_idx=device_idx, output_idx=output_idx,
                        output_color="BGRA", max_buffer_len=2,
                    )
                except TypeError:
                    self._desktop_dxcam = self._desktop_dxcam_module.create(
                        device_idx=device_idx, output_idx=output_idx, output_color="BGRA",
                    )
                # The production observer consumes at 60 Hz. Matching the
                # native stream cadence avoids an extra ring-buffer copy rate
                # that only creates contention without usable observations.
                self._desktop_dxcam.start(region=region, target_fps=60)
                self._desktop_dxcam_key = key
            try:
                frame = self._desktop_dxcam.grab(copy=True)
            except (AttributeError, TypeError):
                frame = self._desktop_dxcam.get_latest_frame(copy=True)
            if frame is None:
                return None
            pixels = np.asarray(frame, dtype=np.uint8)
            expected = (bottom - top, right - left)
            if pixels.ndim != 3 or pixels.shape[:2] != expected:
                return None
            ticks = getattr(self._desktop_dxcam, "latest_frame_ticks", None)
            try:
                self._desktop_dxgi_frame_ticks = None if ticks is None else int(ticks)
            except (TypeError, ValueError, OverflowError):
                self._desktop_dxgi_frame_ticks = None
            return np.ascontiguousarray(pixels), f"dxgi:{self.capture_scope}:{left},{top},{right},{bottom}"
        except Exception:
            self._release_desktop_dxcam()
            return None

    def _release_desktop_dxcam(self) -> None:
        if self._desktop_dxcam is not None:
            try:
                self._desktop_dxcam.stop()
            except Exception:
                pass
            try:
                self._desktop_dxcam.release()
            except Exception:
                pass
        self._desktop_dxcam = None
        self._desktop_dxcam_key = None
        self._desktop_dxgi_frame_ticks = None
        # Keep the factory object (it is process-wide in dxcam), but force
        # descriptor refresh after stream/output failure.
        self._desktop_dxgi_outputs = ()
        self._desktop_dxgi_outputs_at_ns = 0
        for camera in tuple(self._desktop_dxcam_streams.values()):
            try:
                camera.stop()
            except Exception:
                pass
            try:
                camera.release()
            except Exception:
                pass
        self._desktop_dxcam_streams.clear()
        self._desktop_dxcam_stream_regions.clear()

    def _capture_dxgi_full_desktop(
        self, displays: tuple[tuple[str, tuple[int, int, int, int]], ...]
    ) -> tuple[np.ndarray, str, str | None, FrameSequence | None] | None:
        """Compose all current physical outputs from independent DXGI streams."""
        if os.name != "nt" or not displays:
            return None
        try:
            if self._desktop_dxcam_module is None:
                import dxcam
                self._desktop_dxcam_module = dxcam
            factory = self._desktop_dxgi_factory
            if factory is None:
                factory = getattr(self._desktop_dxcam_module, "__factory", None) or self._desktop_dxcam_module.DXFactory()
                self._desktop_dxgi_factory = factory
            output_keys: list[tuple[tuple[str, tuple[int, int, int, int]], tuple[int, int]]] = []
            for name, bounds in displays:
                match = None
                for device_idx, outputs in enumerate(factory.outputs):
                    for output_idx, output in enumerate(outputs):
                        output.update_desc()
                        rect = output.desc.DesktopCoordinates
                        current = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                        if current == bounds:
                            match = (device_idx, output_idx)
                            break
                    if match:
                        break
                if match is None:
                    return None
                output_keys.append(((name, bounds), match))
            left = min(bounds[0] for _, bounds in displays)
            top = min(bounds[1] for _, bounds in displays)
            right = max(bounds[2] for _, bounds in displays)
            bottom = max(bounds[3] for _, bounds in displays)
            canvas = np.zeros((bottom - top, right - left, 4), dtype=np.uint8)
            ticks: list[int] = []
            for (_name, bounds), key in output_keys:
                device_idx, output_idx = key
                region = (0, 0, bounds[2] - bounds[0], bounds[3] - bounds[1])
                camera = self._desktop_dxcam_streams.get(key)
                if camera is None or self._desktop_dxcam_stream_regions.get(key) != region:
                    if camera is not None:
                        try: camera.stop()
                        except Exception: pass
                        try: camera.release()
                        except Exception: pass
                    try:
                        camera = self._desktop_dxcam_module.create(device_idx=device_idx, output_idx=output_idx, output_color="BGRA", max_buffer_len=2)
                    except TypeError:
                        camera = self._desktop_dxcam_module.create(device_idx=device_idx, output_idx=output_idx, output_color="BGRA")
                    # Keep each physical-output stream aligned with the
                    # observer cadence; composition must not outrun its
                    # consumer and accumulate avoidable copies.
                    camera.start(region=region, target_fps=60)
                    self._desktop_dxcam_streams[key] = camera
                    self._desktop_dxcam_stream_regions[key] = region
                try:
                    frame = camera.grab(copy=True)
                except (AttributeError, TypeError):
                    frame = camera.get_latest_frame(copy=True)
                if frame is None:
                    return None
                pixels = np.asarray(frame, dtype=np.uint8)
                if pixels.shape[:2] != (bounds[3] - bounds[1], bounds[2] - bounds[0]):
                    return None
                canvas[bounds[1] - top:bounds[3] - top, bounds[0] - left:bounds[2] - left] = pixels
                stamp = getattr(camera, "latest_frame_ticks", None)
                if stamp is not None:
                    try: ticks.append(int(stamp))
                    except (TypeError, ValueError, OverflowError): pass
            capture_id = f"desktop:dxgi:{max(ticks)}" if ticks else None
            # The composed canvas may only claim an arrival sequence when
            # *every* output reported a present stamp: present times share one
            # QPC clock, so the newest stamp is the newest surface in the
            # composition.  A missing stamp anywhere means no sequence at all
            # (no partial or estimated one), and consumers must then fail closed.
            sequence = (
                FrameSequence(
                    f"dxgi-present-ticks:desktop-composite:{left},{top},{right},{bottom}",
                    int(max(ticks)))
                if len(ticks) == len(output_keys) else None
            )
            return (canvas, f"dxgi:desktop:{left},{top},{right},{bottom}",
                    capture_id, sequence)
        except Exception:
            return None

    def _assert_input_allowed(self) -> None:
        """Refuse new input while a failed rebind release keeps input held."""
        if self._input_blocked:
            raise WindowsDesktopUnavailable(
                "input is blocked until outstanding held input is released")

    def move(self, x: int, y: int) -> None:
        with self._input_lock:
            self._assert_input_allowed()
            _, pyautogui, _ = self._modules()
            ok, reason = self._verify_declared_window()
            if not ok:
                raise WindowsDesktopRefused(f"move refused: {reason}")
            ok, reason = self._verify_coordinates(x, y)
            if not ok:
                raise WindowsDesktopRefused(f"move refused: {reason}")
            pyautogui.moveTo(x, y, duration=0)

    @staticmethod
    def _cursor_xy(cursor: object) -> tuple[int, int]:
        """Read the real cursor position from a Point or a plain pair."""
        try:
            return int(cursor.x), int(cursor.y)
        except AttributeError:
            return int(cursor[0]), int(cursor[1])

    def move_relative(self, dx: int, dy: int) -> None:
        with self._input_lock:
            self._assert_input_allowed()
            _, pyautogui, _ = self._modules()
            ok, reason = self._verify_declared_window()
            if not ok:
                raise WindowsDesktopRefused(f"relative move refused: {reason}")
            x, y = self._cursor_xy(pyautogui.position())
            # Both the start and the resulting end point must stay authorized: a
            # relative move may not escape the region even when it ends inside it.
            for label, (cx, cy) in (("start", (x, y)), ("end", (x + int(dx), y + int(dy)))):
                ok, reason = self._verify_coordinates(cx, cy)
                if not ok:
                    raise WindowsDesktopRefused(f"relative move refused: {label} {reason}")
            pyautogui.moveRel(int(dx), int(dy), duration=0)

    def click(self, button: str) -> None:
        with self._input_lock:
            self._assert_input_allowed()
            _, pyautogui, _ = self._modules()
            ok, reason = self._verify_declared_window()
            if not ok:
                raise WindowsDesktopRefused(f"click refused: {reason}")
            # A click acts at the current cursor location.  Enforce the same
            # physical containment as an explicit move so a window-bound organ
            # cannot click outside its authorized client area.
            ok, reason = self._verify_coordinates(*self._cursor_xy(pyautogui.position()))
            if not ok:
                raise WindowsDesktopRefused(f"click refused: {reason}")
            if button not in {"left", "right", "middle"}:
                raise ValueError("unsupported mouse button")
            pyautogui.click(button=button)

    def button_down(self, button: str) -> None:
        with self._input_lock:
            self._assert_input_allowed()
            _, pyautogui, _ = self._modules()
            ok, reason = self._verify_declared_window()
            if not ok:
                raise WindowsDesktopRefused(f"button down refused: {reason}")
            if button not in {"left", "right", "middle"}:
                raise ValueError("unsupported mouse button")
            # A held button acts at the current cursor location; refuse to press
            # outside the authorized area just like a click.
            ok, reason = self._verify_coordinates(*self._cursor_xy(pyautogui.position()))
            if not ok:
                raise WindowsDesktopRefused(f"button down refused: {reason}")
            pyautogui.mouseDown(button=button)
            self._pressed_buttons.add(button)

    def button_up(self, button: str) -> None:
        with self._input_lock:
            _, pyautogui, _ = self._modules()
            if button not in {"left", "right", "middle"}:
                raise ValueError("unsupported mouse button")
            # Release is cleanup: never block it on a lost target/focus, and
            # never synthesize a release for a button this body did not press.
            if button not in self._pressed_buttons:
                return
            pyautogui.mouseUp(button=button)
            self._pressed_buttons.discard(button)

    def key(self, key: str) -> None:
        with self._input_lock:
            self._assert_input_allowed()
            _, pyautogui, _ = self._modules()
            ok, reason = self._verify_declared_window()
            if not ok:
                raise WindowsDesktopRefused(f"key refused: {reason}")
            pyautogui.press(key)

    def key_down(self, key: str) -> None:
        with self._input_lock:
            self._assert_input_allowed()
            _, pyautogui, _ = self._modules()
            ok, reason = self._verify_declared_window()
            if not ok:
                raise WindowsDesktopRefused(f"key down refused: {reason}")
            pyautogui.keyDown(key)
            self._pressed_keys.add(key)

    def key_up(self, key: str) -> None:
        with self._input_lock:
            _, pyautogui, _ = self._modules()
            # Release is cleanup: never block it on a lost target/focus, and
            # never release a key this body did not press.
            if key not in self._pressed_keys:
                return
            pyautogui.keyUp(key)
            self._pressed_keys.discard(key)

    def scroll(self, amount: int) -> None:
        with self._input_lock:
            self._assert_input_allowed()
            _, pyautogui, _ = self._modules()
            ok, reason = self._verify_declared_window()
            if not ok:
                raise WindowsDesktopRefused(f"scroll refused: {reason}")
            # The wheel acts at the current cursor location, so it carries the
            # same containment boundary as a click.
            ok, reason = self._verify_coordinates(*self._cursor_xy(pyautogui.position()))
            if not ok:
                raise WindowsDesktopRefused(f"scroll refused: {reason}")
            pyautogui.scroll(int(amount))

    def window_action(self, action: str, parameters: dict[str, object]) -> None:
        ok, reason = self._verify_declared_window()
        if not ok: raise WindowsDesktopRefused(f"window action refused: {reason}")
        hwnd = self.target_hwnd
        if not hwnd: raise WindowsDesktopUnavailable("window action requires target hwnd")
        user32 = ctypes.windll.user32
        commands = {"minimize": 6, "maximize": 3, "restore": 9}
        if action == "activate":
            if not user32.SetForegroundWindow(hwnd): raise WindowsDesktopUnavailable("activate failed")
        elif action == "close":
            user32.PostMessageW(hwnd, 0x0010, 0, 0)
        elif action in commands:
            user32.ShowWindow(hwnd, commands[action])
        else: raise ValueError("unsupported window action")

    def write(self, text: str) -> None:
        with self._input_lock:
            self._assert_input_allowed()
            _, pyautogui, _ = self._modules()
            ok, reason = self._verify_declared_window()
            if not ok:
                raise WindowsDesktopRefused(f"write refused: {reason}")
            pyautogui.write(text, interval=0)

    @property
    def held_inputs(self) -> dict[str, tuple[str, ...]]:
        """Input this body is still holding down, for audit and retry."""
        with self._input_lock:
            return {
                "keys": tuple(sorted(self._pressed_keys)),
                "buttons": tuple(sorted(self._pressed_buttons)),
            }

    @property
    def last_release_failures(self) -> tuple[str, ...]:
        with self._input_lock:
            return self._last_release_failures

    def release_all(self) -> tuple[str, ...]:
        """Release only the input this body actually pressed.

        Returns human-readable descriptions of releases that failed.  A failed
        release stays registered so the caller can observe and retry it; a lost
        target or focus never blocks the attempt, because cleanup must still
        run.  The global keyboard key list is deliberately never touched.
        """
        with self._input_lock:
            return self._release_all_locked()

    def _release_all_locked(self) -> tuple[str, ...]:
        """Release tracked input; caller must already hold ``_input_lock``."""
        if not self._pressed_keys and not self._pressed_buttons:
            self._last_release_failures = ()
            self._input_blocked = False
            return ()
        try:
            _, pyautogui, _ = self._modules()
        except Exception as exc:
            failures = (f"modules_unavailable:{type(exc).__name__}:{exc}",)
            self._last_release_failures = failures
            return failures
        failures: list[str] = []
        for key in tuple(self._pressed_keys):
            try:
                pyautogui.keyUp(key)
            except Exception as exc:
                failures.append(f"key:{key}:{type(exc).__name__}")
            else:
                self._pressed_keys.discard(key)
        for button in tuple(self._pressed_buttons):
            try:
                pyautogui.mouseUp(button=button)
            except Exception as exc:
                failures.append(f"button:{button}:{type(exc).__name__}")
            else:
                self._pressed_buttons.discard(button)
        self._last_release_failures = tuple(failures)
        if not failures:
            # Everything is released, so a rebind-block no longer applies.
            self._input_blocked = False
        return self._last_release_failures
