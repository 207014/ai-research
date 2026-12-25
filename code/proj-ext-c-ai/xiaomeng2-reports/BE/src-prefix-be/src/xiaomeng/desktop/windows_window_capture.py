"""Permission-bound continuous capture of a real external Windows window.

The provider owns no learning logic. It resolves one declared window, follows
its physical client rectangle, and publishes fresh BGRA frames through DXGI.
When a window crosses outputs there is no single DXGI coordinate space, so the
provider uses a real virtual-desktop read instead of relabelling stale pixels.
Occluded pixels are not reconstructed or synthesized.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import hashlib
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

from xiaomeng.environments.screen_contracts import FramePacket, FrameSequence

from .adapter import DesktopFrame
from .dpi import enable_per_monitor_dpi_awareness


class ExternalWindowUnavailable(RuntimeError):
    pass


@dataclass
class WindowsWindowCapture:
    """Continuous visible client-area capture for one explicitly declared window."""

    _WGC_RETRY_INTERVAL_NS = 5_000_000_000
    # Window enumeration and DXGI output descriptors are topology queries,
    # not per-frame work. Refresh them often enough to follow recreation and
    # display hot-plug events without putting a Win32 call on every frame.
    _OUTPUT_REFRESH_INTERVAL_NS = 1_000_000_000

    target_title: str = ""
    target_process_id: int | None = None
    target_hwnd: int | None = None
    target_process: str = "external-window"

    def __post_init__(self) -> None:
        if os.name != "nt":
            raise ExternalWindowUnavailable("external window capture requires Windows")
        if not (self.target_title.strip() or self.target_process_id or self.target_hwnd):
            raise ValueError("target_title, target_process_id, or target_hwnd is required")
        enable_per_monitor_dpi_awareness()
        self._dxcam = None
        self._dxcam_module = None
        self._dxgi_key = None
        self._region = None
        self._frame_id = 0
        self._last_mono_ns = 0
        self._last_target: int | None = None
        self._resolved_hwnd: int | None = None
        self._dxgi_outputs: tuple[tuple[int, int, tuple[int, int, int, int]], ...] = ()
        self._dxgi_outputs_at_ns = 0
        self._wgc = None
        self._wgc_control = None
        self._wgc_frame = None
        self._wgc_frame_sequence = 0
        self._wgc_sequence = 0
        self._last_wgc_read_sequence = 0
        self._wgc_lock = threading.Lock()
        self._capture_lock = threading.RLock()
        self._wgc_retry_after_ns = 0
        self._wgc_closed = False
        self._last_capture_id: str | None = None
        self._last_capture_backend = "unknown"
        self._last_dxgi_frame_ticks: int | None = None

    def target_identity(self) -> tuple[str, str]:
        hwnd = self._resolve_hwnd()
        if hwnd is None:
            return self.target_process, f"NOT_VERIFIED:{self.target_title or self.target_hwnd}"
        return self.target_process, self._window_title(hwnd)

    @property
    def performance_metadata(self) -> dict[str, object]:
        return {
            "backend": self._last_capture_backend,
            "target_hwnd": self._resolved_hwnd,
            "wgc_retry_after_ns": self._wgc_retry_after_ns,
            "wgc_closed": self._wgc_closed,
            "dxgi_output": self._dxgi_key,
        }

    def capture(self) -> DesktopFrame:
        with self._capture_lock:
            hwnd = self._resolve_hwnd()
            if hwnd is None:
                raise ExternalWindowUnavailable("declared external window was not found")
            if self._last_target != hwnd:
                # A recreated window gets a fresh WGC binding. The DXGI stream
                # is rebuilt below from the same HWND and never widens the target.
                self._reset_wgc()
                self._wgc_retry_after_ns = 0
                self._last_target = hwnd
            bbox = self._client_bbox(hwnd)
            if bbox is None:
                # A destroyed/recreated target is detected without a title
                # query on every frame. Clear the cached handle so the next
                # capture performs one fresh, explicit window discovery.
                if self._resolved_hwnd == hwnd:
                    self._resolved_hwnd = None
                self._reset_wgc()
                self._release_dxcam()
                raise ExternalWindowUnavailable("external window has no visible client area")
            left, top, right, bottom = bbox
            width, height = right - left, bottom - top
            self._last_capture_backend = "wgc"
            pixels = self._capture_wgc(hwnd, width, height)
            provider_sequence = self._last_wgc_read_sequence if pixels is not None else 0
            if pixels is None:
                self._last_capture_backend = "dxgi"
                pixels = self._capture_dxgi(bbox, width, height)
            if pixels is None:
                self._last_capture_backend = "pillow"
                pixels = self._capture_pillow(bbox)
            if pixels.shape[:2] != (height, width):
                raise ExternalWindowUnavailable("capture dimensions do not match current client area")
            pixels = np.asarray(pixels, dtype=np.uint8)
            if not pixels.flags.c_contiguous:
                pixels = np.ascontiguousarray(pixels)
            target_id = f"hwnd:{hwnd}:client:{left},{top},{right},{bottom}"
            # WGC supplies a genuine arrival sequence. DXGI/Pillow expose only
            # the latest surface, so a content identity is the only truthful
            # way to distinguish a new image from a repeated read.
            sequence = None
            if self._last_capture_backend == "wgc" and provider_sequence > 0:
                capture_id = f"{target_id}:wgc:{provider_sequence}"
                # The WGC callback counts arrivals for this window's stream.
                # The counter survives a WGC rebind on the same HWND (only the
                # published copy is cleared), so it never restarts inside one
                # provider; a different HWND is a different stream and is named
                # as such so no comparison can silently cross streams.
                sequence = FrameSequence(
                    f"wgc-arrival:hwnd=0x{int(hwnd):x}", int(provider_sequence))
            elif self._last_capture_backend == "dxgi" and self._last_dxgi_frame_ticks is not None:
                # DXCam exposes the duplication timestamp of the actual
                # desktop present. It is a truthful identity for a new
                # surface and avoids hashing every native-resolution frame.
                capture_id = f"{target_id}:dxgi:{self._last_dxgi_frame_ticks}"
                # Present ticks are the output's own counter: the same value
                # means "the same surface was read again", a larger value means
                # a newer present. The stream key keeps another output (or a
                # rebound region) incomparable instead of pretending otherwise.
                sequence = FrameSequence(
                    f"dxgi-present-ticks:{self._dxgi_stream_key()}",
                    int(self._last_dxgi_frame_ticks))
            else:
                content_id = hashlib.blake2s(memoryview(pixels).cast("B"), digest_size=16).hexdigest()
                capture_id = f"{target_id}:{self._last_capture_backend}:{content_id}"
            mono_ns = max(time.monotonic_ns(), self._last_mono_ns + 1)
            self._last_mono_ns = mono_ns
            self._frame_id += 1
            source_id = f"{self._last_capture_backend}:hwnd:{hwnd}:{width}x{height}"
            if self._last_capture_backend == "dxgi" and self._dxgi_key is not None:
                source_id = f"dxgi:d{self._dxgi_key[0]}:o{self._dxgi_key[1]}:{width}x{height}"
            if pixels.flags.owndata and pixels.flags.writeable:
                return DesktopFrame.from_owned_pixels(
                    pixels=pixels, monotonic_ns=mono_ns, target_id=target_id,
                    capture_id=capture_id, source_id=source_id, sequence=sequence,
                )
            return DesktopFrame.from_frozen_pixels(
                pixels=pixels, monotonic_ns=mono_ns, target_id=target_id,
                capture_id=capture_id, source_id=source_id, sequence=sequence,
            )

    def capture_packet(self) -> FramePacket:
        """Return the same real stream through the continuous-organ contract."""
        frame = self.capture()
        return FramePacket.from_frozen_pixels(
            frame_id=frame.frame_id,
            mono_ns=frame.monotonic_ns,
            pixels=frame.pixels,
            source=frame.source_id,
            sequence=frame.sequence,
        )

    def _dxgi_stream_key(self) -> str:
        """The DXGI stream a present tick belongs to (device/output/region)."""
        key = self._dxgi_key
        if key is None:
            return "unbound"
        device_idx, output_idx, region = key
        return (f"dev{device_idx}:out{output_idx}:"
                f"{region[0]},{region[1]},{region[2]},{region[3]}")

    def close(self) -> None:
        self._reset_wgc()
        self._release_dxcam()

    def _capture_wgc(self, hwnd: int, width: int, height: int) -> np.ndarray | None:
        """Read the latest frame from Windows Graphics Capture for this HWND."""
        if time.monotonic_ns() < self._wgc_retry_after_ns:
            return None
        try:
            if self._wgc is None:
                from windows_capture import WindowsCapture
                self._wgc = WindowsCapture(
                    cursor_capture=False,
                    draw_border=False,
                    minimum_update_interval=8,
                    window_hwnd=int(hwnd),
                )

                @self._wgc.event
                def on_frame_arrived(frame, capture_control):
                    pixels = np.asarray(frame.frame_buffer, dtype=np.uint8)
                    if pixels.ndim == 3 and pixels.shape[:2] == (frame.height, frame.width):
                        with self._wgc_lock:
                            self._wgc_frame = np.ascontiguousarray(pixels)
                            self._wgc_sequence += 1
                            self._wgc_frame_sequence = self._wgc_sequence

                @self._wgc.event
                def on_closed():
                    with self._wgc_lock:
                        self._wgc_frame = None
                        self._wgc_closed = True
                    # Force a bounded rebind on the next read.  A closed WGC
                    # object must never remain installed while the provider
                    # silently returns empty frames forever.
                    self._wgc_retry_after_ns = time.monotonic_ns() + self._WGC_RETRY_INTERVAL_NS

                self._wgc_control = self._wgc.start_free_threaded()
            with self._wgc_lock:
                frame = None if self._wgc_frame is None else self._wgc_frame.copy()
                self._last_wgc_read_sequence = self._wgc_frame_sequence if frame is not None else 0
            if frame is None or frame.shape[:2] != (height, width):
                return None
            return frame
        except Exception:
            # A missing/incompatible WGC provider used to be retried on every
            # frame, repeatedly paying startup/COM costs before DXGI could
            # run. Back off briefly while keeping the real DXGI stream alive.
            self._reset_wgc()
            self._wgc_retry_after_ns = time.monotonic_ns() + self._WGC_RETRY_INTERVAL_NS
            return None

    def _reset_wgc(self) -> None:
        if self._wgc_control is not None:
            try:
                self._wgc_control.stop()
            except Exception:
                pass
        self._wgc_control = None
        self._wgc = None
        with self._wgc_lock:
            self._wgc_frame = None
            self._wgc_frame_sequence = 0
            self._last_wgc_read_sequence = 0
            self._wgc_closed = False

    def _resolve_hwnd(self) -> int | None:
        if self.target_hwnd and self._matches(self.target_hwnd):
            self._resolved_hwnd = int(self.target_hwnd)
            return self._resolved_hwnd
        # A title-bound target normally keeps the same HWND for many frames.
        # Validate the cached handle cheaply and only enumerate top-level
        # windows when it disappears, changes title/process, or the refresh
        # interval expires.
        if self._resolved_hwnd is not None:
            # Revalidate the cached handle cheaply.  HWND values are recycled
            # by Windows; accepting a recycled handle could bind capture and
            # input to an unrelated window after the original is destroyed.
            user32 = ctypes.windll.user32
            hwnd = int(self._resolved_hwnd)
            if not user32.IsWindow(wintypes.HWND(hwnd)) or not user32.IsWindowVisible(wintypes.HWND(hwnd)):
                self._resolved_hwnd = None
            elif self.target_process_id and not self._matches(hwnd):
                self._resolved_hwnd = None
            else:
                return hwnd
        if os.name != "nt":
            return None
        user32 = ctypes.windll.user32
        # Exact title lookup avoids walking unrelated top-level windows (and
        # synchronously querying their titles) on the first capture thread.
        # The enumeration below remains the compatibility path for substring
        # title matching and process-bound targets.
        if self.target_title and self.target_process_id is None:
            try:
                exact = int(user32.FindWindowW(None, self.target_title) or 0)
            except (AttributeError, OSError, TypeError, ValueError):
                exact = 0
            if exact and user32.IsWindowVisible(wintypes.HWND(exact)):
                self._resolved_hwnd = exact
                return exact
        found: list[int] = []
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

        @callback_type
        def callback(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd) and self._matches(int(hwnd)):
                found.append(int(hwnd))
                return False
            return True

        user32.EnumWindows(callback, 0)
        self._resolved_hwnd = found[0] if found else None
        return self._resolved_hwnd

    def _matches(self, hwnd: int) -> bool:
        user32 = ctypes.windll.user32
        if self.target_process_id:
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
            if int(pid.value) != int(self.target_process_id):
                return False
        if self.target_title:
            return self.target_title in self._window_title(hwnd)
        return True

    @staticmethod
    def _window_title(hwnd: int) -> str:
        user32 = ctypes.windll.user32
        # Use one bounded caption read. GetWindowTextLengthW can synchronously
        # stall on an unresponsive GUI thread, which would stop the capture
        # worker while it is enumerating a substring-bound target.
        buf = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(wintypes.HWND(hwnd), buf, len(buf))
        return buf.value

    @staticmethod
    def _client_bbox(hwnd: int) -> tuple[int, int, int, int] | None:
        user32 = ctypes.windll.user32
        point = wintypes.POINT(0, 0)
        rect = wintypes.RECT()
        if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
            return None
        if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(point)):
            return None
        left, top = int(point.x), int(point.y)
        right, bottom = left + int(rect.right - rect.left), top + int(rect.bottom - rect.top)
        return (left, top, right, bottom) if right > left and bottom > top else None

    def _capture_dxgi(self, bbox: tuple[int, int, int, int], width: int, height: int) -> np.ndarray | None:
        try:
            if self._dxcam_module is None:
                import dxcam
                self._dxcam_module = dxcam
            now = time.monotonic_ns()
            if now - self._dxgi_outputs_at_ns >= self._OUTPUT_REFRESH_INTERVAL_NS or not self._dxgi_outputs:
                factory = getattr(self._dxcam_module, "__factory", None)
                if factory is None:
                    factory = self._dxcam_module.DXFactory()
                outputs: list[tuple[int, int, tuple[int, int, int, int]]] = []
                for device_idx, device_outputs in enumerate(factory.outputs):
                    for output_idx, output in enumerate(device_outputs):
                        output.update_desc()
                        rect = output.desc.DesktopCoordinates
                        bounds = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                        if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                            outputs.append((device_idx, output_idx, bounds))
                self._dxgi_outputs = tuple(outputs)
                self._dxgi_outputs_at_ns = now
            selected = next(
                (
                    (device_idx, output_idx, bounds)
                    for device_idx, output_idx, bounds in self._dxgi_outputs
                    if bounds[0] <= bbox[0] and bounds[1] <= bbox[1]
                    and bounds[2] >= bbox[2] and bounds[3] >= bbox[3]
                ),
                None,
            )
            if selected is None:
                self._release_dxcam()
                return None
            device_idx, output_idx, bounds = selected
            region = (bbox[0] - bounds[0], bbox[1] - bounds[1], bbox[2] - bounds[0], bbox[3] - bounds[1])
            key = (device_idx, output_idx, region)
            if self._dxcam is None or self._dxgi_key != key:
                self._release_dxcam()
                try:
                    self._dxcam = self._dxcam_module.create(
                        device_idx=device_idx,
                        output_idx=output_idx,
                        output_color="BGRA",
                        max_buffer_len=2,
                    )
                except TypeError:
                    self._dxcam = self._dxcam_module.create(
                        device_idx=device_idx,
                        output_idx=output_idx,
                        output_color="BGRA",
                    )
                # Match the live observer cadence to avoid unnecessary
                # producer-side ring-buffer churn and copies.
                self._dxcam.start(region=region, target_fps=60)
                self._dxgi_key, self._region = key, region
            # ``get_latest_frame`` blocks until the next desktop present.  A
            # quiet desktop can therefore stall the observer for hundreds of
            # milliseconds even though a valid latest surface is available.
            # ``grab`` reads the same continuously running ring buffer without
            # blocking; frame ticks still provide truthful duplicate identity.
            try:
                frame = self._dxcam.grab(copy=True)
            except (AttributeError, TypeError):
                frame = self._dxcam.get_latest_frame(copy=True)
            if frame is None:
                self._last_dxgi_frame_ticks = None
                return None
            pixels = np.asarray(frame, dtype=np.uint8)
            if pixels.ndim != 3 or pixels.shape[:2] != (height, width):
                self._last_dxgi_frame_ticks = None
                return None
            ticks = getattr(self._dxcam, "latest_frame_ticks", None)
            try:
                self._last_dxgi_frame_ticks = None if ticks is None else int(ticks)
            except (TypeError, ValueError, OverflowError):
                self._last_dxgi_frame_ticks = None
            return pixels
        except Exception as exc:
            self._release_dxcam()
            raise ExternalWindowUnavailable(f"DXGI external window capture failed: {type(exc).__name__}") from exc

    @staticmethod
    def _capture_pillow(bbox: tuple[int, int, int, int]) -> np.ndarray:
        try:
            from PIL import ImageGrab
            rgba = np.asarray(ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGBA"), dtype=np.uint8)
            return np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]], dtype=np.uint8)
        except Exception as exc:
            raise ExternalWindowUnavailable("virtual desktop capture is unavailable") from exc

    def _release_dxcam(self) -> None:
        if self._dxcam is not None:
            try:
                self._dxcam.stop()
            except Exception:
                pass
            try:
                self._dxcam.release()
            except Exception:
                pass
        self._dxcam = None
        self._dxgi_key = None
        self._region = None
        self._last_dxgi_frame_ticks = None


__all__ = ["ExternalWindowUnavailable", "WindowsWindowCapture"]
