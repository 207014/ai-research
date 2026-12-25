"""Current Brain3 4096 clean-pretraining monitor.

This UI intentionally supports only experiments/pretraining/training.jsonl and
run="clean_pretraining". Historical training modes are not compatible here.
It reads telemetry only: no torch import, no checkpoint load, no GPU context.
"""
from __future__ import annotations

import argparse
from array import array
from bisect import bisect_left, bisect_right
import ctypes
import datetime
import json
import math
import os
import time
import pickle
import re
import subprocess
import sys
import tkinter as tk
import tkinter.font as tkfont
from collections import defaultdict, deque
from pathlib import Path
from tkinter import ttk

import psutil

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "experiments/pretraining/training.jsonl"
RUN_ID = "clean_pretraining"
CLEAN_RULER_HISTORY = ROOT / "eval/chinese_clean/history.jsonl"
CLEAN_RULER_BOUNDARY = ROOT / "eval/chinese_clean/pending_boundary.json"

if str(ROOT) not in sys.path:  # this file is also launched as a script, not as tools.*
    sys.path.insert(0, str(ROOT))

from tools.clean_ruler_history import read_history, read_pending  # noqa: E402

BG = "#0d1420"
PANEL = "#172334"
GRID = "#2b3b50"
TEXT = "#edf4ff"
MUTED = "#94a7c0"
GREEN = "#66d9a2"
CYAN = "#75caff"
AMBER = "#f5c56c"
PINK = "#f29cc1"
PURPLE = "#c2a4ff"

BASE_CLIENT_WIDTH = 1920
BASE_CLIENT_HEIGHT = 1000
CHART_DETAIL_STEPS = 1024
RECENT_STEP_ROWS = 4096
HISTORY_CACHE_SCHEMA = "brain3-dashboard-history/v2"
# A PPL above this is a saturated diagnostic (ppl_from_ce clamps at
# log(sys.float_info.max)), not a measurement.  Plotting the real 1.79e308
# birth reading would stretch one axis over 300 decades and hide every other
# curve.  Records are never dropped: the point is pinned to the axis ceiling
# and the legend keeps its true value.
CEILING_LOG = 6.0  # log10(1e6)


class Trace:
    """Compact complete history with incrementally maintained extrema levels.

    Raw telemetry remains on disk. Charts retain every numeric observation,
    and their index returns screen-sized envelopes without scanning history.
    """
    def __init__(self):
        self.values = array('d')
        self.levels = []

    def __len__(self):
        return len(self.values) // 2

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        if key < 0:
            key += len(self)
        if key < 0 or key >= len(self):
            raise IndexError(key)
        return self.values[key * 2], self.values[key * 2 + 1]

    def append(self, point):
        self.values.extend(point)
        if len(self) % 16:
            return
        indices = range(len(self) - 16, len(self))
        pair = (min(indices, key=lambda i: self.values[2*i+1]),
                max(indices, key=lambda i: self.values[2*i+1]))
        level = 0
        while True:
            if len(self.levels) <= level:
                self.levels.append(array('Q'))
            bins = self.levels[level]
            bins.extend(pair)
            if len(bins) % 4:
                break
            candidates = bins[-4:]
            pair = (min(candidates, key=lambda i: self.values[2*i+1]),
                    max(candidates, key=lambda i: self.values[2*i+1]))
            level += 1

    def __delitem__(self, key):
        if not isinstance(key, slice) or key.stop is not None or key.step is not None:
            raise TypeError('only history suffix truncation is supported')
        start = key.start or 0
        if start >= len(self):
            return
        retained = self.values[:start * 2]
        self.values = array('d')
        self.levels.clear()
        for i in range(0, len(retained), 2):
            self.append((retained[i], retained[i+1]))

    def screen_rows(self, xmin, xmax, limit):
        start = bisect_left(self, (xmin, float('-inf')))
        end = bisect_right(self, (xmax, float('inf')))
        if end - start <= limit:
            return self[start:end]
        level = max(0, math.ceil(math.log2(max(1, 2*(end-start)/limit/16))))
        level = min(level, len(self.levels)-1)
        width = 16 * (2 ** level)
        first, last = (start + width - 1) // width, end // width
        selected = {start, end - 1}
        for lo, hi in ((start, min(end, first*width)), (max(start, last*width), end)):
            if lo < hi:
                indices = range(lo, hi)
                selected.add(min(indices, key=lambda i: self.values[2*i+1]))
                selected.add(max(indices, key=lambda i: self.values[2*i+1]))
        bins = self.levels[level]
        for i in range(first, last):
            selected.update(bins[i*2:i*2+2])
        return [self[i] for i in sorted(selected)]


def enable_per_monitor_dpi_awareness():
    """Let Windows report the real monitor DPI when the window crosses screens."""
    if os.name != "nt":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass

LANGUAGE_GROUPS = (
    ("chinese_core", "中文"),
    ("english_core", "英文"),
    ("code_core", "代码"),
    ("math_core", "数学"),
)
REASONING_DEPTHS = ("0", "1", "2", "3", "4", "6", "8")
DEPTH_COLORS = (CYAN, GREEN, AMBER, PINK, PURPLE, "#ffb86b", "#8ee0d4", "#d5b7ff")


def normalized_reasoning_depths(values):
    """Return the current plan's ordered validation depths, always including depth 0."""
    depths = {0}
    for value in values or ():
        try:
            depth = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if depth >= 0:
            depths.add(depth)
    return tuple(str(depth) for depth in sorted(depths)) or REASONING_DEPTHS


def historical_reasoning_depths(current_depths, validations):
    """Keep current plan depths plus every depth actually measured in history."""
    depths = {0}
    for value in current_depths or ():
        try:
            depth = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if depth >= 0:
            depths.add(depth)
    for row in validations or ():
        for value in row.get("reasoning_depths") or ():
            try:
                depth = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if depth >= 0:
                depths.add(depth)
    return tuple(str(depth) for depth in sorted(depths))


def remote_gpu_utilization(snapshot):
    """Extract the highest GPU utilization percentage from bridge status rows."""
    values = []
    for row in (snapshot or {}).get("gpu") or ():
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%\s*$", str(row))
        if match:
            values.append(float(match.group(1)))
    return max(values) if values else None


def load_history_cache(cache_path, log_path):
    """Load a cache only when it still belongs to the current append-only log."""
    cache_path, log_path = Path(cache_path), Path(log_path)
    try:
        with cache_path.open("rb") as stream:
            cached = pickle.load(stream)
        stat = log_path.stat()
        if (cached.get("schema") != HISTORY_CACHE_SCHEMA
                or cached.get("log") != str(log_path)
                or cached.get("inode") != stat.st_ino
                or int(cached.get("offset", -1)) < 0
                or int(cached.get("offset", -1)) > stat.st_size
                or not isinstance(cached.get("projection"), dict)):
            return None
        return cached
    except (OSError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError):
        return None


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def fmt(value, digits=3, suffix=""):
    value = number(value)
    if value is None:
        return "—"
    return f"{value:,.{digits}f}{suffix}"


def pct(value):
    value = number(value)
    return "—" if value is None else f"{100.0 * value:.2f}%"


def sci(value):
    value = number(value)
    return "—" if value is None else f"{value:.2e}"


def blend(hex_a, hex_b, t):
    """Mix one ``#rrggbb`` color toward another so an older ruler stays readable
    but can never be mistaken for the current measurement."""
    def channel(color, offset):
        return int(color[offset:offset + 2], 16)
    parts = []
    for i in (1, 3, 5):
        a = channel(hex_a, i)
        b = channel(hex_b, i)
        parts.append(max(0, min(255, round(a + (b - a) * t))))
    return "#" + "".join(f"{value:02x}" for value in parts)


def stale_color(color):
    """Muted variant used for the part of a series measured before the last
    held-out change.  No record is dropped; only its weight is reduced."""
    return blend(color, PANEL, 0.58) if color else MUTED


def duration(value):
    value = number(value)
    if value is None or value < 0:
        return "—"
    seconds = int(round(value))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f"{days}天 {hours}小时 {minutes}分"
    if hours:
        return f"{hours}小时 {minutes}分"
    if minutes:
        return f"{minutes}分 {seconds}秒"
    return f"{seconds}秒"


def course_label(row):
    course = number(row.get("course_number"))
    return f"C{int(course)}" if course is not None else "?"


class CleanRuler:
    """The one frozen clean-Chinese ruler, read as a curve of course readings.

    `eval/chinese_clean` measures generalization rather than fit to the training
    distribution, and it had exactly two readings in a million updates, which is
    why nothing about its 0.0772 nat regression could be attributed.  The history
    is append-only by contract, so this reader keeps duplicate steps and keeps
    counting malformed lines instead of dropping either silently, and the panel
    is expected to be honest about how many readings exist rather than joining two
    of them into a slope.  Reloading is an mtime check: this file changes a few
    times per project, never per training step.
    """

    def __init__(self, history=None, boundary=None):
        self.history = Path(history or CLEAN_RULER_HISTORY)
        self.boundary_path = Path(boundary or CLEAN_RULER_BOUNDARY)
        self.readings = []
        self.malformed = 0
        self.boundary = {}
        self.mtime_ns = None
        self.reload(force=True)

    def reload(self, force=False):
        try:
            stamp = self.history.stat().st_mtime_ns
        except OSError:
            stamp = None
        if not force and stamp == self.mtime_ns:
            return False
        self.mtime_ns = stamp
        self.readings, self.malformed = read_history(self.history)
        self.boundary = read_pending(self.boundary_path)
        return True

    def points(self):
        """(step, ppl) in step order. A repeated step stays a separate point."""
        rows = [(number(row.get("checkpoint_step")), number(row.get("ppl")), row)
                for row in self.readings]
        rows = [row for row in rows if row[0] is not None and row[1] is not None]
        return [(int(step), ppl) for step, ppl, _ in sorted(rows, key=lambda row: row[0])]

    def caption(self, step):
        for row in self.readings:
            if number(row.get("checkpoint_step")) == step:
                return course_label(row)
        return None

    def note(self, current_step=None):
        """One honest line: how many readings, how far apart, what is still due."""
        points = self.points()
        parts = []
        if not points:
            parts.append("尚无读数 · history.jsonl 不存在或为空")
        else:
            ordered = sorted(self.readings,
                             key=lambda row: number(row.get("checkpoint_step")) or 0)
            parts.append(
                f"{len(points)} 次读数 · 最新 {course_label(ordered[-1])} step"
                f"{points[-1][0]:,} PPL {points[-1][1]:.2f}")
            if len(points) == 1:
                parts.append("一个点不是趋势，暂不连线")
            elif len(points) == 2:
                delta = math.log(points[-1][1]) - math.log(points[0][1])
                parts.append(
                    f"{course_label(ordered[0])}→{course_label(ordered[-1])} "
                    f"{points[0][1]:.2f}→{points[-1][1]:.2f}（ΔCE {delta:+.4f} nat）；"
                    "两点之间没有任何中间读数，仍不能归因到某一次训练决策")
            else:
                gap = None if current_step is None else int(current_step) - points[-1][0]
                parts.append(f"最早 step{points[0][0]:,}"
                             + (f" · 距当前 step 已 {gap:,} 次更新未测量"
                                if gap is not None and gap > 0 else ""))
        boundary = self.boundary or {}
        if boundary.get("checkpoint_step") is not None and not boundary.get("measured_at"):
            parts.append(f"课程 {course_label(boundary)} 在 step"
                         f"{int(boundary['checkpoint_step']):,} 的交接边界尚未测量："
                         f"{boundary.get('command', '')}")
        if self.malformed:
            parts.append(f"history.jsonl 有 {self.malformed} 行无法解析，已跳过")
        return "干净留出尺：" + " · ".join(parts)


class Tail:
    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.pending = b""
        self.parse_errors = 0

    def poll(self):
        if not self.path.is_file():
            return []
        size = self.path.stat().st_size
        if size < self.offset:
            self.offset = 0
            self.pending = b""
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            # Read enough history to catch up quickly after the window is
            # reopened.  Rendering remains coalesced, so this does not create
            # one redraw per telemetry line.
            chunk = stream.read(128 * 1024)
        self.offset += len(chunk)
        if not chunk:
            return []
        raw = self.pending + chunk
        parts = raw.split(b"\n")
        self.pending = parts.pop()
        rows = []
        for line in parts:
            try:
                row = json.loads(line.decode("utf-8"))
            except (UnicodeError, ValueError):
                # A remote mirror can be observed while its last line is still
                # being appended.  Keep the line out of the projection and
                # report it separately from a training-contract failure.
                self.parse_errors += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows


class Telemetry:
    """Projection of the complete current formal-training lineage."""

    def __init__(self):
        self.starts = deque()
        # Recent event payloads are bounded; complete numeric chart history is
        # retained compactly, and complete source events remain in the log.
        self.steps = deque(maxlen=RECENT_STEP_ROWS)
        self.step_count = 0
        self.validations = deque()
        self.lr_decisions = deque()
        self.checkpoints = deque()
        self.pauses = deque()
        self.failures = deque()
        self.last_by_mode = {"language": None, "reasoning": None}
        self.mode_steps = {"language": deque(maxlen=RECENT_STEP_ROWS),
                           "reasoning": deque(maxlen=RECENT_STEP_ROWS)}
        self.traces = defaultdict(Trace)
        self._trace_ema = {}
        self.last_event = None
        self.bad_rows = 0
        self.ignored_rows = 0
        # The measurement ruler itself is part of every PPL claim.  A changed
        # validation contract makes two PPL values incomparable, so every row
        # records which held-out set produced it instead of being silently
        # bridged into one curve.
        self.validation_ruler = None
        self.unbound_validations = 0

    def _append_trace(self, key, step, value, *, ema_key=None, alpha=0.08):
        value = number(value)
        if value is None:
            return
        point = (int(step), value)
        self.traces[key].append(point)
        if ema_key is not None:
            previous = self._trace_ema.get(ema_key)
            current = value if previous is None else alpha * value + (1.0 - alpha) * previous
            self._trace_ema[ema_key] = current
            self.traces[ema_key].append((int(step), current))

    def trace(self, key):
        return self.traces[key]

    def _prune_trace_history(self, step):
        for key, rows in self.traces.items():
            cut = bisect_right(rows, (int(step), float("inf")))
            del rows[cut:]
        for key, rows in self.traces.items():
            if not key.endswith("_ema"):
                continue
            self._trace_ema[key] = rows[-1][1] if rows else None

    @staticmethod
    def _step(row):
        value = number(row.get("global_step"))
        return int(value) if value is not None else -1

    @staticmethod
    def _prune_after(rows, step):
        return deque((r for r in rows if Telemetry._step(r) <= step), maxlen=rows.maxlen)

    def ingest(self, row):
        if row.get("run") != RUN_ID:
            return False
        event = row.get("event")
        if event == "start":
            initial = number(row.get("initial_step"))
            if initial is not None:
                initial = int(initial)
                self.steps = self._prune_after(self.steps, initial)
                self.validations = self._prune_after(self.validations, initial)
                self.lr_decisions = self._prune_after(self.lr_decisions, initial)
                self.checkpoints = self._prune_after(self.checkpoints, initial)
                self.pauses = self._prune_after(self.pauses, initial)
                self._prune_trace_history(initial)
                self.step_count = len(self.trace('lr'))
                for mode in self.mode_steps:
                    self.mode_steps[mode] = deque((
                        row for row in self.mode_steps[mode]
                        if self._step(row) <= initial
                    ), maxlen=RECENT_STEP_ROWS)
                for mode in self.last_by_mode:
                    candidates = [r for r in self.steps if r.get("mode") == mode]
                    self.last_by_mode[mode] = candidates[-1] if candidates else None
            self.starts.append(row)
        elif event == "step":
            mode = row.get("mode")
            if mode not in self.last_by_mode:
                self.bad_rows += 1
                return False
            current = self._step(row)
            if self.steps and current <= self._step(self.steps[-1]):
                # A mirrored log may contain an older resume branch after the
                # current branch.  It is deliberately folded out of the live
                # projection; it is not a failed training row.
                self.ignored_rows += 1
                return False
            self.steps.append(row)
            self.step_count += 1
            self.mode_steps[mode].append(row)
            self.last_by_mode[mode] = row
            step = current
            prefix = mode
            self._append_trace(f"loss_{prefix}", step, row.get("loss"),
                               ema_key=f"loss_{prefix}_ema")
            self._append_trace(f"gradient_{prefix}", step, row.get("gradient_norm"),
                               ema_key=f"gradient_{prefix}_ema")
            self._append_trace(f"loss_{prefix}_{row.get('reasoning_ticks')}", step,
                               row.get("loss") if mode == "reasoning" else None,
                               ema_key=(f"loss_{prefix}_{row.get('reasoning_ticks')}_ema"
                                       if mode == "reasoning" else None))
            self._append_trace("gradient", step, row.get("gradient_norm"),
                               ema_key="gradient_ema")
            self._append_trace("gradient_clipped", step, row.get("gradient_clipped_norm"))
            self._append_trace("lr", step, row.get("lr"))
            self._append_trace("binding_accuracy", step, row.get("binding_accuracy"),
                               ema_key="binding_accuracy_ema", alpha=0.08)
            self._append_trace("binding_margin", step, row.get("binding_margin"),
                               ema_key="binding_margin_ema", alpha=0.08)
            self._append_trace("clip", step, row.get("gradient_clip_factor"))
            self._append_trace("gate", step, row.get("growth_gate"))
            for key in ("cognitive_growth_gate", "mismatch_full_weight", "address_repair_gate"):
                self._append_trace(key, step, row.get(key))
            self._append_trace("rss", step,
                               (number(row.get("process_rss_mib")) / 1024
                                if number(row.get("process_rss_mib")) is not None else None))
            self._append_trace(f"step_time_{prefix}", step, row.get("step_seconds"))
            self._append_trace("gradient_tensors", step, row.get("gradient_tensors"))
            self._append_trace("gradient_elements", step,
                               (number(row.get("gradient_elements")) / 1e8
                                if number(row.get("gradient_elements")) is not None else None))
            if mode == "language":
                self._append_trace("language_speed", step, row.get("throughput_tokens_s"))
            elif mode == "reasoning":
                seconds = number(row.get("wall_seconds"))
                targets = number(row.get("supervised_targets"))
                self._append_trace("reasoning_speed", step,
                                   targets / seconds if seconds and targets is not None else None)
                self._append_trace(
                    "rejection_acceptance", step,
                    row.get("reasoning_rejection_acceptance_rate"),
                    ema_key="rejection_acceptance_ema", alpha=0.08)
                self._append_trace(
                    "rejection_gain", step,
                    row.get("reasoning_rejection_mean_gain_ce"),
                    ema_key="rejection_gain_ema", alpha=0.08)
            groups = row.get("gradient_groups") or {}
            for group in ("encoder", "pre", "query", "memory", "liquid", "lm_head", "cognitive_expansion", "misc"):
                self._append_trace(f"group_{prefix}_{group}", step, groups.get(group),
                                   ema_key=f"group_{prefix}_{group}_ema", alpha=0.06)
        elif event == "foundation_validation":
            # The canonical telemetry writer keeps one outer telemetry schema;
            # validation details are carried by the event fields themselves.
            # Older rows had a redundant schema_detail field. Accepting that
            # optional field keeps the one training lineage replayable while
            # making newly written validation rows visible immediately.
            blocks = number(row.get("blocks"))
            tokens = number(row.get("tokens_per_block"))
            if (row.get("schema") != "brain3-training-telemetry/v1"
                    or row.get("validation_role") != "lr_development"):
                self.bad_rows += 1
                return False
            # Validation from an older measurement contract is not corrupt; it
            # is simply not comparable with the current full-context ruler.
            # Ignore it instead of charting it or inflating telemetry errors.
            domain_count = number(row.get("domains"))
            if (domain_count is None or int(domain_count) <= 0
                    or blocks is None or int(blocks) <= 0 or int(blocks) % int(domain_count)
                    or tokens is None or int(tokens) != 4096):
                return False
            row = dict(row)
            row["_cognitive_growth_gate"] = (self.last_step or {}).get("cognitive_growth_gate")
            # validation_identity is "<val_sha256>:<blocks>:<tokens>:...".  The
            # leading digest is the held-out set; the suffix only describes how
            # many blocks were scored inside it.
            identity = str(row.get("validation_identity") or "")
            ruler = identity.split(":", 1)[0] if identity else ""
            if not ruler:
                self.unbound_validations += 1
                return False
            row["_validation_ruler"] = ruler
            self.validations.append(row)
            # The notice reports the ruler currently in force, so it must follow
            # the newest validation rather than freeze at the first one seen.
            self.validation_ruler = ruler
        elif event == "lr_decision":
            row = dict(row)
            row["_cognitive_growth_gate"] = (self.last_step or {}).get("cognitive_growth_gate")
            self.lr_decisions.append(row)
        elif event == "checkpoint":
            self.checkpoints.append(row)
        elif event == "pause":
            self.pauses.append(row)
        elif event == "failure":
            self.failures.append(row)
        else:
            return False
        self.last_event = row
        return True

    @property
    def last_step(self):
        return self.steps[-1] if self.steps else None

    @property
    def last_validation(self):
        return self.validations[-1] if self.validations else None

    @property
    def last_checkpoint(self):
        return self.checkpoints[-1] if self.checkpoints else None

    @property
    def last_pause(self):
        return self.pauses[-1] if self.pauses else None

    @property
    def last_failure(self):
        return self.failures[-1] if self.failures else None


class Chart(tk.Canvas):
    def __init__(self, parent, title, data_fn, *, log_y=False):
        super().__init__(parent, bg=PANEL, highlightthickness=0, height=165)
        self.title = title
        self.data_fn = data_fn
        self.log_y = log_y
        # Steps where the held-out set changed.  Only set on validation charts.
        # Either a value or a callable returning one.
        self.ruler_marks = ()
        # Step at which the current held-out set began.  Points before it are
        # still drawn and kept in the legend, but muted and dashed so a ruler
        # jump is never read as a real regression or recovery.
        self.ruler_boundary = None
        # What to say when there is nothing to plot.  A panel that cannot show a
        # curve has to say which instrument is empty, not draw an empty axis.
        self.empty_text = "等待真实观测"
        # Below this many points the series is drawn as markers, never as a line.
        # One reading is not a trend and two readings are a difference; joining
        # them would invent the slope between them.
        self.min_points_for_line = 2
        # Optional caption per point, e.g. the course a ruler reading belongs to.
        self.point_caption = None
        self.title_font = tkfont.Font(family="Microsoft YaHei UI", size=15, weight="bold")
        self.legend_font = tkfont.Font(family="Microsoft YaHei UI", size=12)
        self.tick_font = tkfont.Font(family="Consolas", size=11)
        self.layout_scale = 1.0
        self._render_after = None
        self._view_start = None
        self._view_end = None
        self._view_span = float(CHART_DETAIL_STEPS)
        self._follow_latest = True
        self._drag_anchor = None
        self._plot_geometry = None
        self._data_bounds = None
        self._interactive_until = 0.0
        self.bind("<Configure>", self._on_configure)
        self.bind("<MouseWheel>", self._on_mousewheel)
        self.bind("<Button-4>", lambda event: self._zoom_from_event(event, 0.8))
        self.bind("<Button-5>", lambda event: self._zoom_from_event(event, 1.25))
        self.bind("<ButtonPress-1>", self._begin_pan)
        self.bind("<B1-Motion>", self._pan)
        self.bind("<ButtonRelease-1>", self._end_pan)
        self.bind("<Button-3>", lambda _event: self.show_latest())
        self.bind("<Double-Button-1>", lambda _event: self.reset_view())
        self.bind("<KeyPress-Home>", lambda _event: self.reset_view())
        self.bind("<KeyPress-End>", lambda _event: self.show_latest())
        self.configure(takefocus=True)

    def _on_configure(self, _event):
        self.request_render(140)

    def request_render(self, delay_ms=0):
        """Coalesce redraws and never spend work on a hidden notebook page."""
        if time.monotonic() < self._interactive_until:
            delay_ms = max(int(delay_ms), 16)
        if self._render_after is None:
            self._render_after = self.after(delay_ms, self._render_if_visible)

    def _render_if_visible(self):
        self._render_after = None
        if self.winfo_ismapped():
            self.render()

    def set_scale(self, layout_scale):
        if abs(self.layout_scale - layout_scale) < 1e-6:
            return
        self.layout_scale = layout_scale
        # Negative Tk font sizes are pixels.  That gives the chart one geometry
        # system instead of mixing point sizes (DPI-dependent) with pixel layout.
        self.title_font.configure(size=-max(9, round(20 * layout_scale)))
        self.legend_font.configure(size=-max(8, round(16 * layout_scale)))
        self.tick_font.configure(size=-max(8, round(15 * layout_scale)))
        self.request_render(0)

    @property
    def follow_latest(self):
        return self._follow_latest

    def _on_mousewheel(self, event):
        delta = number(getattr(event, "delta", 0)) or 0.0
        if delta == 0:
            return "break"
        self._zoom_from_event(event, 0.8 if delta > 0 else 1.25)
        return "break"

    def _zoom_from_event(self, event, factor):
        if self._plot_geometry is None:
            return "break"
        _left, _right, visible_min, visible_max = self._plot_geometry
        xmin, xmax = self._data_bounds or (visible_min, visible_max)
        if xmax <= xmin:
            return "break"
        current_start, current_end = self._visible_bounds(xmin, xmax)
        span = max(1.0, current_end - current_start)
        full_span = max(1.0, xmax - xmin)
        new_span = max(32.0, min(full_span, span * float(factor)))
        px = min(max(float(getattr(event, "x", 0)), _left), _right)
        anchor = current_start + (px - _left) / max(1.0, _right - _left) * span
        ratio = (anchor - current_start) / span
        start = anchor - ratio * new_span
        end = start + new_span
        if start < xmin:
            start, end = xmin, xmin + new_span
        if end > xmax:
            end, start = xmax, xmax - new_span
        self._view_span = new_span
        if self._follow_latest:
            self._view_start = self._view_end = None
        else:
            self._view_start, self._view_end = start, end
        self.focus_set()
        self._request_interactive_render()
        return "break"

    def _request_interactive_render(self):
        """Coalesce rapid wheel/drag events into one newest-state repaint."""
        self._interactive_until = time.monotonic() + 0.12
        self.request_render(16)

    def _begin_pan(self, event):
        self._drag_anchor = (float(event.x), self._visible_bounds_from_geometry())
        self.focus_set()
        return "break"

    def _pan(self, event):
        if self._drag_anchor is None or self._plot_geometry is None:
            return "break"
        left, right, visible_min, visible_max = self._plot_geometry
        xmin, xmax = self._data_bounds or (visible_min, visible_max)
        start, end = self._drag_anchor[1]
        span = max(1.0, end - start)
        shift = (self._drag_anchor[0] - float(event.x)) / max(1.0, right - left) * span
        new_start = max(xmin, min(xmax - span, start + shift))
        self._view_start, self._view_end = new_start, new_start + span
        self._view_span = span
        self._follow_latest = False
        self._request_interactive_render()
        return "break"

    def _end_pan(self, _event):
        self._drag_anchor = None
        return "break"

    def reset_view(self):
        """Show the complete history; new points extend the right edge."""
        self._view_start = self._view_end = self._view_span = None
        self._follow_latest = False
        self.request_render(0)
        return "break"

    def show_latest(self):
        """Pin a readable recent window and follow new training steps."""
        self._view_start = self._view_end = None
        self._view_span = float(CHART_DETAIL_STEPS)
        self._follow_latest = True
        self.request_render(0)
        return "break"

    def _visible_bounds_from_geometry(self):
        if self._plot_geometry is None:
            return (0.0, 1.0)
        return self._visible_bounds(*(self._data_bounds or self._plot_geometry[2:]))

    def _visible_bounds(self, data_min, data_max):
        full_span = max(1.0, data_max - data_min)
        if self._follow_latest:
            span = min(full_span, self._view_span or float(CHART_DETAIL_STEPS))
            return max(data_min, data_max - span), data_max
        if self._view_start is None or self._view_end is None:
            return data_min, data_max
        span = min(full_span, max(1.0, self._view_end - self._view_start))
        start = max(data_min, min(data_max - span, self._view_start))
        return start, start + span

    def _visible_rows(self, rows, xmin, xmax):
        """Slice ordered trace points before drawing; never rescan old history."""
        if not rows:
            return []
        if isinstance(rows, Trace):
            return rows.screen_rows(xmin, xmax, max(300, int(self.winfo_width()*1.5)))
        try:
            start = bisect_left(rows, (xmin, float("-inf")))
            end = bisect_right(rows, (xmax, float("inf")))
            return rows[start:end]
        except TypeError:
            # Validation traces may contain a sparse None point; those are short
            # and remain safe to filter without touching long training traces.
            return [(x, y) for x, y in rows if xmin <= x <= xmax]

    def render(self):
        started = time.perf_counter()
        try:
            self._draw()
        finally:
            self.last_render_ms = (time.perf_counter() - started) * 1000

    def _draw(self):
        self.delete("all")
        width = max(220, self.winfo_width())
        height = max(105, self.winfo_height())
        s = self.layout_scale
        self.create_text(14 * s, 10 * s, anchor="nw", text=self.title, fill=TEXT,
                         font=self.title_font)
        series = self.data_fn()
        edges = [(rows[0][0], rows[-1][0]) for _, _, rows in series if rows]
        if not edges:
            self.create_text(width / 2, height / 2, text=self.empty_text,
                             fill=MUTED, font=self.legend_font)
            return
        data_xmin = min(pair[0] for pair in edges)
        data_xmax = max(pair[1] for pair in edges)
        self._data_bounds = (data_xmin, data_xmax)
        xmin, xmax = self._visible_bounds(data_xmin, data_xmax)
        transformed = []
        visible_series = []
        clipped_points = 0
        for name, color, rows in series:
            clipped = self._visible_rows(rows, xmin, xmax)
            visible_series.append((name, color, clipped))
            for x, y in clipped:
                y = number(y)
                if y is None or (self.log_y and y <= 0):
                    continue
                if self.log_y:
                    y = math.log10(y)
                    if y > CEILING_LOG:
                        y = CEILING_LOG
                        clipped_points += 1
                transformed.append((x, y))
        if not transformed:
            return
        ys = [y for _, y in transformed]
        if xmin == xmax:
            xmin -= 1
            xmax += 1
        ymin, ymax = min(ys), max(ys)
        if ymin == ymax:
            # A single reading has no range to scale to.  On a log axis, padding
            # by 5% of the value stretches one point over half a decade, so pad
            # in the axis's own units instead.
            pad = 0.05 if self.log_y else max(abs(ymin) * 0.05, 0.05)
            ymin -= pad
            ymax += pad
        else:
            pad = (ymax - ymin) * 0.08
            ymin -= pad
            ymax += pad
        # Use the actual rendered font metrics instead of fixed pixel guesses.
        # This keeps title, multi-row legend and plot area disjoint under
        # Windows DPI scaling and when font sizes change.
        title_h = self.title_font.metrics("linespace")
        legend_h = self.legend_font.metrics("linespace")
        tick_h = self.tick_font.metrics("linespace")
        legend_labels = []
        for name, _color, rows in visible_series:
            latest = next((number(y) for _x, y in reversed(rows) if number(y) is not None), None)
            legend_labels.append(name if latest is None else f"{name} {latest:.4g}")
        widest_legend = max((self.legend_font.measure("● " + text) for text in legend_labels), default=120)
        legend_cell_w = max(145 * s, widest_legend + 24 * s)
        legend_cols = min(max(1, int((width - 28 * s) // legend_cell_w)), max(1, len(series)))
        legend_rows = math.ceil(len(series) / legend_cols)
        legend_top = 10 * s + title_h + 7 * s
        legend_step = legend_h + 6 * s
        top = legend_top + legend_rows * legend_step + 7 * s
        left, right = 72 * s, width - 18 * s
        bottom = height - tick_h - 16 * s
        self._plot_geometry = (left, right, xmin, xmax)
        if bottom - top < 28 * s:
            self.create_text(width / 2, max(top, height / 2), anchor="center",
                             text="图表高度不足，请保持窗口最大化",
                             fill=AMBER, font=self.legend_font)
            return
        for i in range(5):
            frac = i / 4
            y = top + (bottom - top) * frac
            self.create_line(left, y, right, y, fill=GRID)
            tick_value = ymax - (ymax - ymin) * frac
            shown = (10 ** min(tick_value, CEILING_LOG) if self.log_y else tick_value)
            # Three significant digits, not two: a PPL axis labelled "6.6e+02"
            # five times over says less than "661", and the clean-ruler panel
            # lives inside a 941..1017 range where two ticks can otherwise
            # print the same number.
            tick_text = f"{shown:.3g}" if abs(shown) < 10000 else f"{shown:.2e}"
            self.create_text(left - 7 * s, y, anchor="e", text=tick_text, fill=MUTED,
                             font=self.tick_font)
        colors = (CYAN, GREEN, AMBER, PINK, PURPLE, "#ffb86b", "#8ee0d4")
        boundary = self.ruler_boundary
        if callable(boundary):
            boundary = boundary()
        for idx, (name, color, rows) in enumerate(visible_series):
            color = color or colors[idx % len(colors)]
            rows = self._screen_points(rows, max(300, int(width * 1.5)))
            coords = []
            stale = []
            captions = []
            latest = None
            for x, raw_y in rows:
                raw_y = number(raw_y)
                if raw_y is None or (self.log_y and raw_y <= 0):
                    continue
                y = math.log10(raw_y) if self.log_y else raw_y
                y = min(y, CEILING_LOG if self.log_y else 10.0 ** CEILING_LOG)
                px = left + (x - xmin) / (xmax - xmin) * (right - left)
                py = bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
                if boundary is not None and x < boundary:
                    # Kept on the same axes and in the same legend; only its
                    # weight is reduced so it cannot be read as current.  No
                    # line is drawn across the break itself.
                    stale.extend((px, py))
                    continue
                coords.extend((px, py))
                latest = raw_y
                caption = self.point_caption(x) if self.point_caption else None
                if caption:
                    captions.append((px, py, caption))
            if len(stale) >= 4:
                self.create_line(*stale, fill=stale_color(color), width=1, dash=(3, 3))
            elif len(stale) == 2:
                self.create_oval(stale[0]-s, stale[1]-s, stale[0]+s, stale[1]+s,
                                 fill=stale_color(color), outline=stale_color(color))
            if len(coords) >= 4 and len(rows) >= self.min_points_for_line:
                self.create_line(*coords, fill=color, width=2)
            else:
                radius = (2 if len(rows) <= 1 else 3) * s
                for index in range(0, len(coords), 2):
                    px, py = coords[index], coords[index + 1]
                    self.create_oval(px - radius, py - radius, px + radius, py + radius,
                                     fill=color, outline=color)
            if captions:
                # Every reading carries a caption, but a crowded axis must not
                # turn into a wall of overlapping text.
                stride = max(1, math.ceil(len(captions) / 48))
                for px, py, text in captions[::stride]:
                    self.create_text(px, py - 8 * s, text=text, fill=MUTED,
                                     font=self.tick_font)
            label = name if latest is None else f"{name} {latest:.4g}"
            legend_col = idx % legend_cols
            legend_row = idx // legend_cols
            self.create_text(14 * s + legend_col * ((width - 28 * s) / legend_cols),
                             legend_top + legend_row * legend_step,
                             anchor="nw", text="● " + label, fill=color,
                             font=self.legend_font)
        # A PPL curve is only one reading per held-out set.  Mark every ruler
        # change so a scale jump can never be read as a regression or a
        # recovery: the two sides of a marked line are not comparable.
        marks = self.ruler_marks() if callable(self.ruler_marks) else self.ruler_marks
        for mark in marks:
            if not (xmin <= mark <= xmax) or xmax <= xmin:
                continue
            px = left + (mark - xmin) / (xmax - xmin) * (right - left)
            self.create_line(px, top, px, bottom, fill=AMBER, dash=(4, 3))
            self.create_text(px + 3 * s, top + 2 * s, anchor="nw", text="评测集更换",
                             fill=AMBER, font=self.tick_font)
        if clipped_points:
            self.create_text(14 * s, top - 3 * s, anchor="sw",
                             text="虚线=旧评测集 · %d 个饱和 PPL 已贴顶显示(数值见图例)" % clipped_points,
                             fill=MUTED, font=self.tick_font)
        self.create_text(left, bottom + 12 * s, anchor="w", text=f"{int(xmin):,}",
                         fill=MUTED, font=self.tick_font)
        self.create_text(right, bottom + 12 * s, anchor="e", text=f"{int(xmax):,}",
                         fill=MUTED, font=self.tick_font)
        self.create_text((left + right) / 2, bottom + 12 * s, anchor="center",
                         text="滚轮缩放 · 拖动查看 · 右键最新 · 双击全程",
                         fill=MUTED, font=self.tick_font)

    @staticmethod
    def _screen_points(rows, limit):
        """Compress only for drawing while preserving full stored history.

        Each bucket contributes its local minimum and maximum in x order, so
        long-run spikes and dips remain visible instead of being hidden by a
        simple stride sampler.
        """
        clean = [(x, number(y)) for x, y in rows if number(y) is not None]
        if len(clean) <= limit:
            return clean
        buckets = max(1, limit // 2)
        width = math.ceil(len(clean) / buckets)
        out = []
        for start in range(0, len(clean), width):
            chunk = clean[start:start + width]
            if not chunk:
                continue
            lo = min(range(len(chunk)), key=lambda i: chunk[i][1])
            hi = max(range(len(chunk)), key=lambda i: chunk[i][1])
            for i in sorted({lo, hi}):
                out.append(chunk[i])
        return out


class Dashboard:
    def __init__(self, log_path: Path, state_path: Path | None):
        self.log_path = log_path
        self.state_path = state_path
        self.tail = Tail(log_path)
        self.data = Telemetry()
        self.last_process_scan = 0.0
        self.training_pid = None
        self.remote_snapshot = None
        self._pending_rows = deque()
        self._history_result = None
        self._history_error = None
        self._history_tail = None
        self._history_restored = False
        self._last_state_write = 0.0
        self._last_detail_signature = None
        self._ui_delays = deque(maxlen=200)
        self._heartbeat_due = time.monotonic() + .05
        self.closed = False

        enable_per_monitor_dpi_awareness()
        self.root = tk.Tk()
        self.root.title("小梦 Brain3 · 4096 清洁预训练监控")
        self.root.geometry("1500x900+20+35")
        self.root.minsize(900, 600)
        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(self.root)
        self.style = style
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Moon.TNotebook", background=BG, borderwidth=0)
        style.configure("Moon.TNotebook.Tab", background=PANEL, foreground=MUTED,
                        padding=(22, 10), font=("Microsoft YaHei UI", 14, "bold"))
        style.map("Moon.TNotebook.Tab", background=[("selected", "#34536d")],
                  foreground=[("selected", TEXT)])
        style.configure("Moon.Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=36, font=("Consolas", 12))
        style.configure("Moon.Treeview.Heading", background="#293749", foreground=TEXT,
                        font=("Microsoft YaHei UI", 12, "bold"))

        self.status = tk.StringVar(value="正在读取 4096 clean pretraining 日志…")
        self.summary = tk.StringVar(value="")
        self.context = tk.StringVar(value="")
        self.memory_readiness_text = tk.StringVar(value="Memory Readiness：等待当前课程遥测…")
        self.cards = {}
        self.card_boxes = []
        self.card_columns = None
        self.dev_labels = {}
        self.checkpoint_text = tk.StringVar(value="等待 checkpoint")
        self.pause_text = tk.StringVar(value="")
        self.calibration_text = tk.StringVar(value="学习率校准记录读取中…")
        self.depth_summary = tk.StringVar(value="等待多拍难度曲线…")
        self.ruler_text = tk.StringVar(value="评测集：等待首次验证")
        self.clean_ruler_text = tk.StringVar(value="干净留出尺：读取读数中…")
        self.calibration_mtime_ns = None
        self._font_bases = {}
        self._wrap_bases = {}
        self._padding_bases = {}
        self._resize_after = None
        self._last_scale_signature = None
        self._data_dirty = True
        self.course = self._load_course_contract()
        self.birth_development = self._load_birth_development()
        self.clean_ruler = CleanRuler()
        self._contract_signature = None

        self._start_history_load()

        self._build()
        self._capture_widget_metrics(self.root)
        self.root.bind("<Configure>", self._on_root_configure, add="+")
        self.tabs.bind("<<NotebookTabChanged>>", self._on_tab_changed, add="+")
        self.root.after(120, self._apply_responsive_scale)
        self.root.after(50, self._poll)
        self.root.after(400, self._refresh)
        self.root.after(50, self._heartbeat)

    def _heartbeat(self):
        if self.closed:
            return
        self._ui_delays.append(max(0., time.monotonic()-self._heartbeat_due)*1000)
        self._heartbeat_due = time.monotonic() + .05
        self.root.after(50, self._heartbeat)

    def _start_history_load(self):
        """Restore cached history immediately, then refresh that cache incrementally."""
        if not self.log_path.exists() or self.log_path.stat().st_size < 4*1024*1024:
            return
        parent = self.state_path.parent if self.state_path else self.log_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        self._history_cache = parent/'dashboard_history.cache'
        cached = load_history_cache(self._history_cache, self.log_path)
        if cached is not None:
            self._restore_history_projection(cached)
        else:
            # No valid cache: show a useful live preview while the first full
            # history projection is built in a separate low-priority process.
            with self.log_path.open('rb') as stream:
                stream.seek(max(0, self.log_path.stat().st_size-16*1024*1024))
                stream.readline()
                self.tail.offset = stream.tell()
        self._history_started_ns = time.time_ns()
        self._history_tail = True
        executable = Path(sys.executable)
        if os.name == 'nt' and executable.with_name('pythonw.exe').exists():
            executable = executable.with_name('pythonw.exe')
        arguments = [str(executable), '-B', str(Path(__file__).resolve()),
                     '--log', str(self.log_path), '--build-history', str(self._history_cache)]
        if cached is not None:
            arguments.extend(['--base-cache', str(self._history_cache)])
        options = {'creationflags': subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == 'nt' else {}
        self._history_process = subprocess.Popen(arguments, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options)

    def _restore_history_projection(self, cached):
        data = Telemetry()
        for key, value in cached['projection'].items():
            if key != 'traces':
                setattr(data, key, value)
        for key, (values, levels) in cached['projection'].get('traces', {}).items():
            trace = data.traces[key]
            trace.values, trace.levels = values, levels
        self.data = data
        self.tail = Tail(self.log_path)
        self.tail.offset = int(cached['offset'])
        self.tail.pending = cached.get('pending', b'')
        self.tail.parse_errors = int(cached.get('parse_errors', 0) or 0)
        self._pending_rows.clear()
        self._data_dirty = True
        self._history_restored = True

    def _adopt_history(self):
        process = getattr(self, '_history_process', None)
        if process is None or process.poll() is None:
            return
        self._history_process = None
        self._history_tail = None
        if process.returncode:
            self._history_error = f'历史读取退出码 {process.returncode}'
            return
        try:
            if self._history_cache.stat().st_mtime_ns < self._history_started_ns:
                raise ValueError('stale history projection')
            cached = load_history_cache(self._history_cache, self.log_path)
            if cached is None:
                raise ValueError('history source changed')
            self._restore_history_projection(cached)
        except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            self._history_error = str(exc)

    def _capture_widget_metrics(self, widget):
        """Remember design-time typography once; scaling always derives from it."""
        try:
            if "font" in widget.keys():
                font = tkfont.Font(font=widget.cget("font"))
                self._font_bases[widget] = {
                    "family": font.actual("family"),
                    # Store the 96-DPI pixel equivalent.  Runtime fonts use
                    # negative (pixel) sizes so monitor DPI never changes the
                    # layout math behind our back.
                    "pixels": max(1, round((abs(int(font.actual("size"))) or 10) * 96 / 72)),
                    "weight": font.actual("weight"),
                    "slant": font.actual("slant"),
                    "underline": font.actual("underline"),
                    "overstrike": font.actual("overstrike"),
                }
            if "wraplength" in widget.keys():
                wrap = int(float(widget.cget("wraplength") or 0))
                if wrap > 0:
                    self._wrap_bases[widget] = wrap
        except (tk.TclError, ValueError, TypeError):
            pass
        manager = widget.winfo_manager()
        if manager in ("pack", "grid"):
            try:
                info = widget.pack_info() if manager == "pack" else widget.grid_info()
                pads = {}
                for key in ("padx", "pady"):
                    raw = info.get(key)
                    if raw not in (None, "", 0, "0"):
                        parts = self.root.tk.splitlist(raw)
                        vals = tuple(float(x) for x in parts)
                        if vals:
                            pads[key] = vals
                if pads:
                    self._padding_bases[widget] = (manager, pads)
            except (tk.TclError, ValueError, TypeError):
                pass
        for child in widget.winfo_children():
            self._capture_widget_metrics(child)

    def _on_root_configure(self, event):
        if event.widget is not self.root:
            return
        if self._resize_after is not None:
            try:
                self.root.after_cancel(self._resize_after)
            except tk.TclError:
                pass
        # Windows emits a burst of size/DPI messages while a window crosses
        # monitors.  Geometry is only meaningful after that burst settles.
        self._resize_after = self.root.after(220, self._apply_responsive_scale)

    def _on_tab_changed(self, _event):
        self._data_dirty = True
        self.root.after_idle(self._render_visible_charts)

    def _render_visible_charts(self):
        visible_index = 0
        for chart in getattr(self, "charts", ()):
            if chart.winfo_ismapped():
                chart.request_render(visible_index * 20)
                visible_index += 1

    def _apply_responsive_scale(self):
        if self.closed:
            return
        self._resize_after = None
        width = max(1, self.root.winfo_width())
        height = max(1, self.root.winfo_height())

        # One coordinate system only: actual client pixels.  Per-monitor DPI
        # awareness makes Windows give us the correct client rectangle; pixel
        # fonts then preserve proportions without a second DPI correction.
        layout_scale = min(width / BASE_CLIENT_WIDTH, height / BASE_CLIENT_HEIGHT)
        layout_scale = min(1.45, max(0.48, layout_scale))
        signature = (round(layout_scale, 3), width, height)
        if signature == self._last_scale_signature:
            return
        self._last_scale_signature = signature

        # The dashboard is wide but height-constrained on 1080p displays.
        # Reflow status cards by available width instead of permanently spending
        # four vertical rows on a 5-column layout.
        if width >= 1720:
            card_columns = 10
        elif width >= 1380:
            card_columns = 8
        elif width >= 1100:
            card_columns = 6
        else:
            card_columns = 5
        self._reflow_cards(card_columns)

        for widget, base in self._font_bases.items():
            try:
                widget.configure(font=(
                    base["family"], -max(8, round(base["pixels"] * layout_scale)),
                    base["weight"], base["slant"],
                ))
            except tk.TclError:
                continue

        for widget, base_wrap in self._wrap_bases.items():
            try:
                widget.configure(wraplength=max(100, round(base_wrap * layout_scale)))
            except tk.TclError:
                continue

        for widget, (manager, pads) in self._padding_bases.items():
            try:
                scaled = {}
                for key, vals in pads.items():
                    out = tuple(max(0, round(v * layout_scale)) for v in vals)
                    scaled[key] = out[0] if len(out) == 1 else out
                if manager == "pack":
                    widget.pack_configure(**scaled)
                else:
                    widget.grid_configure(**scaled)
            except tk.TclError:
                continue

        card_wrap = max(90, int((width - 70) / max(1, self.card_columns or 5)) - 28)
        for widget in self.cards.values():
            try:
                widget.configure(wraplength=card_wrap)
            except tk.TclError:
                pass

        self.style.configure(
            "Moon.TNotebook.Tab",
            padding=(max(8, round(22 * layout_scale)), max(4, round(10 * layout_scale))),
            font=("Microsoft YaHei UI", -max(9, round(19 * layout_scale)), "bold"),
        )
        self.style.configure(
            "Moon.Treeview",
            rowheight=max(22, round(36 * layout_scale)),
            font=("Consolas", -max(9, round(16 * layout_scale))),
        )
        self.style.configure(
            "Moon.Treeview.Heading",
            font=("Microsoft YaHei UI", -max(9, round(16 * layout_scale)), "bold"),
        )
        for chart in getattr(self, "charts", ()):
            chart.set_scale(layout_scale)

    def _reflow_cards(self, columns):
        if columns == self.card_columns:
            return
        self.card_columns = columns
        if not self.card_boxes:
            return
        parent = self.card_boxes[0].master
        for col in range(10):
            parent.grid_columnconfigure(col, weight=1 if col < columns else 0,
                                        uniform="cards" if col < columns else "")
        for i, box in enumerate(self.card_boxes):
            box.grid_configure(row=i // columns, column=i % columns)

    def _build(self):
        outer = tk.Frame(self.root, bg=BG)
        outer.pack(fill="both", expand=True, padx=12, pady=8)
        head = tk.Frame(outer, bg=BG)
        head.pack(fill="x")
        tk.Label(head, text="小梦 / Brain3 4096", bg=BG, fg=TEXT,
                 font=("Microsoft YaHei UI", 22, "bold")).pack(side="left")
        self.status_label = tk.Label(head, textvariable=self.status, bg=BG, fg=AMBER,
                                     font=("Microsoft YaHei UI", 14, "bold"))
        self.status_label.pack(side="right", pady=7)
        tk.Label(outer, textvariable=self.summary, bg=BG, fg=MUTED, anchor="w",
                 font=("Microsoft YaHei UI", 12)).pack(fill="x", pady=(0, 5))
        tk.Label(outer, textvariable=self.context, bg=BG, fg=CYAN, anchor="w",
                 font=("Microsoft YaHei UI", 11)).pack(fill="x", pady=(0, 3))
        tk.Label(outer, textvariable=self.memory_readiness_text, bg=BG, fg=AMBER, anchor="w",
                 font=("Microsoft YaHei UI", 11, "bold")).pack(fill="x", pady=(0, 7))

        cards = tk.Frame(outer, bg=BG)
        cards.pack(fill="x", pady=(0, 6))
        # 顶栏只显示当前运行的十个关键量；历史和诊断进入对应页面，避免
        # 同一个 PPL、LR 或进度在顶栏、验证页和详情表重复出现。
        keys = (
            ("global_step", "优化步数"),
            ("course_progress", "课程预算进度"),
            ("val_step", "最近验证步"),
            ("ppl0", "语言 PPL"),
            ("ppl2", "2拍 PPL"),
            ("binding", "binding 准确率"),
            ("lr", "实际 LR"),
            ("lang_tps", "语言 Token/s"),
            ("rss", "进程内存"),
            ("eta", "本次计划剩余"),
            ("memory_ready", "Memory Readiness"),
            ("memory_steps", "记忆步数"),
            ("memory_loss", "记忆 loss"),
            ("memory_speed", "记忆速度/s"),
            ("memory_ckpt", "记忆存盘"),
        )
        for i, (key, label) in enumerate(keys):
            box = tk.Frame(cards, bg=PANEL)
            box.grid(row=i // 8, column=i % 8, sticky="nsew", padx=2, pady=2)
            tk.Label(box, text=label, bg=PANEL, fg=MUTED,
                     font=("Microsoft YaHei UI", 12), wraplength=240,
                     justify="left").pack(anchor="w", padx=10, pady=(6, 1))
            initial = "等待数据" if key in ("memory_steps", "memory_loss",
                                           "memory_speed", "memory_ckpt") else "—"
            value = tk.Label(box, text=initial, bg=PANEL, fg=TEXT,
                             font=("Consolas", 19, "bold"), wraplength=260,
                             justify="left")
            value.pack(anchor="w", padx=10, pady=(0, 7))
            self.cards[key] = value
            self.card_boxes.append(box)
        for memory_key in ("memory_steps", "memory_loss", "memory_speed", "memory_ckpt"):
            self.cards[memory_key].configure(text="等待数据")
        for col in range(10):
            cards.grid_columnconfigure(col, weight=1 if col < 8 else 0,
                                       uniform="cards" if col < 8 else "")

        self.tabs = ttk.Notebook(outer, style="Moon.TNotebook")
        self.tabs.pack(fill="both", expand=True)
        history = self._page("趋势", "训练趋势：查看 Loss、实际学习率、PPL 和梯度随优化步的变化。滚轮缩放，拖动平移，右键回到最新窗口。")
        ticks = self._page("拍数对比", "拍数对比：所有曲线使用同一 Anchor 验证，观察额外递归是否带来真实收益，还是出现过度思考。")
        gradient = self._page("梯度明细", "梯度诊断：原始梯度、参数组梯度和裁剪保留比例。这里不等同于能力评价。")
        dev = self._page("验证", "验证结果：只显示当前课程的语言能力类别 PPL；不同课程的 PPL 不直接横向比较。")
        memory_page = self._page("记忆阶段", "记忆阶段训练：每个更新步的 loss 曲线与 EMA，数据来自本地镜像 memory_steps.jsonl。")
        memory_page.grid_rowconfigure(0, weight=1)
        memory_page.grid_columnconfigure(0, weight=3)
        memory_page.grid_columnconfigure(1, weight=2)
        system = self._page("运行详情", "运行详情：吞吐、内存、结构遥测、最近步骤和持久化状态。")

        for page in (history, ticks):
            for row in range(3):
                page.grid_rowconfigure(row, weight=1)
            for col in range(2):
                page.grid_columnconfigure(col, weight=1)
        self.charts = []
        self._chart(memory_page, 0, 0, "记忆 loss · 原始 + EMA", self._memory_loss_series)
        self._chart(memory_page, 0, 1, "记忆进度 · 累计优化步", self._memory_step_series)

        self._chart(history, 0, 0, "Loss 全过程 · 原始 + EMA", self._loss_series)
        self._chart(history, 0, 1, "梯度下降全过程 · 原始 + EMA", self._gradient_series, log_y=True)
        self._chart(history, 1, 0, "学习率全过程 · 实际每步 LR", self._lr_series, log_y=True)
        self._chart(history, 1, 1, "Dense Language / 多拍 PPL 全过程", self._ppl_series,
                    log_y=True, ruler=True, full_history=True)
        self._chart(history, 2, 0, "binding 准确率 · 原始 + EMA", self._binding_series,
                    full_history=True)
        tk.Label(history, textvariable=self.calibration_text, bg=BG, fg=AMBER,
                 anchor="w", justify="left", wraplength=1420,
                 font=("Microsoft YaHei UI", 12)).grid(
                     row=3, column=0, columnspan=2, sticky="ew", padx=8, pady=(2, 4))

        self._chart(ticks, 0, 0, "同 Anchor PPL · 历史 + 当前拍数", self._anchor_ppl_series,
                    log_y=True, ruler=True, full_history=True)
        self._chart(ticks, 0, 1, "同 Anchor CE · 历史 + 当前拍数", self._ce_series,
                    ruler=True, full_history=True)
        self._chart(ticks, 1, 0, "相对 Anchor 0拍的 PPL 差值 · 越低越好",
                    self._tick_ppl_gap_series, ruler=True, full_history=True)
        self._chart(ticks, 1, 1, "递归训练 Loss · 实际分配拍数", self._tick_training_loss_series)
        tk.Label(ticks, textvariable=self.depth_summary, bg=BG, fg=AMBER,
                 anchor="w", justify="left", wraplength=1420,
                 font=("Microsoft YaHei UI", 12)).grid(
                     row=2, column=0, columnspan=2, sticky="ew", padx=8, pady=(2, 4))

        # Six gradient charts cannot be legibly stacked into three rows on a
        # 1080p monitor once the live status header is present.  Group them by
        # meaning and give the selected pair the full page height.
        gradient_tabs = ttk.Notebook(gradient, style="Moon.TNotebook")
        gradient_tabs.pack(fill="both", expand=True)
        gradient_tabs.bind("<<NotebookTabChanged>>", self._on_tab_changed, add="+")
        gradient_total = self._subpage(gradient_tabs, "总梯度")
        gradient_groups = self._subpage(gradient_tabs, "参数组")
        gradient_clipping = self._subpage(gradient_tabs, "裁剪")
        for page in (gradient_total, gradient_groups, gradient_clipping):
            page.grid_rowconfigure(0, weight=1)
            page.grid_columnconfigure(0, weight=1)
            page.grid_columnconfigure(1, weight=1)
        self._chart(gradient_total, 0, 0, "语言总梯度 · 原始 / EMA", self._language_gradient_series, log_y=True)
        self._chart(gradient_total, 0, 1, "递归总梯度 · 原始 / EMA", self._reason_gradient_series, log_y=True)
        self._chart(gradient_groups, 0, 0, "语言参数组梯度", self._language_group_grad_series, log_y=True)
        self._chart(gradient_groups, 0, 1, "递归参数组梯度", self._reason_group_grad_series, log_y=True)
        self._chart(gradient_clipping, 0, 0, "梯度裁剪保留比例 · 1.0表示未裁剪", self._clip_series)

        self._build_dev(dev)

        # System telemetry is grouped the same way: two charts at a time, while
        # the event table gets its own full-height page instead of competing for
        # the remaining pixels underneath six charts.
        system_tabs = ttk.Notebook(system, style="Moon.TNotebook")
        system_tabs.pack(fill="both", expand=True)
        system_tabs.bind("<<NotebookTabChanged>>", self._on_tab_changed, add="+")
        perf = self._subpage(system_tabs, "吞吐")
        resources = self._subpage(system_tabs, "资源与耗时")
        structure = self._subpage(system_tabs, "结构与反传")
        detail = self._subpage(system_tabs, "最近步骤")
        for page in (perf, resources, structure):
            page.grid_rowconfigure(0, weight=1)
            page.grid_columnconfigure(0, weight=1)
            page.grid_columnconfigure(1, weight=1)
        self._chart(perf, 0, 0, "语言吞吐 · Token/s", self._language_speed_series)
        self._chart(perf, 0, 1, "递归吞吐 · 监督锚点/s", self._reason_speed_series)
        self._chart(resources, 0, 0, "训练内存 RSS · GiB", self._resource_series)
        self._chart(resources, 0, 1, "单步耗时 · 语言 / 递归", self._step_time_series)
        self._chart(structure, 0, 0, "4096 Growth Gate 全过程", self._gate_series)
        self._chart(structure, 0, 1, "反传规模 · 梯度张量 / 元素数", self._gradient_count_series, log_y=True)
        self._build_detail(detail)
    def _page(self, title, description=""):
        outer = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(outer, text=title)
        if description:
            tk.Label(outer, text=description, bg=BG, fg=MUTED, anchor="w",
                     justify="left", wraplength=1500,
                     font=("Microsoft YaHei UI", 11)).pack(fill="x", padx=8, pady=(4, 2))
        content = tk.Frame(outer, bg=BG)
        content.pack(fill="both", expand=True)
        return content

    @staticmethod
    def _subpage(notebook, title):
        frame = tk.Frame(notebook, bg=BG)
        notebook.add(frame, text=title)
        return frame

    def _chart(self, parent, row, col, title, data_fn, log_y=False, ruler=False,
               full_history=False):
        chart = Chart(parent, title, data_fn, log_y=log_y)
        if ruler:
            chart.ruler_marks = self._ruler_change_steps
            chart.ruler_boundary = self._current_ruler_start_step
        if full_history:
            chart.reset_view()
        chart.grid(row=row, column=col, sticky="nsew", padx=4, pady=4)
        self.charts.append(chart)
        return chart

    def _ruler_change_steps(self):
        """Steps whose validation changed held-out set.

        PPL on either side of such a step was measured by a different ruler, so
        the step must be shown rather than bridged into one curve.
        """
        steps = []
        ruler = None
        for row in self.data.validations:
            current = row.get("_validation_ruler")
            if current is None:
                continue
            if ruler is None:
                ruler = current
            elif current != ruler:
                steps.append(self.data._step(row))
                ruler = current
        return steps

    def _current_ruler_start_step(self):
        """Step at which the currently displayed held-out set began.

        Records before it are retained everywhere — table, legend, axis — but
        drawn muted and dashed, because PPL measured on two different rulers
        must not be read as one continuous curve.
        """
        marks = self._ruler_change_steps()
        return marks[-1] if marks else None

    def _ruler_notice(self):
        ruler = self.data.validation_ruler
        if ruler is None:
            return "评测集：等待首次验证"
        short = ruler[:12]
        parts = [f"当前评测集 {short}"]
        skipped = int(self.data.unbound_validations or 0)
        if skipped:
            parts.append(f"无法识别评测集的验证已跳过 {skipped} 次")
        return " · ".join(parts)

    def _build_dev(self, page):
        page.grid_rowconfigure(1, weight=1)
        page.grid_rowconfigure(2, weight=1)
        page.grid_columnconfigure(0, weight=1)
        summary = tk.Frame(page, bg=BG)
        summary.grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        specs = [("lang_ppl", "全部语言 PPL")]
        specs.extend((key, f"{title}语言 PPL") for key, title in LANGUAGE_GROUPS)
        for i, (key, title) in enumerate(specs):
            box = tk.Frame(summary, bg=PANEL)
            box.grid(row=i // 6, column=i % 6, sticky="nsew", padx=2, pady=2)
            tk.Label(box, text=title, bg=PANEL, fg=MUTED,
                     font=("Microsoft YaHei UI", 11)).pack(padx=8, pady=(5, 0))
            label = tk.Label(box, text="—", bg=PANEL, fg=TEXT,
                             font=("Consolas", 17, "bold"))
            label.pack(padx=8, pady=(0, 5))
            self.dev_labels[key] = label
            summary.grid_columnconfigure(i % 6, weight=1)

        columns = ("group", "ppl")
        table = ttk.Treeview(page, columns=columns, show="headings", style="Moon.Treeview", height=5)
        table.heading("group", text="语言类别")
        table.heading("ppl", text="PPL")
        table.column("group", width=260, anchor="w")
        table.column("ppl", width=160, anchor="center")
        charts = tk.Frame(page, bg=BG)
        charts.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
        charts.grid_rowconfigure(0, weight=1)
        charts.grid_columnconfigure(0, weight=1)
        charts.grid_columnconfigure(1, weight=1)
        self._chart(charts, 0, 0, "语言类别 PPL 历史", self._competency_ppl_series,
                    ruler=True, full_history=True)
        ruler_chart = self._chart(charts, 0, 1, "冻结中文留出尺 · PPL 曲线",
                                  self._clean_ruler_series, log_y=True)
        # Three readings, not two.  This ruler ran twice in a million updates and
        # that gap is exactly why the regression could not be attributed; a line
        # between its two points would claim a slope nobody measured.
        ruler_chart.min_points_for_line = 3
        ruler_chart.point_caption = self.clean_ruler.caption
        ruler_chart.empty_text = "干净留出尺尚无读数 · 见 eval/chinese_clean/history.jsonl"
        ruler_chart.reset_view()
        tk.Label(charts, textvariable=self.ruler_text, bg=BG, fg=AMBER, anchor="w",
                 justify="left", wraplength=1420,
                 font=("Microsoft YaHei UI", 12)).grid(row=1, column=0, columnspan=2,
                                                      sticky="ew", padx=8, pady=(2, 4))
        tk.Label(charts, textvariable=self.clean_ruler_text, bg=BG, fg=AMBER, anchor="w",
                 justify="left", wraplength=1420,
                 font=("Microsoft YaHei UI", 12)).grid(row=2, column=0, columnspan=2,
                                                      sticky="ew", padx=8, pady=(0, 4))

        table.grid(row=2, column=0, sticky="nsew", padx=4, pady=4)
        self.dev_table = table

    def _build_detail(self, page):
        page.grid_rowconfigure(0, weight=1)
        page.grid_columnconfigure(0, weight=1)
        columns = ("step", "mode", "loss", "grad", "clip", "lr", "gate", "rss", "sec")
        table = ttk.Treeview(page, columns=columns, show="headings", style="Moon.Treeview", height=6)
        headers = ("步数", "类型", "Loss", "梯度", "裁剪", "LR", "Gate", "RSS MiB", "秒")
        for col, title in zip(columns, headers):
            table.heading(col, text=title)
            table.column(col, width=110, anchor="center")
        table.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.step_table = table
        bottom = tk.Frame(page, bg=PANEL)
        bottom.grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        tk.Label(bottom, textvariable=self.checkpoint_text, bg=PANEL, fg=CYAN, anchor="w",
                 justify="left", font=("Microsoft YaHei UI", 12)).pack(fill="x", padx=10, pady=(7, 2))
        tk.Label(bottom, textvariable=self.pause_text, bg=PANEL, fg=MUTED, anchor="w",
                 justify="left", font=("Microsoft YaHei UI", 12)).pack(fill="x", padx=10, pady=(2, 7))

    def _mode_rows(self, mode):
        return self.data.mode_steps[mode]

    def _load_birth_development(self):
        path = self.log_path.parent / "birth_validation.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("plan_identity") != self.course.get("plan_identity"):
                return {}
            development = data.get("development") or {}
            return development if isinstance(development, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def _load_course_contract(self):
        """Read one matching plan/corpus/receipt snapshot."""
        try:
            plan = json.loads((self.log_path.parent / "plan.json").read_text(encoding="utf-8"))
            meta = json.loads((Path(plan["corpus"]) / "tok_meta.json").read_text(encoding="utf-8"))
            if meta.get("corpus_id") != plan.get("corpus_id"):
                return {}
            receipt = json.loads((self.log_path.parent / "course_receipt.json").read_text(encoding="utf-8"))
            if receipt.get("plan_identity") != plan.get("identity"):
                return {}
            rows = int(meta["train_blocks"])
            ratio = int(plan["language_ratio"])
            epochs = int(plan["epochs"])
            if rows <= 0 or ratio <= 0 or epochs <= 0 or rows % ratio:
                return {}
            return {
                "course_number": int(plan.get("course_number", 0) or 0),
                "plan_identity": plan["identity"],
                "corpus_id": meta["corpus_id"],
                "validation_prefix": meta["val_sha256"] + ":",
                "start_step": receipt.get("inherited_global_step"),
                "execution_deadline": plan.get("execution_deadline"),
                "nominal_lr": plan.get("selected_lr"),
                "domain_curriculum": plan.get("domain_curriculum"),
                "total_updates": rows // ratio * (ratio + 1) * epochs,
                "train_blocks": rows,
                "language_ratio": ratio,
                "epochs": epochs,
                "eval_every": int(plan.get("eval_every", 0) or 0),
                "save_every": int(plan.get("save_every", 0) or 0),
                "competency_guard_ce": float(plan.get("competency_guard_ce", 0.025)),
                "course_mode": plan.get("course_mode", "foundation"),
                "reasoning_depths": normalized_reasoning_depths(
                    plan.get("validation_reasoning_depths") or plan.get("reasoning_adaptive_ticks")
                ),
                "course_start_cursor": (plan.get("last_full_exposure") or {}).get("cursor"),
                "cognitive_gate_mode": (plan.get("cognitive_gate_control") or {}).get("mode"),
            }
        except (OSError, ValueError, TypeError, KeyError):
            return {}

    def _refresh_course_contract(self):
        paths = [self.log_path.parent / name for name in
                 ("plan.json", "course_receipt.json", "birth_validation.json")]
        signature = tuple((path.stat().st_mtime_ns, path.stat().st_size)
                          if path.exists() else None for path in paths)
        if signature == self._contract_signature:
            return
        current = self._load_course_contract()
        if not current:
            return
        changed = current.get("plan_identity") != self.course.get("plan_identity")
        self.course = current
        self.birth_development = self._load_birth_development()
        self._contract_signature = signature
        # Historical validation rows are deliberately retained across course
        # changes.  Different held-out rulers are marked in the charts instead
        # of silently deleting older PPL/CE history.
        if changed:
            for chart in self.charts:
                chart.show_latest()
        self._data_dirty = True

    def _deadline_seconds(self):
        raw = self.course.get("execution_deadline")
        if not raw:
            return None
        try:
            deadline = datetime.datetime.fromisoformat(raw)
            if deadline.tzinfo is None:
                return None
            return max(0.0, deadline.timestamp() - time.time())
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _robust_mean(values):
        values = sorted(v for v in (number(x) for x in values) if v is not None and v > 0)
        if not values:
            return None
        trim = int(len(values) * 0.05) if len(values) >= 40 else 0
        core = values[trim:len(values)-trim] if trim else values
        return sum(core) / len(core)

    def _eta_seconds(self, cursor):
        total = number(self.course.get("total_updates"))
        if total is None:
            return None
        total = int(total)
        remaining = max(0, total - int(cursor))
        if remaining == 0:
            return 0.0
        deadline_seconds = self._deadline_seconds()
        if deadline_seconds is not None:
            return deadline_seconds

        recent = list(self.data.steps)[-512:]
        step_seconds = self._robust_mean(r.get("step_seconds") for r in recent)
        if step_seconds is None:
            return None
        estimate = remaining * step_seconds

        # Scheduled development validation contributes real wall-clock time.
        dev_seconds = number(self.birth_development.get("seconds")) or 0.0
        eval_every = int(self.course.get("eval_every", 0) or 0)
        if eval_every:
            future_evals = total // eval_every - int(cursor) // eval_every
            estimate += max(0, future_evals) * dev_seconds

        # Checkpoint persistence is measured directly from the actual run.
        save_every = int(self.course.get("save_every", 0) or 0)
        save_seconds = self._robust_mean(
            r.get("save_seconds") for r in list(self.data.checkpoints)[-8:]
        ) or 0.0
        if save_every:
            future_saves = total // save_every - int(cursor) // save_every
            estimate += max(0, future_saves) * save_seconds
        estimate += save_seconds  # final durable save

        estimate += dev_seconds * 2.0
        # A paused course runs a fresh baseline dev evaluation when resumed.
        if not self.training_pid:
            estimate += dev_seconds
        return estimate

    def _birth_step(self):
        current_start = number(self.course.get("start_step"))
        if current_start is not None:
            return int(current_start)
        starts = [number(r.get("initial_step")) for r in self.data.starts]
        starts = [int(v) for v in starts if v is not None]
        if starts:
            return min(starts)
        if self.data.steps:
            return self.data._step(self.data.steps[0]) - 1
        return None

    def _validation_points(self, section, key):
        points = []
        birth_step = self._birth_step()
        birth = self.birth_development.get(section) or {}
        if birth_step is not None and number(birth.get(key)) is not None:
            points.append((birth_step, birth.get(key)))
        points.extend((self.data._step(r), (r.get(section) or {}).get(key))
                      for r in self.data.validations)
        points.sort(key=lambda point: point[0])
        return points

    def _reasoning_depths(self):
        return tuple(self.course.get("reasoning_depths") or REASONING_DEPTHS)

    def _chart_reasoning_depths(self):
        return historical_reasoning_depths(self._reasoning_depths(), self.data.validations)

    def _loss_series(self):
        return [
            ("语言原始", "#355f55", self.data.trace("loss_language")),
            ("语言EMA", GREEN, self.data.trace("loss_language_ema")),
            ("递归原始", "#6c4058", self.data.trace("loss_reasoning")),
            ("递归EMA", PINK, self.data.trace("loss_reasoning_ema")),
        ]

    def _loss_ema_series(self):
        return [
            ("语言", GREEN, self.data.trace("loss_language_ema")),
            ("递归", PINK, self.data.trace("loss_reasoning_ema")),
        ]

    def _binding_series(self):
        return [("binding 准确率", CYAN, self.data.trace("binding_accuracy")),
                ("EMA", GREEN, self.data.trace("binding_accuracy_ema"))]

    def _ppl_series(self):
        out = [("Dense Language", CYAN, self._validation_points("ppl", "language"))]
        for idx, depth in enumerate(self._chart_reasoning_depths()[1:], start=1):
            out.append((f"{depth}拍", DEPTH_COLORS[idx % len(DEPTH_COLORS)], self._validation_points("ppl", depth)))
        return out

    def _anchor_ppl_series(self):
        return [
            (f"{depth}拍", DEPTH_COLORS[idx % len(DEPTH_COLORS)], self._validation_points("anchor_ppl", depth))
            for idx, depth in enumerate(self._chart_reasoning_depths())
        ]

    def _ce_series(self):
        return [
            (f"{depth}拍", DEPTH_COLORS[idx % len(DEPTH_COLORS)], self._validation_points("anchor_mean_ce", depth))
            for idx, depth in enumerate(self._chart_reasoning_depths())
        ]

    def _lr_series(self):
        return [("实际 LR", CYAN, self.data.trace("lr"))]

    def _tick_ppl_gap_series(self):
        depths = self._chart_reasoning_depths()
        rows = {depth: [] for depth in depths[1:]}
        birth_step = self._birth_step()
        birth_ppl = self.birth_development.get("anchor_ppl") or {}
        b0 = number(birth_ppl.get("0"))
        if birth_step is not None and b0 is not None:
            for depth in rows:
                value = number(birth_ppl.get(depth))
                rows[depth].append((birth_step, value - b0 if value is not None else None))
        for row in self.data.validations:
            ppl = row.get("anchor_ppl") or {}
            base = number(ppl.get("0"))
            step = self.data._step(row)
            for depth in rows:
                value = number(ppl.get(depth))
                rows[depth].append((
                    step, value - base if value is not None and base is not None else None
                ))
        return [
            (f"{depth}拍-0拍", DEPTH_COLORS[idx % len(DEPTH_COLORS)], sorted(rows[depth], key=lambda point: point[0]))
            for idx, depth in enumerate(depths[1:], start=1)
        ]

    def _tick_training_loss_series(self):
        return [
            (f"{depth}拍 EMA", DEPTH_COLORS[idx % len(DEPTH_COLORS)], self.data.trace(f"loss_reasoning_{depth}_ema"))
            for idx, depth in enumerate(self._reasoning_depths()[1:], start=1)
        ]

    def _clean_ruler_series(self):
        """Frozen held-out clean-Chinese PPL against the step it was measured at.

        Read on every draw because the history file changes a few times per
        project; an empty history yields no series at all, which is what makes
        the panel say the instrument is empty instead of drawing an axis.
        """
        self.clean_ruler.reload()
        points = self.clean_ruler.points()
        return [("干净小说 PPL", CYAN, points)] if points else []

    def _competency_ppl_series(self):
        colors = (CYAN, GREEN, AMBER, PINK, PURPLE)
        out = []
        birth_step = self._birth_step()
        birth_groups = self.birth_development.get("competency_ppl") or {}
        for idx, (key, title) in enumerate(LANGUAGE_GROUPS):
            points = []
            if birth_step is not None and number(birth_groups.get(key)) is not None:
                points.append((birth_step, birth_groups.get(key)))
            points.extend([
                (self.data._step(r), (r.get("competency_ppl") or {}).get(key))
                for r in self.data.validations])
            points.sort(key=lambda point: point[0])
            out.append((f"{title} PPL", colors[idx % len(colors)], points))
        return out

    def _gradient_series(self):
        return [
            ("原始", "#6d5b33", self.data.trace("gradient")),
            ("EMA", AMBER, self.data.trace("gradient_ema")),
            ("裁剪后", GREEN, self.data.trace("gradient_clipped")),
        ]

    def _gradient_ema_series(self):
        return [
            ("语言", GREEN, self.data.trace("gradient_language_ema")),
            ("递归", PINK, self.data.trace("gradient_reasoning_ema")),
        ]

    def _language_gradient_series(self):
        return [("原始", "#355f55", self.data.trace("gradient_language")),
                ("EMA", GREEN, self.data.trace("gradient_language_ema"))]

    def _reason_gradient_series(self):
        return [("原始", "#6c4058", self.data.trace("gradient_reasoning")),
                ("EMA", PINK, self.data.trace("gradient_reasoning_ema"))]

    def _clip_series(self):
        return [("保留比例", CYAN, self.data.trace("clip"))]

    def _gate_series(self):
        return [("旧扩维", CYAN, self.data.trace("gate")),
                ("Cognitive F", PURPLE, self.data.trace("cognitive_growth_gate")),
                ("Tau 全维", GREEN, self.data.trace("mismatch_full_weight")),
                ("寻址修复", AMBER, self.data.trace("address_repair_gate"))]

    def _language_speed_series(self):
        return [("Token/s", GREEN, self.data.trace("language_speed"))]

    def _reason_speed_series(self):
        return [("锚点/s", PINK, self.data.trace("reasoning_speed"))]

    def _group_grad_series_for(self, rows):
        names = (("encoder", "Encoder", CYAN), ("pre", "Pre", PURPLE),
                 ("query", "Query", AMBER), ("memory", "Memory", GREEN),
                 ("liquid", "Liquid", PINK), ("lm_head", "LM Head", "#ffb86b"),
                 ("cognitive_expansion", "Cognitive F", "#9be564"),
                 ("misc", "其他", "#8ee0d4"))
        out = []
        for key, title, color in names:
            mode = rows[0].get("mode") if rows else "language"
            points = self.data.trace(f"group_{mode}_{key}")
            if points:
                out.append((title, color, points))
        return out

    def _language_group_grad_series(self):
        return self._group_grad_series_for(self._mode_rows("language"))

    def _reason_group_grad_series(self):
        return self._group_grad_series_for(self._mode_rows("reasoning"))

    def _group_grad_ema_series(self):
        names = (("encoder", "Encoder", CYAN), ("pre", "Pre", PURPLE),
                 ("query", "Query", AMBER), ("memory", "Memory", GREEN),
                 ("liquid", "Liquid", PINK), ("lm_head", "LM Head", "#ffb86b"),
                 ("cognitive_expansion", "Cognitive F", "#9be564"),
                 ("misc", "其他", "#8ee0d4"))
        out = []
        for mode in ("language", "reasoning"):
            for key, title, color in names:
                points = self.data.trace(f"group_{mode}_{key}_ema")
                if points:
                    out.append((f"{mode} {title}", color, points))
        return out

    def _gradient_count_series(self):
        return [
            ("张量数", CYAN, self.data.trace("gradient_tensors")),
            ("元素数/1e8", AMBER, self.data.trace("gradient_elements")),
        ]

    def _resource_series(self):
        return [("RSS GiB", CYAN, self.data.trace("rss"))]

    def _step_time_series(self):
        return [
            ("语言", GREEN, self.data.trace("step_time_language")),
            ("递归", PINK, self.data.trace("step_time_reasoning")),
        ]

    def _current_validation(self):
        if self.data.last_validation:
            return self.data.last_validation
        if self.birth_development:
            return dict(self.birth_development, global_step=self._birth_step(), _birth=True)
        return {}

    def _scan_training_process(self):
        now = time.monotonic()
        if now - self.last_process_scan < 2.0:
            return
        self.last_process_scan = now
        self.training_pid = None
        remote_status = self.log_path.parent / "remote_status.json"
        self.remote_snapshot = None
        if remote_status.exists():
            try:
                data = json.loads(remote_status.read_text(encoding="utf-8"))
                self.remote_snapshot = data
                updated = number(data.get("updated_unix"))
                if updated is not None and 0 <= time.time()-updated <= 20:
                    if data.get("active") and data.get("training_pid"):
                        self.training_pid = int(data["training_pid"])
            except (OSError, ValueError, TypeError):
                self.remote_snapshot = {}
            # A remote monitor must never substitute an unrelated local PID.
            return
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = proc.info.get("cmdline") or []
                if "brain3.pretraining" in cmd and "train" in cmd:
                    self.training_pid = proc.info["pid"]
                    break
            except (psutil.Error, OSError):
                continue

    def _health_state(self):
        size = self.log_path.stat().st_size if self.log_path.exists() else 0
        if self.tail.offset < size or self._pending_rows:
            progress = min(100., 100.*self.tail.offset/max(1,size))
            if self._history_restored:
                return "running", f"运行正常 · 同步最新数据 {progress:.0f}%", CYAN
            return "loading", f"正在读取历史 · {progress:.0f}%", CYAN
        if self.remote_snapshot is not None:
            updated = number(self.remote_snapshot.get("updated_unix"))
            if updated is None or not 0 <= time.time()-updated <= 20:
                return "stale", "云端连接过期 · 当前训练状态未知", AMBER
        step = self.data.last_step or {}
        failure = self.data.last_failure
        if failure and self.data._step(failure) >= self.data._step(step):
            return "failure", "训练失败 · " + str(failure.get("error", "请看运行详情"))[:60], PINK
        if any(key in step and number(step[key]) is None for key in ("loss", "gradient_norm")):
            return "nonfinite", "训练数值异常 · Loss / 梯度非有限", PINK
        if self.training_pid:
            updated = number(step.get("unix"))
            age = max(0., time.time()-updated) if updated is not None else 0.
            if age > 15:
                gpu_util = remote_gpu_utilization(self.remote_snapshot)
                if gpu_util is not None and gpu_util >= 20:
                    return "running", f"运行正常 · GPU {gpu_util:.0f}% · 深拍/验证计算中", GREEN
                return "waiting", f"进程在线 · {int(age)}秒无新优化步（可能验证或保存）", CYAN
            return "running", f"运行正常 · PID {self.training_pid}", GREEN
        pause = self.data.last_pause or {}
        if pause and self.data._step(pause) >= self.data._step(step):
            status = str(pause.get("status", ""))
            if 'guard' in status or status == 'resource_pause':
                return "guard_pause", f"保护暂停 · {status}", AMBER
            return "paused", "云端已连接 · 已安全暂停 · 无训练进程", MUTED
        return "stopped", "训练未运行 · 等待启动或状态更新", AMBER

    def _poll(self):
        if self.closed:
            return
        try:
            self._adopt_history()
            self._refresh_course_contract()
            if not self._pending_rows:
                self._pending_rows.extend(self.tail.poll())
            changed = False
            started = time.monotonic()
            count = 0
            while self._pending_rows and count < 100 and time.monotonic()-started < .008:
                row = self._pending_rows.popleft()
                count += 1
                changed = self.data.ingest(row) or changed
            if changed:
                self._data_dirty = True
            self._scan_training_process()
        except Exception as exc:
            self.status.set(f"监控读取异常：{type(exc).__name__}: {exc}")
        catching_up = self._pending_rows or (self.log_path.exists() and self.tail.offset < self.log_path.stat().st_size)
        self.root.after(5 if catching_up else 250, self._poll)

    def _memory_readiness(self):
        """Strict Foundation -> Memory gate. 5/5 means final confirmation, not auto-switch."""
        step = self.data.last_step or {}
        gate = number(step.get("cognitive_growth_gate"))
        gate_complete = (gate is not None and gate >= 0.999999
                         and (number(step.get("mismatch_full_weight")) if step.get("mismatch_full_weight") is not None else 1.) >= .999999
                         and (number(step.get("address_repair_gate")) if step.get("address_repair_gate") is not None else 1.) >= .999999)
        course_start = number(self.course.get("start_step"))
        def current_course(row):
            return course_start is None or self.data._step(row) > int(course_start)
        full_validations = [
            row for row in self.data.validations
            if current_course(row)
            and (number(row.get("_cognitive_growth_gate")) or 0.0) >= 0.999999
        ]
        window_ready = len(full_validations) >= 4
        recent = full_validations[-4:] if window_ready else []
        guard = float(self.course.get("competency_guard_ce", 0.025))
        domains_stable = bool(recent) and all(
            max((number(value) or 0.0)
                for value in (row.get("competency_regressions") or {}).values()) <= guard
            for row in recent
        )
        def depth_policy_ok(row):
            """Grade anytime health: the stopping policy must capture nearly all
            of the oracle best-depth reading without ever overthinking.

            Foundation text has no genuinely hard problems -- its "hard" third is
            merely higher-CE text -- so demanding that deep ticks win everywhere
            would grade the corpus, not the thinker. What must hold is that the
            policy reading stays within a small factor of the per-tertile oracle
            best depth, still beats the depth-0 baseline, and that the
            causal-rejection judge accepts the gain it is supposed to use.
            """
            curve = row.get("difficulty_depth_curve") or {}
            policy = row.get("policy") or {}
            policy_ce = number(policy.get("ce"))
            total = sum(int(item.get("count", 0) or 0) for item in curve.values())
            if not curve or policy_ce is None or total <= 0:
                return False
            oracle = 0.0
            for item in curve.values():
                ce = item.get("ce") or {}
                best = item.get("best_depth")
                if best is None or str(best) not in ce:
                    return False
                oracle += (number(ce.get(str(best))) or 0.0) * int(item.get("count", 0) or 0)
            oracle /= total
            gain = number(policy.get("gain_ce"))
            accept = number((row.get("causal_rejection") or {}).get("acceptance_rate")) or 0.0
            return bool(oracle > 0 and policy_ce <= oracle * 1.05
                        and gain is not None and gain > 0.0 and accept >= 0.25)

        depth_policy = bool(recent) and all(depth_policy_ok(row) for row in recent)
        full_lr = [
            row for row in self.data.lr_decisions
            if current_course(row)
            and (number(row.get("_cognitive_growth_gate")) or 0.0) >= 0.999999
        ]
        lr_recent = full_lr[-4:] if len(full_lr) >= 4 else []
        factors = [number(row.get("next_factor")) for row in lr_recent]
        factors = [value for value in factors if value is not None]
        lr_stable = (
            len(lr_recent) == 4 and len(factors) == 4
            and all(not row.get("rollback_required") and not row.get("probe_active") for row in lr_recent)
            and max(factors) - min(factors) <= 0.05
        )
        checks = (
            ("Gate", gate_complete),
            ("4窗", window_ready),
            ("四域", domains_stable),
            ("深度策略", depth_policy),
            ("LR", lr_stable),
        )
        passed = sum(bool(ok) for _name, ok in checks)
        gate_text = "—" if gate is None else f"{gate * 100:.1f}%"
        return {
            "passed": passed,
            "total": len(checks),
            "ready": passed == len(checks),
            "gate": gate,
            "full_gate_validation_windows": len(full_validations),
            "text": f"{passed}/{len(checks)} · Gate {gate_text}",
            "detail": " · ".join(("✓" if ok else "×") + name for name, ok in checks),
        }

    def _refresh_cards(self):
        step = self.data.last_step or {}
        readiness = self._memory_readiness()
        language = self.data.last_by_mode["language"] or {}
        reasoning = self.data.last_by_mode["reasoning"] or {}
        validation = self._current_validation()
        ppl = validation.get("ppl") or {}
        values = {
            "global_step": f"{int(step.get('global_step', 0)):,}" if step else "—",
            "lr": sci(step.get("lr")),
            "rss": (fmt(number(step.get("process_rss_mib")) / 1024, 2, " GiB")
                    if number(step.get("process_rss_mib")) is not None else "—"),
            "lang_tps": fmt(language.get("throughput_tokens_s"), 0),
            "ppl0": fmt(ppl.get("language"), 2),
            "ppl2": fmt(ppl.get("2"), 2),
            "binding": (lambda row: ("暂无 binding 步" if row is None else
                                     f"{fmt(row.get('binding_accuracy'), 3)} · 余量 {fmt(row.get('binding_margin'), 2)}"))(
                next((row for row in reversed(self.data.mode_steps["reasoning"])
                      if number(row.get("binding_accuracy")) is not None), None)),
            "val_step": ("初始基线" if validation.get("_birth") else f"{self.data._step(validation):,}") if validation else "—",
            "memory_ready": readiness["text"],
        }
        self.memory_readiness_text.set(
            "Memory Readiness：" + readiness["detail"]
            + (" · 已满足准入条件，下一步跑最终 confirmation"
               if readiness["ready"] else " · 未满足时继续 Foundation")
        )
        total = number(self.course.get("total_updates"))
        cursor_value = number(step.get("cursor"))
        if total is not None and cursor_value is not None and total > 0:
            total_i = int(total)
            cursor_i = min(total_i, max(0, int(cursor_value)))
            remaining = total_i - cursor_i
            eta_seconds = self._eta_seconds(cursor_i)
            values["course_progress"] = (
                f"{cursor_i:,}/{total_i:,}  {100.0 * cursor_i / total_i:.2f}%"
            )
            course_start_cursor = number(self.course.get("course_start_cursor"))
            if course_start_cursor is not None:
                advanced = max(0, cursor_i - int(course_start_cursor))
                values["course_progress"] += f" · C{int(self.course.get('course_number', 0))} +{advanced:,}"
            if eta_seconds is None:
                values["eta"] = "等待速度样本"
            elif remaining == 0:
                values["eta"] = "已完成"
            else:
                values["eta"] = ("定时保存 · " if self.course.get("execution_deadline") else "约 ") + duration(eta_seconds)
        for key, value in values.items():
            widget = self.cards.get(key)
            if widget is not None:
                if widget.cget("text") != value:
                    widget.configure(text=value)

        try:
            memory_path = Path(r"D:\brain3_cloud_migration\remote_monitor\memory_stage\memory_stage.json")
            memory = json.loads(memory_path.read_text(encoding="utf-8"))
        except Exception:
            memory = None
        if memory is None:
            for memory_key in ("memory_steps", "memory_loss", "memory_speed", "memory_ckpt"):
                widget = self.cards.get(memory_key)
                if widget is not None:
                    widget.configure(text="等待数据")
        if memory is not None:
            steps = int(memory.get("steps_done") or 0)
            losses = memory.get("loss_series") or []
            last_loss = losses[-1] if losses else None
            previous = getattr(self, "_memory_previous_steps", None)
            now = time.time()
            last_at = getattr(self, "_memory_previous_at", None)
            speed = "计算中"
            if previous is not None and last_at is not None and now > last_at:
                speed = f"{(steps - previous) / (now - last_at):.1f}"
            self._memory_previous_steps = steps
            self._memory_previous_at = now
            checkpoint = memory.get("checkpoint") or {}
            ckpt_gb = float(checkpoint.get("bytes") or 0) / 1024 ** 3
            updates = {
                "memory_steps": f"{steps:,} / 300,000",
                "memory_loss": "—" if last_loss is None else f"{float(last_loss):.3f}",
                "memory_speed": speed,
                "memory_ckpt": f"{ckpt_gb:.1f} GB",
            }
            for key, value in updates.items():
                widget = self.cards.get(key)
                if widget is not None and widget.cget("text") != value:
                    widget.configure(text=value)

    def _refresh_calibration(self):
        handoff = self.log_path.parent / "course_receipt.json"
        if handoff.is_file():
            try:
                data = json.loads(handoff.read_text(encoding="utf-8"))
                inherited = number(data.get("inherited_effective_lr"))
                nominal = number(self.course.get("nominal_lr"))
                course = data.get("course_number")
                self.calibration_text.set(
                    f"Foundation 课程 {course} · 继承有效 LR {sci(inherited)} · nominal {sci(nominal)} · held-out 控制继续自适应"
                )
                return
            except (OSError, ValueError, TypeError):
                pass
        path = self.log_path.parent / "calibration.json"
        if not path.is_file():
            self.calibration_text.set("学习率校准：尚无记录")
            return
        stat = path.stat()
        if self.calibration_mtime_ns == stat.st_mtime_ns:
            return
        self.calibration_mtime_ns = stat.st_mtime_ns
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            selected = number(data.get("selected_lr"))
            parts = []
            for result in data.get("results") or []:
                lr = number(result.get("peak_lr"))
                base = number(((result.get("baseline") or {}).get("ppl") or {}).get("language"))
                final = number(((result.get("final") or {}).get("ppl") or {}).get("language"))
                if lr is None:
                    continue
                mark = "✓" if selected is not None and math.isclose(lr, selected, rel_tol=1e-12, abs_tol=0.0) else ""
                if base is not None and final is not None:
                    parts.append(f"{mark} LR {lr:.2e}: PPL {base:.2f}→{final:.2f}")
                else:
                    parts.append(f"{mark} LR {lr:.2e}")
            chosen = f"最终选择 {selected:.2e}" if selected is not None else "未选择"
            self.calibration_text.set("学习率校准历史 · " + "  |  ".join(parts) + "  |  " + chosen)
        except (OSError, ValueError, TypeError):
            self.calibration_text.set("学习率校准记录存在，但当前无法解析")

    def _refresh_dev(self):
        row = self._current_validation()
        ppl = row.get("ppl") or {}
        competency = row.get("competency_ppl") or {}
        targets = row.get("competency_targets") or {}
        def category_ppl(name):
            value = number(competency.get(name))
            target = number(targets.get(name))
            if value is None:
                return "—"
            return f"{value:.2f}" if target is None else f"{value:.2f} / ≤{target:g}"
        values = {
            "lang_ppl": fmt(ppl.get("language"), 2),
        }
        for key, _title in LANGUAGE_GROUPS:
            values[key] = category_ppl(key)
        for key, value in values.items():
            if key in self.dev_labels:
                self.dev_labels[key].configure(text=value)
        curve = row.get("difficulty_depth_curve") or {}
        pieces = []
        for key, title in (("easy", "简单"), ("medium", "中等"), ("hard", "困难")):
            entry = curve.get(key) or {}
            best = entry.get("best_depth")
            if isinstance(best, int):
                pieces.append(f"{title}最佳≈{best}拍")
        rejection = row.get("causal_rejection") or {}
        accepted = number(rejection.get("acceptance_rate"))
        gain = number(rejection.get("mean_gain_ce"))
        selected = rejection.get("selected_depth_counts") or {}
        if accepted is not None:
            pieces.append(f"自举接受率={accepted * 100:.1f}%")
        if gain is not None:
            pieces.append(f"接受样本平均ΔCE={gain:.3f}")
        if selected:
            selected_text = "/".join(
                f"{depth}拍:{selected.get(depth, 0)}" for depth in self._reasoning_depths()[1:]
            )
            pieces.append("自举深度=" + selected_text)
        self.depth_summary.set(
            "同-anchor难度曲线：" + " · ".join(pieces)
            if pieces else "等待" + "/".join(self._reasoning_depths()) + "拍完整验证…"
        )
        self.dev_table.delete(*self.dev_table.get_children())
        for key, title in LANGUAGE_GROUPS:
            self.dev_table.insert(
                "", "end",
                values=(title, fmt(competency.get(key), 2)),
            )
        self.ruler_text.set(self._ruler_notice())
        self.clean_ruler.reload()
        self.clean_ruler_text.set(
            self.clean_ruler.note(self.data._step(self.data.last_step or {}) or None))

    def _refresh_detail(self):
        signature = (self.data._step(self.data.last_step or {}),
                     self.data._step(self.data.last_checkpoint or {}),
                     self.data._step(self.data.last_pause or {}))
        if signature == self._last_detail_signature:
            return
        self._last_detail_signature = signature
        self.step_table.delete(*self.step_table.get_children())
        for row in list(self.data.steps)[-24:]:
            self.step_table.insert("", "end", values=(
                f"{self.data._step(row):,}", "语言" if row.get("mode") == "language" else f"递归{row.get('reasoning_ticks')}拍",
                fmt(row.get("loss"), 4), fmt(row.get("gradient_norm"), 3), pct(row.get("gradient_clip_factor")),
                sci(row.get("lr")), pct(row.get("growth_gate")), fmt(row.get("process_rss_mib"), 0), fmt(row.get("step_seconds"), 3),
            ))
        checkpoint = self.data.last_checkpoint
        if checkpoint:
            clocks = checkpoint.get("clock_totals") or {}
            self.checkpoint_text.set(
                f"最近 checkpoint：第 {self.data._step(checkpoint):,} 步 · 保存 {fmt(checkpoint.get('save_seconds'),2,'s')} · "
                f"optimizer states {fmt(checkpoint.get('optimizer_parameter_states'),0)} · "
                f"训练/验证/持久化时钟 {fmt(clocks.get('training'),1)} / {fmt(clocks.get('validation'),1)} / {fmt(clocks.get('persistence'),1)} 秒"
            )
        pause = self.data.last_pause
        current_step = self.data.last_step
        if pause and (current_step is None or self.data._step(pause) >= self.data._step(current_step)):
            self.pause_text.set(
                f"最近边界状态：{pause.get('status','—')} · 本段优化 {pause.get('optimized_updates','—')} 次 · "
                f"finite={pause.get('finite_updates','—')} · full_optimizer_states={pause.get('full_optimizer_states','—')}"
            )
        else:
            self.pause_text.set("当前训练持续推进；历史暂停记录不代表当前状态。")

    def _memory_stage_note(self):
        try:
            path = Path(r"D:\brain3_cloud_migration\remote_monitor\memory_stage\memory_stage.json")
            if not path.is_file():
                return ""
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return ""
        steps = payload.get("steps_done") or 0
        losses = payload.get("loss_series") or []
        last_loss = losses[-1] if losses else None
        running = "运行中" if payload.get("trainer_running") else "已停止"
        return (f"记忆阶段 {steps:,}步 · loss {last_loss if last_loss is not None else '—'}"
                f" · 训练进程{running} · 磁盘剩 {payload.get('disk_free_gb','—')}GB")

    def _memory_rows(self):
        path = Path(r"D:\brain3_cloud_migration\remote_monitor\memory_stage\memory_steps.jsonl")
        rows = []
        try:
            if not path.is_file():
                return rows
            size = path.stat().st_size
            with path.open("rb") as stream:
                stream.seek(max(0, size - 3 * 1024 * 1024))
                data = stream.read()
            for line in data.decode("utf-8", "replace").splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("event") != "step" or row.get("loss") is None:
                    continue
                rows.append((int(row.get("step") or 0), float(row["loss"])))
        except Exception:
            return []
        return rows[-4000:]

    def _memory_loss_series(self):
        rows = self._memory_rows()
        ema = []
        value = None
        for x, y in rows:
            value = y if value is None else 0.98 * value + 0.02 * y
            ema.append((x, value))
        return [("原始", "#6c4058", rows), ("EMA", PINK, ema)]

    def _memory_step_series(self):
        rows = self._memory_rows()
        totals = [(x, x) for x, _y in rows]
        return [("累计步数", CYAN, totals)]

    def _refresh(self):
        if self.closed:
            return
        try:
            self._refresh_cards()
            self._refresh_dev()
            if self.step_table.winfo_ismapped():
                self._refresh_detail()
            self._refresh_calibration()
            # Hidden notebook pages must not consume redraw time.  The selected
            # page is repainted through the same coalescing path as resize/tab
            # events, so a telemetry refresh cannot collide with a monitor move.
            if self._data_dirty:
                self._data_dirty = False
                self._render_visible_charts()
            last_step = self.data.last_step
            self.health_kind, health_text, health_color = self._health_state()
            if self.status.get() != health_text:
                self.status.set(health_text)
            if self.status_label.cget("fg") != health_color:
                self.status_label.configure(fg=health_color)
            if last_step:
                val = self.data.last_validation
                val_note = (f" · 最近开发验证 {self.data._step(val):,}步" if val else
                            " · 初始验证已就绪，等待周期验证" if self.birth_development else " · 尚无开发验证")
                history = self.data.trace("lr")
                first = int(history[0][0]) if history else self.data._step(last_step)
                notices = []
                if self.data.ignored_rows:
                    notices.append(f"已折叠重复历史 {self.data.ignored_rows:,} 行")
                if self.tail.parse_errors:
                    notices.append(f"历史镜像中有 {self.tail.parse_errors} 行解析异常")
                if self.data.bad_rows:
                    notices.append(f"当前契约异常 {self.data.bad_rows} 行")
                notice = " · " + " · ".join(notices) if notices else " · 数据契约正常"
                self.summary.set(
                    f"正式训练完整历史 {first:,} → {self.data._step(last_step):,} · 已记录 {self.data.step_count:,} 个优化步"
                    f" · cursor {last_step.get('cursor','—')} · 开发验证 {len(self.data.validations)} 次"
                    f"{val_note}{notice}"
                )
                if self._history_tail is not None:
                    self.summary.set("当前实时预览 · 全程曲线后台载入中 · " + self.summary.get())
                elif self._history_error:
                    self.summary.set("历史读取异常 · " + self._history_error + " · " + self.summary.get())
                course_number = self.course.get("course_number", "—")
                deadline = self.course.get("execution_deadline")
                schedule = f" · 计划保存暂停 {deadline[:16].replace('T', ' ')}" if deadline else ""
                curriculum = self.course.get("domain_curriculum")
                allocation = "中文 / 英文 / 数学 / 代码"
                if curriculum:
                    balanced = last_step.get("curriculum_phase") == "balanced"
                    weights = curriculum["balanced_weights" if balanced else "priority_weights"]
                    allocation = ("四类均衡" if balanced else "中文优先") + " · " + "/".join(
                        f"{weights[name]*100:g}%" for name in ("chinese", "english", "math", "code"))
                    if last_step.get("training_domain"):
                        label = dict(chinese="中文", english="英文", math="数学", code="代码")[last_step["training_domain"]]
                        allocation += f" · 当前{label}批次"
                self.context.set(
                    f"Course{course_number} · CUDA · {allocation}{schedule}"
                )
            else:
                self.summary.set(f"只监控 run={RUN_ID} · 等待正式训练数据")
                self.context.set("等待第一条正式训练记录")
            self._write_state()
        except Exception as exc:
            self.status.set(f"显示异常：{type(exc).__name__}: {exc}")
        self.root.after(1000, self._refresh)

    def _write_state(self):
        if self.state_path is None:
            return
        now = time.monotonic()
        if now - self._last_state_write < 2.0:
            return
        self._last_state_write = now
        last = self.data.last_step or {}
        val = self._current_validation()
        total = number(self.course.get("total_updates"))
        cursor = number(last.get("cursor"))
        total_i = int(total) if total is not None else None
        cursor_i = int(cursor) if cursor is not None else None
        remaining = (max(0, total_i - cursor_i)
                     if total_i is not None and cursor_i is not None else None)
        eta_seconds = self._eta_seconds(cursor_i) if cursor_i is not None else None
        readiness = self._memory_readiness()
        state = {
            "schema": "brain3-clean-pretraining-dashboard/v1",
            "pid": os.getpid(), "unix": time.time(), "run": RUN_ID,
            "training_pid": self.training_pid,
            "log": str(self.log_path), "reader_offset": self.tail.offset,
            "global_step": last.get("global_step"), "cursor": last.get("cursor"),
            "total_updates": total_i, "remaining_updates": remaining,
            "course_number": self.course.get("course_number"),
            "plan_identity": self.course.get("plan_identity"),
            "execution_deadline": self.course.get("execution_deadline"),
            "training_domain": last.get("training_domain"),
            "mismatch_full_weight": last.get("mismatch_full_weight"),
            "address_repair_gate": last.get("address_repair_gate"),
            "lr_base": last.get("lr_base"),
            "lr_domain_multiplier": last.get("lr_domain_multiplier"),
            "curriculum_phase": last.get("curriculum_phase"),
            "reasoning_depths": list(self._reasoning_depths()),
            "deepest_reasoning_depth": int(self._reasoning_depths()[-1]),
            "eta_seconds": eta_seconds,
            "course_progress_text": self.cards["course_progress"].cget("text"),
            "eta_text": self.cards["eta"].cget("text"),
            "memory_readiness": readiness,
            "charts_following_latest": sum(chart.follow_latest for chart in self.charts),
            "last_validation_step": val.get("global_step"),
            "bad_rows": self.data.bad_rows, "status": self.status.get(),
            "health": getattr(self, "health_kind", "loading"),
            "history_loading": self._history_tail is not None,
            "projected_steps": self.data.step_count,
            "resident_step_rows": len(self.data.steps),
            "chart_storage_bytes": sum(len(t.values)*t.values.itemsize + sum(len(level)*level.itemsize for level in t.levels) for t in self.data.traces.values()),
            "ui_delay_p95_ms": sorted(self._ui_delays)[int(.95*(len(self._ui_delays)-1))] if self._ui_delays else None,
            "visible_chart_render_max_ms": max((getattr(chart, 'last_render_ms', 0.) for chart in self.charts if chart.winfo_ismapped()), default=0.),
            "ignored_rows": self.data.ignored_rows,
            "parse_errors": self.tail.parse_errors,
            "rendered_charts": len(self.charts), "tabs": len(self.tabs.tabs()),
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def close(self):
        self.closed = True
        process = getattr(self, '_history_process', None)
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=2)
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def build_history(log_path, output, prefix="", base_cache=None):
    """Produce only primitive runtime-cache data; never create Tk or GPU state."""
    log_path, output = Path(log_path).resolve(), Path(output).resolve()
    cached = load_history_cache(base_cache, log_path) if base_cache else None
    if cached is not None:
        data = Telemetry()
        for key, value in cached['projection'].items():
            if key != 'traces':
                setattr(data, key, value)
        for key, (values, levels) in cached['projection'].get('traces', {}).items():
            trace = data.traces[key]
            trace.values, trace.levels = values, levels
        tail = Tail(log_path)
        tail.offset = int(cached['offset'])
        tail.pending = cached.get('pending', b'')
        tail.parse_errors = int(cached.get('parse_errors', 0) or 0)
    else:
        tail, data = Tail(log_path), Telemetry()
    while True:
        for row in tail.poll():
            data.ingest(row)
        if tail.offset >= log_path.stat().st_size:
            break
    projection = {key:value for key,value in data.__dict__.items() if key != 'traces'}
    projection['traces'] = {key:(trace.values, trace.levels) for key,trace in data.traces.items()}
    result = {'schema': HISTORY_CACHE_SCHEMA,
              'log':str(log_path), 'inode':log_path.stat().st_ino,
              'offset':tail.offset, 'pending':tail.pending, 'parse_errors':tail.parse_errors,
              'projection':projection}
    temporary = output.with_suffix('.cache.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(DEFAULT_LOG))
    parser.add_argument("--state", default=str(ROOT / "experiments/pretraining/dashboard_state.json"))
    parser.add_argument("--build-history")
    parser.add_argument("--validation-prefix", default='')
    parser.add_argument("--base-cache")
    args = parser.parse_args()
    if args.build_history:
        build_history(args.log, args.build_history, args.validation_prefix, args.base_cache)
    else:
        Dashboard(Path(args.log).resolve(), Path(args.state).resolve() if args.state else None).run()
