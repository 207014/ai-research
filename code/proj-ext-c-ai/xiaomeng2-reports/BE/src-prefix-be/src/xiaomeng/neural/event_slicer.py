"""Online BOCPD event slicer: the T1 narrative-layer change-point core.

The input signal is the precision-weighted RMS frame displacement reused
verbatim from the M-G2 precision table (one T1->T2 signal chain):

    s_t = sqrt( sum_d precision_d * (obs_t[d] - obs_{t-1}[d])^2 / D )

On that scalar runs Bayesian online changepoint detection (Adams &
MacKay): a Normal-Inverse-Gamma conjugate Gaussian model per run length,
Welford sufficient statistics, constant hazard, and the run-length
posterior read directly at r=0 as the changepoint posterior.  Pure
deterministic arithmetic -- no wall clock, no random source; every
hyperparameter is injected so the pilot can freeze them and replay stays
bit-exact."""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple

from xiaomeng.neural.precision import PrecisionTracker

SCHEMA = "event-slicer-v1"

# Frozen by the step-4 real-desktop pilot (data/m3-slicer-pilot/
# pilot-report.json): theta_cp=0.3 / hazard=0.01 / r_max=100 pass the
# stepped gates (4/4 boundaries, delay 0, zero false) and every amended
# negative-control gate (deviation 12: single-frame transients are
# informationally identical to step onsets, so transient false slices are
# bounded, persistent ones are zero).  beta0=0.1: prior broad over real
# spikes, run statistics tighten fast.
_DEFAULT_HAZARD = 0.01        # H = 1/tau, tau = 100 frames per expected segment
_DEFAULT_THETA_CP = 0.3       # changepoint posterior threshold
_DEFAULT_R_MAX = 100          # run-length truncation (posterior bins: 0..R)
_DEFAULT_W_MIN = 5            # frames in the current window before any cp fires
_DEFAULT_MU0 = 0.0            # NIG prior mean
_DEFAULT_KAPPA0 = 1.0         # NIG prior pseudo-count for the mean
_DEFAULT_ALPHA0 = 1.0         # NIG prior shape
_DEFAULT_BETA0 = 0.1          # NIG prior scale
_DEFAULT_DEGRADED_LIMIT = 3   # consecutive degraded frames before DISABLED

_ACTIVE, _DEGRADED, _DISABLED = "ACTIVE", "DEGRADED", "DISABLED"


class SlicerFrameResult(NamedTuple):
    """One fed frame's outcome (frozen; the state machine layers on top)."""
    tick: int
    signal: float | None        # s_t, or None when no update happened
    cp_posterior: float | None  # P(r_t = 0 | s_1:t), None when skipped
    changepoint: bool
    skipped: str | None         # first-frame | gap | non-finite | disabled ...
    status: str


def _welford_update(stats: tuple[int, float, float],
                    x: float) -> tuple[int, float, float]:
    n, mean, m2 = stats
    n += 1
    delta = x - mean
    mean += delta / n
    m2 += delta * (x - mean)
    return (n, mean, m2)


def _welford_merge(a: tuple[int, float, float], wa: float,
                   b: tuple[int, float, float], wb: float
                   ) -> tuple[int, float, float]:
    """Exact merge of two Welford runs, weighted by posterior mass."""
    if wa <= 0.0 and wb <= 0.0:
        return (0, 0.0, 0.0)
    if wa <= 0.0:
        return b
    if wb <= 0.0:
        return a
    n1, mean_1, s1 = a
    n2, mean_2, s2 = b
    total = wa + wb
    k1 = n1 * wa / total if n1 else wa
    k2 = n2 * wb / total if n2 else wb
    k = k1 + k2
    mean = (k1 * mean_1 + k2 * mean_2) / k
    merged_m2 = (s1 * wa / total + s2 * wb / total
                 + k1 * k2 / k * (mean_1 - mean_2) ** 2)
    return (int(round(k)), mean, merged_m2)


class EventSlicer:
    """Bayesian online changepoint detector over the precision-weighted
    frame-difference scalar (Adams & MacKay timing: the firing frame is
    the first observation of the new segment)."""

    def __init__(self, precision: PrecisionTracker, *,
                 hazard: float = _DEFAULT_HAZARD,
                 theta_cp: float = _DEFAULT_THETA_CP,
                 r_max: int = _DEFAULT_R_MAX,
                 w_min: int = _DEFAULT_W_MIN,
                 mu0: float = _DEFAULT_MU0, kappa0: float = _DEFAULT_KAPPA0,
                 alpha0: float = _DEFAULT_ALPHA0, beta0: float = _DEFAULT_BETA0,
                 degraded_limit: int = _DEFAULT_DEGRADED_LIMIT) -> None:
        if (not 0.0 < float(hazard) < 1.0
                or not 0.0 < float(theta_cp) <= 1.0):
            raise ValueError("hazard/theta_cp must be probability-like")
        if (int(r_max) < 2 or int(w_min) < 1 or int(degraded_limit) < 1
                or float(kappa0) <= 0 or float(alpha0) <= 0
                or float(beta0) <= 0):
            raise ValueError("r_max >= 2, w_min/degraded_limit >= 1, and "
                             "positive NIG hyperparameters are required")
        self._precision = precision
        self._hazard = float(hazard)
        self._theta_cp = float(theta_cp)
        self._r_max = int(r_max)
        self._w_min = int(w_min)
        self._mu0, self._kappa0 = float(mu0), float(kappa0)
        self._alpha0, self._beta0 = float(alpha0), float(beta0)
        self._degraded_limit = int(degraded_limit)
        # Run-length posterior over r = 0..r_max and per-run Welford stats.
        self._post: list[float] = [1.0] + [0.0] * self._r_max
        self._stats: list[tuple[int, float, float]] = [
            (0, 0.0, 0.0)] * (self._r_max + 1)
        self._last_values: dict[str, float] | None = None
        self._last_tick: int | None = None
        self._frames_since_cp = 0
        self._status = _ACTIVE
        self._degraded_streak = 0
        self._gaps = 0
        self._frames = 0

    def observe(self, tick: int, values: Mapping[str, float]
                ) -> SlicerFrameResult:
        """Fold one real observed frame into the posterior."""
        if self._status == _DISABLED:
            return SlicerFrameResult(int(tick), None, None, False,
                                     "disabled", _DISABLED)
        vals = {str(k): float(v) for k, v in values.items()}
        if not all(math.isfinite(v) for v in vals.values()):
            return SlicerFrameResult(int(tick), None, None, False,
                                     "non-finite", self._status)
        if self._last_values is None:
            self._last_values, self._last_tick = vals, int(tick)
            return SlicerFrameResult(int(tick), None, None, False,
                                     "first-frame", self._status)
        gap = int(tick) != self._last_tick + 1
        if gap:
            # An observation gap is recorded, never judged as a change.
            self._gaps += 1
            self._last_values, self._last_tick = vals, int(tick)
            return SlicerFrameResult(int(tick), None, None, False,
                                     "gap", self._status)
        signal = self._signal(vals, self._last_values)
        result = self._update(int(tick), signal)
        self._last_values, self._last_tick = vals, int(tick)
        return result

    def _signal(self, current: dict[str, float],
                previous: dict[str, float]) -> float:
        """Precision-weighted RMS frame displacement (diagonal Mahalanobis).

        Formula correction (registered in the spec): the original
        weighted-mean form diluted real jumps toward zero whenever many
        perfectly-predicted dimensions stayed static (their huge weights
        dragged the denominator); the RMS form keeps the same precision
        chain while static dimensions contribute zero.
        """
        known = self._precision.dimensions
        total = 0.0
        count = 0
        for dim in sorted(current):
            if dim not in previous:
                continue
            weight = (self._precision.precision(dim) if dim in known
                      else 1.0)  # cold-start neutral weight
            delta = current[dim] - previous[dim]
            total += weight * delta * delta
            count += 1
        if count == 0:
            return 0.0
        return math.sqrt(total / count)

    def _log_predictive(self, stats: tuple[int, float, float], x: float
                        ) -> float:
        """Student-t posterior predictive log density for one run."""
        n, mean, m2 = stats
        kappa = self._kappa0 + n
        mu = (self._kappa0 * self._mu0 + n * mean) / kappa
        alpha = self._alpha0 + 0.5 * n
        beta = (self._beta0 + 0.5 * m2
                + self._kappa0 * n * (mean - self._mu0) ** 2 / (2.0 * kappa))
        nu = 2.0 * alpha
        s2 = beta * (kappa + 1.0) / (alpha * kappa)
        z = (x - mu) / math.sqrt(s2)
        return (math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0)
                - 0.5 * math.log(nu * math.pi * s2)
                - 0.5 * (nu + 1.0) * math.log1p(z * z / nu))

    def _update(self, tick: int, signal: float) -> SlicerFrameResult:
        if (not all(math.isfinite(p) for p in self._post)
                or not math.isfinite(signal)):
            return self._degrade(tick, signal, "non-finite")
        log_p = [self._log_predictive(st, signal) for st in self._stats]
        shift = max(log_p)  # stabiliser; cancels in the normaliser
        p = [math.exp(lp - shift) for lp in log_p]
        cp_mass = self._hazard * p[0]  # r=0 is the prior predictive
        growth = [(1.0 - self._hazard) * p[r] * self._post[r]
                  for r in range(self._r_max + 1)]
        new_post = [0.0] * (self._r_max + 1)
        new_post[0] = cp_mass
        total = cp_mass
        for r in range(self._r_max):
            new_post[r + 1] = growth[r]
            total += growth[r]
        # Tail truncation: the overflowing bin merges into r_max (spec:
        # merge the last two bins weighted by posterior mass).
        new_post[self._r_max] += growth[self._r_max]
        total += growth[self._r_max]
        if not math.isfinite(total) or total <= 0.0:
            return self._degrade(tick, signal, "non-finite")
        cp_posterior = new_post[0] / total
        changepoint = (cp_posterior > self._theta_cp
                       and self._frames_since_cp >= self._w_min)
        if changepoint:
            # The firing frame is the first observation of the new segment.
            self._post = [0.0] * (self._r_max + 1)
            self._post[1] = 1.0
            self._stats = ([(0, 0.0, 0.0), _welford_update((0, 0.0, 0.0),
                                                            signal)]
                          + [(0, 0.0, 0.0)] * (self._r_max - 1))
            self._frames_since_cp = 1
        else:
            self._post = [value / total for value in new_post]
            new_stats: list[tuple[int, float, float]] = [(0, 0.0, 0.0)]
            for r in range(self._r_max - 1):
                new_stats.append(_welford_update(self._stats[r], signal))
            new_stats.append(_welford_merge(
                _welford_update(self._stats[self._r_max - 1], signal),
                growth[self._r_max - 1],
                _welford_update(self._stats[self._r_max], signal),
                growth[self._r_max]))
            self._stats = new_stats
            self._frames_since_cp += 1
        self._frames += 1
        self._degraded_streak = 0
        if self._status == _DEGRADED:
            self._status = _ACTIVE
        return SlicerFrameResult(tick, signal, cp_posterior, changepoint,
                                 None, self._status)

    def _degrade(self, tick: int, signal: float, reason: str
                 ) -> SlicerFrameResult:
        """Freeze the last healthy posterior; repeated degradation closes."""
        self._degraded_streak += 1
        if self._degraded_streak >= self._degraded_limit:
            self._status = _DISABLED
        else:
            self._status = _DEGRADED
        return SlicerFrameResult(tick, signal, None, False, reason,
                                 self._status)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "hazard": self._hazard,
            "theta_cp": self._theta_cp, "r_max": self._r_max,
            "w_min": self._w_min, "mu0": self._mu0, "kappa0": self._kappa0,
            "alpha0": self._alpha0, "beta0": self._beta0,
            "degraded_limit": self._degraded_limit, "post": list(self._post),
            "stats": [[n, m, s] for n, m, s in self._stats],
            "last_values": (dict(self._last_values)
                            if self._last_values is not None else None),
            "last_tick": self._last_tick,
            "frames_since_cp": self._frames_since_cp,
            "status": self._status, "degraded_streak": self._degraded_streak,
            "gaps": self._gaps, "frames": self._frames,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any],
                  precision: PrecisionTracker) -> "EventSlicer":
        if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
            raise ValueError("event slicer payload has an unknown schema")
        slicer = cls(
            precision,
            hazard=float(value["hazard"]), theta_cp=float(value["theta_cp"]),
            r_max=int(value["r_max"]), w_min=int(value["w_min"]),
            mu0=float(value["mu0"]), kappa0=float(value["kappa0"]),
            alpha0=float(value["alpha0"]), beta0=float(value["beta0"]),
            degraded_limit=int(value["degraded_limit"]))
        post = [float(v) for v in value["post"]]
        if len(post) != slicer._r_max + 1:
            raise ValueError("event slicer posterior has a diverged length")
        slicer._post = post
        slicer._stats = [(int(n), float(m), float(s))
                         for n, m, s in value["stats"]]
        last = value["last_values"]
        slicer._last_values = ({str(k): float(v) for k, v in last.items()}
                               if last is not None else None)
        slicer._last_tick = (int(value["last_tick"])
                             if value["last_tick"] is not None else None)
        slicer._frames_since_cp = int(value["frames_since_cp"])
        slicer._status = str(value["status"])
        slicer._degraded_streak = int(value["degraded_streak"])
        slicer._gaps = int(value["gaps"])
        slicer._frames = int(value["frames"])
        return slicer

    @property
    def status(self) -> str: return self._status

    @property
    def frames_since_cp(self) -> int: return self._frames_since_cp

    @property
    def gaps(self) -> int: return self._gaps


__all__ = ["EventSlicer", "SlicerFrameResult", "SCHEMA"]
