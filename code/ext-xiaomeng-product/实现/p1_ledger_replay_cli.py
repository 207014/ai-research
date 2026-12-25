"""Deterministic simulation replay CLI for the P1 bounded prediction lifecycle ledger.

Drives a fresh ``PredictionLifecycleLedger`` through an explicit sequence of
observations. Every step calls ``ledger.issue_prediction(observation, action=...)``.
When an ``--action`` is supplied for a step, a deterministic simulated result
(``values = observation + (action + 1)`` elementwise) is submitted explicitly as
an INCONCLUSIVE sim_only ``OutcomeFact`` via ``ledger.submit_outcome``. Steps
without an action are never settled: they stay PENDING and their lifecycle state
is reported as-is.

Scope and constraints:
    * Standard library only. The only external imports are the public API of
      ``p1_ledger_core`` (``PredictionLifecycleLedger``, ``OutcomeFact``,
      ``LedgerValidationError``).
    * No randomness, no wall-clock time, no implicit auto-settlement, and no
      fabricated VERIFIED/credit. ``--seed`` is deterministic output metadata
      that participates in ``replay_hash`` but never touches a random source.
    * Rejected input writes ``P1 v2 replay rejected: ...`` to stderr and exits 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Any, Mapping, Optional, Sequence

# Allow running from any working directory; p1_ledger_core.py lives beside us.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from p1_ledger_core import LedgerValidationError, OutcomeFact, PredictionLifecycleLedger  # noqa: E402

SCHEMA_VERSION = "p1-ledger-replay-v1"
SOURCE_SCOPE = "simulation"
REJECTION_PREFIX = "P1 v2 replay rejected: "
DEFAULT_SEED = 0

__all__ = ["SCHEMA_VERSION", "SOURCE_SCOPE", "REJECTION_PREFIX", "main", "run_replay"]


class _Parser(argparse.ArgumentParser):
    """Argparse subclass that reports every parse error with the reject prefix."""

    def error(self, message: str) -> None:
        """Print usage plus the fixed rejection line to stderr, then exit 2."""
        self.print_usage(sys.stderr)
        sys.stderr.write(REJECTION_PREFIX + message + "\n")
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    """Return the replay CLI argument parser."""
    parser = _Parser(prog="p1_ledger_replay_cli",
                     description="Deterministic simulation replay against the P1 ledger.")
    parser.add_argument("--observation", action="append", required=True, metavar="VEC",
                        help="comma-separated finite float observation; repeatable")
    parser.add_argument("--state-dim", type=int, default=1, metavar="N",
                        help="ledger state dimension (default: 1)")
    parser.add_argument("--n-actions", type=int, default=2, metavar="N",
                        help="ledger action count (default: 2)")
    parser.add_argument("--action", type=int, action="append", metavar="N",
                        help="action index per step; may be fewer than observations")
    parser.add_argument("--output", default=None, metavar="PATH",
                        help="optional UTF-8 JSON output path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, metavar="N",
                        help="deterministic seed metadata only (default: 0)")
    return parser


def _parse_vector(text: str) -> list[float]:
    """Parse one comma-separated vector of bounded finite floats."""
    parts = [part.strip() for part in text.split(",")]
    if not parts or all(part == "" for part in parts):
        raise LedgerValidationError("observation vector is empty")
    output: list[float] = []
    for part in parts:
        try:
            value = float(part)
        except ValueError:
            raise LedgerValidationError(f"observation is not a finite float: {part!r}") from None
        if not math.isfinite(value):
            raise LedgerValidationError(f"observation is not a finite float: {part!r}")
        output.append(value)
    return output


def _plain(value: Any) -> Any:
    """Recursively convert frozen mappings and tuples to plain dumpable JSON."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _build_summary(ledger: PredictionLifecycleLedger) -> dict[str, Any]:
    """Return the auditable ledger summary using public API only."""
    ordered = sorted(ledger.entries.values(), key=lambda entry: entry.prediction_sequence)
    return {
        "entries": [entry.to_dict() for entry in ordered],
        "journal": _plain(ledger.journal),
        "fast_state": ledger.get_fast_state().to_dict(),
        "ledger_state": ledger.ledger_state.to_dict(),
        "views": {
            "pending": [entry.to_dict() for entry in ledger.get_pending()],
            "history": [entry.to_dict() for entry in ledger.get_history()],
            "terminal": [entry.to_dict() for entry in ledger.get_terminal()],
            "cancelled": [entry.to_dict() for entry in ledger.get_cancelled()],
            "expired": [entry.to_dict() for entry in ledger.get_expired()],
            "runtime_stats": ledger.get_runtime_stats().to_dict(),
        },
    }


def _payload(ledger: PredictionLifecycleLedger, seed: int, observations: Sequence[Sequence[float]],
             actions: Sequence[Optional[int]], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Assemble the fixed top-level payload and its canonical replay_hash."""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_scope": SOURCE_SCOPE,
        "sim_only": True,
        "seed": seed,
        "config": {
            "state_dim": ledger.state_dim,
            "n_actions": ledger.n_actions,
            "journal_limit": ledger.journal_limit,
            "generation_id": ledger.generation_id,
            "environment_id": ledger.environment_id,
            "observation_count": len(observations),
            "action_count": sum(action is not None for action in actions),
        },
        "records": [dict(record) for record in records],
        "ledger_summary": _build_summary(ledger),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    payload["replay_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def run_replay(*, state_dim: int, n_actions: int, seed: int,
               observations: Sequence[Sequence[float]],
               actions: Sequence[Optional[int]]) -> dict[str, Any]:
    """Execute one deterministic replay and return the auditable JSON payload.

    Actions beyond the observation count are rejected; missing actions leave
    those predictions PENDING. Raises LedgerValidationError on invalid input.
    """
    if state_dim < 1:
        raise LedgerValidationError("state_dim must be >= 1")
    if n_actions < 1:
        raise LedgerValidationError("n_actions must be >= 1")
    actions = tuple(actions)
    if len(actions) > len(observations):
        raise LedgerValidationError(
            f"action count {len(actions)} exceeds observation count {len(observations)}")
    padded = actions + (None,) * (len(observations) - len(actions))
    ledger = PredictionLifecycleLedger(state_dim=state_dim, n_actions=n_actions)
    records: list[dict[str, Any]] = []
    for index, (observation, action) in enumerate(zip(observations, padded), start=1):
        vector = tuple(float(value) for value in observation)
        view = ledger.issue_prediction(vector, action=action)
        entry = view.entry.to_dict()
        record: dict[str, Any] = {
            "step": index,
            "observation": list(vector),
            "action": action,
            "prediction_id": entry["prediction_id"],
            "trace_id": entry["trace_id"],
            "prediction_sequence": entry["prediction_sequence"],
            "prediction": entry["prediction"],
            "lifecycle_state": entry["lifecycle_state"],
            "outcome": None,
            "settlement": None,
        }
        if action is not None:
            values = [value + (action + 1) for value in vector]
            fact = OutcomeFact("INCONCLUSIVE", values=values,
                               prediction_id=entry["prediction_id"], trace_id=entry["trace_id"],
                               source_scope="simulation", sim_only=True)
            settlement = ledger.submit_outcome(fact)
            record["outcome"] = settlement.outcome.to_dict()
            record["settlement"] = settlement.to_dict()
            record["lifecycle_state"] = settlement.entry.to_dict()["lifecycle_state"]
        records.append(record)
    return _payload(ledger, seed, observations, padded, records)


def _reject(message: str) -> int:
    """Write the fixed rejection line to stderr and return exit code 2."""
    sys.stderr.write(REJECTION_PREFIX + message + "\n")
    return 2


def _normalize_argv(argv: Optional[Sequence[str]]) -> list[str]:
    """Protect negative comma-separated vectors from argparse option parsing."""
    raw = list(sys.argv[1:] if argv is None else argv)
    normalized: list[str] = []
    index = 0
    while index < len(raw):
        token = raw[index]
        if (token == "--observation" and index + 1 < len(raw)
                and not raw[index + 1].startswith("--")):
            normalized.append(f"--observation={raw[index + 1]}")
            index += 2
            continue
        normalized.append(token)
        index += 1
    return normalized


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the replay CLI; return 0 on success and 2 for rejected input."""
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(argv))
    try:
        observations = [_parse_vector(item) for item in args.observation]
        actions = list(args.action) if args.action is not None else []
        payload = run_replay(state_dim=args.state_dim, n_actions=args.n_actions,
                             seed=args.seed, observations=observations, actions=actions)
    except LedgerValidationError as exc:
        return _reject(str(exc))
    output = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        try:
            with open(args.output, "w", encoding="utf-8") as stream:
                stream.write(output)
        except OSError as exc:
            return _reject(f"cannot write output {args.output}: {exc}")
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())