"""Prepare continuous credit intervals without inventing causal dependency.

Unlabelled rows retain the whole original event history in one credit interval.
This is a conservative truncation policy, not evidence that every event is
necessary. Explicit credit_start_event_id declarations are validated and kept;
nearest-question truncation requires an explicit development-only option.
Event identity, order, content, roles, sessions and labels are never rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


def _event_positions(events: list[dict]) -> dict[str, int]:
    positions: dict[str, int] = {}
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError("events must contain objects")
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("an event has no explicit string id")
        if event_id in positions:
            raise ValueError(
                f"duplicate event id {event_id!r}; provide an explicit upstream "
                "identity mapping instead of silently renaming references")
        positions[event_id] = index
    return positions


def _merge_spans(spans: list[tuple[int, int]], events: list[dict]) -> list[dict]:
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [{"start_event_id": events[start]["event_id"],
             "target_event_id": events[end]["event_id"]}
            for start, end in merged]


def declare_credit_spans(row: dict, *, allow_question_fallback: bool = False) -> dict:
    events = row.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError(f"row {row.get('sample_id')!r} has no events")
    positions = _event_positions(events)
    row_start = row.get("credit_start_event_id")
    if row_start is not None and (
            not isinstance(row_start, str) or row_start not in positions):
        raise ValueError(f"unknown row credit start {row_start!r}")
    intervals: list[tuple[int, int]] = []
    missing: list[str] = []
    unpaired: list[str] = []
    last_question: int | None = None
    for index, event in enumerate(events):
        role = event.get("role")
        if role in ("user", "tool"):
            last_question = index
        if role != "assistant" or not event.get("train_target"):
            continue
        declared = event.get("credit_start_event_id", row_start)
        if declared is not None:
            if not isinstance(declared, str) or declared not in positions:
                raise ValueError(f"unknown credit start {declared!r}")
            start = positions[declared]
            if start > index:
                raise ValueError(f"credit start {declared!r} is after its target")
            intervals.append((start, index))
            continue
        missing.append(event["event_id"])
        if last_question is None:
            unpaired.append(event["event_id"])
        elif allow_question_fallback:
            intervals.append((last_question, index))
    decorated = dict(row)
    # Preserve original events and explicit upstream declarations. Old derived
    # spans are rebuilt: they cannot prove a missing causal dependency start.
    if allow_question_fallback and missing:
        spans = _merge_spans(intervals, events)
        source = "development_question_fallback"
    elif missing or not intervals:
        spans = [{"start_event_id": events[0]["event_id"],
                  "target_event_id": events[-1]["event_id"]}]
        source = "conservative_full_history"
    else:
        spans = _merge_spans(intervals, events)
        source = "explicit_dependency"
    decorated["credit_spans"] = spans
    decorated["credit_span_source"] = source
    # A declaration or a whole-row graph is not a causal necessity proof.
    decorated["credit_dependency_verified"] = False
    decorated.pop("unpaired_targets", None)
    if unpaired:
        decorated["unpaired_targets"] = unpaired
    return decorated


def convert(input_path: Path, output_path: Path, *,
            allow_question_fallback: bool = False) -> dict:
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output must differ; original source must remain available")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    sources = Counter()
    lengths: Counter[int] = Counter()
    source_hash, output_hash = hashlib.sha256(), hashlib.sha256()
    fd, temporary = tempfile.mkstemp(
        dir=output_path.parent, prefix=output_path.name + ".", suffix=".tmp")
    try:
        with input_path.open("rb") as source, os.fdopen(fd, "wb") as target:
            for raw in source:
                source_hash.update(raw)
                if not raw.strip():
                    continue
                original = json.loads(raw.decode("utf-8"))
                row = declare_credit_spans(
                    original, allow_question_fallback=allow_question_fallback)
                positions = _event_positions(row["events"])
                for span in row["credit_spans"]:
                    lengths[positions[span["target_event_id"]] -
                            positions[span["start_event_id"]] + 1] += 1
                counts["rows"] += 1
                counts["spans"] += len(row["credit_spans"])
                counts["events"] += len(row["events"])
                counts["targets"] += sum(
                    event.get("role") == "assistant" and bool(event.get("train_target"))
                    for event in row["events"])
                counts["unpaired_targets"] += len(row.get("unpaired_targets", []))
                counts["inherited_renamed_event_ids"] += int(
                    original.get("renamed_event_ids") or 0)
                sources[row["credit_span_source"]] += 1
                encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                target.write(encoded)
                output_hash.update(encoded)
        os.replace(temporary, output_path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return {
        "input": str(input_path), "output": str(output_path), **dict(counts),
        "input_sha256": source_hash.hexdigest(),
        "output_sha256": output_hash.hexdigest(),
        "renamed_event_ids": 0,
        "credit_span_sources": dict(sorted(sources.items())),
        "span_length_histogram": dict(sorted(lengths.items())),
        "max_span_events": max(lengths) if lengths else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-question-fallback", action="store_true",
                        help="truncate at nearest question for development only")
    args = parser.parse_args()
    print(json.dumps(convert(
        args.input, args.output,
        allow_question_fallback=args.development_question_fallback),
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
