import json
import pickle

from tools.brain3_training_dashboard import (
    HISTORY_CACHE_SCHEMA,
    build_history,
    historical_reasoning_depths,
    load_history_cache,
    normalized_reasoning_depths,
    remote_gpu_utilization,
)


def test_reasoning_depths_follow_current_plan_and_include_zero():
    assert normalized_reasoning_depths([1, 2, 4, 8, 16]) == ("0", "1", "2", "4", "8", "16")
    assert normalized_reasoning_depths([32, 8, 16, 8]) == ("0", "8", "16", "32")


def test_chart_depths_keep_old_depths_after_plan_change():
    validations = [
        {"reasoning_depths": [0, 1, 2, 3, 4, 6, 8]},
        {"reasoning_depths": [0, 1, 2, 4, 8, 16]},
    ]
    assert historical_reasoning_depths(("0", "1", "2", "4", "8", "16"), validations) == (
        "0", "1", "2", "3", "4", "6", "8", "16"
    )


def test_remote_gpu_utilization_reads_bridge_rows():
    snapshot = {"gpu": ["NVIDIA GeForce RTX 5090, 29319 MiB, 2792 MiB, 100 %"]}
    assert remote_gpu_utilization(snapshot) == 100.0
    assert remote_gpu_utilization({"gpu": []}) is None


def test_history_cache_can_resume_same_append_only_log(tmp_path):
    log = tmp_path / "training.jsonl"
    log.write_bytes(b"one\ntwo\n")
    cache = tmp_path / "history.cache"
    payload = {
        "schema": HISTORY_CACHE_SCHEMA,
        "log": str(log), "inode": log.stat().st_ino, "offset": 4,
        "pending": b"", "parse_errors": 0, "projection": {},
    }
    cache.write_bytes(pickle.dumps(payload))
    assert load_history_cache(cache, log)["offset"] == 4
    log.write_bytes(b"one\n")
    assert load_history_cache(cache, log)["offset"] == 4
    payload["offset"] = 99
    cache.write_bytes(pickle.dumps(payload))
    assert load_history_cache(cache, log) is None


def test_old_history_cache_schema_is_rejected(tmp_path):
    log = tmp_path / "training.jsonl"
    log.write_bytes(b"one\n")
    cache = tmp_path / "history.cache"
    payload = {
        "schema": "brain3-dashboard-history/v1",
        "log": str(log), "inode": log.stat().st_ino, "offset": 4,
        "pending": b"", "parse_errors": 0, "projection": {},
    }
    cache.write_bytes(pickle.dumps(payload))
    assert load_history_cache(cache, log) is None


def test_history_build_keeps_validation_rows_from_old_rulers(tmp_path):
    log = tmp_path / "training.jsonl"
    rows = []
    for step, ruler in ((1, "old-ruler"), (2, "current-ruler")):
        rows.append({
            "run": "clean_pretraining",
            "event": "foundation_validation",
            "schema": "brain3-training-telemetry/v1",
            "validation_role": "lr_development",
            "domains": 1,
            "blocks": 1,
            "tokens_per_block": 4096,
            "validation_identity": f"{ruler}:1:4096",
            "global_step": step,
            "reasoning_depths": [0, 1],
            "ppl": {"language": 10.0 + step, "0": 10.0 + step, "1": 9.0 + step},
        })
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    cache = tmp_path / "history.cache"
    build_history(log, cache, prefix="current-ruler:")
    cached = load_history_cache(cache, log)
    validations = list(cached["projection"]["validations"])
    assert [row["_validation_ruler"] for row in validations] == ["old-ruler", "current-ruler"]
