import json

import numpy as np
import pytest

from tools.dialogue_preflight import (run_preflight, validate_eval_set,
                                      validate_preference_pairs)


def _write(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8")


def test_eval_set_flags_missing_required_keys(tmp_path):
    path = tmp_path / "eval_anti_flavor.jsonl"
    _write(path, [{"id": "a", "prompt_user_turns": ["x"]},
                  {"id": "b"}])
    result = validate_eval_set("anti_flavor", path)
    assert result["passed"] is False
    assert result["missing_keys"] == ["prompt_user_turns"]
    _write(path, [{"id": "a", "prompt_user_turns": ["x"]}])
    assert validate_eval_set("anti_flavor", path)["passed"] is True


def test_preference_pairs_flag_missing_fields(tmp_path):
    path = tmp_path / "preference_pairs.jsonl"
    _write(path, [{"prompt": "q", "chosen": "a", "rejected": "b"},
                  {"prompt": "q", "chosen": "a"}])
    result = validate_preference_pairs(path)
    assert result["passed"] is False
    assert result["missing_fields"] == [1]


def test_preflight_passes_on_complete_minimal_inputs(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    _write(merged / "train.jsonl", [{"source_batch": "train", "events": []}])
    _write(merged / "development.jsonl", [{"source_batch": "train", "events": []}])
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    minima = {
        "eval_anti_flavor.jsonl": {"id": "1", "prompt_user_turns": ["x"]},
        "eval_cross_session.jsonl": {"id": "1", "sessions": [], "expected_facts": []},
        "eval_temporal_order.jsonl": {"id": "1", "sessions": [], "order_check": []},
        "eval_correction_update.jsonl": {"id": "1", "sessions": [], "expected": []},
        "eval_identity_return.jsonl": {"eval_id": "1", "events": [], "expected_facts": []},
    }
    for filename, row in minima.items():
        _write(eval_dir / filename, [row])
    extra = tmp_path / "extra"
    extra.mkdir()
    _write(extra / "preference_pairs.jsonl",
           [{"prompt": "q", "chosen": "a", "rejected": "b"}])
    blocks = tmp_path / "train_blocks.npy"
    np.save(blocks, np.zeros((2, 8), dtype=np.int32))
    result = run_preflight(merged_dir=merged, eval_dir=eval_dir, extra_dir=extra,
                           checkpoint=None, replay_blocks=blocks, limit=0)
    assert result["passed"] is True


def test_preflight_fails_closed_on_missing_eval_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_preflight(merged_dir=None, eval_dir=tmp_path, extra_dir=None,
                      checkpoint=None, replay_blocks=None, limit=0)
