import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main.py"
DISABLED = {
    "dxcam",
    "audio",
    "mic",
    "vulkan",
    "whisper",
    "tts",
    "conversation_handler",
    "knowledge_retriever",
    "screen_ops",
    "game",
    "templates",
    "retrieval",
    "fixed_inputs",
}


def _run(*args, env=None):
    return subprocess.run(
        [sys.executable, str(MAIN), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _assert_isolated(result):
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads(result.stdout)
    assert report["isolation_ok"] is True
    assert report["loaded_disabled_modules"] == []
    assert set(report["enabled"]) == {
        "integrated_subject",
        "text_sense",
        "internal_language_cortex",
        "text_io",
        "checkpoint",
    }
    assert set(report["disabled"]) == DISABLED


def test_language_learning_flag_isolated_in_subprocess():
    _assert_isolated(_run("--mode", "language-learning", "--verify-isolation"))


def test_language_learning_environment_isolated_in_subprocess():
    env = os.environ.copy()
    env["XIAOMENG_RUNTIME_MODE"] = "language-learning"
    _assert_isolated(_run("--verify-isolation", env=env))


TRAIN_ROUTE_SCRIPT = r"""
import hashlib
import os
import sys
import types
from pathlib import Path

import language_learning_runtime

adapter = types.ModuleType("subject_organ_adapters")


def train_language_checkpoint(path, output_dir, *, max_epochs, batch_size, device,
                              init_checkpoint):
    if device == "load-disabled-after":
        sys.modules["tts"] = types.ModuleType("tts")
    content_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    init_hash = (hashlib.sha256(Path(init_checkpoint).read_bytes()).hexdigest()
                 if init_checkpoint else None)
    return {
        "status": "TRAINED_CANDIDATE",
        "document_id": "explicit-test-document",
        "content_sha256": content_hash,
        "segments": 1,
        "init_checkpoint": init_checkpoint,
        "init_checkpoint_sha256": init_hash,
        "model_identity": "fake-self-built-minilm",
        "candidate_kind": "continued_candidate" if init_checkpoint else "fresh_candidate",
        "fresh_candidate": init_checkpoint is None,
        "semantic_understanding": False,
        "subject_learned": False,
        "model": {
            "path": path,
            "output_dir": output_dir,
            "max_epochs": max_epochs,
            "batch_size": batch_size,
            "device": device,
            "init_checkpoint": init_checkpoint,
        },
    }


adapter.train_language_checkpoint = train_language_checkpoint
sys.modules["subject_organ_adapters"] = adapter
if os.environ.get("TEST_LOAD_DISABLED_BEFORE") == "1":
    sys.modules["retrieval"] = types.ModuleType("retrieval")
raise SystemExit(language_learning_runtime.main(sys.argv[1:]))
"""


def _run_training_route(*args, env=None):
    return subprocess.run(
        [sys.executable, "-c", TRAIN_ROUTE_SCRIPT, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_explicit_training_file_routes_all_arguments_and_reports_candidate(tmp_path):
    train_file = tmp_path / "tiny.txt"
    train_file.write_text("abcd", encoding="utf-8")
    output_dir = tmp_path / "candidate"
    result = _run_training_route(
        "--train-file", str(train_file),
        "--train-output-dir", str(output_dir),
        "--train-epochs", "1",
        "--train-batch-size", "2",
        "--train-device", "cpu",
    )
    assert result.returncode == 0, result.stderr or result.stdout
    payload = json.loads(result.stdout)
    expected_hash = hashlib.sha256(train_file.read_bytes()).hexdigest()
    assert payload["status"] == "TRAINED_CANDIDATE"
    assert payload["content_sha256"] == expected_hash
    assert payload["document_hash"] == expected_hash
    assert payload["segments"] == 1
    assert payload["model"] == {
        "path": str(train_file),
        "output_dir": str(output_dir),
        "max_epochs": 1,
        "batch_size": 2,
        "device": "cpu",
        "init_checkpoint": None,
    }
    assert payload["candidate_kind"] == "fresh_candidate"
    assert payload["fresh_candidate"] is True
    assert payload["init_checkpoint"] is None
    assert payload["init_checkpoint_sha256"] is None
    assert payload["model_identity"] == "fake-self-built-minilm"
    assert payload["semantic_understanding"] is False
    assert payload["subject_learned"] is False
    assert "not semantic understanding" in payload["disclaimer"]


def test_training_route_forwards_explicit_init_checkpoint(tmp_path):
    train_file = tmp_path / "tiny.txt"
    train_file.write_text("abcd", encoding="utf-8")
    init_checkpoint = tmp_path / "existing.pt"
    init_checkpoint.write_bytes(b"existing-self-built-minilm")
    result = _run_training_route(
        "--train-file", str(train_file),
        "--train-output-dir", str(tmp_path / "candidate"),
        "--train-init-checkpoint", str(init_checkpoint),
    )

    assert result.returncode == 0, result.stderr or result.stdout
    payload = json.loads(result.stdout)
    assert payload["init_checkpoint"] == str(init_checkpoint)
    assert payload["init_checkpoint_sha256"] == hashlib.sha256(
        init_checkpoint.read_bytes()).hexdigest()
    assert payload["model"]["init_checkpoint"] == str(init_checkpoint)
    assert payload["candidate_kind"] == "continued_candidate"
    assert payload["fresh_candidate"] is False


def test_training_options_without_explicit_file_keep_placeholder_behavior(tmp_path):
    output_dir = tmp_path / "unused"
    result = _run_training_route(
        "--train-output-dir", str(output_dir),
        "--train-epochs", "1",
        "--train-batch-size", "2",
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout == ""
    assert not output_dir.exists()


def test_training_requires_explicit_output_directory(tmp_path):
    train_file = tmp_path / "tiny.txt"
    train_file.write_text("abcd", encoding="utf-8")
    result = _run_training_route("--train-file", str(train_file))
    assert result.returncode != 0
    assert "--train-output-dir is required" in result.stderr


def test_training_fails_closed_if_disabled_module_is_loaded_before(tmp_path):
    train_file = tmp_path / "tiny.txt"
    train_file.write_text("abcd", encoding="utf-8")
    env = os.environ.copy()
    env["TEST_LOAD_DISABLED_BEFORE"] = "1"
    result = _run_training_route(
        "--train-file", str(train_file),
        "--train-output-dir", str(tmp_path / "candidate"),
        env=env,
    )
    assert result.returncode != 0
    assert "disabled modules loaded before training: retrieval" in result.stderr


def test_training_fails_closed_if_disabled_module_is_loaded_after(tmp_path):
    train_file = tmp_path / "tiny.txt"
    train_file.write_text("abcd", encoding="utf-8")
    result = _run_training_route(
        "--train-file", str(train_file),
        "--train-output-dir", str(tmp_path / "candidate"),
        "--train-device", "load-disabled-after",
    )
    assert result.returncode != 0
    assert "disabled modules loaded after training: tts" in result.stderr
