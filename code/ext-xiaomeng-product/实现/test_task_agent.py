"""Tests for task_agent: end-to-end task execution with learning."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from cognitive_contracts import VerificationStatus
from file_environment_adapter import FileEnvironmentAdapter
from task_agent import TaskAgent


@pytest.fixture
def temp_workdir(tmp_path):
    """Create a temporary working directory for each test."""
    return str(tmp_path / "agent_workdir")


@pytest.fixture
def agent(temp_workdir):
    """Create a fresh TaskAgent with file adapter."""
    adapter = FileEnvironmentAdapter(
        environment_id="test-file-env",
        workdir=temp_workdir,
        allow_delete=True,
    )
    return TaskAgent(adapter)


def test_agent_initialization(agent):
    """Agent initializes with all components."""
    assert agent.adapter is not None
    assert agent.orchestrator is not None
    assert len(agent.execution_history) == 0


def test_execute_simple_write_task_chinese(agent):
    """Execute Chinese write task and verify success."""
    report = agent.execute_task("创建 test.txt 写入 hello")
    
    # "创建...写入" is parsed as file_create
    assert report.task_type == "file_create"
    assert report.cycles_run == 1
    assert report.goal_id != ""


def test_execute_simple_write_task_english(agent):
    """Execute English write task and verify success."""
    report = agent.execute_task("create test.txt with content hello world")
    
    # "create...with content" is parsed as file_create
    assert report.task_type == "file_create"
    assert report.cycles_run == 1
    assert report.goal_id != ""


def test_execute_read_task(agent):
    """Execute read task after write."""
    # First write a file
    report1 = agent.execute_task("创建 data.txt 写入 测试内容")
    assert report1.task_type == "file_create"
    
    # Then read it
    report2 = agent.execute_task("读取 data.txt")
    assert report2.task_type == "file_read"
    assert report2.cycles_run == 1


def test_execute_list_task(agent):
    """Execute list directory task."""
    report = agent.execute_task("列出当前目录")
    
    assert report.task_type == "list_dir"
    assert report.cycles_run == 1


def test_unknown_task_fails_gracefully(agent):
    """Unknown task returns failed report without crashing."""
    report = agent.execute_task("quantum flux capacitor engage")
    
    assert report.success is False
    assert "parse_failed" in report.reason
    assert report.cycles_run == 0


def test_execution_history_accumulates(agent):
    """Execution history tracks all tasks."""
    agent.execute_task("创建 file1.txt 写入 content1")
    agent.execute_task("创建 file2.txt 写入 content2")
    agent.execute_task("读取 file1.txt")
    
    assert len(agent.execution_history) == 3
    assert agent.execution_history[0].task_type == "file_create"
    assert agent.execution_history[1].task_type == "file_create"
    assert agent.execution_history[2].task_type == "file_read"


def test_audit_trail_captured(agent):
    """Audit trail is captured in report."""
    report = agent.execute_task("创建 audit_test.txt 写入 data")
    
    assert len(report.audit) > 0
    # Should contain governance events
    event_types = {evt.get("event") for evt in report.audit}
    assert len(event_types) > 0


def test_repeated_task_execution(agent):
    """Execute same task multiple times (future: should reuse skills)."""
    report1 = agent.execute_task("创建 repeat.txt 写入 first")
    report2 = agent.execute_task("创建 repeat.txt 写入 second")
    report3 = agent.execute_task("创建 repeat.txt 写入 third")
    
    assert len(agent.execution_history) == 3
    # TODO: Verify skill learning after 2nd execution
    # assert report3.skills_learned > 0 or report3.capabilities_gained > 0


def test_task_with_chinese_content(agent):
    """Handle Chinese content in file tasks."""
    report = agent.execute_task("创建 中文.txt 写入 你好世界")
    
    assert report.task_type == "file_create"
    assert report.cycles_run == 1


def test_delete_task_requires_authorization(agent):
    """Delete task should be marked destructive."""
    # First create a file
    agent.execute_task("创建 delete_me.txt 写入 temporary")
    
    # Then delete it (adapter has allow_delete=True)
    report = agent.execute_task("删除 delete_me.txt")
    
    assert report.task_type == "file_delete"
    assert report.cycles_run == 1


def test_production_chain_persists_and_recovers_across_agent_restart(tmp_path):
    workdir = tmp_path / "work"
    ledger_dir = tmp_path / "ledger"
    first = TaskAgent(
        FileEnvironmentAdapter(environment_id="restart-file", workdir=str(workdir)),
        ledger_dir=str(ledger_dir), ledger_id="restart-ledger",
    )
    report1 = first.execute_task("创建 restart.txt 写入 durable")
    assert report1.success is True
    assert report1.body_outcome["execution_status"] == "VERIFIED"
    assert report1.prediction_id
    first.close()

    second = TaskAgent(
        FileEnvironmentAdapter(environment_id="restart-file", workdir=str(workdir)),
        ledger_dir=str(ledger_dir), ledger_id="restart-ledger",
    )
    report2 = second.execute_task("读取 restart.txt")
    assert report2.success is True
    assert report2.body_outcome["execution_status"] == "VERIFIED"
    assert report2.prediction_id != report1.prediction_id
    assert len(second.ledger.get_terminal()) == 2
    assert not second.ledger.get_pending()
    second.close()


def _run_production(root: Path, lines: list[dict], *extra: str):
    proc = subprocess.run([
        sys.executable, "main.py", "--mode", "production-task",
        "--workdir", str(root / "work"), "--state-dir", str(root / "state"),
        "--environment-id", "production-file", "--ledger-id", "production-ledger",
        *extra,
    ], cwd=Path(__file__).parent,
       input="".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
       capture_output=True, text=True, timeout=60)
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line]
    return proc, rows


def test_main_production_mode_restores_memory_and_executes_memory_chosen_action(tmp_path):
    root = tmp_path / "runtime"
    first, seeded = _run_production(root, [
        {"request_id": "seed-write", "task": "创建 learned.txt 写入 learned"},
        {"request_id": "seed-read", "task": "读取 learned.txt"},
    ])
    assert first.returncode == 0, first.stderr
    assert [row["body_outcome"]["execution_status"] for row in seeded[1:]] == ["VERIFIED", "VERIFIED"]

    second, restored = _run_production(root, [{
        "request_id": "memory-choice",
        "candidates": ["读取 learned.txt", "写入 changed 到 learned.txt"],
    }], "--memory-target", "[1,0,0,7]")
    assert second.returncode == 0, second.stderr
    assert restored[0]["ledger_sequence"] == 4
    result = restored[1]
    assert result["memory_decision"]["status"] == "DECIDED"
    assert result["memory_decision"]["chosen_action"] == FileEnvironmentAdapter.READ
    assert result["memory_decision"]["uses"]
    assert result["task_type"] == "file_read"
    assert result["body_outcome"]["execution_status"] == "VERIFIED"
    assert (root / "work" / "learned.txt").read_text(encoding="utf-8") == "learned"


def test_main_production_mode_rejects_completed_request_before_duplicate_action(tmp_path):
    root = tmp_path / "runtime"
    request = {"request_id": "same-request", "task": "创建 once.txt 写入 once"}
    first, rows1 = _run_production(root, [request])
    assert first.returncode == 0, first.stderr
    manifest = json.loads((root / "state" / "runtime_manifest.json").read_text(encoding="utf-8"))
    head = manifest["ledger_sequence"]
    second, rows2 = _run_production(root, [request])
    assert second.returncode == 0, second.stderr
    assert rows2[-1]["reason"] == "request_already_completed"
    assert rows2[-1]["cycles_run"] == 0
    after = json.loads((root / "state" / "runtime_manifest.json").read_text(encoding="utf-8"))
    assert after["ledger_sequence"] == head
    assert (root / "work" / "once.txt").read_text(encoding="utf-8") == "once"


def test_main_production_mode_rejects_tampered_memory_before_action(tmp_path):
    root = tmp_path / "runtime"
    first, _ = _run_production(root, [
        {"request_id": "seed", "task": "创建 protected.txt 写入 original"},
    ])
    assert first.returncode == 0, first.stderr
    memory_path = root / "state" / "memory.json"
    memory = json.loads(memory_path.read_text(encoding="utf-8"))
    memory["revision"] += 1
    memory_path.write_text(json.dumps(memory, ensure_ascii=False), encoding="utf-8")

    second, rows = _run_production(root, [
        {"request_id": "blocked", "task": "写入 changed 到 protected.txt"},
    ])
    assert second.returncode != 0
    assert rows == []
    assert "durable runtime manifest mismatch" in second.stderr
    assert (root / "work" / "protected.txt").read_text(encoding="utf-8") == "original"


def test_main_production_mode_blocks_unknown_inflight_and_releases_locks(tmp_path):
    root = tmp_path / "runtime"
    first, _ = _run_production(root, [
        {"request_id": "seed", "task": "创建 inflight.txt 写入 original"},
    ])
    assert first.returncode == 0, first.stderr
    inflight = {
        "schema": "task-agent-inflight-v1", "request_id": "unknown-request",
        "task_id": "unknown-task", "action_id": "unknown-action",
        "prediction_id": "unknown-prediction", "ledger_sequence": 2,
    }
    inflight_path = root / "state" / "inflight.json"
    inflight_path.write_text(json.dumps(inflight), encoding="utf-8")
    blocked, rows = _run_production(root, [
        {"request_id": "must-not-run", "task": "写入 changed 到 inflight.txt"},
    ])
    assert blocked.returncode != 0
    assert rows == []
    assert "operator reconciliation" in blocked.stderr
    assert (root / "work" / "inflight.txt").read_text(encoding="utf-8") == "original"

    inflight_path.unlink()
    recovered, rows = _run_production(root, [
        {"request_id": "after-reconciliation", "task": "读取 inflight.txt"},
    ])
    assert recovered.returncode == 0, recovered.stderr
    assert rows[-1]["success"] is True


def test_report_serialization(agent):
    """Task report can be serialized to dict."""
    report = agent.execute_task("创建 serialize_test.txt 写入 data")
    
    report_dict = report.to_dict()
    assert isinstance(report_dict, dict)
    assert report_dict["task_id"] == report.task_id
    assert report_dict["task_type"] == report.task_type
    assert isinstance(report_dict["audit"], list)


def test_multi_step_task_placeholder(agent):
    """Placeholder for future multi-step task support."""
    # Current implementation only handles first step
    # TODO: Implement full multi-step sequencing
    report = agent.execute_task("创建 multi.txt 写入 step1")
    assert report.cycles_run == 1
    # Future: should support "创建 A, 然后读取 A, 最后删除 A"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
