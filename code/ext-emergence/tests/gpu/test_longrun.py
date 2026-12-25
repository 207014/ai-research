"""M2 长期运行器：完成、恢复、灭绝不可复活。"""
import json
import pytest

pytest.importorskip("taichi")


def test_longrun_resume_and_complete(tmp_path):
    from alife.config import Config
    from alife.gpu.longrun import LongRunSettings, run_long_world

    cfg = Config(grid=24, n_init=40, n_max=128, seed=5)
    run_dir = tmp_path / "run"
    a = run_long_world(
        cfg, run_dir,
        LongRunSettings(target_steps=20, log_every=5, checkpoint_every=10, log_segment_steps=10),
    )
    assert a["state"] == "completed" and a["step"] == 20
    b = run_long_world(
        cfg, run_dir,
        LongRunSettings(target_steps=35, log_every=5, checkpoint_every=10, log_segment_steps=10),
    )
    assert b["state"] == "completed" and b["step"] == 35
    assert b["start_step_this_invocation"] == 20
    latest = json.loads((run_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
    assert latest["step"] == 35
    assert len(list((run_dir / "logs").glob("events_*.jsonl"))) >= 2


def test_extinction_is_terminal_not_resumed(tmp_path):
    from alife.config import Config
    from alife.gpu.longrun import LongRunSettings, run_long_world

    # maintenance > init_energy：第一步全部付不起维持成本而死；这是已有死亡规则，不是测试专用机制。
    cfg = Config(grid=24, n_init=30, n_max=96, seed=8, maintenance=1.0)
    run_dir = tmp_path / "extinct"
    first = run_long_world(
        cfg, run_dir,
        LongRunSettings(target_steps=10, log_every=1, checkpoint_every=2, log_segment_steps=10),
    )
    assert first["state"] == "extinct"
    extinct_step = first["step"]
    second = run_long_world(
        cfg, run_dir,
        LongRunSettings(target_steps=100, log_every=1, checkpoint_every=2, log_segment_steps=10),
    )
    assert second["state"] == "extinct"
    assert second["step"] == extinct_step

