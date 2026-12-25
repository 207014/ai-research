"""Shell acceptance (strip Phase3): runs / learns / continues / clean.

The continuation test is the shell-level 能续 hard gate: save -> reload ->
continue must be bit-identical to running uninterrupted (the 113-failure class).
"""
import copy
import json

import pytest

from seed.core import CoreConfig
from seed.organ import CharacterOrgan
from seed.shell import LiveShell


def _shell(seed=7, save_path=None, save_every=10**9):
    organ = CharacterOrgan()
    organ.feed(b"the quick brown fox jumps over the lazy dog. " * 3)
    return LiveShell(organ, save_path=save_path, save_every=save_every,
                     config=CoreConfig(seed=seed))


def test_runs_continuous():
    shell = _shell()
    shell.load_or_birth()
    shell.run(60)
    assert shell.step == 60
    assert shell.core.step_index == 60


def test_continuation_bit_identical(tmp_path, monkeypatch):
    import seed.core as core_module
    monkeypatch.setattr(core_module, "_available_memory_bytes", lambda: 1024 ** 3)
    M, N = 20, 20
    # uninterrupted reference
    a = _shell()
    a.load_or_birth()
    a.run(M + N)
    # interrupted: run M, save, reload into a fresh shell, run N
    path = tmp_path / "life.json"
    b = _shell(save_path=path, save_every=10**9)
    b.load_or_birth()
    b.run(M)
    b.save()
    c = _shell(save_path=path, save_every=10**9)
    assert c.load_or_birth() is True
    c.run(N)
    assert c.step == a.step == M + N
    assert c.core.state_dict() == a.core.state_dict()
    assert c.memory == a.memory


def test_sensory_error_drops_weak_proxy():
    """WEAK PROXY only: training-stream sensory error drops. This is NOT held-out
    generalization and must NEVER be reported as "the seed learned / is capable".
    The real capability gate is seed/oracle.py (held-out full-correct + frozen
    control + curve), which is currently RED (parity 0.5 / seq 0.09) — that RED is
    the registered growth target (work/strip_seed/pure_learning_baseline.md).
    Extraction-faithful != capability-strong (critic P2-1)."""
    shell = _shell(seed=3)
    shell.load_or_birth()
    errors = []
    for _ in range(40):
        shell.step_once()
        errors.append(abs(shell.core.last_error))
    early = sum(errors[:10]) / 10
    late = sum(errors[-10:]) / 10
    assert late < early  # weak proxy: sensory prediction improves, NOT generalization


def test_snapshot_plain_json(tmp_path):
    path = tmp_path / "life.json"
    shell = _shell(save_path=path, save_every=10**9)
    shell.load_or_birth()
    shell.run(10)
    shell.save()
    json.loads(path.read_text(encoding="utf-8"))  # must be plain JSON


def test_shell_imports_no_scaffold():
    # Real isolated import check (fresh interpreter): stronger than source grep,
    # and avoids global sys.modules pollution from the old-core parity tests.
    import subprocess
    import sys
    code = ("import seed.shell, sys; "
            "bad=[m for m in sys.modules if m.startswith('mind_seed')]; "
            "print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", out.stdout


def test_progress_and_single_core_memory_roundtrip(tmp_path):
    from seed.persist import load_state
    shell = _shell(save_path=tmp_path / "life.json")
    shell.load_or_birth()
    shell.progress = {"course": {"offset": 3, "buf": b"xyz", "rng": [3, [1], None]}}
    shell.step_once()
    shell.save()
    state = load_state(shell.save_path)
    assert "memory" not in state
    assert "prev_byte" not in state
    assert shell.memory is shell.core.memory["experience_model"]
    restored = LiveShell(save_path=shell.save_path)
    restored.load_or_birth()
    assert restored.progress == shell.progress
    assert restored.organ.state_dict() == shell.organ.state_dict()
    assert restored.memory is restored.core.memory["experience_model"]


def test_legacy_memory_migrates_without_a_second_owner():
    shell = _shell()
    shell.load_or_birth()
    state = shell.state_dict()
    legacy = state["core"]["memory"].pop("experience_model")
    state["memory"] = copy.deepcopy(legacy)
    state.pop("progress")
    restored = LiveShell()
    restored.load_state_dict(state)
    assert restored.memory == legacy
    assert restored.memory is restored.core.memory["experience_model"]
    assert restored.progress == {}
    assert "memory" not in restored.state_dict()


def test_conflicting_legacy_memory_is_not_silently_overwritten():
    shell = _shell()
    shell.load_or_birth()
    state = shell.state_dict()
    state["memory"] = {"conflict": True}
    with pytest.raises(ValueError, match="conflicting"):
        LiveShell().load_state_dict(state)


def test_execute_result_and_declared_action_codes_are_used(monkeypatch):
    from seed.organ import CapabilitySpec

    class Port:
        def describe(self):
            return CapabilitySpec("signals", ("sense",), {"move": (-0.5, 0.5)},
                                  {"move": (-0.5, 0.0, 0.5)})

        def observe(self):
            return {"sense": 0.25}

        def execute(self, actions):
            assert actions == {"move": 0.0}
            return {"sense": 0.75}

    class Core:
        pending = False

        def tick(self, obs, **kwargs):
            assert obs == {"sense": 0.25}
            assert kwargs["action_limits"] == {"move": (-0.5, 0.5)}
            assert kwargs["action_values"] == {"move": (-0.5, 0.0, 0.5)}
            return {}, {"move": 0.0}

        def learn(self, target):
            assert target == {"sense": 0.75}
            self.learned = True

        def develop(self):
            assert self.learned
            self.developed = True

    shell = LiveShell(Port())
    shell.core = Core()
    shell.step_once()
    assert shell.core.developed
    assert shell.step == 1


def test_failed_heartbeat_cannot_overwrite_last_complete_save(tmp_path, monkeypatch):
    from seed.shell import ShellPaused
    shell = _shell(save_path=tmp_path / "life.json")
    shell.load_or_birth()
    shell.save()
    before = shell.save_path.read_bytes()

    def fail(target):
        shell.core.prediction_bias["read.bit.0"] += 0.1
        raise MemoryError("failed midway through learning")

    monkeypatch.setattr(shell.core, "learn", fail)
    with pytest.raises(ShellPaused):
        shell.step_once()
    assert shell.paused
    assert shell.step == 0
    assert shell.organ.bytes_read == 1  # actual consumption, but NOT a completed tick
    with pytest.raises(ShellPaused):
        shell.save()
    with pytest.raises(ShellPaused):
        shell.run(1)
    assert shell.save_path.read_bytes() == before


def test_save_failure_is_visible_and_pauses(tmp_path, monkeypatch):
    import seed.shell as module
    from seed.shell import ShellPaused
    shell = _shell(save_path=tmp_path / "life.json", save_every=1)
    shell.load_or_birth()
    shell.save()
    before = shell.save_path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(module, "save_state", fail)
    with pytest.raises(ShellPaused, match="save failed"):
        shell.step_once()
    assert shell.paused
    assert shell.step == 1  # heartbeat completed, persistence did not
    assert shell.save_path.read_bytes() == before
