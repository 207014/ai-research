"""pytest contract tests for the P1 replay CLI (p1_ledger_replay_cli.py).

Verifies the documented contract without touching the core or the CLI:

    * ``run_replay`` is deterministic: identical arguments produce an
      identical ``replay_hash``; a different ``--seed`` or a different
      observation changes the hash.
    * ``main`` / the CLI parse negative observations correctly.
    * Actions fewer than observations leave the trailing predictions PENDING;
      the actioned step settles as SETTLED_SIM with an INCONCLUSIVE sim_only
      outcome.
    * The top-level payload fields and ``ledger_summary`` exist with the
      documented values; ``sim_only`` is True, ``source_scope`` is
      "simulation", and every ``credit`` value is zero.
    * Invalid dimensions, excess actions, and non-finite observations are
      rejected with exit code 2 and the fixed rejection prefix on stderr.
    * A ``--output`` file contains exactly the same canonical JSON that is
      written to stdout.

The file is ASCII-only and uses only the standard library plus pytest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p1_ledger_replay_cli as replay  # noqa: E402
from p1_ledger_core import LedgerValidationError  # noqa: E402

REJECTION_PREFIX = replay.REJECTION_PREFIX


# --------------------------------------------------------------------------- #
# run_replay: replay_hash determinism
# --------------------------------------------------------------------------- #

def test_replay_hash_is_stable_for_identical_arguments():
    """Same arguments must produce the same SHA-256 replay_hash."""
    args = dict(state_dim=1, n_actions=2, seed=0,
                observations=[[1.0], [2.0], [3.0]], actions=[0, 1])
    first = replay.run_replay(**args)
    second = replay.run_replay(**args)
    assert len(first["replay_hash"]) == 64
    assert first["replay_hash"] == second["replay_hash"]
    first_rest = {k: v for k, v in first.items() if k != "replay_hash"}
    second_rest = {k: v for k, v in second.items() if k != "replay_hash"}
    assert first_rest == second_rest


def test_replay_hash_changes_with_seed():
    """A different seed metadata must change replay_hash."""
    base = dict(state_dim=1, n_actions=2, observations=[[1.0], [2.0]], actions=[0])
    seed_zero = replay.run_replay(seed=0, **base)
    seed_other = replay.run_replay(seed=7, **base)
    assert seed_zero["seed"] == 0
    assert seed_other["seed"] == 7
    assert seed_zero["replay_hash"] != seed_other["replay_hash"]


def test_replay_hash_changes_with_observation():
    """A different observation vector must change replay_hash."""
    fixed = dict(state_dim=1, n_actions=2, seed=0, actions=[0])
    first = replay.run_replay(observations=[[1.0]], **fixed)
    second = replay.run_replay(observations=[[2.0]], **fixed)
    third = replay.run_replay(observations=[[-1.0]], **fixed)
    assert first["replay_hash"] != second["replay_hash"]
    assert first["replay_hash"] != third["replay_hash"]
    assert second["replay_hash"] != third["replay_hash"]


# --------------------------------------------------------------------------- #
# Negative observations through run_replay / main
# --------------------------------------------------------------------------- #

def test_run_replay_accepts_negative_observations():
    """run_replay must preserve negative observation values."""
    payload = replay.run_replay(state_dim=2, n_actions=2, seed=1,
                                observations=[[-1.5, -2.5], [0.0, 4.0]],
                                actions=[0, 1])
    assert payload["records"][0]["observation"] == [-1.5, -2.5]
    assert payload["records"][1]["observation"] == [0.0, 4.0]
    # Fresh ledger: every simulation overlay mean starts at zero, so each
    # issued prediction equals its observation until the overlay is updated.
    assert payload["records"][0]["prediction"] == [-1.5, -2.5]
    assert payload["records"][1]["prediction"] == [0.0, 4.0]
    # The simulated settlement value is observation + (action + 1) elementwise.
    assert payload["records"][1]["outcome"]["values"] == [2.0, 6.0]


def test_main_parses_negative_observation_tokens(capsys):
    """The CLI must accept a raw '-1.5,-2.5' token after --observation."""
    rc = replay.main(["--observation", "-1.5,-2.5",
                      "--observation", "3.0,4.0",
                      "--state-dim", "2",
                      "--action", "0",
                      "--seed", "3"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out != ""
    payload = json.loads(captured.out)
    assert payload["config"]["observation_count"] == 2
    assert payload["records"][0]["observation"] == [-1.5, -2.5]
    assert payload["records"][1]["observation"] == [3.0, 4.0]
    assert payload["seed"] == 3


def test_main_parses_negative_observation_inline_form(capsys):
    """The explicit '--observation=-1.0' form must also parse."""
    rc = replay.main(["--observation=-1.0,7.0", "--state-dim=2", "--action=1"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["records"][0]["observation"] == [-1.0, 7.0]
    assert payload["records"][0]["lifecycle_state"] == "SETTLED_SIM"


# --------------------------------------------------------------------------- #
# Fewer actions than observations: PENDING remainder + SETTLED_SIM step
# --------------------------------------------------------------------------- #

def test_action_fewer_than_observations_leaves_remaining_pending():
    """Missing actions keep later predictions PENDING; the actioned step
    settles as SETTLED_SIM."""
    payload = replay.run_replay(state_dim=1, n_actions=2, seed=0,
                                observations=[[1.0], [2.0], [3.0]], actions=[0])
    records = payload["records"]
    assert [record["step"] for record in records] == [1, 2, 3]
    assert payload["config"]["action_count"] == 1

    actioned = records[0]
    assert actioned["action"] == 0
    assert actioned["lifecycle_state"] == "SETTLED_SIM"
    assert actioned["outcome"] is not None
    assert actioned["outcome"]["raw_status"] == "INCONCLUSIVE"
    assert actioned["outcome"]["source_scope"] == "simulation"
    assert actioned["outcome"]["sim_only"] is True
    assert actioned["outcome"]["values"] == [2.0]
    assert actioned["settlement"] is not None
    assert actioned["settlement"]["disposition"]["effective_status"] == "SETTLED_SIM"

    for record in records[1:]:
        assert record["action"] is None
        assert record["lifecycle_state"] == "PENDING"
        assert record["outcome"] is None
        assert record["settlement"] is None
        assert record["prediction"] == record["observation"]

    summary = payload["ledger_summary"]
    assert len(summary["views"]["pending"]) == 2
    assert len(summary["views"]["history"]) == 1
    assert summary["views"]["history"][0]["lifecycle_state"] == "SETTLED_SIM"
    assert summary["views"]["runtime_stats"]["pending_count"] == 2
    assert summary["views"]["runtime_stats"]["history_count"] == 1


def test_all_actions_supplied_settle_every_step():
    """With one action per observation every record is SETTLED_SIM."""
    payload = replay.run_replay(state_dim=1, n_actions=3, seed=0,
                                observations=[[1.0], [2.0]], actions=[2, 1])
    assert [record["lifecycle_state"] for record in payload["records"]] == [
        "SETTLED_SIM", "SETTLED_SIM"
    ]
    summary = payload["ledger_summary"]
    assert len(summary["views"]["pending"]) == 0
    assert len(summary["views"]["history"]) == 2


# --------------------------------------------------------------------------- #
# Top-level payload and ledger_summary contract
# --------------------------------------------------------------------------- #

def test_top_level_fields_and_ledger_summary_are_present():
    """The payload carries the documented top-level fields and a full
    ledger_summary with correct sim_only / source_scope values."""
    payload = replay.run_replay(state_dim=2, n_actions=3, seed=0,
                                observations=[[1.0, 2.0]], actions=[0])
    assert set(payload) == {
        "schema_version", "source_scope", "sim_only", "seed", "config",
        "records", "ledger_summary", "replay_hash",
    }
    assert payload["schema_version"] == replay.SCHEMA_VERSION
    assert payload["schema_version"] == "p1-ledger-replay-v1"
    assert payload["source_scope"] == replay.SOURCE_SCOPE
    assert payload["source_scope"] == "simulation"
    assert payload["sim_only"] is True

    assert set(payload["config"]) == {
        "state_dim", "n_actions", "journal_limit", "generation_id",
        "environment_id", "observation_count", "action_count",
    }
    assert payload["config"]["state_dim"] == 2
    assert payload["config"]["n_actions"] == 3
    assert payload["config"]["observation_count"] == 1
    assert payload["config"]["action_count"] == 1

    summary = payload["ledger_summary"]
    assert set(summary) == {"entries", "journal", "fast_state",
                            "ledger_state", "views"}
    assert set(summary["views"]) == {
        "pending", "history", "terminal", "cancelled", "expired",
        "runtime_stats",
    }
    assert summary["views"]["runtime_stats"]["journal_count"] >= 2
    assert summary["views"]["terminal"][0]["lifecycle_state"] == "SETTLED_SIM"
    assert summary["views"]["cancelled"] == []
    assert summary["views"]["expired"] == []


def test_all_credit_values_are_zero():
    """Every 'credit' field anywhere in the payload must be numeric zero."""
    payload = replay.run_replay(state_dim=2, n_actions=3, seed=5,
                                observations=[[-1.0, 0.5], [-2.0, 1.5]],
                                actions=[1, 2])
    stack = [payload]
    credit_hits = 0
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "credit":
                    credit_hits += 1
                    assert not isinstance(value, bool)
                    assert value == 0
                else:
                    stack.append(value)
        elif isinstance(node, list):
            stack.extend(node)
    assert credit_hits >= 3  # runtime_stats + each settlement effect journal row


# --------------------------------------------------------------------------- #
# Rejections: exit code 2 + fixed stderr prefix
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("argv", [
    (["--observation", "1.0,2.0"]),                      # wrong dimension (state_dim=1)
    (["--observation", "1.0", "--action", "0", "--action", "1"]),  # 2 actions > 1 observation
    (["--observation", "nan"]),                          # non-finite
    (["--observation", "inf"]),                          # non-finite
    (["--observation", "-inf"]),                         # non-finite
    (["--state-dim", "0", "--observation", "1.0"]),      # invalid state_dim
    (["--n-actions", "0", "--observation", "1.0"]),      # invalid n_actions
])
def test_cli_rejection_returns_two_with_fixed_prefix(capsys, argv):
    """Invalid input must exit 2, write nothing to stdout, and prefix stderr
    with the fixed rejection line."""
    rc = replay.main(argv)
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err.startswith(REJECTION_PREFIX)
    detail = captured.err[len(REJECTION_PREFIX):]
    assert detail.strip() != ""


def test_cli_reject_wrong_dimension_message(capsys):
    rc = replay.main(["--observation", "1.0,2.0"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.startswith(REJECTION_PREFIX)
    assert "dimension mismatch" in captured.err


def test_cli_reject_excess_actions_message(capsys):
    rc = replay.main(["--observation", "1.0", "--action", "0", "--action", "1"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.startswith(REJECTION_PREFIX)
    assert "exceeds observation count" in captured.err


def test_cli_reject_non_finite_message(capsys):
    rc = replay.main(["--observation", "1.0,nan"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.startswith(REJECTION_PREFIX)
    assert "not a finite float" in captured.err


def test_run_replay_rejects_excess_actions():
    with pytest.raises(LedgerValidationError, match="exceeds observation count"):
        replay.run_replay(state_dim=1, n_actions=2, seed=0,
                          observations=[[1.0]], actions=[0, 1])


def test_run_replay_rejects_dimension_mismatch():
    with pytest.raises(LedgerValidationError, match="dimension mismatch"):
        replay.run_replay(state_dim=1, n_actions=2, seed=0,
                          observations=[[1.0, 2.0]], actions=[])


def test_run_replay_rejects_invalid_state_dim():
    with pytest.raises(LedgerValidationError, match="state_dim must be >= 1"):
        replay.run_replay(state_dim=0, n_actions=2, seed=0,
                          observations=[[1.0]], actions=[])


def test_run_replay_rejects_invalid_n_actions():
    with pytest.raises(LedgerValidationError, match="n_actions must be >= 1"):
        replay.run_replay(state_dim=1, n_actions=0, seed=0,
                          observations=[[1.0]], actions=[])


def test_run_replay_rejects_non_finite_observation():
    with pytest.raises(LedgerValidationError):
        replay.run_replay(state_dim=1, n_actions=2, seed=0,
                          observations=[[float("nan")]], actions=[])


# --------------------------------------------------------------------------- #
# --output file matches stdout
# --------------------------------------------------------------------------- #

def test_output_file_matches_stdout_json(tmp_path, capsys):
    """The written output file must contain exactly the canonical JSON that is
    also written to stdout."""
    out_path = tmp_path / "replay.json"
    argv = ["--observation", "-1.0,-2.0", "--observation", "3.0,4.0",
            "--state-dim", "2", "--action", "0", "--action", "1",
            "--seed", "9", "--output", str(out_path)]
    rc = replay.main(argv)
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert captured.out != ""
    assert out_path.is_file()

    file_text = out_path.read_text(encoding="utf-8")
    assert file_text == captured.out
    assert file_text.endswith("\n")
    stdout_payload = json.loads(captured.out)
    file_payload = json.loads(file_text)
    assert stdout_payload == file_payload
    assert stdout_payload["seed"] == 9

    canonical = json.dumps(stdout_payload, ensure_ascii=False, sort_keys=True,
                           indent=2, allow_nan=False) + "\n"
    assert captured.out == canonical


def test_cli_result_matches_run_replay_direct(capsys):
    """The CLI and a direct run_replay call must produce identical payloads."""
    argv = ["--observation", "-1.0", "--observation", "2.0",
            "--state-dim", "1", "--n-actions", "3", "--action", "2", "--seed", "4"]
    rc = replay.main(argv)
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    expected = replay.run_replay(state_dim=1, n_actions=3, seed=4,
                                 observations=[[-1.0], [2.0]], actions=[2])
    assert payload == expected


def test_output_file_reject_unwritable_path(capsys):
    """An unwritable --output path is rejected with code 2 and the prefix."""
    rc = replay.main(["--observation", "1.0", "--output", "Z:/no/such/dir/out.json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err.startswith(REJECTION_PREFIX)
    assert "cannot write output" in captured.err