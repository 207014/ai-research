"""The sandbox has to be a replica, or everything it says is about itself.

A sandbox that re-implements the objective it is testing cannot catch a bug in
that objective -- and the whole reason this one exists is that three separate
measuring instruments turned out to be measuring the wrong thing.  These tests
pin the two properties that make its verdict mean anything: it borrows the
production code rather than copying it, and it refuses to name a conclusion when
its control arm did not reproduce the failure it was built to reproduce.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(ROOT / "tools")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from binding_sandbox import SANDBOX_CONFIG, sandbox_verdict  # noqa: E402


def _arm(cross_accuracy: float, *, chance: float = 0.3049, items: int = 79):
    cross = {"binding_accuracy": cross_accuracy, "chance": chance, "items": items,
             "above_chance": (cross_accuracy - chance) > 0.1036,
             "z_against_chance": round((cross_accuracy - chance) / 0.0518, 3)}
    return {"scores": {"trained": {"above_chance": True},
                       "resampled": {"above_chance": True},
                       "different_generator": cross},
            "verdict": "x"}


def test_the_frozen_arm_is_a_control_and_an_invalid_one_stops_everything():
    """Arm B exists to prove the sandbox reproduces production's failure.

    If the frozen seventy-nine does not fail here, the sandbox is not a replica
    and arm A's number says nothing about production.  That has to be reported
    first rather than assumed, which is why it is the first branch.
    """
    both_good = {"A_unbounded": _arm(0.70), "B_frozen79": _arm(0.70)}
    verdict = sandbox_verdict(both_good)
    # Both arms transferring is *also* an invalid replica: production measured the
    # frozen seventy-nine not transferring, so a sandbox where it does is measuring
    # something else.  An earlier version let this fall through to `ambiguous`.
    assert verdict["name"] == "sandbox_invalid", verdict
    assert "TRANSFERRED" in verdict["why"]

    broken = {"A_unbounded": _arm(0.70),
              "B_frozen79": {"scores": {"trained": {"above_chance": False}}}}
    assert sandbox_verdict(broken)["name"] == "sandbox_invalid"


def test_unbounded_transfer_with_a_frozen_failure_names_the_supply_as_the_defect():
    verdict = sandbox_verdict({"A_unbounded": _arm(0.70), "B_frozen79": _arm(0.20)})
    assert verdict["name"] == "the_supply_was_the_defect", verdict
    # And it must say what to do, because the whole question was whether to
    # retrain from scratch.
    assert "retrain" in verdict["action"]


def test_neither_arm_transferring_does_not_license_a_retrain():
    """The verdict this experiment exists to avoid.

    "Both arms failed" is not evidence that the weights are bad.  A from-scratch
    retrain of the same design reproduces the same failure, so the honest action
    is to change the objective or the addressing -- and that invalidates the
    weights by itself, with no need to spend four days proving it again.
    """
    verdict = sandbox_verdict({"A_unbounded": _arm(0.20), "B_frozen79": _arm(0.24)})
    assert verdict["name"] == "not_the_supply", verdict
    assert "does not follow" in verdict["why"]


def test_the_ambiguous_branch_is_reachable_only_when_the_control_really_failed():
    """Arm A inside the noise while arm B fails: that is the interesting null."""
    verdict = sandbox_verdict({"A_unbounded": _arm(0.36), "B_frozen79": _arm(0.20)})
    assert verdict["name"] == "not_the_supply", verdict


def test_the_sandbox_imports_the_production_objective_and_holdouts():
    """Not a copy.  A copied objective would test the copy."""
    import binding_sandbox

    source = Path(binding_sandbox.__file__).read_text(encoding="utf-8")
    for imported in ("from brain3.binding_train import",
                     "from brain3.binding_supply import BindingSupply",
                     "import binding_holdout as bh",
                     "from brain3.binding_holdout_other import"):
        assert imported in source, imported
    # And it must go through the same gate production uses, not its own idea of it.
    assert "require_scorable" in source
    assert "verdict_for" in source and "z_against_chance" in source


def test_the_sandbox_config_keeps_the_identity_bypass_that_production_has():
    """The address metric is only comparable to production's 0.96 with it on.

    `context_identity_bypass` is the setting under which the encoder can lean on
    token identity instead of addressing, and it is exactly what the architecture
    doc blames for the ~4% separation.  Turning it off in the sandbox would
    measure a model production never had.
    """
    assert SANDBOX_CONFIG["context_identity_bypass"] is True
    # And it is the current architecture, not the 2026-10-11 one, because that
    # one's base checkpoint is no longer in the archive.
    assert SANDBOX_CONFIG["dim"] == 160
    assert SANDBOX_CONFIG["vocab_size"] == 32000
    assert SANDBOX_CONFIG["cognitive_expansion_blocks"] == 2
