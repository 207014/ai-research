"""What `DepthController` promises, and what calibrating it must not have broken.

The defaults on this class were recalibrated on 2026-10-18 against frozen
clean-Chinese held-out data (see the class docstring and
`tools/calibrate_depth_control.py`).  Calibrating a threshold is not a licence
to change anything else, so these tests pin three separate things:

  * the class is unchanged apart from the three constants -- the decision
    function itself is pinned against thresholds passed explicitly, so a
    regression in `observe` cannot hide behind a moved default;
  * the `min_ticks` floor still holds, including the fact that `observe`
    REFUSES a tick below it rather than quietly tolerating one;
  * the three stop reasons stay distinguishable, because "converged" and "out of
    budget" are different facts about the burst and a caller has to be able to
    tell them apart.

The last test is the one that matters most for the calibration's own honesty:
the evidence a converged readout carries is a statement about how peaked and how
still the answer is, never about whether it is right.

The measured artifact itself is pinned too: the numbers in the class docstring
come out of `eval/depth_control/calibration_step*.json`, and the test that reads
it fails if the class defaults drift away from what the measurement actually
recommended.  A hand-set number wearing a measured number's clothes is the exact
failure this instrument already lived through once, in the ruler that sat unused
for 590k updates.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from brain3.depth_control import DepthController
from tools.calibrate_depth_control import CALIBRATED, simulate

CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "eval" / "depth_control"


def latest_calibration():
    """The newest recorded calibration, or skip when no artifact is present.

    Ordered by the step the run actually measured, not by filename: a step count
    that crosses seven digits sorts backwards as text, and "the newest reading"
    that silently means "the alphabetically last reading" is exactly the kind of
    quiet wrong answer this project keeps paying for.
    """
    readings = []
    for path in CALIBRATION_DIR.glob("calibration_step*.json"):
        reading = json.loads(path.read_text(encoding="utf-8"))
        readings.append((int(reading["checkpoint_step"]), reading))
    if not readings:
        pytest.skip(f"no calibration artifact in {CALIBRATION_DIR}")
    return max(readings, key=lambda item: item[0])[1]


CONFIDENT = torch.tensor([9.0, 1.0, 0.0, -1.0])
FLAT = torch.tensor([1.0, 0.9, 0.8, 0.7])
# Top-1 probability ~0.40 with a top1-top2 margin of 0.60: readable evidence,
# but nowhere near the old 0.92 / 3.0 gate and comfortably inside the calibrated
# 0.02 / 0.5 one.  This is the band the recalibration actually moved.
READABLE = torch.tensor([1.0, 0.4, 0.3, 0.2])


def read_out(row):
    """(probability, top1-top2 margin) exactly as `observe` computes them."""
    best = torch.topk(row, k=2)
    probability = float(torch.exp(best.values[0] - torch.logsumexp(row, dim=-1)))
    return probability, float(best.values[0] - best.values[1])


# --------------------------------------------------------------- defaults


def test_calibrated_defaults_are_the_documented_ones():
    """The numbers on the constructor are the measured ones, not round guesses."""
    parameters = inspect.signature(DepthController.__init__).parameters
    assert parameters["certainty"].default == pytest.approx(0.02)
    assert parameters["logit_margin"].default == pytest.approx(0.5)
    assert parameters["stable_steps"].default == 2
    # Budgets and the tick floor were never under calibration.
    assert parameters["min_ticks"].default == 1
    assert parameters["max_ticks"].default == 8


def test_defaults_stay_overridable():
    """Calibration set defaults; it did not remove the owner's choices."""
    tight = DepthController(certainty=0.92, logit_margin=3.0, stable_steps=2)
    assert (tight.certainty, tight.logit_margin, tight.stable_steps) == (0.92, 3.0, 2)
    custom = DepthController(min_ticks=2, max_ticks=16, certainty=0.2,
                             logit_margin=1.0, stable_steps=3)
    assert (custom.min_ticks, custom.max_ticks) == (2, 16)
    assert (custom.certainty, custom.logit_margin, custom.stable_steps) == (0.2, 1.0, 3)


# ------------------------------------------------- behaviour is threshold-only


def test_behaviour_is_unchanged_apart_from_the_defaults():
    """Same thresholds in, same decisions out: only the constants moved.

    Every case below drives the class through the old hand-set thresholds and
    through the new ones and compares against a hand-written expectation, so a
    change to the decision function fails here even if it is accompanied by a
    plausible-looking default.
    """
    def burst(thresholds, stream):
        controller = DepthController(**thresholds)
        verdicts = []
        for tick, row in enumerate(stream, start=1):
            verdict = controller.observe(row, tick)
            verdicts.append(verdict)
            if verdict.stop:
                break
        return verdicts

    old = dict(min_ticks=1, max_ticks=8, certainty=0.92, logit_margin=3.0, stable_steps=2)
    new = dict(min_ticks=1, max_ticks=8, certainty=0.02, logit_margin=0.5, stable_steps=2)

    # A confident, still readout stops on the second identical tick.
    still = [CONFIDENT, CONFIDENT]
    verdicts = burst(old, still)
    assert [v.reason for v in verdicts] == ["continue_uncertain_or_unstable",
                                            "confident_stable_readout"]
    assert verdicts[-1].stable_predictions == 2

    # Under the old thresholds the same stream is just as convergent: the
    # decision function does not care which constants it was handed.
    assert [v.reason for v in burst(new, still)] == [v.reason for v in verdicts]

    # An ambiguous but unmoving readout: not converged under the old
    # thresholds, converged under the new ones.  This is the whole point of the
    # recalibration -- and the same class call, unchanged.
    ambiguous = [READABLE, READABLE, READABLE]
    probability, margin = read_out(READABLE)
    assert 0.02 <= probability < 0.92 and 0.5 <= margin < 3.0
    assert [v.reason for v in burst(old, ambiguous)] == ["continue_uncertain_or_unstable"] * 3
    new_ambiguous = burst(new, ambiguous)
    assert new_ambiguous[-1].reason == "confident_stable_readout"
    assert new_ambiguous[-1].probability == pytest.approx(probability)


def test_a_moving_argmax_never_counts_as_stable():
    """Stability means the SAME token, not merely a similar distribution."""
    moving = [CONFIDENT, torch.tensor([0.0, 9.0, 0.0, -1.0]),
              torch.tensor([0.0, 0.0, 9.0, -1.0])]
    controller = DepthController(min_ticks=1, max_ticks=8, certainty=0.02,
                                 logit_margin=0.5, stable_steps=2)
    verdicts = [controller.observe(row, tick) for tick, row in enumerate(moving, 1)]
    assert [v.stable_predictions for v in verdicts] == [1, 1, 1]
    assert all(not v.stop for v in verdicts)


# ------------------------------------------------------------- min_ticks floor


def test_the_stop_decision_cannot_fire_below_min_ticks():
    """A readout that is maximally converged still does not stop early."""
    controller = DepthController(min_ticks=3, max_ticks=8, certainty=0.02,
                                 logit_margin=0.5, stable_steps=2)
    # observe() refuses ticks below min_ticks outright, so drive it the only way
    # the class permits and confirm that even a perfect readout does not stop at
    # the first permitted tick.
    for tick in (1, 2):
        with pytest.raises(ValueError, match="tick outside bounded burst"):
            controller.observe(CONFIDENT, tick)
    verdict = controller.observe(CONFIDENT, 3)
    assert verdict.ticks == 3
    assert not verdict.stop
    assert verdict.reason == "continue_uncertain_or_unstable"
    verdict = controller.observe(CONFIDENT, 4)
    assert verdict.stop and verdict.reason == "confident_stable_readout"
    assert verdict.ticks == 4


def test_min_ticks_beyond_the_budget_is_rejected():
    for kwargs in ({"min_ticks": 0}, {"min_ticks": 9, "max_ticks": 8},
                   {"min_ticks": 1, "max_ticks": 129}):
        with pytest.raises(ValueError, match="invalid 1..128 thinking budget"):
            DepthController(**kwargs)


def test_calibration_simulator_honours_the_same_floor():
    """The offline replay used for calibration cannot stop below min_ticks."""
    series = {
        "ce": np.zeros((4, 6)), "prob": np.ones((4, 6)), "margin": np.ones((4, 6)),
        "argmax": np.zeros((4, 6), dtype=np.int64),
    }
    # Everything would converge on every tick; only the floor holds it back.
    row = simulate(series, certainty=0.02, logit_margin=0.5, stable_steps=1,
                   max_ticks=5, min_ticks=4)
    assert row["_stop_depth"].min() >= 4
    assert set(row["_stop_depth"]) == {4}
    assert row["reason_counts"] == {"confident_stable_readout": 4, "budget": 0}

    # And when the floor leaves no room to converge, every burst reports budget.
    stuck = simulate(series, certainty=0.02, logit_margin=0.5, stable_steps=1,
                     max_ticks=3, min_ticks=3)
    assert set(stuck["_stop_depth"]) == {3}
    assert stuck["reason_counts"] == {"confident_stable_readout": 0, "budget": 4}


# ------------------------------------------------------- the three stop reasons


def test_the_three_stop_reasons_stay_distinguishable():
    reasons = set()
    controller = DepthController(min_ticks=1, max_ticks=4, certainty=0.02,
                                 logit_margin=0.5, stable_steps=2)
    first = controller.observe(FLAT, 1)
    second = controller.observe(FLAT, 2)
    assert first.reason == second.reason == "continue_uncertain_or_unstable"
    assert not first.stop and not second.stop
    reasons.add(first.reason)

    converged = DepthController(min_ticks=1, max_ticks=4, certainty=0.02,
                                logit_margin=0.5, stable_steps=1)
    reasons.add(converged.observe(CONFIDENT, 1).reason)

    # certainty 1.0 is the strictest value the class accepts and no readout ever
    # reaches it, so this burst can only ever end on the budget.
    exhausted = DepthController(min_ticks=1, max_ticks=2, certainty=1.0,
                                logit_margin=1e30, stable_steps=99)
    exhausted.observe(CONFIDENT, 1)
    reasons.add(exhausted.observe(CONFIDENT, 2).reason)

    assert reasons == {"continue_uncertain_or_unstable",
                       "confident_stable_readout", "budget"}


def test_budget_outranks_convergence_at_the_last_tick():
    """At max_ticks the answer is "budget" even if the readout has converged.

    The controller checks the budget first.  This is why a caller can tell
    "I settled" from "I ran out of room", and it is the distinction that lets a
    caller decide to call again rather than to report an answer.
    """
    controller = DepthController(min_ticks=1, max_ticks=3, certainty=0.02,
                                 logit_margin=0.5, stable_steps=1)
    last = controller.observe(CONFIDENT, 3)
    assert last.stop
    assert last.reason == "budget"
    assert last.ticks == 3


# ------------------------------------------------------------ guard behaviour


@pytest.mark.parametrize("min_ticks,max_ticks,tick", [
    (1, 8, 0), (1, 8, 9), (3, 8, 1), (3, 8, 2), (3, 8, 9), (1, 2, 3),
])
def test_out_of_burst_ticks_are_refused(min_ticks, max_ticks, tick):
    controller = DepthController(min_ticks=min_ticks, max_ticks=max_ticks)
    with pytest.raises(ValueError, match="tick outside bounded burst"):
        controller.observe(CONFIDENT, tick)


def test_a_single_token_vocabulary_is_refused():
    with pytest.raises(ValueError, match="one vocabulary-logit vector"):
        DepthController().observe(torch.tensor([1.0]), 1)


def test_nonfinite_readouts_are_refused_rather_than_scored():
    for bad in (float("nan"), float("inf"), -float("inf")):
        row = CONFIDENT.clone()
        row[2] = bad
        with pytest.raises(ValueError, match="nonfinite readout"):
            DepthController().observe(row, 1)


def test_batched_readout_requires_exactly_one_subject():
    with pytest.raises(ValueError, match="single-subject readout required"):
        DepthController().observe(torch.zeros(2, 4), 1)


@pytest.mark.parametrize("kwargs", [
    {"certainty": 0.0}, {"certainty": 1.5}, {"logit_margin": -1.0},
    {"logit_margin": float("nan")}, {"stable_steps": 0},
])
def test_invalid_thresholds_are_refused(kwargs):
    with pytest.raises(ValueError):
        DepthController(**kwargs)


# --------------------------------------------------- convergence != benefit


def test_a_confident_stable_readout_can_be_wrong_and_nothing_notices():
    """The failure this class cannot detect, pinned as an executable claim.

    A confidently peaked, perfectly stable readout that is simply the wrong
    token passes every gate the class has.  The calibration cannot fix this and
    must not be read as if it had: `DepthController` is a convergence
    measurement, and the docstring's 16-tick-vs-1-tick held-out numbers are the
    reason the distinction has to stay visible.
    """
    wrong = torch.tensor([9.0, 0.0, 0.0, 0.0])   # peak is wrong; nothing says so
    controller = DepthController(min_ticks=1, max_ticks=8, certainty=0.02,
                                 logit_margin=0.5, stable_steps=2)
    first = controller.observe(wrong, 1)
    second = controller.observe(wrong, 2)
    assert second.stop
    assert second.reason == "confident_stable_readout"
    assert second.probability > 0.9 and second.top2_logit_margin > 3.0
    assert second.stable_predictions >= 2
    # The decision carries no correctness claim, and says so in its own output.
    assert set(vars(first)) == {"stop", "reason", "ticks", "predicted_token",
                                "probability", "top2_logit_margin",
                                "stable_predictions"}


# ------------------------------------------------- the measured artifact


def test_class_defaults_are_the_triple_the_calibration_produced():
    """A hand-edited default must not keep a measured label.

    Pinned against the tool's recorded constant rather than against the output
    JSON, because `eval/` is not version-controlled and a checkout without a
    measurement would otherwise skip exactly the check that matters most.  The
    artifact-backed tests below do the same comparison against the real numbers
    whenever the readings are present.
    """
    parameters = inspect.signature(DepthController.__init__).parameters
    assert parameters["certainty"].default == pytest.approx(CALIBRATED[0])
    assert parameters["logit_margin"].default == pytest.approx(CALIBRATED[1])
    assert parameters["stable_steps"].default == CALIBRATED[2]


def test_class_defaults_are_the_triple_the_measurement_recommended():
    """The same pin, against a real recorded run rather than the constant."""
    parameters = inspect.signature(DepthController.__init__).parameters
    calibrated = latest_calibration()["stop_policy_tradeoff"]["calibrated_defaults"]
    assert calibrated["certainty"] == pytest.approx(parameters["certainty"].default)
    assert calibrated["logit_margin"] == pytest.approx(parameters["logit_margin"].default)
    assert calibrated["stable_steps"] == parameters["stable_steps"].default
    assert calibrated["max_ticks"] == parameters["max_ticks"].default


def test_the_measurement_really_shows_convergence_is_not_benefit():
    """The docstring's hard caveat is backed by the artifact, not by prose.

    If a future checkpoint ever made the deep readout genuinely better, this
    would fail -- and that failure would be the point: the caveat would have
    stopped being true and would have to be rewritten with evidence.
    """
    reading = latest_calibration()
    curve = {row["ticks"]: row["ce"] for row in reading["depth_ce_curve"]}
    deepest = max(curve)
    assert curve[deepest] - curve[1] > 0.2, (
        "the 16-tick readout is no longer far worse than the 1-tick readout; "
        "the docstring caveat has to be re-measured and rewritten")
    assert reading["cliff"]["ladder"]["ticks"] == deepest


def test_the_old_hand_set_gate_was_unreachable_on_held_out_text():
    """Why the defaults moved: 0.92 / 3.0 almost never opened."""
    gate = latest_calibration()["signals"]["hand_set_gate"]
    assert gate["fraction_of_ticks_where_both_signal_tests_pass"] < 0.05
    assert gate["certainty"] == 0.92 and gate["logit_margin"] == 3.0
    hand_set = latest_calibration()["stop_policy_tradeoff"]["baselines"][
        "hand_set_defaults_0.92_3.0_2"]["8"]
    assert hand_set["ran_out_of_budget"] > 0.9      # so it saved essentially nothing


def test_the_recommended_policy_lands_near_the_best_depth_it_measured():
    """The objective the calibration claims, checked against its own numbers."""
    trade = latest_calibration()["stop_policy_tradeoff"]
    shipped = trade["calibrated_defaults"]["metrics"]
    best_possible = trade["baselines"]["always_stop_at_1_tick"]["mean_ce_at_stop"]
    assert shipped["mean_ce_at_stop"] - best_possible < 0.06
    # ...and it actually stops early, which is the whole point of the seam.
    assert shipped["ran_out_of_budget"] < 0.5
    assert shipped["mean_stop_depth"] < 8
