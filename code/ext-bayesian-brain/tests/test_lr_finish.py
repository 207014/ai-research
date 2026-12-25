import pytest

from brain3.pretraining_policy import finishing_lr_multiplier


def test_without_finish_the_multiplier_is_one():
    assert finishing_lr_multiplier({}, 0) == 1.0
    assert finishing_lr_multiplier({"lr_finish": None}, 123) == 1.0


def test_it_decays_linearly_and_holds_the_floor():
    plan = {"lr_finish": {"updates": 100, "floor_fraction": 0.3}}
    assert finishing_lr_multiplier(plan, 0) == pytest.approx(1.0)
    assert finishing_lr_multiplier(plan, 25) == pytest.approx(0.75)
    assert finishing_lr_multiplier(plan, 50) == pytest.approx(0.5)
    assert finishing_lr_multiplier(plan, 75) == pytest.approx(0.3)  # floor wins
    assert finishing_lr_multiplier(plan, 100) == pytest.approx(0.3)
    assert finishing_lr_multiplier(plan, 5000) == pytest.approx(0.3)


def test_floor_defaults_to_thirty_percent():
    plan = {"lr_finish": {"updates": 10}}
    assert finishing_lr_multiplier(plan, 10) == pytest.approx(0.3)
