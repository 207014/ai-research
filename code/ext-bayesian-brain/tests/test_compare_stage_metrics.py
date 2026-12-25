from tools.compare_stage_metrics import compare


def _metrics(accuracy, ce):
    return {"overall_accuracy": accuracy}, {"ce": ce}


def test_comparison_passes_within_both_tolerances():
    comp_before, _ = _metrics(0.5068, 0.0)
    comp_after, _ = _metrics(0.5000, 0.0)
    _, clean_before = _metrics(0.0, 7.400)
    _, clean_after = _metrics(0.0, 7.405)
    result = compare(comp_before, comp_after, clean_before, clean_after,
                     {"passed": True})
    assert result["passed"] is True
    assert abs(result["competency_accuracy_drop"] - 0.0068) < 1e-9


def test_comparison_fails_on_regression_or_missing_acceptance():
    comp_before, _ = _metrics(0.51, 0.0)
    comp_after, _ = _metrics(0.47, 0.0)          # drop 0.04 > 0.02
    _, clean_before = _metrics(0.0, 7.40)
    _, clean_after = _metrics(0.0, 7.43)         # +0.03 > 0.01
    result = compare(comp_before, comp_after, clean_before, clean_after,
                     {"passed": False})
    assert result["passed"] is False
    assert result["checks"]["competency_not_regressed"] is False
    assert result["checks"]["language_not_regressed"] is False
    assert result["checks"]["memory_stage_accepted"] is False
