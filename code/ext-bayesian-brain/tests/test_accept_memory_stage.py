from tools.accept_memory_stage import acceptance_verdict


def _payload(gain_off, gain_shuffled, leaks=0, probes=64):
    return {"normal_gain_vs_off_ce": gain_off,
            "normal_gain_vs_shuffled_ce": gain_shuffled,
            "future_leaks": leaks, "probes": probes}


def test_acceptance_passes_only_when_recall_wins_on_both_splits():
    verdict = acceptance_verdict(_payload(0.03, 0.02), _payload(0.02, 0.01))
    assert verdict["passed"] is True
    assert verdict["splits"]["development"]["checks"]["normal_beats_off"] is True


def test_acceptance_fails_when_shuffled_wins_or_leaks():
    assert acceptance_verdict(_payload(0.03, -0.01), _payload(0.03, 0.02))["passed"] is False
    assert acceptance_verdict(_payload(0.03, 0.02), _payload(0.03, 0.02, leaks=1))["passed"] is False
    assert acceptance_verdict(_payload(-0.01, 0.02), _payload(0.03, 0.02))["passed"] is False


def test_acceptance_fails_without_probes():
    assert acceptance_verdict(_payload(0.03, 0.02, probes=0), _payload(0.03, 0.02))["passed"] is False
