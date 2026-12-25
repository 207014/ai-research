"""Canonical continuous ThinkState acceptance (A-E)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from brain3.local_error_division import (
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)

INPUT = 8
OUTPUT = 4
STATE = 4
CELLS = 16
INIT = 8


def make_field() -> DivisionLocalErrorField:
    return DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=INPUT, output_dim=OUTPUT, context_dim=2,
        n_cells=CELLS, n_cells_init=INIT, state_dim=STATE,
        activation_eta=0.0,
        continuous_time=True, continuous_dt=0.1,
        continuous_tau_input=1.0, continuous_tau_hidden=0.1,
        conductance_synapse=True, conductance_tau=0.5,
        sparse_readout=False, sparse_history=8,
        sparse_dim=32, sparse_k=8,
        dense_current_readout=True,
        max_weight=200.0,
        seed=7))


def main() -> int:
    field = make_field()
    # Explicit canonical structural scale; class defaults unchanged.
    field.W_c *= 28.0
    field.Q *= 3200.0
    x = torch.zeros(INPUT); x[1] = 1.0
    y = torch.zeros(OUTPUT); y[0] = 1.0
    checks: dict[str, bool] = {}

    # C. observe -> think -> advance is one timeline.
    ticks0 = field.thought_ticks
    field.observe(x, y)
    field.think(2)
    field.advance(x)
    checks["C_timeline"] = field.thought_ticks == ticks0 + 1 + 2 + 1

    # A. think continuity, weights frozen, state evolves, no reset.
    weights = {k: getattr(field, k).clone()
               for k in ("W", "R", "G", "Q", "sparse_W")}
    h0 = field.H_prev.clone()
    hist0 = field.history.clone()
    ticks_a = field.thought_ticks
    out = field.think(3)
    checks["A_ticks"] = field.thought_ticks == ticks_a + 3
    checks["A_weights_frozen"] = all(
        torch.equal(getattr(field, k), v) for k, v in weights.items())
    checks["A_h_changed"] = not torch.equal(field.H_prev, h0)
    checks["A_history_changed"] = not torch.equal(field.history, hist0)
    checks["A_finite"] = bool(torch.isfinite(out).all()
                              and torch.isfinite(field.H_prev).all())
    checks["A_not_reset"] = int(field.thought_ticks) > 0

    # B. checkpoint continuity.
    field.think(2)
    before = {
        "H_prev": field.H_prev.clone(),
        "history": field.history.clone(),
        "thought_ticks": field.thought_ticks,
        "g_syn": field.g_syn.clone(),
        "V_cond": field.V_cond.clone(),
    }
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        path = Path(tmp.name)
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    path.unlink(missing_ok=True)
    checks["B_state_equal"] = (
        torch.equal(loaded.H_prev, before["H_prev"])
        and torch.equal(loaded.history, before["history"])
        and loaded.thought_ticks == before["thought_ticks"]
        and torch.equal(loaded.g_syn, before["g_syn"])
        and torch.equal(loaded.V_cond, before["V_cond"]))
    out_a = field.think(1)
    out_b = loaded.think(1)
    checks["B_output_equal"] = torch.allclose(out_a, out_b, atol=1e-6)
    checks["B_next_state_equal"] = (
        torch.equal(field.H_prev, loaded.H_prev)
        and field.thought_ticks == loaded.thought_ticks)

    # D. three turns, no reset.
    field = make_field()
    # Explicit canonical structural scale; class defaults unchanged.
    field.W_c *= 28.0
    field.Q *= 3200.0
    starts = []
    for turn in range(3):
        h_before = field.H_prev.clone()
        field.advance(torch.roll(x, turn))
        field.think(3)
        starts.append({
            "turn": turn,
            "ticks": field.thought_ticks,
            "h_changed": not torch.equal(field.H_prev, h_before),
        })
    checks["D_ticks_monotone"] = all(
        starts[i]["ticks"] < starts[i + 1]["ticks"]
        for i in range(len(starts) - 1))
    checks["D_h_changed_each"] = all(s["h_changed"] for s in starts)
    checks["D_no_reset"] = field.thought_ticks >= 3 * 3

    # E. freeze/resume exact.
    before = field.snapshot_thought()
    field.freeze_thought()
    field.resume_thought()
    after = field.snapshot_thought()
    checks["E_freeze_equal"] = all(
        torch.equal(before[k], after[k]) for k in before)

    passed = all(checks.values())
    print(json.dumps({"checks": checks, "passed": passed},
                     ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

