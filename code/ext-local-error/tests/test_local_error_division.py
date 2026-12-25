"""Tests for v3 mass-based division growth."""
from __future__ import annotations

import torch

from brain3.local_error_division import (
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)


def _field(**kwargs) -> DivisionLocalErrorField:
    kwargs.setdefault("activation_eta", 0.0)
    cfg = DivisionLocalErrorConfig(
        input_dim=8, output_dim=4, n_cells=96, n_cells_init=32,
        state_dim=4, context_dim=2, **kwargs)
    return DivisionLocalErrorField(cfg)


def _train_static(field, mapping, steps=300, seed=3):
    gen = torch.Generator().manual_seed(seed)
    correct = 0
    for _ in range(steps):
        k = int(torch.randint(0, field.cfg.input_dim, (1,), generator=gen))
        x = torch.zeros(field.cfg.input_dim); x[k] = 1.0
        y = torch.zeros(field.cfg.output_dim); y[mapping[k]] = 1.0
        correct += int(int(torch.argmax(field.forward(x))) == mapping[k])
        field.observe(x, y)
    return correct / steps


def test_v3_learns_static_association():
    field = _field()
    mapping = {i: i % field.cfg.output_dim for i in range(field.cfg.input_dim)}
    assert _train_static(field, mapping) > 0.85


def test_v3_mass_division_inherits_parent():
    field = _field(mass_lr=0.02, mass_threshold=1.1, mass_decay=0.0)
    mapping = {i: i % field.cfg.output_dim for i in range(field.cfg.input_dim)}
    gen = torch.Generator().manual_seed(3)
    for _ in range(300):
        k = int(torch.randint(0, field.cfg.input_dim, (1,), generator=gen))
        x = torch.zeros(field.cfg.input_dim); x[k] = 1.0
        y = torch.zeros(field.cfg.output_dim); y[mapping[k]] = 1.0
        field.observe(x, y)
    assert field.division_count >= 1
    children = torch.nonzero(field.parent_of >= 0, as_tuple=False).flatten()
    assert children.numel() >= 1
    child = int(children[0])
    parent = int(field.parent_of[child])
    # The child must be a perturbed copy of its parent, not a random cell.
    distance = float((field.W[child] - field.W[parent]).abs().mean())
    assert distance < 0.1
    assert int((field.mass > 0).sum()) > field.cfg.n_cells_init


def test_v3_retains_other_contexts_after_switch():
    cfg = DivisionLocalErrorConfig(
        input_dim=8, output_dim=4, n_cells=128, n_cells_init=32,
        state_dim=4, context_dim=3, activation_eta=0.0)
    field = DivisionLocalErrorField(cfg)
    gen = torch.Generator().manual_seed(51)
    maps = [{k: int(torch.randint(0, cfg.output_dim, (1,), generator=gen))
             for k in range(cfg.input_dim)} for _ in range(3)]

    def train(contexts, steps):
        for _ in range(steps):
            c = contexts[int(torch.randint(0, len(contexts), (1,), generator=gen))]
            k = int(torch.randint(0, cfg.input_dim, (1,), generator=gen))
            x = torch.zeros(cfg.input_dim); x[k] = 1.0
            y = torch.zeros(cfg.output_dim); y[maps[c][k]] = 1.0
            ctx = torch.zeros(3); ctx[c] = 1.0
            field.observe(x, y, ctx)

    def acc(c):
        ok = 0
        for k in range(cfg.input_dim):
            x = torch.zeros(cfg.input_dim); x[k] = 1.0
            ctx = torch.zeros(3); ctx[c] = 1.0
            ok += int(int(torch.argmax(field.forward(x, ctx))) == maps[c][k])
        return ok / cfg.input_dim

    train([0, 1, 2], 2000)
    maps[0] = {k: (v + 1) % cfg.output_dim for k, v in maps[0].items()}
    train([0], 1000)
    assert acc(0) > 0.55
    assert acc(1) > 0.6
    assert acc(2) > 0.4
    assert field.division_count >= 1


def test_v3_mass_budget_bounds_growth():
    field = _field(mass_lr=0.02, mass_threshold=1.1, mass_decay=0.0)
    for k in range(400):
        x = torch.zeros(field.cfg.input_dim); x[k % 8] = 1.0
        y = torch.zeros(field.cfg.output_dim); y[k % 4] = 1.0
        field.observe(x, y)
    assert field.division_count >= 1
    total = float(field.mass.sum())
    assert total <= field.mass_budget + 1e-4
    assert int((field.mass > 0).sum()) < field.cfg.n_cells


def test_v3_think_survives_division_without_reset():
    field = _field(mass_lr=0.03, mass_threshold=1.1, mass_decay=0.0)
    mapping = {i: i % field.cfg.output_dim for i in range(field.cfg.input_dim)}
    gen = torch.Generator().manual_seed(7)
    for _ in range(200):
        k = int(torch.randint(0, field.cfg.input_dim, (1,), generator=gen))
        x = torch.zeros(field.cfg.input_dim); x[k] = 1.0
        y = torch.zeros(field.cfg.output_dim); y[mapping[k]] = 1.0
        field.observe(x, y)
    assert field.division_count >= 1
    before_w = field.W.clone()
    before_ticks = field.thought_ticks
    before_shape = field.H_prev.shape
    field.think(3)
    assert field.thought_ticks == before_ticks + 3
    assert torch.equal(field.W, before_w)
    assert field.H_prev.shape == before_shape
    assert torch.isfinite(field.H_prev).all()
    # Observation continues the same timeline; division must not reset ticks.
    x = torch.zeros(field.cfg.input_dim); x[0] = 1.0
    y = torch.zeros(field.cfg.output_dim); y[mapping[0]] = 1.0
    field.observe(x, y)
    assert field.thought_ticks == before_ticks + 4
    assert torch.isfinite(field.H_prev).all()


def test_v3_division_continues_after_switch_and_retains():
    cfg = DivisionLocalErrorConfig(
        input_dim=8, output_dim=4, n_cells=192, n_cells_init=32,
        state_dim=4, context_dim=3, activation_eta=0.0)
    field = DivisionLocalErrorField(cfg)
    gen = torch.Generator().manual_seed(71)
    maps = [{k: int(torch.randint(0, cfg.output_dim, (1,), generator=gen))
             for k in range(cfg.input_dim)} for _ in range(3)]

    def train(contexts, steps):
        for _ in range(steps):
            c = contexts[int(torch.randint(0, len(contexts), (1,), generator=gen))]
            k = int(torch.randint(0, cfg.input_dim, (1,), generator=gen))
            x = torch.zeros(cfg.input_dim); x[k] = 1.0
            y = torch.zeros(cfg.output_dim); y[maps[c][k]] = 1.0
            ctx = torch.zeros(3); ctx[c] = 1.0
            field.observe(x, y, ctx)

    def acc(c):
        ok = 0
        for k in range(cfg.input_dim):
            x = torch.zeros(cfg.input_dim); x[k] = 1.0
            ctx = torch.zeros(3); ctx[c] = 1.0
            ok += int(int(torch.argmax(field.forward(x, ctx))) == maps[c][k])
        return ok / cfg.input_dim

    train([0, 1, 2], 2500)
    before = field.division_count
    maps[0] = {k: (v + 1) % cfg.output_dim for k, v in maps[0].items()}
    train([0], 2000)
    assert field.division_count > before
    assert acc(0) > 0.7
    assert acc(1) > 0.6
    assert acc(2) > 0.6


def test_v3_checkpoint_after_division_keeps_thought_state(tmp_path):
    field = _field(mass_lr=0.03, mass_threshold=1.1, mass_decay=0.0)
    mapping = {i: i % field.cfg.output_dim for i in range(field.cfg.input_dim)}
    gen = torch.Generator().manual_seed(9)
    for step in range(250):
        k = int(torch.randint(0, field.cfg.input_dim, (1,), generator=gen))
        x = torch.zeros(field.cfg.input_dim); x[k] = 1.0
        y = torch.zeros(field.cfg.output_dim); y[mapping[k]] = 1.0
        field.observe(x, y)
        if step == 200:
            field.think(2)
    assert field.division_count >= 1
    path = tmp_path / "division_thought.pt"
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    torch.testing.assert_close(loaded.H_prev, field.H_prev)
    torch.testing.assert_close(loaded.mass, field.mass)
    torch.testing.assert_close(loaded.parent_of, field.parent_of)
    assert loaded.thought_ticks == field.thought_ticks
    assert loaded.division_count == field.division_count


def test_v3_factorized_output_learns_and_roundtrips(tmp_path):
    cfg = DivisionLocalErrorConfig(
        input_dim=8, output_dim=16, output_rank=12, n_cells=96,
        n_cells_init=24, state_dim=4, context_dim=2, activation_eta=0.0)
    field = DivisionLocalErrorField(cfg)
    mapping = {i: i % cfg.output_dim for i in range(cfg.input_dim)}
    gen = torch.Generator().manual_seed(13)
    for _ in range(300):
        k = int(torch.randint(0, cfg.input_dim, (1,), generator=gen))
        x = torch.zeros(cfg.input_dim); x[k] = 1.0
        y = torch.zeros(cfg.output_dim); y[mapping[k]] = 1.0
        field.observe(x, y)
    assert field.D is not None
    assert field.Q.shape[-1] == 12
    assert field.forward(x).numel() == cfg.output_dim
    correct = sum(int(int(torch.argmax(field.forward(
        torch.eye(cfg.input_dim)[k]))) == mapping[k]) for k in range(cfg.input_dim))
    assert correct / cfg.input_dim > 0.8
    path = tmp_path / "factorized.pt"
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    torch.testing.assert_close(loaded.D, field.D)
    torch.testing.assert_close(loaded.Q, field.Q)


def test_v3_ce_output_learns_and_roundtrips(tmp_path):
    cfg = DivisionLocalErrorConfig(
        input_dim=8, output_dim=8, output_rank=8, output_loss="ce",
        n_cells=96, n_cells_init=24, state_dim=4, context_dim=2,
        activation_eta=0.0)
    field = DivisionLocalErrorField(cfg)
    mapping = {i: i for i in range(cfg.input_dim)}
    gen = torch.Generator().manual_seed(17)
    for _ in range(300):
        k = int(torch.randint(0, cfg.input_dim, (1,), generator=gen))
        x = torch.zeros(cfg.input_dim); x[k] = 1.0
        y = torch.zeros(cfg.output_dim); y[mapping[k]] = 1.0
        field.observe(x, y)
    correct = sum(int(int(torch.argmax(field.forward(
        torch.eye(cfg.input_dim)[k]))) == mapping[k]) for k in range(cfg.input_dim))
    assert correct / cfg.input_dim > 0.8
    path = tmp_path / "ce.pt"
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    assert loaded.cfg.output_loss == "ce"
    torch.testing.assert_close(loaded.D, field.D)


def test_v3_checkpoint_preserves_mass_and_lineage(tmp_path):
    field = _field(mass_lr=0.02, mass_threshold=1.1, mass_decay=0.0)
    for k in range(200):
        x = torch.zeros(field.cfg.input_dim); x[k % 8] = 1.0
        y = torch.zeros(field.cfg.output_dim); y[k % 4] = 1.0
        field.observe(x, y)
    path = tmp_path / "division.pt"
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    torch.testing.assert_close(loaded.mass, field.mass)
    torch.testing.assert_close(loaded.parent_of, field.parent_of)
    assert loaded.division_count == field.division_count
    assert loaded.thought_ticks == field.thought_ticks
