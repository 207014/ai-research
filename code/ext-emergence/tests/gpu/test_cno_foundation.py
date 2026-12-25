"""CNO v1 theorem gates.  These test frozen physical contracts, not desired ecology outcomes."""
from __future__ import annotations

import ast
from pathlib import Path
import re
import tempfile

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.cno_checkpoint import load_checkpoint, save_checkpoint, state_digest
from alife.gpu.cno_codec import (
    DST_CHILD_MASS_FRACTION, DST_CONVERSION, DST_JUNCTION_AFFINITY, DST_JUNCTION_SIGNAL,
    DST_LONG_MEMORY_REL, DST_MOVE_X, DST_REPAIR_ORDER, DST_REPRODUCE, DST_SIGNAL,
    DST_TRANSPORT, DST_WORK_REGISTER_REL,
    PRED_NEGATIVE, SRC_CONST_ONE, SRC_LOCAL_FREE_MATERIAL, SRC_OWN_WORK,
    SRC_JUNCTION_SIGNAL,
    decode_instruction, encode_instruction,
)
from alife.gpu.cno_config import CNOConfig
from alife.gpu.cno_engine import (
    CNOEngine,
    CNOEngineeringCapacityExceeded,
    CNOIdentityDomainExhausted,
    CNORejectedTransition,
)
from alife.gpu import cno_kernels as ck
from alife.gpu.cno_units import EMPTY, STRUCTURE


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset()
    ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides) -> CNOConfig:
    base = dict(
        seed=77011, grid=8, steps=100, n_init=1, n_max=4, max_junctions=16,
        genome_max_instructions=16, working_registers=4, signal_channels=2,
        material_scale=100, total_material_mass=4.0, init_body_mass=1.0,
        init_body_state=0, initial_free_state=3,
        initial_order_fraction=1.0, order_energy_per_mass=0.2,
        order_decay_rate=0.0, decomposition_rate=0.0,
        compute_cycles_per_order_mass=1.0, compute_base_cost=0.0,
        working_registers_per_order_mass=4.0,
        sensor_read_cost=0.0, work_register_read_cost=0.0, work_register_write_cost=0.0,
        long_memory_read_cost=0.0, long_memory_write_cost=0.0,
        working_memory_retention=1.0, long_memory_retention=1.0,
        pump_rate_mass_per_cell=0.0, signal_diffusion=0.0, signal_decay=1.0,
        thermal_diffusion=0.0, thermal_retention=1.0,
        transport_work_cost_per_mass=0.0, movement_cost_per_mass_distance=0.0,
        conversion_loss_per_mass=0.0, repair_loss_per_mass=0.01,
        reproduction_copy_cost_per_instruction=0.0,
        mutation_source_remap_rate=0.0, mutation_destination_remap_rate=0.0,
        mutation_gain_step_rate=0.0, mutation_bias_step_rate=0.0,
        mutation_predicate_remap_rate=0.0,
        mutation_insert_rate=0.0, mutation_delete_rate=0.0, mutation_duplicate_rate=0.0,
    )
    base.update(overrides)
    return CNOConfig(**base)


def _set_program(engine: CNOEngine, words: list[tuple[int, int]], slot: int = 0) -> None:
    u = engine.units
    assert len(words) <= u.L
    lo = u.genome_lo.to_numpy(); hi = u.genome_hi.to_numpy(); gl = u.genome_len.to_numpy()
    lo[slot, :] = 0; hi[slot, :] = 0; gl[slot] = len(words)
    for g, (a, b) in enumerate(words):
        lo[slot, g] = np.uint32(a); hi[slot, g] = np.uint32(b)
    u.genome_lo.from_numpy(lo); u.genome_hi.from_numpy(hi); u.genome_len.from_numpy(gl)


def test_codec_round_trip_is_mutation_local_low_level_word():
    word = encode_instruction(14, 1, gain=-3.25, bias=1.5, src_addr=-7, dst_addr=9, selector=201, predicate=PRED_NEGATIVE)
    d = decode_instruction(*word)
    assert d.src == 14 and d.dst == 1
    assert d.gain == pytest.approx(-3.25)
    assert d.bias == pytest.approx(1.5)
    assert d.src_addr == -7 and d.dst_addr == 9 and d.selector == 201 and d.predicate == PRED_NEGATIVE


def test_replication_fidelity_has_explicit_u32_hazard_lattice_and_cannot_be_free_when_noise_exists():
    assert CNOConfig.mutation_threshold_u32(0.0) == 0
    assert CNOConfig.mutation_threshold_u32(0.5) == (1 << 31)
    assert CNOConfig.mutation_threshold_u32(1.0) == (1 << 32)
    with pytest.raises(ValueError, match="fidelity"):
        _cfg(
            mutation_source_remap_rate=0.1,
            reproduction_fidelity_work_per_level=0.0,
        )


def test_vulkan_full_u32_mutation_hazard_halves_to_one_without_signed_widening():
    out = ti.field(dtype=ti.i64, shape=4)

    @ti.kernel
    def probe():
        base = ti.i64(1) << 32
        out[0] = ck._effective_mutation_threshold(base, 0)
        out[1] = ck._effective_mutation_threshold(base, 1)
        out[2] = ck._effective_mutation_threshold(base, 32)
        top = ti.u32(0)
        top -= ti.u32(1)
        out[3] = ti.cast(top, ti.i64)

    probe()
    assert np.array_equal(
        out.to_numpy(),
        np.asarray([1 << 32, 1 << 31, 1, (1 << 32) - 1], dtype=np.int64),
    )


def test_occupancy_and_order_invariants_exist_from_initial_condition():
    e = CNOEngine(_cfg(), seed_ancestor=False)
    e.assert_host_invariants()
    q = e.units.material.to_numpy().sum(axis=1)
    o = e.units.order_micro.to_numpy()
    phase = e.units.phase.to_numpy()
    assert np.array_equal(phase == STRUCTURE, q > 0)
    assert np.all((o >= 0) & (o <= q))
    assert e.material_total_micro_host() == e.cfg.total_material_micro()


def test_zero_order_has_zero_compute_without_corpse_phase():
    e = CNOEngine(_cfg(decomposition_rate=0.0), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=1.0)])
    e.units.order_micro.fill(0)
    before_pc = int(e.units.pc.to_numpy()[0])
    e.step()
    assert int(e.units.phase.to_numpy()[0]) == STRUCTURE
    assert int(e.units.executed_instructions.to_numpy()[0]) == 0
    assert int(e.units.pc.to_numpy()[0]) == before_pc
    assert float(e.units.work_register.to_numpy()[0, 0]) == pytest.approx(0.0)


def test_order_sets_throughput_and_pc_continues_across_world_time():
    e = CNOEngine(_cfg(compute_cycles_per_order_mass=2.0), seed_ancestor=False)
    words = [
        encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=0.5, dst_addr=0),
        encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=1.0, dst_addr=1),
        encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=1.5, dst_addr=2),
    ]
    _set_program(e, words)
    e.step()
    assert int(e.units.executed_instructions.to_numpy()[0]) == 2
    assert int(e.units.pc.to_numpy()[0]) == 2
    e.step()
    assert int(e.units.executed_instructions.to_numpy()[0]) == 2
    assert int(e.units.pc.to_numpy()[0]) == 1


def test_compute_work_is_paid_and_becomes_local_thermal_energy():
    e = CNOEngine(_cfg(compute_base_cost=0.1, compute_cycles_per_order_mass=1.0), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=1.0)])
    work0 = float(e.units.work_energy.to_numpy()[0])
    heat0 = float(e.fields.thermal_current().to_numpy().sum())
    e.step()
    assert int(e.units.executed_instructions.to_numpy()[0]) == 1
    assert float(e.units.work_energy.to_numpy()[0]) == pytest.approx(work0 - 0.1, abs=2e-6)
    assert float(e.fields.thermal_current().to_numpy().sum()) == pytest.approx(heat0 + 0.1, abs=2e-6)


def test_insufficient_work_does_not_execute_or_advance_pc():
    e = CNOEngine(_cfg(compute_base_cost=0.1), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=1.0)])
    w = e.units.work_energy.to_numpy(); w[0] = 0.05; e.units.work_energy.from_numpy(w)
    e.step()
    assert int(e.units.executed_instructions.to_numpy()[0]) == 0
    assert int(e.units.pc.to_numpy()[0]) == 0
    assert float(e.units.work_register.to_numpy()[0, 0]) == pytest.approx(0.0)
    assert float(e.units.work_energy.to_numpy()[0]) == pytest.approx(0.05)


def test_false_predicate_pays_decode_read_but_not_a_write_that_never_occurs():
    e = CNOEngine(_cfg(
        compute_base_cost=0.01,
        long_memory_write_cost=0.10,
        compute_cycles_per_order_mass=1.0,
    ), seed_ancestor=False)
    _set_program(e, [
        encode_instruction(
            SRC_CONST_ONE, DST_LONG_MEMORY_REL,
            gain=1.0, predicate=PRED_NEGATIVE,
        )
    ])
    work0 = float(e.units.work_energy.to_numpy()[0])
    e.step()
    assert int(e.units.executed_instructions.to_numpy()[0]) == 1
    assert float(e.units.long_memory.to_numpy()[0, 0]) == pytest.approx(0.0)
    assert float(e.units.work_energy.to_numpy()[0]) == pytest.approx(work0 - 0.01, abs=2e-6)


def test_zero_mass_boundary_retires_immediately_and_blocks_later_same_step_signal():
    e = CNOEngine(_cfg(
        compute_cycles_per_order_mass=2.0,
        transport_cap_mass=2.0,
        signal_emit_scale=1.0,
        signal_emit_cost_per_unit=0.0,
    ), seed_ancestor=False)
    _set_program(e, [
        encode_instruction(SRC_CONST_ONE, DST_TRANSPORT, selector=0, gain=-10.0),
        encode_instruction(SRC_CONST_ONE, DST_SIGNAL, selector=0, gain=1.0),
    ])
    before = e.material_total_micro_host()
    e.step()
    assert int(e.units.phase.to_numpy()[0]) == EMPTY
    assert int(e.units.material.to_numpy()[0].sum()) == 0
    # The signal request was computed earlier, but Q=0 at transport is an immediate occupancy
    # boundary: the later signal commit must not let a zero-mass ghost act.
    assert float(e.fields.signal_current().to_numpy().sum()) == pytest.approx(0.0)
    assert e.material_total_micro_host() == before
    e.assert_host_invariants()


def test_memory_is_leaky_physical_time_state_not_free_permanent_bits():
    e = CNOEngine(_cfg(working_memory_retention=0.5, long_memory_retention=0.9, compute_cycles_per_order_mass=0.0), seed_ancestor=False)
    wr = e.units.work_register.to_numpy(); lm = e.units.long_memory.to_numpy()
    wr[0, 0] = 1.0; lm[0, 0] = 1.0
    e.units.work_register.from_numpy(wr); e.units.long_memory.from_numpy(lm)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_MOVE_X)])
    e.step()
    assert float(e.units.work_register.to_numpy()[0, 0]) == pytest.approx(0.5)
    assert float(e.units.long_memory.to_numpy()[0, 0]) == pytest.approx(0.9)


def test_accessible_memory_hardware_shrinks_with_order_and_destroys_out_of_capacity_state():
    e = CNOEngine(_cfg(
        compute_cycles_per_order_mass=0.0,
        working_registers_per_order_mass=1.0,
        long_memory_slots_per_order_mass=1.0,
    ), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_MOVE_X)] * 4)
    # One mass unit of organization exposes exactly one working register and one long-memory slot.
    wr = e.units.work_register.to_numpy(); lm = e.units.long_memory.to_numpy()
    wr[0, :] = [0.25, 0.50, 0.75, 1.0]
    lm[0, :4] = [0.2, 0.4, 0.6, 0.8]
    e.units.work_register.from_numpy(wr); e.units.long_memory.from_numpy(lm)
    e.step()
    wr1 = e.units.work_register.to_numpy()[0]
    lm1 = e.units.long_memory.to_numpy()[0]
    assert wr1[0] == pytest.approx(0.25)
    assert np.allclose(wr1[1:], 0.0)
    assert lm1[0] == pytest.approx(0.2)
    assert np.allclose(lm1[1:4], 0.0)


def test_memory_values_are_bounded_even_under_repeated_writes():
    e = CNOEngine(_cfg(compute_cycles_per_order_mass=4.0), seed_ancestor=False)
    _set_program(e, [
        encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=10.0, dst_addr=0),
        encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=10.0, dst_addr=-1),
        encode_instruction(SRC_CONST_ONE, DST_LONG_MEMORY_REL, gain=-10.0, dst_addr=-2),
        encode_instruction(SRC_CONST_ONE, DST_LONG_MEMORY_REL, gain=-10.0, dst_addr=-3),
    ])
    e.step()
    wr = e.units.work_register.to_numpy()[0]
    lm = e.units.long_memory.to_numpy()[0]
    assert np.max(wr) <= 1.0 and np.min(wr) >= -1.0
    assert np.max(lm) <= 1.0 and np.min(lm) >= -1.0


def test_repair_moves_work_into_order_plus_heat_without_energy_creation():
    e = CNOEngine(_cfg(initial_order_fraction=0.5, compute_cycles_per_order_mass=2.0, repair_cap_mass=0.10, order_energy_per_mass=0.2, repair_loss_per_mass=0.05), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_REPAIR_ORDER, gain=1.0)])
    before = e.stored_energy_host()
    old_o = int(e.units.order_micro.to_numpy()[0])
    e.step()
    after = e.stored_energy_host()
    new_o = int(e.units.order_micro.to_numpy()[0])
    assert new_o > old_o
    assert after == pytest.approx(before, abs=3e-5)
    e.assert_host_invariants()


def test_repair_scales_decomposition_credit_with_remaining_unordered_carrier():
    e = CNOEngine(_cfg(
        initial_order_fraction=0.5,
        repair_cap_mass=0.10,
        compute_cycles_per_order_mass=2.0,
    ), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_REPAIR_ORDER, gain=1.0)])
    dc = e.units.decompose_credit.to_numpy(); dc[0] = 0.8; e.units.decompose_credit.from_numpy(dc)
    q0 = int(e.units.material.to_numpy()[0].sum())
    o0 = int(e.units.order_micro.to_numpy()[0])
    u0 = q0 - o0
    e.step()
    o1 = int(e.units.order_micro.to_numpy()[0]); u1 = q0 - o1
    assert o1 > o0 and u1 < u0
    assert float(e.units.decompose_credit.to_numpy()[0]) == pytest.approx(0.8 * u1 / u0, abs=2e-6)


def test_unorganized_corpse_decomposes_to_s3_and_conserves_matter_and_energy():
    e = CNOEngine(_cfg(decomposition_rate=1.0, initial_order_fraction=0.0, init_work_energy=0.0), seed_ancestor=False)
    before_m = e.material_total_micro_host()
    before_e = e.stored_energy_host()
    e.step()
    assert int(e.units.phase.to_numpy()[0]) == EMPTY
    assert int(e.units.material.to_numpy()[0].sum()) == 0
    assert e.material_total_micro_host() == before_m
    # All initial S0 body matter becomes environmental S3; potential drop is heat.
    assert int(e.fields.free_material.to_numpy()[3].sum()) == before_m
    assert e.stored_energy_host() == pytest.approx(before_e, abs=3e-5)


def test_active_material_release_forces_order_subset_to_shrink_and_turns_order_energy_to_heat():
    e = CNOEngine(_cfg(transport_cap_mass=0.5, order_energy_per_mass=0.2), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_TRANSPORT, selector=0, gain=-4.0)])
    q0 = int(e.units.material.to_numpy()[0].sum())
    o0 = int(e.units.order_micro.to_numpy()[0])
    e.step()
    q1 = int(e.units.material.to_numpy()[0].sum())
    o1 = int(e.units.order_micro.to_numpy()[0])
    assert q1 < q0
    assert o1 == min(o0, q1)
    assert e.material_total_micro_host() == e.cfg.total_material_micro()
    assert float(e.fields.thermal_current().to_numpy().sum()) > 0.0


def test_active_material_release_scales_entropy_credits_with_remaining_carriers():
    e = CNOEngine(_cfg(transport_cap_mass=0.5), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_TRANSPORT, selector=0, gain=-4.0)])
    oc = e.units.order_decay_credit.to_numpy(); dc = e.units.decompose_credit.to_numpy()
    oc[0] = 0.5; dc[0] = 0.8
    e.units.order_decay_credit.from_numpy(oc); e.units.decompose_credit.from_numpy(dc)
    q0 = int(e.units.material.to_numpy()[0].sum()); o0 = int(e.units.order_micro.to_numpy()[0]); u0 = q0 - o0
    e.step()
    q1 = int(e.units.material.to_numpy()[0].sum()); o1 = int(e.units.order_micro.to_numpy()[0]); u1 = q1 - o1
    expected_oc = 0.0 if o1 == 0 else 0.5 * o1 / o0
    expected_dc = 0.0 if u1 == 0 else 0.8 * u1 / u0
    assert float(e.units.order_decay_credit.to_numpy()[0]) == pytest.approx(expected_oc, abs=2e-6)
    assert float(e.units.decompose_credit.to_numpy()[0]) == pytest.approx(expected_dc, abs=2e-6)


def test_simultaneous_chemical_gain_can_pay_consuming_flux_without_channel_order_borrowing():
    cfg = _cfg(
        compute_cycles_per_order_mass=2.0,
        conversion_cap_mass=0.20,
        conversion_loss_per_mass=0.0,
        init_work_energy=0.0,
    )
    e = CNOEngine(cfg, seed_ancestor=False)
    # Keep Q fixed but place half the body in S0 and half in S2. S0->S1 releases work while
    # S2->S1 consumes it. Both requests are formed before conversion settlement.
    mat = e.units.material.to_numpy(); mat[0, :] = [50, 0, 50, 0]; e.units.material.from_numpy(mat)
    _set_program(e, [
        encode_instruction(SRC_CONST_ONE, DST_CONVERSION, selector=0, gain=10.0),
        encode_instruction(SRC_CONST_ONE, DST_CONVERSION, selector=1, gain=-10.0),
    ])
    before = e.stored_energy_host()
    e.step()
    assert float(e.units.work_energy.to_numpy()[0]) >= -1e-7
    assert e.stored_energy_host() == pytest.approx(before, abs=3e-5)


def test_moving_pump_only_relabels_s3_to_s0_and_reports_exact_external_energy():
    cfg = _cfg(n_init=0, total_material_mass=1.0, pump_radius=100.0, pump_rate_mass_per_cell=0.01)
    e = CNOEngine(cfg, seed_ancestor=False)
    before_m = e.material_total_micro_host(); before_e = e.stored_energy_host()
    e.step()
    after_m = e.material_total_micro_host(); after_e = e.stored_energy_host()
    injected, escaped = e.external_energy_last_step_host()
    assert after_m == before_m
    assert escaped == pytest.approx(0.0)
    assert injected > 0.0
    assert after_e - before_e == pytest.approx(injected, abs=3e-5)


def test_signal_emission_is_paid_work_and_carries_no_recoverable_energy():
    e = CNOEngine(_cfg(signal_emit_scale=0.2, signal_emit_cost_per_unit=0.5), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_SIGNAL, selector=0, gain=1.0)])
    before = e.stored_energy_host(); work0 = float(e.units.work_energy.to_numpy()[0])
    e.step()
    assert float(e.fields.signal_current().to_numpy()[0].sum()) != 0.0
    assert float(e.units.work_energy.to_numpy()[0]) < work0
    assert e.stored_energy_host() == pytest.approx(before, abs=3e-5)


def test_paid_overdamped_motion_has_no_hidden_kinetic_reservoir():
    e = CNOEngine(_cfg(movement_cost_per_mass_distance=0.2, move_scale=0.5), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_MOVE_X, gain=1.0)])
    before = e.stored_energy_host(); x0 = float(e.units.pos_x.to_numpy()[0])
    e.step()
    assert float(e.units.pos_x.to_numpy()[0]) != pytest.approx(x0)
    assert float(e.units.vel_x.to_numpy()[0]) != 0.0
    assert e.stored_energy_host() == pytest.approx(before, abs=3e-5)


def test_reproduction_copies_information_then_splits_only_parent_material_order_and_work():
    cfg = _cfg(
        compute_cycles_per_order_mass=4.0,
        reproduction_copy_bandwidth=8,
        reproduction_fidelity_work_per_level=0.0,
        n_max=3,
    )
    e = CNOEngine(cfg, seed_ancestor=False)
    words = [
        encode_instruction(SRC_CONST_ONE, DST_CHILD_MASS_FRACTION, gain=-1.0),
        encode_instruction(SRC_CONST_ONE, DST_REPRODUCE, gain=1.0),
    ]
    _set_program(e, words)
    lm = e.units.long_memory.to_numpy(); wr = e.units.work_register.to_numpy()
    lm[0, 0] = 0.75; wr[0, 0] = -0.5
    e.units.long_memory.from_numpy(lm); e.units.work_register.from_numpy(wr)
    q0 = int(e.units.material.to_numpy()[0].sum())
    o0 = int(e.units.order_micro.to_numpy()[0])
    w0 = float(e.units.work_energy.to_numpy()[0])
    e.step()
    phase = e.units.phase.to_numpy(); slots = np.flatnonzero(phase == STRUCTURE)
    assert len(slots) == 2
    child = int(slots[slots != 0][0])
    # Step-start active list is frozen: newborn did not compute on its birth step.
    assert int(e.units.active_count[0]) == 1
    assert int(e.units.executed_instructions.to_numpy()[child]) == 0
    mat = e.units.material.to_numpy(); order = e.units.order_micro.to_numpy(); work = e.units.work_energy.to_numpy()
    assert int(mat[0].sum() + mat[child].sum()) == q0
    assert int(order[0] + order[child]) == o0
    # This theorem gate has zero mutation hazard, zero copy cost and zero fidelity cost, so
    # the split itself must preserve combined parent+child work exactly.
    assert float(work[0] + work[child]) == pytest.approx(w0, abs=2e-6)
    assert int(e.units.genome_len.to_numpy()[child]) == len(words)
    assert np.array_equal(e.units.genome_lo.to_numpy()[child, :len(words)], e.units.genome_lo.to_numpy()[0, :len(words)])
    assert float(e.units.long_memory.to_numpy()[child].sum()) == pytest.approx(0.0)
    assert float(e.units.work_register.to_numpy()[child].sum()) == pytest.approx(0.0)


def test_reproduction_splits_entropy_fractional_credits_instead_of_resetting_them():
    cfg = _cfg(
        initial_order_fraction=0.5,
        compute_cycles_per_order_mass=4.0,
        reproduction_copy_bandwidth=8,
        n_max=3,
    )
    e = CNOEngine(cfg, seed_ancestor=False)
    _set_program(e, [
        encode_instruction(SRC_CONST_ONE, DST_CHILD_MASS_FRACTION, gain=-1.0),
        encode_instruction(SRC_CONST_ONE, DST_REPRODUCE, gain=1.0),
    ])
    oc = e.units.order_decay_credit.to_numpy(); dc = e.units.decompose_credit.to_numpy()
    oc[0] = 0.6; dc[0] = 0.4
    e.units.order_decay_credit.from_numpy(oc); e.units.decompose_credit.from_numpy(dc)
    e.step()
    phase = e.units.phase.to_numpy(); slots = np.flatnonzero(phase == STRUCTURE)
    assert len(slots) == 2
    child = int(slots[slots != 0][0])
    oc1 = e.units.order_decay_credit.to_numpy(); dc1 = e.units.decompose_credit.to_numpy()
    assert float(oc1[0] + oc1[child]) == pytest.approx(0.6, abs=2e-6)
    assert float(dc1[0] + dc1[child]) == pytest.approx(0.4, abs=2e-6)


def test_reproduction_fidelity_is_paid_frozen_session_state_and_checkpointed():
    cfg = _cfg(
        hereditary_slots_per_order_mass=16,
        compute_cycles_per_order_mass=1.0,
        reproduction_copy_bandwidth=1,
        reproduction_copy_cost_per_instruction=0.01,
        reproduction_fidelity_work_per_level=0.02,
    )
    e = CNOEngine(cfg, seed_ancestor=False)
    _set_program(e, [
        # gain=4 gives REQUEST_REPRODUCE=4*tanh(1) ~= 3.046, hence frozen F=3.
        encode_instruction(SRC_CONST_ONE, DST_REPRODUCE, gain=4.0),
        encode_instruction(SRC_CONST_ONE, DST_MOVE_X, gain=0.0),
        encode_instruction(SRC_CONST_ONE, DST_MOVE_X, gain=0.0),
    ])
    w0 = float(e.units.work_energy.to_numpy()[0])
    e.step()
    assert int(e.units.repro_fidelity_level.to_numpy()[0]) == 3
    assert int(e.units.repro_target_len.to_numpy()[0]) == 3
    assert int(e.units.repro_progress.to_numpy()[0]) == 1
    w1 = float(e.units.work_energy.to_numpy()[0])
    assert w0 - w1 == pytest.approx(0.01 + 3 * 0.02, abs=2e-6)

    with tempfile.TemporaryDirectory() as td:
        latest = save_checkpoint(e, td, keep=1)
        restored = load_checkpoint(Path(td) / latest["meta_file"])
        assert int(restored.units.repro_fidelity_level.to_numpy()[0]) == 3
        assert state_digest(restored) == state_digest(e)

        # Step two executes a MOVE word, so the instantaneous reproduction request is zero.
        # The open copy session must nevertheless keep its original F=3 and pay the same
        # per-word fidelity work rather than changing replication chemistry mid-copy.
        e.step(); restored.step()
        assert int(e.units.repro_fidelity_level.to_numpy()[0]) == 3
        assert int(restored.units.repro_fidelity_level.to_numpy()[0]) == 3
        assert int(e.units.repro_progress.to_numpy()[0]) == 2
        assert int(restored.units.repro_progress.to_numpy()[0]) == 2
        w2 = float(e.units.work_energy.to_numpy()[0])
        assert w1 - w2 == pytest.approx(0.01 + 3 * 0.02, abs=2e-6)
        assert state_digest(restored) == state_digest(e)
        e.assert_host_invariants(); restored.assert_host_invariants()


def test_O_derived_hereditary_substrate_stalls_copy_and_damage_destroys_overcapacity_information():
    # H=1: the one-word genome itself fits, but there is no physical slot for even the first
    # reproduction-buffer word.  This is a biological substrate limit, not engineering censorship.
    stalled = CNOEngine(_cfg(
        hereditary_slots_per_order_mass=1,
        genome_max_instructions=8,
        reproduction_copy_bandwidth=8,
    ), seed_ancestor=False)
    _set_program(stalled, [encode_instruction(SRC_CONST_ONE, DST_REPRODUCE, gain=1.0)])
    stalled.step()
    assert int(stalled.units.repro_target_len.to_numpy()[0]) == 1
    assert int(stalled.units.repro_progress.to_numpy()[0]) == 0
    assert stalled.capacity_counters_host()["genome"] == 0
    stalled.assert_host_invariants()

    # With density 4, O=100 microquanta carries exactly four instructions.  Passive O loss to
    # 50 microquanta reduces H to two; the high-address genotype suffix and aligned memory are
    # physically destroyed at the same step boundary and do not resurrect.
    damaged = CNOEngine(_cfg(
        hereditary_slots_per_order_mass=4,
        genome_max_instructions=8,
        order_decay_rate=0.5,
        compute_cycles_per_order_mass=0.0,
    ), seed_ancestor=False)
    words = [encode_instruction(SRC_CONST_ONE, DST_MOVE_X, gain=float(i + 1)) for i in range(4)]
    _set_program(damaged, words)
    memory = damaged.units.long_memory.to_numpy(); memory[0, :4] = 1.0
    damaged.units.long_memory.from_numpy(memory)
    damaged.step()
    assert int(damaged.units.order_micro.to_numpy()[0]) == 50
    assert int(damaged.units.genome_len.to_numpy()[0]) == 2
    assert np.all(damaged.units.genome_lo.to_numpy()[0, 2:] == 0)
    assert np.all(damaged.units.genome_hi.to_numpy()[0, 2:] == 0)
    assert np.all(damaged.units.long_memory.to_numpy()[0, 2:] == 0.0)
    damaged.assert_host_invariants()


def test_O_loss_destroys_working_and_long_memory_above_current_hardware_capacity():
    e = CNOEngine(_cfg(
        hereditary_slots_per_order_mass=64,
        working_registers_per_order_mass=4.0,
        long_memory_slots_per_order_mass=4.0,
        order_decay_rate=0.5,
        compute_cycles_per_order_mass=0.0,
        working_memory_retention=1.0,
        long_memory_retention=1.0,
    ), seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_MOVE_X)] * 4)
    wr = e.units.work_register.to_numpy(); lm = e.units.long_memory.to_numpy()
    wr[0, :] = [0.1, 0.2, 0.3, 0.4]
    lm[0, :4] = [0.1, 0.2, 0.3, 0.4]
    e.units.work_register.from_numpy(wr); e.units.long_memory.from_numpy(lm)

    e.step()

    assert int(e.units.order_micro.to_numpy()[0]) == 50
    assert int(e.units.genome_len.to_numpy()[0]) == 4
    assert np.allclose(e.units.work_register.to_numpy()[0, :2], [0.1, 0.2])
    assert np.allclose(e.units.work_register.to_numpy()[0, 2:], 0.0)
    assert np.allclose(e.units.long_memory.to_numpy()[0, :2], [0.1, 0.2])
    assert np.allclose(e.units.long_memory.to_numpy()[0, 2:4], 0.0)
    e.assert_host_invariants()


def test_working_memory_growth_is_physical_O_capacity_not_a_fixed_engineering_ceiling():
    cfg = _cfg(
        initial_order_fraction=0.5,
        working_registers=1,
        working_registers_per_order_mass=2.0,
        # tanh(request) is strictly below 1, so make the repair cap larger than the
        # 0.5-mass missing organization.  The physical missing-O boundary, not the
        # actuator saturation, must be what carries O across the R_phys=2 threshold.
        repair_cap_mass=1.0,
        compute_cycles_per_order_mass=2.0,
        order_decay_rate=0.0,
    )
    e = CNOEngine(cfg, seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_REPAIR_ORDER, gain=10.0)])
    assert e.cfg.working_register_capacity_slots(int(e.units.order_micro.to_numpy()[0])) == 1
    before = state_digest(e)

    with tempfile.TemporaryDirectory() as td:
        latest = save_checkpoint(e, td, keep=1)
        meta = Path(td) / latest["meta_file"]
        with pytest.raises(CNOEngineeringCapacityExceeded, match="working-register"):
            e.step()
        assert e.capacity_counters_host()["work_register"] == 1

        restored = load_checkpoint(meta, capacity_overrides={"working_registers": 4})
        assert state_digest(restored) == before
        restored.step()
        required = restored.cfg.working_register_capacity_slots(
            int(restored.units.order_micro.to_numpy()[0])
        )
        assert required > 1
        assert required <= restored.units.R
        restored.assert_host_invariants()


def test_working_register_storage_growth_does_not_change_relative_addressing_or_continuation():
    cfg = _cfg(
        working_registers=3,
        working_registers_per_order_mass=3.0,
        compute_cycles_per_order_mass=1.0,
    )
    e = CNOEngine(cfg, seed_ancestor=False)
    _set_program(e, [
        encode_instruction(
            SRC_CONST_ONE, DST_WORK_REGISTER_REL,
            gain=1.0, dst_addr=-1,
        )
    ])
    assert e.cfg.working_register_capacity_slots(int(e.units.order_micro.to_numpy()[0])) == 3

    with tempfile.TemporaryDirectory() as td:
        latest = save_checkpoint(e, td, keep=1)
        restored = load_checkpoint(
            Path(td) / latest["meta_file"],
            capacity_overrides={"working_registers": 8},
        )
        assert state_digest(restored) == state_digest(e)
        e.step(); restored.step()
        assert state_digest(restored) == state_digest(e)
        assert np.allclose(
            restored.units.work_register.to_numpy()[0, :3],
            e.units.work_register.to_numpy()[0, :3],
        )
        e.assert_host_invariants(); restored.assert_host_invariants()


def test_O_derived_junction_anchor_capacity_shrinks_incident_edges_from_one_snapshot_and_turns_loss_to_heat():
    e = CNOEngine(_cfg(
        n_init=3,
        n_max=4,
        total_material_mass=4.0,
        initial_order_fraction=0.5,
        junction_anchor_strength_per_order_mass=1,
        junction_order_decay_rate=0.0,
        compute_cycles_per_order_mass=0.0,
        thermal_retention=1.0,
    ), seed_ancestor=False)
    px = e.units.pos_x.to_numpy(); py = e.units.pos_y.to_numpy()
    px[:3] = [2.0, 2.4, 1.6]; py[:3] = [2.0, 2.0, 2.0]
    e.units.pos_x.from_numpy(px); e.units.pos_y.from_numpy(py)

    # O=50 and k_J=1 gives A=512 at each endpoint.  Slot 0 starts with two J=512 edges,
    # so the same pre-shrink snapshot requires both to become floor(512*512/1024)=256.
    j = e.junctions
    alive = j.alive.to_numpy(); a = j.a.to_numpy(); b = j.b.to_numpy()
    ap = j.a_pid.to_numpy(); bp = j.b_pid.to_numpy(); order = j.order_micro.to_numpy()
    alive[:2] = 1
    a[:2] = [0, 0]; b[:2] = [1, 2]
    ap[:2] = [0, 0]; bp[:2] = [1, 2]
    order[:2] = [512, 512]
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b)
    j.a_pid.from_numpy(ap); j.b_pid.from_numpy(bp); j.order_micro.from_numpy(order)

    before = e.stored_energy_host()
    e.step()
    final_order = e.junctions.order_micro.to_numpy()
    assert final_order[0] == 256 and final_order[1] == 256
    assert e.junctions.order_micro_host() == 512
    assert e.stored_energy_host() == pytest.approx(before, abs=3e-5)
    e.assert_host_invariants()


def test_junction_growth_stores_energy_and_message_arrives_one_world_step_later():
    e = CNOEngine(_cfg(
        n_init=2,
        n_max=4,
        total_material_mass=4.0,
        compute_cycles_per_order_mass=2.0,
        junction_order_decay_rate=0.0,
        thermal_retention=1.0,
    ), seed_ancestor=False)
    px = e.units.pos_x.to_numpy(); py = e.units.pos_y.to_numpy()
    px[0] = 2.0; py[0] = 2.0
    px[1] = 2.5; py[1] = 2.0
    e.units.pos_x.from_numpy(px); e.units.pos_y.from_numpy(py)
    _set_program(e, [
        encode_instruction(SRC_CONST_ONE, DST_JUNCTION_AFFINITY, gain=10.0),
        encode_instruction(SRC_CONST_ONE, DST_JUNCTION_SIGNAL, selector=0, gain=1.0),
    ], slot=0)
    _set_program(e, [
        encode_instruction(SRC_JUNCTION_SIGNAL, DST_WORK_REGISTER_REL, selector=0, gain=1.0),
    ], slot=1)

    before = e.stored_energy_host()
    e.step()
    assert e.junctions.count_host() == 1
    assert e.junctions.order_micro_host() > 0
    # No edge/message existed at step start, so the receiver cannot observe the new message yet.
    assert float(e.units.work_register.to_numpy()[1, 0]) == pytest.approx(0.0)
    assert e.stored_energy_host() == pytest.approx(before, abs=3e-5)

    e.step()
    assert float(e.units.work_register.to_numpy()[1, 0]) > 0.0
    e.assert_host_invariants()


def test_junction_surface_message_has_no_persistent_state_without_a_physical_conduit():
    e = CNOEngine(_cfg(compute_cycles_per_order_mass=1.0), seed_ancestor=False)
    _set_program(e, [
        encode_instruction(SRC_CONST_ONE, DST_JUNCTION_SIGNAL, selector=0, gain=1.0),
    ])
    e.step()
    assert e.junctions.count_host() == 0
    assert float(e.units.junction_surface_signal.to_numpy().sum()) == pytest.approx(0.0)


def test_mutual_junction_capacity_allocation_uses_pid_not_active_slot_order():
    e = CNOEngine(_cfg(
        n_init=2,
        n_max=3,
        junction_order_decay_rate=0.0,
        compute_cycles_per_order_mass=1.0,
    ), seed_ancestor=False)
    px = e.units.pos_x.to_numpy(); py = e.units.pos_y.to_numpy()
    px[0] = 2.0; py[0] = 2.0
    px[1] = 2.5; py[1] = 2.0
    e.units.pos_x.from_numpy(px); e.units.pos_y.from_numpy(py)

    # Deliberately put the lower stable PID in the later active slot.
    pids = e.units.pid.to_numpy(); pids[0] = 1; pids[1] = 0; e.units.pid.from_numpy(pids)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_JUNCTION_AFFINITY, gain=10.0)], slot=0)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_JUNCTION_AFFINITY, gain=10.0)], slot=1)

    j = e.junctions
    alive = j.alive.to_numpy(); a = j.a.to_numpy(); b = j.b.to_numpy()
    ap = j.a_pid.to_numpy(); bp = j.b_pid.to_numpy(); order = j.order_micro.to_numpy()
    alive[0] = 1; a[0] = 1; b[0] = 0; ap[0] = 0; bp[0] = 1
    order[0] = int(e.cfg.junction_order_scale) - 1
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b)
    j.a_pid.from_numpy(ap); j.b_pid.from_numpy(bp); j.order_micro.from_numpy(order)

    work0 = e.units.work_energy.to_numpy().astype(np.float64)
    e.step()
    work1 = e.units.work_energy.to_numpy().astype(np.float64)
    unit_cost = (
        float(e.cfg.junction_order_energy_per_unit) + float(e.cfg.junction_growth_loss_per_unit)
    ) / float(e.cfg.junction_order_scale)
    assert e.junctions.order_micro_host() == int(e.cfg.junction_order_scale)
    assert work1[0] == pytest.approx(work0[0], abs=2e-6)
    assert work1[1] == pytest.approx(work0[1] - unit_cost, abs=2e-6)
    e.assert_host_invariants()


def test_full_genome_insert_attempt_is_engineering_censorship_not_silent_biology():
    cfg = _cfg(genome_max_instructions=1, mutation_insert_rate=1.0, n_max=2, reproduction_copy_bandwidth=2)
    e = CNOEngine(cfg, seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_REPRODUCE, gain=1.0)])
    t0 = int(e.t)
    with pytest.raises(CNOEngineeringCapacityExceeded):
        e.step()
    assert int(e.t) == t0
    assert e.capacity_counters_host()["genome"] > 0
    assert e.transition_rejected_reason is not None
    with pytest.raises(CNORejectedTransition):
        e.step()
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(ValueError, match="rejected"):
            save_checkpoint(e, td, keep=1)


def test_pid_terminal_sentinel_rejects_new_identity_without_wrapping_negative():
    cfg = _cfg(compute_cycles_per_order_mass=2.0, n_max=2, reproduction_copy_bandwidth=4)
    e = CNOEngine(cfg, seed_ancestor=False)
    _set_program(e, [
        encode_instruction(SRC_CONST_ONE, DST_CHILD_MASS_FRACTION, gain=-1.0),
        encode_instruction(SRC_CONST_ONE, DST_REPRODUCE, gain=1.0),
    ])
    e.units.set_pid_counter_host(1 << 63)
    t0 = int(e.t)
    with pytest.raises(CNOIdentityDomainExhausted):
        e.step()
    assert int(e.t) == t0
    assert e.units.pid_counter_host() == (1 << 63)
    assert np.all(e.units.pid.to_numpy() >= 0)


def test_checkpoint_is_exact_and_continuation_is_deterministic():
    cfg = _cfg(compute_cycles_per_order_mass=2.0)
    e = CNOEngine(cfg, seed_ancestor=False)
    _set_program(e, [
        encode_instruction(SRC_CONST_ONE, DST_WORK_REGISTER_REL, gain=0.25),
        encode_instruction(SRC_OWN_WORK, DST_LONG_MEMORY_REL, gain=0.1),
    ])
    e.step(); e.step()
    with tempfile.TemporaryDirectory() as td:
        latest = save_checkpoint(e, td, keep=1)
        meta = Path(td) / latest["meta_file"]
        restored = load_checkpoint(meta)
        assert state_digest(restored) == state_digest(e)
        e.step(); restored.step()
        assert state_digest(restored) == state_digest(e)


def test_checkpoint_round_trips_terminal_next_pid_high_u32_half_exactly():
    e = CNOEngine(_cfg(), seed_ancestor=False)
    e.units.set_pid_counter_host(1 << 63)
    before = state_digest(e)
    with tempfile.TemporaryDirectory() as td:
        latest = save_checkpoint(e, td, keep=1)
        restored = load_checkpoint(Path(td) / latest["meta_file"])
        assert restored.units.pid_counter_host() == (1 << 63)
        assert state_digest(restored) == before
        restored.assert_host_invariants()


def test_engineering_censorship_counters_are_not_scientific_state():
    e = CNOEngine(_cfg(), seed_ancestor=False)
    before = state_digest(e)
    e.units.unit_capacity_blocked[0] = 123
    e.units.genome_capacity_blocked[0] = 456
    e.units.work_register_capacity_blocked[0] = 1
    e.junctions.capacity_blocked[0] = 789
    assert state_digest(e) == before


def test_checkpoint_preserves_cumulative_boundary_audit_without_putting_it_in_scientific_digest():
    e = CNOEngine(_cfg(), seed_ancestor=False)
    baseline_digest = state_digest(e)
    e.fields.cumulative_external_pump_energy_in[None] = 12.5
    e.fields.cumulative_external_thermal_energy_out[None] = 3.25
    assert state_digest(e) == baseline_digest
    with tempfile.TemporaryDirectory() as td:
        latest = save_checkpoint(e, td, keep=1)
        restored = load_checkpoint(Path(td) / latest["meta_file"])
        assert restored.cumulative_external_energy_host() == pytest.approx((12.5, 3.25))
        assert state_digest(restored) == baseline_digest


def test_checkpoint_capacity_growth_changes_storage_only():
    cfg = _cfg(n_max=2, genome_max_instructions=4, max_junctions=2)
    e = CNOEngine(cfg, seed_ancestor=False)
    _set_program(e, [encode_instruction(SRC_CONST_ONE, DST_MOVE_X)])
    with tempfile.TemporaryDirectory() as td:
        latest = save_checkpoint(e, td, keep=1)
        before_digest = state_digest(e)
        restored = load_checkpoint(
            Path(td) / latest["meta_file"],
            capacity_overrides={
                "n_max": 8, "genome_max_instructions": 16,
                "working_registers": 8, "max_junctions": 8,
            },
        )
        assert restored.cfg.n_max == 8 and restored.cfg.genome_max_instructions == 16
        assert restored.cfg.working_registers == 8 and restored.cfg.max_junctions == 8
        assert int(restored.units.phase.to_numpy()[2:].sum()) == 0
        assert np.all(restored.units.genome_lo.to_numpy()[:, 4:] == 0)
        assert state_digest(restored) == before_digest
        restored.assert_host_invariants()


def test_checkpoint_persists_junction_science_while_edge_tail_allocation_is_ignored():
    e = CNOEngine(_cfg(n_init=2, n_max=3, max_junctions=2), seed_ancestor=False)
    px = e.units.pos_x.to_numpy(); py = e.units.pos_y.to_numpy()
    px[0] = 1.0; py[0] = 1.0
    px[1] = 1.5; py[1] = 1.0
    e.units.pos_x.from_numpy(px); e.units.pos_y.from_numpy(py)

    j = e.junctions
    alive = j.alive.to_numpy(); a = j.a.to_numpy(); b = j.b.to_numpy()
    ap = j.a_pid.to_numpy(); bp = j.b_pid.to_numpy()
    order = j.order_micro.to_numpy(); credit = j.decay_credit.to_numpy()
    alive[0] = 1; a[0] = 0; b[0] = 1
    ap[0] = 0; bp[0] = 1; order[0] = 123; credit[0] = 0.25
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b)
    j.a_pid.from_numpy(ap); j.b_pid.from_numpy(bp)
    j.order_micro.from_numpy(order); j.decay_credit.from_numpy(credit)
    surface = e.units.junction_surface_signal.to_numpy(); surface[0, 0] = 0.125
    e.units.junction_surface_signal.from_numpy(surface)

    before = state_digest(e)
    with tempfile.TemporaryDirectory() as td:
        latest = save_checkpoint(e, td, keep=1)
        restored = load_checkpoint(
            Path(td) / latest["meta_file"],
            capacity_overrides={"max_junctions": 8},
        )
        assert restored.junctions.count_host() == 1
        assert restored.junctions.order_micro_host() == 123
        assert float(restored.units.junction_surface_signal.to_numpy()[0, 0]) == pytest.approx(0.125)
        assert state_digest(restored) == before
        restored.assert_host_invariants()


def test_cno_production_surface_contains_no_high_level_behavior_primitives():
    root = Path(__file__).resolve().parents[2] / "alife" / "gpu"
    forbidden = {
        "hunt", "attack", "cooperate", "plan", "predict", "language", "mate",
        "specialize", "fitness_bonus", "species_id", "team_id",
    }

    def words(text: str) -> set[str]:
        return {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)}

    for path in root.glob("cno_*.py"):
        if path.name == "cno_ancestor.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstring_constants: set[int] = set()
        for owner in ast.walk(tree):
            body = getattr(owner, "body", None)
            if body and isinstance(body, list):
                first = body[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    docstring_constants.add(id(first.value))

        executable_words: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                executable_words |= words(node.id)
            elif isinstance(node, ast.Attribute):
                executable_words |= words(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                executable_words |= words(node.name)
            elif isinstance(node, ast.arg):
                executable_words |= words(node.arg)
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstring_constants
            ):
                executable_words |= words(node.value)

        assert not (forbidden & executable_words), (
            path.name,
            sorted(forbidden & executable_words),
        )
