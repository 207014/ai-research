"""Complete M6Engine integration gates only.

Low-level primitives are covered in their dedicated suites.  These tests prove that the frozen
primitives remain conserved/deterministic when wired into one synchronous world step.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest


ti = pytest.importorskip("taichi")

from alife.gpu.m6_config import M6Config
from alife.gpu.m6_engine import M6Engine
from alife.gpu.m6_preview import write_m6_preview_snapshot
from alife.gpu.m6_reaction import (
    SRC_CONST_ONE,
    DST_BUILD_EFFORT,
    DST_MATERIAL_CONVERT,
    DST_FRAGMENT_POTENTIAL,
    DST_FRAGMENT_PERMEABILITY,
    encode_reaction_v3,
)


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides) -> M6Config:
    base = dict(
        seed=9661,
        grid=12,
        n_init=6,
        n_max=24,
        max_contacts=256,
        max_junctions=128,
        genome_max_instructions=64,
        signal_channels=2,
        material_scale=1000,
        total_material_mass=24.0,
        init_body_mass=1.0,
        noise=0.0,
        standing_variation_copy_rounds=1,
    )
    base.update(overrides)
    return M6Config(**base)


def _digest(e: M6Engine) -> str:
    h = hashlib.sha256()
    h.update(str(e.t).encode())
    for owner, names in (
        (e.units, (
            "phase","pos_x","pos_y","vel_x","vel_y","work_energy","material","pid","birth_step",
            "genome_len","genome_lo","genome_hi","state","surface_signal","last_junction_energy_flow",
            "last_material_flow","interface_state","builder_slot","builder_pid",
            "copy_progress","copy_target_len","copy_base_len","copy_struct_kind","copy_struct_pos",
            "copy_dup_src","copy_dup_len","fragment_source_slot","fragment_source_pid",
            "fragment_progress","fragment_target_len","fragment_copy_credit","fragment_source_start","fragment_receiver_pos",
            "fragment_mode","fragment_interface_kind","fragment_interface_slot","fragment_buffer_lo","fragment_buffer_hi",
        )),
        (e.fields, (
            "free_material","detrital_energy","signal_a","signal_b","persistent_substrate",
            "pump_fractional_credit",
        )),
        (e.junctions, ("alive","a","b","strength","permeability","rest_length","last_energy_flow")),
    ):
        for name in names:
            a = np.ascontiguousarray(getattr(owner, name).to_numpy())
            h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    h.update(b"A" if e.fields.signal_is_a else b"B")
    for field in (
        e.construction.pid_counter,
        e.construction.unit_capacity_blocked,
        e.construction.genome_capacity_blocked,
        e.hgt.genome_capacity_blocked,
        e.contacts.capacity_blocked,
        e.junctions.capacity_blocked,
    ):
        h.update(np.ascontiguousarray(field.to_numpy()).tobytes())
    return h.hexdigest()


def test_complete_engine_exact_material_and_energy_ledger_for_multiple_steps():
    e = M6Engine(_cfg(), standing_variation=False)
    matter0 = e.material_total_micro_host()
    for _ in range(6):
        before = e.stored_energy_host()
        e.step()
        after = e.stored_energy_host()
        assert e.material_total_micro_host() == matter0
        expected = float(e.fields.pump_system_energy_added[None]) - float(e.fields.explicit_energy_dissipated[None])
        assert after - before == pytest.approx(expected, abs=2.5e-5)
        assert e.capacity_counters_host() == {
            "unit": 0, "genome": 0, "hgt_genome": 0, "contact": 0, "junction": 0
        }


def test_same_seed_complete_world_is_bit_deterministic():
    cfg = _cfg(seed=9662)
    a = M6Engine(cfg, standing_variation=True)
    b = M6Engine(cfg, standing_variation=True)
    assert _digest(a) == _digest(b)
    for _ in range(4):
        a.step(); b.step()
    assert _digest(a) == _digest(b)


def test_ordinary_viable_core_can_grow_and_start_real_mass_bud_without_divide_opcode():
    cfg = _cfg(
        seed=9663,
        n_init=1,
        n_max=8,
        total_material_mass=8.0,
        init_work_energy=0.6,
        maintenance_per_mass=0.0001,
        transport_cap_mass=0.08,
        conversion_cap_mass=0.08,
        build_material_cap_mass=0.12,
        copy_bandwidth_instructions=4,
        noise=0.0,
        standing_variation_copy_rounds=0,
    )
    e = M6Engine(cfg, standing_variation=False)
    # This is an integration gate for the complete growth->bud path, not an ecology-timescale
    # experiment. Put the already-conserved free inventory under the founder so uptake is not
    # limited by a tiny 12x12 test world's spatial dilution.
    free = e.fields.free_material.to_numpy()
    free_total = int(free.astype(np.int64).sum())
    free[:] = 0
    x = int(np.floor(float(e.units.pos_x.to_numpy()[0]))) % cfg.grid
    y = int(np.floor(float(e.units.pos_y.to_numpy()[0]))) % cfg.grid
    free[0, y, x] = free_total
    e.fields.free_material.from_numpy(free)
    initial_mass = float(e.units.body_mass_host()[0])
    max_mass = initial_mass
    saw_construction_or_descendant = False
    for _ in range(120):
        e.step()
        max_mass = max(max_mass, float(e.units.body_mass_host()[0]))
        _, constructing = e.structure_counts()
        if constructing > 0 or int(e.construction.pid_counter[0]) > cfg.n_init:
            saw_construction_or_descendant = True
            break
    assert max_mass > initial_mass
    assert saw_construction_or_descendant
    assert e.material_total_micro_host() == cfg.total_material_micro()


def test_e9_tiny_real_seed_reaches_next_reaction_instead_of_same_step_leak_gate():
    cfg = _cfg(
        seed=9670,
        grid=8,
        n_init=1,
        n_max=4,
        max_contacts=32,
        max_junctions=16,
        genome_max_instructions=16,
        material_scale=1024,
        total_material_mass=3.0,
        init_body_mass=1.0,
        init_work_energy=0.2,
        construction_seed_cap_mass=0.08,
        structure_leak_cap_mass=0.01,
        copy_bandwidth_instructions=1,
        copy_cost_per_instruction=0.0,
        copy_point_error_rate=0.0,
        copy_channel_remap_rate=0.0,
        copy_insert_rate=0.0,
        copy_delete_rate=0.0,
        copy_duplicate_rate=0.0,
        standing_variation_copy_rounds=0,
        movement_cost=0.0,
        noise=0.0,
        environment_pump_rate=0.0,
    )
    e = M6Engine(cfg, seed_ancestor_program=False, standing_variation=False)
    u = e.units

    # Word 0 is deliberately useful to the child: downhill S0->S1 chemistry creates work.
    # Word 1 creates a small build request: 0.125*tanh(1) ~= 0.0952, so with an 81-micro
    # seed cap the real seed is only 7 micro, below the 10-micro full-shortfall leak cap.
    words = [
        encode_reaction_v3(SRC_CONST_ONE, DST_MATERIAL_CONVERT, gain=1.0, selector=0),
        encode_reaction_v3(SRC_CONST_ONE, DST_BUILD_EFFORT, gain=0.125),
    ]
    lo = u.genome_lo.to_numpy(); hi = u.genome_hi.to_numpy(); ln = u.genome_len.to_numpy()
    lo[0, :] = 0; hi[0, :] = 0
    for g, (wlo, whi) in enumerate(words):
        lo[0, g] = np.uint32(wlo); hi[0, g] = np.uint32(whi)
    ln[0] = len(words)
    u.genome_lo.from_numpy(lo); u.genome_hi.from_numpy(hi); u.genome_len.from_numpy(ln)

    matter0 = e.material_total_micro_host()
    e.step()
    phase = u.phase.to_numpy(); material = u.material.to_numpy(); glen = u.genome_len.to_numpy()
    child_micro = int(material[1].sum())
    assert int(phase[1]) == 1
    assert 1 <= child_micro <= cfg.mass_cap_to_micro(cfg.structure_leak_cap_mass)
    assert int(glen[1]) == 1
    assert int(e.t - int(u.birth_step.to_numpy()[1])) == 0
    assert e.material_total_micro_host() == matter0

    # The preloaded word is first allowed to execute here. It converts the child's S0 matter
    # downhill before maintenance, producing real work and proving there was no birth-step
    # lifecycle exemption or free energy involved.
    child_s1_before = int(material[1, 1])
    e.step()
    material2 = u.material.to_numpy(); work2 = u.work_energy.to_numpy(); phase2 = u.phase.to_numpy()
    assert int(phase2[1]) == 1
    assert int(material2[1, 1]) > child_s1_before
    assert float(work2[1]) > 0.0
    assert int(e.t - int(u.birth_step.to_numpy()[1])) == 1
    assert e.material_total_micro_host() == matter0


def test_negative_fragment_permeability_means_closed_channel_after_paid_preprocessing():
    cfg = _cfg(n_init=1, n_max=2, total_material_mass=2.0, noise=0.0)
    e = M6Engine(cfg, standing_variation=False)
    u = e.units
    p = u.fragment_permeability.to_numpy(); p[0] = -2.0; u.fragment_permeability.from_numpy(p)
    pot = u.fragment_potential.to_numpy(); pot[0] = 1.0; u.fragment_potential.from_numpy(pot)
    # Frozen E6 uses max(0, permeability) at both endpoints; negative output is a closed channel,
    # not a separate resistance mechanism.
    from alife.gpu import m6_contact_kernels as ck
    ck.prepare_interface_physics_and_pay(
        u.phase,u.work_energy,u.interface_barrier,u.surface_work,u.material_potential,
        u.junction_energy_potential,u.fragment_potential,u.fragment_permeability,u.interface_state,
        e.fields.explicit_energy_dissipated,u.active_slots,u.active_count,u.N,
        cfg.interface_barrier_base,cfg.barrier_work_scale,
        cfg.barrier_cost_per_unit,cfg.surface_work_cost_per_unit,cfg.material_potential_cost_per_unit,
        cfg.junction_energy_potential_cost_per_unit,cfg.fragment_potential_cost_per_unit,
        cfg.fragment_permeability_cost_per_unit,
    )
    assert float(u.fragment_permeability.to_numpy()[0]) == pytest.approx(0.0, abs=1e-8)


def test_new_hgt_session_is_registered_this_step_but_cannot_copy_until_next_step():
    cfg = _cfg(
        seed=9664,
        n_init=2,
        n_max=4,
        total_material_mass=4.0,
        genome_max_instructions=16,
        standing_variation_copy_rounds=0,
        maintenance_per_mass=0.0,
        movement_cost=0.0,
        noise=0.0,
        fragment_potential_cost_per_unit=0.0,
        fragment_permeability_cost_per_unit=0.0,
        fragment_copy_bandwidth_instructions=1,
        fragment_copy_cost_per_instruction=0.001,
        copy_point_error_rate=0.0,
        copy_channel_remap_rate=0.0,
    )
    e = M6Engine(cfg, seed_ancestor_program=False, standing_variation=False)
    u = e.units

    # Keep two ordinary bodies in geometric contact. Their only genome difference is the sign
    # of a low-level hereditary potential; both pay/open the same hereditary permeability.
    x = u.pos_x.to_numpy(); y = u.pos_y.to_numpy()
    x[:2] = [5.0, 5.5]; y[:2] = [5.0, 5.0]
    u.pos_x.from_numpy(x); u.pos_y.from_numpy(y)
    source_words = [
        encode_reaction_v3(SRC_CONST_ONE, DST_FRAGMENT_POTENTIAL, gain=2.0),
        encode_reaction_v3(SRC_CONST_ONE, DST_FRAGMENT_PERMEABILITY, gain=2.0),
        encode_reaction_v3(SRC_CONST_ONE, DST_FRAGMENT_POTENTIAL, gain=1.0),
        encode_reaction_v3(SRC_CONST_ONE, DST_FRAGMENT_PERMEABILITY, gain=1.0),
    ]
    receiver_words = [
        encode_reaction_v3(SRC_CONST_ONE, DST_FRAGMENT_POTENTIAL, gain=-2.0),
        encode_reaction_v3(SRC_CONST_ONE, DST_FRAGMENT_PERMEABILITY, gain=2.0),
        encode_reaction_v3(SRC_CONST_ONE, DST_FRAGMENT_POTENTIAL, gain=-1.0),
        encode_reaction_v3(SRC_CONST_ONE, DST_FRAGMENT_PERMEABILITY, gain=1.0),
    ]
    lo = u.genome_lo.to_numpy(); hi = u.genome_hi.to_numpy(); ln = u.genome_len.to_numpy()
    lo[:2, :] = 0; hi[:2, :] = 0
    for p, words in enumerate((source_words, receiver_words)):
        for g, (wlo, whi) in enumerate(words):
            lo[p, g] = np.uint32(wlo); hi[p, g] = np.uint32(whi)
        ln[p] = len(words)
    u.genome_lo.from_numpy(lo); u.genome_hi.from_numpy(hi); u.genome_len.from_numpy(ln)
    before_receiver = (
        u.genome_len.to_numpy()[1],
        u.genome_lo.to_numpy()[1].copy(),
        u.genome_hi.to_numpy()[1].copy(),
    )

    e.step()
    assert int(u.fragment_mode.to_numpy()[1]) in (1, 2)
    assert int(u.fragment_source_slot.to_numpy()[1]) == 0
    assert int(u.fragment_progress.to_numpy()[1]) == 0
    assert int(u.genome_len.to_numpy()[1]) == int(before_receiver[0])
    assert np.array_equal(u.genome_lo.to_numpy()[1], before_receiver[1])
    assert np.array_equal(u.genome_hi.to_numpy()[1], before_receiver[2])

    # E7/E13: only on the following step may the pre-existing session accumulate/consume
    # hereditary bandwidth. Information transport is continuous, so a sub-unit drive may add
    # fractional copy credit without completing a whole instruction in this step.
    e.step()
    progress = int(u.fragment_progress.to_numpy()[1])
    credit = float(u.fragment_copy_credit.to_numpy()[1])
    # A one-word fragment may atomically commit and clear the session. Otherwise the still-open
    # stream must have made strictly positive information progress, either by copying a whole
    # instruction or by retaining positive fractional credit. Both outcomes prove no same-step
    # start+copy while preserving E13's continuous-rate law.
    if int(u.fragment_mode.to_numpy()[1]) == 0:
        assert progress == 0
        assert int(u.genome_len.to_numpy()[1]) != int(before_receiver[0]) or not np.array_equal(
            u.genome_lo.to_numpy()[1], before_receiver[1]
        )
    else:
        assert progress > 0 or credit > 0.0


def test_full_scientific_preview_exposes_hgt_controls_read_only(tmp_path):
    cfg = _cfg(
        n_init=2,
        n_max=8,
        total_material_mass=8.0,
        standing_variation_copy_rounds=0,
    )
    e = M6Engine(cfg, seed_ancestor_program=False, standing_variation=False)
    u = e.units
    pot = u.fragment_potential.to_numpy(); perm = u.fragment_permeability.to_numpy()
    pot[:2] = [0.75, -0.25]; perm[:2] = [0.5, 0.125]
    u.fragment_potential.from_numpy(pot); u.fragment_permeability.from_numpy(perm)
    phase0 = u.phase.to_numpy().copy()
    material0 = u.material.to_numpy().copy()
    energy0 = u.work_energy.to_numpy().copy()

    meta = write_m6_preview_snapshot(e, tmp_path, world_id="test", display_name="test")
    with np.load(tmp_path / meta["state_file"], allow_pickle=False) as arrays:
        assert np.allclose(arrays["fragment_potential"][:2], [0.75, -0.25])
        assert np.allclose(arrays["fragment_permeability"][:2], [0.5, 0.125])

    assert np.array_equal(u.phase.to_numpy(), phase0)
    assert np.array_equal(u.material.to_numpy(), material0)
    assert np.array_equal(u.work_energy.to_numpy(), energy0)
