"""M5 live finite-bandwidth copy mutation gates."""
from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m5_config import M5Config
from alife.gpu.m5_engine import M5Engine
from alife.gpu.m5_reaction import (
    SRC_CONST_ONE,
    DST_BUILD_EFFORT,
    DST_BUILD_OFFSET_X,
    DST_TEMPLATE_WEIGHT,
    encode_reaction,
)
from alife.gpu.m5_units import ACTIVE, NASCENT


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def _cfg(**kw) -> M5Config:
    d = dict(
        seed=9501, grid=16, n_init=1, n_max=3, max_bonds=8,
        genome_max_instructions=16, chemical_channels=1, total_matter_quanta=2,
        init_energy=2.0, resource_base=1.0, resource_patch=0.0, resource_regen=0.0,
        uptake_cap=0.0, uptake_scale=0.0, chemical_diffusion=0.0, chemical_decay=1.0,
        damage_base=0.0, damage_patch=0.0, maintenance=0.0,
        reaction_exec_cost_per_instruction=0.0, movement_cost=0.0, force_scale=0.0, noise=0.0,
        unit_radius=0.25, contact_radius=0.2, repulsion_k=0.0, contact_damage_k=0.0,
        bond_radius=0.8, bond_rest_length=0.6, bond_spring_k=0.0,
        bond_break_distance=1.5, bond_create_cost=0.0, bond_maintenance_cost=0.0, bond_flux_k=0.0,
        construction_radius=1.0, construction_threshold=0.5, construction_start_cost=0.0,
        construction_energy_scale=0.05, construction_min_seed_energy=0.05,
        construction_max_seed_energy=0.05, copy_bandwidth_instructions=16,
        copy_cost_per_instruction=0.0, copy_point_error_rate=0.0,
        copy_insert_rate=0.0, copy_delete_rate=0.0, copy_duplicate_rate=0.0,
        construction_timeout_steps=32,
    )
    d.update(kw)
    return M5Config(**d)


def _parent_genome():
    return [
        encode_reaction(SRC_CONST_ONE, DST_BUILD_EFFORT, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_OFFSET_X, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_TEMPLATE_WEIGHT, gain=1.0),
    ]


def _prepare(eng: M5Engine):
    x = eng.units.pos_x.to_numpy(); y = eng.units.pos_y.to_numpy()
    x[0], y[0] = 5.25, 5.25
    eng.units.pos_x.from_numpy(x.astype(np.float32)); eng.units.pos_y.from_numpy(y.astype(np.float32))
    seq = _parent_genome()
    lo = eng.units.genome_lo.to_numpy(); hi = eng.units.genome_hi.to_numpy(); ln = eng.units.genome_len.to_numpy()
    for g,(a,b) in enumerate(seq): lo[0,g]=np.uint32(a); hi[0,g]=np.uint32(b)
    ln[0]=len(seq)
    eng.units.genome_lo.from_numpy(lo); eng.units.genome_hi.from_numpy(hi); eng.units.genome_len.from_numpy(ln.astype(np.int32))
    m = eng.fields.free_matter.to_numpy(); total=int(m.sum()); m[:]=0; m[5,5]=total
    eng.fields.free_matter.from_numpy(m.astype(np.int32)); eng._rebuild_structural_indices()
    return seq


def _spawn_and_finish(cfg: M5Config):
    eng=M5Engine(cfg, seed_ancestor_program=False); parent=_prepare(eng)
    eng.step()
    phase=eng.units.phase.to_numpy(); child=int(np.flatnonzero(phase==NASCENT)[0])
    kind=int(eng.units.copy_struct_kind.to_numpy()[child]); target=int(eng.units.copy_target_len.to_numpy()[child])
    for _ in range(8):
        if int(eng.units.phase.to_numpy()[child])==ACTIVE: break
        eng.step()
    assert int(eng.units.phase.to_numpy()[child])==ACTIVE
    L=int(eng.units.genome_len.to_numpy()[child])
    lo=eng.units.genome_lo.to_numpy()[child,:L].copy(); hi=eng.units.genome_hi.to_numpy()[child,:L].copy()
    return eng,parent,child,kind,target,lo,hi


def test_point_mutation_flips_exactly_one_bit_per_copied_instruction_when_probability_one():
    eng,parent,child,kind,target,lo,hi=_spawn_and_finish(_cfg(copy_point_error_rate=1.0))
    assert kind==0 and target==len(parent)
    parent_lo=np.asarray([x[0] for x in parent],dtype=np.uint32); parent_hi=np.asarray([x[1] for x in parent],dtype=np.uint32)
    for g in range(len(parent)):
        diff=(int(lo[g])^int(parent_lo[g])) | ((int(hi[g])^int(parent_hi[g]))<<32)
        assert diff != 0 and (diff & (diff-1)) == 0


@pytest.mark.parametrize(
    "overrides, expected_kind, length_check",
    [
        ({"copy_insert_rate":1.0}, 2, lambda L,base: L==base+1),
        ({"copy_delete_rate":1.0}, 1, lambda L,base: L==base-1),
        ({"copy_duplicate_rate":1.0}, 3, lambda L,base: L>base),
    ],
    ids=["insert","delete","duplicate"],
)
def test_structural_mutation_occurs_in_real_nascent_copy(overrides, expected_kind, length_check):
    eng,parent,child,kind,target,lo,hi=_spawn_and_finish(_cfg(**overrides))
    assert kind==expected_kind
    assert target==len(lo)
    assert length_check(len(lo),len(parent))
    assert eng.capacity_counters_host()["genome"]==0


def test_no_mutation_is_exact_copy_through_same_physical_path():
    eng,parent,child,kind,target,lo,hi=_spawn_and_finish(_cfg())
    assert kind==0 and target==len(parent)
    assert np.array_equal(lo,np.asarray([x[0] for x in parent],dtype=np.uint32))
    assert np.array_equal(hi,np.asarray([x[1] for x in parent],dtype=np.uint32))
