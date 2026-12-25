"""Adversarial M6 checkpoint gates: open HGT/construction persistence and corruption rejection."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m6_checkpoint import load_checkpoint, load_latest, save_checkpoint, state_digest
from alife.gpu.m6_config import M6Config
from alife.gpu.m6_engine import M6Engine
from alife.gpu.m6_units import STRUCTURE


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def _install_rich_persistent_state(e: M6Engine) -> None:
    u, j = e.units, e.junctions
    alive=j.alive.to_numpy(); a=j.a.to_numpy(); b=j.b.to_numpy(); strength=j.strength.to_numpy()
    perm=j.permeability.to_numpy(); rest=j.rest_length.to_numpy(); last=j.last_energy_flow.to_numpy()
    alive[0]=1; a[0]=0; b[0]=1; strength[0]=0.75; perm[0]=0.65; rest[0]=0.8; last[0]=0.007
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b); j.strength.from_numpy(strength)
    j.permeability.from_numpy(perm); j.rest_length.from_numpy(rest); j.last_energy_flow.from_numpy(last)

    src=u.fragment_source_slot.to_numpy(); spid=u.fragment_source_pid.to_numpy()
    prog=u.fragment_progress.to_numpy(); targ=u.fragment_target_len.to_numpy(); credit=u.fragment_copy_credit.to_numpy()
    sstart=u.fragment_source_start.to_numpy(); rpos=u.fragment_receiver_pos.to_numpy()
    mode=u.fragment_mode.to_numpy(); kind=u.fragment_interface_kind.to_numpy(); edge=u.fragment_interface_slot.to_numpy()
    blo=u.fragment_buffer_lo.to_numpy(); bhi=u.fragment_buffer_hi.to_numpy()
    src[1]=0; spid[1]=int(u.pid.to_numpy()[0]); prog[1]=1; targ[1]=2; credit[1]=0.375; sstart[1]=0; rpos[1]=0
    mode[1]=2; kind[1]=2; edge[1]=0
    blo[1,0]=u.genome_lo.to_numpy()[0,0]; bhi[1,0]=u.genome_hi.to_numpy()[0,0]
    u.fragment_source_slot.from_numpy(src); u.fragment_source_pid.from_numpy(spid)
    u.fragment_progress.from_numpy(prog); u.fragment_target_len.from_numpy(targ); u.fragment_copy_credit.from_numpy(credit)
    u.fragment_source_start.from_numpy(sstart); u.fragment_receiver_pos.from_numpy(rpos)
    u.fragment_mode.from_numpy(mode); u.fragment_interface_kind.from_numpy(kind); u.fragment_interface_slot.from_numpy(edge)
    u.fragment_buffer_lo.from_numpy(blo); u.fragment_buffer_hi.from_numpy(bhi)

    phase=u.phase.to_numpy(); material=u.material.to_numpy(); energy=u.work_energy.to_numpy()
    child=3; builder=2; moved=50
    phase[child]=STRUCTURE; material[builder,0]-=moved; material[child,0]=moved; energy[child]=0.01
    u.phase.from_numpy(phase); u.material.from_numpy(material); u.work_energy.from_numpy(energy)
    bs=u.builder_slot.to_numpy(); bp=u.builder_pid.to_numpy()
    cp=u.copy_progress.to_numpy(); ctl=u.copy_target_len.to_numpy(); cbl=u.copy_base_len.to_numpy()
    bs[child]=builder; bp[child]=int(u.pid.to_numpy()[builder])
    cp[child]=1; ctl[child]=3; cbl[child]=3
    u.builder_slot.from_numpy(bs); u.builder_pid.from_numpy(bp)
    u.copy_progress.from_numpy(cp); u.copy_target_len.from_numpy(ctl); u.copy_base_len.from_numpy(cbl)
    glo=u.genome_lo.to_numpy(); ghi=u.genome_hi.to_numpy(); glo[child,0]=glo[builder,0]; ghi[child,0]=ghi[builder,0]
    u.genome_lo.from_numpy(glo); u.genome_hi.from_numpy(ghi)
    e.hgt.genome_capacity_blocked[0]=3
    e._rebuild_junction_index()


def test_checkpoint_preserves_hgt_edge_identity_construction_relation_and_exact_continuation(tmp_path):
    cfg=M6Config(seed=9672,grid=10,n_init=3,n_max=12,max_contacts=128,max_junctions=64,
        genome_max_instructions=48,signal_channels=2,material_scale=1000,total_material_mass=12.0,
        init_body_mass=1.0,noise=0.0,standing_variation_copy_rounds=0)
    continuous=M6Engine(cfg,standing_variation=False)
    continuous.step(); _install_rich_persistent_state(continuous)
    matter0=continuous.material_total_micro_host()
    save_checkpoint(continuous,tmp_path,keep=2); frozen=state_digest(continuous)
    restored=load_latest(tmp_path)
    assert state_digest(restored)==frozen
    assert int(restored.units.fragment_interface_slot.to_numpy()[1])==0
    assert int(restored.units.fragment_progress.to_numpy()[1])==1
    assert float(restored.units.fragment_copy_credit.to_numpy()[1])==pytest.approx(0.375)
    assert int(restored.units.phase.to_numpy()[3])==STRUCTURE
    assert int(restored.units.builder_slot.to_numpy()[3])==2
    assert int(restored.hgt.genome_capacity_blocked[0])==3
    assert restored.material_total_micro_host()==matter0
    for _ in range(2):
        continuous.step(); restored.step()
    assert state_digest(restored)==state_digest(continuous)
    assert restored.material_total_micro_host()==matter0


def test_checkpoint_rejects_non_m6_metadata(tmp_path):
    meta=Path(tmp_path)/"wrong.json"
    meta.write_text(json.dumps({"engine":"M5Engine","format_version":1}),encoding="utf-8")
    with pytest.raises(ValueError,match="M6 checkpoint"):
        load_checkpoint(meta)


def test_checkpoint_sha256_corruption_is_rejected(tmp_path):
    cfg=M6Config(seed=9673,grid=8,n_init=2,n_max=8,max_contacts=64,max_junctions=32,
        genome_max_instructions=32,signal_channels=2,material_scale=1000,total_material_mass=8.0)
    e=M6Engine(cfg,standing_variation=False)
    latest=save_checkpoint(e,tmp_path,keep=1)
    state_path=Path(tmp_path)/latest["state_file"]
    data=bytearray(state_path.read_bytes()); data[len(data)//2]^=0x01; state_path.write_bytes(data)
    with pytest.raises(IOError,match="SHA256"):
        load_latest(tmp_path)


def test_checkpoint_v5_preserves_long_coordinates_pid_counter_and_hgt_credit_exactly(tmp_path):
    cfg=M6Config(seed=9674,grid=8,n_init=2,n_max=8,max_contacts=64,max_junctions=32,
        genome_max_instructions=32,signal_channels=2,material_scale=1000,total_material_mass=8.0,
        standing_variation_copy_rounds=0)
    e=M6Engine(cfg,standing_variation=False)
    high_pid=(1<<32)+12345
    pid=e.units.pid.to_numpy(); pid[0]=high_pid; e.units.pid.from_numpy(pid)
    e.t=(1<<32)+99999
    birth=e.units.birth_step.to_numpy(); birth[0]=(1<<32)+23456; e.units.birth_step.from_numpy(birth)
    e.construction.pid_counter[0]=(1<<32)+54321
    credit=e.units.fragment_copy_credit.to_numpy(); credit[1]=0.625; e.units.fragment_copy_credit.from_numpy(credit)
    frozen=state_digest(e)
    latest=save_checkpoint(e,tmp_path,keep=1)
    meta=json.loads((Path(tmp_path)/latest["meta_file"]).read_text(encoding="utf-8-sig"))
    assert int(meta["format_version"])==5
    restored=load_latest(tmp_path)
    assert int(restored.t)==int(e.t)
    assert int(restored.units.pid.to_numpy()[0])==high_pid
    assert int(restored.units.birth_step.to_numpy()[0])==(1<<32)+23456
    assert int(restored.construction.pid_counter[0])==(1<<32)+54321
    assert float(restored.units.fragment_copy_credit.to_numpy()[1])==pytest.approx(0.625)
    assert restored.units.pid.to_numpy().dtype==np.int64
    assert state_digest(restored)==frozen


def test_checkpoint_v1_int32_pid_and_age_migrate_explicitly_to_v5_runtime(tmp_path):
    cfg=M6Config(seed=9675,grid=8,n_init=2,n_max=8,max_contacts=64,max_junctions=32,
        genome_max_instructions=32,signal_channels=2,material_scale=1000,total_material_mass=8.0,
        standing_variation_copy_rounds=0)
    e=M6Engine(cfg,standing_variation=False)
    e.t=17
    birth=e.units.birth_step.to_numpy(); birth[0]=3; birth[1]=9; e.units.birth_step.from_numpy(birth)
    latest=save_checkpoint(e,tmp_path,keep=1)
    root=Path(tmp_path)
    state_path=root/latest["state_file"]
    meta_path=root/latest["meta_file"]

    meta=json.loads(meta_path.read_text(encoding="utf-8-sig"))
    with np.load(state_path,allow_pickle=False) as src:
        arrays={name:np.array(src[name],copy=True) for name in src.files}
    expected_birth=arrays["unit__birth_step"].astype(np.int64).copy()
    arrays["unit__age"]=(np.int64(meta["step"])-arrays.pop("unit__birth_step")).astype(np.int32)
    arrays.pop("unit__fragment_copy_credit")
    for name in ("unit__pid","unit__builder_pid","unit__fragment_source_pid"):
        arrays[name]=arrays[name].astype(np.int32)
    arrays["counter__construction__pid_counter"]=arrays[
        "counter__construction__pid_counter"
    ].astype(np.int32)
    with open(state_path,"wb") as fh:
        np.savez(fh,**arrays)

    sha=hashlib.sha256(state_path.read_bytes()).hexdigest()
    meta["format_version"]=1
    meta["state_sha256"]=sha
    meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2,sort_keys=True),encoding="utf-8")

    restored=load_checkpoint(meta_path)
    assert restored.units.pid.to_numpy().dtype==np.int64
    assert restored.units.builder_pid.to_numpy().dtype==np.int64
    assert restored.units.fragment_source_pid.to_numpy().dtype==np.int64
    assert restored.units.birth_step.to_numpy().dtype==np.int64
    assert np.array_equal(restored.units.birth_step.to_numpy(),expected_birth)
    assert np.all(restored.units.fragment_copy_credit.to_numpy()==0.0)
    assert restored.units.pid.to_numpy().tolist()==arrays["unit__pid"].astype(np.int64).tolist()
    assert int(restored.construction.pid_counter[0])==int(
        arrays["counter__construction__pid_counter"][0]
    )


def test_checkpoint_v4_negative_relation_pid_sentinels_migrate_to_v5_nonnegative_domain(tmp_path):
    cfg=M6Config(seed=9677,grid=8,n_init=2,n_max=8,max_contacts=64,max_junctions=32,
        genome_max_instructions=32,signal_channels=2,material_scale=1000,total_material_mass=8.0,
        standing_variation_copy_rounds=0)
    e=M6Engine(cfg,standing_variation=False)
    latest=save_checkpoint(e,tmp_path,keep=1)
    root=Path(tmp_path); state_path=root/latest["state_file"]; meta_path=root/latest["meta_file"]
    with np.load(state_path,allow_pickle=False) as src:
        arrays={name:np.array(src[name],copy=True) for name in src.files}
    arrays["unit__builder_pid"][2:]=-1
    arrays["unit__fragment_source_pid"][2:]=-1
    with open(state_path,"wb") as fh:
        np.savez(fh,**arrays)
    meta=json.loads(meta_path.read_text(encoding="utf-8-sig"))
    meta["format_version"]=4
    meta["state_sha256"]=hashlib.sha256(state_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2,sort_keys=True),encoding="utf-8")

    restored=load_checkpoint(meta_path)
    assert np.all(restored.units.builder_pid.to_numpy()[2:]==0)
    assert np.all(restored.units.fragment_source_pid.to_numpy()[2:]==0)


def test_checkpoint_v5_rejects_negative_relation_pid_coordinates(tmp_path):
    cfg=M6Config(seed=9678,grid=8,n_init=2,n_max=8,max_contacts=64,max_junctions=32,
        genome_max_instructions=32,signal_channels=2,material_scale=1000,total_material_mass=8.0,
        standing_variation_copy_rounds=0)
    e=M6Engine(cfg,standing_variation=False)
    latest=save_checkpoint(e,tmp_path,keep=1)
    root=Path(tmp_path); state_path=root/latest["state_file"]; meta_path=root/latest["meta_file"]
    with np.load(state_path,allow_pickle=False) as src:
        arrays={name:np.array(src[name],copy=True) for name in src.files}
    arrays["unit__builder_pid"][2]=-1
    with open(state_path,"wb") as fh:
        np.savez(fh,**arrays)
    meta=json.loads(meta_path.read_text(encoding="utf-8-sig"))
    meta["state_sha256"]=hashlib.sha256(state_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2,sort_keys=True),encoding="utf-8")
    with pytest.raises(ValueError,match="negative relation PID"):
        load_checkpoint(meta_path)


def test_checkpoint_v2_without_credit_migrates_open_hgt_session_with_zero_credit(tmp_path):
    cfg=M6Config(seed=9676,grid=8,n_init=2,n_max=8,max_contacts=64,max_junctions=32,
        genome_max_instructions=32,signal_channels=2,material_scale=1000,total_material_mass=8.0,
        standing_variation_copy_rounds=0)
    e=M6Engine(cfg,standing_variation=False)
    e.t=23
    birth=e.units.birth_step.to_numpy(); birth[0]=5; birth[1]=11; e.units.birth_step.from_numpy(birth)
    credit=e.units.fragment_copy_credit.to_numpy(); credit[1]=0.875; e.units.fragment_copy_credit.from_numpy(credit)
    latest=save_checkpoint(e,tmp_path,keep=1)
    root=Path(tmp_path); state_path=root/latest["state_file"]; meta_path=root/latest["meta_file"]
    meta=json.loads(meta_path.read_text(encoding="utf-8-sig"))
    with np.load(state_path,allow_pickle=False) as src:
        arrays={name:np.array(src[name],copy=True) for name in src.files if name!="unit__fragment_copy_credit"}
    expected_birth=arrays["unit__birth_step"].astype(np.int64).copy()
    arrays["unit__age"]=(np.int64(meta["step"])-arrays.pop("unit__birth_step")).astype(np.int32)
    with open(state_path,"wb") as fh:
        np.savez(fh,**arrays)
    meta["format_version"]=2
    meta["state_sha256"]=hashlib.sha256(state_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2,sort_keys=True),encoding="utf-8")
    restored=load_checkpoint(meta_path)
    assert np.all(restored.units.fragment_copy_credit.to_numpy()==0.0)
    assert np.array_equal(restored.units.birth_step.to_numpy(),expected_birth)
