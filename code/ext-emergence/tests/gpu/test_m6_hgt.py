"""M6 E4-E7/E13 hereditary-fragment gates."""
from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m6_config import M6Config
from alife.gpu.m6_contacts import M6Contacts
from alife.gpu.m6_fields import M6Fields
from alife.gpu.m6_hgt import M6HGT
from alife.gpu.m6_junctions import M6Junctions
from alife.gpu.m6_reaction import encode_reaction_v3
from alife.gpu.m6_units import M6Units
from alife.gpu import m6_ecology_kernels as ek
from alife.gpu import m6_hgt_kernels as hk


@pytest.fixture(autouse=True)
def _rt():
    ti.reset(); ti.init(arch=ti.vulkan); yield


def _cfg(**kw):
    d=dict(seed=9681,grid=8,n_init=3,n_max=6,max_contacts=16,max_junctions=16,
           genome_max_instructions=16,signal_channels=2,material_scale=1000,total_material_mass=6.0,
           init_body_mass=1.0,maintenance_per_mass=0.0,
           fragment_copy_bandwidth_instructions=1,fragment_copy_cost_per_instruction=0.02,
           copy_point_error_rate=0.0,copy_channel_remap_rate=0.0)
    d.update(kw); return M6Config(**d)


def _seed(u, p, words):
    lo=u.genome_lo.to_numpy(); hi=u.genome_hi.to_numpy(); ln=u.genome_len.to_numpy()
    lo[p,:]=0; hi[p,:]=0
    for i,(a,b) in enumerate(words): lo[p,i]=a; hi[p,i]=b
    ln[p]=len(words); u.genome_lo.from_numpy(lo); u.genome_hi.from_numpy(hi); u.genome_len.from_numpy(ln)


def _words(u,p):
    n=int(u.genome_len.to_numpy()[p]); lo=u.genome_lo.to_numpy(); hi=u.genome_hi.to_numpy()
    return [(int(lo[p,i]),int(hi[p,i])) for i in range(n)]


def _install_contact(c, a_slot=0, b_slot=1, permeability=1.0):
    c.count[0]=1
    a=c.a.to_numpy(); b=c.b.to_numpy(); p=c.permeability.to_numpy()
    a[0]=a_slot; b[0]=b_slot; p[0]=permeability
    c.a.from_numpy(a); c.b.from_numpy(b); c.permeability.from_numpy(p)


def _collect(u,c,j,h):
    hk.collect_fragment_candidates_serial(
        u.phase,u.pid,u.fragment_potential,u.fragment_permeability,
        c.count,c.a,c.b,c.permeability,j.alive,j.a,j.b,j.permeability,
        h.candidate_source,h.candidate_source_pid,h.candidate_kind,h.candidate_slot,
        h.candidate_drive,u.active_slots,u.active_count,u.N,j.B,
    )


def _start(u,h,cfg,step=0):
    hk.start_fragment_sessions_serial(
        u.phase,u.pid,u.genome_len,h.candidate_source,h.candidate_kind,h.candidate_slot,
        u.fragment_source_slot,u.fragment_source_pid,u.fragment_progress,u.fragment_target_len,
        u.fragment_copy_credit,u.fragment_source_start,u.fragment_receiver_pos,u.fragment_mode,
        u.fragment_interface_kind,u.fragment_interface_slot,u.fragment_buffer_lo,u.fragment_buffer_hi,
        h.genome_capacity_blocked,u.active_slots,u.active_count,u.N,u.L,cfg.seed,step,
    )


def _install_manual_contact_session(u, source=0, receiver=1, target_len=1):
    ss=u.fragment_source_slot.to_numpy(); sp=u.fragment_source_pid.to_numpy()
    prog=u.fragment_progress.to_numpy(); targ=u.fragment_target_len.to_numpy(); credit=u.fragment_copy_credit.to_numpy()
    sstart=u.fragment_source_start.to_numpy(); rpos=u.fragment_receiver_pos.to_numpy(); mode=u.fragment_mode.to_numpy()
    kind=u.fragment_interface_kind.to_numpy(); edge=u.fragment_interface_slot.to_numpy()
    ss[receiver]=source; sp[receiver]=int(u.pid.to_numpy()[source]); prog[receiver]=0; targ[receiver]=target_len
    credit[receiver]=0.0; sstart[receiver]=0; rpos[receiver]=0; mode[receiver]=2; kind[receiver]=1; edge[receiver]=-1
    u.fragment_source_slot.from_numpy(ss); u.fragment_source_pid.from_numpy(sp)
    u.fragment_progress.from_numpy(prog); u.fragment_target_len.from_numpy(targ); u.fragment_copy_credit.from_numpy(credit)
    u.fragment_source_start.from_numpy(sstart); u.fragment_receiver_pos.from_numpy(rpos)
    u.fragment_mode.from_numpy(mode); u.fragment_interface_kind.from_numpy(kind); u.fragment_interface_slot.from_numpy(edge)


def _progress(u,c,j,f,cfg,step=1,copy_cost=None,bandwidth=1):
    hk.progress_fragment_sessions_serial(
        u.phase,u.work_energy,u.pid,u.genome_len,u.genome_lo,u.genome_hi,
        u.fragment_potential,u.fragment_permeability,c.count,c.a,c.b,c.permeability,
        j.alive,j.a,j.b,j.permeability,u.fragment_source_slot,u.fragment_source_pid,
        u.fragment_progress,u.fragment_target_len,u.fragment_copy_credit,u.fragment_source_start,
        u.fragment_receiver_pos,u.fragment_mode,u.fragment_interface_kind,u.fragment_interface_slot,
        u.fragment_buffer_lo,u.fragment_buffer_hi,f.explicit_energy_dissipated,u.active_slots,u.active_count,u.N,u.L,j.B,bandwidth,
        cfg.seed,step,cfg.fragment_copy_cost_per_instruction if copy_cost is None else copy_cost,0.0,0.0,
    )


def _commit(u,h):
    hk.commit_completed_fragment_sessions_serial(
        u.phase,u.genome_len,u.genome_lo,u.genome_hi,u.state,u.scratch,
        u.fragment_source_slot,u.fragment_source_pid,u.fragment_progress,u.fragment_target_len,
        u.fragment_copy_credit,u.fragment_source_start,u.fragment_receiver_pos,u.fragment_mode,
        u.fragment_interface_kind,u.fragment_interface_slot,u.fragment_buffer_lo,u.fragment_buffer_hi,
        h.genome_capacity_blocked,u.active_slots,u.active_count,u.N,u.L,
    )


def test_candidate_uses_strongest_real_interface_drive():
    cfg=_cfg(); u=M6Units(cfg); c=M6Contacts(cfg); j=M6Junctions(cfg); h=M6HGT(cfg)
    c.count[0]=2; a=c.a.to_numpy(); b=c.b.to_numpy(); perm=c.permeability.to_numpy()
    a[:2]=[0,1]; b[:2]=[2,2]; perm[:2]=[0.4,1.0]
    c.a.from_numpy(a); c.b.from_numpy(b); c.permeability.from_numpy(perm)
    fp=u.fragment_potential.to_numpy(); fq=u.fragment_permeability.to_numpy()
    fp[:3]=[1.0,0.8,0.0]; fq[:3]=1.0; u.fragment_potential.from_numpy(fp); u.fragment_permeability.from_numpy(fq)
    _collect(u,c,j,h)
    assert int(h.candidate_source.to_numpy()[2])==1
    assert float(h.candidate_drive.to_numpy()[2])==pytest.approx(0.8,rel=2e-6)


def test_fragment_copy_is_paid_buffered_and_atomic_until_complete():
    cfg=_cfg(n_init=2,n_max=4,total_material_mass=4.0); u=M6Units(cfg); c=M6Contacts(cfg); j=M6Junctions(cfg); h=M6HGT(cfg); f=M6Fields(cfg)
    src=[encode_reaction_v3(i%26,(i+3)%22,gain=1.0) for i in range(8)]
    recv=[encode_reaction_v3((i+9)%26,(i+7)%22,gain=-1.0) for i in range(8)]
    _seed(u,0,src); _seed(u,1,recv); _install_contact(c)
    fp=u.fragment_potential.to_numpy(); fq=u.fragment_permeability.to_numpy(); fp[:2]=[1,-1]; fq[:2]=1
    u.fragment_potential.from_numpy(fp);u.fragment_permeability.from_numpy(fq)
    _collect(u,c,j,h); _start(u,h,cfg)
    L=int(u.fragment_target_len.to_numpy()[1]); assert 1<=L<=4
    assert float(u.fragment_copy_credit.to_numpy()[1])==pytest.approx(0.0)
    before=_words(u,1); e=u.work_energy.to_numpy(); e[1]=1.0; u.work_energy.from_numpy(e)
    ek.reset_energy_step_counters(f.pump_system_energy_added,f.pump_external_energy_draw,f.explicit_energy_dissipated)
    for step in range(1,L+1):
        _progress(u,c,j,f,cfg,step=step)
        assert _words(u,1)==before
    assert float(f.explicit_energy_dissipated[None])==pytest.approx(L*0.02,abs=3e-6)
    _commit(u,h)
    assert _words(u,1)!=before
    assert int(u.fragment_mode.to_numpy()[1])==0
    assert float(u.fragment_copy_credit.to_numpy()[1])==pytest.approx(0.0)


def test_recreated_same_pair_junction_does_not_resume_old_session():
    cfg=_cfg(n_init=2,n_max=4,total_material_mass=4.0); u=M6Units(cfg); c=M6Contacts(cfg); j=M6Junctions(cfg); h=M6HGT(cfg); f=M6Fields(cfg)
    words=[encode_reaction_v3(i%26,i%22,gain=1.0) for i in range(8)]; _seed(u,0,words); _seed(u,1,words)
    alive=j.alive.to_numpy(); a=j.a.to_numpy(); b=j.b.to_numpy(); p=j.permeability.to_numpy()
    alive[0]=1;a[0]=0;b[0]=1;p[0]=1;j.alive.from_numpy(alive);j.a.from_numpy(a);j.b.from_numpy(b);j.permeability.from_numpy(p)
    fp=u.fragment_potential.to_numpy(); fq=u.fragment_permeability.to_numpy(); fp[:2]=[1,-1]; fq[:2]=1
    u.fragment_potential.from_numpy(fp);u.fragment_permeability.from_numpy(fq)
    _collect(u,c,j,h); _start(u,h,cfg)
    assert int(u.fragment_interface_slot.to_numpy()[1])==0
    alive[0]=0;a[0]=-1;b[0]=-1;p[0]=0; alive[1]=1;a[1]=0;b[1]=1;p[1]=1
    j.alive.from_numpy(alive);j.a.from_numpy(a);j.b.from_numpy(b);j.permeability.from_numpy(p)
    ek.reset_energy_step_counters(f.pump_system_energy_added,f.pump_external_energy_draw,f.explicit_energy_dissipated)
    _progress(u,c,j,f,cfg,step=1)
    assert int(u.fragment_mode.to_numpy()[1])==0
    assert int(u.fragment_progress.to_numpy()[1])==0
    assert float(u.fragment_copy_credit.to_numpy()[1])==pytest.approx(0.0)


@pytest.mark.parametrize("source_perm,receiver_perm",[(1.0,0.0),(0.0,1.0)])
def test_e13_either_endpoint_can_open_hereditary_subchannel(source_perm,receiver_perm):
    cfg=_cfg(n_init=2,n_max=4,total_material_mass=4.0); u=M6Units(cfg); c=M6Contacts(cfg); j=M6Junctions(cfg); h=M6HGT(cfg)
    _install_contact(c)
    fp=u.fragment_potential.to_numpy(); fq=u.fragment_permeability.to_numpy()
    fp[:2]=[1.0,0.0]; fq[:2]=[source_perm,receiver_perm]
    u.fragment_potential.from_numpy(fp); u.fragment_permeability.from_numpy(fq)
    _collect(u,c,j,h)
    assert int(h.candidate_source.to_numpy()[1])==0
    assert float(h.candidate_drive.to_numpy()[1])==pytest.approx(1.0,abs=1e-6)


def test_e13_closed_hereditary_subchannel_has_no_candidate_even_with_potential_difference():
    cfg=_cfg(n_init=2,n_max=4,total_material_mass=4.0); u=M6Units(cfg); c=M6Contacts(cfg); j=M6Junctions(cfg); h=M6HGT(cfg)
    _install_contact(c)
    fp=u.fragment_potential.to_numpy(); fq=u.fragment_permeability.to_numpy(); fp[:2]=[1.0,0.0]; fq[:2]=0.0
    u.fragment_potential.from_numpy(fp); u.fragment_permeability.from_numpy(fq)
    _collect(u,c,j,h)
    assert int(h.candidate_source.to_numpy()[1])==-1
    assert float(h.candidate_drive.to_numpy()[1])==pytest.approx(0.0)


def test_e13_fractional_drive_accumulates_credit_before_one_discrete_instruction_copy():
    cfg=_cfg(n_init=2,n_max=4,total_material_mass=4.0,fragment_copy_cost_per_instruction=0.0)
    u=M6Units(cfg); c=M6Contacts(cfg); j=M6Junctions(cfg); f=M6Fields(cfg)
    _seed(u,0,[encode_reaction_v3(0,2,gain=1.0)]); _seed(u,1,[encode_reaction_v3(1,3,gain=1.0)])
    _install_contact(c); _install_manual_contact_session(u)
    fp=u.fragment_potential.to_numpy(); fq=u.fragment_permeability.to_numpy(); fp[:2]=[0.25,0.0]; fq[:2]=[1.0,0.0]
    u.fragment_potential.from_numpy(fp); u.fragment_permeability.from_numpy(fq)
    for step in range(1,4):
        _progress(u,c,j,f,cfg,step=step,copy_cost=0.0)
        assert int(u.fragment_progress.to_numpy()[1])==0
        assert float(u.fragment_copy_credit.to_numpy()[1])==pytest.approx(0.25*step,abs=2e-6)
    _progress(u,c,j,f,cfg,step=4,copy_cost=0.0)
    assert int(u.fragment_progress.to_numpy()[1])==1
    assert float(u.fragment_copy_credit.to_numpy()[1])==pytest.approx(0.0,abs=2e-6)


def test_e13_copy_credit_is_capped_retained_without_work_then_consumed_when_work_arrives():
    cfg=_cfg(n_init=2,n_max=4,total_material_mass=4.0,fragment_copy_cost_per_instruction=0.1)
    u=M6Units(cfg); c=M6Contacts(cfg); j=M6Junctions(cfg); f=M6Fields(cfg)
    _seed(u,0,[encode_reaction_v3(0,2,gain=1.0)]); _seed(u,1,[encode_reaction_v3(1,3,gain=1.0)])
    _install_contact(c); _install_manual_contact_session(u)
    fp=u.fragment_potential.to_numpy(); fq=u.fragment_permeability.to_numpy(); fp[:2]=[1.0,0.0]; fq[:2]=[1.0,0.0]
    u.fragment_potential.from_numpy(fp); u.fragment_permeability.from_numpy(fq)
    energy=u.work_energy.to_numpy(); energy[1]=0.0; u.work_energy.from_numpy(energy)
    _progress(u,c,j,f,cfg,step=1)
    _progress(u,c,j,f,cfg,step=2)
    assert int(u.fragment_progress.to_numpy()[1])==0
    assert float(u.fragment_copy_credit.to_numpy()[1])==pytest.approx(1.0,abs=2e-6)
    energy=u.work_energy.to_numpy(); energy[1]=0.1; u.work_energy.from_numpy(energy)
    _progress(u,c,j,f,cfg,step=3)
    assert int(u.fragment_progress.to_numpy()[1])==1
    assert float(u.fragment_copy_credit.to_numpy()[1])==pytest.approx(0.0,abs=2e-6)
