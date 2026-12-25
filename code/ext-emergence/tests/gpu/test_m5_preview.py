"""M5 -> disk snapshot -> existing Chinese live viewer observer gate."""
from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m5_checkpoint import state_digest
from alife.gpu.m5_config import M5Config
from alife.gpu.m5_engine import M5Engine
from alife.gpu.m5_preview import write_m5_motion_snapshot, write_m5_preview_snapshot
from alife.gpu.m5_reaction import SRC_CONST_ONE, DST_BOND_AFFINITY, encode_reaction
from alife.gpu.live_view import format_particle_details, render_viewport
from alife.gpu.preview import discover_preview_worlds, latest_motion_path, load_motion, load_preview


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def _engine() -> M5Engine:
    cfg=M5Config(
        seed=9701, grid=16, n_init=2, n_max=3, max_bonds=8,
        genome_max_instructions=8, chemical_channels=1, total_matter_quanta=3,
        init_energy=1.0, resource_base=1.0, resource_patch=0.0, resource_regen=0.0,
        uptake_cap=0.0, uptake_scale=0.0, chemical_diffusion=0.0, chemical_decay=1.0,
        damage_base=0.0, damage_patch=0.0, maintenance=0.0,
        reaction_exec_cost_per_instruction=0.0, movement_cost=0.0, force_scale=0.0, noise=0.0,
        unit_radius=0.2, contact_radius=0.2, repulsion_k=0.0, contact_damage_k=0.0,
        bond_radius=1.0, bond_rest_length=0.7, bond_spring_k=0.0,
        bond_break_distance=1.5, bond_create_cost=0.0, bond_maintenance_cost=0.0, bond_flux_k=0.0,
        construction_start_cost=0.0, copy_cost_per_instruction=0.0,
    )
    e=M5Engine(cfg,seed_ancestor_program=False)
    x=e.units.pos_x.to_numpy(); y=e.units.pos_y.to_numpy(); x[:2]=[5.0,5.7]; y[:2]=[5.0,5.0]
    e.units.pos_x.from_numpy(x.astype(np.float32)); e.units.pos_y.from_numpy(y.astype(np.float32))
    lo=e.units.genome_lo.to_numpy(); hi=e.units.genome_hi.to_numpy(); ln=e.units.genome_len.to_numpy()
    word=encode_reaction(SRC_CONST_ONE,DST_BOND_AFFINITY,gain=1.0)
    for p in range(2): lo[p,0]=np.uint32(word[0]); hi[p,0]=np.uint32(word[1]); ln[p]=1
    e.units.genome_lo.from_numpy(lo); e.units.genome_hi.from_numpy(hi); e.units.genome_len.from_numpy(ln.astype(np.int32))
    e.bonds.alive[0]=1; e.bonds.a[0]=0; e.bonds.b[0]=1; e.bonds.strength[0]=0.75; e.bonds.rest_length[0]=0.7; e.bonds.last_flow[0]=0.012
    e._rebuild_structural_indices()
    return e


def test_m5_preview_is_read_only_and_live_view_can_render_details_and_bonds(tmp_path):
    eng=_engine(); before=state_digest(eng)
    meta=write_m5_preview_snapshot(eng,tmp_path,world_id="m5-test",display_name="M5测试世界")
    write_m5_motion_snapshot(eng,tmp_path)
    after=state_digest(eng)
    assert before==after
    assert meta["engine"]=="M5Engine" and meta["observer_only"] is True

    loaded_meta, arrays=load_preview(tmp_path)
    step,motion=load_motion(tmp_path)
    assert step==eng.t
    assert {"phase","bond_a_pid","bond_b_pid","bond_strength","bond_last_flow"} <= set(motion)
    assert arrays["component_size"].tolist()==[2,2]
    assert arrays["component_id"].tolist()==[0,0]
    assert len(arrays["bond_a_pid"])==1

    text=format_particle_details(loaded_meta,arrays,0)
    assert "物理状态：活动单元 ACTIVE" in text
    assert "物理连接：1 条" in text
    assert "连通分量" in text
    assert "64 位 reaction" in text
    assert "内部持续状态" in text
    assert "物质量子" in text
    assert "分裂阈值" not in text
    assert "谱系编号" not in text

    for layer in ("combined","matter","genome"):
        image=render_viewport(loaded_meta,arrays,layer=layer,width=160,height=160,center_x=8.0,center_y=8.0,zoom=1.0)
        assert image.shape==(160,160,3)
        assert image.dtype==np.uint8


def test_m5_preview_exposes_nascent_copy_origin_in_chinese(tmp_path):
    eng=_engine()
    phase=eng.units.phase.to_numpy(); phase[1]=2; eng.units.phase.from_numpy(phase.astype(np.int32))
    builder_pid=eng.units.builder_pid.to_numpy(); builder_pid[1]=0; eng.units.builder_pid.from_numpy(builder_pid.astype(np.int64))
    progress=eng.units.copy_progress.to_numpy(); target=eng.units.copy_target_len.to_numpy(); progress[1]=2; target[1]=5
    eng.units.copy_progress.from_numpy(progress.astype(np.int32)); eng.units.copy_target_len.from_numpy(target.astype(np.int32))
    eng.bonds.alive.fill(0); eng._rebuild_structural_indices()
    write_m5_preview_snapshot(eng,tmp_path,world_id="m5-nascent",display_name="M5构造观察")
    meta,arrays=load_preview(tmp_path)
    i=int(np.flatnonzero(arrays["phase"]==2)[0])
    text=format_particle_details(meta,arrays,i)
    assert "构造中单元 NASCENT" in text
    assert "构造者单元 PID：0" in text
    assert "遗传复制进度：2 / 5 条" in text
    assert "自由物质池占用 1 个物质量子" in text


def test_m5_observer_generation_files_do_not_replace_a_frame_held_by_reader(tmp_path):
    """Regression for Windows WinError 5: reader may keep old NPZ open while writer advances."""
    eng = _engine()
    write_m5_motion_snapshot(eng, tmp_path)
    first = latest_motion_path(tmp_path)
    assert first.exists()

    # Keep the old generation open exactly like a slow viewer can do on Windows.
    held = open(first, "rb")
    try:
        for _ in range(6):
            eng.step()
            write_m5_motion_snapshot(eng, tmp_path)
        newest = latest_motion_path(tmp_path)
        assert newest != first
        step, _ = load_motion(tmp_path)
        assert step == eng.t
    finally:
        held.close()

    # Cleanup is bounded; once the reader releases the old file, future writes can prune it.
    eng.step()
    write_m5_motion_snapshot(eng, tmp_path)
    assert len(list(tmp_path.glob("motion_*.npz"))) <= 5


def test_preview_discovery_ignores_checkpoint_latest_json(tmp_path):
    eng = _engine()
    world = tmp_path / "world"
    write_m5_preview_snapshot(eng, world, world_id="m5-live", display_name="M5实时世界")

    checkpoint = world / "checkpoints"
    checkpoint.mkdir(parents=True)
    (checkpoint / "dummy.npz").write_bytes(b"not-a-real-npz")
    (checkpoint / "latest.json").write_text(
        '{"engine":"M5Engine","format_version":1,"state_file":"dummy.npz","step":123}',
        encoding="utf-8",
    )

    rows = discover_preview_worlds(tmp_path)
    assert len(rows) == 1
    assert rows[0]["world_id"] == "m5-live"
    assert rows[0]["observer_only"] is True
