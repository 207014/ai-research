"""单窗口观察器的纯 CPU 测试；不启动 GUI、不初始化 GPU。"""
from __future__ import annotations

import numpy as np

from alife.gpu.live_view import (
    format_particle_details,
    nearest_particle,
    ppm_bytes,
    render_viewport,
)


def _fixture():
    meta = {
        "world_grid": 100,
        "step": 1234,
        "population": 2,
        "display_name": "测试世界",
    }
    resource = np.zeros((50, 50), dtype=np.float32)
    resource[10:30, 10:30] = 2.0
    damage = np.zeros((50, 50), dtype=np.float32)
    damage[20:25, 20:25] = 1.0
    marker_field = np.zeros((3, 50, 50), dtype=np.float32)
    marker_field[0, 5:20, 5:20] = 1.0
    persistent_substrate = np.zeros((50, 50), dtype=np.float32)
    persistent_substrate[12:18, 12:18] = 0.75
    persistent_substrate[32:36, 32:36] = -0.5
    arrays = {
        "x": np.asarray([25.0, 75.0], dtype=np.float32),
        "y": np.asarray([25.0, 75.0], dtype=np.float32),
        "energy": np.asarray([10.0, 20.0], dtype=np.float32),
        "vx": np.asarray([0.1, -0.2], dtype=np.float32),
        "vy": np.asarray([0.3, 0.4], dtype=np.float32),
        "marker": np.asarray([0, 1], dtype=np.int16),
        "age": np.asarray([11, 22], dtype=np.int32),
        "pid": np.asarray([101, 202], dtype=np.int32),
        "lineage": np.asarray([1, 2], dtype=np.int32),
        "u": np.asarray([0.1, 0.2], dtype=np.float32),
        "theta": np.asarray([18.0, 19.0], dtype=np.float32),
        "sigma": np.asarray([0.02, 0.03], dtype=np.float32),
        "w": np.asarray([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=np.float32),
        "genome_len": np.asarray([2, 3], dtype=np.int16),
        "genome_words": np.asarray([[0x12345678, 0xABCDEF01, 0], [1, 2, 3]], dtype=np.uint32),
        "program_move_x": np.asarray([0.1, 0.2], dtype=np.float32),
        "program_move_y": np.asarray([0.3, 0.4], dtype=np.float32),
        "program_u_log": np.asarray([0.5, 0.6], dtype=np.float32),
        "program_emit_log": np.asarray([0.7, 0.8], dtype=np.float32),
        "program_substrate_write": np.asarray([0.125, -0.25], dtype=np.float32),
        "program_state": np.asarray([[0.25, -0.5, 0.0], [0.1, 0.2, 0.3]], dtype=np.float32),
        "resource": resource,
        "damage": damage,
        "marker_field": marker_field,
        "persistent_substrate": persistent_substrate,
    }
    return meta, arrays


def test_all_layers_render_valid_rgb():
    meta, arrays = _fixture()
    for layer in ("combined", "resource", "marker", "damage", "substrate", "genome"):
        rgb = render_viewport(
            meta,
            arrays,
            layer=layer,
            width=320,
            height=240,
            center_x=50.0,
            center_y=50.0,
            zoom=1.0,
        )
        assert rgb.shape == (240, 320, 3)
        assert rgb.dtype == np.uint8
        assert np.count_nonzero(rgb) > 0


def test_ppm_payload_exact_size():
    meta, arrays = _fixture()
    rgb = render_viewport(
        meta,
        arrays,
        layer="combined",
        width=100,
        height=80,
        center_x=50.0,
        center_y=50.0,
        zoom=1.0,
    )
    payload = ppm_bytes(rgb)
    header = b"P6\n100 80\n255\n"
    assert payload.startswith(header)
    assert len(payload) == len(header) + 100 * 80 * 3


def test_nearest_particle_selects_expected_pid():
    meta, arrays = _fixture()
    # 100x100 世界在 400x400 画布中：x=25,y=25 -> 屏幕约 (100,300)
    i = nearest_particle(
        meta,
        arrays,
        sx=100,
        sy=300,
        width=400,
        height=400,
        center_x=50.0,
        center_y=50.0,
        zoom=1.0,
    )
    assert i == 0
    assert int(arrays["pid"][i]) == 101


def test_particle_details_are_chinese_and_include_genome_words():
    meta, arrays = _fixture()
    text = format_particle_details(meta, arrays, 0)
    assert "个体编号：101" in text
    assert "谱系编号：1" in text
    assert "能量：" in text
    assert "遗传程序（中文解释）" in text
    assert "原始码：0x12345678" in text
    assert "当前遗传程序输出" in text
    assert "持久痕迹写入请求：+0.125000" in text
    assert "持久痕迹：" in text
    assert "内部持续状态（跨时间保留）" in text
    assert "状态 00：+0.250000" in text
    assert "状态 01：-0.500000" in text
