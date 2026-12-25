"""GPU-1：化学场 kernel（资源再生、marker 扩散+衰减、梯度）。

所有公式必须与 CPU `alife/world.py` 完全一致：
- 资源再生：R ← R + regen·(target − R)
- 标记场：M ← decay·((1−k)·M + k·avg4(M))，四邻域平均、环面 wrap
- 梯度：中心差分（环面），grad[0] 资源，grad[1..C] 标记

注意：
- 扩散用双缓冲（读 A 写 B）避免同一步内读到已更新的邻居；
- Vulkan 后端 f64 实测只存储、算术按 f32（gpu_test_f64_strict.py），因此这里用 f32；
  能量账本不能依赖 GPU f32，须由 CPU f64 复核或定点账本（后续 M1 验收项）。
- 本文件**不能**写 `from __future__ import annotations`：Taichi 的 kernel 参数标注必须是
  真实的 template()/ti.i32 对象，不能被推迟成字符串。
"""

import taichi as ti


@ti.kernel
def regen(resource: ti.template(), target: ti.template(), G: ti.i32, rate: ti.f32):
    """资源向目标场恢复（与 engine.step 第 1 步一致，逐格独立）。"""
    for i, j in ti.ndrange(G, G):
        resource[i, j] += rate * (target[i, j] - resource[i, j])


@ti.kernel
def diffuse_decay(
    src: ti.template(),
    dst: ti.template(),
    G: ti.i32,
    C: ti.i32,
    k: ti.f32,
    decay: ti.f32,
):
    """标记场四邻域平均扩散 + 衰减；src 读、dst 写（双缓冲）。"""
    for c, i, j in ti.ndrange(C, G, G):
        im = (i - 1 + G) % G
        ip = (i + 1) % G
        jm = (j - 1 + G) % G
        jp = (j + 1) % G
        nb = 0.25 * (src[c, im, j] + src[c, ip, j] + src[c, i, jm] + src[c, i, jp])
        dst[c, i, j] = decay * ((1.0 - k) * src[c, i, j] + k * nb)


@ti.kernel
def gradients(
    resource: ti.template(),
    marker: ti.template(),
    grad: ti.template(),
    G: ti.i32,
    C: ti.i32,
):
    """中心差分梯度，写入 grad[c, 0]=x 方向、grad[c, 1]=y 方向；通道 0 是资源。"""
    for i, j in ti.ndrange(G, G):
        jm = (j - 1 + G) % G
        jp = (j + 1) % G
        im = (i - 1 + G) % G
        ip = (i + 1) % G
        grad[0, 0, i, j] = 0.5 * (resource[i, jp] - resource[i, jm])
        grad[0, 1, i, j] = 0.5 * (resource[ip, j] - resource[im, j])
    for c, i, j in ti.ndrange(C, G, G):
        jm = (j - 1 + G) % G
        jp = (j + 1) % G
        im = (i - 1 + G) % G
        ip = (i + 1) % G
        grad[c + 1, 0, i, j] = 0.5 * (marker[c, i, jp] - marker[c, i, jm])
        grad[c + 1, 1, i, j] = 0.5 * (marker[c, ip, j] - marker[c, im, j])


@ti.kernel
def read_local_fields(
    pos_x: ti.template(),
    pos_y: ti.template(),
    alive: ti.template(),
    resource: ti.template(),
    marker: ti.template(),
    damage: ti.template(),
    N: ti.i32,
    G: ti.i32,
    C: ti.i32,
    out_ix: ti.template(),
    out_iy: ti.template(),
    out_res: ti.template(),
    out_mk: ti.template(),
    out_dmg: ti.template(),
):
    """GPU-2：每个存活粒子读取所在格的资源 / 全部标记通道 / 损伤。

    格坐标规则必须与 CPU 完全一致：int 截断 + clip 到 [0, G-1]；
    本 kernel 只读场，不写任何场或粒子能量（GPU-2 范围）。
    """
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        out_ix[p] = ix
        out_iy[p] = iy
        out_res[p] = resource[iy, ix]
        out_dmg[p] = damage[iy, ix]
        for c in range(C):
            out_mk[p, c] = marker[c, iy, ix]


# ---------------------------------------------------------------- GPU-3：趋化/移动

@ti.func
def _u32(x):
    return ti.cast(x, ti.u32)


@ti.func
def _hash01(seed: ti.i32, step: ti.i32, pid: ti.i32, ch: ti.i32) -> ti.f32:
    """计数器式均匀随机数：只依赖 (seed, step, pid, ch)，与线程顺序无关。"""
    h = _u32(seed) ^ (_u32(step) * ti.u32(2654435769)) ^ (_u32(pid) * ti.u32(2246822519)) ^ (
        _u32(ch) * ti.u32(3266489917)
    )
    h ^= h >> 16
    h *= ti.u32(2246822519)
    h ^= h >> 13
    h *= ti.u32(3266489917)
    h ^= h >> 16
    # (0,1) 开区间：+0.5 避免 u=0 让 log 爆炸
    return (ti.cast(h >> 8, ti.f32) + 0.5) * (1.0 / 16777216.0)


@ti.func
def _hash_u32_full(seed: ti.i32, step: ti.i32, pid: ti.i32, ch: ti.i32):
    """完整 32-bit 计数器 hash；M3 genome word 不能经 f32，否则低位会丢失。"""
    h = _u32(seed) ^ (_u32(step) * ti.u32(2654435769)) ^ (_u32(pid) * ti.u32(2246822519)) ^ (
        _u32(ch) * ti.u32(3266489917)
    )
    h ^= h >> 16
    h *= ti.u32(2246822519)
    h ^= h >> 13
    h *= ti.u32(3266489917)
    h ^= h >> 16
    return h


@ti.func
def _normal(seed: ti.i32, step: ti.i32, pid: ti.i32, ch: ti.i32) -> ti.f32:
    u1 = _hash01(seed, step, pid, 2 * ch + 1)
    u2 = _hash01(seed, step, pid, 2 * ch + 2)
    return ti.sqrt(-2.0 * ti.log(u1)) * ti.cos(6.283185307179586 * u2)


@ti.kernel
def taxis_velocity(
    pos_x: ti.template(),
    pos_y: ti.template(),
    alive: ti.template(),
    w: ti.template(),
    pid: ti.template(),
    grad: ti.template(),
    N: ti.i32,
    G: ti.i32,
    F: ti.i32,
    v_max: ti.f32,
    force_scale: ti.f32,
    noise: ti.f32,
    seed: ti.i32,
    step: ti.i32,
    out_vx: ti.template(),
    out_vy: ti.template(),
):
    """GPU-3：趋化速度（先 clamp 后加噪声，与 CPU engine.step 第 4 步同序）。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        vx = 0.0
        vy = 0.0
        for f in range(F):
            vx += w[p, f] * grad[f, 0, iy, ix]
            vy += w[p, f] * grad[f, 1, iy, ix]
        vx *= force_scale
        vy *= force_scale
        speed = ti.sqrt(vx * vx + vy * vy)
        if speed > v_max:
            vx *= v_max / speed
            vy *= v_max / speed
        if noise > 0.0:
            vx += noise * _normal(seed, step, pid[p], 0)
            vy += noise * _normal(seed, step, pid[p], 1)
        out_vx[p] = vx
        out_vy[p] = vy


@ti.kernel
def move_particles(
    pos_x: ti.template(),
    pos_y: ti.template(),
    vx: ti.template(),
    vy: ti.template(),
    alive: ti.template(),
    N: ti.i32,
    G: ti.f32,
):
    """GPU-3：环面位置更新；与 numpy.mod 等价（floor 方式，负速度也正确）。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        x = pos_x[p] + vx[p]
        y = pos_y[p] + vy[p]
        pos_x[p] = x - ti.floor(x / G) * G
        pos_y[p] = y - ti.floor(y / G) * G


# ---------------------------------------------------------------- M3B：开放 genome 的单步局部反应程序

@ti.func
def _signed_u8(raw):
    x = ti.cast(raw & ti.u32(255), ti.i32)
    if x >= 128:
        x -= 256
    return x


@ti.func
def _signed_u6(raw):
    x = ti.cast(raw & ti.u32(63), ti.i32)
    if x >= 32:
        x -= 64
    return x


@ti.kernel
def eval_genome_program(
    pos_x: ti.template(), pos_y: ti.template(), energy: ti.template(), alive: ti.template(),
    marker_type: ti.template(), genome_len: ti.template(), genome_words: ti.template(),
    resource: ti.template(), marker: ti.template(), damage: ti.template(), grad: ti.template(),
    scratch: ti.template(), out_move_x: ti.template(), out_move_y: ti.template(),
    out_u_log: ti.template(), out_emit_log: ti.template(), out_substrate_write: ti.template(),
    persistent_state: ti.template(), state_delta: ti.template(), state_write_amount: ti.template(),
    persistent_substrate: ti.template(),
    persistent_state_enabled: ti.i32, persistent_substrate_enabled: ti.i32,
    N: ti.i32, G: ti.i32, C: ti.i32, genome_max_words: ti.i32,
):
    """每个 word 执行 `dst += gain*tanh(src+bias)`；scratch 只活一个时间步。"""
    for p in ti.ndrange(N):
        for r in ti.static(range(8)):
            scratch[p, r] = 0.0
        out_move_x[p] = 0.0
        out_move_y[p] = 0.0
        out_u_log[p] = 0.0
        out_emit_log[p] = 0.0
        out_substrate_write[p] = 0.0
        state_write_amount[p] = 0.0
        if alive[p] == 0:
            continue

        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        own_ch = marker_type[p]
        L = ti.min(genome_len[p], genome_max_words)
        if persistent_state_enabled != 0:
            for s in range(L):
                state_delta[p, s] = 0.0
        for g in range(L):
            word = genome_words[p, g]
            # 0-word 解码后 gain=0、dst=0，严格是 no-op；跳过昂贵 tanh 不改变语义或执行成本。
            if word == ti.u32(0):
                continue
            src_id = ti.cast(word & ti.u32(31), ti.i32)
            dst_id = ti.cast((word >> 5) & ti.u32(31), ti.i32)
            gain = ti.cast(_signed_u8(word >> 10), ti.f32) * (1.0 / 8.0)
            bias = ti.cast(_signed_u8(word >> 18), ti.f32) * (1.0 / 32.0)
            state_offset = _signed_u6(word >> 26)
            state_target = g + state_offset

            src = 0.0
            if src_id == 0:
                src = 1.0
            elif src_id == 1:
                src = resource[iy, ix]
            elif src_id == 2:
                src = damage[iy, ix]
            elif src_id == 3:
                src = marker[own_ch, iy, ix]
            elif src_id == 4:
                src = energy[p]
            elif src_id == 5:
                src = grad[0, 0, iy, ix]
            elif src_id == 6:
                src = grad[0, 1, iy, ix]
            elif src_id == 7:
                src = grad[own_ch + 1, 0, iy, ix]
            elif src_id == 8:
                src = grad[own_ch + 1, 1, iy, ix]
            elif src_id == 9 and persistent_state_enabled != 0:
                if state_target >= 0 and state_target < L:
                    src = persistent_state[p, state_target]
            elif src_id == 10 and persistent_substrate_enabled != 0:
                src = persistent_substrate[iy, ix]
            elif src_id >= 16 and src_id < 24:
                src = scratch[p, src_id - 16]
            elif src_id == 24:
                src = out_move_x[p]
            elif src_id == 25:
                src = out_move_y[p]
            elif src_id == 26:
                src = out_u_log[p]
            elif src_id == 27:
                src = out_emit_log[p]

            delta = gain * ti.tanh(src + bias)
            if dst_id >= 16 and dst_id < 24:
                scratch[p, dst_id - 16] += delta
            elif dst_id == 24:
                out_move_x[p] += delta
            elif dst_id == 25:
                out_move_y[p] += delta
            elif dst_id == 26:
                out_u_log[p] += delta
            elif dst_id == 27:
                out_emit_log[p] += delta
            elif dst_id == 28 and persistent_state_enabled != 0:
                if state_target >= 0 and state_target < L:
                    state_delta[p, state_target] += delta
            elif dst_id == 29 and persistent_substrate_enabled != 0:
                out_substrate_write[p] += delta

        # M4A：同步提交。所有 word 在本步只看到 state(t)，下一步才能看到新值。
        if persistent_state_enabled != 0:
            total_write = 0.0
            for s in range(L):
                old = persistent_state[p, s]
                new = ti.max(-1.0, ti.min(1.0, old + state_delta[p, s]))
                persistent_state[p, s] = new
                total_write += ti.abs(new - old)
            state_write_amount[p] = total_write


@ti.kernel
def accumulate_substrate_writes_serial(
    pos_x: ti.template(), pos_y: ti.template(), alive: ti.template(),
    requested_write: ti.template(), write_amount: ti.template(), substrate_delta: ti.template(),
    N: ti.i32, G: ti.i32, write_scale: ti.f32,
):
    """M4B：按粒子槽位升序汇总当前位置写入请求，避免浮点 atomic 顺序漂移。"""
    ti.loop_config(serialize=True)
    for p in range(N):
        write_amount[p] = 0.0
        if alive[p] == 0:
            continue
        delta = write_scale * requested_write[p]
        write_amount[p] = ti.abs(delta)
        if delta != 0.0:
            ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
            substrate_delta[iy, ix] += delta


@ti.kernel
def commit_substrate_writes(
    substrate: ti.template(), substrate_delta: ti.template(), G: ti.i32,
):
    """M4B：所有请求汇总后同步提交；无扩散、无衰减，场值夹在 [-1,1]。"""
    for iy, ix in ti.ndrange(G, G):
        substrate[iy, ix] = ti.max(-1.0, ti.min(1.0, substrate[iy, ix] + substrate_delta[iy, ix]))


@ti.kernel
def add_program_velocity(
    alive: ti.template(), vx: ti.template(), vy: ti.template(),
    program_x: ti.template(), program_y: ti.template(), N: ti.i32, v_max: ti.f32,
):
    """把 genome 的动作输出加入已有运动，并继续受 v_max 限制。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        x = vx[p] + program_x[p]
        y = vy[p] + program_y[p]
        sp = ti.sqrt(x * x + y * y)
        if sp > v_max:
            x *= v_max / sp
            y *= v_max / sp
        vx[p] = x
        vy[p] = y


# ---------------------------------------------------------------- GPU-4：摄取/分泌/成本/损伤

@ti.kernel
def emit_marker(
    pos_x: ti.template(),
    pos_y: ti.template(),
    alive: ti.template(),
    marker_type: ti.template(),
    marker: ti.template(),
    N: ti.i32,
    G: ti.i32,
    emit_rate: ti.f32,
):
    """粒子把自身 marker 种类沉积到当前标记缓冲（必须在扩散前执行）。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        ti.atomic_add(marker[marker_type[p], iy, ix], emit_rate)


@ti.kernel
def emit_marker_serial(
    pos_x: ti.template(),
    pos_y: ti.template(),
    alive: ti.template(),
    marker_type: ti.template(),
    marker: ti.template(),
    N: ti.i32,
    G: ti.i32,
    emit_rate: ti.f32,
):
    """M3 确定性版本：按粒子槽位升序累加 marker，避免浮点 atomic 顺序漂移。"""
    ti.loop_config(serialize=True)
    for p in range(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        marker[marker_type[p], iy, ix] += emit_rate


@ti.kernel
def emit_marker_serial_program(
    pos_x: ti.template(), pos_y: ti.template(), alive: ti.template(), marker_type: ti.template(),
    emit_log: ti.template(), marker: ti.template(), N: ti.i32, G: ti.i32, emit_rate: ti.f32,
):
    """M3B：genome 只调制已有分泌通道；按槽位升序累加，保持确定性。"""
    ti.loop_config(serialize=True)
    for p in range(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        scale = ti.exp(ti.max(-4.0, ti.min(4.0, emit_log[p])))
        marker[marker_type[p], iy, ix] += emit_rate * scale


@ti.kernel
def demand_sum(
    pos_x: ti.template(),
    pos_y: ti.template(),
    alive: ti.template(),
    uptake: ti.template(),
    resource: ti.template(),
    demand: ti.template(),
    cell_ix: ti.template(),
    cell_iy: ti.template(),
    cell_id: ti.template(),
    cell_demand: ti.template(),
    N: ti.i32,
    G: ti.i32,
    absorb_cap: ti.f32,
):
    """GPU-4a：每粒子需求与按格汇总（原子加）。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        cell_ix[p] = ix
        cell_iy[p] = iy
        cell_id[p] = iy * G + ix
        d = ti.min(uptake[p] * resource[iy, ix], absorb_cap)
        demand[p] = d
        ti.atomic_add(cell_demand[iy, ix], d)


@ti.kernel
def demand_sum_serial(
    pos_x: ti.template(),
    pos_y: ti.template(),
    alive: ti.template(),
    uptake: ti.template(),
    resource: ti.template(),
    demand: ti.template(),
    cell_ix: ti.template(),
    cell_iy: ti.template(),
    cell_id: ti.template(),
    cell_demand: ti.template(),
    N: ti.i32,
    G: ti.i32,
    absorb_cap: ti.f32,
):
    """M3 确定性版本：按粒子槽位升序构建每格摄取需求。"""
    ti.loop_config(serialize=True)
    for p in range(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        cell_ix[p] = ix
        cell_iy[p] = iy
        cell_id[p] = iy * G + ix
        d = ti.min(uptake[p] * resource[iy, ix], absorb_cap)
        demand[p] = d
        cell_demand[iy, ix] += d


@ti.kernel
def demand_sum_serial_program(
    pos_x: ti.template(), pos_y: ti.template(), alive: ti.template(), uptake: ti.template(),
    uptake_log: ti.template(), resource: ti.template(), demand: ti.template(),
    cell_ix: ti.template(), cell_iy: ti.template(), cell_id: ti.template(),
    cell_demand: ti.template(), N: ti.i32, G: ti.i32, absorb_cap: ti.f32,
):
    """M3B：genome 对已有 uptake 做正值乘法调制；仍受 absorb_cap 物理上限。"""
    ti.loop_config(serialize=True)
    for p in range(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        cell_ix[p] = ix
        cell_iy[p] = iy
        cell_id[p] = iy * G + ix
        scale = ti.exp(ti.max(-4.0, ti.min(4.0, uptake_log[p])))
        d = ti.min(uptake[p] * scale * resource[iy, ix], absorb_cap)
        demand[p] = d
        cell_demand[iy, ix] += d


@ti.kernel
def absorb_scale(
    resource: ti.template(),
    cell_demand: ti.template(),
    scale: ti.template(),
    G: ti.i32,
):
    for i, j in ti.ndrange(G, G):
        d = cell_demand[i, j]
        if d > 0.0:
            scale[i, j] = ti.min(1.0, resource[i, j] / (d + 1e-12))
        else:
            scale[i, j] = 1.0


@ti.kernel
def absorb_apply(
    alive: ti.template(),
    demand: ti.template(),
    cell_ix: ti.template(),
    cell_iy: ti.template(),
    scale: ti.template(),
    resource: ti.template(),
    energy: ti.template(),
    N: ti.i32,
):
    """GPU-4b：按格缩放后的实际摄取；资源原子减、能量加。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        take = demand[p] * scale[cell_iy[p], cell_ix[p]]
        ti.atomic_add(resource[cell_iy[p], cell_ix[p]], -take)
        energy[p] += take


@ti.kernel
def absorb_apply_serial(
    alive: ti.template(),
    demand: ti.template(),
    cell_ix: ti.template(),
    cell_iy: ti.template(),
    scale: ti.template(),
    resource: ti.template(),
    energy: ti.template(),
    N: ti.i32,
):
    """M3 确定性版本：按粒子槽位升序执行资源→粒子能量转移。"""
    ti.loop_config(serialize=True)
    for p in range(N):
        if alive[p] == 0:
            continue
        take = demand[p] * scale[cell_iy[p], cell_ix[p]]
        resource[cell_iy[p], cell_ix[p]] -= take
        energy[p] += take


@ti.kernel
def pay_costs(
    alive: ti.template(),
    vx: ti.template(),
    vy: ti.template(),
    energy: ti.template(),
    starved: ti.template(),
    N: ti.i32,
    maintenance: ti.f32,
    move_cost: ti.f32,
    emit_cost: ti.f32,
):
    """GPU-4c：维持/运动/分泌成本；只能支付到能量耗尽，付不起记 starved。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        sp2 = vx[p] * vx[p] + vy[p] * vy[p]
        cost = maintenance + move_cost * sp2 + emit_cost
        e = energy[p]
        pay = ti.min(cost, e)
        energy[p] = e - pay
        starved[p] = 1 if pay < cost else 0


@ti.kernel
def pay_costs_program(
    alive: ti.template(), vx: ti.template(), vy: ti.template(), energy: ti.template(),
    genome_len: ti.template(), emit_log: ti.template(), state_write_amount: ti.template(),
    substrate_write_amount: ti.template(),
    starved: ti.template(), N: ti.i32,
    maintenance: ti.f32, move_cost: ti.f32, emit_cost: ti.f32, exec_cost_per_word: ti.f32,
    state_write_cost_per_unit: ti.f32, substrate_write_cost_per_unit: ti.f32,
):
    """M3B：更高分泌和更长的执行序列都有实际成本；付不起仍按原死亡规则处理。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        sp2 = vx[p] * vx[p] + vy[p] * vy[p]
        emit_scale = ti.exp(ti.max(-4.0, ti.min(4.0, emit_log[p])))
        cost = (
            maintenance
            + move_cost * sp2
            + emit_cost * emit_scale
            + exec_cost_per_word * ti.cast(genome_len[p], ti.f32)
            + state_write_cost_per_unit * state_write_amount[p]
            + substrate_write_cost_per_unit * substrate_write_amount[p]
        )
        e = energy[p]
        pay = ti.min(cost, e)
        energy[p] = e - pay
        starved[p] = 1 if pay < cost else 0


@ti.kernel
def count_occupancy(
    pos_x: ti.template(),
    pos_y: ti.template(),
    alive: ti.template(),
    occ: ti.template(),
    N: ti.i32,
    G: ti.i32,
):
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        ti.atomic_add(occ[iy, ix], 1)


@ti.kernel
def neighbor_count(occ: ti.template(), nb: ti.template(), G: ti.i32):
    for i, j in ti.ndrange(G, G):
        s = 0
        for di in ti.static(range(-1, 2)):
            for dj in ti.static(range(-1, 2)):
                ii = (i + di + G) % G
                jj = (j + dj + G) % G
                s += occ[ii, jj]
        nb[i, j] = ti.cast(s, ti.f32)


@ti.kernel
def mark_eligible(alive: ti.template(), energy: ti.template(), theta: ti.template(), eligible: ti.template(), N: ti.i32):
    """GPU-6a：标记本步可分裂的父代（一次性快照，子代不会在同一步再分裂）。"""
    for p in ti.ndrange(N):
        eligible[p] = 1 if (alive[p] != 0 and energy[p] > theta[p]) else 0


@ti.kernel
def rebuild_free(alive: ti.template(), free_list: ti.template(), free_count: ti.template(), N: ti.i32):
    """GPU-6b：按槽位升序重建空槽表（确定性；串行循环）。"""
    ti.loop_config(serialize=True)
    c = 0
    for p in range(N):
        if alive[p] == 0:
            free_list[c] = p
            c += 1
    free_count[0] = c


@ti.kernel
def divide_serial(
    alive: ti.template(), eligible: ti.template(), energy: ti.template(), theta: ti.template(),
    w: ti.template(), marker: ti.template(), u: ti.template(), sigma: ti.template(),
    pid: ti.template(), lineage: ti.template(), age: ti.template(),
    pos_x: ti.template(), pos_y: ti.template(),
    free_list: ti.template(), free_count: ti.template(), pid_counter: ti.template(),
    nb: ti.template(), div_dense_counter: ti.template(), dense_div_nb: ti.i32,
    N: ti.i32, G: ti.f32, C: ti.i32, seed: ti.i32, step: ti.i32,
    division_cost: ti.f32, marker_mut_prob: ti.f32,
    w_min: ti.f32, w_max: ti.f32, u_min: ti.f32, u_max: ti.f32,
    theta_min: ti.f32, theta_max: ti.f32, sigma_min: ti.f32, sigma_max: ti.f32,
    genome_len: ti.template(), genome_words: ti.template(),
    persistent_state: ti.template(), persistent_state_enabled: ti.i32,
    open_genome_enabled: ti.i32, genome_max_words: ti.i32,
    genome_copy_cost_per_word: ti.f32,
    genome_point_rate: ti.f32, genome_insert_rate: ti.f32,
    genome_delete_rate: ti.f32, genome_duplicate_rate: ti.f32,
):
    """GPU-6c：父代升序、空槽升序的确定性分裂/突变（全在 GPU，无 host 记账）。"""
    ti.loop_config(serialize=True)
    fi = 0
    for p in range(N):
        if eligible[p] == 0:
            continue
        replication_cost = division_cost
        if open_genome_enabled != 0:
            replication_cost += genome_copy_cost_per_word * ti.cast(genome_len[p], ti.f32)
        # 遗传信息复制也必须付得起；付不起就本步不分裂，不允许负能量。
        if energy[p] <= replication_cost:
            continue
        while fi < free_count[0] and alive[free_list[fi]] != 0:
            fi += 1
        if fi >= free_count[0]:
            break
        c = free_list[fi]
        fi += 1
        # 只读观测计数：与 CPU Observer 的“分裂发生时父代 3x3 邻域粒子数”口径一致。
        # nb 是移动后、死亡前的邻域计数；不参与任何动力学决策。
        pix = ti.max(0, ti.min(ti.cast(G, ti.i32) - 1, ti.cast(pos_x[p], ti.i32)))
        piy = ti.max(0, ti.min(ti.cast(G, ti.i32) - 1, ti.cast(pos_y[p], ti.i32)))
        if nb[piy, pix] >= ti.cast(dense_div_nb, ti.f32):
            div_dense_counter[0] += 1
        energy[p] -= replication_cost
        half = energy[p] * 0.5
        energy[p] = half
        energy[c] = half
        sig = sigma[p]
        for ch in range(C + 1):
            w[c, ch] = ti.max(w_min, ti.min(w_max, w[p, ch] + _normal(seed, step, c, 10 + ch) * sig))
        marker[c] = marker[p]
        if _hash01(seed, step, c, 100) < marker_mut_prob:
            marker[c] = ti.cast(_hash01(seed, step, c, 101) * ti.cast(C, ti.f32), ti.i32)
        u[c] = ti.max(u_min, ti.min(u_max, u[p] * ti.exp(_normal(seed, step, c, 30) * sig)))
        theta[c] = ti.max(
            theta_min, ti.min(theta_max, theta[p] * ti.exp(_normal(seed, step, c, 31) * sig))
        )
        sigma[c] = ti.max(
            sigma_min, ti.min(sigma_max, sigma[p] * ti.exp(_normal(seed, step, c, 32) * sig))
        )
        # M3A：开放遗传载体。word 在本阶段没有高级语义，只做复制与结构突变。
        if open_genome_enabled != 0:
            L = genome_len[p]
            for g in range(genome_max_words):
                if g < L:
                    genome_words[c, g] = genome_words[p, g]
                else:
                    genome_words[c, g] = ti.u32(0)

            # 1) point：随机 word 的随机 bit 翻转。
            if L > 0 and _hash01(seed, step, c, 200) < genome_point_rate:
                pos = ti.min(L - 1, ti.cast(_hash01(seed, step, c, 201) * ti.cast(L, ti.f32), ti.i32))
                bit = ti.min(31, ti.cast(_hash01(seed, step, c, 202) * 32.0, ti.i32))
                genome_words[c, pos] = genome_words[c, pos] ^ (ti.u32(1) << bit)

            # 2) insertion：在 [0,L] 插入一个不透明随机 word。
            if L < genome_max_words and _hash01(seed, step, c, 210) < genome_insert_rate:
                ins = ti.min(L, ti.cast(_hash01(seed, step, c, 211) * ti.cast(L + 1, ti.f32), ti.i32))
                for kk in range(genome_max_words):
                    dst = genome_max_words - 1 - kk
                    if dst > ins and dst <= L:
                        genome_words[c, dst] = genome_words[c, dst - 1]
                genome_words[c, ins] = _hash_u32_full(seed, step, c, 212)
                L += 1

            # 3) deletion：删除一个 word 并左移尾部。
            if L > 0 and _hash01(seed, step, c, 220) < genome_delete_rate:
                dele = ti.min(L - 1, ti.cast(_hash01(seed, step, c, 221) * ti.cast(L, ti.f32), ti.i32))
                for g in range(genome_max_words):
                    if g >= dele and g < L - 1:
                        genome_words[c, g] = genome_words[c, g + 1]
                genome_words[c, L - 1] = ti.u32(0)
                L -= 1

            # 4) segment duplication：复制任意可容纳的连续片段，紧邻原片段插入。
            if L > 0 and L < genome_max_words and _hash01(seed, step, c, 230) < genome_duplicate_rate:
                start = ti.min(L - 1, ti.cast(_hash01(seed, step, c, 231) * ti.cast(L, ti.f32), ti.i32))
                max_seg = ti.min(L - start, genome_max_words - L)
                if max_seg > 0:
                    seg = 1 + ti.min(
                        max_seg - 1,
                        ti.cast(_hash01(seed, step, c, 232) * ti.cast(max_seg, ti.f32), ti.i32),
                    )
                    dest = start + seg
                    for kk in range(genome_max_words):
                        dst = genome_max_words - 1 - kk
                        src = dst - seg
                        if dst >= dest + seg and dst < L + seg and src >= dest and src < L:
                            genome_words[c, dst] = genome_words[c, src]
                    for g in range(genome_max_words):
                        if g < seg:
                            genome_words[c, dest + g] = genome_words[c, start + g]
                    L += seg
            genome_len[c] = L
        # M4A：生命周期状态不默认遗传。复用任何旧槽位时，子代内部状态必须从 0 开始。
        if persistent_state_enabled != 0:
            for g in range(genome_max_words):
                persistent_state[c, g] = 0.0
        pid[c] = pid_counter[0]
        pid_counter[0] += 1
        lineage[c] = lineage[p]
        age[c] = 0
        xx = pos_x[p] + _normal(seed, step, c, 20) * 0.35
        yy = pos_y[p] + _normal(seed, step, c, 21) * 0.35
        pos_x[c] = xx - ti.floor(xx / G) * G
        pos_y[c] = yy - ti.floor(yy / G) * G
        alive[c] = 1


@ti.kernel
def increment_age(alive: ti.template(), age: ti.template(), N: ti.i32):
    """只读观测状态：与 CPU 一致，在分裂后给所有存活粒子 age += 1。"""
    for p in ti.ndrange(N):
        if alive[p] != 0:
            age[p] += 1


@ti.kernel
def kill(starved: ti.template(), hurt: ti.template(), alive: ti.template(), N: ti.i32):
    """GPU-5：本步 starved 或 hurt 的粒子置死（不做能量耗散账目、不回收槽位）。"""
    for p in ti.ndrange(N):
        if alive[p] != 0 and (starved[p] != 0 or hurt[p] != 0):
            alive[p] = 0


@ti.kernel
def damage_apply(
    pos_x: ti.template(),
    pos_y: ti.template(),
    alive: ti.template(),
    marker_type: ti.template(),
    energy: ti.template(),
    marker: ti.template(),
    damage: ti.template(),
    nb: ti.template(),
    hurt: ti.template(),
    N: ti.i32,
    G: ti.i32,
    shield_half: ti.f32,
    nb_half: ti.f32,
):
    """GPU-4d：暴露损伤（化学遮蔽 + 接触遮蔽），付不起记 hurt。"""
    for p in ti.ndrange(N):
        if alive[p] == 0:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(pos_x[p], ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(pos_y[p], ti.i32)))
        own = marker[marker_type[p], iy, ix]
        shield_m = own / (own + shield_half)
        n = nb[iy, ix]
        shield_n = n / (n + nb_half)
        dmg = damage[iy, ix] * (1.0 - shield_m) * (1.0 - shield_n)
        e = energy[p]
        pay = ti.min(dmg, e)
        energy[p] = e - pay
        hurt[p] = 1 if pay < dmg else 0


