"""M5 reaction-word-v2 execution and local field actions.

Do not add biological opcodes here. The only semantics are the frozen low-level channels.
"""
import taichi as ti


@ti.func
def _signed_bits(raw, bits: ti.template()):
    mask = (ti.u32(1) << bits) - ti.u32(1)
    x = ti.cast(raw & mask, ti.i32)
    sign = ti.i32(1) << (bits - 1)
    if (x & sign) != 0:
        x -= ti.i32(1) << bits
    return x


@ti.func
def _signed_i8(raw):
    x = ti.cast(raw & ti.u32(255), ti.i32)
    if x >= 128:
        x -= 256
    return x


@ti.kernel
def clear_reaction_step(
    phase: ti.template(),
    scratch: ti.template(),
    state_delta: ti.template(),
    state_write_amount: ti.template(),
    force_x: ti.template(), force_y: ti.template(), uptake_drive: ti.template(),
    chemical_emit: ti.template(), substrate_write: ti.template(),
    surface_signal: ti.template(), bond_affinity: ti.template(), bond_energy_potential: ti.template(),
    build_effort: ti.template(), build_offset_x: ti.template(), build_offset_y: ti.template(),
    template_weight: ti.template(),
    substrate_write_amount: ti.template(), chemical_emit_amount: ti.template(),
    requested_uptake: ti.template(),
    N: ti.i32, LMAX: ti.i32, C: ti.i32,
):
    for p in range(N):
        state_write_amount[p] = 0.0
        force_x[p] = 0.0
        force_y[p] = 0.0
        uptake_drive[p] = 0.0
        substrate_write[p] = 0.0
        surface_signal[p] = 0.0
        bond_affinity[p] = 0.0
        bond_energy_potential[p] = 0.0
        build_effort[p] = 0.0
        build_offset_x[p] = 0.0
        build_offset_y[p] = 0.0
        template_weight[p] = 0.0
        substrate_write_amount[p] = 0.0
        chemical_emit_amount[p] = 0.0
        requested_uptake[p] = 0.0
        for g in range(LMAX):
            scratch[p, g] = 0.0
            state_delta[p, g] = 0.0
        for c in range(C):
            chemical_emit[p, c] = 0.0


@ti.kernel
def eval_reactions(
    phase: ti.template(),
    pos_x: ti.template(), pos_y: ti.template(), vel_x: ti.template(), vel_y: ti.template(),
    energy: ti.template(), genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(),
    scratch: ti.template(), state: ti.template(), state_delta: ti.template(),
    contact_pressure: ti.template(), contact_signal_sum: ti.template(), bonded_signal_sum: ti.template(),
    last_bond_net_flow: ti.template(), bond_load_sum: ti.template(),
    resource: ti.template(), free_matter: ti.template(), damage: ti.template(), substrate: ti.template(),
    chemical: ti.template(), grad: ti.template(),
    force_x: ti.template(), force_y: ti.template(), uptake_drive: ti.template(),
    chemical_emit: ti.template(), substrate_write: ti.template(),
    surface_signal: ti.template(), bond_affinity: ti.template(), bond_energy_potential: ti.template(),
    build_effort: ti.template(), build_offset_x: ti.template(), build_offset_y: ti.template(),
    template_weight: ti.template(),
    N: ti.i32, LMAX: ti.i32, G: ti.i32, C: ti.i32,
):
    for p in range(N):
        if phase[p] != 1:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
        L = ti.max(0, ti.min(LMAX, genome_len[p]))
        for g in range(LMAX):
            if g >= L:
                continue
            lo = genome_lo[p, g]
            hi = genome_hi[p, g]
            src_id = ti.cast(lo & ti.u32(63), ti.i32)
            dst_id = ti.cast((lo >> 6) & ti.u32(63), ti.i32)
            gain = ti.cast(_signed_bits(lo >> 12, 10), ti.f32) * (1.0 / 32.0)
            bias = ti.cast(_signed_bits(lo >> 22, 10), ti.f32) * (1.0 / 64.0)
            src_addr = _signed_i8(hi)
            dst_addr = _signed_i8(hi >> 8)
            selector = ti.cast((hi >> 16) & ti.u32(255), ti.i32)

            src = 0.0
            if src_id == 0:
                src = 1.0
            elif src_id == 1:
                src = energy[p]
            elif src_id == 2:
                src = resource[iy, ix]
            elif src_id == 3:
                src = ti.cast(free_matter[iy, ix], ti.f32)
            elif src_id == 4:
                src = damage[iy, ix]
            elif src_id == 5:
                src = substrate[iy, ix]
            elif src_id == 6:
                src = grad[0, 0, iy, ix]
            elif src_id == 7:
                src = grad[0, 1, iy, ix]
            elif src_id == 8:
                src = vel_x[p]
            elif src_id == 9:
                src = vel_y[p]
            elif src_id == 10:
                src = contact_pressure[p]
            elif src_id == 11:
                src = contact_signal_sum[p]
            elif src_id == 12:
                src = bonded_signal_sum[p]
            elif src_id == 13:
                src = last_bond_net_flow[p]
            elif src_id == 14:
                src = bond_load_sum[p]
            elif src_id == 15:
                if C > 0:
                    c = selector % C
                    src = chemical[c, iy, ix]
            elif src_id == 16:
                if C > 0:
                    c = selector % C
                    src = grad[c + 1, 0, iy, ix]
            elif src_id == 17:
                if C > 0:
                    c = selector % C
                    src = grad[c + 1, 1, iy, ix]
            elif src_id == 18:
                q = g + src_addr
                if q >= 0 and q < L:
                    src = state[p, q]
            elif src_id == 19:
                q = g + src_addr
                if q >= 0 and q < L:
                    src = scratch[p, q]

            delta = gain * ti.tanh(src + bias)
            if dst_id == 0:
                q = g + dst_addr
                if q >= 0 and q < L:
                    scratch[p, q] += delta
            elif dst_id == 1:
                q = g + dst_addr
                if q >= 0 and q < L:
                    state_delta[p, q] += delta
            elif dst_id == 2:
                force_x[p] += delta
            elif dst_id == 3:
                force_y[p] += delta
            elif dst_id == 4:
                uptake_drive[p] += delta
            elif dst_id == 5:
                if C > 0:
                    c = selector % C
                    chemical_emit[p, c] += delta
            elif dst_id == 6:
                substrate_write[p] += delta
            elif dst_id == 7:
                surface_signal[p] += delta
            elif dst_id == 8:
                bond_affinity[p] += delta
            elif dst_id == 9:
                bond_energy_potential[p] += delta
            elif dst_id == 10:
                build_effort[p] += delta
            elif dst_id == 11:
                build_offset_x[p] += delta
            elif dst_id == 12:
                build_offset_y[p] += delta
            elif dst_id == 13:
                template_weight[p] += delta


@ti.kernel
def commit_persistent_state(
    phase: ti.template(), genome_len: ti.template(), state: ti.template(), state_delta: ti.template(),
    state_write_amount: ti.template(), N: ti.i32, LMAX: ti.i32,
):
    for p in range(N):
        if phase[p] != 1:
            continue
        L = ti.max(0, ti.min(LMAX, genome_len[p]))
        amount = 0.0
        for g in range(LMAX):
            if g < L:
                old = state[p, g]
                new = ti.max(-1.0, ti.min(1.0, old + state_delta[p, g]))
                state[p, g] = new
                amount += ti.abs(new - old)
        state_write_amount[p] = amount


@ti.kernel
def accumulate_field_actions_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(),
    chemical_emit: ti.template(), substrate_write: ti.template(),
    substrate_write_amount: ti.template(), chemical_emit_amount: ti.template(),
    chemical_delta: ti.template(), substrate_delta: ti.template(),
    N: ti.i32, G: ti.i32, C: ti.i32, emit_scale: ti.f32, substrate_scale: ti.f32,
):
    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] != 1:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
        sreq = substrate_scale * substrate_write[p]
        substrate_delta[iy, ix] += sreq
        substrate_write_amount[p] = ti.abs(sreq)
        camount = 0.0
        for c in range(C):
            req = emit_scale * chemical_emit[p, c]
            chemical_delta[c, iy, ix] += req
            camount += ti.abs(req)
        chemical_emit_amount[p] = camount


@ti.kernel
def commit_field_actions(
    substrate: ti.template(), substrate_delta: ti.template(),
    chemical: ti.template(), chemical_delta: ti.template(),
    G: ti.i32, C: ti.i32,
):
    for i, j in ti.ndrange(G, G):
        substrate[i, j] = ti.max(-1.0, ti.min(1.0, substrate[i, j] + substrate_delta[i, j]))
    for c, i, j in ti.ndrange(C, G, G):
        chemical[c, i, j] += chemical_delta[c, i, j]


@ti.kernel
def accumulate_resource_demand_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), uptake_drive: ti.template(),
    requested_uptake: ti.template(), resource_demand: ti.template(),
    N: ti.i32, G: ti.i32, uptake_scale: ti.f32, uptake_cap: ti.f32,
):
    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] != 1:
            continue
        demand = ti.min(uptake_cap, uptake_scale * ti.max(0.0, uptake_drive[p]))
        requested_uptake[p] = demand
        ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
        resource_demand[iy, ix] += demand


@ti.kernel
def compute_resource_scale_and_remove(
    resource: ti.template(), resource_demand: ti.template(), resource_scale: ti.template(), G: ti.i32,
):
    for i, j in ti.ndrange(G, G):
        d = resource_demand[i, j]
        s = 1.0
        if d > 0.0:
            s = ti.min(1.0, resource[i, j] / d)
            resource[i, j] = ti.max(0.0, resource[i, j] - d * s)
        resource_scale[i, j] = s


@ti.kernel
def apply_resource_uptake(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), energy: ti.template(),
    requested_uptake: ti.template(), resource_scale: ti.template(), N: ti.i32, G: ti.i32,
):
    for p in range(N):
        if phase[p] != 1:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
        energy[p] += requested_uptake[p] * resource_scale[iy, ix]
