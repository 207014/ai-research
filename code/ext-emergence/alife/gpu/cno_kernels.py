"""CNO v1 frozen low-level dynamics.

This file contains only local physical/compute laws from CNO_V1_THEORY.md.  There are no
high-level behavior, reward, species, role, or organism-identity branches.
"""
import taichi as ti

from . import cno_rng as rng
from .cno_codec import (
    CONNECTED_DEST_COUNT, CONNECTED_SOURCE_COUNT, PREDICATE_COUNT,
    SRC_CONST_ONE, SRC_OWN_WORK, SRC_OWN_MASS, SRC_OWN_ORDER_FRACTION,
    SRC_VELOCITY_X, SRC_VELOCITY_Y, SRC_LOCAL_FREE_MATERIAL,
    SRC_FREE_MATERIAL_GX, SRC_FREE_MATERIAL_GY, SRC_SIGNAL_LOCAL,
    SRC_SIGNAL_GX, SRC_SIGNAL_GY, SRC_LOCAL_HEAT, SRC_WORK_REGISTER_REL,
    SRC_LONG_MEMORY_REL, SRC_JUNCTION_SIGNAL, SRC_JUNCTION_STRENGTH_SUM,
    DST_WORK_REGISTER_REL, DST_LONG_MEMORY_REL,
    DST_MOVE_X, DST_MOVE_Y, DST_TRANSPORT, DST_CONVERSION, DST_SIGNAL,
    DST_REPAIR_ORDER, DST_REPRODUCE, DST_REPRO_OFFSET_X, DST_REPRO_OFFSET_Y,
    DST_CHILD_MASS_FRACTION, DST_JUNCTION_SIGNAL, DST_JUNCTION_AFFINITY,
    PRED_ALWAYS, PRED_POSITIVE, PRED_NEGATIVE,
    PRED_ABS_GT_ONE,
)


@ti.func
def _signed_bits(raw: ti.u32, bits: ti.i32) -> ti.i32:
    mask = (ti.u32(1) << bits) - ti.u32(1)
    v = ti.cast(raw & mask, ti.i32)
    sign = 1 << (bits - 1)
    if v >= sign:
        v -= 1 << bits
    return v


@ti.func
def _signed_i8(raw: ti.u32) -> ti.i32:
    v = ti.cast(raw & ti.u32(255), ti.i32)
    if v >= 128:
        v -= 256
    return v


@ti.func
def _cell_x(x: ti.f32, G: ti.i32) -> ti.i32:
    return ti.max(0, ti.min(G - 1, ti.cast(ti.floor(x), ti.i32)))


@ti.func
def _wrap(x: ti.f32, G: ti.f32) -> ti.f32:
    return x - ti.floor(x / G) * G


@ti.func
def _torus_delta(a: ti.f32, b: ti.f32, G: ti.f32) -> ti.f32:
    d = a - b
    d -= ti.floor(d / G + 0.5) * G
    return d


@ti.func
def _body_total(material: ti.template(), p: ti.i32) -> ti.i32:
    q = 0
    for k in ti.static(range(4)):
        q += material[p, k]
    return q


@ti.func
def _hereditary_capacity_slots(order_micro: ti.i32, density: ti.i32, material_scale: ti.i32) -> ti.i64:
    return (
        ti.cast(ti.max(0, order_micro), ti.i64)
        * ti.cast(ti.max(0, density), ti.i64)
    ) // ti.cast(material_scale, ti.i64)


@ti.func
def _relative_ring_index(ip: ti.i32, relative: ti.i32, width: ti.i32) -> ti.i32:
    # Scientific register addressing depends only on the physical ring width, never R_alloc.
    # i64 prevents the address sum itself from overflowing when the physical ring is large.
    w = ti.cast(width, ti.i64)
    q = (ti.cast(ip, ti.i64) + ti.cast(relative, ti.i64)) % w
    if q < 0:
        q += w
    return ti.cast(q, ti.i32)


@ti.func
def _split_proportional(amount: ti.i32, q0: ti.i32, q1: ti.i32, q2: ti.i32, q3: ti.i32, start: ti.i32):
    q = ti.Vector([q0, q1, q2, q3])
    out = ti.Vector([0, 0, 0, 0])
    total = q0 + q1 + q2 + q3
    take = ti.min(ti.max(0, amount), total)
    assigned = 0
    if take > 0 and total > 0:
        for k in ti.static(range(4)):
            out[k] = ti.cast(
                (ti.cast(take, ti.i64) * ti.cast(q[k], ti.i64)) // ti.cast(total, ti.i64),
                ti.i32,
            )
            assigned += out[k]
        rem = take - assigned
        for j in ti.static(range(4)):
            k = (start + j) % 4
            if rem > 0 and out[k] < q[k]:
                out[k] += 1
                rem -= 1
    return out


@ti.kernel
def rebuild_slot_index(
    phase: ti.template(), active_slots: ti.template(), active_count: ti.template(),
    free_slots: ti.template(), free_count: ti.template(), N: ti.i32,
):
    na = 0
    nf = 0
    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] == 0:
            free_slots[nf] = p
            nf += 1
        else:
            active_slots[na] = p
            na += 1
    active_count[0] = na
    free_count[0] = nf


@ti.kernel
def moving_pump_s3_to_s0(
    free_material: ti.template(), pump_credit: ti.template(), external_energy_in: ti.template(),
    cumulative_external_energy_in: ti.template(),
    G: ti.i32, material_scale: ti.i32, center_x: ti.f32, center_y: ti.f32,
    radius: ti.f32, rate_mass: ti.f32, e0: ti.f32, e3: ti.f32,
):
    external_energy_in[None] = 0.0
    rate_micro = ti.max(0.0, rate_mass) * ti.cast(material_scale, ti.f32)
    r2 = ti.max(0.0, radius) * ti.max(0.0, radius)
    total = ti.f64(0.0)
    for iy, ix in ti.ndrange(G, G):
        dx = _torus_delta(ti.cast(ix, ti.f32) + 0.5, center_x, ti.cast(G, ti.f32))
        dy = _torus_delta(ti.cast(iy, ti.f32) + 0.5, center_y, ti.cast(G, ti.f32))
        if dx * dx + dy * dy <= r2:
            raw = pump_credit[iy, ix] + rate_micro
            req = ti.cast(ti.floor(raw), ti.i32)
            pump_credit[iy, ix] = raw - ti.cast(req, ti.f32)
            moved = ti.min(ti.max(0, req), free_material[3, iy, ix])
            if moved > 0:
                free_material[3, iy, ix] -= moved
                free_material[0, iy, ix] += moved
                dm = ti.cast(moved, ti.f64) / ti.cast(material_scale, ti.f64)
                total += dm * ti.cast(e0 - e3, ti.f64)
    external_energy_in[None] = total
    cumulative_external_energy_in[None] += total


@ti.kernel
def diffuse_signal(
    current: ti.template(), nxt: ti.template(), G: ti.i32, C: ti.i32,
    diffusion: ti.f32, decay: ti.f32,
):
    d = ti.max(0.0, ti.min(1.0, diffusion))
    keep = ti.max(0.0, ti.min(1.0, decay))
    for c, iy, ix in ti.ndrange(C, G, G):
        xm = (ix - 1 + G) % G; xp = (ix + 1) % G
        ym = (iy - 1 + G) % G; yp = (iy + 1) % G
        avg = 0.25 * (current[c, iy, xm] + current[c, iy, xp] + current[c, ym, ix] + current[c, yp, ix])
        nxt[c, iy, ix] = keep * ((1.0 - d) * current[c, iy, ix] + d * avg)


@ti.kernel
def diffuse_thermal(
    current: ti.template(), nxt: ti.template(), external_out: ti.template(),
    cumulative_external_out: ti.template(),
    G: ti.i32, diffusion: ti.f32, retention: ti.f32,
):
    d = ti.max(0.0, ti.min(1.0, diffusion))
    keep = ti.max(0.0, ti.min(1.0, retention))
    lost = ti.f64(0.0)
    for iy, ix in ti.ndrange(G, G):
        xm = (ix - 1 + G) % G; xp = (ix + 1) % G
        ym = (iy - 1 + G) % G; yp = (iy + 1) % G
        avg = 0.25 * (current[iy, xm] + current[iy, xp] + current[ym, ix] + current[yp, ix])
        mixed = (1.0 - d) * current[iy, ix] + d * avg
        new = keep * mixed
        nxt[iy, ix] = new
        lost += ti.cast(mixed - new, ti.f64)
    external_out[None] = lost
    cumulative_external_out[None] += lost


@ti.kernel
def compute_world_gradients(
    free_material: ti.template(), free_grad: ti.template(),
    signal: ti.template(), signal_grad: ti.template(),
    G: ti.i32, C: ti.i32, material_scale: ti.i32,
):
    inv = 1.0 / ti.cast(material_scale, ti.f32)
    for k, iy, ix in ti.ndrange(4, G, G):
        xm = (ix - 1 + G) % G; xp = (ix + 1) % G
        ym = (iy - 1 + G) % G; yp = (iy + 1) % G
        free_grad[k, 0, iy, ix] = 0.5 * ti.cast(free_material[k, iy, xp] - free_material[k, iy, xm], ti.f32) * inv
        free_grad[k, 1, iy, ix] = 0.5 * ti.cast(free_material[k, yp, ix] - free_material[k, ym, ix], ti.f32) * inv
    for c, iy, ix in ti.ndrange(C, G, G):
        xm = (ix - 1 + G) % G; xp = (ix + 1) % G
        ym = (iy - 1 + G) % G; yp = (iy + 1) % G
        signal_grad[c, 0, iy, ix] = 0.5 * (signal[c, iy, xp] - signal[c, iy, xm])
        signal_grad[c, 1, iy, ix] = 0.5 * (signal[c, yp, ix] - signal[c, ym, ix])


@ti.kernel
def decay_memory_and_clear_requests(
    phase: ti.template(), genome_len: ti.template(), order_micro: ti.template(),
    work_register: ti.template(), long_memory: ti.template(),
    local_heat: ti.template(), executed: ti.template(),
    move_x: ti.template(), move_y: ti.template(), transport: ti.template(), conversion: ti.template(),
    signal_req: ti.template(), junction_signal_req: ti.template(), junction_affinity: ti.template(),
    repair: ti.template(), reproduce: ti.template(),
    repro_ox: ti.template(), repro_oy: ti.template(), child_fraction: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), LMAX: ti.i32, R: ti.i32, C: ti.i32,
    material_scale: ti.i32, working_slots_per_order_mass: ti.f32, long_slots_per_order_mass: ti.f32,
    working_retention: ti.f32, long_retention: ti.f32,
):
    wr = ti.max(0.0, ti.min(1.0, working_retention))
    lr = ti.max(0.0, ti.min(1.0, long_retention))
    for ai in range(active_count[0]):
        p = active_slots[ai]
        local_heat[p] = 0.0
        executed[p] = 0
        move_x[p] = 0.0; move_y[p] = 0.0
        repair[p] = 0.0; reproduce[p] = 0.0
        junction_affinity[p] = 0.0
        repro_ox[p] = 0.0; repro_oy[p] = 0.0; child_fraction[p] = 0.0
        for k in ti.static(range(4)):
            transport[p, k] = 0.0
        for k in ti.static(range(3)):
            conversion[p, k] = 0.0
        for c in range(C):
            signal_req[p, c] = 0.0
            junction_signal_req[p, c] = 0.0
        O_mass = ti.cast(ti.max(0, order_micro[p]), ti.f32) / ti.cast(material_scale, ti.f32)
        r_access = ti.max(0, ti.cast(ti.floor(
            ti.max(0.0, working_slots_per_order_mass) * O_mass
        ), ti.i32))
        L = ti.max(0, ti.min(LMAX, genome_len[p]))
        m_access = ti.min(L, ti.max(0, ti.cast(ti.floor(
            ti.max(0.0, long_slots_per_order_mass) * O_mass
        ), ti.i32)))
        for r in range(R):
            if r < r_access:
                work_register[p, r] *= wr
            else:
                work_register[p, r] = 0.0
        for g in range(L):
            if g < m_access:
                long_memory[p, g] *= lr
            else:
                long_memory[p, g] = 0.0


@ti.kernel
def execute_microcode(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), vel_x: ti.template(), vel_y: ti.template(),
    work_energy: ti.template(), material: ti.template(), order_micro: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(), pc: ti.template(),
    cycle_fraction: ti.template(), work_register: ti.template(), long_memory: ti.template(),
    free_material: ti.template(), free_grad: ti.template(), signal: ti.template(), signal_grad: ti.template(),
    thermal: ti.template(), junction_input: ti.template(), junction_strength_sum: ti.template(),
    local_heat: ti.template(), executed: ti.template(),
    move_x: ti.template(), move_y: ti.template(), transport: ti.template(), conversion: ti.template(),
    signal_req: ti.template(), junction_signal_req: ti.template(), junction_affinity: ti.template(),
    repair: ti.template(), reproduce: ti.template(), repro_ox: ti.template(),
    repro_oy: ti.template(), child_fraction: ti.template(), active_slots: ti.template(), active_count: ti.template(),
    LMAX: ti.i32, R: ti.i32, C: ti.i32, G: ti.i32, material_scale: ti.i32,
    cycles_per_order_mass: ti.f32, working_slots_per_order_mass: ti.f32, long_slots_per_order_mass: ti.f32,
    base_cost: ti.f32, sensor_cost: ti.f32,
    reg_read_cost: ti.f32, reg_write_cost: ti.f32, long_read_cost: ti.f32, long_write_cost: ti.f32,
):
    inv_mass = 1.0 / ti.cast(material_scale, ti.f32)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        L = ti.max(0, ti.min(LMAX, genome_len[p]))
        O = ti.max(0, order_micro[p])
        if phase[p] != 1 or L <= 0 or O <= 0:
            cycle_fraction[p] = ti.max(0.0, ti.min(0.999999, cycle_fraction[p]))
            continue
        O_mass = ti.cast(O, ti.f32) * inv_mass
        r_access = ti.max(0, ti.cast(ti.floor(
            ti.max(0.0, working_slots_per_order_mass) * O_mass
        ), ti.i32))
        m_access = ti.min(L, ti.max(0, ti.cast(ti.floor(
            ti.max(0.0, long_slots_per_order_mass) * O_mass
        ), ti.i32)))
        budget = ti.max(0.0, cycle_fraction[p]) + ti.max(0.0, cycles_per_order_mass) * ti.cast(O, ti.f32) * inv_mass
        cycles = ti.cast(ti.floor(budget), ti.i32)
        cycle_fraction[p] = budget - ti.cast(cycles, ti.f32)
        ip = pc[p]
        if ip < 0 or ip >= L:
            ip = 0
        done = 0
        running = 1
        while done < cycles and running != 0:
            lo = genome_lo[p, ip]
            hi = genome_hi[p, ip]
            src_id = ti.cast(lo & ti.u32(63), ti.i32)
            dst_id = ti.cast((lo >> 6) & ti.u32(63), ti.i32)
            gain = ti.cast(_signed_bits(lo >> 12, 10), ti.f32) * (1.0 / 32.0)
            bias = ti.cast(_signed_bits(lo >> 22, 10), ti.f32) * (1.0 / 64.0)
            src_addr = _signed_i8(hi)
            dst_addr = _signed_i8(hi >> 8)
            selector = ti.cast((hi >> 16) & ti.u32(255), ti.i32)
            pred = ti.cast((hi >> 24) & ti.u32(3), ti.i32)

            read_cost = ti.max(0.0, base_cost)
            if (src_id >= SRC_OWN_WORK and src_id <= SRC_LOCAL_HEAT) or src_id == SRC_JUNCTION_SIGNAL or src_id == SRC_JUNCTION_STRENGTH_SUM:
                read_cost += ti.max(0.0, sensor_cost)

            ix = _cell_x(pos_x[p], G); iy = _cell_x(pos_y[p], G)
            total = _body_total(material, p)
            src = 0.0
            if src_id == SRC_CONST_ONE:
                src = 1.0
            elif src_id == SRC_OWN_WORK:
                src = work_energy[p]
            elif src_id == SRC_OWN_MASS:
                src = ti.cast(total, ti.f32) * inv_mass
            elif src_id == SRC_OWN_ORDER_FRACTION:
                if total > 0:
                    src = ti.cast(order_micro[p], ti.f32) / ti.cast(total, ti.f32)
            elif src_id == SRC_VELOCITY_X:
                src = vel_x[p]
            elif src_id == SRC_VELOCITY_Y:
                src = vel_y[p]
            elif src_id == SRC_LOCAL_FREE_MATERIAL:
                src = ti.cast(free_material[selector % 4, iy, ix], ti.f32) * inv_mass
            elif src_id == SRC_FREE_MATERIAL_GX:
                src = free_grad[selector % 4, 0, iy, ix]
            elif src_id == SRC_FREE_MATERIAL_GY:
                src = free_grad[selector % 4, 1, iy, ix]
            elif src_id == SRC_SIGNAL_LOCAL:
                src = signal[selector % C, iy, ix]
            elif src_id == SRC_SIGNAL_GX:
                src = signal_grad[selector % C, 0, iy, ix]
            elif src_id == SRC_SIGNAL_GY:
                src = signal_grad[selector % C, 1, iy, ix]
            elif src_id == SRC_LOCAL_HEAT:
                src = thermal[iy, ix]
            elif src_id == SRC_JUNCTION_SIGNAL:
                src = junction_input[p, selector % C]
            elif src_id == SRC_JUNCTION_STRENGTH_SUM:
                src = junction_strength_sum[p]
            elif src_id == SRC_WORK_REGISTER_REL:
                if r_access > 0:
                    q = _relative_ring_index(ip, src_addr, r_access)
                    src = work_register[p, q]
                    read_cost += ti.max(0.0, reg_read_cost)
            elif src_id == SRC_LONG_MEMORY_REL:
                q = ip + src_addr
                if q >= 0 and q < m_access:
                    src = long_memory[p, q]
                    read_cost += ti.max(0.0, long_read_cost)

            z = src + bias
            allow = 0
            if pred == PRED_ALWAYS:
                allow = 1
            elif pred == PRED_POSITIVE and z > 0.0:
                allow = 1
            elif pred == PRED_NEGATIVE and z < 0.0:
                allow = 1
            elif pred == PRED_ABS_GT_ONE and ti.abs(z) > 1.0:
                allow = 1

            cost = read_cost
            if allow != 0 and dst_id == DST_WORK_REGISTER_REL and r_access > 0:
                cost += ti.max(0.0, reg_write_cost)
            elif allow != 0 and dst_id == DST_LONG_MEMORY_REL:
                q = ip + dst_addr
                if q >= 0 and q < m_access:
                    cost += ti.max(0.0, long_write_cost)

            if work_energy[p] + 1.0e-12 < cost:
                running = 0
            else:
                work_energy[p] -= cost
                local_heat[p] += cost
                if allow != 0:
                    delta = gain * ti.tanh(z)
                    if dst_id == DST_WORK_REGISTER_REL:
                        if r_access > 0:
                            q = _relative_ring_index(ip, dst_addr, r_access)
                            work_register[p, q] = ti.max(-1.0, ti.min(1.0, work_register[p, q] + delta))
                    elif dst_id == DST_LONG_MEMORY_REL:
                        q = ip + dst_addr
                        if q >= 0 and q < m_access:
                            long_memory[p, q] = ti.max(-1.0, ti.min(1.0, long_memory[p, q] + delta))
                    elif dst_id == DST_MOVE_X:
                        move_x[p] += delta
                    elif dst_id == DST_MOVE_Y:
                        move_y[p] += delta
                    elif dst_id == DST_TRANSPORT:
                        transport[p, selector % 4] += delta
                    elif dst_id == DST_CONVERSION:
                        conversion[p, selector % 3] += delta
                    elif dst_id == DST_SIGNAL:
                        signal_req[p, selector % C] += delta
                    elif dst_id == DST_REPAIR_ORDER:
                        repair[p] += delta
                    elif dst_id == DST_REPRODUCE:
                        reproduce[p] += delta
                    elif dst_id == DST_REPRO_OFFSET_X:
                        repro_ox[p] += delta
                    elif dst_id == DST_REPRO_OFFSET_Y:
                        repro_oy[p] += delta
                    elif dst_id == DST_CHILD_MASS_FRACTION:
                        child_fraction[p] += delta
                    elif dst_id == DST_JUNCTION_SIGNAL:
                        junction_signal_req[p, selector % C] += delta
                    elif dst_id == DST_JUNCTION_AFFINITY:
                        junction_affinity[p] += delta
                ip += 1
                if ip >= L:
                    ip = 0
                done += 1
        pc[p] = ip
        executed[p] = done


@ti.kernel
def commit_signal_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), work_energy: ti.template(),
    request_signal: ti.template(), signal_delta: ti.template(), local_heat: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), G: ti.i32, C: ti.i32,
    emit_scale: ti.f32, emit_cost_per_unit: ti.f32,
):
    ti.loop_config(serialize=True)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] == 1:
            total_cost = 0.0
            for c in range(C):
                amp = ti.tanh(request_signal[p, c]) * emit_scale
                total_cost += ti.abs(amp) * ti.max(0.0, emit_cost_per_unit)
            scale = 1.0
            available = ti.max(0.0, work_energy[p])
            if total_cost > available and total_cost > 0.0:
                scale = available / total_cost
            ix = _cell_x(pos_x[p], G); iy = _cell_x(pos_y[p], G)
            for c in range(C):
                amp = ti.tanh(request_signal[p, c]) * emit_scale * scale
                signal_delta[c, iy, ix] += amp
            paid = total_cost * scale
            work_energy[p] = available - paid
            local_heat[p] += paid


@ti.kernel
def apply_signal_delta(signal: ti.template(), delta: ti.template(), G: ti.i32, C: ti.i32):
    for c, iy, ix in ti.ndrange(C, G, G):
        signal[c, iy, ix] += delta[c, iy, ix]
        delta[c, iy, ix] = 0.0


@ti.kernel
def prepare_transport_requests(
    phase: ti.template(), work_energy: ti.template(), material: ti.template(), action: ti.template(),
    request_micro: ti.template(), active_slots: ti.template(), active_count: ti.template(),
    material_scale: ti.i32, cap_mass: ti.f32, work_cost_per_mass: ti.f32,
):
    cap_micro = ti.max(0, ti.cast(ti.floor(cap_mass * ti.cast(material_scale, ti.f32) + 1e-6), ti.i32))
    for ai in range(active_count[0]):
        p = active_slots[ai]
        total_abs = 0
        for k in ti.static(range(4)):
            request_micro[p, k] = 0
        if phase[p] == 1 and cap_micro > 0:
            for k in ti.static(range(4)):
                a = ti.max(-1.0, ti.min(1.0, ti.tanh(action[p, k])))
                req = ti.cast(ti.floor(ti.abs(a) * ti.cast(cap_micro, ti.f32) + 1e-6), ti.i32)
                if a < 0.0:
                    req = -ti.min(req, material[p, k])
                request_micro[p, k] = req
                total_abs += ti.abs(req)
            if work_cost_per_mass > 0.0 and total_abs > 0:
                max_by_energy = ti.cast(ti.floor(
                    ti.max(0.0, work_energy[p]) * ti.cast(material_scale, ti.f32) / work_cost_per_mass
                ), ti.i32)
                if total_abs > max_by_energy:
                    for k in ti.static(range(4)):
                        req = request_micro[p, k]
                        mag = ti.cast(
                            (ti.cast(ti.abs(req), ti.i64) * ti.cast(max_by_energy, ti.i64)) // ti.cast(total_abs, ti.i64),
                            ti.i32,
                        )
                        request_micro[p, k] = mag if req >= 0 else -mag


@ti.kernel
def accumulate_transport_demand_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), request_micro: ti.template(),
    demand: ti.template(), active_slots: ti.template(), active_count: ti.template(), G: ti.i32,
):
    ti.loop_config(serialize=True)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] == 1:
            ix = _cell_x(pos_x[p], G); iy = _cell_x(pos_y[p], G)
            for k in ti.static(range(4)):
                if request_micro[p, k] > 0:
                    demand[k, iy, ix] += request_micro[p, k]


@ti.kernel
def compute_transport_actual(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), free_material: ti.template(),
    request_micro: ti.template(), demand: ti.template(), actual_micro: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), G: ti.i32,
):
    for ai in range(active_count[0]):
        p = active_slots[ai]
        for k in ti.static(range(4)):
            actual_micro[p, k] = 0
        if phase[p] == 1:
            ix = _cell_x(pos_x[p], G); iy = _cell_x(pos_y[p], G)
            for k in ti.static(range(4)):
                req = request_micro[p, k]
                if req > 0:
                    d = demand[k, iy, ix]
                    available = free_material[k, iy, ix]
                    available64 = ti.cast(available, ti.i64)
                    if d <= available64:
                        actual_micro[p, k] = req
                    elif d > 0 and available > 0:
                        actual_micro[p, k] = ti.cast(
                            (ti.cast(req, ti.i64) * available64) // d, ti.i32
                        )
                elif req < 0:
                    actual_micro[p, k] = req


@ti.kernel
def commit_transport_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), work_energy: ti.template(),
    material: ti.template(), order_micro: ti.template(), order_decay_credit: ti.template(),
    decompose_credit: ti.template(), free_material: ti.template(), actual_micro: ti.template(),
    local_heat: ti.template(), active_slots: ti.template(), active_count: ti.template(), G: ti.i32,
    material_scale: ti.i32, work_cost_per_mass: ti.f32, order_energy_per_mass: ti.f32,
):
    ti.loop_config(serialize=True)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] == 1:
            old_q = _body_total(material, p)
            old_o = ti.max(0, ti.min(old_q, order_micro[p]))
            old_u = ti.max(0, old_q - old_o)
            ix = _cell_x(pos_x[p], G); iy = _cell_x(pos_y[p], G)
            moved_abs = 0
            for k in ti.static(range(4)):
                a = actual_micro[p, k]
                if a > 0:
                    material[p, k] += a
                    free_material[k, iy, ix] -= a
                    moved_abs += a
                elif a < 0:
                    rel = ti.min(-a, material[p, k])
                    material[p, k] -= rel
                    free_material[k, iy, ix] += rel
                    moved_abs += rel
            if moved_abs > 0:
                cost = ti.cast(moved_abs, ti.f32) / ti.cast(material_scale, ti.f32) * ti.max(0.0, work_cost_per_mass)
                work_energy[p] = ti.max(0.0, work_energy[p] - cost)
                local_heat[p] += cost
            q = _body_total(material, p)
            new_o = ti.min(old_o, q)
            new_u = ti.max(0, q - new_o)
            if new_o < old_o:
                if new_o > 0:
                    order_decay_credit[p] *= ti.cast(new_o, ti.f32) / ti.cast(old_o, ti.f32)
                else:
                    order_decay_credit[p] = 0.0
            if new_u < old_u:
                if new_u > 0:
                    decompose_credit[p] *= ti.cast(new_u, ti.f32) / ti.cast(old_u, ti.f32)
                else:
                    decompose_credit[p] = 0.0
            if new_o < old_o:
                lost = old_o - new_o
                local_heat[p] += ti.cast(lost, ti.f32) / ti.cast(material_scale, ti.f32) * ti.max(0.0, order_energy_per_mass)
            order_micro[p] = new_o
            if q <= 0:
                local_heat[p] += ti.max(0.0, work_energy[p])
                work_energy[p] = 0.0
                order_micro[p] = 0
                order_decay_credit[p] = 0.0
                decompose_credit[p] = 0.0
                phase[p] = 0


@ti.kernel
def prepare_conversion_requests(
    phase: ti.template(), work_energy: ti.template(), material: ti.template(), action: ti.template(),
    request_micro: ti.template(), active_slots: ti.template(), active_count: ti.template(),
    material_scale: ti.i32, cap_mass: ti.f32, e0: ti.f32, e1: ti.f32, e2: ti.f32, e3: ti.f32,
    loss_per_mass: ti.f32,
):
    cap_micro = ti.max(0, ti.cast(ti.floor(cap_mass * ti.cast(material_scale, ti.f32) + 1e-6), ti.i32))
    for ai in range(active_count[0]):
        p = active_slots[ai]
        for k in ti.static(range(3)):
            request_micro[p, k] = 0
        if phase[p] == 1 and cap_micro > 0:
            for k in ti.static(range(3)):
                a = ti.max(-1.0, ti.min(1.0, ti.tanh(action[p, k])))
                mag = ti.cast(ti.floor(ti.abs(a) * ti.cast(cap_micro, ti.f32) + 1e-6), ti.i32)
                request_micro[p, k] = mag if a >= 0.0 else -mag
            for s in ti.static(range(4)):
                outgoing = 0
                if s < 3 and request_micro[p, s] > 0:
                    outgoing += request_micro[p, s]
                if s > 0 and request_micro[p, s - 1] < 0:
                    outgoing += -request_micro[p, s - 1]
                available = material[p, s]
                if outgoing > available and outgoing > 0:
                    if s < 3 and request_micro[p, s] > 0:
                        r = request_micro[p, s]
                        request_micro[p, s] = ti.cast(
                            (ti.cast(r, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(outgoing, ti.i64), ti.i32
                        )
                    if s > 0 and request_micro[p, s - 1] < 0:
                        r = -request_micro[p, s - 1]
                        mag = ti.cast(
                            (ti.cast(r, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(outgoing, ti.i64), ti.i32
                        )
                        request_micro[p, s - 1] = -mag
            # Energy settlement is order-independent.  First account every candidate flux
            # against the same old work reservoir plus all simultaneous net-positive chemical
            # gains; then scale only net-consuming fluxes together.
            eps = ti.Vector([e0, e1, e2, e3])
            positive_gain = 0.0
            consuming_cost = 0.0
            for k in ti.static(range(3)):
                r = request_micro[p, k]
                gap = eps[k] - eps[k + 1]
                if r > 0:
                    dm = ti.cast(r, ti.f32) / ti.cast(material_scale, ti.f32)
                    net = dm * (gap - loss_per_mass)
                    if net >= 0.0:
                        positive_gain += net
                    else:
                        consuming_cost += -net
                elif r < 0:
                    dm = ti.cast(-r, ti.f32) / ti.cast(material_scale, ti.f32)
                    consuming_cost += dm * (gap + loss_per_mass)
            available = ti.max(0.0, work_energy[p]) + positive_gain
            if consuming_cost > available and consuming_cost > 0.0:
                ratio = available / consuming_cost
                for k in ti.static(range(3)):
                    r = request_micro[p, k]
                    gap = eps[k] - eps[k + 1]
                    if r > 0 and gap - loss_per_mass < 0.0:
                        request_micro[p, k] = ti.cast(ti.floor(ti.cast(r, ti.f32) * ratio), ti.i32)
                    elif r < 0:
                        request_micro[p, k] = -ti.cast(ti.floor(ti.cast(-r, ti.f32) * ratio), ti.i32)


@ti.kernel
def commit_conversion(
    phase: ti.template(), work_energy: ti.template(), material: ti.template(), request_micro: ti.template(),
    actual_micro: ti.template(), local_heat: ti.template(), active_slots: ti.template(), active_count: ti.template(),
    material_scale: ti.i32, e0: ti.f32, e1: ti.f32, e2: ti.f32, e3: ti.f32, loss_per_mass: ti.f32,
):
    eps = ti.Vector([e0, e1, e2, e3])
    for ai in range(active_count[0]):
        p = active_slots[ai]
        for k in ti.static(range(3)):
            actual_micro[p, k] = 0
        if phase[p] == 1:
            work_delta = 0.0
            heat = 0.0
            for k in ti.static(range(3)):
                r = request_micro[p, k]
                if r > 0:
                    moved = ti.min(r, material[p, k])
                    material[p, k] -= moved
                    material[p, k + 1] += moved
                    actual_micro[p, k] = moved
                    dm = ti.cast(moved, ti.f32) / ti.cast(material_scale, ti.f32)
                    work_delta += dm * ((eps[k] - eps[k + 1]) - loss_per_mass)
                    heat += dm * loss_per_mass
                elif r < 0:
                    moved = ti.min(-r, material[p, k + 1])
                    dm = ti.cast(moved, ti.f32) / ti.cast(material_scale, ti.f32)
                    cost = dm * ((eps[k] - eps[k + 1]) + loss_per_mass)
                    material[p, k + 1] -= moved
                    material[p, k] += moved
                    actual_micro[p, k] = -moved
                    work_delta -= cost
                    heat += dm * loss_per_mass
            # prepare_conversion_requests already proved aggregate affordability from the
            # same synchronous candidate set; no channel-order borrowing is permitted here.
            work_energy[p] += work_delta
            local_heat[p] += heat


@ti.kernel
def commit_repair(
    phase: ti.template(), material: ti.template(), work_energy: ti.template(), order_micro: ti.template(),
    decompose_credit: ti.template(), request_repair: ti.template(), local_heat: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
    material_scale: ti.i32, cap_mass: ti.f32, order_energy: ti.f32, repair_loss: ti.f32,
):
    cap_micro = ti.max(0, ti.cast(ti.floor(cap_mass * ti.cast(material_scale, ti.f32) + 1e-6), ti.i32))
    unit_cost = ti.max(0.0, order_energy + repair_loss) / ti.cast(material_scale, ti.f32)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] == 1:
            q = _body_total(material, p)
            old_u = ti.max(0, q - order_micro[p])
            missing = ti.max(0, q - order_micro[p])
            a = ti.max(0.0, ti.tanh(request_repair[p]))
            wanted = ti.min(missing, ti.cast(ti.floor(a * ti.cast(cap_micro, ti.f32) + 1e-6), ti.i32))
            actual = wanted
            if unit_cost > 0.0:
                affordable = ti.cast(ti.floor(ti.max(0.0, work_energy[p]) / unit_cost + 1e-6), ti.i32)
                actual = ti.min(actual, affordable)
            if actual > 0:
                cost = ti.cast(actual, ti.f32) * unit_cost
                work_energy[p] -= cost
                order_micro[p] += actual
                new_u = ti.max(0, q - order_micro[p])
                if new_u > 0 and old_u > 0:
                    decompose_credit[p] *= ti.cast(new_u, ti.f32) / ti.cast(old_u, ti.f32)
                else:
                    decompose_credit[p] = 0.0
                local_heat[p] += ti.cast(actual, ti.f32) / ti.cast(material_scale, ti.f32) * ti.max(0.0, repair_loss)


@ti.kernel
def commit_movement(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), vel_x: ti.template(), vel_y: ti.template(),
    work_energy: ti.template(), material: ti.template(), request_x: ti.template(), request_y: ti.template(),
    local_heat: ti.template(), active_slots: ti.template(), active_count: ti.template(), G: ti.i32,
    material_scale: ti.i32, move_scale: ti.f32, max_distance: ti.f32, cost_per_mass_distance: ti.f32,
):
    gf = ti.cast(G, ti.f32)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        vel_x[p] = 0.0; vel_y[p] = 0.0
        if phase[p] == 1:
            q = _body_total(material, p)
            if q > 0:
                mass = ti.cast(q, ti.f32) / ti.cast(material_scale, ti.f32)
                dx = ti.max(-1.0, ti.min(1.0, ti.tanh(request_x[p]))) * move_scale / ti.max(mass, 1.0 / ti.cast(material_scale, ti.f32))
                dy = ti.max(-1.0, ti.min(1.0, ti.tanh(request_y[p]))) * move_scale / ti.max(mass, 1.0 / ti.cast(material_scale, ti.f32))
                dist = ti.sqrt(dx * dx + dy * dy)
                md = ti.max(0.0, max_distance)
                if dist > md and dist > 1e-12:
                    s = md / dist
                    dx *= s; dy *= s; dist = md
                wanted = ti.max(0.0, cost_per_mass_distance) * mass * dist
                scale = 1.0
                available = ti.max(0.0, work_energy[p])
                if wanted > available and wanted > 0.0:
                    scale = available / wanted
                dx *= scale; dy *= scale
                paid = wanted * scale
                work_energy[p] = available - paid
                local_heat[p] += paid
                pos_x[p] = _wrap(pos_x[p] + dx, gf)
                pos_y[p] = _wrap(pos_y[p] + dy, gf)
                vel_x[p] = dx; vel_y[p] = dy


@ti.func
def _random_instruction(seed: ti.i32, step: ti.i64, pid: ti.i64, base_ch: ti.i32):
    src = ti.cast(rng.hash_u32(seed, step, pid, base_ch) % ti.u32(CONNECTED_SOURCE_COUNT), ti.i32)
    dst = ti.cast(rng.hash_u32(seed, step, pid, base_ch + 1) % ti.u32(CONNECTED_DEST_COUNT), ti.i32)
    mag = 1 + ti.cast(rng.hash_u32(seed, step, pid, base_ch + 2) % ti.u32(256), ti.i32)
    sign = rng.hash_u32(seed, step, pid, base_ch + 3) & ti.u32(1)
    gcode = mag if sign == 0 else -mag
    bcode = ti.cast(rng.hash_u32(seed, step, pid, base_ch + 4) % ti.u32(257), ti.i32) - 128
    lo = ti.u32(src) | (ti.u32(dst) << 6) | (ti.u32(gcode & 1023) << 12) | (ti.u32(bcode & 1023) << 22)
    sa = rng.hash_u32(seed, step, pid, base_ch + 5) & ti.u32(255)
    da = rng.hash_u32(seed, step, pid, base_ch + 6) & ti.u32(255)
    selector = rng.hash_u32(seed, step, pid, base_ch + 7) & ti.u32(255)
    pred = rng.hash_u32(seed, step, pid, base_ch + 8) % ti.u32(PREDICATE_COUNT)
    hi = sa | (da << 8) | (selector << 16) | (pred << 24)
    return lo, hi


@ti.func
def _effective_mutation_threshold(base_threshold: ti.i64, fidelity: ti.i32) -> ti.i64:
    """Paid replication fidelity halves a nonzero u32-lattice hazard per level."""
    t = ti.max(ti.i64(0), base_threshold)
    f = ti.max(0, ti.min(32, fidelity))
    for level in ti.static(range(32)):
        if level < f and t > 1:
            t //= 2
    return t


@ti.func
def _mutation_hit(
    seed: ti.i32, step: ti.i64, pid: ti.i64, ch: ti.i32,
    base_threshold: ti.i64, fidelity: ti.i32,
) -> ti.i32:
    hit = 0
    threshold = _effective_mutation_threshold(base_threshold, fidelity)
    if threshold > 0:
        draw = ti.cast(rng.hash_u32(seed, step, pid, ch), ti.i64)
        if draw < threshold:
            hit = 1
    return hit


@ti.func
def _mutate_word(
    lo: ti.u32, hi: ti.u32, seed: ti.i32, step: ti.i64, pid: ti.i64, index: ti.i32,
    fidelity: ti.i32,
    t_src: ti.i64, t_dst: ti.i64, t_gain: ti.i64, t_bias: ti.i64, t_pred: ti.i64,
):
    ch = 1000 + 17 * index
    if _mutation_hit(seed, step, pid, ch, t_src, fidelity) != 0:
        old = ti.cast(lo & ti.u32(63), ti.i32)
        target = ti.cast(rng.hash_u32(seed, step, pid, ch + 1) % ti.u32(CONNECTED_SOURCE_COUNT - 1), ti.i32)
        if old >= 0 and old < CONNECTED_SOURCE_COUNT and target >= old:
            target += 1
        lo = (lo & ~ti.u32(63)) | ti.u32(target % CONNECTED_SOURCE_COUNT)
    if _mutation_hit(seed, step, pid, ch + 2, t_dst, fidelity) != 0:
        old = ti.cast((lo >> 6) & ti.u32(63), ti.i32)
        target = ti.cast(rng.hash_u32(seed, step, pid, ch + 3) % ti.u32(CONNECTED_DEST_COUNT - 1), ti.i32)
        if old >= 0 and old < CONNECTED_DEST_COUNT and target >= old:
            target += 1
        lo = (lo & ~(ti.u32(63) << 6)) | (ti.u32(target % CONNECTED_DEST_COUNT) << 6)
    if _mutation_hit(seed, step, pid, ch + 4, t_gain, fidelity) != 0:
        code = _signed_bits(lo >> 12, 10)
        direction = 1 if (rng.hash_u32(seed, step, pid, ch + 5) & ti.u32(1)) == 0 else -1
        code = ti.max(-512, ti.min(511, code + direction))
        lo = (lo & ~(ti.u32(1023) << 12)) | (ti.u32(code & 1023) << 12)
    if _mutation_hit(seed, step, pid, ch + 6, t_bias, fidelity) != 0:
        code = _signed_bits(lo >> 22, 10)
        direction = 1 if (rng.hash_u32(seed, step, pid, ch + 7) & ti.u32(1)) == 0 else -1
        code = ti.max(-512, ti.min(511, code + direction))
        lo = (lo & ~(ti.u32(1023) << 22)) | (ti.u32(code & 1023) << 22)
    if _mutation_hit(seed, step, pid, ch + 8, t_pred, fidelity) != 0:
        old = ti.cast((hi >> 24) & ti.u32(3), ti.i32)
        target = ti.cast(rng.hash_u32(seed, step, pid, ch + 9) % ti.u32(PREDICATE_COUNT - 1), ti.i32)
        if target >= old:
            target += 1
        hi = (hi & ~(ti.u32(3) << 24)) | (ti.u32(target % PREDICATE_COUNT) << 24)
    return lo, hi


@ti.func
def _copy_source_index(t: ti.i32, base_len: ti.i32, kind: ti.i32, pos: ti.i32, dup_src: ti.i32) -> ti.i32:
    src = t
    if kind == 1:
        if t >= pos:
            src = t + 1
    elif kind == 2:
        if t > pos:
            src = t - 1
    elif kind == 3:
        if t == pos:
            src = dup_src
        elif t > pos:
            src = t - 1
    return ti.max(0, ti.min(base_len - 1, src))


@ti.kernel
def detect_work_register_capacity(
    phase: ti.template(), order_micro: ti.template(), capacity_blocked: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), R: ti.i32,
    material_scale: ti.i32, working_slots_per_order_mass: ti.f32,
):
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] == 1:
            O_mass = ti.cast(ti.max(0, order_micro[p]), ti.f32) / ti.cast(material_scale, ti.f32)
            required = ti.max(0, ti.cast(ti.floor(
                ti.max(0.0, working_slots_per_order_mass) * O_mass
            ), ti.i32))
            if required > R:
                capacity_blocked[0] = 1


@ti.kernel
def enforce_order_hardware_substrate(
    phase: ti.template(), order_micro: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(),
    pc: ti.template(), work_register: ti.template(), long_memory: ti.template(),
    repro_progress: ti.template(), repro_target_len: ti.template(), repro_base_len: ti.template(),
    repro_start_step: ti.template(), repro_fidelity: ti.template(),
    repro_kind: ti.template(), repro_pos: ti.template(),
    repro_dup_src: ti.template(), repro_child_fraction: ti.template(), repro_ox: ti.template(), repro_oy: ti.template(),
    buffer_lo: ti.template(), buffer_hi: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
    LMAX: ti.i32, R: ti.i32, material_scale: ti.i32, hereditary_density: ti.i32,
    working_slots_per_order_mass: ti.f32, long_slots_per_order_mass: ti.f32,
):
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] != 1:
            continue
        O_mass = ti.cast(ti.max(0, order_micro[p]), ti.f32) / ti.cast(material_scale, ti.f32)
        r_access = ti.max(0, ti.cast(ti.floor(
            ti.max(0.0, working_slots_per_order_mass) * O_mass
        ), ti.i32))
        m_access = ti.min(LMAX, ti.max(0, ti.cast(ti.floor(
            ti.max(0.0, long_slots_per_order_mass) * O_mass
        ), ti.i32)))
        for r in range(R):
            if r >= r_access:
                work_register[p, r] = 0.0
        for g in range(LMAX):
            if g >= m_access:
                long_memory[p, g] = 0.0

        cap64 = _hereditary_capacity_slots(order_micro[p], hereditary_density, material_scale)
        cap = ti.min(LMAX, ti.cast(cap64, ti.i32))
        old_len = ti.max(0, ti.min(LMAX, genome_len[p]))
        old_progress = ti.max(0, ti.min(LMAX, repro_progress[p]))

        if old_len > cap:
            for g in range(cap, old_len):
                genome_lo[p, g] = ti.u32(0)
                genome_hi[p, g] = ti.u32(0)
                long_memory[p, g] = 0.0
            genome_len[p] = cap
            if cap <= 0 or pc[p] >= cap:
                pc[p] = 0
            # The source genotype itself changed; the frozen copy plan is no longer the same
            # heredity event and must be discarded, not silently retargeted.
            for g in range(old_progress):
                buffer_lo[p, g] = ti.u32(0)
                buffer_hi[p, g] = ti.u32(0)
            repro_progress[p] = 0
            repro_target_len[p] = 0
            repro_base_len[p] = 0
            repro_start_step[p] = 0
            repro_fidelity[p] = 0
            repro_kind[p] = 0
            repro_pos[p] = 0
            repro_dup_src[p] = 0
            repro_child_fraction[p] = 0.0
            repro_ox[p] = 0.0
            repro_oy[p] = 0.0
        else:
            available_buffer = ti.max(0, cap - old_len)
            if old_progress > available_buffer:
                for g in range(available_buffer, old_progress):
                    buffer_lo[p, g] = ti.u32(0)
                    buffer_hi[p, g] = ti.u32(0)
                repro_progress[p] = available_buffer


@ti.kernel
def progress_reproduction_copy(
    phase: ti.template(), pid: ti.template(), work_energy: ti.template(), order_micro: ti.template(), local_heat: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(),
    request_reproduce: ti.template(), request_child_fraction: ti.template(), request_ox: ti.template(), request_oy: ti.template(),
    repro_progress: ti.template(), repro_target_len: ti.template(), repro_base_len: ti.template(),
    repro_start_step: ti.template(), repro_fidelity: ti.template(),
    repro_kind: ti.template(), repro_pos: ti.template(), repro_dup_src: ti.template(),
    repro_child_fraction: ti.template(), repro_ox: ti.template(), repro_oy: ti.template(),
    buffer_lo: ti.template(), buffer_hi: ti.template(), genome_capacity_blocked: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), LMAX: ti.i32,
    material_scale: ti.i32, hereditary_density: ti.i32, seed: ti.i32, step: ti.i64,
    bandwidth: ti.i32, copy_cost: ti.f32, fidelity_cost: ti.f32, radius: ti.f32,
    t_src: ti.i64, t_dst: ti.i64, t_gain: ti.i64, t_bias: ti.i64, t_pred: ti.i64,
    t_insert: ti.i64, t_delete: ti.i64, t_duplicate: ti.i64,
):
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] != 1:
            continue
        if repro_target_len[p] <= 0 and request_reproduce[p] > 0.0 and genome_len[p] > 0:
            base = ti.max(1, ti.min(LMAX, genome_len[p]))
            fidelity = 0
            if request_reproduce[p] >= 32.0:
                fidelity = 32
            elif request_reproduce[p] > 0.0:
                fidelity = ti.cast(ti.floor(request_reproduce[p]), ti.i32)
            kind = 0; pos = 0; dsrc = 0; target = base
            insert_threshold = _effective_mutation_threshold(t_insert, fidelity)
            delete_threshold = _effective_mutation_threshold(t_delete, fidelity)
            duplicate_threshold = _effective_mutation_threshold(t_duplicate, fidelity)
            r = ti.cast(rng.hash_u32(seed, step, pid[p], 701), ti.i64)
            if r < insert_threshold:
                kind = 2
                pos = ti.cast(rng.hash_u32(seed, step, pid[p], 702) % ti.u32(base + 1), ti.i32)
                target = base + 1
            elif r < insert_threshold + delete_threshold:
                if base > 1:
                    kind = 1
                    pos = ti.cast(rng.hash_u32(seed, step, pid[p], 703) % ti.u32(base), ti.i32)
                    target = base - 1
            elif r < insert_threshold + delete_threshold + duplicate_threshold:
                kind = 3
                dsrc = ti.cast(rng.hash_u32(seed, step, pid[p], 704) % ti.u32(base), ti.i32)
                pos = ti.min(base, dsrc + 1)
                target = base + 1
            repro_progress[p] = 0
            repro_target_len[p] = target
            repro_base_len[p] = base
            repro_start_step[p] = step
            repro_fidelity[p] = fidelity
            repro_kind[p] = kind
            repro_pos[p] = pos
            repro_dup_src[p] = dsrc
            repro_child_fraction[p] = ti.max(0.0, ti.min(1.0, 0.5 + 0.5 * ti.tanh(request_child_fraction[p])))
            ox = ti.tanh(request_ox[p]) * radius
            oy = ti.tanh(request_oy[p]) * radius
            olen = ti.sqrt(ox * ox + oy * oy)
            if olen > radius and olen > 1e-12:
                s = radius / olen
                ox *= s; oy *= s
            repro_ox[p] = ox; repro_oy[p] = oy

        target = repro_target_len[p]
        if target > 0 and repro_progress[p] < target:
            can = 1
            for bb in range(bandwidth):
                if can == 0 or repro_progress[p] >= target:
                    continue
                occupied_slots = ti.cast(genome_len[p] + repro_progress[p], ti.i64)
                cap64 = _hereditary_capacity_slots(order_micro[p], hereditary_density, material_scale)
                if occupied_slots >= cap64:
                    can = 0
                    continue
                if repro_progress[p] >= LMAX:
                    genome_capacity_blocked[0] = 1
                    can = 0
                    continue
                fidelity = ti.max(0, ti.min(32, repro_fidelity[p]))
                cost = (
                    ti.max(0.0, copy_cost)
                    + ti.cast(fidelity, ti.f32) * ti.max(0.0, fidelity_cost)
                )
                if work_energy[p] + 1e-12 < cost:
                    can = 0
                    continue
                t = repro_progress[p]
                lo = ti.u32(0); hi = ti.u32(0)
                if repro_kind[p] == 2 and t == repro_pos[p]:
                    lo, hi = _random_instruction(seed, repro_start_step[p], pid[p], 5000 + 13 * t)
                else:
                    src = _copy_source_index(t, repro_base_len[p], repro_kind[p], repro_pos[p], repro_dup_src[p])
                    lo = genome_lo[p, src]; hi = genome_hi[p, src]
                lo, hi = _mutate_word(
                    lo, hi, seed, repro_start_step[p], pid[p], t,
                    fidelity, t_src, t_dst, t_gain, t_bias, t_pred,
                )
                buffer_lo[p, t] = lo; buffer_hi[p, t] = hi
                work_energy[p] -= cost
                local_heat[p] += cost
                repro_progress[p] += 1


@ti.kernel
def divide_ready_reproductions_serial(
    phase: ti.template(), pid: ti.template(), birth_step: ti.template(), pos_x: ti.template(), pos_y: ti.template(),
    vel_x: ti.template(), vel_y: ti.template(), work_energy: ti.template(), material: ti.template(),
    order_micro: ti.template(), order_decay_credit: ti.template(), decompose_credit: ti.template(), local_heat: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(), pc: ti.template(), cycle_fraction: ti.template(),
    work_register: ti.template(), long_memory: ti.template(), executed: ti.template(),
    request_move_x: ti.template(), request_move_y: ti.template(), request_transport: ti.template(), request_conversion: ti.template(),
    request_signal: ti.template(), request_junction_signal: ti.template(), request_junction_affinity: ti.template(),
    junction_surface_signal: ti.template(), junction_input: ti.template(), junction_strength_sum: ti.template(),
    request_repair: ti.template(), request_reproduce: ti.template(), request_ox: ti.template(),
    request_oy: ti.template(), request_child_fraction: ti.template(),
    transport_req: ti.template(), transport_actual: ti.template(), conversion_req: ti.template(), conversion_actual: ti.template(),
    repro_progress: ti.template(), repro_target_len: ti.template(), repro_base_len: ti.template(),
    repro_start_step: ti.template(), repro_fidelity: ti.template(),
    repro_kind: ti.template(), repro_pos: ti.template(), repro_dup_src: ti.template(), repro_child_fraction: ti.template(),
    repro_ox: ti.template(), repro_oy: ti.template(), buffer_lo: ti.template(), buffer_hi: ti.template(),
    free_slots: ti.template(), free_count: ti.template(), pid_counter_lo: ti.template(), pid_counter_hi: ti.template(),
    capacity_blocked: ti.template(), pid_domain_exhausted: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
    N: ti.i32, LMAX: ti.i32, R: ti.i32, C: ti.i32, G: ti.i32,
    material_scale: ti.i32, hereditary_density: ti.i32, step: ti.i64,
):
    available = free_count[0]
    used = 0
    gf = ti.cast(G, ti.f32)
    ti.loop_config(serialize=True)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        target = repro_target_len[p]
        if phase[p] != 1 or target <= 0 or repro_progress[p] < target:
            continue
        total = _body_total(material, p)
        frac = ti.max(0.0, ti.min(1.0, repro_child_fraction[p]))
        child_micro = ti.cast(ti.floor(frac * ti.cast(total, ti.f32) + 1e-6), ti.i32)
        if child_micro <= 0 or total <= 0:
            repro_progress[p] = 0; repro_target_len[p] = 0; repro_base_len[p] = 0
            repro_start_step[p] = 0; repro_fidelity[p] = 0
            repro_kind[p] = 0; repro_pos[p] = 0; repro_dup_src[p] = 0
            repro_child_fraction[p] = 0.0; repro_ox[p] = 0.0; repro_oy[p] = 0.0
            for g in range(LMAX):
                buffer_lo[p, g] = ti.u32(0); buffer_hi[p, g] = ti.u32(0)
            continue
        old_order = order_micro[p]
        child_order = ti.cast(
            (ti.cast(old_order, ti.i64) * ti.cast(child_micro, ti.i64)) // ti.cast(total, ti.i64), ti.i32
        )
        parent_order_after = old_order - child_order
        parent_cap = _hereditary_capacity_slots(parent_order_after, hereditary_density, material_scale)
        child_cap = _hereditary_capacity_slots(child_order, hereditary_density, material_scale)
        # Physical information substrate is checked before engineering slot allocation.  A
        # physically impossible split is not allowed to masquerade as a storage-capacity hit.
        if ti.cast(genome_len[p], ti.i64) > parent_cap or ti.cast(target, ti.i64) > child_cap:
            continue
        if used >= available:
            capacity_blocked[0] = 1
            continue

        counter_lo = pid_counter_lo[0]; counter_hi = pid_counter_hi[0]
        # pid is a non-negative signed-i64 scientific coordinate.  2^63 is represented only
        # in the split u32 next-PID counter as the terminal "no identity remains" sentinel.
        if counter_hi >= ti.u32(0x80000000):
            pid_domain_exhausted[0] = 1
            continue
        child = free_slots[used]
        used += 1
        base64 = ti.i64(1) << 32
        child_pid = ti.cast(counter_hi, ti.i64) * base64 + ti.cast(counter_lo, ti.i64)
        if counter_lo == ti.u32(0xFFFFFFFF):
            pid_counter_lo[0] = ti.u32(0)
            if counter_hi == ti.u32(0x7FFFFFFF):
                pid_counter_hi[0] = ti.u32(0x80000000)
            else:
                pid_counter_hi[0] = counter_hi + ti.u32(1)
        else:
            pid_counter_lo[0] = counter_lo + ti.u32(1)

        share = _split_proportional(
            child_micro, material[p, 0], material[p, 1], material[p, 2], material[p, 3],
            ti.cast(((pid[p] % ti.i64(4)) + (step % ti.i64(4))) % ti.i64(4), ti.i32),
        )
        for k in ti.static(range(4)):
            material[p, k] -= share[k]
            material[child, k] = share[k]

        old_unordered = total - old_order
        child_unordered = child_micro - child_order
        old_order_credit = order_decay_credit[p]
        old_decompose_credit = decompose_credit[p]
        order_micro[p] -= child_order
        order_micro[child] = child_order
        child_order_credit = 0.0
        if old_order > 0:
            child_order_credit = old_order_credit * ti.cast(child_order, ti.f32) / ti.cast(old_order, ti.f32)
        order_decay_credit[p] = old_order_credit - child_order_credit
        order_decay_credit[child] = child_order_credit
        child_decompose_credit = 0.0
        if old_unordered > 0:
            child_decompose_credit = old_decompose_credit * ti.cast(child_unordered, ti.f32) / ti.cast(old_unordered, ti.f32)
        decompose_credit[p] = old_decompose_credit - child_decompose_credit
        decompose_credit[child] = child_decompose_credit
        ratio = ti.cast(child_micro, ti.f32) / ti.cast(total, ti.f32)
        child_work = work_energy[p] * ratio
        work_energy[p] -= child_work
        work_energy[child] = child_work

        phase[child] = 1
        pid[child] = child_pid
        birth_step[child] = step + ti.i64(1)
        pos_x[child] = _wrap(pos_x[p] + repro_ox[p], gf)
        pos_y[child] = _wrap(pos_y[p] + repro_oy[p], gf)
        vel_x[child] = 0.0; vel_y[child] = 0.0
        local_heat[child] = 0.0
        genome_len[child] = target; pc[child] = 0; cycle_fraction[child] = 0.0; executed[child] = 0
        for g in range(LMAX):
            if g < target:
                genome_lo[child, g] = buffer_lo[p, g]; genome_hi[child, g] = buffer_hi[p, g]
            else:
                genome_lo[child, g] = ti.u32(0); genome_hi[child, g] = ti.u32(0)
            long_memory[child, g] = 0.0
            buffer_lo[child, g] = ti.u32(0); buffer_hi[child, g] = ti.u32(0)
            buffer_lo[p, g] = ti.u32(0); buffer_hi[p, g] = ti.u32(0)
        for r in range(R):
            work_register[child, r] = 0.0
        request_move_x[child] = 0.0; request_move_y[child] = 0.0
        request_junction_affinity[child] = 0.0
        junction_strength_sum[child] = 0.0
        request_repair[child] = 0.0; request_reproduce[child] = 0.0
        request_ox[child] = 0.0; request_oy[child] = 0.0; request_child_fraction[child] = 0.0
        for k in ti.static(range(4)):
            request_transport[child, k] = 0.0; transport_req[child, k] = 0; transport_actual[child, k] = 0
        for k in ti.static(range(3)):
            request_conversion[child, k] = 0.0; conversion_req[child, k] = 0; conversion_actual[child, k] = 0
        for c in range(C):
            request_signal[child, c] = 0.0
            request_junction_signal[child, c] = 0.0
            junction_surface_signal[child, c] = 0.0
            junction_input[child, c] = 0.0
        repro_progress[child] = 0; repro_target_len[child] = 0; repro_base_len[child] = 0; repro_start_step[child] = 0
        repro_fidelity[child] = 0
        repro_kind[child] = 0; repro_pos[child] = 0; repro_dup_src[child] = 0; repro_child_fraction[child] = 0.0
        repro_ox[child] = 0.0; repro_oy[child] = 0.0

        repro_progress[p] = 0; repro_target_len[p] = 0; repro_base_len[p] = 0; repro_start_step[p] = 0
        repro_fidelity[p] = 0
        repro_kind[p] = 0; repro_pos[p] = 0; repro_dup_src[p] = 0; repro_child_fraction[p] = 0.0
        repro_ox[p] = 0.0; repro_oy[p] = 0.0
        if _body_total(material, p) <= 0:
            local_heat[p] += ti.max(0.0, work_energy[p])
            phase[p] = 0
            order_micro[p] = 0
            order_decay_credit[p] = 0.0
            decompose_credit[p] = 0.0
            work_energy[p] = 0.0
    free_count[0] = available - used


@ti.kernel
def passive_order_decay_and_decomposition_serial(
    phase: ti.template(), pid: ti.template(), pos_x: ti.template(), pos_y: ti.template(), work_energy: ti.template(),
    material: ti.template(), order_micro: ti.template(), order_credit: ti.template(), decompose_credit: ti.template(),
    free_material: ti.template(), local_heat: ti.template(), active_slots: ti.template(), active_count: ti.template(),
    G: ti.i32, material_scale: ti.i32, step: ti.i64, order_decay_rate: ti.f32, decomposition_rate: ti.f32,
    order_energy: ti.f32, e0: ti.f32, e1: ti.f32, e2: ti.f32, e3: ti.f32,
):
    eps = ti.Vector([e0, e1, e2, e3])
    ti.loop_config(serialize=True)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] != 1:
            continue
        total = _body_total(material, p)
        if total <= 0:
            local_heat[p] += ti.max(0.0, work_energy[p])
            work_energy[p] = 0.0; order_micro[p] = 0
            order_credit[p] = 0.0; decompose_credit[p] = 0.0; phase[p] = 0
            continue
        O = ti.max(0, ti.min(total, order_micro[p]))
        order_micro[p] = O
        raw_o = order_credit[p] + ti.cast(O, ti.f32) * ti.max(0.0, order_decay_rate)
        dO = ti.min(O, ti.cast(ti.floor(raw_o), ti.i32))
        order_credit[p] = raw_o - ti.cast(dO, ti.f32)
        if dO > 0:
            order_micro[p] -= dO
            local_heat[p] += ti.cast(dO, ti.f32) / ti.cast(material_scale, ti.f32) * ti.max(0.0, order_energy)
            if order_micro[p] <= 0:
                order_credit[p] = 0.0

        unordered = ti.max(0, total - order_micro[p])
        raw_d = decompose_credit[p] + ti.cast(unordered, ti.f32) * ti.max(0.0, decomposition_rate)
        dQ = ti.min(unordered, ti.cast(ti.floor(raw_d), ti.i32))
        decompose_credit[p] = raw_d - ti.cast(dQ, ti.f32)
        if dQ > 0:
            rel = _split_proportional(
                dQ, material[p, 0], material[p, 1], material[p, 2], material[p, 3],
                ti.cast(((pid[p] % ti.i64(4)) + (step % ti.i64(4))) % ti.i64(4), ti.i32),
            )
            ix = _cell_x(pos_x[p], G); iy = _cell_x(pos_y[p], G)
            released = 0
            for k in ti.static(range(4)):
                material[p, k] -= rel[k]
                released += rel[k]
                dm = ti.cast(rel[k], ti.f32) / ti.cast(material_scale, ti.f32)
                local_heat[p] += dm * (eps[k] - eps[3])
            free_material[3, iy, ix] += released

        total2 = _body_total(material, p)
        unordered2 = ti.max(0, total2 - order_micro[p])
        if unordered2 <= 0:
            decompose_credit[p] = 0.0
        if total2 <= 0:
            local_heat[p] += ti.max(0.0, work_energy[p])
            work_energy[p] = 0.0
            order_micro[p] = 0
            order_credit[p] = 0.0
            decompose_credit[p] = 0.0
            phase[p] = 0


@ti.kernel
def commit_local_heat_serial(
    pos_x: ti.template(), pos_y: ti.template(), local_heat: ti.template(), thermal: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), G: ti.i32,
):
    ti.loop_config(serialize=True)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        h = ti.max(0.0, local_heat[p])
        if h > 0.0:
            ix = _cell_x(pos_x[p], G); iy = _cell_x(pos_y[p], G)
            thermal[iy, ix] += h
        local_heat[p] = 0.0
