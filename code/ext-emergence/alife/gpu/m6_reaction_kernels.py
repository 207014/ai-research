"""M6 reaction-word-v3 execution.

The genome only produces low-level requests. Conserved material/energy changes are
committed by ecology/contact/junction/construction kernels, never directly by a reaction.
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
    genome_len: ti.template(),
    scratch: ti.template(),
    state_delta: ti.template(),
    state_write_amount: ti.template(),
    force_x: ti.template(),
    force_y: ti.template(),
    material_transport: ti.template(),
    material_convert: ti.template(),
    signal_emit: ti.template(),
    substrate_write: ti.template(),
    surface_signal: ti.template(),
    junction_affinity: ti.template(),
    junction_energy_potential: ti.template(),
    material_potential: ti.template(),
    interface_barrier: ti.template(),
    surface_work: ti.template(),
    build_effort: ti.template(),
    build_offset_x: ti.template(),
    build_offset_y: ti.template(),
    build_matter_allocation: ti.template(),
    template_weight: ti.template(),
    fragment_potential: ti.template(),
    fragment_permeability: ti.template(),
    detrital_energy_uptake: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    LMAX: ti.i32,
    C: ti.i32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        L = ti.max(0, ti.min(LMAX, genome_len[p]))
        state_write_amount[p] = 0.0
        force_x[p] = 0.0
        force_y[p] = 0.0
        substrate_write[p] = 0.0
        surface_signal[p] = 0.0
        junction_affinity[p] = 0.0
        junction_energy_potential[p] = 0.0
        interface_barrier[p] = 0.0
        surface_work[p] = 0.0
        build_effort[p] = 0.0
        build_offset_x[p] = 0.0
        build_offset_y[p] = 0.0
        build_matter_allocation[p] = 0.0
        template_weight[p] = 0.0
        fragment_potential[p] = 0.0
        fragment_permeability[p] = 0.0
        detrital_energy_uptake[p] = 0.0
        for g in range(L):
            scratch[p, g] = 0.0
            state_delta[p, g] = 0.0
        for k in ti.static(range(4)):
            material_transport[p, k] = 0.0
            material_potential[p, k] = 0.0
        for k in ti.static(range(3)):
            material_convert[p, k] = 0.0
        for c in range(C):
            signal_emit[p, c] = 0.0


@ti.kernel
def eval_reactions(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    vel_x: ti.template(),
    vel_y: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    genome_len: ti.template(),
    genome_lo: ti.template(),
    genome_hi: ti.template(),
    scratch: ti.template(),
    state: ti.template(),
    state_delta: ti.template(),
    contact_pressure: ti.template(),
    contact_signal_sum: ti.template(),
    junction_signal_sum: ti.template(),
    last_junction_energy_flow: ti.template(),
    last_material_flow: ti.template(),
    junction_load_sum: ti.template(),
    interface_state: ti.template(),
    free_material: ti.template(),
    material_grad: ti.template(),
    detrital_energy: ti.template(),
    signal: ti.template(),
    signal_grad: ti.template(),
    substrate: ti.template(),
    body_presence: ti.template(),
    body_presence_grad: ti.template(),
    force_x: ti.template(),
    force_y: ti.template(),
    material_transport: ti.template(),
    material_convert: ti.template(),
    signal_emit: ti.template(),
    substrate_write: ti.template(),
    surface_signal: ti.template(),
    junction_affinity: ti.template(),
    junction_energy_potential: ti.template(),
    material_potential: ti.template(),
    interface_barrier: ti.template(),
    surface_work: ti.template(),
    build_effort: ti.template(),
    build_offset_x: ti.template(),
    build_offset_y: ti.template(),
    build_matter_allocation: ti.template(),
    template_weight: ti.template(),
    fragment_potential: ti.template(),
    fragment_permeability: ti.template(),
    detrital_energy_uptake: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    LMAX: ti.i32,
    G: ti.i32,
    C: ti.i32,
    material_scale: ti.i32,
):
    inv_mass = 1.0 / ti.cast(material_scale, ti.f32)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] != 1:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
        total_micro = 0
        for k in ti.static(range(4)):
            total_micro += material[p, k]
        own_mass = ti.cast(total_micro, ti.f32) * inv_mass
        L = ti.max(0, ti.min(LMAX, genome_len[p]))

        for g in range(L):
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
                src = work_energy[p]
            elif src_id == 2:
                src = own_mass
            elif src_id == 3:
                k = selector % 4
                src = ti.cast(material[p, k], ti.f32) * inv_mass
            elif src_id == 4:
                k = selector % 4
                src = ti.cast(free_material[k, iy, ix], ti.f32) * inv_mass
            elif src_id == 5:
                k = selector % 4
                src = material_grad[k, 0, iy, ix]
            elif src_id == 6:
                k = selector % 4
                src = material_grad[k, 1, iy, ix]
            elif src_id == 7:
                src = detrital_energy[iy, ix]
            elif src_id == 8:
                src = vel_x[p]
            elif src_id == 9:
                src = vel_y[p]
            elif src_id == 10:
                src = contact_pressure[p]
            elif src_id == 11:
                src = contact_signal_sum[p]
            elif src_id == 12:
                src = junction_signal_sum[p]
            elif src_id == 13:
                src = last_junction_energy_flow[p]
            elif src_id == 14:
                k = selector % 4
                src = ti.cast(last_material_flow[p, k], ti.f32) * inv_mass
            elif src_id == 15:
                src = junction_load_sum[p]
            elif src_id == 16:
                if C > 0:
                    c = selector % C
                    src = signal[c, iy, ix]
            elif src_id == 17:
                if C > 0:
                    c = selector % C
                    src = signal_grad[c, 0, iy, ix]
            elif src_id == 18:
                if C > 0:
                    c = selector % C
                    src = signal_grad[c, 1, iy, ix]
            elif src_id == 19:
                src = substrate[iy, ix]
            elif src_id == 20:
                q = g + src_addr
                if q >= 0 and q < L:
                    src = state[p, q]
            elif src_id == 21:
                q = g + src_addr
                if q >= 0 and q < L:
                    src = scratch[p, q]
            elif src_id == 22:
                src = interface_state[p]
            elif src_id == 23:
                src = body_presence[iy, ix]
            elif src_id == 24:
                src = body_presence_grad[0, iy, ix]
            elif src_id == 25:
                src = body_presence_grad[1, iy, ix]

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
                material_transport[p, selector % 4] += delta
            elif dst_id == 5:
                material_convert[p, selector % 3] += delta
            elif dst_id == 6:
                if C > 0:
                    signal_emit[p, selector % C] += delta
            elif dst_id == 7:
                substrate_write[p] += delta
            elif dst_id == 8:
                surface_signal[p] += delta
            elif dst_id == 9:
                junction_affinity[p] += delta
            elif dst_id == 10:
                junction_energy_potential[p] += delta
            elif dst_id == 11:
                material_potential[p, selector % 4] += delta
            elif dst_id == 12:
                interface_barrier[p] += delta
            elif dst_id == 13:
                surface_work[p] += delta
            elif dst_id == 14:
                build_effort[p] += delta
            elif dst_id == 15:
                build_offset_x[p] += delta
            elif dst_id == 16:
                build_offset_y[p] += delta
            elif dst_id == 17:
                build_matter_allocation[p] += delta
            elif dst_id == 18:
                template_weight[p] += delta
            elif dst_id == 19:
                fragment_potential[p] += delta
            elif dst_id == 20:
                fragment_permeability[p] += delta
            elif dst_id == 21:
                detrital_energy_uptake[p] += delta


@ti.kernel
def commit_persistent_state_paid(
    phase: ti.template(),
    work_energy: ti.template(),
    genome_len: ti.template(),
    state: ti.template(),
    state_delta: ti.template(),
    state_write_amount: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    LMAX: ti.i32,
    state_cost: ti.f32,
):
    diss = ti.f64(0.0)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] != 1:
            continue
        L = ti.max(0, ti.min(LMAX, genome_len[p]))
        requested_amount = 0.0
        for g in range(L):
            old = state[p, g]
            target = ti.max(-1.0, ti.min(1.0, old + state_delta[p, g]))
            requested_amount += ti.abs(target - old)

        requested_cost = ti.max(0.0, state_cost) * requested_amount
        available = ti.max(0.0, work_energy[p])
        scale = 1.0
        if requested_cost > available and requested_cost > 0.0:
            scale = available / requested_cost

        actual_amount = 0.0
        for g in range(L):
            old = state[p, g]
            target = ti.max(-1.0, ti.min(1.0, old + state_delta[p, g]))
            change = (target - old) * scale
            state[p, g] = old + change
            actual_amount += ti.abs(change)

        paid = requested_cost * scale
        work_energy[p] = available - paid
        state_write_amount[p] = actual_amount
        diss += ti.cast(paid, ti.f64)
    explicit_energy_dissipated[None] += diss


@ti.kernel
def clear_last_material_flow(last_material_flow: ti.template(), active_slots: ti.template(), active_count: ti.template(), N: ti.i32):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        for k in ti.static(range(4)):
            last_material_flow[p, k] = 0
