"""M6 real-mass construction and finite-bandwidth heredity.

Construction is a relation between ordinary material structures, not a life stage. A new
compartment starts only by receiving real conserved material; it is a normal programmable
structure immediately. Copying is progressive and each present prefix can run next step.
"""
import taichi as ti

from . import m6_rng as rng
from .m6_carrier_kernels import retire_zero_material_carrier
from .m6_copy_kernels import _mutate_copied_word, _target_to_base_index, _valid_random_reaction_word
from .m6_geometry import torus_delta as _torus_delta


@ti.kernel
def rebuild_step_slot_index(
    phase: ti.template(),
    active_slots: ti.template(),
    active_count: ti.template(),
    free_list: ti.template(),
    free_count: ti.template(),
    N: ti.i32,
):
    """Freeze E11 storage ownership and canonical active order at the step boundary."""
    nactive = 0
    nfree = 0
    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] == 0:
            free_list[nfree] = p
            nfree += 1
        else:
            active_slots[nactive] = p
            nactive += 1
    active_count[0] = nactive
    free_count[0] = nfree


@ti.func
def _template_weight_for(
    builder: ti.i32,
    q: ti.i32,
    edge_strength: ti.f32,
    phase: ti.template(),
    genome_len: ti.template(),
    template_weight: ti.template(),
) -> ti.f32:
    w = 0.0
    if q >= 0 and (phase[q] == 1) and genome_len[q] > 0:
        w = ti.max(0.0, template_weight[q])
        if q != builder:
            w *= ti.max(0.0, edge_strength)
    return w


@ti.func
def _select_template(
    builder: ti.i32,
    random01: ti.f32,
    phase: ti.template(),
    genome_len: ti.template(),
    template_weight: ti.template(),
    junction_strength: ti.template(),
    junction_degree: ti.template(),
    junction_offset: ti.template(),
    junction_adj_edge: ti.template(),
    junction_adj_other: ti.template(),
) -> ti.i32:
    total = _template_weight_for(builder, builder, 1.0, phase, genome_len, template_weight)
    for kk in range(junction_offset[builder], junction_offset[builder] + junction_degree[builder]):
        e = junction_adj_edge[kk]
        q = junction_adj_other[kk]
        if e >= 0:
            total += _template_weight_for(builder, q, junction_strength[e], phase, genome_len, template_weight)

    selected = -1
    if total <= 0.0:
        if (phase[builder] == 1) and genome_len[builder] > 0:
            selected = builder
    else:
        target = random01 * total
        acc = _template_weight_for(builder, builder, 1.0, phase, genome_len, template_weight)
        if target < acc:
            selected = builder
        else:
            for kk in range(junction_offset[builder], junction_offset[builder] + junction_degree[builder]):
                if selected >= 0:
                    continue
                e = junction_adj_edge[kk]
                q = junction_adj_other[kk]
                if e >= 0:
                    acc += _template_weight_for(builder, q, junction_strength[e], phase, genome_len, template_weight)
                    if target < acc:
                        selected = q
    return selected


@ti.func
def _clear_slot_genome(
    p: ti.i32,
    genome_len: ti.template(),
    genome_lo: ti.template(),
    genome_hi: ti.template(),
    state: ti.template(),
    scratch: ti.template(),
    LMAX: ti.i32,
):
    genome_len[p] = 0
    for g in range(LMAX):
        genome_lo[p, g] = ti.u32(0)
        genome_hi[p, g] = ti.u32(0)
        state[p, g] = 0.0
        scratch[p, g] = 0.0


@ti.func
def _split_mass_proportionally(
    requested: ti.i32,
    q0: ti.i32,
    q1: ti.i32,
    q2: ti.i32,
    q3: ti.i32,
    rotating_start: ti.i32,
):
    q = ti.Vector([q0, q1, q2, q3])
    out = ti.Vector([0, 0, 0, 0])
    total = q0 + q1 + q2 + q3
    amount = ti.min(ti.max(0, requested), total)
    assigned = 0
    if amount > 0 and total > 0:
        for k in ti.static(range(4)):
            out[k] = ti.cast(
                (ti.cast(amount, ti.i64) * ti.cast(q[k], ti.i64)) // ti.cast(total, ti.i64), ti.i32
            )
            assigned += out[k]
        rem = amount - assigned
        # Proportional floors leave <4 remainder microquanta. Rotate the first recipient so
        # repeated budding does not always give state-0 the integer remainder.
        for j in ti.static(range(4)):
            k = (rotating_start + j) % 4
            if rem > 0 and out[k] < q[k]:
                out[k] += 1
                rem -= 1
    return out


@ti.func
def _construction_relation_valid(
    child: ti.i32,
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    pid: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    N: ti.i32,
    G: ti.f32,
    construction_radius: ti.f32,
) -> ti.i32:
    valid = 1
    builder = builder_slot[child]
    if phase[child] != 1:
        valid = 0
    elif builder < 0 or builder >= N:
        valid = 0
    elif phase[builder] != 1 or pid[builder] != builder_pid[child]:
        valid = 0
    else:
        dx = _torus_delta(pos_x[builder], pos_x[child], G)
        dy = _torus_delta(pos_y[builder], pos_y[child], G)
        radius = ti.max(0.0, construction_radius)
        if dx * dx + dy * dy > radius * radius:
            valid = 0
    return valid


@ti.func
def _construction_copy_word(
    builder: ti.i32,
    child_pid: ti.i64,
    target_index: ti.i32,
    base_len: ti.i32,
    struct_kind: ti.i32,
    struct_pos: ti.i32,
    dup_src: ti.i32,
    dup_len: ti.i32,
    phase: ti.template(),
    genome_len: ti.template(),
    genome_lo: ti.template(),
    genome_hi: ti.template(),
    template_weight: ti.template(),
    junction_strength: ti.template(),
    junction_degree: ti.template(),
    junction_offset: ti.template(),
    junction_adj_edge: ti.template(),
    junction_adj_other: ti.template(),
    LMAX: ti.i32,
    seed: ti.i32,
    step: ti.i64,
    point_error_rate: ti.f32,
    channel_remap_rate: ti.f32,
):
    """Return exactly one construction-copy word under the frozen heredity law.

    Both the initial E9 preload and later relation progress call this helper so template
    selection, structural mutation mapping and copy mutation cannot diverge by code path.
    """
    lo = ti.u32(0)
    hi = ti.u32(0)
    valid = 1
    if struct_kind == 2 and target_index == struct_pos:
        lo, hi = _valid_random_reaction_word(
            seed, step, child_pid, 7000 + 19 * target_index
        )
    else:
        donor = _select_template(
            builder,
            rng._hash01(seed, step, child_pid, 7100 + target_index),
            phase, genome_len, template_weight,
            junction_strength, junction_degree, junction_offset, junction_adj_edge, junction_adj_other,
        )
        if donor < 0 or genome_len[donor] <= 0:
            valid = 0
        else:
            base_idx = _target_to_base_index(
                target_index, base_len, struct_kind, struct_pos, dup_src, dup_len
            )
            donor_len = ti.max(1, ti.min(LMAX, genome_len[donor]))
            src_idx = base_idx % donor_len
            lo = genome_lo[donor, src_idx]
            hi = genome_hi[donor, src_idx]
            lo, hi = _mutate_copied_word(
                lo, hi, seed, step, child_pid, target_index, 7200,
                point_error_rate, channel_remap_rate,
            )
    return lo, hi, valid


@ti.kernel
def start_constructions_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    vel_x: ti.template(),
    vel_y: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    last_material_flow: ti.template(),
    surface_signal: ti.template(),
    last_junction_energy_flow: ti.template(),
    pid: ti.template(),
    birth_step: ti.template(),
    interface_state: ti.template(),
    fragment_source_slot: ti.template(),
    fragment_source_pid: ti.template(),
    fragment_progress: ti.template(),
    fragment_target_len: ti.template(),
    fragment_copy_credit: ti.template(),
    fragment_source_start: ti.template(),
    fragment_receiver_pos: ti.template(),
    fragment_mode: ti.template(),
    fragment_interface_kind: ti.template(),
    fragment_interface_slot: ti.template(),
    fragment_buffer_lo: ti.template(),
    fragment_buffer_hi: ti.template(),
    genome_len: ti.template(),
    genome_lo: ti.template(),
    genome_hi: ti.template(),
    state: ti.template(),
    scratch: ti.template(),
    build_effort: ti.template(),
    build_offset_x: ti.template(),
    build_offset_y: ti.template(),
    template_weight: ti.template(),
    junction_strength: ti.template(),
    junction_degree: ti.template(),
    junction_offset: ti.template(),
    junction_adj_edge: ti.template(),
    junction_adj_other: ti.template(),
    free_units: ti.template(),
    free_count: ti.template(),
    pid_counter_lo: ti.template(),
    pid_counter_hi: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    copy_progress: ti.template(),
    copy_target_len: ti.template(),
    copy_base_len: ti.template(),
    copy_struct_kind: ti.template(),
    copy_struct_pos: ti.template(),
    copy_dup_src: ti.template(),
    copy_dup_len: ti.template(),
    unit_capacity_blocked: ti.template(),
    genome_capacity_blocked: ti.template(),
    detrital_energy: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    LMAX: ti.i32,
    G: ti.i32,
    seed: ti.i32,
    step: ti.i64,
    construction_radius: ti.f32,
    seed_cap_micro: ti.i32,
    material_scale: ti.i32,
    transport_work_cost_per_mass: ti.f32,
    barrier_base: ti.f32,
    p_insert: ti.f32,
    p_delete: ti.f32,
    p_duplicate: ti.f32,
    copy_bandwidth: ti.i32,
    copy_cost: ti.f32,
    point_error_rate: ti.f32,
    channel_remap_rate: ti.f32,
    leaked_work_recovery_efficiency: ti.f32,
):
    available = free_count[0]
    used = 0
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] != 1 or build_effort[p] <= 0.0:
            continue
        effort = ti.max(0.0, ti.min(1.0, build_effort[p]))
        requested_seed = ti.cast(
            ti.floor(effort * ti.cast(ti.max(0, seed_cap_micro), ti.f32) + 1.0e-6), ti.i32
        )
        if requested_seed <= 0:
            continue

        total = 0
        for k in ti.static(range(4)):
            total += material[p, k]
        seed_micro = ti.min(requested_seed, total)
        if seed_micro <= 0:
            continue
        unit_cost = ti.max(0.0, transport_work_cost_per_mass)
        if unit_cost > 0.0:
            max_by_energy = ti.cast(
                ti.floor(
                    ti.max(0.0, work_energy[p]) * ti.cast(material_scale, ti.f32) / unit_cost
                ), ti.i32,
            )
            seed_micro = ti.min(seed_micro, max_by_energy)
        if seed_micro <= 0:
            continue
        seed_cost = ti.cast(seed_micro, ti.f32) / ti.cast(material_scale, ti.f32) * unit_cost
        if used >= available:
            unit_capacity_blocked[0] += 1
            continue

        donor0 = _select_template(
            p,
            rng._hash01(seed, step, pid[p], 6101),
            phase, genome_len, template_weight,
            junction_strength, junction_degree, junction_offset, junction_adj_edge, junction_adj_other,
        )
        if donor0 < 0:
            continue

        slot = free_units[used]
        used += 1
        counter_lo = pid_counter_lo[0]
        counter_hi = pid_counter_hi[0]
        base64 = ti.i64(1) << 32
        child_pid = ti.cast(counter_hi, ti.i64) * base64 + ti.cast(counter_lo, ti.i64)
        if counter_lo == ti.u32(0xFFFFFFFF):
            pid_counter_lo[0] = ti.u32(0)
            pid_counter_hi[0] = counter_hi + ti.u32(1)
        else:
            pid_counter_lo[0] = counter_lo + ti.u32(1)

        # Real seed matter is cut out of the builder immediately and conserved state by state.
        seed_q = _split_mass_proportionally(
            seed_micro,
            material[p, 0], material[p, 1], material[p, 2], material[p, 3],
            ti.cast((pid[p] + step) % ti.i64(4), ti.i32),
        )
        for k in ti.static(range(4)):
            material[p, k] -= seed_q[k]
            material[slot, k] = seed_q[k]
            last_material_flow[p, k] -= seed_q[k]
            # New carrier history starts with this real seed transfer; no memory-slot residue.
            last_material_flow[slot, k] = seed_q[k]
        work_energy[p] -= seed_cost
        diss += ti.cast(seed_cost, ti.f64)

        ox = build_offset_x[p]
        oy = build_offset_y[p]
        olen = ti.sqrt(ox * ox + oy * oy)
        if olen > construction_radius and olen > 1.0e-8:
            scale = construction_radius / olen
            ox *= scale
            oy *= scale
        tx = pos_x[p] + ox
        ty = pos_y[p] + oy
        tx -= ti.floor(tx / ti.cast(G, ti.f32)) * ti.cast(G, ti.f32)
        ty -= ti.floor(ty / ti.cast(G, ti.f32)) * ti.cast(G, ti.f32)

        base_len = ti.max(1, ti.min(LMAX, genome_len[donor0]))
        kind = 0
        spos = 0
        dsrc = 0
        dlen = 0
        u = rng._hash01(seed, step, child_pid, 6102)
        if u < p_insert:
            if base_len < LMAX:
                kind = 2
                spos = ti.cast(
                    rng._hash_u32_full(seed, step, child_pid, 6103) % ti.u32(base_len + 1), ti.i32
                )
            else:
                genome_capacity_blocked[0] += 1
        elif u < p_insert + p_delete:
            if base_len > 1:
                kind = 1
                spos = ti.cast(
                    rng._hash_u32_full(seed, step, child_pid, 6104) % ti.u32(base_len), ti.i32
                )
        elif u < p_insert + p_delete + p_duplicate:
            if base_len < LMAX:
                max_dup = ti.min(4, ti.min(base_len, LMAX - base_len))
                if max_dup > 0:
                    kind = 3
                    dlen = 1 + ti.cast(
                        rng._hash_u32_full(seed, step, child_pid, 6105) % ti.u32(max_dup), ti.i32
                    )
                    dsrc = ti.cast(
                        rng._hash_u32_full(seed, step, child_pid, 6106) % ti.u32(base_len - dlen + 1), ti.i32
                    )
                    spos = dsrc + dlen
            else:
                genome_capacity_blocked[0] += 1

        target_len = base_len
        if kind == 1:
            target_len = base_len - 1
        elif kind == 2:
            target_len = base_len + 1
        elif kind == 3:
            target_len = base_len + dlen

        # A real material body exists immediately. Its still-open construction/copy relation
        # lives only in builder_* / copy_* fields, never in a lifecycle phase.
        phase[slot] = 1
        pos_x[slot] = tx
        pos_y[slot] = ty
        vel_x[slot] = 0.0
        vel_y[slot] = 0.0
        work_energy[slot] = 0.0
        pid[slot] = child_pid
        birth_step[slot] = step + ti.i64(1)
        interface_state[slot] = ti.max(0.0, barrier_base)
        surface_signal[slot] = 0.0
        last_junction_energy_flow[slot] = 0.0
        fragment_source_slot[slot] = -1
        fragment_source_pid[slot] = 0
        fragment_progress[slot] = 0
        fragment_target_len[slot] = 0
        fragment_copy_credit[slot] = 0.0
        fragment_source_start[slot] = 0
        fragment_receiver_pos[slot] = 0
        fragment_mode[slot] = 0
        fragment_interface_kind[slot] = 0
        fragment_interface_slot[slot] = -1
        for z in ti.static(range(4)):
            fragment_buffer_lo[slot, z] = ti.u32(0)
            fragment_buffer_hi[slot, z] = ti.u32(0)
        _clear_slot_genome(slot, genome_len, genome_lo, genome_hi, state, scratch, LMAX)
        builder_slot[slot] = p
        builder_pid[slot] = pid[p]
        copy_progress[slot] = 0
        copy_target_len[slot] = target_len
        copy_base_len[slot] = base_len
        copy_struct_kind[slot] = kind
        copy_struct_pos[slot] = spos
        copy_dup_src[slot] = dsrc
        copy_dup_len[slot] = dlen

        # E9: construction occurs after this step's reaction/maintenance interval.  The new
        # material structure may therefore receive at most one normal copy-bandwidth burst now.
        # These instructions are real state immediately, but cannot execute until next step
        # because reaction evaluation for the current step has already finished.
        copied = 0
        can_continue = 1
        for bb in range(copy_bandwidth):
            t = bb
            if can_continue == 0 or t >= target_len:
                continue
            actual_copy_cost = ti.max(0.0, copy_cost)
            if work_energy[p] < actual_copy_cost:
                can_continue = 0
                continue
            lo, hi, valid = _construction_copy_word(
                p, child_pid, t, base_len, kind, spos, dsrc, dlen,
                phase, genome_len, genome_lo, genome_hi, template_weight,
                junction_strength, junction_degree, junction_offset, junction_adj_edge, junction_adj_other,
                LMAX, seed, step, point_error_rate, channel_remap_rate,
            )
            if valid == 0:
                can_continue = 0
                continue
            genome_lo[slot, t] = lo
            genome_hi[slot, t] = hi
            work_energy[p] -= actual_copy_cost
            diss += ti.cast(actual_copy_cost, ti.f64)
            copied += 1
        copy_progress[slot] = ti.min(target_len, copied)
        genome_len[slot] = copy_progress[slot]
        if target_len > 0 and copy_progress[slot] >= target_len:
            builder_slot[slot] = -1
            builder_pid[slot] = 0

        # E10 atomic construction event: a builder that donates its final microquantum remains
        # a hereditary source through this finite preload only. Retire it before any later
        # builder iteration can observe it as a material carrier.
        remaining = 0
        for k in ti.static(range(4)):
            remaining += material[p, k]
        if remaining <= 0:
            diss += retire_zero_material_carrier(
                p, phase, pos_x, pos_y, work_energy, detrital_energy,
                G, leaked_work_recovery_efficiency,
            )
            if builder_slot[slot] == p and builder_pid[slot] == pid[p]:
                builder_slot[slot] = -1
                builder_pid[slot] = 0
    free_count[0] = available - used
    explicit_energy_dissipated[None] += diss


@ti.kernel
def prepare_build_material_requests(
    phase: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    pid: ti.template(),
    material: ti.template(),
    build_matter_allocation: ti.template(),
    request: ti.template(),
    total_demand: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    material_scale: ti.i32,
    cap_mass: ti.f32,
    step: ti.i64,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        total_demand[p] = 0
        for k in ti.static(range(4)):
            request[p, k] = 0
    cap_micro = ti.max(0, ti.cast(ti.floor(cap_mass * ti.cast(material_scale, ti.f32) + 1.0e-6), ti.i32))
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        child = active_slots[active_i]
        builder = builder_slot[child]
        if phase[child] != 1 or builder < 0 or builder >= N or phase[builder] != 1 or pid[builder] != builder_pid[child]:
            continue
        effort = ti.max(0.0, ti.min(1.0, build_matter_allocation[builder]))
        wanted = ti.cast(ti.floor(effort * ti.cast(cap_micro, ti.f32) + 1.0e-6), ti.i32)
        total = 0
        for k in ti.static(range(4)):
            total += material[builder, k]
        wanted = ti.min(wanted, total)
        if wanted <= 0 or total <= 0:
            continue
        share = _split_mass_proportionally(
            wanted,
            material[builder, 0], material[builder, 1], material[builder, 2], material[builder, 3],
            ti.cast((pid[child] + step) % ti.i64(4), ti.i32),
        )
        child_total = 0
        for k in ti.static(range(4)):
            request[child, k] = share[k]
            child_total += share[k]
        total_demand[builder] += child_total


@ti.kernel
def energy_scale_build_requests(
    phase: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    pid: ti.template(),
    work_energy: ti.template(),
    request: ti.template(),
    total_demand: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    material_scale: ti.i32,
    transport_work_cost_per_mass: ti.f32,
):
    if transport_work_cost_per_mass > 0.0:
        for active_i in range(active_count[0]):
            child = active_slots[active_i]
            builder = builder_slot[child]
            if phase[child] != 1 or builder < 0 or builder >= N or phase[builder] != 1 or pid[builder] != builder_pid[child]:
                continue
            demand = total_demand[builder]
            if demand <= 0:
                continue
            max_by_energy = ti.cast(
                ti.floor(
                    ti.max(0.0, work_energy[builder]) * ti.cast(material_scale, ti.f32)
                    / transport_work_cost_per_mass
                ), ti.i32,
            )
            if demand > max_by_energy:
                for k in ti.static(range(4)):
                    r = request[child, k]
                    request[child, k] = ti.cast(
                        (ti.cast(r, ti.i64) * ti.cast(max_by_energy, ti.i64)) // ti.cast(demand, ti.i64), ti.i32
                    )


@ti.kernel
def accumulate_build_demand_serial(
    phase: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    pid: ti.template(),
    request: ti.template(),
    donor_demand: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        for k in ti.static(range(4)):
            donor_demand[p, k] = 0
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        child = active_slots[active_i]
        builder = builder_slot[child]
        if phase[child] != 1 or builder < 0 or builder >= N or phase[builder] != 1 or pid[builder] != builder_pid[child]:
            continue
        for k in ti.static(range(4)):
            donor_demand[builder, k] += request[child, k]


@ti.kernel
def scale_build_material_requests(
    phase: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    pid: ti.template(),
    material: ti.template(),
    request: ti.template(),
    actual: ti.template(),
    donor_demand: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
):
    for active_i in range(active_count[0]):
        child = active_slots[active_i]
        for k in ti.static(range(4)):
            actual[child, k] = 0
        builder = builder_slot[child]
        if phase[child] != 1 or builder < 0 or builder >= N or phase[builder] != 1 or pid[builder] != builder_pid[child]:
            continue
        for k in ti.static(range(4)):
            req = request[child, k]
            demand = donor_demand[builder, k]
            available = material[builder, k]
            if demand <= available:
                actual[child, k] = req
            elif demand > 0 and available > 0:
                actual[child, k] = ti.cast(
                    (ti.cast(req, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(demand, ti.i64), ti.i32
                )


@ti.kernel
def commit_build_material_serial(
    phase: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    pid: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    actual: ti.template(),
    last_material_flow: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    material_scale: ti.i32,
    transport_work_cost_per_mass: ti.f32,
):
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        child = active_slots[active_i]
        builder = builder_slot[child]
        if phase[child] != 1 or builder < 0 or builder >= N or phase[builder] != 1 or pid[builder] != builder_pid[child]:
            continue
        moved = 0
        for k in ti.static(range(4)):
            q = ti.min(actual[child, k], material[builder, k])
            if q > 0:
                material[builder, k] -= q
                material[child, k] += q
                last_material_flow[builder, k] -= q
                last_material_flow[child, k] += q
                moved += q
        if moved > 0 and transport_work_cost_per_mass > 0.0:
            cost = ti.cast(moved, ti.f32) / ti.cast(material_scale, ti.f32) * transport_work_cost_per_mass
            work_energy[builder] -= cost
            diss += ti.cast(cost, ti.f64)
    explicit_energy_dissipated[None] += diss


@ti.kernel
def progress_construction_copy_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    work_energy: ti.template(),
    explicit_energy_dissipated: ti.template(),
    pid: ti.template(),
    genome_len: ti.template(),
    genome_lo: ti.template(),
    genome_hi: ti.template(),
    state: ti.template(),
    scratch: ti.template(),
    template_weight: ti.template(),
    junction_strength: ti.template(),
    junction_degree: ti.template(),
    junction_offset: ti.template(),
    junction_adj_edge: ti.template(),
    junction_adj_other: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    copy_progress: ti.template(),
    copy_target_len: ti.template(),
    copy_base_len: ti.template(),
    copy_struct_kind: ti.template(),
    copy_struct_pos: ti.template(),
    copy_dup_src: ti.template(),
    copy_dup_len: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    LMAX: ti.i32,
    G: ti.f32,
    construction_radius: ti.f32,
    bandwidth: ti.i32,
    seed: ti.i32,
    step: ti.i64,
    copy_cost: ti.f32,
    point_error_rate: ti.f32,
    channel_remap_rate: ti.f32,
):
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        child = active_slots[active_i]
        if builder_slot[child] < 0:
            continue
        if _construction_relation_valid(
            child, phase, pos_x, pos_y, pid, builder_slot, builder_pid,
            N, G, construction_radius,
        ) == 0:
            genome_len[child] = ti.max(genome_len[child], copy_progress[child])
            builder_slot[child] = -1
            builder_pid[child] = 0
            continue
        builder = builder_slot[child]
        target_len = ti.max(0, ti.min(LMAX, copy_target_len[child]))
        progress = copy_progress[child]
        copied = 0
        can_continue = 1
        for bb in range(bandwidth):
            t = progress + bb
            if can_continue == 0 or t >= target_len:
                continue
            actual_copy_cost = ti.max(0.0, copy_cost)
            if work_energy[builder] < actual_copy_cost:
                can_continue = 0
                continue
            lo, hi, valid = _construction_copy_word(
                builder, pid[child], t,
                copy_base_len[child], copy_struct_kind[child], copy_struct_pos[child],
                copy_dup_src[child], copy_dup_len[child],
                phase, genome_len, genome_lo, genome_hi, template_weight,
                junction_strength, junction_degree, junction_offset, junction_adj_edge, junction_adj_other,
                LMAX, seed, step, point_error_rate, channel_remap_rate,
            )
            if valid == 0:
                can_continue = 0
                continue

            genome_lo[child, t] = lo
            genome_hi[child, t] = hi
            work_energy[builder] -= actual_copy_cost
            diss += ti.cast(actual_copy_cost, ti.f64)
            copied += 1
        copy_progress[child] = ti.min(target_len, progress + copied)
        # E8: every physically copied instruction becomes an executable prefix next step.
        # Do not erase persistent state when the remaining suffix finally arrives.
        genome_len[child] = ti.max(genome_len[child], copy_progress[child])
    explicit_energy_dissipated[None] += diss


@ti.kernel
def finalize_completed_construction(
    copy_progress: ti.template(),
    copy_target_len: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
):
    """Copy completion only closes the construction relation; body state never changes."""
    for active_i in range(active_count[0]):
        child = active_slots[active_i]
        if builder_slot[child] >= 0 and copy_target_len[child] > 0 and copy_progress[child] >= copy_target_len[child]:
            builder_slot[child] = -1
            builder_pid[child] = 0


@ti.kernel
def detach_invalid_construction(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    pid: ti.template(),
    genome_len: ti.template(),
    copy_progress: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.f32,
    construction_radius: ti.f32,
):
    """Close a conduit whose carrier/PID/local-geometry relation no longer exists."""
    for active_i in range(active_count[0]):
        child = active_slots[active_i]
        if builder_slot[child] < 0:
            continue
        if _construction_relation_valid(
            child, phase, pos_x, pos_y, pid, builder_slot, builder_pid,
            N, G, construction_radius,
        ) == 0:
            genome_len[child] = ti.max(genome_len[child], copy_progress[child])
            builder_slot[child] = -1
            builder_pid[child] = 0
