"""M5 local construction and finite-bandwidth multi-template heredity."""
import taichi as ti

from . import kernels as legacy_rng
from .m5_contact_kernels import _torus_delta


@ti.kernel
def rebuild_free_units(
    phase: ti.template(), free_list: ti.template(), free_count: ti.template(), N: ti.i32,
):
    count = 0
    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] == 0:
            free_list[count] = p
            count += 1
    free_count[0] = count


@ti.func
def _template_weight_for(
    p: ti.i32, q: ti.i32, edge_strength: ti.f32,
    phase: ti.template(), genome_len: ti.template(), template_weight: ti.template(),
) -> ti.f32:
    w = 0.0
    if q >= 0 and phase[q] == 1 and genome_len[q] > 0:
        w = ti.max(0.0, template_weight[q])
        if q != p:
            w *= ti.max(0.0, edge_strength)
    return w


@ti.func
def _select_template(
    builder: ti.i32, random01: ti.f32,
    phase: ti.template(), genome_len: ti.template(), template_weight: ti.template(),
    bond_strength: ti.template(), bond_offset: ti.template(), bond_adj_edge: ti.template(), bond_adj_other: ti.template(),
) -> ti.i32:
    total = _template_weight_for(builder, builder, 1.0, phase, genome_len, template_weight)
    for k in range(bond_offset[builder], bond_offset[builder + 1]):
        e = bond_adj_edge[k]
        q = bond_adj_other[k]
        if e >= 0:
            total += _template_weight_for(builder, q, bond_strength[e], phase, genome_len, template_weight)

    selected = -1
    if total <= 0.0:
        if phase[builder] == 1 and genome_len[builder] > 0:
            selected = builder
    else:
        target = random01 * total
        acc = _template_weight_for(builder, builder, 1.0, phase, genome_len, template_weight)
        if target < acc:
            selected = builder
        else:
            for k in range(bond_offset[builder], bond_offset[builder + 1]):
                if selected >= 0:
                    continue
                e = bond_adj_edge[k]
                q = bond_adj_other[k]
                if e >= 0:
                    acc += _template_weight_for(builder, q, bond_strength[e], phase, genome_len, template_weight)
                    if target < acc:
                        selected = q
    return selected


@ti.func
def _target_to_base_index(
    t: ti.i32, base_len: ti.i32, kind: ti.i32, pos: ti.i32, dup_src: ti.i32, dup_len: ti.i32,
) -> ti.i32:
    src = t
    if kind == 1:  # delete base[pos]
        if t >= pos:
            src = t + 1
    elif kind == 2:  # insert random instruction at pos; caller handles t==pos
        if t > pos:
            src = t - 1
    elif kind == 3:  # duplicate segment [dup_src, dup_src+dup_len) immediately after itself
        insert_pos = dup_src + dup_len
        if t >= insert_pos and t < insert_pos + dup_len:
            src = dup_src + (t - insert_pos)
        elif t >= insert_pos + dup_len:
            src = t - dup_len
    src = ti.max(0, ti.min(ti.max(base_len - 1, 0), src))
    return src


@ti.func
def _clear_slot_payload(
    p: ti.i32,
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(),
    state: ti.template(), scratch: ti.template(), LMAX: ti.i32,
):
    genome_len[p] = 0
    for g in range(LMAX):
        genome_lo[p, g] = ti.u32(0)
        genome_hi[p, g] = ti.u32(0)
        state[p, g] = 0.0
        scratch[p, g] = 0.0


@ti.kernel
def start_constructions_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), vel_x: ti.template(), vel_y: ti.template(),
    energy: ti.template(), pid: ti.template(), age: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(), state: ti.template(), scratch: ti.template(),
    build_effort: ti.template(), build_offset_x: ti.template(), build_offset_y: ti.template(), template_weight: ti.template(),
    surface_signal: ti.template(), last_bond_net_flow: ti.template(),
    free_matter: ti.template(),
    cell_offset: ti.template(), members: ti.template(), unit_cell: ti.template(),
    bond_strength: ti.template(), bond_offset: ti.template(), bond_adj_edge: ti.template(), bond_adj_other: ti.template(),
    free_units: ti.template(), free_unit_count: ti.template(), pid_counter: ti.template(),
    builder_slot: ti.template(), builder_pid: ti.template(), build_start_step: ti.template(),
    copy_progress: ti.template(), copy_target_len: ti.template(), copy_base_len: ti.template(),
    copy_struct_kind: ti.template(), copy_struct_pos: ti.template(), copy_dup_src: ti.template(), copy_dup_len: ti.template(),
    seed_energy_reserved: ti.template(),
    new_build_slots: ti.template(), new_build_count: ti.template(),
    unit_capacity_blocked: ti.template(), genome_capacity_blocked: ti.template(),
    N: ti.i32, LMAX: ti.i32, G: ti.i32, cell_span: ti.i32, seed: ti.i32, step: ti.i32,
    threshold: ti.f32, construction_radius: ti.f32, min_separation: ti.f32,
    start_cost: ti.f32, energy_scale: ti.f32, min_seed_energy: ti.f32, max_seed_energy: ti.f32,
    p_insert: ti.f32, p_delete: ti.f32, p_duplicate: ti.f32,
):
    available = free_unit_count[0]
    used = 0
    created = 0
    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] != 1 or build_effort[p] < threshold:
            continue
        if genome_len[p] <= 0:
            continue

        donor0 = _select_template(
            p, legacy_rng._hash01(seed, step, pid[p], 401),
            phase, genome_len, template_weight, bond_strength, bond_offset, bond_adj_edge, bond_adj_other,
        )
        if donor0 < 0:
            continue

        ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
        if free_matter[iy, ix] <= 0:
            continue
        if used >= available:
            unit_capacity_blocked[0] += 1
            continue

        ox = build_offset_x[p]
        oy = build_offset_y[p]
        olen = ti.sqrt(ox * ox + oy * oy)
        if olen > construction_radius and olen > 1.0e-8:
            s = construction_radius / olen
            ox *= s
            oy *= s
        tx = pos_x[p] + ox
        ty = pos_y[p] + oy
        tx -= ti.floor(tx / ti.cast(G, ti.f32)) * ti.cast(G, ti.f32)
        ty -= ti.floor(ty / ti.cast(G, ti.f32)) * ti.cast(G, ti.f32)

        # Existing physical units: strict local separation check through the spatial index.
        clear = 1
        cid = unit_cell[p]
        cx = cid % G
        cy = cid // G
        for dy in range(-cell_span, cell_span + 1):
            for dxcell in range(-cell_span, cell_span + 1):
                nx = (cx + dxcell + G) % G
                ny = (cy + dy + G) % G
                ncid = ny * G + nx
                for kk in range(cell_offset[ncid], cell_offset[ncid + 1]):
                    q = members[kk]
                    if q >= 0 and phase[q] != 0:
                        dxq = _torus_delta(tx, pos_x[q], ti.cast(G, ti.f32))
                        dyq = _torus_delta(ty, pos_y[q], ti.cast(G, ti.f32))
                        if dxq * dxq + dyq * dyq < min_separation * min_separation:
                            clear = 0
        # Also compare against nascent units created earlier in this same serialized pass.
        for z in range(created):
            q = new_build_slots[z]
            dxq = _torus_delta(tx, pos_x[q], ti.cast(G, ti.f32))
            dyq = _torus_delta(ty, pos_y[q], ti.cast(G, ti.f32))
            if dxq * dxq + dyq * dyq < min_separation * min_separation:
                clear = 0
        if clear == 0:
            continue

        seed_energy = ti.max(min_seed_energy, ti.min(max_seed_energy, energy_scale * ti.max(0.0, build_effort[p])))
        needed = start_cost + seed_energy
        if energy[p] < needed:
            continue

        slot = free_units[used]
        used += 1
        child_pid = pid_counter[0]
        pid_counter[0] = child_pid + 1

        base_len = ti.max(1, ti.min(LMAX, genome_len[donor0]))
        kind = 0
        spos = 0
        dsrc = 0
        dlen = 0
        u = legacy_rng._hash01(seed, step, child_pid, 402)
        if u < p_insert:
            if base_len < LMAX:
                kind = 2
                spos = ti.cast(legacy_rng._hash_u32_full(seed, step, child_pid, 403) % ti.u32(base_len + 1), ti.i32)
            else:
                genome_capacity_blocked[0] += 1
        elif u < p_insert + p_delete:
            if base_len > 1:
                kind = 1
                spos = ti.cast(legacy_rng._hash_u32_full(seed, step, child_pid, 404) % ti.u32(base_len), ti.i32)
        elif u < p_insert + p_delete + p_duplicate:
            if base_len < LMAX:
                max_dup = ti.min(8, ti.min(base_len, LMAX - base_len))
                if max_dup > 0:
                    kind = 3
                    dlen = 1 + ti.cast(legacy_rng._hash_u32_full(seed, step, child_pid, 405) % ti.u32(max_dup), ti.i32)
                    dsrc = ti.cast(
                        legacy_rng._hash_u32_full(seed, step, child_pid, 406) % ti.u32(base_len - dlen + 1), ti.i32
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

        free_matter[iy, ix] -= 1
        energy[p] -= needed
        phase[slot] = 2
        pos_x[slot] = tx
        pos_y[slot] = ty
        vel_x[slot] = 0.0
        vel_y[slot] = 0.0
        energy[slot] = seed_energy
        pid[slot] = child_pid
        age[slot] = 0
        surface_signal[slot] = 0.0
        last_bond_net_flow[slot] = 0.0
        _clear_slot_payload(slot, genome_len, genome_lo, genome_hi, state, scratch, LMAX)
        builder_slot[slot] = p
        builder_pid[slot] = pid[p]
        build_start_step[slot] = step
        copy_progress[slot] = 0
        copy_target_len[slot] = target_len
        copy_base_len[slot] = base_len
        copy_struct_kind[slot] = kind
        copy_struct_pos[slot] = spos
        copy_dup_src[slot] = dsrc
        copy_dup_len[slot] = dlen
        seed_energy_reserved[slot] = seed_energy
        new_build_slots[created] = slot
        created += 1
    free_unit_count[0] = available - used
    new_build_count[0] = created


@ti.kernel
def progress_nascent_copy_serial(
    phase: ti.template(), energy: ti.template(), pid: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(), state: ti.template(), scratch: ti.template(),
    template_weight: ti.template(), bond_strength: ti.template(), bond_offset: ti.template(),
    bond_adj_edge: ti.template(), bond_adj_other: ti.template(),
    builder_slot: ti.template(), builder_pid: ti.template(),
    copy_progress: ti.template(), copy_target_len: ti.template(), copy_base_len: ti.template(),
    copy_struct_kind: ti.template(), copy_struct_pos: ti.template(), copy_dup_src: ti.template(), copy_dup_len: ti.template(),
    N: ti.i32, LMAX: ti.i32, bandwidth: ti.i32, seed: ti.i32, step: ti.i32,
    copy_cost: ti.f32, point_error_rate: ti.f32,
):
    ti.loop_config(serialize=True)
    for child in range(N):
        if phase[child] != 2:
            continue
        builder = builder_slot[child]
        if builder < 0 or builder >= N or phase[builder] != 1 or pid[builder] != builder_pid[child]:
            continue
        target_len = ti.max(0, ti.min(LMAX, copy_target_len[child]))
        progress = copy_progress[child]
        can_continue = 1
        copied = 0
        for b in range(bandwidth):
            t = progress + b
            if can_continue == 0 or t >= target_len:
                continue
            if energy[builder] < copy_cost:
                can_continue = 0
                continue

            kind = copy_struct_kind[child]
            pos = copy_struct_pos[child]
            is_insert_random = 1 if (kind == 2 and t == pos) else 0
            lo = ti.u32(0)
            hi = ti.u32(0)
            if is_insert_random != 0:
                lo = legacy_rng._hash_u32_full(seed, step, pid[child], 5000 + 2 * t)
                hi = legacy_rng._hash_u32_full(seed, step, pid[child], 5001 + 2 * t)
            else:
                donor = _select_template(
                    builder, legacy_rng._hash01(seed, step, pid[child], 6000 + t),
                    phase, genome_len, template_weight, bond_strength, bond_offset, bond_adj_edge, bond_adj_other,
                )
                if donor < 0 or genome_len[donor] <= 0:
                    can_continue = 0
                    continue
                base_idx = _target_to_base_index(
                    t, copy_base_len[child], kind, pos, copy_dup_src[child], copy_dup_len[child]
                )
                donor_len = ti.max(1, ti.min(LMAX, genome_len[donor]))
                src_idx = base_idx % donor_len
                lo = genome_lo[donor, src_idx]
                hi = genome_hi[donor, src_idx]

            if legacy_rng._hash01(seed, step, pid[child], 7000 + t) < point_error_rate:
                bit = ti.cast(legacy_rng._hash_u32_full(seed, step, pid[child], 8000 + t) % ti.u32(64), ti.i32)
                if bit < 32:
                    lo ^= ti.u32(1) << bit
                else:
                    hi ^= ti.u32(1) << (bit - 32)

            genome_lo[child, t] = lo
            genome_hi[child, t] = hi
            energy[builder] -= copy_cost
            copied += 1
        new_progress = ti.min(target_len, progress + copied)
        copy_progress[child] = new_progress
        if new_progress >= target_len:
            genome_len[child] = target_len
            for g in range(LMAX):
                state[child, g] = 0.0
                scratch[child, g] = 0.0
            phase[child] = 1
            builder_slot[child] = -1
            builder_pid[child] = -1


@ti.kernel
def abort_invalid_nascent_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), energy: ti.template(), pid: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(), state: ti.template(), scratch: ti.template(),
    builder_slot: ti.template(), builder_pid: ti.template(), build_start_step: ti.template(), copy_progress: ti.template(),
    copy_target_len: ti.template(), copy_base_len: ti.template(), copy_struct_kind: ti.template(), copy_struct_pos: ti.template(),
    copy_dup_src: ti.template(), copy_dup_len: ti.template(), seed_energy_reserved: ti.template(),
    free_matter: ti.template(), N: ti.i32, LMAX: ti.i32, G: ti.i32, step: ti.i32, timeout: ti.i32,
):
    ti.loop_config(serialize=True)
    for child in range(N):
        if phase[child] != 2:
            continue
        builder = builder_slot[child]
        invalid = 0
        if builder < 0 or builder >= N:
            invalid = 1
        elif phase[builder] != 1 or pid[builder] != builder_pid[child]:
            invalid = 1
        elif step - build_start_step[child] > timeout:
            invalid = 1
        if invalid != 0:
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[child]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[child]), ti.i32)))
            free_matter[iy, ix] += 1
            phase[child] = 0
            energy[child] = 0.0
            _clear_slot_payload(child, genome_len, genome_lo, genome_hi, state, scratch, LMAX)
            builder_slot[child] = -1
            builder_pid[child] = -1
            build_start_step[child] = -1
            copy_progress[child] = 0
            copy_target_len[child] = 0
            copy_base_len[child] = 0
            copy_struct_kind[child] = 0
            copy_struct_pos[child] = 0
            copy_dup_src[child] = 0
            copy_dup_len[child] = 0
            seed_energy_reserved[child] = 0.0


@ti.kernel
def death_return_matter_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), energy: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(), state: ti.template(), scratch: ti.template(),
    free_matter: ti.template(), N: ti.i32, LMAX: ti.i32, G: ti.i32,
):
    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] == 1 and energy[p] <= 0.0:
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
            free_matter[iy, ix] += 1
            phase[p] = 0
            energy[p] = 0.0
            _clear_slot_payload(p, genome_len, genome_lo, genome_hi, state, scratch, LMAX)
