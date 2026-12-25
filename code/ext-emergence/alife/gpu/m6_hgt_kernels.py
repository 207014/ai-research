"""M6 finite-bandwidth hereditary-fragment transfer over real interfaces.

Direction comes only from the paid fragment-potential difference through a real contact or
junction. A receiver has at most one active write stream; copied instructions remain buffered
until atomic commit. No species/mating/virus semantics exist here.
"""
import taichi as ti

from . import m6_rng as rng
from .m6_copy_kernels import _mutate_copied_word


@ti.func
def _herit_drive(
    source: ti.i32,
    receiver: ti.i32,
    physical_permeability: ti.f32,
    fragment_potential: ti.template(),
    fragment_permeability: ti.template(),
) -> ti.f32:
    # E13: either endpoint may invest in opening the hereditary subchannel. The ordinary
    # physical interface remains the outer conductance and therefore still supplies resistance.
    ps = ti.max(0.0, fragment_permeability[source])
    pr = ti.max(0.0, fragment_permeability[receiver])
    opening = ti.max(0.0, ti.min(1.0, ps + pr))
    conductance = ti.max(0.0, ti.min(1.0, physical_permeability)) * opening
    return conductance * (fragment_potential[source] - fragment_potential[receiver])


@ti.func
def _clear_fragment_session(
    receiver: ti.i32,
    source_slot: ti.template(), source_pid: ti.template(),
    progress: ti.template(), target_len: ti.template(), copy_credit: ti.template(),
    source_start: ti.template(), receiver_pos: ti.template(),
    mode: ti.template(), interface_kind: ti.template(), interface_slot: ti.template(),
    buffer_lo: ti.template(), buffer_hi: ti.template(),
):
    source_slot[receiver] = -1
    source_pid[receiver] = 0
    progress[receiver] = 0
    target_len[receiver] = 0
    copy_credit[receiver] = 0.0
    source_start[receiver] = 0
    receiver_pos[receiver] = 0
    mode[receiver] = 0
    interface_kind[receiver] = 0
    interface_slot[receiver] = -1
    for z in ti.static(range(4)):
        buffer_lo[receiver, z] = ti.u32(0)
        buffer_hi[receiver, z] = ti.u32(0)


@ti.func
def _candidate_is_better(
    receiver: ti.i32, source: ti.i32, drive: ti.f32, kind: ti.i32, slot: ti.i32,
    pid: ti.template(), best_source: ti.template(), best_drive: ti.template(),
    best_kind: ti.template(), best_slot: ti.template(),
) -> ti.i32:
    better = 0
    old = best_source[receiver]
    if drive > best_drive[receiver]:
        better = 1
    elif drive == best_drive[receiver] and drive > 0.0:
        if old < 0 or pid[source] < pid[old]:
            better = 1
        elif old >= 0 and pid[source] == pid[old]:
            if kind < best_kind[receiver]:
                better = 1
            elif kind == best_kind[receiver] and slot < best_slot[receiver]:
                better = 1
    return better


@ti.kernel
def collect_fragment_candidates_serial(
    phase: ti.template(), pid: ti.template(),
    fragment_potential: ti.template(), fragment_permeability: ti.template(),
    contact_count: ti.template(), contact_a: ti.template(), contact_b: ti.template(),
    contact_permeability: ti.template(),
    junction_alive: ti.template(), junction_a: ti.template(), junction_b: ti.template(),
    junction_permeability: ti.template(),
    best_source: ti.template(), best_source_pid: ti.template(), best_kind: ti.template(),
    best_slot: ti.template(), best_drive: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32, B: ti.i32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        best_source[p] = -1
        best_source_pid[p] = 0
        best_kind[p] = 0
        best_slot[p] = -1
        best_drive[p] = 0.0

    ti.loop_config(serialize=True)
    for e in range(contact_count[0]):
        a = contact_a[e]
        b = contact_b[e]
        if a < 0 or b < 0 or phase[a] != 1 or phase[b] != 1:
            continue
        d = _herit_drive(a, b, contact_permeability[e], fragment_potential, fragment_permeability)
        if d > 0.0:
            if _candidate_is_better(b, a, d, 1, e, pid, best_source, best_drive, best_kind, best_slot) != 0:
                best_source[b] = a; best_source_pid[b] = pid[a]; best_kind[b] = 1; best_slot[b] = e; best_drive[b] = d
        elif d < 0.0:
            d2 = -d
            if _candidate_is_better(a, b, d2, 1, e, pid, best_source, best_drive, best_kind, best_slot) != 0:
                best_source[a] = b; best_source_pid[a] = pid[b]; best_kind[a] = 1; best_slot[a] = e; best_drive[a] = d2

    ti.loop_config(serialize=True)
    for e in range(B):
        if junction_alive[e] == 0:
            continue
        a = junction_a[e]
        b = junction_b[e]
        if a < 0 or b < 0 or phase[a] != 1 or phase[b] != 1:
            continue
        d = _herit_drive(a, b, junction_permeability[e], fragment_potential, fragment_permeability)
        if d > 0.0:
            if _candidate_is_better(b, a, d, 2, e, pid, best_source, best_drive, best_kind, best_slot) != 0:
                best_source[b] = a; best_source_pid[b] = pid[a]; best_kind[b] = 2; best_slot[b] = e; best_drive[b] = d
        elif d < 0.0:
            d2 = -d
            if _candidate_is_better(a, b, d2, 2, e, pid, best_source, best_drive, best_kind, best_slot) != 0:
                best_source[a] = b; best_source_pid[a] = pid[b]; best_kind[a] = 2; best_slot[a] = e; best_drive[a] = d2


@ti.kernel
def start_fragment_sessions_serial(
    phase: ti.template(), pid: ti.template(), genome_len: ti.template(),
    candidate_source: ti.template(), candidate_kind: ti.template(), candidate_slot: ti.template(),
    source_slot: ti.template(), source_pid: ti.template(),
    progress: ti.template(), target_len: ti.template(), copy_credit: ti.template(), source_start: ti.template(),
    receiver_pos: ti.template(), mode: ti.template(), interface_kind: ti.template(), interface_slot: ti.template(),
    buffer_lo: ti.template(), buffer_hi: ti.template(), genome_capacity_blocked: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32, LMAX: ti.i32, seed: ti.i32, step: ti.i64,
):
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        receiver = active_slots[active_i]
        if phase[receiver] != 1 or mode[receiver] != 0:
            continue
        source = candidate_source[receiver]
        kind = candidate_kind[receiver]
        if source < 0 or source >= N or source == receiver or kind <= 0 or phase[source] != 1:
            continue
        slen = ti.max(0, ti.min(LMAX, genome_len[source]))
        rlen = ti.max(0, ti.min(LMAX, genome_len[receiver]))
        frag_len = 1 + ti.cast(rng._hash_u32_full(seed, step, pid[receiver], 13001) % ti.u32(4), ti.i32)
        if slen < frag_len:
            continue
        chosen_mode = 1 + ti.cast(rng._hash_u32_full(seed, step, pid[receiver], 13002) % ti.u32(2), ti.i32)
        valid = 1
        rpos = 0
        if chosen_mode == 1:
            if rlen + frag_len > LMAX:
                genome_capacity_blocked[0] += 1
                valid = 0
            else:
                rpos = ti.cast(rng._hash_u32_full(seed, step, pid[receiver], 13003) % ti.u32(rlen + 1), ti.i32)
        else:
            if rlen < frag_len:
                valid = 0
            else:
                rpos = ti.cast(rng._hash_u32_full(seed, step, pid[receiver], 13004) % ti.u32(rlen - frag_len + 1), ti.i32)
        if valid == 0:
            continue
        sstart = ti.cast(rng._hash_u32_full(seed, step, pid[receiver], 13005) % ti.u32(slen - frag_len + 1), ti.i32)
        source_slot[receiver] = source
        source_pid[receiver] = pid[source]
        progress[receiver] = 0
        target_len[receiver] = frag_len
        copy_credit[receiver] = 0.0
        source_start[receiver] = sstart
        receiver_pos[receiver] = rpos
        mode[receiver] = chosen_mode
        interface_kind[receiver] = kind
        interface_slot[receiver] = candidate_slot[receiver] if kind == 2 else -1
        for z in ti.static(range(4)):
            buffer_lo[receiver, z] = ti.u32(0)
            buffer_hi[receiver, z] = ti.u32(0)


@ti.func
def _session_interface_drive(
    source: ti.i32, receiver: ti.i32, kind: ti.i32, original_slot: ti.i32,
    fragment_potential: ti.template(), fragment_permeability: ti.template(),
    contact_count: ti.template(), contact_a: ti.template(), contact_b: ti.template(),
    contact_permeability: ti.template(), junction_alive: ti.template(), junction_a: ti.template(),
    junction_b: ti.template(), junction_permeability: ti.template(), B: ti.i32,
) -> ti.f32:
    drive = 0.0
    if kind == 1:
        for e in range(contact_count[0]):
            a = contact_a[e]
            b = contact_b[e]
            if (a == source and b == receiver) or (a == receiver and b == source):
                d = _herit_drive(
                    source, receiver, contact_permeability[e],
                    fragment_potential, fragment_permeability,
                )
                drive = ti.max(drive, d)
    elif kind == 2:
        if original_slot >= 0 and original_slot < B and junction_alive[original_slot] != 0:
            a = junction_a[original_slot]
            b = junction_b[original_slot]
            if (a == source and b == receiver) or (a == receiver and b == source):
                drive = _herit_drive(
                    source, receiver, junction_permeability[original_slot],
                    fragment_potential, fragment_permeability,
                )
    return ti.max(0.0, drive)


@ti.kernel
def progress_fragment_sessions_serial(
    phase: ti.template(), work_energy: ti.template(), pid: ti.template(),
    genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(),
    fragment_potential: ti.template(), fragment_permeability: ti.template(),
    contact_count: ti.template(), contact_a: ti.template(), contact_b: ti.template(), contact_permeability: ti.template(),
    junction_alive: ti.template(), junction_a: ti.template(), junction_b: ti.template(), junction_permeability: ti.template(),
    source_slot: ti.template(), source_pid: ti.template(), progress: ti.template(), target_len: ti.template(),
    copy_credit: ti.template(), source_start: ti.template(), receiver_pos: ti.template(), mode: ti.template(),
    interface_kind: ti.template(), interface_slot: ti.template(), buffer_lo: ti.template(), buffer_hi: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32, LMAX: ti.i32, B: ti.i32, bandwidth: ti.i32, seed: ti.i32, step: ti.i64,
    copy_cost: ti.f32, point_error_rate: ti.f32, channel_remap_rate: ti.f32,
):
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        receiver = active_slots[active_i]
        if mode[receiver] == 0:
            continue
        source = source_slot[receiver]
        valid = 1
        if phase[receiver] != 1 or source < 0 or source >= N or phase[source] != 1:
            valid = 0
        elif pid[source] != source_pid[receiver]:
            valid = 0
        elif target_len[receiver] <= 0 or target_len[receiver] > 4:
            valid = 0
        elif source_start[receiver] < 0 or source_start[receiver] + target_len[receiver] > genome_len[source]:
            valid = 0

        current_drive = 0.0
        if valid != 0:
            current_drive = _session_interface_drive(
                source, receiver, interface_kind[receiver], interface_slot[receiver],
                fragment_potential, fragment_permeability,
                contact_count, contact_a, contact_b, contact_permeability,
                junction_alive, junction_a, junction_b, junction_permeability, B,
            )
            if current_drive <= 0.0:
                valid = 0
        if valid == 0:
            _clear_fragment_session(
                receiver, source_slot, source_pid, progress, target_len, copy_credit, source_start,
                receiver_pos, mode, interface_kind, interface_slot, buffer_lo, buffer_hi,
            )
            continue

        remaining = ti.max(0, target_len[receiver] - progress[receiver])
        normalized_drive = ti.max(0.0, ti.min(1.0, current_drive))
        available_credit = ti.min(
            ti.cast(remaining, ti.f32),
            ti.max(0.0, copy_credit[receiver]) + ti.cast(bandwidth, ti.f32) * normalized_drive,
        )
        copied = 0
        can_continue = 1
        actual_cost = ti.max(0.0, copy_cost)
        for z in range(bandwidth):
            t = progress[receiver] + copied
            if can_continue == 0 or t >= target_len[receiver]:
                continue
            if available_credit < 1.0:
                can_continue = 0
                continue
            if work_energy[receiver] < actual_cost:
                can_continue = 0
                continue
            src_idx = source_start[receiver] + t
            lo = genome_lo[source, src_idx]
            hi = genome_hi[source, src_idx]
            lo, hi = _mutate_copied_word(
                lo, hi, seed, step, pid[receiver], t, 15000,
                point_error_rate, channel_remap_rate,
            )
            buffer_lo[receiver, t] = lo
            buffer_hi[receiver, t] = hi
            work_energy[receiver] -= actual_cost
            diss += ti.cast(actual_cost, ti.f64)
            available_credit = ti.max(0.0, available_credit - 1.0)
            copied += 1
        progress[receiver] = ti.min(target_len[receiver], progress[receiver] + copied)
        copy_credit[receiver] = available_credit
    explicit_energy_dissipated[None] += diss


@ti.kernel
def commit_completed_fragment_sessions_serial(
    phase: ti.template(), genome_len: ti.template(), genome_lo: ti.template(), genome_hi: ti.template(),
    state: ti.template(), scratch: ti.template(),
    source_slot: ti.template(), source_pid: ti.template(), progress: ti.template(), target_len: ti.template(),
    copy_credit: ti.template(), source_start: ti.template(), receiver_pos: ti.template(), mode: ti.template(), interface_kind: ti.template(),
    interface_slot: ti.template(), buffer_lo: ti.template(), buffer_hi: ti.template(),
    genome_capacity_blocked: ti.template(), active_slots: ti.template(), active_count: ti.template(), N: ti.i32, LMAX: ti.i32,
):
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        receiver = active_slots[active_i]
        if phase[receiver] != 1 or mode[receiver] == 0:
            continue
        frag_len = target_len[receiver]
        if frag_len <= 0 or progress[receiver] < frag_len:
            continue
        rlen = ti.max(0, ti.min(LMAX, genome_len[receiver]))
        pos = receiver_pos[receiver]
        if mode[receiver] == 1:
            if rlen + frag_len <= LMAX and pos >= 0 and pos <= rlen:
                new_len = rlen + frag_len
                for rev in range(LMAX):
                    idx = LMAX - 1 - rev
                    if idx >= pos + frag_len and idx < new_len:
                        genome_lo[receiver, idx] = genome_lo[receiver, idx - frag_len]
                        genome_hi[receiver, idx] = genome_hi[receiver, idx - frag_len]
                        state[receiver, idx] = state[receiver, idx - frag_len]
                        scratch[receiver, idx] = scratch[receiver, idx - frag_len]
                for z in ti.static(range(4)):
                    if z < frag_len:
                        genome_lo[receiver, pos + z] = buffer_lo[receiver, z]
                        genome_hi[receiver, pos + z] = buffer_hi[receiver, z]
                        state[receiver, pos + z] = 0.0
                        scratch[receiver, pos + z] = 0.0
                genome_len[receiver] = new_len
            else:
                genome_capacity_blocked[0] += 1
        elif mode[receiver] == 2:
            if frag_len <= rlen and pos >= 0 and pos + frag_len <= rlen:
                for z in ti.static(range(4)):
                    if z < frag_len:
                        genome_lo[receiver, pos + z] = buffer_lo[receiver, z]
                        genome_hi[receiver, pos + z] = buffer_hi[receiver, z]
        _clear_fragment_session(
            receiver, source_slot, source_pid, progress, target_len, copy_credit, source_start,
            receiver_pos, mode, interface_kind, interface_slot, buffer_lo, buffer_hi,
        )
