"""M5 dynamic bonds: deterministic graph maintenance, mechanics, signal and energy flux."""
import taichi as ti

from .m5_contact_kernels import _torus_delta


@ti.kernel
def prune_physical_bonds(
    bond_alive: ti.template(), bond_a: ti.template(), bond_b: ti.template(),
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(),
    B: ti.i32, G: ti.f32, break_distance: ti.f32,
):
    for e in range(B):
        if bond_alive[e] == 0:
            continue
        a = bond_a[e]
        b = bond_b[e]
        remove = 0
        if a < 0 or b < 0 or phase[a] != 1 or phase[b] != 1:
            remove = 1
        else:
            dx = _torus_delta(pos_x[a], pos_x[b], G)
            dy = _torus_delta(pos_y[a], pos_y[b], G)
            if dx * dx + dy * dy > break_distance * break_distance:
                remove = 1
        if remove != 0:
            bond_alive[e] = 0
            bond_a[e] = -1
            bond_b[e] = -1


@ti.kernel
def release_requested_bonds(
    bond_alive: ti.template(), bond_a: ti.template(), bond_b: ti.template(),
    phase: ti.template(), affinity: ti.template(), B: ti.i32,
):
    for e in range(B):
        if bond_alive[e] == 0:
            continue
        a = bond_a[e]
        b = bond_b[e]
        if a < 0 or b < 0 or phase[a] != 1 or phase[b] != 1 or affinity[a] < 0.0 or affinity[b] < 0.0:
            bond_alive[e] = 0
            bond_a[e] = -1
            bond_b[e] = -1


@ti.kernel
def rebuild_bond_index(
    bond_alive: ti.template(), bond_a: ti.template(), bond_b: ti.template(),
    degree: ti.template(), offset: ti.template(), cursor: ti.template(),
    adj_edge: ti.template(), adj_other: ti.template(),
    free_list: ti.template(), free_count: ti.template(),
    B: ti.i32, N: ti.i32,
):
    for p in range(N):
        degree[p] = 0
    for k in range(2 * B):
        adj_edge[k] = -1
        adj_other[k] = -1

    ti.loop_config(serialize=True)
    for e in range(B):
        if bond_alive[e] != 0:
            a = bond_a[e]
            b = bond_b[e]
            if a >= 0 and a < N and b >= 0 and b < N:
                degree[a] += 1
                degree[b] += 1

    ti.loop_config(serialize=True)
    for p in range(N + 1):
        if p == 0:
            offset[p] = 0
        else:
            offset[p] = offset[p - 1] + degree[p - 1]

    for p in range(N):
        cursor[p] = offset[p]

    ti.loop_config(serialize=True)
    for e in range(B):
        if bond_alive[e] != 0:
            a = bond_a[e]
            b = bond_b[e]
            if a >= 0 and a < N and b >= 0 and b < N:
                ka = cursor[a]
                kb = cursor[b]
                adj_edge[ka] = e
                adj_other[ka] = b
                adj_edge[kb] = e
                adj_other[kb] = a
                cursor[a] = ka + 1
                cursor[b] = kb + 1

    count = 0
    ti.loop_config(serialize=True)
    for e in range(B):
        if bond_alive[e] == 0:
            free_list[count] = e
            count += 1
    free_count[0] = count


@ti.kernel
def compute_bond_inputs(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), surface_signal_prev: ti.template(),
    bond_alive: ti.template(), bond_strength: ti.template(), bond_rest: ti.template(),
    offset: ti.template(), adj_edge: ti.template(), adj_other: ti.template(),
    bonded_signal_sum: ti.template(), bond_load_sum: ti.template(),
    bond_force_x: ti.template(), bond_force_y: ti.template(),
    N: ti.i32, G: ti.f32, spring_k: ti.f32,
):
    for p in range(N):
        bonded_signal_sum[p] = 0.0
        bond_load_sum[p] = 0.0
        bond_force_x[p] = 0.0
        bond_force_y[p] = 0.0
        if phase[p] != 1:
            continue
        sig = 0.0
        load = 0.0
        fx = 0.0
        fy = 0.0
        for k in range(offset[p], offset[p + 1]):
            e = adj_edge[k]
            q = adj_other[k]
            if e < 0 or q < 0 or phase[q] != 1 or bond_alive[e] == 0:
                continue
            strength = ti.max(0.0, bond_strength[e])
            dx = _torus_delta(pos_x[q], pos_x[p], G)
            dy = _torus_delta(pos_y[q], pos_y[p], G)
            d2 = dx * dx + dy * dy
            dist = ti.sqrt(ti.max(d2, 1.0e-12))
            extension = dist - bond_rest[e]
            fmag = spring_k * strength * extension
            fx += fmag * dx / dist
            fy += fmag * dy / dist
            load += ti.abs(fmag)
            sig += strength * surface_signal_prev[q]
        bonded_signal_sum[p] = sig
        bond_load_sum[p] = load
        bond_force_x[p] = fx
        bond_force_y[p] = fy


@ti.func
def _has_existing_bond(
    p: ti.i32, q: ti.i32,
    offset: ti.template(), adj_other: ti.template(),
) -> ti.i32:
    found = 0
    for k in range(offset[p], offset[p + 1]):
        if adj_other[k] == q:
            found = 1
    return found


@ti.kernel
def create_bonds_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), energy: ti.template(),
    affinity: ti.template(),
    cell_offset: ti.template(), members: ti.template(), unit_cell: ti.template(),
    old_offset: ti.template(), old_adj_other: ti.template(),
    bond_alive: ti.template(), bond_a: ti.template(), bond_b: ti.template(),
    bond_strength: ti.template(), bond_rest: ti.template(), bond_last_flow: ti.template(),
    free_list: ti.template(), free_count: ti.template(), bond_capacity_blocked: ti.template(),
    N: ti.i32, B: ti.i32, G: ti.i32, cell_span: ti.i32,
    bond_radius: ti.f32, rest_length: ti.f32, create_cost: ti.f32,
):
    available = free_count[0]
    used = 0
    half_cost = 0.5 * create_cost
    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] != 1 or affinity[p] <= 0.0:
            continue
        cid = unit_cell[p]
        if cid < 0:
            continue
        cx = cid % G
        cy = cid // G
        for oy in range(-cell_span, cell_span + 1):
            for ox in range(-cell_span, cell_span + 1):
                nx = (cx + ox + G) % G
                ny = (cy + oy + G) % G
                ncid = ny * G + nx
                start = cell_offset[ncid]
                end = cell_offset[ncid + 1]
                for kk in range(start, end):
                    q = members[kk]
                    if q <= p or q < 0 or phase[q] != 1 or affinity[q] <= 0.0:
                        continue
                    if _has_existing_bond(p, q, old_offset, old_adj_other) != 0:
                        continue
                    dx = _torus_delta(pos_x[p], pos_x[q], ti.cast(G, ti.f32))
                    dy = _torus_delta(pos_y[p], pos_y[q], ti.cast(G, ti.f32))
                    if dx * dx + dy * dy > bond_radius * bond_radius:
                        continue
                    pair = ti.max(0.0, affinity[p]) * ti.max(0.0, affinity[q])
                    strength = ti.min(1.0, pair)
                    if strength <= 0.0:
                        continue
                    if used >= available:
                        bond_capacity_blocked[0] += 1
                        continue
                    cost_each = half_cost * strength
                    if energy[p] < cost_each or energy[q] < cost_each:
                        continue
                    e = free_list[used]
                    used += 1
                    bond_alive[e] = 1
                    bond_a[e] = p
                    bond_b[e] = q
                    bond_strength[e] = strength
                    bond_rest[e] = rest_length
                    bond_last_flow[e] = 0.0
                    energy[p] -= cost_each
                    energy[q] -= cost_each
    free_count[0] = available - used


@ti.kernel
def clear_next_bond_flow(last_bond_net_flow: ti.template(), N: ti.i32):
    for p in range(N):
        last_bond_net_flow[p] = 0.0


@ti.kernel
def bond_flux_and_maintenance_serial(
    bond_alive: ti.template(), bond_a: ti.template(), bond_b: ti.template(),
    bond_strength: ti.template(), bond_last_flow: ti.template(),
    phase: ti.template(), energy: ti.template(), potential: ti.template(), last_bond_net_flow: ti.template(),
    B: ti.i32, maintenance_cost: ti.f32, flux_k: ti.f32, flux_max: ti.f32,
    flux_loss: ti.f32, energy_floor: ti.f32,
):
    ti.loop_config(serialize=True)
    for e in range(B):
        bond_last_flow[e] = 0.0
        if bond_alive[e] == 0:
            continue
        a = bond_a[e]
        b = bond_b[e]
        if a < 0 or b < 0 or phase[a] != 1 or phase[b] != 1:
            continue
        strength = ti.max(0.0, bond_strength[e])
        maintenance_each = 0.5 * maintenance_cost * strength
        energy[a] = ti.max(0.0, energy[a] - maintenance_each)
        energy[b] = ti.max(0.0, energy[b] - maintenance_each)

        raw = flux_k * strength * (potential[a] - potential[b])
        if raw > 0.0:
            j = ti.min(flux_max, raw)
            j = ti.min(j, ti.max(0.0, energy[a] - energy_floor))
            received = (1.0 - flux_loss) * j
            energy[a] -= j
            energy[b] += received
            last_bond_net_flow[a] -= j
            last_bond_net_flow[b] += received
            bond_last_flow[e] = j
        elif raw < 0.0:
            j = ti.min(flux_max, -raw)
            j = ti.min(j, ti.max(0.0, energy[b] - energy_floor))
            received = (1.0 - flux_loss) * j
            energy[b] -= j
            energy[a] += received
            last_bond_net_flow[b] -= j
            last_bond_net_flow[a] += received
            bond_last_flow[e] = -j


@ti.kernel
def remove_bonds_touching_nonactive(
    bond_alive: ti.template(), bond_a: ti.template(), bond_b: ti.template(), phase: ti.template(), B: ti.i32,
):
    for e in range(B):
        if bond_alive[e] != 0:
            a = bond_a[e]
            b = bond_b[e]
            if a < 0 or b < 0 or phase[a] != 1 or phase[b] != 1:
                bond_alive[e] = 0
                bond_a[e] = -1
                bond_b[e] = -1
