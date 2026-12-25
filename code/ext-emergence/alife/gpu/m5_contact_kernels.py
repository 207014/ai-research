"""M5 local contact mechanics and overdamped movement."""
import taichi as ti

from . import kernels as legacy_rng


@ti.func
def _torus_delta(a: ti.f32, b: ti.f32, G: ti.f32) -> ti.f32:
    d = a - b
    d -= ti.floor(d / G + 0.5) * G
    return d


@ti.kernel
def compute_contact_inputs(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(),
    vel_x: ti.template(), vel_y: ti.template(), surface_signal_prev: ti.template(),
    cell_offset: ti.template(), members: ti.template(), unit_cell: ti.template(),
    contact_pressure: ti.template(), contact_signal_sum: ti.template(),
    contact_force_x: ti.template(), contact_force_y: ti.template(), contact_damage: ti.template(),
    N: ti.i32, G: ti.i32, cell_span: ti.i32,
    contact_radius: ti.f32, repulsion_k: ti.f32, contact_damage_k: ti.f32,
):
    for p in range(N):
        contact_pressure[p] = 0.0
        contact_signal_sum[p] = 0.0
        contact_force_x[p] = 0.0
        contact_force_y[p] = 0.0
        contact_damage[p] = 0.0
        if phase[p] != 1:
            continue
        cid = unit_cell[p]
        if cid < 0:
            continue
        cx = cid % G
        cy = cid // G
        pressure = 0.0
        sigsum = 0.0
        fx = 0.0
        fy = 0.0
        dmg = 0.0
        for oy in range(-cell_span, cell_span + 1):
            for ox in range(-cell_span, cell_span + 1):
                nx = (cx + ox + G) % G
                ny = (cy + oy + G) % G
                ncid = ny * G + nx
                start = cell_offset[ncid]
                end = cell_offset[ncid + 1]
                for kk in range(start, end):
                    q = members[kk]
                    if q < 0 or q == p or phase[q] == 0:
                        continue
                    dx = _torus_delta(pos_x[p], pos_x[q], ti.cast(G, ti.f32))
                    dy = _torus_delta(pos_y[p], pos_y[q], ti.cast(G, ti.f32))
                    d2 = dx * dx + dy * dy
                    if d2 < contact_radius * contact_radius:
                        dist = ti.sqrt(ti.max(d2, 1.0e-12))
                        if d2 < 1.0e-12:
                            # Exact overlap: deterministic opposite direction by slot order.
                            dx = 1.0 if p < q else -1.0
                            dy = 0.0
                            dist = 1.0
                        overlap = ti.max(0.0, contact_radius - ti.sqrt(ti.max(d2, 0.0)))
                        pressure += overlap
                        sigsum += surface_signal_prev[q] * (overlap / ti.max(contact_radius, 1.0e-6))
                        mag = repulsion_k * overlap
                        fx += mag * dx / dist
                        fy += mag * dy / dist
                        # Compression is itself a local mechanical stress; no attack identity is involved.
                        dmg += contact_damage_k * overlap * overlap
        contact_pressure[p] = pressure
        contact_signal_sum[p] = sigsum
        contact_force_x[p] = fx
        contact_force_y[p] = fy
        contact_damage[p] = dmg


@ti.kernel
def move_active_units(
    phase: ti.template(), pid: ti.template(),
    pos_x: ti.template(), pos_y: ti.template(), vel_x: ti.template(), vel_y: ti.template(),
    program_force_x: ti.template(), program_force_y: ti.template(),
    contact_force_x: ti.template(), contact_force_y: ti.template(),
    bond_force_x: ti.template(), bond_force_y: ti.template(),
    N: ti.i32, G: ti.f32, seed: ti.i32, step: ti.i32,
    force_scale: ti.f32, v_max: ti.f32, noise: ti.f32,
):
    for p in range(N):
        if phase[p] != 1:
            continue
        vx = force_scale * program_force_x[p] + contact_force_x[p] + bond_force_x[p]
        vy = force_scale * program_force_y[p] + contact_force_y[p] + bond_force_y[p]
        if noise > 0.0:
            vx += noise * legacy_rng._normal(seed, step, pid[p], 171)
            vy += noise * legacy_rng._normal(seed, step, pid[p], 172)
        speed = ti.sqrt(vx * vx + vy * vy)
        if speed > v_max:
            s = v_max / speed
            vx *= s
            vy *= s
        vel_x[p] = vx
        vel_y[p] = vy
        x = pos_x[p] + vx
        y = pos_y[p] + vy
        pos_x[p] = x - ti.floor(x / G) * G
        pos_y[p] = y - ti.floor(y / G) * G


@ti.kernel
def pay_active_costs_and_damage(
    phase: ti.template(), genome_len: ti.template(), energy: ti.template(),
    vel_x: ti.template(), vel_y: ti.template(),
    state_write_amount: ti.template(), substrate_write_amount: ti.template(), chemical_emit_amount: ti.template(),
    contact_damage: ti.template(), pos_x: ti.template(), pos_y: ti.template(), damage_field: ti.template(),
    N: ti.i32, G: ti.i32,
    maintenance: ti.f32, exec_cost: ti.f32, movement_cost: ti.f32,
    state_cost: ti.f32, substrate_cost: ti.f32, chemical_cost: ti.f32,
):
    for p in range(N):
        if phase[p] != 1:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
        actual_motion = ti.sqrt(vel_x[p] * vel_x[p] + vel_y[p] * vel_y[p])
        cost = maintenance
        cost += exec_cost * ti.cast(ti.max(genome_len[p], 0), ti.f32)
        cost += movement_cost * actual_motion
        cost += state_cost * state_write_amount[p]
        cost += substrate_cost * substrate_write_amount[p]
        cost += chemical_cost * chemical_emit_amount[p]
        cost += contact_damage[p]
        cost += damage_field[iy, ix]
        energy[p] = ti.max(0.0, energy[p] - cost)


@ti.kernel
def increment_active_age(phase: ti.template(), age: ti.template(), N: ti.i32):
    for p in range(N):
        if phase[p] == 1:
            age[p] += 1
