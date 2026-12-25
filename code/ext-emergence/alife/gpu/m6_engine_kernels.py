"""M6 glue kernels for complete-world execution.

These kernels do not add biological semantics.  They only connect already-frozen low-level
outputs to generic signal/substrate fields, motion and explicit costs.
"""
import taichi as ti

from . import m6_rng as rng


@ti.kernel
def clear_previous_touched_buffers(
    occupied_cells: ti.template(), occupied_count: ti.template(),
    body_presence_raw: ti.template(),
    signal_delta: ti.template(), substrate_delta: ti.template(),
    material_uptake_demand: ti.template(), detrital_demand: ti.template(),
    G: ti.i32, C: ti.i32,
):
    """Clear exactly the previous occupied support before its list is rebuilt."""
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        ix = cid % G
        iy = cid // G
        body_presence_raw[iy, ix] = 0.0
        substrate_delta[iy, ix] = 0.0
        detrital_demand[iy, ix] = 0.0
        for k in ti.static(range(4)):
            material_uptake_demand[k, iy, ix] = 0
        for c in range(C):
            signal_delta[c, iy, ix] = 0.0


@ti.kernel
def commit_signal_substrate_and_pay_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    work_energy: ti.template(),
    signal_emit: ti.template(),
    substrate_write: ti.template(),
    signal_delta: ti.template(),
    substrate_delta: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.i32,
    C: ti.i32,
    signal_emit_scale: ti.f32,
    substrate_write_scale: ti.f32,
    signal_cost_per_unit: ti.f32,
    substrate_cost_per_unit: ti.f32,
):
    """Energy-limit generic field writes, then accumulate them deterministically."""
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] != 1:
            continue
        ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
        iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
        sreq = substrate_write_scale * substrate_write[p]
        sig_abs = 0.0
        for c in range(C):
            sig_abs += ti.abs(signal_emit_scale * signal_emit[p, c])
        requested_cost = ti.abs(sreq) * ti.max(0.0, substrate_cost_per_unit)
        requested_cost += sig_abs * ti.max(0.0, signal_cost_per_unit)
        scale = 1.0
        available = ti.max(0.0, work_energy[p])
        if requested_cost > available and requested_cost > 0.0:
            scale = available / requested_cost
        sreq *= scale
        substrate_delta[iy, ix] += sreq
        for c in range(C):
            signal_delta[c, iy, ix] += signal_emit_scale * signal_emit[p, c] * scale
        paid = requested_cost * scale
        work_energy[p] -= paid
        diss += ti.cast(paid, ti.f64)
    explicit_energy_dissipated[None] += diss


@ti.kernel
def apply_signal_substrate_deltas_occupied(
    signal: ti.template(),
    signal_delta: ti.template(),
    substrate: ti.template(),
    substrate_delta: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(),
    G: ti.i32,
    C: ti.i32,
):
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        ix = cid % G
        iy = cid // G
        substrate[iy, ix] = ti.max(-1.0, ti.min(1.0, substrate[iy, ix] + substrate_delta[iy, ix]))
        for c in range(C):
            signal[c, iy, ix] += signal_delta[c, iy, ix]


@ti.kernel
def signal_gradients_occupied(
    signal: ti.template(),
    grad: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(),
    G: ti.i32,
    C: ti.i32,
):
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        ix = cid % G
        iy = cid // G
        xm = (ix - 1 + G) % G
        xp = (ix + 1) % G
        ym = (iy - 1 + G) % G
        yp = (iy + 1) % G
        for c in range(C):
            grad[c, 0, iy, ix] = 0.5 * (signal[c, iy, xp] - signal[c, iy, xm])
            grad[c, 1, iy, ix] = 0.5 * (signal[c, yp, ix] - signal[c, ym, ix])


@ti.kernel
def integrate_structure_motion(
    phase: ti.template(),
    pid: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    vel_x: ti.template(),
    vel_y: ti.template(),
    work_energy: ti.template(),
    program_force_x: ti.template(),
    program_force_y: ti.template(),
    contact_force_x: ti.template(),
    contact_force_y: ti.template(),
    junction_force_x: ti.template(),
    junction_force_y: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.f32,
    seed: ti.i32,
    step: ti.i64,
    force_scale: ti.f32,
    v_max: ti.f32,
    noise: ti.f32,
    movement_cost: ti.f32,
):
    diss = ti.f64(0.0)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] != 1:
            vel_x[p] = 0.0
            vel_y[p] = 0.0
            continue
        # Programmed propulsion is a chemical-work-driven process: pay before it happens. Passive
        # contact/junction mechanics and world noise do not draw from the body's work pool.
        ax = force_scale * program_force_x[p]
        ay = force_scale * program_force_y[p]
        active_speed = ti.sqrt(ax * ax + ay * ay)
        requested = ti.max(0.0, movement_cost) * active_speed
        scale = 1.0
        available = ti.max(0.0, work_energy[p])
        if requested > available and requested > 0.0:
            scale = available / requested
        ax *= scale
        ay *= scale
        paid = requested * scale
        work_energy[p] = available - paid
        diss += ti.cast(paid, ti.f64)

        vx = ax + contact_force_x[p] + junction_force_x[p]
        vy = ay + contact_force_y[p] + junction_force_y[p]
        if noise > 0.0:
            vx += noise * rng._normal(seed, step, pid[p], 66171)
            vy += noise * rng._normal(seed, step, pid[p], 66172)
        speed = ti.sqrt(vx * vx + vy * vy)
        if speed > v_max:
            scale = v_max / ti.max(speed, 1.0e-12)
            vx *= scale
            vy *= scale
        vel_x[p] = vx
        vel_y[p] = vy
        x = pos_x[p] + vx
        y = pos_y[p] + vy
        pos_x[p] = x - ti.floor(x / G) * G
        pos_y[p] = y - ti.floor(y / G) * G
    explicit_energy_dissipated[None] += diss
