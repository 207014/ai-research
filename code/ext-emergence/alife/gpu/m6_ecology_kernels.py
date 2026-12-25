"""M6 material/energy ecology kernels.

Only low-level conserved physics lives here: body-presence sensing, external material
transport, adjacent chemical-state conversion, environment pumping, phase loss and
carcass leakage.  There are no species/group/predator/cooperation conditions.
"""
import taichi as ti

from .m6_carrier_kernels import retire_zero_material_carrier


@ti.kernel
def reset_energy_step_counters(
    pump_system_energy_added: ti.template(),
    pump_external_energy_draw: ti.template(),
    explicit_energy_dissipated: ti.template(),
):
    pump_system_energy_added[None] = 0.0
    pump_external_energy_draw[None] = 0.0
    explicit_energy_dissipated[None] = 0.0


@ti.kernel
def deposit_body_presence_from_unit_cell_serial(
    phase: ti.template(), unit_cell: ti.template(), material: ti.template(), raw: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
    G: ti.i32, material_scale: ti.i32,
):
    """Deposit mass in canonical active-slot order onto the already-built E14 cell domain."""
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] != 0:
            total = 0
            for k in ti.static(range(4)):
                total += material[p, k]
            if total > 0:
                cid = unit_cell[p]
                ix = cid % G
                iy = cid // G
                raw[iy, ix] += ti.cast(total, ti.f32) / ti.cast(material_scale, ti.f32)


@ti.kernel
def smooth_body_presence_samples(
    raw: ti.template(),
    out: ti.template(),
    sample_cells: ti.template(), sample_count: ti.template(),
    G: ti.i32,
    span: ti.i32,
    radius: ti.f32,
):
    for i in range(sample_count[0]):
        cid = sample_cells[i]
        ix = cid % G
        iy = cid // G
        acc = 0.0
        wsum = 0.0
        for dy, dx in ti.ndrange((-span, span + 1), (-span, span + 1)):
            dist = ti.sqrt(ti.cast(dx * dx + dy * dy, ti.f32))
            if dist <= radius:
                w = 1.0 - dist / ti.max(radius, 1.0e-6)
                if dx == 0 and dy == 0:
                    w = ti.max(w, 1.0)
                yy = (iy + dy + G) % G
                xx = (ix + dx + G) % G
                acc += raw[yy, xx] * w
                wsum += w
        out[iy, ix] = acc / ti.max(wsum, 1.0e-6)


@ti.kernel
def body_presence_gradient_occupied(
    field: ti.template(), grad: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(), G: ti.i32,
):
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        ix = cid % G
        iy = cid // G
        xm = (ix - 1 + G) % G
        xp = (ix + 1) % G
        ym = (iy - 1 + G) % G
        yp = (iy + 1) % G
        grad[0, iy, ix] = 0.5 * (field[iy, xp] - field[iy, xm])
        grad[1, iy, ix] = 0.5 * (field[yp, ix] - field[ym, ix])


@ti.kernel
def material_gradients_occupied(
    free_material: ti.template(),
    grad: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(),
    G: ti.i32,
    material_scale: ti.i32,
):
    inv = 1.0 / ti.cast(material_scale, ti.f32)
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        ix = cid % G
        iy = cid // G
        xm = (ix - 1 + G) % G
        xp = (ix + 1) % G
        ym = (iy - 1 + G) % G
        yp = (iy + 1) % G
        for k in ti.static(range(4)):
            grad[k, 0, iy, ix] = 0.5 * ti.cast(free_material[k, iy, xp] - free_material[k, iy, xm], ti.f32) * inv
            grad[k, 1, iy, ix] = 0.5 * ti.cast(free_material[k, yp, ix] - free_material[k, ym, ix], ti.f32) * inv


@ti.kernel
def smooth_body_presence_dense_observer(
    raw: ti.template(), out: ti.template(), G: ti.i32, span: ti.i32, radius: ti.f32,
):
    """Observer-only full-field rendering of the exact frozen presence convolution."""
    for iy, ix in ti.ndrange(G, G):
        acc = 0.0
        wsum = 0.0
        for dy, dx in ti.ndrange((-span, span + 1), (-span, span + 1)):
            dist = ti.sqrt(ti.cast(dx * dx + dy * dy, ti.f32))
            if dist <= radius:
                w = 1.0 - dist / ti.max(radius, 1.0e-6)
                if dx == 0 and dy == 0:
                    w = ti.max(w, 1.0)
                yy = (iy + dy + G) % G
                xx = (ix + dx + G) % G
                acc += raw[yy, xx] * w
                wsum += w
        out[iy, ix] = acc / ti.max(wsum, 1.0e-6)


@ti.kernel
def environment_pump_s3_to_s0(
    free_material: ti.template(),
    fractional_credit: ti.template(),
    pump_system_energy_added: ti.template(),
    pump_external_energy_draw: ti.template(),
    G: ti.i32,
    material_scale: ti.i32,
    pump_rate: ti.f32,
    epsilon_s0: ti.f32,
    epsilon_s3: ti.f32,
    pump_loss_fraction: ti.f32,
):
    """Identity-free external pump. Matter is exact; energy counters follow M6 erratum."""
    stored = ti.f64(0.0)
    for iy, ix in ti.ndrange(G, G):
        available = free_material[3, iy, ix]
        moved = 0
        if available > 0 and pump_rate > 0.0:
            desired = ti.cast(available, ti.f32) * pump_rate + fractional_credit[iy, ix]
            moved = ti.min(available, ti.cast(ti.floor(desired), ti.i32))
            fractional_credit[iy, ix] = desired - ti.cast(moved, ti.f32)
        else:
            # Credit represents fractional pumping of matter that was actually present; do not
            # bank it across periods with no donor material.
            fractional_credit[iy, ix] = 0.0
        if moved > 0:
            free_material[3, iy, ix] -= moved
            free_material[0, iy, ix] += moved
            dm = ti.cast(moved, ti.f64) / ti.cast(material_scale, ti.f64)
            stored += dm * ti.cast(epsilon_s0 - epsilon_s3, ti.f64)
    pump_system_energy_added[None] += stored
    pump_external_energy_draw[None] += stored * (1.0 + ti.cast(pump_loss_fraction, ti.f64))


@ti.kernel
def prepare_transport_requests(
    phase: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    action: ti.template(),
    request_micro: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    material_scale: ti.i32,
    transport_cap_mass: ti.f32,
    transport_work_cost_per_mass: ti.f32,
):
    """Create exact signed requests and cap total requested transport by available work."""
    cap_micro = ti.max(0, ti.cast(ti.floor(transport_cap_mass * ti.cast(material_scale, ti.f32) + 1.0e-6), ti.i32))
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        for k in ti.static(range(4)):
            request_micro[p, k] = 0
        if (phase[p] == 1) and cap_micro > 0:
            total_abs = 0
            for k in ti.static(range(4)):
                a = ti.max(-1.0, ti.min(1.0, action[p, k]))
                req = ti.cast(ti.floor(ti.abs(a) * ti.cast(cap_micro, ti.f32) + 1.0e-6), ti.i32)
                if a < 0.0:
                    req = -ti.min(req, material[p, k])
                request_micro[p, k] = req
                total_abs += ti.abs(req)

            if transport_work_cost_per_mass > 0.0 and total_abs > 0:
                max_by_energy = ti.cast(
                    ti.floor(
                        ti.max(0.0, work_energy[p])
                        * ti.cast(material_scale, ti.f32)
                        / transport_work_cost_per_mass
                    ),
                    ti.i32,
                )
                if total_abs > max_by_energy:
                    for k in ti.static(range(4)):
                        req = request_micro[p, k]
                        mag = ti.cast(
                            (ti.cast(ti.abs(req), ti.i64) * ti.cast(max_by_energy, ti.i64))
                            // ti.cast(total_abs, ti.i64),
                            ti.i32,
                        )
                        request_micro[p, k] = mag if req >= 0 else -mag


@ti.kernel
def accumulate_uptake_demand_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    request_micro: ti.template(),
    demand: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.i32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if (phase[p] == 1):
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
            for k in ti.static(range(4)):
                req = request_micro[p, k]
                if req > 0:
                    ti.atomic_add(demand[k, iy, ix], req)


@ti.kernel
def compute_transport_actual(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    free_material: ti.template(),
    request_micro: ti.template(),
    demand: ti.template(),
    actual_micro: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.i32,
):
    """Proportional, slot-order-independent competition for old environmental inventory."""
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        for k in ti.static(range(4)):
            actual_micro[p, k] = 0
        if (phase[p] == 1):
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
            for k in ti.static(range(4)):
                req = request_micro[p, k]
                if req > 0:
                    d = demand[k, iy, ix]
                    available = free_material[k, iy, ix]
                    if d <= available:
                        actual_micro[p, k] = req
                    elif d > 0 and available > 0:
                        actual_micro[p, k] = ti.cast(
                            (ti.cast(req, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(d, ti.i64),
                            ti.i32,
                        )
                elif req < 0:
                    # Release was already capped to the body's old inventory.
                    actual_micro[p, k] = req


@ti.kernel
def commit_transport_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    free_material: ti.template(),
    actual_micro: ti.template(),
    last_material_flow: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.i32,
    material_scale: ti.i32,
    transport_work_cost_per_mass: ti.f32,
):
    diss = ti.f64(0.0)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if (phase[p] == 1):
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
            moved_abs = 0
            for k in ti.static(range(4)):
                a = actual_micro[p, k]
                if a > 0:
                    material[p, k] += a
                    ti.atomic_add(free_material[k, iy, ix], -a)
                    last_material_flow[p, k] += a
                    moved_abs += a
                elif a < 0:
                    release = ti.min(-a, material[p, k])
                    material[p, k] -= release
                    ti.atomic_add(free_material[k, iy, ix], release)
                    last_material_flow[p, k] -= release
                    moved_abs += release
            if moved_abs > 0 and transport_work_cost_per_mass > 0.0:
                cost = ti.cast(moved_abs, ti.f32) / ti.cast(material_scale, ti.f32) * transport_work_cost_per_mass
                work_energy[p] -= cost
                diss += ti.cast(cost, ti.f64)
    explicit_energy_dissipated[None] += diss


@ti.kernel
def prepare_conversion_requests(
    phase: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    action: ti.template(),
    request_micro: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    material_scale: ti.i32,
    conversion_cap_mass: ti.f32,
    e0: ti.f32,
    e1: ti.f32,
    e2: ti.f32,
    e3: ti.f32,
    loss_per_mass: ti.f32,
):
    """Synchronous signed requests. + means k->k+1 (downhill); - means reverse."""
    cap_micro = ti.max(0, ti.cast(ti.floor(conversion_cap_mass * ti.cast(material_scale, ti.f32) + 1.0e-6), ti.i32))
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        for k in ti.static(range(3)):
            request_micro[p, k] = 0
        if (phase[p] == 1) and cap_micro > 0:
            for k in ti.static(range(3)):
                a = ti.max(-1.0, ti.min(1.0, action[p, k]))
                mag = ti.cast(ti.floor(ti.abs(a) * ti.cast(cap_micro, ti.f32) + 1.0e-6), ti.i32)
                request_micro[p, k] = mag if a >= 0.0 else -mag

            # Cap simultaneous outgoing requests by each donor state's OLD inventory.
            for s in ti.static(range(4)):
                outgoing = 0
                if s < 3:
                    r = request_micro[p, s]
                    if r > 0:
                        outgoing += r
                if s > 0:
                    r = request_micro[p, s - 1]
                    if r < 0:
                        outgoing += -r
                available = material[p, s]
                if outgoing > available and outgoing > 0:
                    if s < 3:
                        r = request_micro[p, s]
                        if r > 0:
                            request_micro[p, s] = ti.cast(
                                (ti.cast(r, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(outgoing, ti.i64),
                                ti.i32,
                            )
                    if s > 0:
                        r = request_micro[p, s - 1]
                        if r < 0:
                            mag = ti.cast(
                                (ti.cast(-r, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(outgoing, ti.i64),
                                ti.i32,
                            )
                            request_micro[p, s - 1] = -mag

            # Uphill requests (negative) consume pre-conversion work energy. Scale them together.
            eps = ti.Vector([e0, e1, e2, e3])
            total_up_cost = 0.0
            for k in ti.static(range(3)):
                r = request_micro[p, k]
                if r < 0:
                    dm = ti.cast(-r, ti.f32) / ti.cast(material_scale, ti.f32)
                    total_up_cost += dm * ((eps[k] - eps[k + 1]) + loss_per_mass)
            if total_up_cost > ti.max(0.0, work_energy[p]) and total_up_cost > 0.0:
                ratio = ti.max(0.0, work_energy[p]) / total_up_cost
                for k in ti.static(range(3)):
                    r = request_micro[p, k]
                    if r < 0:
                        request_micro[p, k] = -ti.cast(ti.floor(ti.cast(-r, ti.f32) * ratio), ti.i32)


@ti.kernel
def commit_conversion_serial(
    phase: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    request_micro: ti.template(),
    actual_micro: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    material_scale: ti.i32,
    e0: ti.f32,
    e1: ti.f32,
    e2: ti.f32,
    e3: ti.f32,
    loss_per_mass: ti.f32,
):
    eps = ti.Vector([e0, e1, e2, e3])
    diss = ti.f64(0.0)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        for k in ti.static(range(3)):
            actual_micro[p, k] = 0
        if (phase[p] == 1):
            work_delta = 0.0
            local_diss = 0.0
            for k in ti.static(range(3)):
                r = request_micro[p, k]
                if r > 0:
                    moved = ti.min(r, material[p, k])
                    material[p, k] -= moved
                    material[p, k + 1] += moved
                    actual_micro[p, k] = moved
                    dm = ti.cast(moved, ti.f32) / ti.cast(material_scale, ti.f32)
                    delta_e = eps[k] - eps[k + 1]
                    work_delta += dm * (delta_e - loss_per_mass)
                    local_diss += dm * loss_per_mass
                elif r < 0:
                    moved = ti.min(-r, material[p, k + 1])
                    dm = ti.cast(moved, ti.f32) / ti.cast(material_scale, ti.f32)
                    cost = dm * ((eps[k] - eps[k + 1]) + loss_per_mass)
                    # prepare_conversion_requests has already globally energy-capped uphill flow;
                    # this local guard handles floor/float edge cases without creating matter.
                    if cost <= ti.max(0.0, work_energy[p] + work_delta) + 1.0e-7:
                        material[p, k + 1] -= moved
                        material[p, k] += moved
                        actual_micro[p, k] = -moved
                        work_delta -= cost
                        local_diss += dm * loss_per_mass
            work_energy[p] += work_delta
            diss += ti.cast(local_diss, ti.f64)
    explicit_energy_dissipated[None] += diss


@ti.kernel
def pay_maintenance_and_leak_serial(
    phase: ti.template(),
    pid: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    genome_len: ti.template(),
    free_material: ti.template(),
    detrital_energy: ti.template(),
    last_material_flow: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.i32,
    step: ti.i64,
    material_scale: ti.i32,
    release_micro_cap: ti.i32,
    maintenance_per_mass: ti.f32,
    leaked_work_recovery_efficiency: ti.f32,
):
    """Pay what maintenance can be paid; unpaid maintenance causes continuous local leakage.

    There is deliberately no energy or mass viability threshold. A structure disappears only
    when its conserved body material has physically leaked to zero.
    """
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] == 1:
            total = 0
            for k in ti.static(range(4)):
                total += material[p, k]
            if total <= 0:
                diss += retire_zero_material_carrier(
                    p, phase, pos_x, pos_y, work_energy, detrital_energy,
                    G, leaked_work_recovery_efficiency,
                )
                continue

            mass = ti.cast(total, ti.f32) / ti.cast(material_scale, ti.f32)
            # Genome evaluation itself is the local reaction/control law. Physical effects
            # requested by that law pay at their own channels before they happen; charging a
            # second per-instruction "CPU tax" here would be an artificial post-hoc gate.
            cost = ti.max(0.0, mass * maintenance_per_mass)
            available = ti.max(0.0, work_energy[p])
            paid = ti.min(available, cost)
            work_energy[p] = available - paid
            diss += ti.cast(paid, ti.f64)

            shortfall_fraction = 0.0
            if cost > 0.0:
                shortfall_fraction = ti.max(0.0, ti.min(1.0, (cost - paid) / cost))
            release_total = ti.cast(
                ti.floor(ti.cast(ti.max(0, release_micro_cap), ti.f32) * shortfall_fraction + 1.0e-6),
                ti.i32,
            )
            release_total = ti.min(release_total, total)
            if release_total > 0:
                ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
                iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
                q = ti.Vector([material[p, 0], material[p, 1], material[p, 2], material[p, 3]])
                rel = ti.Vector([0, 0, 0, 0])
                assigned = 0
                for k in ti.static(range(4)):
                    rel[k] = ti.cast(
                        (ti.cast(release_total, ti.i64) * ti.cast(q[k], ti.i64)) // ti.cast(total, ti.i64),
                        ti.i32,
                    )
                    assigned += rel[k]
                rem = release_total - assigned
                start = ti.cast((pid[p] + step) % ti.i64(4), ti.i32)
                for j in ti.static(range(4)):
                    k = (start + j) % 4
                    if rem > 0 and rel[k] < q[k]:
                        rel[k] += 1
                        rem -= 1
                for k in ti.static(range(4)):
                    material[p, k] -= rel[k]
                    free_material[k, iy, ix] += rel[k]
                    last_material_flow[p, k] -= rel[k]

                if total - release_total <= 0:
                    diss += retire_zero_material_carrier(
                        p, phase, pos_x, pos_y, work_energy, detrital_energy,
                        G, leaked_work_recovery_efficiency,
                    )
    explicit_energy_dissipated[None] += diss


@ti.kernel
def decay_detrital_energy_serial(
    detrital_energy: ti.template(),
    explicit_energy_dissipated: ti.template(),
    G: ti.i32,
    decay: ti.f32,
):
    d = ti.max(0.0, ti.min(1.0, decay))
    loss = ti.f64(0.0)
    for iy, ix in ti.ndrange(G, G):
        old = ti.max(0.0, detrital_energy[iy, ix])
        new = old * d
        detrital_energy[iy, ix] = new
        loss += ti.cast(old - new, ti.f64)
    explicit_energy_dissipated[None] += loss


@ti.kernel
def prepare_detrital_demand_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    action: ti.template(),
    request: ti.template(),
    demand: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.i32,
    uptake_cap: ti.f32,
):
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        request[p] = 0.0
        if (phase[p] == 1):
            req = uptake_cap * ti.max(0.0, ti.min(1.0, action[p]))
            request[p] = req
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
            demand[iy, ix] += req


@ti.kernel
def compute_detrital_scale_occupied(
    detrital_energy: ti.template(),
    demand: ti.template(),
    scale: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(),
    G: ti.i32,
):
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        ix = cid % G
        iy = cid // G
        d = demand[iy, ix]
        s = 1.0
        if d > 0.0:
            s = ti.min(1.0, ti.max(0.0, detrital_energy[iy, ix]) / d)
        scale[iy, ix] = s


@ti.kernel
def commit_detrital_uptake_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    work_energy: ti.template(),
    request: ti.template(),
    actual: ti.template(),
    detrital_energy: ti.template(),
    scale: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.i32,
    efficiency: ti.f32,
    uptake_cost_per_unit: ti.f32,
):
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        actual[p] = 0.0
        if (phase[p] == 1):
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
            take = request[p] * scale[iy, ix]
            take = ti.min(take, ti.max(0.0, detrital_energy[iy, ix]))
            eff = ti.max(0.0, ti.min(1.0, efficiency))
            unit_cost = ti.max(0.0, uptake_cost_per_unit)
            # Uptake may be net-energy-negative under an extreme world law.  In that case
            # existing work energy must pay the deficit; never let a structure borrow
            # energy by driving its reservoir below zero.
            deficit_per_unit = ti.max(0.0, unit_cost - eff)
            if deficit_per_unit > 0.0:
                affordable = ti.max(0.0, work_energy[p]) / deficit_per_unit
                take = ti.min(take, affordable)
            if take > 0.0:
                detrital_energy[iy, ix] -= take
                actual[p] = take
                recovered = take * eff
                cost = take * unit_cost
                work_energy[p] = ti.max(0.0, work_energy[p] + recovered - cost)
                diss += ti.cast((take - recovered) + cost, ti.f64)
    explicit_energy_dissipated[None] += diss
