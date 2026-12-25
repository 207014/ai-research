"""CNO v1 persistent local information junction physics.

Junction order is a stored low-entropy interface reservoir.  It has no spring force and no
elastic-energy semantics; geometry only determines whether a local information conduit remains
physically contiguous.
"""
import taichi as ti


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
def _anchor_capacity_micro(
    body_order_micro: ti.i32, anchor_density: ti.i32, order_scale: ti.i32, material_scale: ti.i32,
) -> ti.i64:
    return (
        ti.cast(ti.max(0, body_order_micro), ti.i64)
        * ti.cast(ti.max(0, anchor_density), ti.i64)
        * ti.cast(order_scale, ti.i64)
    ) // ti.cast(material_scale, ti.i64)


@ti.func
def _radius(material: ti.template(), p: ti.i32, material_scale: ti.i32,
            base_radius: ti.f32, reference_mass: ti.f32) -> ti.f32:
    mass = ti.cast(_body_total(material, p), ti.f32) / ti.cast(material_scale, ti.f32)
    return ti.max(0.0, base_radius) * ti.sqrt(ti.max(0.0, mass) / ti.max(reference_mass, 1.0e-12))


@ti.func
def _within_radius(
    p: ti.i32, q: ti.i32, pos_x: ti.template(), pos_y: ti.template(), material: ti.template(),
    G: ti.i32, material_scale: ti.i32, base_radius: ti.f32, reference_mass: ti.f32,
    radius_factor: ti.f32,
) -> ti.i32:
    hit = 0
    rp = _radius(material, p, material_scale, base_radius, reference_mass)
    rq = _radius(material, q, material_scale, base_radius, reference_mass)
    if rp > 0.0 and rq > 0.0:
        dx = _torus_delta(pos_x[p], pos_x[q], ti.cast(G, ti.f32))
        dy = _torus_delta(pos_y[p], pos_y[q], ti.cast(G, ti.f32))
        d = ti.max(0.0, radius_factor) * (rp + rq)
        if dx * dx + dy * dy <= d * d:
            hit = 1
    return hit


@ti.func
def _cell(x: ti.f32, G: ti.i32) -> ti.i32:
    return ti.max(0, ti.min(G - 1, ti.cast(ti.floor(x), ti.i32)))


@ti.func
def _deposit_midpoint_heat(
    p: ti.i32, q: ti.i32, amount: ti.f32,
    pos_x: ti.template(), pos_y: ti.template(), thermal: ti.template(), G: ti.i32,
):
    if amount > 0.0:
        gf = ti.cast(G, ti.f32)
        dx = _torus_delta(pos_x[q], pos_x[p], gf)
        dy = _torus_delta(pos_y[q], pos_y[p], gf)
        mx = pos_x[p] + 0.5 * dx
        my = pos_y[p] + 0.5 * dy
        mx = mx - ti.floor(mx / gf) * gf
        my = my - ti.floor(my / gf) * gf
        thermal[_cell(my, G), _cell(mx, G)] += amount


@ti.kernel
def validate_decay_and_compute_inputs_serial(
    alive: ti.template(), a: ti.template(), b: ti.template(), a_pid: ti.template(), b_pid: ti.template(),
    edge_order: ti.template(), decay_credit: ti.template(),
    phase: ti.template(), pid: ti.template(), pos_x: ti.template(), pos_y: ti.template(), material: ti.template(),
    body_order: ti.template(), surface_signal: ti.template(), junction_input: ti.template(),
    strength_sum: ti.template(), order_sum: ti.template(),
    thermal: ti.template(), active_slots: ti.template(), active_count: ti.template(),
    B: ti.i32, N: ti.i32, C: ti.i32, G: ti.i32, material_scale: ti.i32,
    base_radius: ti.f32, reference_mass: ti.f32, radius_factor: ti.f32,
    order_scale: ti.i32, anchor_density: ti.i32, order_energy_per_unit: ti.f32, decay_rate: ti.f32,
):
    for ai in range(active_count[0]):
        p = active_slots[ai]
        strength_sum[p] = 0.0
        order_sum[p] = 0
        for c in range(C):
            junction_input[p, c] = 0.0

    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] == 0:
            continue
        p = a[e]; q = b[e]
        valid = 1
        if p < 0 or p >= N or q < 0 or q >= N or p == q:
            valid = 0
        elif phase[p] != 1 or phase[q] != 1:
            valid = 0
        elif pid[p] != a_pid[e] or pid[q] != b_pid[e]:
            valid = 0
        elif _within_radius(
            p, q, pos_x, pos_y, material, G, material_scale,
            base_radius, reference_mass, radius_factor,
        ) == 0:
            valid = 0

        J = ti.max(0, edge_order[e])
        if valid == 0:
            if J > 0 and p >= 0 and p < N and q >= 0 and q < N:
                heat = ti.cast(J, ti.f32) / ti.cast(order_scale, ti.f32) * ti.max(0.0, order_energy_per_unit)
                _deposit_midpoint_heat(p, q, heat, pos_x, pos_y, thermal, G)
            alive[e] = 0; a[e] = -1; b[e] = -1
            a_pid[e] = 0; b_pid[e] = 0; edge_order[e] = 0; decay_credit[e] = 0.0
            continue

        raw = ti.max(0.0, decay_credit[e]) + ti.cast(J, ti.f32) * ti.max(0.0, decay_rate)
        dJ = ti.min(J, ti.cast(ti.floor(raw), ti.i32))
        decay_credit[e] = raw - ti.cast(dJ, ti.f32)
        if dJ > 0:
            J -= dJ
            edge_order[e] = J
            heat = ti.cast(dJ, ti.f32) / ti.cast(order_scale, ti.f32) * ti.max(0.0, order_energy_per_unit)
            _deposit_midpoint_heat(p, q, heat, pos_x, pos_y, thermal, G)
        if J <= 0:
            alive[e] = 0; a[e] = -1; b[e] = -1
            a_pid[e] = 0; b_pid[e] = 0; edge_order[e] = 0; decay_credit[e] = 0.0
            continue
        order_sum[p] += ti.cast(J, ti.i64)
        order_sum[q] += ti.cast(J, ti.i64)

    # O-dependent anchor capacity is enforced from the same post-decay edge snapshot.  Floors
    # deliberately leave unused capacity rather than assigning it by edge-storage order.
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] == 0:
            continue
        p = a[e]; q = b[e]
        old_j = ti.max(0, edge_order[e])
        new_j = old_j
        cap_p = _anchor_capacity_micro(body_order[p], anchor_density, order_scale, material_scale)
        cap_q = _anchor_capacity_micro(body_order[q], anchor_density, order_scale, material_scale)
        sum_p = ti.max(ti.i64(0), order_sum[p])
        sum_q = ti.max(ti.i64(0), order_sum[q])
        if sum_p > cap_p and sum_p > 0:
            new_j = ti.min(new_j, ti.cast(ti.cast(old_j, ti.i64) * cap_p // sum_p, ti.i32))
        if sum_q > cap_q and sum_q > 0:
            new_j = ti.min(new_j, ti.cast(ti.cast(old_j, ti.i64) * cap_q // sum_q, ti.i32))
        if new_j < old_j:
            lost = old_j - new_j
            heat = ti.cast(lost, ti.f32) / ti.cast(order_scale, ti.f32) * ti.max(0.0, order_energy_per_unit)
            _deposit_midpoint_heat(p, q, heat, pos_x, pos_y, thermal, G)
            if new_j > 0:
                decay_credit[e] *= ti.cast(new_j, ti.f32) / ti.cast(old_j, ti.f32)
                edge_order[e] = new_j
            else:
                alive[e] = 0; a[e] = -1; b[e] = -1
                a_pid[e] = 0; b_pid[e] = 0; edge_order[e] = 0; decay_credit[e] = 0.0

    # Rebuild all derived interface observables from the accepted post-shrink edge set.
    for ai in range(active_count[0]):
        p = active_slots[ai]
        strength_sum[p] = 0.0
        order_sum[p] = 0
        for c in range(C):
            junction_input[p, c] = 0.0
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] != 0:
            p = a[e]; q = b[e]
            J = ti.max(0, edge_order[e])
            order_sum[p] += ti.cast(J, ti.i64)
            order_sum[q] += ti.cast(J, ti.i64)
            strength = ti.cast(J, ti.f32) / ti.cast(order_scale, ti.f32)
            strength_sum[p] += strength
            strength_sum[q] += strength
            for c in range(C):
                junction_input[p, c] += strength * surface_signal[q, c]
                junction_input[q, c] += strength * surface_signal[p, c]


@ti.kernel
def prune_invalid_junctions_to_local_heat_serial(
    alive: ti.template(), a: ti.template(), b: ti.template(), a_pid: ti.template(), b_pid: ti.template(),
    edge_order: ti.template(), decay_credit: ti.template(),
    phase: ti.template(), pid: ti.template(), pos_x: ti.template(), pos_y: ti.template(), material: ti.template(),
    local_heat: ti.template(), B: ti.i32, N: ti.i32, G: ti.i32, material_scale: ti.i32,
    base_radius: ti.f32, reference_mass: ti.f32, radius_factor: ti.f32,
    order_scale: ti.i32, order_energy_per_unit: ti.f32,
):
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] == 0:
            continue
        p = a[e]; q = b[e]
        valid = 1
        if p < 0 or p >= N or q < 0 or q >= N or p == q:
            valid = 0
        elif phase[p] != 1 or phase[q] != 1:
            valid = 0
        elif pid[p] != a_pid[e] or pid[q] != b_pid[e]:
            valid = 0
        elif _within_radius(
            p, q, pos_x, pos_y, material, G, material_scale,
            base_radius, reference_mass, radius_factor,
        ) == 0:
            valid = 0
        if valid == 0:
            J = ti.max(0, edge_order[e])
            if J > 0:
                heat = ti.cast(J, ti.f32) / ti.cast(order_scale, ti.f32) * ti.max(0.0, order_energy_per_unit)
                # Every edge reaching this second validation was valid at step start, so both
                # endpoint slots belong to the frozen active set even if one retired mid-step.
                local_heat[p] += 0.5 * heat
                local_heat[q] += 0.5 * heat
            alive[e] = 0; a[e] = -1; b[e] = -1
            a_pid[e] = 0; b_pid[e] = 0; edge_order[e] = 0; decay_credit[e] = 0.0


@ti.kernel
def enforce_anchor_capacity_to_local_heat_serial(
    alive: ti.template(), a: ti.template(), b: ti.template(), a_pid: ti.template(), b_pid: ti.template(),
    edge_order: ti.template(), decay_credit: ti.template(), phase: ti.template(), body_order: ti.template(),
    order_sum: ti.template(), local_heat: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), B: ti.i32,
    material_scale: ti.i32, order_scale: ti.i32, anchor_density: ti.i32,
    order_energy_per_unit: ti.f32,
):
    for ai in range(active_count[0]):
        order_sum[active_slots[ai]] = 0
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] != 0:
            p = a[e]; q = b[e]
            if phase[p] == 1 and phase[q] == 1:
                J = ti.max(0, edge_order[e])
                order_sum[p] += ti.cast(J, ti.i64)
                order_sum[q] += ti.cast(J, ti.i64)

    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] == 0:
            continue
        p = a[e]; q = b[e]
        old_j = ti.max(0, edge_order[e])
        new_j = old_j
        cap_p = _anchor_capacity_micro(body_order[p], anchor_density, order_scale, material_scale)
        cap_q = _anchor_capacity_micro(body_order[q], anchor_density, order_scale, material_scale)
        sum_p = ti.max(ti.i64(0), order_sum[p])
        sum_q = ti.max(ti.i64(0), order_sum[q])
        if sum_p > cap_p and sum_p > 0:
            new_j = ti.min(new_j, ti.cast(ti.cast(old_j, ti.i64) * cap_p // sum_p, ti.i32))
        if sum_q > cap_q and sum_q > 0:
            new_j = ti.min(new_j, ti.cast(ti.cast(old_j, ti.i64) * cap_q // sum_q, ti.i32))
        if new_j < old_j:
            lost = old_j - new_j
            heat = ti.cast(lost, ti.f32) / ti.cast(order_scale, ti.f32) * ti.max(0.0, order_energy_per_unit)
            local_heat[p] += 0.5 * heat
            local_heat[q] += 0.5 * heat
            if new_j > 0:
                decay_credit[e] *= ti.cast(new_j, ti.f32) / ti.cast(old_j, ti.f32)
                edge_order[e] = new_j
            else:
                alive[e] = 0; a[e] = -1; b[e] = -1
                a_pid[e] = 0; b_pid[e] = 0; edge_order[e] = 0; decay_credit[e] = 0.0

    # Leave order_sum as the exact post-shrink snapshot used by subsequent growth settlement.
    for ai in range(active_count[0]):
        order_sum[active_slots[ai]] = 0
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] != 0:
            p = a[e]; q = b[e]
            J = ti.max(0, edge_order[e])
            order_sum[p] += ti.cast(J, ti.i64)
            order_sum[q] += ti.cast(J, ti.i64)


@ti.kernel
def prepare_junction_growth_proposals(
    phase: ti.template(), pid: ti.template(), pos_x: ti.template(), pos_y: ti.template(), material: ti.template(),
    work_energy: ti.template(), affinity: ti.template(), target_slot: ti.template(), proposal_micro: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), G: ti.i32, material_scale: ti.i32,
    base_radius: ti.f32, reference_mass: ti.f32, radius_factor: ti.f32,
    order_scale: ti.i32, order_energy_per_unit: ti.f32, growth_loss_per_unit: ti.f32,
    growth_cap_fraction: ti.f32,
):
    cap_micro = ti.max(0, ti.cast(ti.floor(
        ti.max(0.0, ti.min(1.0, growth_cap_fraction)) * ti.cast(order_scale, ti.f32) + 1.0e-6
    ), ti.i32))
    unit_cost = ti.max(0.0, order_energy_per_unit + growth_loss_per_unit) / ti.cast(order_scale, ti.f32)
    gf = ti.cast(G, ti.f32)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        target_slot[p] = -1
        proposal_micro[p] = 0
        if phase[p] != 1:
            continue
        drive = ti.max(0.0, ti.tanh(affinity[p]))
        req = ti.cast(ti.floor(drive * ti.cast(cap_micro, ti.f32) + 1.0e-6), ti.i32)
        if req <= 0:
            continue

        best_q = -1
        best_d2 = ti.f32(1.0e30)
        best_pid = ti.i64(0x7FFFFFFFFFFFFFFF)
        for aj in range(active_count[0]):
            q = active_slots[aj]
            if q == p or phase[q] != 1:
                continue
            if _within_radius(
                p, q, pos_x, pos_y, material, G, material_scale,
                base_radius, reference_mass, radius_factor,
            ) == 0:
                continue
            dx = _torus_delta(pos_x[p], pos_x[q], gf)
            dy = _torus_delta(pos_y[p], pos_y[q], gf)
            d2 = dx * dx + dy * dy
            qpid = pid[q]
            if d2 < best_d2 - 1.0e-12 or (ti.abs(d2 - best_d2) <= 1.0e-12 and qpid < best_pid):
                best_q = q; best_d2 = d2; best_pid = qpid
        if best_q < 0:
            continue
        actual = req
        if unit_cost > 0.0:
            affordable = ti.cast(ti.floor(ti.max(0.0, work_energy[p]) / unit_cost + 1.0e-6), ti.i32)
            actual = ti.min(actual, affordable)
        if actual > 0:
            target_slot[p] = best_q
            proposal_micro[p] = actual


@ti.kernel
def accumulate_junction_growth_demand_serial(
    alive: ti.template(), a: ti.template(), b: ti.template(), a_pid: ti.template(), b_pid: ti.template(),
    edge_order: ti.template(), phase: ti.template(), pid: ti.template(),
    target_slot: ti.template(), proposal_micro: ti.template(), growth_demand: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), B: ti.i32, order_scale: ti.i32,
):
    for ai in range(active_count[0]):
        growth_demand[active_slots[ai]] = 0
    ti.loop_config(serialize=True)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] != 1:
            continue
        q = target_slot[p]
        if q < 0:
            continue
        if phase[q] != 1 or proposal_micro[p] <= 0:
            continue
        mutual = 0
        if target_slot[q] == p and proposal_micro[q] > 0:
            mutual = 1
        if mutual != 0 and pid[p] > pid[q]:
            continue
        req_q = 0
        if mutual != 0:
            req_q = proposal_micro[q]
        total_req = proposal_micro[p] + req_q
        edge = -1
        for e in range(B):
            if alive[e] != 0:
                same = (a[e] == p and b[e] == q and a_pid[e] == pid[p] and b_pid[e] == pid[q])
                rev = (a[e] == q and b[e] == p and a_pid[e] == pid[q] and b_pid[e] == pid[p])
                if same or rev:
                    edge = e
        current = 0
        if edge >= 0:
            current = ti.max(0, edge_order[edge])
        pair_req = ti.min(total_req, ti.max(0, order_scale - current))
        if pair_req > 0:
            growth_demand[p] += ti.cast(pair_req, ti.i64)
            growth_demand[q] += ti.cast(pair_req, ti.i64)


@ti.kernel
def commit_junction_growth_pairs_serial(
    alive: ti.template(), a: ti.template(), b: ti.template(), a_pid: ti.template(), b_pid: ti.template(),
    edge_order: ti.template(), decay_credit: ti.template(), capacity_blocked: ti.template(),
    phase: ti.template(), pid: ti.template(), body_order: ti.template(), work_energy: ti.template(),
    target_slot: ti.template(), proposal_micro: ti.template(), order_sum: ti.template(), growth_demand: ti.template(),
    local_heat: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), B: ti.i32,
    material_scale: ti.i32, order_scale: ti.i32, anchor_density: ti.i32,
    order_energy_per_unit: ti.f32, growth_loss_per_unit: ti.f32,
):
    unit_cost = ti.max(0.0, order_energy_per_unit + growth_loss_per_unit) / ti.cast(order_scale, ti.f32)
    ti.loop_config(serialize=True)
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] != 1:
            continue
        q = target_slot[p]
        if q < 0:
            continue
        if phase[q] != 1 or proposal_micro[p] <= 0:
            continue

        mutual = 0
        if target_slot[q] == p and proposal_micro[q] > 0:
            mutual = 1
        # A mutual unordered pair is committed exactly once, by the lower stable PID endpoint.
        # A one-sided proposal is committed by its sole proposer.
        if mutual != 0 and pid[p] > pid[q]:
            continue

        req_p = proposal_micro[p]
        req_q = 0
        if mutual != 0:
            req_q = proposal_micro[q]

        edge = -1
        for e in range(B):
            if alive[e] != 0:
                same = (a[e] == p and b[e] == q and a_pid[e] == pid[p] and b_pid[e] == pid[q])
                rev = (a[e] == q and b[e] == p and a_pid[e] == pid[q] and b_pid[e] == pid[p])
                if same or rev:
                    edge = e
        current = 0
        if edge >= 0:
            current = ti.max(0, edge_order[edge])
        remaining = ti.max(0, order_scale - current)
        if remaining <= 0:
            continue

        total_req = req_p + req_q
        pair_req = ti.min(total_req, remaining)
        total_alloc = pair_req
        cap_p = _anchor_capacity_micro(body_order[p], anchor_density, order_scale, material_scale)
        cap_q = _anchor_capacity_micro(body_order[q], anchor_density, order_scale, material_scale)
        avail_p = ti.max(ti.i64(0), cap_p - ti.max(ti.i64(0), order_sum[p]))
        avail_q = ti.max(ti.i64(0), cap_q - ti.max(ti.i64(0), order_sum[q]))
        demand_p = ti.max(ti.i64(0), growth_demand[p])
        demand_q = ti.max(ti.i64(0), growth_demand[q])
        if demand_p > avail_p and demand_p > 0:
            total_alloc = ti.min(total_alloc, ti.cast(ti.cast(pair_req, ti.i64) * avail_p // demand_p, ti.i32))
        if demand_q > avail_q and demand_q > 0:
            total_alloc = ti.min(total_alloc, ti.cast(ti.cast(pair_req, ti.i64) * avail_q // demand_q, ti.i32))
        if total_alloc <= 0:
            continue

        alloc_p = total_alloc
        alloc_q = 0
        if mutual != 0:
            total64 = ti.cast(total_req, ti.i64)
            alloc64 = ti.cast(total_alloc, ti.i64)
            num_p = ti.cast(req_p, ti.i64) * alloc64
            num_q = ti.cast(req_q, ti.i64) * alloc64
            alloc_p = ti.cast(num_p // total64, ti.i32)
            alloc_q = ti.cast(num_q // total64, ti.i32)
            leftover = total_alloc - alloc_p - alloc_q
            if leftover > 0:
                frac_p = num_p % total64
                frac_q = num_q % total64
                if frac_p > frac_q or (frac_p == frac_q and pid[p] < pid[q]):
                    alloc_p += 1
                else:
                    alloc_q += 1
        if edge < 0:
            for e in range(B):
                if edge < 0 and alive[e] == 0:
                    edge = e
            if edge < 0:
                capacity_blocked[0] = 1
                continue
            alive[edge] = 1
            # Canonical endpoint storage by PID; edge slot has no scientific identity.
            if pid[p] < pid[q]:
                a[edge] = p; b[edge] = q; a_pid[edge] = pid[p]; b_pid[edge] = pid[q]
            else:
                a[edge] = q; b[edge] = p; a_pid[edge] = pid[q]; b_pid[edge] = pid[p]
            edge_order[edge] = 0
            decay_credit[edge] = 0.0

        if total_alloc > 0:
            pay_p = ti.cast(alloc_p, ti.f32) * unit_cost
            pay_q = ti.cast(alloc_q, ti.f32) * unit_cost
            work_energy[p] -= pay_p
            if mutual != 0:
                work_energy[q] -= pay_q
            edge_order[edge] += alloc_p + alloc_q
            loss_scale = ti.max(0.0, growth_loss_per_unit) / ti.cast(order_scale, ti.f32)
            local_heat[p] += ti.cast(alloc_p, ti.f32) * loss_scale
            if mutual != 0:
                local_heat[q] += ti.cast(alloc_q, ti.f32) * loss_scale


@ti.kernel
def recompute_strength_sum_serial(
    alive: ti.template(), a: ti.template(), b: ti.template(), edge_order: ti.template(),
    phase: ti.template(), strength_sum: ti.template(), order_sum: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
    B: ti.i32, order_scale: ti.i32,
):
    for ai in range(active_count[0]):
        p = active_slots[ai]
        strength_sum[p] = 0.0
        order_sum[p] = 0
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] != 0:
            p = a[e]; q = b[e]
            if phase[p] == 1 and phase[q] == 1:
                s = ti.cast(ti.max(0, edge_order[e]), ti.f32) / ti.cast(order_scale, ti.f32)
                strength_sum[p] += s
                strength_sum[q] += s
                order_sum[p] += ti.cast(ti.max(0, edge_order[e]), ti.i64)
                order_sum[q] += ti.cast(ti.max(0, edge_order[e]), ti.i64)


@ti.kernel
def clear_surface_without_conductance(
    phase: ti.template(), surface: ti.template(), strength_sum: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), C: ti.i32,
):
    for ai in range(active_count[0]):
        p = active_slots[ai]
        if phase[p] != 1 or strength_sum[p] <= 0.0:
            for c in range(C):
                surface[p, c] = 0.0


@ti.kernel
def pay_and_store_junction_signal(
    phase: ti.template(), work_energy: ti.template(), request: ti.template(),
    surface: ti.template(), strength_sum: ti.template(), local_heat: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), C: ti.i32,
    signal_scale: ti.f32, cost_per_unit: ti.f32,
):
    for ai in range(active_count[0]):
        p = active_slots[ai]
        for c in range(C):
            surface[p, c] = 0.0
        if phase[p] != 1:
            continue
        conductance = ti.max(0.0, strength_sum[p])
        if conductance <= 0.0:
            continue
        total_amp = 0.0
        for c in range(C):
            total_amp += ti.abs(ti.tanh(request[p, c]) * signal_scale)
        wanted_cost = ti.max(0.0, cost_per_unit) * conductance * total_amp
        available = ti.max(0.0, work_energy[p])
        scale = 1.0
        if wanted_cost > available and wanted_cost > 0.0:
            scale = available / wanted_cost
        for c in range(C):
            surface[p, c] = ti.tanh(request[p, c]) * signal_scale * scale
        paid = wanted_cost * scale
        work_energy[p] = available - paid
        local_heat[p] += paid
