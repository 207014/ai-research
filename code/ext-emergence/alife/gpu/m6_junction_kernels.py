"""M6 persistent junction mechanics, transport and one-sided attachment.

A junction is a paid physical interface. No species/group/consent relation exists here.
"""
import taichi as ti

from .m6_geometry import body_radius_from_material as _body_radius
from .m6_geometry import torus_delta as _torus_delta


@ti.func
def _has_junction_neighbor(
    p: ti.i32,
    q: ti.i32,
    degree: ti.template(),
    offset: ti.template(),
    adj_other: ti.template(),
) -> ti.i32:
    found = 0
    for kk in range(offset[p], offset[p] + degree[p]):
        if adj_other[kk] == q:
            found = 1
    return found


@ti.func
def _pair_payment(
    cost: ti.f32,
    support_a: ti.f32,
    support_b: ti.f32,
    energy_a: ti.f32,
    energy_b: ti.f32,
):
    """Symmetric intended shares with deterministic cross-cover of shortfalls."""
    pa = 0.0
    pb = 0.0
    ok = 0
    c = ti.max(0.0, cost)
    sa = ti.max(0.0, support_a)
    sb = ti.max(0.0, support_b)
    ea = ti.max(0.0, energy_a)
    eb = ti.max(0.0, energy_b)
    support_sum = sa + sb
    if c <= 0.0:
        ok = 1
    elif support_sum > 0.0 and ea + eb + 1.0e-8 >= c:
        want_a = c * sa / support_sum
        want_b = c - want_a
        pa = ti.min(ea, want_a)
        pb = ti.min(eb, want_b)
        missing = c - pa - pb
        if missing > 0.0:
            extra_a = ti.min(ti.max(0.0, ea - pa), missing)
            pa += extra_a
            missing -= extra_a
        if missing > 0.0:
            extra_b = ti.min(ti.max(0.0, eb - pb), missing)
            pb += extra_b
            missing -= extra_b
        if missing <= 1.0e-7:
            ok = 1
    return pa, pb, ok


@ti.func
def _pair_partial_payment(
    cost: ti.f32,
    support_a: ti.f32,
    support_b: ti.f32,
    energy_a: ti.f32,
    energy_b: ti.f32,
):
    """Pay as much of an existing interface's upkeep as physically available.

    Intended shares follow current support; unused energy at either endpoint can cross-cover
    the other's shortfall. Unlike creation, maintenance never has an all-or-nothing gate.
    """
    pa = 0.0
    pb = 0.0
    c = ti.max(0.0, cost)
    sa = ti.max(0.0, support_a)
    sb = ti.max(0.0, support_b)
    ea = ti.max(0.0, energy_a)
    eb = ti.max(0.0, energy_b)
    support_sum = sa + sb
    if c > 0.0 and support_sum > 0.0:
        want_a = c * sa / support_sum
        want_b = c - want_a
        pa = ti.min(ea, want_a)
        pb = ti.min(eb, want_b)
        missing = c - pa - pb
        if missing > 0.0:
            extra_a = ti.min(ti.max(0.0, ea - pa), missing)
            pa += extra_a
            missing -= extra_a
        if missing > 0.0:
            extra_b = ti.min(ti.max(0.0, eb - pb), missing)
            pb += extra_b
    return pa, pb


@ti.kernel
def rebuild_junction_index(
    alive: ti.template(),
    edge_a: ti.template(),
    edge_b: ti.template(),
    phase: ti.template(),
    degree: ti.template(),
    offset: ti.template(),
    cursor: ti.template(),
    adj_edge: ti.template(),
    adj_other: ti.template(),
    free_list: ti.template(),
    free_count: ti.template(),
    active_slots: ti.template(),
    active_count: ti.template(),
    B: ti.i32,
    N: ti.i32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        degree[p] = 0

    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] != 0:
            a = edge_a[e]
            b = edge_b[e]
            if a >= 0 and a < N and b >= 0 and b < N and phase[a] == 1 and phase[b] == 1:
                degree[a] += 1
                degree[b] += 1

    total = 0
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        offset[p] = total
        cursor[p] = total
        total += degree[p]

    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] != 0:
            a = edge_a[e]
            b = edge_b[e]
            if a >= 0 and a < N and b >= 0 and b < N and phase[a] == 1 and phase[b] == 1:
                ka = cursor[a]
                kb = cursor[b]
                adj_edge[ka] = e
                adj_other[ka] = b
                adj_edge[kb] = e
                adj_other[kb] = a
                cursor[a] = ka + 1
                cursor[b] = kb + 1

    nfree = 0
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] == 0:
            free_list[nfree] = e
            nfree += 1
    free_count[0] = nfree


@ti.kernel
def create_junctions_from_candidates_serial(
    candidate_count: ti.template(),
    candidate_a: ti.template(),
    candidate_b: ti.template(),
    candidate_distance: ti.template(),
    phase: ti.template(),
    material: ti.template(),
    work_energy: ti.template(),
    affinity: ti.template(),
    surface_work: ti.template(),
    interface_state: ti.template(),
    alive: ti.template(),
    edge_a: ti.template(),
    edge_b: ti.template(),
    strength: ti.template(),
    permeability: ti.template(),
    rest_length: ti.template(),
    last_energy_flow: ti.template(),
    desired_material_flow: ti.template(),
    actual_material_flow: ti.template(),
    junction_degree: ti.template(),
    junction_offset: ti.template(),
    junction_adj_other: ti.template(),
    free_list: ti.template(),
    free_count: ti.template(),
    capacity_blocked: ti.template(),
    explicit_energy_dissipated: ti.template(),
    material_scale: ti.i32,
    base_radius: ti.f32,
    reference_mass: ti.f32,
    create_cost: ti.f32,
):
    available_edges = free_count[0]
    used = 0
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for ce in range(candidate_count[0]):
        p = candidate_a[ce]
        q = candidate_b[ce]
        if p < 0 or q < 0 or phase[p] == 0 or phase[q] == 0:
            continue
        rp = _body_radius(material, p, material_scale, base_radius, reference_mass)
        rq = _body_radius(material, q, material_scale, base_radius, reference_mass)
        if rp <= 0.0 or rq <= 0.0:
            continue
        if _has_junction_neighbor(p, q, junction_degree, junction_offset, junction_adj_other) != 0:
            continue

        attach_drive = (
            affinity[p] + affinity[q]
            + surface_work[p] + surface_work[q]
            - interface_state[p] - interface_state[q]
        )
        if attach_drive <= 0.0:
            continue

        support_p = 0.0
        support_q = 0.0
        if (phase[p] == 1):
            support_p = ti.max(0.0, affinity[p] + surface_work[p])
        if (phase[q] == 1):
            support_q = ti.max(0.0, affinity[q] + surface_work[q])
        if support_p + support_q <= 0.0:
            continue

        edge_strength = ti.max(0.0, ti.min(1.0, attach_drive))
        cost = ti.max(0.0, create_cost) * edge_strength
        ep = work_energy[p] if (phase[p] == 1) else 0.0
        eq = work_energy[q] if (phase[q] == 1) else 0.0
        pay_p, pay_q, ok = _pair_payment(cost, support_p, support_q, ep, eq)
        if ok == 0:
            continue
        if used >= available_edges:
            capacity_blocked[0] += 1
            continue

        e = free_list[used]
        used += 1
        dist = candidate_distance[ce]
        opening = surface_work[p] + surface_work[q] - interface_state[p] - interface_state[q] + edge_strength
        perm = 1.0 / (1.0 + ti.exp(-4.0 * opening))
        target = ti.max(0.05, (rp + rq) * (1.0 - 0.5 * perm))

        alive[e] = 1
        edge_a[e] = p
        edge_b[e] = q
        strength[e] = edge_strength
        permeability[e] = perm
        rest_length[e] = ti.min(dist, target)
        last_energy_flow[e] = 0.0
        for k in ti.static(range(4)):
            desired_material_flow[e, k] = 0
            actual_material_flow[e, k] = 0
        if (phase[p] == 1):
            work_energy[p] -= pay_p
        if (phase[q] == 1):
            work_energy[q] -= pay_q
        diss += ti.cast(pay_p + pay_q, ti.f64)
    free_count[0] = available_edges - used
    explicit_energy_dissipated[None] += diss


@ti.kernel
def update_prune_and_pay_junctions_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    material: ti.template(),
    work_energy: ti.template(),
    affinity: ti.template(),
    surface_work: ti.template(),
    interface_state: ti.template(),
    alive: ti.template(),
    edge_a: ti.template(),
    edge_b: ti.template(),
    strength: ti.template(),
    permeability: ti.template(),
    rest_length: ti.template(),
    last_energy_flow: ti.template(),
    explicit_energy_dissipated: ti.template(),
    B: ti.i32,
    G: ti.f32,
    material_scale: ti.i32,
    base_radius: ti.f32,
    reference_mass: ti.f32,
    break_distance_factor: ti.f32,
    maintenance_cost: ti.f32,
    conductance_bonus: ti.f32,
):
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] == 0:
            continue
        a = edge_a[e]
        b = edge_b[e]
        remove = 0
        if a < 0 or b < 0 or phase[a] == 0 or phase[b] == 0:
            remove = 1
        else:
            ra = _body_radius(material, a, material_scale, base_radius, reference_mass)
            rb = _body_radius(material, b, material_scale, base_radius, reference_mass)
            dx = _torus_delta(pos_x[a], pos_x[b], G)
            dy = _torus_delta(pos_y[a], pos_y[b], G)
            dist = ti.sqrt(ti.max(dx * dx + dy * dy, 1.0e-12))
            if dist > ti.max(1.0e-6, break_distance_factor * (ra + rb)):
                remove = 1
            attach_drive = (
                affinity[a] + affinity[b]
                + surface_work[a] + surface_work[b]
                - interface_state[a] - interface_state[b]
            )
            if remove == 0:
                # Existing adhesion changes continuously with the current local drive.
                # Positive drive asymptotically strengthens an edge; negative drive weakens
                # it.  There is no sign-crossing "instant detach" life-rule.
                s = ti.max(0.0, ti.min(1.0, strength[e]))
                if attach_drive >= 0.0:
                    s = 1.0 - (1.0 - s) * ti.exp(-attach_drive)
                else:
                    s *= ti.exp(attach_drive)

                support_a = ti.max(0.0, affinity[a] + surface_work[a]) if (phase[a] == 1) else 0.0
                support_b = ti.max(0.0, affinity[b] + surface_work[b]) if (phase[b] == 1) else 0.0
                cost = ti.max(0.0, maintenance_cost) * s
                ea = work_energy[a] if (phase[a] == 1) else 0.0
                eb = work_energy[b] if (phase[b] == 1) else 0.0
                pay_a, pay_b = _pair_partial_payment(cost, support_a, support_b, ea, eb)
                if (phase[a] == 1):
                    work_energy[a] -= pay_a
                if (phase[b] == 1):
                    work_energy[b] -= pay_b
                paid = pay_a + pay_b
                diss += ti.cast(paid, ti.f64)

                # Under-maintained edges lose strength continuously instead of disappearing
                # because a binary payment gate failed. Full non-payment multiplies strength
                # by exp(-1) this step; subsequent physics decides whether it survives.
                if cost > 0.0:
                    shortfall = ti.max(0.0, ti.min(1.0, (cost - paid) / cost))
                    s *= ti.exp(-shortfall)
                strength[e] = s

                # Numerical cleanup only: below this the edge is below f32/useful mechanical
                # resolution. This is not a biological viability threshold.
                if s <= 1.0e-6:
                    remove = 1
                else:
                    opening = (
                        surface_work[a] + surface_work[b]
                        - interface_state[a] - interface_state[b]
                        + ti.max(0.0, conductance_bonus) * s
                    )
                    perm = 1.0 / (1.0 + ti.exp(-4.0 * opening))
                    permeability[e] = perm
                    rest_length[e] = ti.max(0.05, (ra + rb) * (1.0 - 0.5 * perm))
        if remove != 0:
            alive[e] = 0
            edge_a[e] = -1
            edge_b[e] = -1
            strength[e] = 0.0
            permeability[e] = 0.0
            rest_length[e] = 0.0
            last_energy_flow[e] = 0.0
    explicit_energy_dissipated[None] += diss


@ti.kernel
def compute_junction_inputs_and_desired_material(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    surface_signal: ti.template(),
    material_potential: ti.template(),
    alive: ti.template(),
    edge_a: ti.template(),
    edge_b: ti.template(),
    strength: ti.template(),
    permeability: ti.template(),
    rest_length: ti.template(),
    desired_material_flow: ti.template(),
    junction_signal_sum: ti.template(),
    junction_load_sum: ti.template(),
    force_x: ti.template(),
    force_y: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    B: ti.i32,
    G: ti.f32,
    material_scale: ti.i32,
    spring_k: ti.f32,
    material_flux_k: ti.f32,
    material_flux_cap_mass: ti.f32,
    conductance_bonus: ti.f32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        junction_signal_sum[p] = 0.0
        junction_load_sum[p] = 0.0
        force_x[p] = 0.0
        force_y[p] = 0.0
    cap_micro = ti.max(0, ti.cast(ti.floor(material_flux_cap_mass * ti.cast(material_scale, ti.f32) + 1.0e-6), ti.i32))
    ti.loop_config(serialize=True)
    for e in range(B):
        for k in ti.static(range(4)):
            desired_material_flow[e, k] = 0
        if alive[e] == 0:
            continue
        a = edge_a[e]
        b = edge_b[e]
        if a < 0 or b < 0 or phase[a] == 0 or phase[b] == 0:
            continue
        s = ti.max(0.0, strength[e])
        perm = ti.max(0.0, ti.min(1.0, permeability[e]))
        dx = _torus_delta(pos_x[b], pos_x[a], G)
        dy = _torus_delta(pos_y[b], pos_y[a], G)
        dist = ti.sqrt(ti.max(dx * dx + dy * dy, 1.0e-12))
        extension = dist - rest_length[e]
        fmag = ti.max(0.0, spring_k) * s * extension
        fx = fmag * dx / dist
        fy = fmag * dy / dist
        force_x[a] += fx
        force_y[a] += fy
        force_x[b] -= fx
        force_y[b] -= fy
        junction_load_sum[a] += ti.abs(fmag)
        junction_load_sum[b] += ti.abs(fmag)
        junction_signal_sum[a] += s * surface_signal[b]
        junction_signal_sum[b] += s * surface_signal[a]

        conductance = perm * (1.0 + ti.max(0.0, conductance_bonus) * s)
        for k in ti.static(range(4)):
            raw_mass = ti.max(-material_flux_cap_mass, ti.min(
                material_flux_cap_mass,
                material_flux_k * conductance * (material_potential[a, k] - material_potential[b, k]),
            ))
            micro = ti.cast(ti.floor(ti.abs(raw_mass) * ti.cast(material_scale, ti.f32) + 1.0e-6), ti.i32)
            if micro > cap_micro:
                micro = cap_micro
            desired_material_flow[e, k] = micro if raw_mass >= 0.0 else -micro


@ti.kernel
def add_junction_donor_demand_serial(
    alive: ti.template(),
    edge_a: ti.template(),
    edge_b: ti.template(),
    desired_flow: ti.template(),
    donor_demand: ti.template(),
    B: ti.i32,
):
    """Add to a demand field already populated by direct contacts, if any."""
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] == 0:
            continue
        a = edge_a[e]
        b = edge_b[e]
        if a < 0 or b < 0:
            continue
        for k in ti.static(range(4)):
            d = desired_flow[e, k]
            if d > 0:
                donor_demand[a, k] += d
            elif d < 0:
                donor_demand[b, k] += -d


@ti.kernel
def scale_junction_material_flows(
    alive: ti.template(),
    edge_a: ti.template(),
    edge_b: ti.template(),
    desired_flow: ti.template(),
    actual_flow: ti.template(),
    total_donor_demand: ti.template(),
    material: ti.template(),
    B: ti.i32,
):
    for e in range(B):
        for k in ti.static(range(4)):
            actual_flow[e, k] = 0
        if alive[e] == 0:
            continue
        a = edge_a[e]
        b = edge_b[e]
        if a < 0 or b < 0:
            continue
        for k in ti.static(range(4)):
            d = desired_flow[e, k]
            if d > 0:
                demand = total_donor_demand[a, k]
                available = material[a, k]
                if demand <= available:
                    actual_flow[e, k] = d
                elif demand > 0 and available > 0:
                    actual_flow[e, k] = ti.cast(
                        (ti.cast(d, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(demand, ti.i64), ti.i32
                    )
            elif d < 0:
                mag = -d
                demand = total_donor_demand[b, k]
                available = material[b, k]
                if demand <= available:
                    actual_flow[e, k] = d
                elif demand > 0 and available > 0:
                    scaled = ti.cast(
                        (ti.cast(mag, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(demand, ti.i64), ti.i32
                    )
                    actual_flow[e, k] = -scaled


@ti.kernel
def commit_junction_material_flows_serial(
    alive: ti.template(),
    edge_a: ti.template(),
    edge_b: ti.template(),
    actual_flow: ti.template(),
    material: ti.template(),
    last_material_flow: ti.template(),
    B: ti.i32,
):
    ti.loop_config(serialize=True)
    for e in range(B):
        if alive[e] == 0:
            continue
        a = edge_a[e]
        b = edge_b[e]
        if a < 0 or b < 0:
            continue
        for k in ti.static(range(4)):
            j = actual_flow[e, k]
            if j > 0:
                moved = ti.min(j, material[a, k])
                material[a, k] -= moved
                material[b, k] += moved
                last_material_flow[a, k] -= moved
                last_material_flow[b, k] += moved
            elif j < 0:
                moved = ti.min(-j, material[b, k])
                material[b, k] -= moved
                material[a, k] += moved
                last_material_flow[b, k] -= moved
                last_material_flow[a, k] += moved


@ti.kernel
def junction_energy_flux_serial(
    alive: ti.template(),
    edge_a: ti.template(),
    edge_b: ti.template(),
    strength: ti.template(),
    permeability: ti.template(),
    last_energy_flow: ti.template(),
    phase: ti.template(),
    work_energy: ti.template(),
    energy_potential: ti.template(),
    last_net_flow: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    B: ti.i32,
    flux_k: ti.f32,
    flux_max: ti.f32,
    flux_loss: ti.f32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        last_net_flow[p] = 0.0
    diss = ti.f64(0.0)
    ti.loop_config(serialize=True)
    for e in range(B):
        last_energy_flow[e] = 0.0
        if alive[e] == 0:
            continue
        a = edge_a[e]
        b = edge_b[e]
        if a < 0 or b < 0 or phase[a] == 0 or phase[b] == 0:
            continue
        conductance = ti.max(0.0, strength[e]) * ti.max(0.0, ti.min(1.0, permeability[e]))
        raw = flux_k * conductance * (energy_potential[a] - energy_potential[b])
        if raw > 0.0:
            send = ti.min(ti.max(0.0, flux_max), raw)
            send = ti.min(send, ti.max(0.0, work_energy[a]))
            received = send * (1.0 - ti.max(0.0, ti.min(1.0, flux_loss)))
            work_energy[a] -= send
            work_energy[b] += received
            last_net_flow[a] -= send
            last_net_flow[b] += received
            last_energy_flow[e] = send
            diss += ti.cast(send - received, ti.f64)
        elif raw < 0.0:
            send = ti.min(ti.max(0.0, flux_max), -raw)
            send = ti.min(send, ti.max(0.0, work_energy[b]))
            received = send * (1.0 - ti.max(0.0, ti.min(1.0, flux_loss)))
            work_energy[b] -= send
            work_energy[a] += received
            last_net_flow[b] -= send
            last_net_flow[a] += received
            last_energy_flow[e] = -send
            diss += ti.cast(send - received, ti.f64)
    explicit_energy_dissipated[None] += diss
