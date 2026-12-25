"""M6 variable-radius contact interfaces and conserved body-to-body material flow."""

import taichi as ti

from .m6_geometry import torus_delta as _torus_delta


@ti.kernel
def prepare_interface_physics_and_pay(
    phase: ti.template(),
    work_energy: ti.template(),
    interface_barrier_action: ti.template(),
    surface_work: ti.template(),
    material_potential: ti.template(),
    junction_energy_potential: ti.template(),
    fragment_potential: ti.template(),
    fragment_permeability: ti.template(),
    interface_state: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    barrier_base: ti.f32,
    barrier_work_scale: ti.f32,
    barrier_cost_per_unit: ti.f32,
    surface_work_cost_per_unit: ti.f32,
    material_potential_cost_per_unit: ti.f32,
    junction_energy_potential_cost_per_unit: ti.f32,
    fragment_potential_cost_per_unit: ti.f32,
    fragment_permeability_cost_per_unit: ti.f32,
):
    diss = ti.f64(0.0)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] == 1:
            barrier_extra = ti.max(0.0, interface_barrier_action[p]) * ti.max(0.0, barrier_work_scale)
            sw = ti.max(0.0, surface_work[p])
            mu_abs = 0.0
            for k in ti.static(range(4)):
                mu_abs += ti.abs(material_potential[p, k])
            e_mu_abs = ti.abs(junction_energy_potential[p])
            frag_mu_abs = ti.abs(fragment_potential[p])
            # E6 freezes hereditary permeability as a non-negative conductance factor.
            # Negative genome output means "closed" rather than a second resistance mechanism.
            frag_perm = ti.max(0.0, fragment_permeability[p])
            requested_cost = (
                barrier_extra * ti.max(0.0, barrier_cost_per_unit)
                + sw * ti.max(0.0, surface_work_cost_per_unit)
                + mu_abs * ti.max(0.0, material_potential_cost_per_unit)
                + e_mu_abs * ti.max(0.0, junction_energy_potential_cost_per_unit)
                + frag_mu_abs * ti.max(0.0, fragment_potential_cost_per_unit)
                + frag_perm * ti.max(0.0, fragment_permeability_cost_per_unit)
            )
            scale = 1.0
            available = ti.max(0.0, work_energy[p])
            if requested_cost > available and requested_cost > 0.0:
                scale = available / requested_cost
            barrier_extra *= scale
            sw *= scale
            for k in ti.static(range(4)):
                material_potential[p, k] *= scale
            junction_energy_potential[p] *= scale
            fragment_potential[p] *= scale
            fragment_permeability[p] = frag_perm * scale
            actual_cost = requested_cost * scale
            work_energy[p] -= actual_cost
            interface_barrier_action[p] = barrier_extra
            surface_work[p] = sw
            interface_state[p] = ti.max(0.0, barrier_base + barrier_extra)
            diss += ti.cast(actual_cost, ti.f64)
        else:
            interface_barrier_action[p] = 0.0
            surface_work[p] = 0.0
            interface_state[p] = 0.0
            for k in ti.static(range(4)):
                material_potential[p, k] = 0.0
            junction_energy_potential[p] = 0.0
            fragment_potential[p] = 0.0
            fragment_permeability[p] = 0.0
    explicit_energy_dissipated[None] += diss


@ti.kernel
def prefix_contact_offsets_serial(
    pair_count: ti.template(),
    pair_offset: ti.template(),
    contact_count: ti.template(),
    capacity_blocked: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    CMAX: ti.i32,
):
    total = 0
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        pair_offset[p] = total
        total += pair_count[p]
    pair_offset[N] = total
    if total > CMAX:
        capacity_blocked[0] += total - CMAX
    contact_count[0] = ti.min(total, CMAX)


@ti.func
def _pair_in_contact(
    p: ti.i32, q: ti.i32,
    pos_x: ti.template(), pos_y: ti.template(), body_radius: ti.template(),
    G: ti.f32, extra: ti.f32,
) -> ti.i32:
    hit = 0
    rp = body_radius[p]
    rq = body_radius[q]
    if rp > 0.0 and rq > 0.0:
        dx = _torus_delta(pos_x[p], pos_x[q], G)
        dy = _torus_delta(pos_y[p], pos_y[q], G)
        d = rp + rq + ti.max(0.0, extra)
        if dx * dx + dy * dy <= d * d:
            hit = 1
    return hit


@ti.kernel
def count_contact_pairs_spatial(
    pos_x: ti.template(), pos_y: ti.template(), body_radius: ti.template(),
    max_body_radius: ti.template(), unit_cell: ti.template(),
    cell_count: ti.template(), cell_offset: ti.template(), members: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(),
    pair_count: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32, G: ti.i32, contact_padding: ti.f32,
):
    gf = ti.cast(G, ti.f32)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        local_pairs = 0
        rp = body_radius[p]
        cid = unit_cell[p]
        if rp > 0.0 and cid >= 0:
            # A cell k indices away can approach to k-1 world units. floor(D)+1 is therefore
            # the exact conservative cell span, including equality at integer distances.
            max_d = rp + max_body_radius[0] + ti.max(0.0, contact_padding)
            span = ti.cast(ti.floor(max_d), ti.i32) + 1
            cx = cid % G
            cy = cid // G
            if 2 * span + 1 >= G:
                for oi in range(occupied_count[0]):
                    ncid = occupied_cells[oi]
                    for kk in range(cell_offset[ncid], cell_offset[ncid] + cell_count[ncid]):
                        q = members[kk]
                        if q > p and _pair_in_contact(p, q, pos_x, pos_y, body_radius, gf, contact_padding) != 0:
                            local_pairs += 1
            else:
                for oy in range(-span, span + 1):
                    for ox in range(-span, span + 1):
                        nx = (cx + ox + G) % G
                        ny = (cy + oy + G) % G
                        ncid = ny * G + nx
                        for kk in range(cell_offset[ncid], cell_offset[ncid] + cell_count[ncid]):
                            q = members[kk]
                            if q > p and _pair_in_contact(p, q, pos_x, pos_y, body_radius, gf, contact_padding) != 0:
                                local_pairs += 1
        pair_count[p] = local_pairs


@ti.kernel
def fill_contact_pairs_spatial(
    pos_x: ti.template(), pos_y: ti.template(), body_radius: ti.template(),
    max_body_radius: ti.template(), unit_cell: ti.template(),
    cell_count: ti.template(), cell_offset: ti.template(), members: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(),
    pair_count: ti.template(), pair_offset: ti.template(),
    contact_a: ti.template(), contact_b: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32, CMAX: ti.i32, G: ti.i32, contact_padding: ti.f32,
):
    gf = ti.cast(G, ti.f32)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        local_index = 0
        rp = body_radius[p]
        cid = unit_cell[p]
        if rp > 0.0 and cid >= 0:
            max_d = rp + max_body_radius[0] + ti.max(0.0, contact_padding)
            span = ti.cast(ti.floor(max_d), ti.i32) + 1
            cx = cid % G
            cy = cid // G
            if 2 * span + 1 >= G:
                for oi in range(occupied_count[0]):
                    ncid = occupied_cells[oi]
                    for kk in range(cell_offset[ncid], cell_offset[ncid] + cell_count[ncid]):
                        q = members[kk]
                        if q > p and _pair_in_contact(p, q, pos_x, pos_y, body_radius, gf, contact_padding) != 0:
                            e = pair_offset[p] + local_index
                            local_index += 1
                            if e < CMAX:
                                contact_a[e] = p
                                contact_b[e] = q
            else:
                for oy in range(-span, span + 1):
                    for ox in range(-span, span + 1):
                        nx = (cx + ox + G) % G
                        ny = (cy + oy + G) % G
                        ncid = ny * G + nx
                        for kk in range(cell_offset[ncid], cell_offset[ncid] + cell_count[ncid]):
                            q = members[kk]
                            if q > p and _pair_in_contact(p, q, pos_x, pos_y, body_radius, gf, contact_padding) != 0:
                                e = pair_offset[p] + local_index
                                local_index += 1
                                if e < CMAX:
                                    contact_a[e] = p
                                    contact_b[e] = q


@ti.kernel
def sort_pair_segments_by_b(
    pair_count: ti.template(), pair_offset: ti.template(),
    contact_a: ti.template(), contact_b: ti.template(), active_slots: ti.template(), active_count: ti.template(), N: ti.i32, CMAX: ti.i32,
):
    """Restore historical p-major/q-ascending pair order after spatial discovery."""
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        start = pair_offset[p]
        end = ti.min(CMAX, start + pair_count[p])
        if start < CMAX:
            for i in range(start + 1, end):
                qb = contact_b[i]
                j = i - 1
                while j >= start and contact_b[j] > qb:
                    contact_b[j + 1] = contact_b[j]
                    contact_a[j + 1] = contact_a[j]
                    j -= 1
                contact_b[j + 1] = qb
                contact_a[j + 1] = p


@ti.kernel
def rebuild_contact_adjacency_serial(
    contact_count: ti.template(), contact_a: ti.template(), contact_b: ti.template(),
    neighbor_count: ti.template(), neighbor_offset: ti.template(), neighbor_cursor: ti.template(),
    neighbors: ti.template(), active_slots: ti.template(), active_count: ti.template(), N: ti.i32, CMAX: ti.i32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        neighbor_count[p] = 0
    ti.loop_config(serialize=True)
    for e in range(contact_count[0]):
        a = contact_a[e]
        b = contact_b[e]
        if a >= 0 and b >= 0:
            neighbor_count[a] += 1
            neighbor_count[b] += 1
    total = 0
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        neighbor_offset[p] = total
        neighbor_cursor[p] = total
        total += neighbor_count[p]
    # Pair list is p-major/q-ascending. Appending both endpoints in that order yields each
    # body's adjacency in global q-ascending order: lower-q edges arrive first, then p's own
    # q>p segment. This preserves the old floating accumulation order exactly.
    ti.loop_config(serialize=True)
    for e in range(contact_count[0]):
        a = contact_a[e]
        b = contact_b[e]
        if a >= 0 and b >= 0:
            ka = neighbor_cursor[a]
            kb = neighbor_cursor[b]
            neighbors[ka] = b
            neighbors[kb] = a
            neighbor_cursor[a] = ka + 1
            neighbor_cursor[b] = kb + 1


@ti.kernel
def compute_contact_inputs_from_adjacency(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(),
    surface_signal: ti.template(), interface_state: ti.template(), surface_work: ti.template(),
    contact_pressure: ti.template(), contact_signal_sum: ti.template(),
    contact_force_x: ti.template(), contact_force_y: ti.template(),
    body_radius: ti.template(), neighbor_count: ti.template(), neighbor_offset: ti.template(), neighbors: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32, G: ti.f32, contact_padding: ti.f32, repulsion_k: ti.f32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        pressure_sum = 0.0
        signal_sum = 0.0
        force_x_sum = 0.0
        force_y_sum = 0.0
        if phase[p] != 0 and body_radius[p] > 0.0:
            rp = body_radius[p]
            for kk in range(neighbor_offset[p], neighbor_offset[p] + neighbor_count[p]):
                q = neighbors[kk]
                rq = body_radius[q]
                dx = _torus_delta(pos_x[p], pos_x[q], G)
                dy = _torus_delta(pos_y[p], pos_y[q], G)
                d2 = dx * dx + dy * dy
                contact_dist = rp + rq + ti.max(0.0, contact_padding)
                dist = ti.sqrt(ti.max(d2, 1.0e-12))
                if d2 < 1.0e-12:
                    dx = 1.0 if p < q else -1.0
                    dy = 0.0
                    dist = 1.0
                overlap = ti.max(0.0, rp + rq - ti.sqrt(ti.max(d2, 0.0)))
                proximity = ti.max(0.0, 1.0 - dist / ti.max(contact_dist, 1.0e-6))
                opening = surface_work[p] + surface_work[q] - interface_state[p] - interface_state[q]
                permeability = 1.0 / (1.0 + ti.exp(-4.0 * opening))
                pressure_sum += overlap
                signal_sum += surface_signal[q] * proximity
                if overlap > 0.0:
                    mag = ti.max(0.0, repulsion_k) * overlap * (1.0 - permeability)
                    force_x_sum += mag * dx / dist
                    force_y_sum += mag * dy / dist
        contact_pressure[p] = pressure_sum
        contact_signal_sum[p] = signal_sum
        contact_force_x[p] = force_x_sum
        contact_force_y[p] = force_y_sum


@ti.kernel
def compute_contact_pair_properties(
    contact_count: ti.template(), contact_a: ti.template(), contact_b: ti.template(),
    pos_x: ti.template(), pos_y: ti.template(), body_radius: ti.template(),
    surface_work: ti.template(), interface_state: ti.template(), material_potential: ti.template(),
    contact_distance: ti.template(), contact_overlap: ti.template(), contact_permeability: ti.template(),
    desired_material_flow: ti.template(), CMAX: ti.i32, G: ti.f32,
    material_scale: ti.i32, material_flux_k: ti.f32, material_flux_cap_mass: ti.f32,
):
    cap_micro = ti.max(0, ti.cast(ti.floor(material_flux_cap_mass * ti.cast(material_scale, ti.f32) + 1.0e-6), ti.i32))
    for e in range(contact_count[0]):
        p = contact_a[e]
        q = contact_b[e]
        dx = _torus_delta(pos_x[p], pos_x[q], G)
        dy = _torus_delta(pos_y[p], pos_y[q], G)
        d2 = dx * dx + dy * dy
        dist = ti.sqrt(ti.max(d2, 1.0e-12))
        if d2 < 1.0e-12:
            dist = 1.0
        overlap = ti.max(0.0, body_radius[p] + body_radius[q] - ti.sqrt(ti.max(d2, 0.0)))
        opening = surface_work[p] + surface_work[q] - interface_state[p] - interface_state[q]
        permeability = 1.0 / (1.0 + ti.exp(-4.0 * opening))
        contact_distance[e] = dist
        contact_overlap[e] = overlap
        contact_permeability[e] = permeability
        for k in ti.static(range(4)):
            raw_mass = ti.max(-material_flux_cap_mass, ti.min(
                material_flux_cap_mass,
                material_flux_k * permeability * (material_potential[p, k] - material_potential[q, k]),
            ))
            micro = ti.cast(ti.floor(ti.abs(raw_mass) * ti.cast(material_scale, ti.f32) + 1.0e-6), ti.i32)
            if micro > cap_micro:
                micro = cap_micro
            desired_material_flow[e, k] = micro if raw_mass >= 0.0 else -micro


@ti.func
def _pair_in_junction_radius(
    p: ti.i32, q: ti.i32,
    pos_x: ti.template(), pos_y: ti.template(), body_radius: ti.template(),
    G: ti.f32, radius_factor: ti.f32,
) -> ti.i32:
    hit = 0
    rp = body_radius[p]
    rq = body_radius[q]
    if rp > 0.0 and rq > 0.0:
        dx = _torus_delta(pos_x[p], pos_x[q], G)
        dy = _torus_delta(pos_y[p], pos_y[q], G)
        d = ti.max(1.0e-6, radius_factor * (rp + rq))
        if dx * dx + dy * dy <= d * d:
            hit = 1
    return hit


@ti.kernel
def count_junction_pairs_spatial(
    pos_x: ti.template(), pos_y: ti.template(), body_radius: ti.template(),
    max_body_radius: ti.template(), unit_cell: ti.template(),
    cell_count: ti.template(), cell_offset: ti.template(), members: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(),
    pair_count: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32, G: ti.i32, radius_factor: ti.f32,
):
    gf = ti.cast(G, ti.f32)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        local_pairs = 0
        rp = body_radius[p]
        cid = unit_cell[p]
        if rp > 0.0 and cid >= 0:
            max_d = ti.max(1.0e-6, radius_factor * (rp + max_body_radius[0]))
            span = ti.cast(ti.floor(max_d), ti.i32) + 1
            cx = cid % G
            cy = cid // G
            if 2 * span + 1 >= G:
                for oi in range(occupied_count[0]):
                    ncid = occupied_cells[oi]
                    for kk in range(cell_offset[ncid], cell_offset[ncid] + cell_count[ncid]):
                        q = members[kk]
                        if q > p and _pair_in_junction_radius(p, q, pos_x, pos_y, body_radius, gf, radius_factor) != 0:
                            local_pairs += 1
            else:
                for oy in range(-span, span + 1):
                    for ox in range(-span, span + 1):
                        nx = (cx + ox + G) % G
                        ny = (cy + oy + G) % G
                        ncid = ny * G + nx
                        for kk in range(cell_offset[ncid], cell_offset[ncid] + cell_count[ncid]):
                            q = members[kk]
                            if q > p and _pair_in_junction_radius(p, q, pos_x, pos_y, body_radius, gf, radius_factor) != 0:
                                local_pairs += 1
        pair_count[p] = local_pairs


@ti.kernel
def fill_junction_pairs_spatial(
    pos_x: ti.template(), pos_y: ti.template(), body_radius: ti.template(),
    max_body_radius: ti.template(), unit_cell: ti.template(),
    cell_count: ti.template(), cell_offset: ti.template(), members: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(),
    pair_offset: ti.template(), contact_a: ti.template(), contact_b: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32, CMAX: ti.i32, G: ti.i32, radius_factor: ti.f32,
):
    gf = ti.cast(G, ti.f32)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        local_index = 0
        rp = body_radius[p]
        cid = unit_cell[p]
        if rp > 0.0 and cid >= 0:
            max_d = ti.max(1.0e-6, radius_factor * (rp + max_body_radius[0]))
            span = ti.cast(ti.floor(max_d), ti.i32) + 1
            cx = cid % G
            cy = cid // G
            if 2 * span + 1 >= G:
                for oi in range(occupied_count[0]):
                    ncid = occupied_cells[oi]
                    for kk in range(cell_offset[ncid], cell_offset[ncid] + cell_count[ncid]):
                        q = members[kk]
                        if q > p and _pair_in_junction_radius(p, q, pos_x, pos_y, body_radius, gf, radius_factor) != 0:
                            e = pair_offset[p] + local_index
                            local_index += 1
                            if e < CMAX:
                                contact_a[e] = p
                                contact_b[e] = q
            else:
                for oy in range(-span, span + 1):
                    for ox in range(-span, span + 1):
                        nx = (cx + ox + G) % G
                        ny = (cy + oy + G) % G
                        ncid = ny * G + nx
                        for kk in range(cell_offset[ncid], cell_offset[ncid] + cell_count[ncid]):
                            q = members[kk]
                            if q > p and _pair_in_junction_radius(p, q, pos_x, pos_y, body_radius, gf, radius_factor) != 0:
                                e = pair_offset[p] + local_index
                                local_index += 1
                                if e < CMAX:
                                    contact_a[e] = p
                                    contact_b[e] = q


@ti.kernel
def compute_junction_candidate_distance(
    contact_count: ti.template(), contact_a: ti.template(), contact_b: ti.template(),
    pos_x: ti.template(), pos_y: ti.template(), contact_distance: ti.template(), G: ti.f32,
):
    for e in range(contact_count[0]):
        p = contact_a[e]
        q = contact_b[e]
        dx = _torus_delta(pos_x[p], pos_x[q], G)
        dy = _torus_delta(pos_y[p], pos_y[q], G)
        contact_distance[e] = ti.sqrt(ti.max(dx * dx + dy * dy, 1.0e-12))


def build_contacts_deterministic_parallel(
    units, contacts, cfg, *, spatial=None, rebuild_spatial: bool = True,
) -> None:
    """Exact local contacts via deterministic spatial bins.

    Spatial cells only reject pairs that cannot possibly satisfy the unchanged geometric
    contact law. The surviving pair list is restored to historical p-major/q-ascending order,
    and per-body neighbor accumulation uses the same q-ascending order as the old all-pairs
    implementation.
    """
    if spatial is None:
        from .m6_spatial import M6SpatialIndex
        spatial = M6SpatialIndex(cfg)
        rebuild_spatial = True
    if rebuild_spatial:
        spatial.rebuild(units)
    count_contact_pairs_spatial(
        units.pos_x, units.pos_y, spatial.body_radius, spatial.max_body_radius,
        spatial.unit_cell, spatial.cell_count, spatial.cell_offset, spatial.members,
        spatial.occupied_cells, spatial.occupied_count,
        contacts.pair_count, units.active_slots, units.active_count, units.N, int(cfg.grid), float(cfg.contact_padding),
    )
    prefix_contact_offsets_serial(
        contacts.pair_count, contacts.pair_offset, contacts.count, contacts.capacity_blocked,
        units.active_slots, units.active_count, units.N, contacts.C,
    )
    fill_contact_pairs_spatial(
        units.pos_x, units.pos_y, spatial.body_radius, spatial.max_body_radius,
        spatial.unit_cell, spatial.cell_count, spatial.cell_offset, spatial.members,
        spatial.occupied_cells, spatial.occupied_count,
        contacts.pair_count, contacts.pair_offset, contacts.a, contacts.b,
        units.active_slots, units.active_count, units.N, contacts.C, int(cfg.grid), float(cfg.contact_padding),
    )
    sort_pair_segments_by_b(
        contacts.pair_count, contacts.pair_offset, contacts.a, contacts.b, units.active_slots, units.active_count, units.N, contacts.C
    )
    rebuild_contact_adjacency_serial(
        contacts.count, contacts.a, contacts.b,
        contacts.neighbor_count, contacts.neighbor_offset, contacts.neighbor_cursor, contacts.neighbors,
        units.active_slots, units.active_count, units.N, contacts.C,
    )
    compute_contact_inputs_from_adjacency(
        units.phase, units.pos_x, units.pos_y,
        units.surface_signal, units.interface_state, units.surface_work,
        units.contact_pressure, units.contact_signal_sum, units.contact_force_x, units.contact_force_y,
        spatial.body_radius, contacts.neighbor_count, contacts.neighbor_offset, contacts.neighbors,
        units.active_slots, units.active_count, units.N, float(cfg.grid), float(cfg.contact_padding), float(cfg.repulsion_k),
    )
    compute_contact_pair_properties(
        contacts.count, contacts.a, contacts.b,
        units.pos_x, units.pos_y, spatial.body_radius,
        units.surface_work, units.interface_state, units.material_potential,
        contacts.distance, contacts.overlap, contacts.permeability, contacts.desired_material_flow,
        contacts.C, float(cfg.grid), int(cfg.material_scale),
        float(cfg.contact_material_flux_k), float(cfg.contact_material_flux_cap_mass),
    )


def build_junction_candidates_deterministic_parallel(
    units, contacts, cfg, *, spatial=None, rebuild_spatial: bool = True,
) -> None:
    """Build the unchanged junction candidate set with exact spatial pruning and old order."""
    if spatial is None:
        from .m6_spatial import M6SpatialIndex
        spatial = M6SpatialIndex(cfg)
        rebuild_spatial = True
    if rebuild_spatial:
        spatial.rebuild(units)
    count_junction_pairs_spatial(
        units.pos_x, units.pos_y, spatial.body_radius, spatial.max_body_radius,
        spatial.unit_cell, spatial.cell_count, spatial.cell_offset, spatial.members,
        spatial.occupied_cells, spatial.occupied_count,
        contacts.pair_count, units.active_slots, units.active_count, units.N, int(cfg.grid), float(cfg.junction_radius_factor),
    )
    prefix_contact_offsets_serial(
        contacts.pair_count, contacts.pair_offset, contacts.count, contacts.capacity_blocked,
        units.active_slots, units.active_count, units.N, contacts.C,
    )
    fill_junction_pairs_spatial(
        units.pos_x, units.pos_y, spatial.body_radius, spatial.max_body_radius,
        spatial.unit_cell, spatial.cell_count, spatial.cell_offset, spatial.members,
        spatial.occupied_cells, spatial.occupied_count,
        contacts.pair_offset, contacts.a, contacts.b, units.active_slots, units.active_count, units.N, contacts.C,
        int(cfg.grid), float(cfg.junction_radius_factor),
    )
    sort_pair_segments_by_b(
        contacts.pair_count, contacts.pair_offset, contacts.a, contacts.b, units.active_slots, units.active_count, units.N, contacts.C
    )
    compute_junction_candidate_distance(
        contacts.count, contacts.a, contacts.b, units.pos_x, units.pos_y, contacts.distance, float(cfg.grid)
    )


@ti.kernel
def accumulate_contact_donor_demand_serial(
    contact_count: ti.template(),
    contact_a: ti.template(),
    contact_b: ti.template(),
    desired_flow: ti.template(),
    donor_demand: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        for k in ti.static(range(4)):
            donor_demand[p, k] = 0
    ti.loop_config(serialize=True)
    for e in range(contact_count[0]):
        a = contact_a[e]
        b = contact_b[e]
        if a < 0 or b < 0:
            continue
        for k in ti.static(range(4)):
            d = desired_flow[e, k]
            if d > 0:
                donor_demand[a, k] += d
            elif d < 0:
                donor_demand[b, k] += -d


@ti.kernel
def scale_contact_material_flows(
    contact_count: ti.template(),
    contact_a: ti.template(),
    contact_b: ti.template(),
    desired_flow: ti.template(),
    actual_flow: ti.template(),
    donor_demand: ti.template(),
    material: ti.template(),
):
    for e in range(contact_count[0]):
        for k in ti.static(range(4)):
            actual_flow[e, k] = 0
    for e in range(contact_count[0]):
        a = contact_a[e]
        b = contact_b[e]
        if a < 0 or b < 0:
            continue
        for k in ti.static(range(4)):
            d = desired_flow[e, k]
            if d > 0:
                demand = donor_demand[a, k]
                available = material[a, k]
                if demand <= available:
                    actual_flow[e, k] = d
                elif demand > 0 and available > 0:
                    actual_flow[e, k] = ti.cast(
                        (ti.cast(d, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(demand, ti.i64),
                        ti.i32,
                    )
            elif d < 0:
                mag = -d
                demand = donor_demand[b, k]
                available = material[b, k]
                if demand <= available:
                    actual_flow[e, k] = d
                elif demand > 0 and available > 0:
                    scaled = ti.cast(
                        (ti.cast(mag, ti.i64) * ti.cast(available, ti.i64)) // ti.cast(demand, ti.i64),
                        ti.i32,
                    )
                    actual_flow[e, k] = -scaled


@ti.kernel
def commit_contact_material_flows_serial(
    contact_count: ti.template(),
    contact_a: ti.template(),
    contact_b: ti.template(),
    actual_flow: ti.template(),
    material: ti.template(),
    last_material_flow: ti.template(),
):
    ti.loop_config(serialize=True)
    for e in range(contact_count[0]):
        a = contact_a[e]
        b = contact_b[e]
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
