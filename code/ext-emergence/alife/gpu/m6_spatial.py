"""Deterministic exact spatial index for M6 local pair physics.

The grid is an engineering acceleration structure only. It never changes interaction radii,
pair eligibility, torus geometry, or final pair order. Cells are 1x1 world units, matching the
world lattice. Cell membership may be built in parallel; downstream pair segments are sorted
back to canonical p-major/q-ascending order before any world effect is committed.
"""
import taichi as ti

from . import init_vulkan
from .m6_config import M6Config
from .m6_geometry import body_radius_from_material


@ti.kernel
def _clear_previous_occupied_cells(
    occupied_cells: ti.template(), occupied_count: ti.template(), occupied_mark: ti.template(),
    cell_count: ti.template(),
):
    """Restore the E14 zero-outside-O invariant without sweeping G^2 cells."""
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        cell_count[cid] = 0
        occupied_mark[cid] = 0


@ti.kernel
def _build_cell_domain_serial(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(), material: ti.template(),
    occupied_cells: ti.template(), occupied_count: ti.template(), occupied_mark: ti.template(),
    cell_count: ti.template(), unit_cell: ti.template(),
    body_radius: ti.template(), max_body_radius: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
    G: ti.i32, material_scale: ti.i32, base_radius: ti.f32, reference_mass: ti.f32,
):
    """Build canonical occupied cells in ascending active-slot encounter order."""
    occupied_count[0] = 0
    max_body_radius[0] = 0.0
    ti.loop_config(serialize=True)
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        if phase[p] != 0:
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
            cid = iy * G + ix
            unit_cell[p] = cid
            if occupied_mark[cid] == 0:
                occupied_mark[cid] = 1
                k = occupied_count[0]
                occupied_cells[k] = cid
                occupied_count[0] = k + 1
            cell_count[cid] += 1
            r = body_radius_from_material(material, p, material_scale, base_radius, reference_mass)
            body_radius[p] = r
            if r > max_body_radius[0]:
                max_body_radius[0] = r


@ti.kernel
def _prefix_occupied_cells_serial(
    occupied_cells: ti.template(), occupied_count: ti.template(),
    cell_count: ti.template(), cell_offset: ti.template(), cell_cursor: ti.template(),
):
    running = 0
    ti.loop_config(serialize=True)
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        cell_offset[cid] = running
        cell_cursor[cid] = running
        running += cell_count[cid]


@ti.kernel
def _fill_members(
    unit_cell: ti.template(), members: ti.template(), cell_cursor: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
):
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        cid = unit_cell[p]
        if cid >= 0:
            k = ti.atomic_add(cell_cursor[cid], 1)
            members[k] = p


@ti.kernel
def _rebuild_sample_cells_serial(
    occupied_cells: ti.template(), occupied_count: ti.template(),
    sample_cells: ti.template(), sample_count: ti.template(), sample_mark: ti.template(),
    G: ti.i32,
):
    ti.loop_config(serialize=True)
    for i in range(sample_count[0]):
        sample_mark[sample_cells[i]] = 0
    sample_count[0] = 0
    ti.loop_config(serialize=True)
    for i in range(occupied_count[0]):
        cid = occupied_cells[i]
        cx = cid % G
        cy = cid // G
        for d in ti.static(range(5)):
            dx = 0
            dy = 0
            if d == 1:
                dx = 1
            elif d == 2:
                dx = -1
            elif d == 3:
                dy = 1
            elif d == 4:
                dy = -1
            x = (cx + dx + G) % G
            y = (cy + dy + G) % G
            scid = y * G + x
            if sample_mark[scid] == 0:
                sample_mark[scid] = 1
                k = sample_count[0]
                sample_cells[k] = scid
                sample_count[0] = k + 1


@ti.kernel
def _refresh_radii(
    phase: ti.template(),
    material: ti.template(),
    body_radius: ti.template(),
    max_body_radius: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
    material_scale: ti.i32,
    base_radius: ti.f32,
    reference_mass: ti.f32,
):
    max_body_radius[0] = 0.0
    for active_i in range(active_count[0]):
        p = active_slots[active_i]
        r = 0.0
        if phase[p] != 0:
            r = body_radius_from_material(material, p, material_scale, base_radius, reference_mass)
        body_radius[p] = r
        ti.atomic_max(max_body_radius[0], r)


class M6SpatialIndex:
    def __init__(self, cfg: M6Config):
        init_vulkan()
        self.G = int(cfg.grid)
        self.N = int(cfg.n_max)
        G, N = self.G, self.N
        W = G * G
        self.cell_count = ti.field(dtype=ti.i32, shape=W)
        self.cell_offset = ti.field(dtype=ti.i32, shape=W)
        self.cell_cursor = ti.field(dtype=ti.i32, shape=W)
        self.members = ti.field(dtype=ti.i32, shape=N)
        self.unit_cell = ti.field(dtype=ti.i32, shape=N)
        self.body_radius = ti.field(dtype=ti.f32, shape=N)
        self.max_body_radius = ti.field(dtype=ti.f32, shape=1)
        self.occupied_mark = ti.field(dtype=ti.i32, shape=W)
        self.occupied_cells = ti.field(dtype=ti.i32, shape=W)
        self.occupied_count = ti.field(dtype=ti.i32, shape=1)
        self.sample_mark = ti.field(dtype=ti.i32, shape=W)
        self.sample_cells = ti.field(dtype=ti.i32, shape=W)
        self.sample_count = ti.field(dtype=ti.i32, shape=1)
        self.clear_derived()

    def clear_derived(self) -> None:
        """Full reset is only for construction/checkpoint recovery, never a physical step."""
        self.cell_count.fill(0)
        self.cell_offset.fill(0)
        self.cell_cursor.fill(0)
        self.members.fill(-1)
        self.unit_cell.fill(-1)
        self.body_radius.fill(0.0)
        self.max_body_radius[0] = 0.0
        self.occupied_mark.fill(0)
        self.occupied_cells.fill(-1)
        self.occupied_count[0] = 0
        self.sample_mark.fill(0)
        self.sample_cells.fill(-1)
        self.sample_count[0] = 0

    def rebuild(self, units) -> None:
        cfg = units.cfg
        _clear_previous_occupied_cells(
            self.occupied_cells, self.occupied_count, self.occupied_mark, self.cell_count,
        )
        _build_cell_domain_serial(
            units.phase, units.pos_x, units.pos_y, units.material,
            self.occupied_cells, self.occupied_count, self.occupied_mark,
            self.cell_count, self.unit_cell, self.body_radius, self.max_body_radius,
            units.active_slots, units.active_count,
            self.G, int(cfg.material_scale), float(cfg.base_radius), float(cfg.reference_mass),
        )
        _prefix_occupied_cells_serial(
            self.occupied_cells, self.occupied_count,
            self.cell_count, self.cell_offset, self.cell_cursor,
        )
        _fill_members(
            self.unit_cell, self.members, self.cell_cursor,
            units.active_slots, units.active_count,
        )
        _rebuild_sample_cells_serial(
            self.occupied_cells, self.occupied_count,
            self.sample_cells, self.sample_count, self.sample_mark, self.G,
        )

    def refresh_radii(self, units) -> None:
        """Refresh mass-dependent geometry without rebuilding unchanged position buckets."""
        cfg = units.cfg
        _refresh_radii(
            units.phase, units.material, self.body_radius, self.max_body_radius,
            units.active_slots, units.active_count,
            int(cfg.material_scale),
            float(cfg.base_radius),
            float(cfg.reference_mass),
        )
