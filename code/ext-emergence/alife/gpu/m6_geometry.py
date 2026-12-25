"""Shared exact geometry laws for M6 bodies and toroidal space.

These functions are world physics, not an optimization detail. Contact discovery, persistent
junctions, and spatial indexing must all use the same definitions so acceleration structures
cannot silently change physical eligibility.
"""
import taichi as ti


@ti.func
def torus_delta(a: ti.f32, b: ti.f32, world_size: ti.f32) -> ti.f32:
    d = a - b
    d -= ti.floor(d / world_size + 0.5) * world_size
    return d


@ti.func
def body_radius_from_material(
    material: ti.template(),
    p: ti.i32,
    material_scale: ti.i32,
    base_radius: ti.f32,
    reference_mass: ti.f32,
) -> ti.f32:
    total = 0
    for k in ti.static(range(4)):
        total += material[p, k]
    radius = 0.0
    if total > 0:
        mass = ti.cast(total, ti.f32) / ti.cast(material_scale, ti.f32)
        radius = base_radius * ti.sqrt(ti.max(0.0, mass) / ti.max(reference_mass, 1.0e-8))
    return radius
