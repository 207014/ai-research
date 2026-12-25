"""M6 material-carrier occupancy invariant.

EMPTY/STRUCTURE is not a lifecycle state machine. It is the exact statement Q==0 / Q>0.
All material-changing subsystems share this retirement law so no zero-mass ghost can remain
eligible for later physics in the same synchronous step.
"""
import taichi as ti


@ti.func
def retire_zero_material_carrier(
    p: ti.i32,
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    work_energy: ti.template(),
    detrital_energy: ti.template(),
    G: ti.i32,
    leaked_work_recovery_efficiency: ti.f32,
) -> ti.f64:
    ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
    iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
    leftover = ti.max(0.0, work_energy[p])
    work_energy[p] = 0.0
    kept = leftover * ti.max(0.0, ti.min(1.0, leaked_work_recovery_efficiency))
    detrital_energy[iy, ix] += kept
    phase[p] = 0
    return ti.cast(leftover - kept, ti.f64)


@ti.kernel
def reconcile_zero_material_carriers_serial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    detrital_energy: ti.template(),
    explicit_energy_dissipated: ti.template(),
    active_slots: ti.template(), active_count: ti.template(), N: ti.i32,
    G: ti.i32,
    leaked_work_recovery_efficiency: ti.f32,
):
    """Enforce STRUCTURE <=> Q>0 after one material-commit boundary."""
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
    explicit_energy_dissipated[None] += diss
