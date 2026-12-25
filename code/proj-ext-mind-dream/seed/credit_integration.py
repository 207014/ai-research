"""Integration: run trial with RTRL credit extraction.

Phase 3 deliverable: integrate credit extraction into trial loop, return
{delta, credit, r_eff, error} for seat update.

Design date: 2026-11-16
Theory: THEORY §17.11 gate 6, §17.12 seated records
"""

from typing import List, Dict, Any

import numpy as np

from seed.core import SeedCore, extract_credit_for_position


def run_trial_with_credit(
    core: SeedCore,
    experience_batch: List[Dict[str, Any]],
    position: tuple,
) -> dict:
    """Run trial with RTRL credit extraction.

    Args:
        core: SeedCore instance (already has proposed change applied)
        experience_batch: List of experiences, each:
            {"input": {"obs.x": 0.5}, "target": {"obs.x": 0.8}}
        position: Parameter position (for credit extraction)

    Returns:
        dict: {
            "delta": float,      # Objective improvement (accuracy increase, loss decrease)
            "credit": float,     # RTRL credit (parameter contribution)
            "r_eff": float,      # Effective rank (parameter utilization)
            "error": float,      # Prediction error (MAE)
        }

    Usage:
        # 1. Snapshot
        snapshot = core.save_state()

        # 2. Apply proposal (e.g., add edge)
        core.edges.append(Edge(from_node, to_node, 0.01))

        # 3. Run trial
        metrics = run_trial_with_credit(core, batch, (from_node, to_node, "edge"))

        # 4. Decision
        if metrics["delta"] > 0.0:
            # Accept: keep change
            pass
        else:
            # Reject: restore
            core.load_state_dict(snapshot)

        # 5. Update seat
        registry.update_seat_after_trial(position, accepted, **metrics)
    """
    if not experience_batch:
        raise ValueError("experience_batch must not be empty")

    # === Metrics before trial ===
    # (We assume the change is already applied, so "before" = current state)
    # For a proper A/B, caller would compute this before applying change

    # === Run trial: forward + RTRL backward ===
    total_error = 0.0
    num_steps = 0

    for exp in experience_batch:
        input_obs = exp.get("input", {})
        target_obs = exp.get("target", {})

        if not input_obs or not target_obs:
            continue

        # Forward + backward (tick does forward, learn does RTRL update)
        core.tick(input_obs)
        error = core.learn(target_obs)
        total_error += error
        num_steps += 1

    # === Extract credit for position ===
    credit = extract_credit_for_position(core, position)

    # === Compute metrics ===
    avg_error = total_error / num_steps if num_steps > 0 else 0.0

    # Delta: objective improvement (here we use -error as proxy; positive = better)
    # Caller should compute proper before/after if needed
    # For simplicity, delta = -avg_error (lower error = positive delta)
    delta = -avg_error

    # Effective rank: measure of parameter utilization
    # Simple proxy: average state magnitude (real r_eff needs SVD, too expensive)
    states = [node.state for node in core.nodes]
    r_eff = float(np.linalg.norm(states)) if states else 0.0

    return {
        "delta": delta,
        "credit": credit,
        "r_eff": r_eff,
        "error": avg_error,
    }


def compute_effective_rank(core: SeedCore) -> float:
    """Compute effective rank (parameter utilization).

    Effective rank measures how many dimensions the network actually uses.
    True effective rank requires SVD of weight matrix (expensive).

    Args:
        core: SeedCore instance

    Returns:
        float: Proxy for effective rank (state vector norm)

    Note:
        This is a simplified proxy. Full effective rank:
            r_eff = exp(entropy(singular_values))
        For now, use state magnitude as a fast proxy.
    """
    states = [node.state for node in core.nodes]
    if not states:
        return 0.0

    # L2 norm of state vector (proxy for "how much is active")
    return float(np.linalg.norm(states))
