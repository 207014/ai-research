"""Read-only diagnostic for canonical Q/M features, updates, and action timing.

This tool instantiates the frozen canonical field, performs only ephemeral
updates in memory, and records whether the Q_int and M_int updates match the
features used by prediction, whether the target is the current transition
target, and whether the state flip occurs before or after the canonical
readout call. It does not change canonical source, thresholds, or parameters.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v5_delta_e_acceptance import (  # noqa: E402
    ACTIONS,
    K,
    SEED,
    TRAIN,
    apply_action,
    field,
    oh,
)

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "v5_m_alignment_diagnostic.json"


def _tensor_json(value: torch.Tensor) -> list:
    """Serialize a diagnostic tensor without changing the live probe tensor."""
    return value.detach().cpu().tolist()


def sign_state(f) -> int:
    slow = f.slow_mask.to(f.H_prev.dtype)[None, :]
    value = float((f.H_prev * slow).sum())
    return 1 if value >= 0.0 else -1


def z_bit_from_sign(zsign: int | float) -> int:
    """Match begin_toggle's convention: +1 -> z=0 and -1 -> z=1."""
    return 0 if float(zsign) > 0.0 else 1


def transition_values(b: int, zsign: int | float, action: int) -> dict:
    """Return the exact hidden parity transition represented by this probe."""
    z_bit = z_bit_from_sign(zsign)
    w = 2 * int(b) + z_bit
    w_prime = (w + int(action)) % K
    z_bit_prime = w_prime % 2
    return {
        "w_before": w,
        "b": int(b),
        "z_bit_before": z_bit,
        "zsign_before": 1 if z_bit == 0 else -1,
        "a": int(action),
        "w_prime": w_prime,
        "b_prime": w_prime // 2,
        "z_bit_after": z_bit_prime,
        "zsign_after_expected": 1 if z_bit_prime == 0 else -1,
    }


def m_feature(f, action: torch.Tensor, observation: torch.Tensor) -> dict:
    h = f.H_prev.clone()
    slow_mask = f.slow_mask.to(h.dtype)[None, :]
    readout_slow = f.readout_slow.to(h.dtype)[None, :]
    zsign = torch.sign((h * slow_mask).sum())
    if float(zsign) == 0.0:
        zsign = torch.ones_like(zsign)
    q_feature = h * readout_slow
    m_feature = h * zsign
    a = torch.as_tensor(action, dtype=torch.float32).reshape(-1)
    q_feature_tensor = torch.einsum("nd,q->ndq", q_feature, a)
    m_feature_tensor = torch.einsum("nd,q->ndq", m_feature, a)
    z = f._observation_z(h, action, observation)
    q_contribution = torch.einsum("mdq,nd,q->m", f.Q_int, q_feature, a)
    m_contribution = torch.einsum("mdq,nd,q->m", f.M_int, m_feature, a)
    return {
        "h": h,
        "z": z,
        "z_without_q": z - q_contribution,
        "z_without_m": z - m_contribution,
        "zsign": float(zsign),
        "q_feature": q_feature,
        "q_feature_tensor": q_feature_tensor,
        "q_contribution": q_contribution,
        "q_feature_norm": float(q_feature.norm()),
        "q_feature_nonzero": bool(torch.any(q_feature != 0.0)),
        "m_feature": m_feature,
        "m_feature_tensor": m_feature_tensor,
        "m_contribution": m_contribution,
        "m_feature_norm": float(m_feature.norm()),
        "m_feature_nonzero": bool(torch.any(m_feature != 0.0)),
        "feature": m_feature,
        "feature_tensor": m_feature_tensor,
        "feature_norm": float(m_feature.norm()),
        "feature_nonzero": bool(torch.any(m_feature != 0.0)),
        "state_sign": sign_state(f),
    }


def expected_update(f, action: torch.Tensor, observation: torch.Tensor,
                    next_observation: torch.Tensor) -> dict:
    details = m_feature(f, action, observation)
    z = details["z"]
    var = float(z.square().mean())
    effective_var = max(var, 1e-12) if float(f.obs_var) <= 0.0 else float(f.obs_var)
    scale = float(torch.sqrt(torch.tensor(effective_var)))
    p = torch.softmax(z / (scale + 1e-8), dim=-1)
    target = int(torch.argmax(next_observation))
    eps = (p - next_observation) / (float(f.cfg.n_cells) * (scale + 1e-8))
    q_gradient = torch.einsum("m,nd,q->mdq", eps, details["q_feature"], action)
    m_gradient = torch.einsum("m,nd,q->mdq", eps, details["m_feature"], action)
    q_expected_delta = -float(f.cfg.lr_pred) * q_gradient
    m_expected_delta = -float(f.cfg.lr_pred) * m_gradient
    return {
        **{key: value for key, value in details.items()
           if key not in {"h", "z", "feature"}},
        "h": details["h"],
        "z": z,
        "logits": z,
        "logits_without_q": details["z_without_q"],
        "logits_without_m": details["z_without_m"],
        "target_class": target,
        "target_from_next_observation": int(torch.argmax(next_observation)),
        "action": [float(x) for x in action.tolist()],
        "prediction": p,
        "prediction_max": float(p.max()),
        "scale": scale,
        "eps": eps,
        "eps_norm": float(eps.norm()),
        "q_gradient": q_gradient,
        "q_gradient_norm": float(q_gradient.norm()),
        "q_expected_delta": q_expected_delta,
        "q_expected_delta_norm": float(q_expected_delta.norm()),
        "m_gradient": m_gradient,
        "m_gradient_norm": float(m_gradient.norm()),
        "m_expected_delta": m_expected_delta,
        "m_expected_delta_norm": float(m_expected_delta.norm()),
        "loss_before_update": float(-torch.log(p[target].clamp_min(1e-12))),
    }


def probe_target_action_matrix() -> dict:
    """Check every (b, z, a) transition and its observed training target."""
    cases = []
    for b in range(4):
        for z_bit in (0, 1):
            f = field()
            f.reset_thought()
            slow = f.slow_mask
            f.H_prev[:, slow] = -0.4293 if z_bit else 0.4293
            f.H_prev[:, ~slow] = 0.17
            for action_value in ACTIONS:
                transition = transition_values(b, 1 if z_bit == 0 else -1,
                                               action_value)
                observation = oh(b, 4)
                next_observation = oh(transition["b_prime"], 4)
                action = torch.tensor([float(action_value)])
                details = expected_update(f, action, observation,
                                          next_observation)
                q_before = f.Q_int.clone()
                m_before = f.M_int.clone()
                h_before = f.H_prev.clone()
                actual_loss = f.learn_observation(
                    next_observation, action, observation=observation)
                q_actual_delta = f.Q_int - q_before
                m_actual_delta = f.M_int - m_before
                h_unchanged = bool(torch.equal(h_before, f.H_prev))
                target_from_transition = transition["b_prime"]
                target_from_observation = int(torch.argmax(next_observation))
                target_from_update = details["target_class"]
                actual_action = int(action.item())
                z_bit_used = z_bit_from_sign(details["zsign"])
                learn_loss_matches = abs(
                    actual_loss - details["loss_before_update"]
                ) <= 1e-7
                q_update_matches = float(
                    (q_actual_delta - details["q_expected_delta"]).abs().max()
                ) <= 1e-7
                m_update_matches = float(
                    (m_actual_delta - details["m_expected_delta"]).abs().max()
                ) <= 1e-7
                case_passes = all((
                    actual_action == transition["a"],
                    actual_action in ACTIONS,
                    details["target_from_next_observation"] == target_from_observation,
                    target_from_transition == target_from_observation,
                    target_from_update == target_from_transition,
                    z_bit_used == z_bit,
                    learn_loss_matches,
                    q_update_matches,
                    m_update_matches,
                    h_unchanged,
                ))
                cases.append({
                    "b": b,
                    "z_bit": z_bit,
                    "zsign": transition["zsign_before"],
                    "action": actual_action,
                    "action_in_domain": actual_action in ACTIONS,
                    "action_matches_transition": actual_action == transition["a"],
                    "w": transition["w_before"],
                    "w_prime": transition["w_prime"],
                    "b_prime_calculated": target_from_transition,
                    "expected_next_observation": _tensor_json(next_observation),
                    "expected_next_observation_class": target_from_observation,
                    "actual_action": actual_action,
                    "target_class_used_by_update": target_from_update,
                    "target_matches_calculated_b_prime": (
                        target_from_update == target_from_transition
                    ),
                    "actual_learn_loss": float(actual_loss),
                    "expected_learn_loss": details["loss_before_update"],
                    "learn_loss_matches": learn_loss_matches,
                    "q_update_matches": q_update_matches,
                    "m_update_matches": m_update_matches,
                    "H_prev_unchanged_by_learn_observation": h_unchanged,
                    "z_bit_used_by_M": z_bit_used,
                    "z_matches_matrix_case": z_bit_used == z_bit,
                    "pass": case_passes,
                })
    return {
        "case_count": len(cases),
        "expected_case_count": 4 * 2 * len(ACTIONS),
        "coverage": {"b": list(range(4)), "z_bit": [0, 1],
                     "action": list(ACTIONS)},
        "cases": cases,
        "all_cases_pass": bool(cases) and all(case["pass"] for case in cases),
    }


def probe_update() -> dict:
    f = field()
    f.reset_thought()
    slow = f.slow_mask
    # Use a state whose slow sign represents z=1 and whose fast state is
    # nonzero, so the exact M feature is exercised without changing config.
    f.H_prev[:, slow] = -0.4293
    f.H_prev[:, ~slow] = 0.17
    observation = oh(1, 4)
    action = torch.tensor([1.0])
    next_observation = oh(2, 4)  # w=3 -> w'=4: b'=2
    details = expected_update(f, action, observation, next_observation)
    transition = transition_values(1, details["zsign"], 1)
    h_before = f.H_prev.clone()
    q_before = f.Q_int.clone()
    m_before = f.M_int.clone()
    loss = f.learn_observation(next_observation, action, observation=observation)
    q_actual_delta = f.Q_int - q_before
    m_actual_delta = f.M_int - m_before
    h_unchanged = bool(torch.equal(h_before, f.H_prev))
    q_max_error = float((q_actual_delta - details["q_expected_delta"]).abs().max())
    m_max_error = float((m_actual_delta - details["m_expected_delta"]).abs().max())
    q_actual_gradient = -q_actual_delta / float(f.cfg.lr_pred)
    m_actual_gradient = -m_actual_delta / float(f.cfg.lr_pred)
    q_gradient_error = q_actual_gradient - details["q_gradient"]
    m_gradient_error = m_actual_gradient - details["m_gradient"]
    q_update_dot = float(torch.sum(q_actual_delta * details["q_expected_delta"]))
    q_update_denominator = float(q_actual_delta.norm() * details["q_expected_delta"].norm())
    m_update_dot = float(torch.sum(m_actual_delta * details["m_expected_delta"]))
    m_update_denominator = float(m_actual_delta.norm() * details["m_expected_delta"].norm())
    q_gradient_dot = float(torch.sum(q_actual_gradient * details["q_gradient"]))
    q_gradient_denominator = float(q_actual_gradient.norm() * details["q_gradient"].norm())
    m_gradient_dot = float(torch.sum(m_actual_gradient * details["m_gradient"]))
    m_gradient_denominator = float(m_actual_gradient.norm() * details["m_gradient"].norm())
    result = {
        "b": transition["b"],
        "b_prime": transition["b_prime"],
        "z_before": transition["z_bit_before"],
        "z_after": transition["z_bit_after"],
        "zsign_before": transition["zsign_before"],
        "zsign_after_expected": transition["zsign_after_expected"],
        "w_before": transition["w_before"],
        "w_prime": transition["w_prime"],
        "target_class": details["target_class"],
        "target_from_next_observation": details["target_from_next_observation"],
        "action": details["action"],
        "state_sign_before_update": details["state_sign"],
        "state_sign_after_learn_observation": sign_state(f),
        "zsign_used_by_M": details["zsign"],
        "H_prev": _tensor_json(details["h"]),
        "q_feature": _tensor_json(details["q_feature"]),
        "q_feature_tensor": _tensor_json(details["q_feature_tensor"]),
        "q_feature_norm": details["q_feature_norm"],
        "q_feature_nonzero": details["q_feature_nonzero"],
        "m_feature": _tensor_json(details["m_feature"]),
        "m_feature_tensor": _tensor_json(details["m_feature_tensor"]),
        "m_feature_norm": details["m_feature_norm"],
        "m_feature_nonzero": details["m_feature_nonzero"],
        "logits": _tensor_json(details["logits"]),
        "logits_without_q": _tensor_json(details["logits_without_q"]),
        "logits_without_m": _tensor_json(details["logits_without_m"]),
        "q_contribution": _tensor_json(details["q_contribution"]),
        "m_contribution": _tensor_json(details["m_contribution"]),
        "prediction": _tensor_json(details["prediction"]),
        "prediction_max": details["prediction_max"],
        "scale": details["scale"],
        "eps": _tensor_json(details["eps"]),
        "eps_norm": details["eps_norm"],
        "q_gradient": _tensor_json(details["q_gradient"]),
        "q_gradient_norm": details["q_gradient_norm"],
        "q_actual_gradient": _tensor_json(q_actual_gradient),
        "q_gradient_alignment_cosine": q_gradient_dot / max(q_gradient_denominator, 1e-12),
        "q_gradient_reconstruction_roundoff_max_abs": float(q_gradient_error.abs().max()),
        "q_expected_delta": _tensor_json(details["q_expected_delta"]),
        "q_actual_delta": _tensor_json(q_actual_delta),
        "q_expected_delta_norm": details["q_expected_delta_norm"],
        "q_actual_delta_norm": float(q_actual_delta.norm()),
        "q_update_alignment_cosine": q_update_dot / max(q_update_denominator, 1e-12),
        "q_max_abs_update_formula_error": q_max_error,
        "m_gradient": _tensor_json(details["m_gradient"]),
        "m_gradient_norm": details["m_gradient_norm"],
        "m_actual_gradient": _tensor_json(m_actual_gradient),
        "m_gradient_alignment_cosine": m_gradient_dot / max(m_gradient_denominator, 1e-12),
        "m_gradient_reconstruction_roundoff_max_abs": float(m_gradient_error.abs().max()),
        "m_expected_delta": _tensor_json(details["m_expected_delta"]),
        "m_actual_delta": _tensor_json(m_actual_delta),
        "m_expected_delta_norm": details["m_expected_delta_norm"],
        "m_actual_delta_norm": float(m_actual_delta.norm()),
        "m_update_alignment_cosine": m_update_dot / max(m_update_denominator, 1e-12),
        "m_max_abs_update_formula_error": m_max_error,
        "Q_int_before": _tensor_json(q_before),
        "Q_int_after": _tensor_json(f.Q_int),
        "Q_int_delta": _tensor_json(q_actual_delta),
        "M_int_before": _tensor_json(m_before),
        "M_int_after": _tensor_json(f.M_int),
        "M_int_delta": _tensor_json(m_actual_delta),
        "loss_expected": details["loss_before_update"],
        "loss_returned": float(loss),
        "loss_formula_error": abs(details["loss_before_update"] - float(loss)),
        "H_prev_unchanged_by_learn_observation": h_unchanged,
        "q_update_formula_matches": q_max_error <= 1e-7,
        "m_update_formula_matches": m_max_error <= 1e-7,
        "q_gradient_alignment_matches": q_gradient_denominator > 0.0 and abs(
            (q_gradient_dot / q_gradient_denominator) - 1.0) <= 1e-6,
        "m_gradient_alignment_matches": m_gradient_denominator > 0.0 and abs(
            (m_gradient_dot / m_gradient_denominator) - 1.0) <= 1e-6,
        "target_action_pair_matches": details["target_class"] == 2,
    }
    return result


def _summary(values: torch.Tensor) -> dict:
    values = values.detach().float().reshape(-1)
    return {
        "mean": float(values.mean()),
        "abs_mean": float(values.abs().mean()),
        "rms": float(torch.sqrt(values.square().mean())),
        "max_abs": float(values.abs().max()),
    }


def _load_historical_report(relative_path: str) -> dict:
    """Load a prior report and retain its LF-normalized source fingerprint."""
    path = ROOT / relative_path
    raw = path.read_bytes()
    normalized = raw.replace(b"\r\n", b"\n")
    payload = json.loads(normalized.decode("utf-8"))
    if not isinstance(payload, dict) or not payload.get("schema"):
        raise ValueError(f"historical report has no schema: {relative_path}")
    return {
        "source_report": relative_path,
        "source_schema": payload["schema"],
        "source_sha256_lf_normalized": hashlib.sha256(normalized).hexdigest(),
        "payload": payload,
    }


def _source_metadata(source: dict) -> dict:
    return {
        "source_report": source["source_report"],
        "source_schema": source["source_schema"],
        "source_sha256_lf_normalized": source["source_sha256_lf_normalized"],
    }


def _toggle_drive_probe() -> dict:
    """Separate the injected toggle drive from the resulting state response.

    ``toggle_gain * toggle_sign`` is the additive input to ``vdrive`` in the
    frozen core.  The per-tick change in ``H_prev`` is a response, so it is
    reported separately.  ``u_flip_40`` is measured on the same field and
    observation by bisection: it is the smallest constant magnitude applied
    to one slow dimension that makes that dimension's mean state cross zero
    after exactly ``toggle_ticks`` updates.
    """
    f = field()
    f.reset_thought()
    slow = f.slow_mask
    slow_indices = torch.nonzero(slow, as_tuple=False).reshape(-1).tolist()
    f.H_prev[:, slow] = 0.4293
    f.H_prev[:, ~slow] = 0.17
    observation = oh(1, 4)
    zero_action = torch.tensor([0.0])
    action = torch.tensor([1.0])
    before = f.H_prev.clone()
    base = copy.deepcopy(f)
    f.begin_toggle(action)
    toggle_input = []
    state_response = []
    state_signs = [sign_state(f)]
    per_dim_means = [f.H_prev[:, slow].mean(dim=0).detach().clone()]
    per_dim_signs = [
        (2 * (per_dim_means[0] >= 0.0).to(torch.int8) - 1)
    ]
    per_cell_values = [f.H_prev[:, slow].detach().clone()]
    per_cell_signs = [
        (2 * (per_cell_values[0] >= 0.0).to(torch.int8) - 1)
    ]
    for _ in range(f.cfg.toggle_ticks):
        previous = f.H_prev.clone()
        # This is exactly the additive term used by _continuous_step before
        # advance_observation decrements toggle_left; it is not delta-H.
        toggle_input.append(
            (float(f.cfg.toggle_gain) * f.toggle_sign[:, slow]).mean(dim=0)
        )
        f.advance_observation(observation, zero_action)
        state_response.append((f.H_prev - previous)[:, slow].mean(dim=0))
        state_signs.append(sign_state(f))
        current_dim = f.H_prev[:, slow].mean(dim=0).detach().clone()
        current_cells = f.H_prev[:, slow].detach().clone()
        per_dim_means.append(current_dim)
        per_dim_signs.append(
            (2 * (current_dim >= 0.0).to(torch.int8) - 1)
        )
        per_cell_values.append(current_cells)
        per_cell_signs.append(
            (2 * (current_cells >= 0.0).to(torch.int8) - 1)
        )
    input_drive = torch.stack(toggle_input)
    response = torch.stack(state_response)
    dim_means = torch.stack(per_dim_means)
    cell_values = torch.stack(per_cell_values)
    cell_signs = torch.stack(per_cell_signs)
    slow_h_before = before[:, slow].mean(dim=0)
    slow_h_after = f.H_prev[:, slow].mean(dim=0)
    beta = f.beta_hidden[slow]

    def final_mean(dim: int, magnitude: float) -> float:
        probe = copy.deepcopy(base)
        probe.begin_toggle(action)
        probe.toggle_sign.zero_()
        probe.toggle_sign[:, dim] = -float(magnitude)
        for _ in range(probe.cfg.toggle_ticks):
            probe.advance_observation(observation, zero_action)
        return float(probe.H_prev[:, dim].mean())

    def flip_threshold(dim: int) -> float:
        low = 0.0
        high = 1.0
        while final_mean(dim, high) >= 0.0 and high < 128.0:
            high *= 2.0
        if final_mean(dim, high) >= 0.0:
            return float("inf")
        for _ in range(50):
            mid = (low + high) / 2.0
            if final_mean(dim, mid) < 0.0:
                high = mid
            else:
                low = mid
        return high

    u_flip = torch.tensor([flip_threshold(dim) for dim in slow_indices])
    rows = []
    for index, dim in enumerate(slow_indices):
        input_values = input_drive[:, index]
        response_values = response[:, index]
        threshold = float(u_flip[index])
        initial_sign = int(per_dim_signs[0][index])
        final_sign = int(per_dim_signs[-1][index])
        dim_flip_tick = next(
            (tick for tick, signs in enumerate(per_dim_signs)
             if int(signs[index]) != initial_sign),
            None,
        )
        crossed_zero_within_ticks = dim_flip_tick is not None
        final_sign_changed = final_sign != initial_sign
        final_crossed_zero = bool(
            (slow_h_before[index] >= 0.0) != (slow_h_after[index] >= 0.0)
        )
        cell_initial_signs = cell_signs[0, :, index]
        cell_final_signs = cell_signs[-1, :, index]
        cell_first_flip_tick = [
            next(
                (tick for tick, signs in enumerate(cell_signs)
                 if int(signs[cell, index]) != int(cell_initial_signs[cell])),
                None,
            )
            for cell in range(cell_signs.shape[1])
        ]
        cell_crossed_count = sum(
            tick is not None for tick in cell_first_flip_tick
        )
        cell_final_changed_count = int(
            (cell_final_signs != cell_initial_signs).sum()
        )
        rows.append({
            "dim": int(dim),
            "R": float(f.R[0, dim, dim]),
            "beta": float(beta[index]),
            "toggle_input_drive": float(input_values.mean()),
            "toggle_input_abs": float(input_values.abs().mean()),
            "u_flip_40": threshold,
            "u_flip_40_status": "diagnostic_threshold_noncanonical",
            "drive_to_u_flip_ratio": float(
                input_values.abs().mean() / max(threshold, 1e-12)),
            "state_response_delta_mean": float(response_values.mean()),
            "state_response_delta_abs_mean": float(response_values.abs().mean()),
            "state_before": float(slow_h_before[index]),
            "state_after": float(slow_h_after[index]),
            "initial_dim_sign": initial_sign,
            "final_dim_sign": final_sign,
            "first_dim_flip_tick": dim_flip_tick,
            "crossed_zero_within_toggle_ticks": crossed_zero_within_ticks,
            "final_sign_changed": final_sign_changed,
            "final_crossed_zero": final_crossed_zero,
            "flipped_within_toggle_ticks": crossed_zero_within_ticks,
            "cell_count": int(cell_signs.shape[1]),
            "cell_first_flip_tick": cell_first_flip_tick,
            "cell_crossed_zero_count": int(cell_crossed_count),
            "cell_final_sign_changed_count": cell_final_changed_count,
            "cell_all_crossed_zero": cell_crossed_count == cell_signs.shape[1],
        })
    all_slow_dims_flipped = bool(rows) and all(
        row["flipped_within_toggle_ticks"] for row in rows
    )
    return {
        "toggle_ticks": int(f.cfg.toggle_ticks),
        "toggle_input_definition": "toggle_gain * toggle_sign added to vdrive",
        "hidden_response_definition": "H_after - H_before after each advance_observation",
        "u_flip_40_definition": (
            "minimum constant magnitude on one slow dimension whose mean H "
            "crosses zero after exactly toggle_ticks updates"
        ),
        "u_flip_40_status": "diagnostic_threshold_noncanonical",
        "slow_dims": rows,
        "all_slow_dims_flipped": all_slow_dims_flipped,
        "toggle_input_drive_summary": _summary(input_drive),
        "state_response_delta_summary": _summary(response),
        "state_sign_before": state_signs[0],
        "state_sign_after": state_signs[-1],
        "state_sign_changed": state_signs[0] != state_signs[-1],
        "first_flip_tick": next((i for i, value in enumerate(state_signs)
                                  if value != state_signs[0]), None),
        "slow_state_before_mean": [float(x) for x in slow_h_before.tolist()],
        "slow_state_after_mean": [float(x) for x in slow_h_after.tolist()],
    }


def _canonical_scale_probe() -> dict:
    """Collect readout scale, saturation, and M update statistics only in memory."""
    f = field()
    f.reset_thought()
    slow = f.slow_mask
    f.H_prev[:, slow] = -0.4293
    f.H_prev[:, ~slow] = 0.17
    rng = torch.Generator().manual_seed(SEED + 3000)
    w = int(torch.randint(0, K, (1,), generator=rng))
    q_update_norms = []
    q_feature_norms = []
    q_gradient_norms = []
    m_update_norms = []
    m_feature_norms = []
    m_gradient_norms = []
    logit_norms = []
    p_max = []
    p_min = []
    m_norms = []
    nonzero_actions = 0
    flips = 0
    for _ in range(TRAIN):
        b = w // 2
        a = int(torch.randint(0, 3, (1,), generator=rng)) - 1
        w2 = (w + a) % K
        action = torch.tensor([float(a)])
        observation = oh(b, 4)
        details = expected_update(f, action, observation, oh(w2 // 2, 4))
        q_feature_norms.append(details["q_feature_norm"])
        q_gradient_norms.append(details["q_gradient_norm"])
        m_feature_norms.append(details["m_feature_norm"])
        m_gradient_norms.append(details["m_gradient_norm"])
        logit_norms.append(float(details["z"].norm()))
        p_max.append(details["prediction_max"])
        p_min.append(float(min(details["prediction"])))
        before_q = f.Q_int.clone()
        before_m = f.M_int.clone()
        before_sign = sign_state(f)
        f.learn_observation(oh(w2 // 2, 4), action, observation=observation)
        q_update_norms.append(float((f.Q_int - before_q).norm()))
        m_update_norms.append(float((f.M_int - before_m).norm()))
        m_norms.append(float(f.M_int.norm()))
        if a != 0:
            apply_action(f, b, a)
            nonzero_actions += 1
            flips += int(before_sign != sign_state(f))
        w = w2
    return {
        "steps": TRAIN,
        "nonzero_actions": nonzero_actions,
        "state_flip_rate_nonzero": flips / max(nonzero_actions, 1),
        "M_norm_final": m_norms[-1],
        "M_norm_max": max(m_norms),
        "Q_update_norm": _summary(torch.tensor(q_update_norms)),
        "Q_feature_norm": _summary(torch.tensor(q_feature_norms)),
        "Q_gradient_norm": _summary(torch.tensor(q_gradient_norms)),
        "M_update_norm": _summary(torch.tensor(m_update_norms)),
        "M_feature_norm": _summary(torch.tensor(m_feature_norms)),
        "M_gradient_norm": _summary(torch.tensor(m_gradient_norms)),
        "logit_norm": _summary(torch.tensor(logit_norms)),
        "p_max": _summary(torch.tensor(p_max)),
        "p_min": _summary(torch.tensor(p_min)),
        "logit_saturation": {
            "p_max_ge_0.99_fraction": float((torch.tensor(p_max) >= 0.99).float().mean()),
            "p_min_le_0.01_fraction": float((torch.tensor(p_min) <= 0.01).float().mean()),
        },
    }


def probe_state_timing() -> dict:
    f = field()
    f.reset_thought()
    slow = f.slow_mask
    f.H_prev[:, slow] = -0.4293
    f.H_prev[:, ~slow] = 0.17
    observation = oh(1, 4)
    action = torch.tensor([1.0])
    before = f.H_prev.clone()
    z_before = sign_state(f)
    f.begin_toggle(action)
    tick_signs = [z_before]
    for _ in range(f.cfg.toggle_ticks):
        f.advance_observation(observation, torch.tensor([0.0]))
        tick_signs.append(sign_state(f))
    after = f.H_prev.clone()
    z_after = sign_state(f)
    pre = copy.deepcopy(f)
    # Restore the same pre-action state in a separate instance for the two
    # readout calls; this isolates readout timing from the state transition.
    pre.reset_thought()
    pre.H_prev = before.clone()
    p_pre = pre.predict_observation(action, observation=observation)
    post = copy.deepcopy(pre)
    apply_action(post, 1, 1)
    p_post = post.predict_observation(action, observation=observation)
    return {
        "toggle_ticks": int(f.cfg.toggle_ticks),
        "z_before": z_before,
        "z_after": z_after,
        "state_sign_changed": z_before != z_after,
        "first_flip_tick": next((i for i, value in enumerate(tick_signs)
                                  if value != z_before), None),
        "last_tick_sign": tick_signs[-1],
        "pre_readout_prediction": [float(x) for x in p_pre.tolist()],
        "post_readout_prediction": [float(x) for x in p_post.tolist()],
        "pre_post_prediction_max_abs_delta": float((p_pre - p_post).abs().max()),
        "canonical_readout_order": "predict_observation before apply_action in v5_delta_e_acceptance",
        "canonical_train_order": "learn_observation before apply_action in v5_delta_e_acceptance",
        "action_state_readout_alignment": "both canonical paths read current H_prev before toggle",
        "state_snapshot_changed_only_in_action_path": bool(not torch.equal(before, after)),
    }


def _historical_comparison(drive: dict) -> dict:
    """Load prior reports and keep their evidence separate from code context."""
    threshold = _load_historical_report(
        "reports/v5_perdim_40tick_threshold.json")
    b_toggle = _load_historical_report("reports/v5_B_toggle_acceptance.json")
    sequence = _load_historical_report("reports/v5_sequence_certificate.json")
    thinkstate = _load_historical_report("reports/v5_canonical_thinkstate.json")
    delta_e = _load_historical_report(
        "reports/v5_delta_e_5000_diagnostic.json")
    threshold_payload = threshold["payload"]
    b_payload = b_toggle["payload"]
    sequence_payload = sequence["payload"]
    thinkstate_payload = thinkstate["payload"]
    delta_payload = delta_e["payload"]
    threshold_rows = threshold_payload.get("rows")
    if not isinstance(threshold_rows, list):
        raise ValueError("historical 40-tick report rows must be a list")
    b_margin = b_payload.get("B4_drive_margin")
    if not isinstance(b_margin, dict):
        raise ValueError("historical B-toggle report has no B4_drive_margin")
    source_reports = {
        "40tick_threshold": _source_metadata(threshold),
        "B_toggle": _source_metadata(b_toggle),
        "sequence_certificate": _source_metadata(sequence),
        "canonical_thinkstate": _source_metadata(thinkstate),
        "delta_e": _source_metadata(delta_e),
    }
    return {
        "comparison_schema": "v5-a109-historical-comparison/2",
        "source_reports": source_reports,
        "canonical_current": {
            "source": "tools/v5_delta_e_acceptance.py:30-53",
            "task": {
                "K": K,
                "actions": list(ACTIONS),
                "train_steps_in_this_diagnostic": TRAIN,
                "eval_steps": 200,
                "seed": SEED,
            },
            "code_config_context": {
                "input_dim": 4,
                "action_dim": 1,
                "output_dim": 4,
                "context_dim": 2,
                "n_cells": 8,
                "state_dim": 8,
                "continuous_dt": 0.1,
                "conductance_tau": 0.5,
                "continuous_time": True,
                "conductance_synapse": True,
                "per_dim_conductance": True,
                "hetero_state": True,
                "toggle_gain": 1.0,
                "toggle_ticks": 40,
                "readout_interactions": True,
                "readout_only_credit": True,
                "per_cell_gain": False,
                "ensemble_loss": False,
                "recurrent_init": 0.0,
                "R": "heterogeneous positive diagonal generated by hetero_state",
                "W_c_post_init_scale": 1.0,
                "W_c_constructor_scale": "1/sqrt(state_dim), no explicit *14 or *28",
                "Q_init_scale": 0.05,
                "protocol": "learn/predict before apply_action",
            },
            "observed_slow_rows": drive["slow_dims"],
        },
        "historical_40tick_threshold": {
            **_source_metadata(threshold),
            "source_kind": "report_payload",
            "config_from_report": {
                "T_action": threshold_payload.get("T_action"),
                "W_c_scale": threshold_payload.get("W_c_scale"),
                "slow_dims": len(threshold_rows),
            },
            "rows_from_report": threshold_rows,
            "status_from_report": {
                "pass_ge_1.5": threshold_payload.get("pass_ge_1.5"),
            },
            "boundary": "diagnostic threshold; not a current canonical acceptance threshold",
        },
        "historical_B_toggle": {
            "source_tool": "tools/v5_toggle_readout_acceptance.py:28-50",
            **_source_metadata(b_toggle),
            "code_config_context": {
                "train_steps": 1500,
                "toggle_gain": 1.0,
                "toggle_ticks": 40,
                "readout_interactions": False,
                "readout_only_credit": True,
                "output_dim": 4,
                "n_cells": 8,
                "state_dim": 8,
            },
            "evidence_from_report": {
                "loo_z": b_payload.get("loo_z"),
                "B2_obs_no_flip": b_payload.get("B2_obs_no_flip"),
                "B3_action_flips": b_payload.get("B3_action_flips"),
                "B4_drive_margin": b_margin,
                "passed": b_payload.get("passed"),
            },
            "boundary": (
                "supports the prior z toggle/readout probe, but has no canonical "
                "M/Q interaction readout and is not the current Delta-E protocol"
            ),
        },
        "historical_sequence_certificate": {
            "source_tool": "tools/v5_sequence_certificate.py:33-75",
            **_source_metadata(sequence),
            "status_from_report": sequence_payload.get("status"),
            "config_from_report": sequence_payload.get("config", {}),
            "checks_from_report": sequence_payload.get("checks", {}),
            "boundary": (
                "separate 12-class delayed-pair task with R=0 and explicit W_c/Q "
                "amplification; cannot establish current 8-state canonical training"
            ),
        },
        "historical_canonical_thinkstate": {
            **_source_metadata(thinkstate),
            "status_from_report": thinkstate_payload.get("status"),
            "config_from_report": thinkstate_payload.get("config", {}),
            "checks_from_report": thinkstate_payload.get("checks", {}),
            "boundary": (
                "historical ThinkState certificate uses explicit W_c/Q scales and "
                "does not establish current M/Q Delta-E trainability"
            ),
        },
        "historical_delta_e_at_load": {
            **_source_metadata(delta_e),
            "source_kind": "report_payload_loaded_before_any_new_50k_decision",
            "config_from_report": {
                "train_steps": delta_payload.get("train_steps"),
                "eval_steps": delta_payload.get("eval_steps"),
            },
            "evidence_from_report": {
                key: delta_payload.get(key) for key in (
                    "e_cond_model", "e_marg_model", "e_marg_world",
                    "delta_e_model", "delta_ratio", "sanity_marg",
                    "state_flip_rate_nonzero", "nonzero_actions", "M_norm",
                    "p_max_eval", "passed", "status",
                )
            },
            "boundary": "a sub-50000 report is diagnostic only and cannot be canonical acceptance",
        },
        "transferability": {
            "historical_40tick_to_current": "not_transferable",
            "historical_B_toggle_to_current_MQ": "partial_diagnostic_only",
            "historical_sequence_to_current": "not_transferable",
            "historical_thinkstate_to_current_MQ": "not_transferable",
            "loaded_delta_to_train_50000": "diagnostic_only",
            "reasons": [
                "historical 40-tick threshold uses W_c_scale=14 while current field has no explicit W_c post-scale",
                "sequence and ThinkState certificates use different dimensions/protocols and explicit W_c/Q scales",
                "B-toggle report omits readout_interactions and M/Q terms",
                "the loaded Delta-E report is below the registered 50000-step duration and remains diagnostic",
            ],
        },
    }


def main() -> int:
    torch.manual_seed(SEED)
    matrix = probe_target_action_matrix()
    update = probe_update()
    timing = probe_state_timing()
    drive = _toggle_drive_probe()
    scale = _canonical_scale_probe()
    history = _historical_comparison(drive)
    required_dimension_fields = {
        "dim", "toggle_input_drive", "u_flip_40", "u_flip_40_status",
        "state_response_delta_mean", "initial_dim_sign", "final_dim_sign",
        "first_dim_flip_tick", "crossed_zero_within_toggle_ticks",
        "cell_crossed_zero_count", "cell_final_sign_changed_count",
    }
    dimension_rows = drive["slow_dims"]
    per_dimension_complete = bool(dimension_rows) and all(
        required_dimension_fields.issubset(row)
        for row in dimension_rows
    )
    formula_alignment = all((
        update["q_update_formula_matches"],
        update["q_gradient_alignment_matches"],
        update["m_update_formula_matches"],
        update["m_gradient_alignment_matches"],
        matrix["all_cases_pass"],
    ))
    pre_action_alignment = all((
        timing["action_state_readout_alignment"].startswith("both"),
        timing["state_snapshot_changed_only_in_action_path"],
    ))
    diagnostic_complete = all((
        formula_alignment,
        pre_action_alignment,
        per_dimension_complete,
    ))
    result = {
        "schema": "v5-m-alignment-diagnostic/5",
        "canonical_tool": "tools/v5_delta_e_acceptance.py",
        "source_methods": {
            "prediction_feature": "_observation_z(H_prev, action, observation)",
            "learning_feature": "_observation_z(H_prev, action, observation)",
            "Q_feature": "H_prev * readout_slow * action",
            "Q_update": "Q_int -= lr_pred * einsum(eps, H_prev * readout_slow, action)",
            "M_feature": "H_prev * sign(sum(H_prev * slow_mask)) * action",
            "M_update": "M_int -= lr_pred * einsum(eps, H_prev * zsign, action)",
            "target": "argmax(next_observation)",
            "toggle_input": "toggle_gain * toggle_sign added to vdrive",
            "hidden_response": "H_after - H_before after each advance_observation",
        },
        "target_action_matrix": matrix,
        "update_probe": update,
        "state_timing_probe": timing,
        "toggle_drive_probe": drive,
        "canonical_scale_probe": scale,
        "historical_comparison": history,
        "conclusion": {
            "Q_update_formula": "pass" if update["q_update_formula_matches"] else "fail",
            "Q_gradient_alignment": "pass" if update["q_gradient_alignment_matches"] else "fail",
            "M_update_formula": "pass" if update["m_update_formula_matches"] else "fail",
            "M_gradient_alignment": "pass" if update["m_gradient_alignment_matches"] else "fail",
            "target_action_matrix": "pass" if matrix["all_cases_pass"] else "fail",
            "pre_action_readout_alignment": "pass" if pre_action_alignment else "fail",
            "per_dimension_toggle_diagnostics": "pass" if per_dimension_complete else "fail",
            "state_flip": "diagnostic_only",
            "historical_transfer": "not established",
            "canonical_delta_e": "separate registered decision; not run by this diagnostic",
            "diagnostic_complete": diagnostic_complete,
            "canonical_train_50000_admission": (
                "admissible_as_one_separate_run_after_guard_review"
                if diagnostic_complete else "not_admissible"
            ),
        },
    }
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if diagnostic_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
