"""Single pre-registered A124 validated truth-ball computation.

Frozen before result readout in docs/PROJECT_ROADMAP.md:
- THEORY.md §28.9 D4 fixture
- probe_mean_lifetime = 1 (fixture default)
- horizon T = 20
- proof step h = 1/100

No CLI parameters are accepted.  This is not a scan, morphology run, division
run, learning run, or training run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain3.validated_response import (  # noqa: E402
    Q,
    CertificateControls,
    certify_d4_truth_ball,
    fraction_decimal,
    fraction_exact,
    sqrt_upper,
)

REPORT = ROOT / "reports" / "a124_validated_truth_ball.json"
CHECKPOINT = ROOT / "reports" / "a124_validated_truth_ball.checkpoint.json"


def main() -> int:
    controls = CertificateControls(horizon=Q(20), step=Q(1, 100))
    cert = certify_d4_truth_ball(
        controls,
        checkpoint_path=CHECKPOINT,
        checkpoint_every=25,
    )

    materials = []
    existence_proved = False
    any_positive_proved = False
    any_anisotropy_proved = False

    for m in cert.materials:
        disc = (m.tensor_xx - m.tensor_yy) ** 2 + Q(4) * m.tensor_xy * m.tensor_xy
        disc_hi = sqrt_upper(disc, bits=controls.sqrt_bits)
        lambda_max_centre_upper = (m.tensor_xx + m.tensor_yy + disc_hi) / 2
        lambda_max_truth_upper = lambda_max_centre_upper + m.tensor_radius
        negative_proved = lambda_max_truth_upper < 0

        both = m.positive_proved and m.anisotropy_proved
        existence_proved = existence_proved or both
        any_positive_proved = any_positive_proved or m.positive_proved
        any_anisotropy_proved = any_anisotropy_proved or m.anisotropy_proved

        materials.append(
            {
                "material": m.material,
                "coordinate_centres_decimal": [
                    fraction_decimal(x, 18) for x in m.coordinate_centres
                ],
                "coordinate_radii_decimal": [
                    fraction_decimal(x, 18) for x in m.coordinate_radii
                ],
                "tensor_center_decimal": {
                    "xx": fraction_decimal(m.tensor_xx, 18),
                    "xy": fraction_decimal(m.tensor_xy, 18),
                    "yy": fraction_decimal(m.tensor_yy, 18),
                },
                "tensor_radius_decimal": fraction_decimal(m.tensor_radius, 18),
                "lambda_max_center_lower_decimal": fraction_decimal(
                    m.lambda_max_centre_lower, 18
                ),
                "lambda_max_truth_upper_decimal": fraction_decimal(
                    lambda_max_truth_upper, 18
                ),
                "anisotropy_center_lower_decimal": fraction_decimal(
                    m.anisotropy_centre_lower, 18
                ),
                "positive_margin_lower_decimal": fraction_decimal(
                    m.positive_margin_lower, 18
                ),
                "anisotropy_margin_lower_decimal": fraction_decimal(
                    m.anisotropy_margin_lower, 18
                ),
                "positive_proved": m.positive_proved,
                "negative_proved": negative_proved,
                "anisotropy_proved": m.anisotropy_proved,
                "positive_anisotropic_proved": both,
            }
        )

    if existence_proved:
        gate_outcome = "positive_anisotropic_zero_birth_proved"
    elif any_positive_proved or any_anisotropy_proved:
        gate_outcome = "partial_only_not_full_gate"
    else:
        gate_outcome = "not_proved_by_frozen_truth_ball"

    result = {
        "gate": "A124_single_validated_G_tau_truth_ball",
        "scope": "single frozen D4 read-only certificate; no scan, morphology, division, learning, or training",
        "pre_registered_controls": {
            "probe_mean_lifetime": "1",
            "horizon_T": "20",
            "proof_step_h": "1/100",
            "numerical_guard_bits": controls.numerical_guard_bits,
            "proof_bits": controls.proof_bits,
            "centre_bits_minimum": controls.centre_bits,
            "sqrt_bits": controls.sqrt_bits,
        },
        "certificate_summary": {
            "max_baseline_radius_decimal": fraction_decimal(cert.max_baseline_radius, 18),
            "max_finite_radius_decimal": fraction_decimal(cert.max_finite_radius, 18),
            "max_baseline_radius_exact": fraction_exact(cert.max_baseline_radius),
            "max_finite_radius_exact": fraction_exact(cert.max_finite_radius),
        },
        "materials": materials,
        "gate_outcome": gate_outcome,
        "positive_anisotropic_existence_proved": existence_proved,
        "computation_completed": True,
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    CHECKPOINT.unlink(missing_ok=True)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
