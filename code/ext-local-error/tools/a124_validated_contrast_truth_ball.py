"""Single pre-registered A124 direct-contrast validated truth ball.

Frozen before result readout in docs/PROJECT_ROADMAP.md:
- THEORY.md §28.9 D4 fixture
- THEORY.md §28.13 exact direct contrasts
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
    certify_d4_contrast_truth_ball,
    fraction_decimal,
    fraction_exact,
)

REPORT = ROOT / "reports" / "a124_validated_contrast_truth_ball.json"
CHECKPOINT = ROOT / "reports" / "a124_validated_contrast_truth_ball.checkpoint.json"


def main() -> int:
    controls = CertificateControls(horizon=Q(20), step=Q(1, 100))
    cert = certify_d4_contrast_truth_ball(
        controls,
        checkpoint_path=CHECKPOINT,
        checkpoint_every=25,
    )

    materials = []
    existence_proved = False
    for m in cert.materials:
        both = m.positive_anisotropic_proved
        existence_proved = existence_proved or both
        materials.append(
            {
                "material": m.material,
                "sum_center_decimal": fraction_decimal(m.sum_centre, 18),
                "sum_radius_decimal": fraction_decimal(m.sum_radius, 18),
                "diff_center_decimal": fraction_decimal(m.diff_centre, 18),
                "diff_radius_decimal": fraction_decimal(m.diff_radius, 18),
                "anisotropy_lower_decimal": fraction_decimal(m.anisotropy_lower, 18),
                "lambda_max_lower_decimal": fraction_decimal(m.lambda_max_lower, 18),
                "sum_center_exact": fraction_exact(m.sum_centre),
                "sum_radius_exact": fraction_exact(m.sum_radius),
                "diff_center_exact": fraction_exact(m.diff_centre),
                "diff_radius_exact": fraction_exact(m.diff_radius),
                "anisotropy_lower_exact": fraction_exact(m.anisotropy_lower),
                "lambda_max_lower_exact": fraction_exact(m.lambda_max_lower),
                "positive_proved": m.positive_proved,
                "anisotropy_proved": m.anisotropy_proved,
                "positive_anisotropic_proved": both,
            }
        )

    gate_outcome = (
        "positive_anisotropic_zero_birth_proved"
        if existence_proved
        else "not_proved_by_frozen_direct_contrast_truth_ball"
    )
    result = {
        "gate": "A124_single_validated_direct_contrast_G_tau_truth_ball",
        "scope": "single frozen D4 read-only direct-contrast certificate; no scan, morphology, division, learning, or training",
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
