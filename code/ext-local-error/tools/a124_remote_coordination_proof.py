"""Exact theorem checks for remote tangential structural coordination.

This is not a morphology experiment. It verifies the hypotheses of the
Metzler/maintenance sign theorem used in THEORY §31.13.
"""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import brain3.validated_response as vr

REPORT=ROOT/'reports'/'a124_remote_coordination_proof.json'

def strongly_connected(adj):
    n=len(adj)
    for s in range(n):
        seen={s}; q=[s]
        while q:
            u=q.pop()
            for v in adj[u]:
                if v not in seen: seen.add(v); q.append(v)
        if len(seen)!=n: return False
    return True

def main():
    fx=vr.build_d4_symmetric_validated_fixture()
    # Structure perturbations do not perturb source inventory initially, and
    # source row has no dependence on env/material states, so its tangent stays 0.
    nred=fx.n_env+fx.n_material
    Mr=[row[:nred] for row in fx.M[:nred]]
    offdiag_nonnegative=all(Mr[i][j]>=0 for i in range(nred) for j in range(nred) if i!=j)
    adj=[[] for _ in range(nred)]
    for j in range(nred):
        for i in range(nred):
            if i!=j and Mr[i][j]>0:
                adj[j].append(i)
    irreducible=strongly_connected(adj)
    # +x tangential = col 4; -x tangential = col 7. Both have trace 1 but
    # exactly zero active mechanical forcing on the radial-only contacts.
    tangential_cols=(4,7)
    tangential_force_zero=all(all(fx.Bx_unit[r][c]==0 for r in range(fx.n_x)) for c in tangential_cols)
    distinct_owners=fx.probe_owner[4]!=fx.probe_owner[7]
    positive_maintenance=fx.maintenance_rate>0
    positive_kappa=fx.kappa_s>0
    material_initial_positive=all(x>0 for x in fx.y0[fx.n_env:fx.n_env+fx.n_material])
    source_tangent_decoupled=all(fx.M[fx.source_y_index][j]==0 for j in range(nred))
    checks={
        'reduced_resource_generator_Metzler':offdiag_nonnegative,
        'reduced_env_material_graph_irreducible':irreducible,
        'plus_minus_x_tangential_active_force_exactly_zero':tangential_force_zero,
        'persistent_and_probe_are_different_material_units':distinct_owners,
        'maintenance_rate_strictly_positive':positive_maintenance,
        'inventory_kappa_strictly_positive':positive_kappa,
        'baseline_material_resources_strictly_positive_initially':material_initial_positive,
        'source_tangent_decoupled_from_structure_perturbations':source_tangent_decoupled,
    }
    passed=all(checks.values())
    result={
        'gate':'A124_remote_cross_material_coordination_sign_theorem',
        'scope':'exact hypotheses only; theorem gives D_{S_-x,T}^+ g_{+x,T}>0; no numeric lifetime scan or morphology',
        'witness':{'persistent_material':'-x arm','probe_material':'+x arm','direction':'tangential'},
        'theorem_chain':[
            'tangential structures exert zero mechanical force -> geometry fixed',
            'resource tangent source state remains zero -> 9-state env/material Metzler system',
            'irreducible Metzler semigroup is strictly positive for t>0',
            'inventory debit and maintenance forcing make each first resource tangent strictly negative at every env/material node for t>0',
            'phi_prime(e)>0 and maintenance_rate>0 make the mixed resource forcing strictly positive on the two structure-support nodes',
            'positive semigroup makes mixed +x material-resource tangent strictly positive for t>0',
            'rho^2 integral exp(-rho t) Z_e,+x dt is therefore strictly positive'
        ],
        'checks':checks,'passed':passed,
    }
    REPORT.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if passed else 1
if __name__=='__main__': raise SystemExit(main())
