// verify_causal_direction.js
// Test target: M1 (A=U, Y=A) vs M2 (A=U, Y=U), U ~ Bern(1/2), from
// D:\研究\03-统一预测记忆-数学规格-v1.0.md:4232 (no-free-causality example).
// Judge J_obs : distinguish by observational distribution -> expected FAIL.
// Judge J_doA : distinguish by P(Y=1 | do(A=1)) -> expected PASS.
// Judge J_doY : distinguish by P(A=1 | do(Y=1)) -> expected FAIL (both 0.5).

const U = [0, 1]; // P(U=0)=P(U=1)=1/2

function observational(model) {
  const counts = {};
  for (const u of U) {
    const a = u;                         // A=U in both models
    const y = model === 'M1' ? a : u;    // M1: Y=A; M2: Y=U
    const k = a + ',' + y;
    counts[k] = (counts[k] || 0) + 1;
  }
  return counts;
}

function pY1GivenDoA1(model) {
  let s = 0;
  for (const u of U) {
    const A = 1;                         // forced by do(A=1)
    const y = model === 'M1' ? A : u;    // M1: Y=A; M2: Y=U, A severed from U
    s += y;
  }
  return s / U.length;
}

function pA1GivenDoY1(model) {
  let s = 0;
  for (const u of U) {
    const a = u;                         // A=U in both; Y is downstream, no back-path
    s += a;
  }
  return s / U.length;
}

const obs1 = observational('M1');
const obs2 = observational('M2');
const obsEqual = JSON.stringify(obs1) === JSON.stringify(obs2);
const p1 = pY1GivenDoA1('M1');
const p2 = pY1GivenDoA1('M2');
const gap = Math.abs(p1 - p2);
const q1 = pA1GivenDoY1('M1');
const q2 = pA1GivenDoY1('M2');

const result = {
  models: { M1: 'A=U, Y=A', M2: 'A=U, Y=U', U: 'Bern(1/2)' },
  observational: { M1: obs1, M2: obs2, identical: obsEqual },
  do_A_1: { P_Y1_M1: p1, P_Y1_M2: p2, abs_gap: gap },
  do_Y_1: { P_A1_M1: q1, P_A1_M2: q2, abs_gap: Math.abs(q1 - q2) },
  verdict: {
    J_obs_distinguishes: !obsEqual,
    J_doA_distinguishes: gap > 1e-9,
    J_doY_distinguishes: Math.abs(q1 - q2) > 1e-9,
    MEC_insufficient: obsEqual && gap > 1e-9
  }
};
console.log(JSON.stringify(result, null, 2));
