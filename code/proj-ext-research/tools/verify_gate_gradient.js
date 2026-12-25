// Node.js only. Finite-difference audit of the detached-feature gate objective.
const V = 5;
const target = 2;
const lookupProb = 0.17;
const lookupFeat = [1.7, 0.42, 3.0, 0.0];
const mean = Array(9).fill(0);
const std = Array(9).fill(1);
const w = [0.2, -0.3, 0.4, 0.1, -0.2, 0.15, 0.25, -0.1, 0.05];
const logits = [0.3, -0.7, 1.1, 0.4, -0.2];

function softmax(z) {
  const mx = Math.max(...z);
  const ex = z.map(x => Math.exp(x - mx));
  const sum = ex.reduce((a, b) => a + b, 0);
  return ex.map(x => x / sum);
}

function features(p) {
  const hn = -p.reduce((s, x) => s + x * Math.log(Math.max(x, 1e-12)), 0);
  const mn = Math.max(...p);
  const [hl, ml, lr, unk] = lookupFeat;
  return [1, hn, hl, mn, ml, hn - hl, mn - ml, lr, unk]
    .map((x, j) => j === 0 ? 1 : (x - mean[j]) / std[j]);
}

const p = softmax(logits);
const f = features(p);
const z = w.reduce((s, x, j) => s + x * f[j], 0);
const lam = 1 / (1 + Math.exp(-z));
const pn = p[target];
const mix = lam * pn + (1 - lam) * lookupProb;

function loss(fixedFeatures, gateLogit) {
  const lambda = 1 / (1 + Math.exp(-gateLogit));
  const mixed = lambda * pn + (1 - lambda) * lookupProb;
  return -Math.log(Math.max(mixed, 1e-12)) + 0.001 * gateLogit * gateLogit;
}

const analyticLogits = p.map((pv, v) => lam * pn / Math.max(mix, 1e-12) * (pv - (v === target ? 1 : 0)));
const numericLogits = logits.map((_, v) => {
  const zp = logits.slice();
  const zm = logits.slice();
  zp[v] += 1e-5;
  zm[v] -= 1e-5;
  const evalLoss = zz => {
    const py = softmax(zz)[target];
    const lambda = 1 / (1 + Math.exp(-z));
    const mixed = lambda * py + (1 - lambda) * lookupProb;
    return -Math.log(Math.max(mixed, 1e-12)) + 0.001 * z * z;
  };
  return (evalLoss(zp) - evalLoss(zm)) / 2e-5;
});

const analyticGate = -(pn - lookupProb) / Math.max(mix, 1e-12) * lam * (1 - lam) + 0.002 * z;
const numericGate = (loss(f, z + 1e-5) - loss(f, z - 1e-5)) / 2e-5;
const analyticW = f.map(x => analyticGate * x);
const numericW = w.map((_, j) => {
  const wp = w.slice();
  const wm = w.slice();
  wp[j] += 1e-5;
  wm[j] -= 1e-5;
  const zp = wp.reduce((s, x, k) => s + x * f[k], 0);
  const zm = wm.reduce((s, x, k) => s + x * f[k], 0);
  return (loss(f, zp) - loss(f, zm)) / 2e-5;
});

function maxError(a, b) {
  return Math.max(...a.map((x, i) => Math.abs(x - b[i])));
}

const legacyLogits = analyticLogits.map(x => -x);
const legacyGate = (-(pn - lookupProb) / Math.max(mix, 1e-12) + 0.002 * z) * lam * (1 - lam);
const logitError = maxError(analyticLogits, numericLogits);
const gateError = Math.abs(analyticGate - numericGate);
const wError = maxError(analyticW, numericW);
const legacyError = maxError(legacyLogits, numericLogits);
const legacyGateError = Math.abs(legacyGate - numericGate);

console.log(`dlogits correct-sign max_err=${logitError.toExponential(3)}; legacy-sign max_err=${legacyError.toExponential(3)}`);
console.log(`gate-logit abs_err=${gateError.toExponential(3)}; legacy-regulator abs_err=${legacyGateError.toExponential(3)}; gradW max_err=${wError.toExponential(3)}`);
if (logitError > 1e-7 || gateError > 1e-7 || wError > 1e-7) throw new Error("gate gradient finite-difference audit failed");
if (legacyError < 1e-3) throw new Error("legacy sign was not detected as wrong");
if (legacyGateError < 1e-4) throw new Error("legacy regulator chain factor was not detected as wrong");
console.log("PASS: dlogits=lam*p_target/mix*(p-onehot); gate derivative=-(p_target-q)/mix*lam*(1-lam)+0.002*z; both legacy errors rejected.");

const D = 2;
const K = 2;
const context = [0, 2];
const E0 = [0.2, -0.1, 0.05, 0.3, -0.2, 0.15, 0.1, -0.25, 0.4, 0.2];
const U0 = [0.3, -0.2, 0.1, 0.25, -0.15, 0.2, 0.05, -0.1, 0.2, 0.15];
const b0 = [0.05, -0.03, 0.02, 0.01, -0.04];

function modelProbs(E, U, b) {
  const h = Array(D).fill(0);
  for (const c of context) for (let q = 0; q < D; q++) h[q] += E[c * D + q];
  const logits = Array(V);
  for (let v = 0; v < V; v++) {
    let s = b[v];
    for (let q = 0; q < D; q++) s += h[q] * U[q * V + v];
    logits[v] = s;
  }
  return { h, logits, p: softmax(logits) };
}

const base = modelProbs(E0, U0, b0);
const fixedF = features(base.p);
const fixedZ = w.reduce((s, x, j) => s + x * fixedF[j], 0);
const fixedLam = 1 / (1 + Math.exp(-fixedZ));
const fixedPn = base.p[target];
const fixedMix = fixedLam * fixedPn + (1 - fixedLam) * lookupProb;

function fullLoss(E, U, b, W) {
  const pp = modelProbs(E, U, b).p;
  const py = pp[target];
  const gateLogit = W.reduce((s, x, j) => s + x * fixedF[j], 0);
  const lambda = 1 / (1 + Math.exp(-gateLogit));
  const mixed = lambda * py + (1 - lambda) * lookupProb;
  return -Math.log(Math.max(mixed, 1e-12)) + 0.001 * gateLogit * gateLogit;
}

const dl = base.p.map((pv, v) => fixedLam * fixedPn / Math.max(fixedMix, 1e-12) * (pv - (v === target ? 1 : 0)));
const gh = Array(D).fill(0);
const gU = Array(D * V).fill(0);
const gb = Array(V).fill(0);
const gE = Array(V * D).fill(0);
for (let v = 0; v < V; v++) {
  gb[v] = dl[v];
  for (let q = 0; q < D; q++) {
    gU[q * V + v] = base.h[q] * dl[v];
    gh[q] += dl[v] * U0[q * V + v];
  }
}
for (const c of context) for (let q = 0; q < D; q++) gE[c * D + q] += gh[q];
const fullGate = -(fixedPn - lookupProb) / Math.max(fixedMix, 1e-12) * fixedLam * (1 - fixedLam) + 0.002 * fixedZ;
const gW = fixedF.map(x => fullGate * x);

function numericParamGradient(values, offset) {
  const plus = values.slice();
  const minus = values.slice();
  plus[offset] += 1e-5;
  minus[offset] -= 1e-5;
  const lp = fullLoss(plus.slice(0, V * D), plus.slice(V * D, V * D + D * V), plus.slice(V * D + D * V, V * D + D * V + V), plus.slice(V * D + D * V + V));
  const lm = fullLoss(minus.slice(0, V * D), minus.slice(V * D, V * D + D * V), minus.slice(V * D + D * V, V * D + D * V + V), minus.slice(V * D + D * V + V));
  return (lp - lm) / 2e-5;
}

const params = [...E0, ...U0, ...b0, ...w];
const numeric = params.map((_, i) => numericParamGradient(params, i));
const eChainError = maxError(gE, numeric.slice(0, V * D));
const uChainError = maxError(gU, numeric.slice(V * D, V * D + D * V));
const bChainError = maxError(gb, numeric.slice(V * D + D * V, V * D + D * V + V));
const wChainError = maxError(gW, numeric.slice(V * D + D * V + V));
console.log(`full-chain finite-difference max_err: E=${eChainError.toExponential(3)} U=${uChainError.toExponential(3)} b=${bChainError.toExponential(3)} W=${wChainError.toExponential(3)}`);
if (Math.max(eChainError, uChainError, bChainError, wChainError) > 1e-7) throw new Error("full gate training chain failed finite differences");
console.log("PASS: E/U/b/W analytic gradients match the full detached-feature mixture objective.");
