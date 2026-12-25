// Non-Python verification: online switching tasks with a temporal mixture (HMM forward filter).
// Node.js only. No external deps.

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randnGen(rng) {
  return function () {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function logGauss(e, v) { return -0.5 * Math.log(2 * Math.PI * v) - (e * e) / (2 * v); }

function run(seed, mode, Ktrue = 4, Kmodel = 4, d = 6, T = 2000, switchEvery = 250, noise = 0.05) {
  const dataRandn = randnGen(mulberry32(seed));
  const initRandn = randnGen(mulberry32(seed + 1000));
  const Wt = new Array(Ktrue);
  for (let k = 0; k < Ktrue; k++) {
    Wt[k] = new Float64Array(d);
    for (let j = 0; j < d; j++) Wt[k][j] = dataRandn();
  }
  if (mode === "fixed1" || mode === "fixed4") {
    const B = mode === "fixed1" ? 1 : Ktrue;
    const experts = new Array(B);
    for (let k = 0; k < B; k++) {
      experts[k] = new Float64Array(d);
      for (let j = 0; j < d; j++) experts[k][j] = initRandn();
    }
    let mse = 0, cnt = 0;
    const lr = 0.02;
    for (let t = 0; t < T; t++) {
      const k = Math.floor(t / switchEvery) % Ktrue;
      const x = new Float64Array(d); for (let j = 0; j < d; j++) x[j] = dataRandn();
      const y = dot(x, Wt[k]) + noise * dataRandn();
      const bi = mode === "fixed1" ? 0 : k;
      const e = dot(experts[bi], x) - y;
      for (let j = 0; j < d; j++) experts[bi][j] -= lr * e * x[j];
      if (t >= T / 2) { mse += e * e; cnt++; }
    }
    return { mse: mse / cnt, B };
  }

  // HMM mixture
  const K = Kmodel;
  const experts = new Array(K);
  const varp = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    experts[k] = new Float64Array(d);
    for (let j = 0; j < d; j++) experts[k][j] = initRandn();
    varp[k] = 0.25;
  }
  // sticky transition matrix
  let Tr = new Array(K);
  for (let i = 0; i < K; i++) {
    Tr[i] = new Float64Array(K);
    for (let j = 0; j < K; j++) Tr[i][j] = (i === j ? 0.9 : 0.1 / (K - 1));
  }
  let alpha = new Float64Array(K); for (let k = 0; k < K; k++) alpha[k] = 1 / K;
  const lr = 0.02, alphaVar = 0.05, betaT = 0.02;
  let mse = 0, cnt = 0;
  const usage = new Float64Array(K);

  for (let t = 0; t < T; t++) {
    const k = Math.floor(t / switchEvery) % Ktrue;
    const x = new Float64Array(d); for (let j = 0; j < d; j++) x[j] = dataRandn();
    const y = dot(x, Wt[k]) + noise * dataRandn();

    // forward predict
    const pred = new Float64Array(K);
    for (let j = 0; j < K; j++) {
      let s = 0;
      for (let i = 0; i < K; i++) s += alpha[i] * Tr[i][j];
      pred[j] = s;
    }
    // likelihood
    const lik = new Float64Array(K);
    const logs = new Float64Array(K);
    let maxLog = -Infinity;
    for (let j = 0; j < K; j++) {
      const e = dot(experts[j], x) - y;
      logs[j] = Math.log(Math.max(pred[j], 1e-12)) + logGauss(e, Math.max(varp[j], 1e-4));
      if (logs[j] > maxLog) maxLog = logs[j];
    }
    let Z = 0; for (let j = 0; j < K; j++) { lik[j] = Math.exp(logs[j] - maxLog); Z += lik[j]; }
    const newAlpha = new Float64Array(K);
    for (let j = 0; j < K; j++) { newAlpha[j] = lik[j] / Z; }

    // transition update (expected counts)
    let xisum = 0;
    const xi = new Array(K);
    for (let i = 0; i < K; i++) {
      xi[i] = new Float64Array(K);
      for (let j = 0; j < K; j++) {
        // xi_ij = alpha_i * T_ij * p(y|j) / Z (use lik[j] as unnormalized posterior)
        xi[i][j] = alpha[i] * Tr[i][j] * lik[j];
        xisum += xi[i][j];
      }
    }
    for (let i = 0; i < K; i++) {
      let rowsum = 0;
      for (let j = 0; j < K; j++) { xi[i][j] /= (xisum + 1e-12); rowsum += xi[i][j]; }
      for (let j = 0; j < K; j++) {
        Tr[i][j] = (1 - betaT) * Tr[i][j] + betaT * (xi[i][j] / (rowsum + 1e-12));
      }
      // renormalize row
      let s = 0; for (let j = 0; j < K; j++) s += Tr[i][j];
      for (let j = 0; j < K; j++) Tr[i][j] /= s;
    }

    // prediction
    let yhat = 0;
    for (let j = 0; j < K; j++) yhat += newAlpha[j] * dot(experts[j], x);
    if (t >= T / 2) { const e = yhat - y; mse += e * e; cnt++; }
    for (let j = 0; j < K; j++) usage[j] += newAlpha[j];

    // update experts (responsibility-squared gate) and variances
    for (let j = 0; j < K; j++) {
      const e = dot(experts[j], x) - y;
      const eff = newAlpha[j] * newAlpha[j];
      for (let q = 0; q < d; q++) experts[j][q] -= lr * eff * e * x[q];
      varp[j] = (1 - alphaVar * newAlpha[j]) * varp[j] + alphaVar * newAlpha[j] * e * e;
      if (varp[j] < 1e-4) varp[j] = 1e-4;
    }
    alpha = newAlpha;
  }
  // effective regimes: usage mass > 1% of total
  let eff = 0; const total = usage.reduce((a, b) => a + b, 0);
  for (let j = 0; j < K; j++) if (usage[j] / total > 0.01) eff++;
  return { mse: mse / cnt, B: eff };
}

console.log("=== Temporal mixture (HMM forward) vs baselines (K=4 tasks, T=2000, 10 seeds) ===");
console.log("mode\tMSE mean\tMSE std\tB/effective");
const seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
for (const mode of ["fixed1", "fixed4", "hmm4", "hmm8"]) {
  const vals = seeds.map(s => run(s, mode, 4, mode === "hmm8" ? 8 : 4));
  const mses = vals.map(v => v.mse), Bs = vals.map(v => v.B);
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
  console.log(`${mode}\t${mean(mses).toFixed(4)}\t${std(mses).toFixed(4)}\t${mean(Bs).toFixed(2)}`);
}
