// Non-Python verification: online growth with a Dirichlet-Process / CRP prior.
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
function fitWindow(X, Y, d, lambda = 1e-3, steps = 250, lr = 0.1) {
  const w = new Float64Array(d);
  const n = X.length;
  for (let s = 0; s < steps; s++) {
    const g = new Float64Array(d);
    for (let i = 0; i < n; i++) {
      const e = dot(w, X[i]) - Y[i];
      for (let j = 0; j < d; j++) g[j] += e * X[i][j];
    }
    for (let j = 0; j < d; j++) w[j] -= lr * (g[j] / n + lambda * w[j]);
  }
  return w;
}

function run(seed, mode, K = 4, d = 6, T = 2000, switchEvery = 250, noise = 0.05, maxB = 8) {
  const dataRandn = randnGen(mulberry32(seed));
  const initRandn = randnGen(mulberry32(seed + 1000));
  const Wt = new Array(K);
  for (let k = 0; k < K; k++) {
    Wt[k] = new Float64Array(d);
    for (let j = 0; j < d; j++) Wt[k][j] = dataRandn();
  }
  const experts = []; // {w, varp, n}
  function addExpert(w, varp, n) { experts.push({ w: Float64Array.from(w), varp, n }); }
  if (mode === "fixed1") addExpert(new Float64Array(d), 0.25, 1);
  if (mode === "fixed4") for (let k = 0; k < K; k++) addExpert(new Float64Array(d), 0.25, 1);
  if (mode === "dp") {
    const w = new Float64Array(d); for (let j = 0; j < d; j++) w[j] = initRandn();
    addExpert(w, 0.5, 1);
  }
  const windowX = [], windowY = [];
  let winW = new Float64Array(d), winVar = 1.0;
  const lr = 0.02, alphaVar = 0.05, alphaDP = 1.0;
  let mse = 0, cnt = 0, lastGrowth = -1000;

  for (let t = 0; t < T; t++) {
    const k = Math.floor(t / switchEvery) % K;
    const x = new Float64Array(d); for (let j = 0; j < d; j++) x[j] = dataRandn();
    const y = dot(x, Wt[k]) + noise * dataRandn();
    windowX.push(x); windowY.push(y);
    if (windowX.length > 60) { windowX.shift(); windowY.shift(); }
    if (t % 10 === 0 && windowX.length >= 10) {
      winW = fitWindow(windowX, windowY, d);
      let res = 0;
      for (let i = 0; i < windowX.length; i++) { const e = dot(winW, windowX[i]) - windowY[i]; res += e * e; }
      winVar = Math.max(res / windowX.length + 1e-3, 1e-3);
    }

    if (mode === "fixed1") {
      const e = dot(experts[0].w, x) - y;
      for (let j = 0; j < d; j++) experts[0].w[j] -= lr * e * x[j];
      if (t >= T / 2) { mse += e * e; cnt++; }
      continue;
    }
    if (mode === "fixed4") {
      const bi = k;
      const e = dot(experts[bi].w, x) - y;
      for (let j = 0; j < d; j++) experts[bi].w[j] -= lr * e * x[j];
      if (t >= T / 2) { mse += e * e; cnt++; }
      continue;
    }

    const B = experts.length;
    const logs = new Float64Array(B + 1);
    const logPriorDen = Math.log(t + alphaDP);
    let maxLog = -Infinity;
    for (let i = 0; i < B; i++) {
      const e = dot(experts[i].w, x) - y;
      logs[i] = Math.log(experts[i].n + 1e-9) - logPriorDen + logGauss(e, Math.max(experts[i].varp, 1e-4));
      if (logs[i] > maxLog) maxLog = logs[i];
    }
    // virtual new component: posterior predictive from the recent window
    const eNew = dot(winW, x) - y;
    logs[B] = Math.log(alphaDP) - logPriorDen + logGauss(eNew, Math.max(winVar, 1e-4));
    if (logs[B] > maxLog) maxLog = logs[B];
    let Z = 0; for (let i = 0; i <= B; i++) { logs[i] = Math.exp(logs[i] - maxLog); Z += logs[i]; }
    const r = new Float64Array(B + 1); for (let i = 0; i <= B; i++) r[i] = logs[i] / Z;

    // DP predictive mean (existing + virtual new)
    let yhat = 0;
    for (let i = 0; i < B; i++) yhat += r[i] * dot(experts[i].w, x);
    yhat += r[B] * dot(winW, x);
    if (t >= T / 2) { const e = yhat - y; mse += e * e; cnt++; }

    // update existing experts (responsibility-squared gate)
    for (let i = 0; i < B; i++) {
      const e = dot(experts[i].w, x) - y;
      const eff = r[i] * r[i];
      for (let j = 0; j < d; j++) experts[i].w[j] -= lr * eff * e * x[j];
      experts[i].varp = (1 - alphaVar * r[i]) * experts[i].varp + alphaVar * r[i] * e * e;
      if (experts[i].varp < 1e-4) experts[i].varp = 1e-4;
      experts[i].n += r[i];
    }

    // instantiate the virtual component only when it wins responsibility
    if (mode === "dp" && B < maxB && t > switchEvery && t - lastGrowth > 80 && r[B] > 0.5) {
      addExpert(winW, winVar, 1.0);
      lastGrowth = t;
    }
  }
  return { mse: mse / cnt, B: experts.length };
}

console.log("=== DP/CRP online growth vs baselines (K=4, T=2000, 10 seeds) ===");
console.log("mode\tMSE mean\tMSE std\tB mean");
const seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
for (const mode of ["fixed1", "fixed4", "dp"]) {
  const vals = seeds.map(s => run(s, mode));
  const mses = vals.map(v => v.mse), Bs = vals.map(v => v.B);
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
  console.log(`${mode}\t${mean(mses).toFixed(4)}\t${std(mses).toFixed(4)}\t${mean(Bs).toFixed(2)}`);
}
