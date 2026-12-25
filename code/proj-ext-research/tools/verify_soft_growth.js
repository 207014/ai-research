// Non-Python verification: online growth with soft responsibilities.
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

function fitWindow(X, Y, d, lambda = 1e-3, steps = 400, lr = 0.1) {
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
  // Separate RNGs: identical data/tasks across modes; independent expert initialization.
  const dataRandn = randnGen(mulberry32(seed));
  const initRandn = randnGen(mulberry32(seed + 1000));

  const Wt = new Array(K);
  for (let k = 0; k < K; k++) {
    Wt[k] = new Float64Array(d);
    for (let j = 0; j < d; j++) Wt[k][j] = dataRandn();
  }
  const experts = []; // {w, varp, pi}
  const windowX = [], windowY = [];
  function addExpert(w, varp, pi) {
    experts.push({ w: Float64Array.from(w), varp, pi, low: 0 });
  }
  function mergeSimilar() {
    const B = experts.length;
    for (let i = 0; i < B; i++) for (let j = i + 1; j < B; j++) {
      let diff = 0;
      for (let m = 0; m < windowX.length; m++) {
        const d = dot(experts[i].w, windowX[m]) - dot(experts[j].w, windowX[m]);
        diff += d * d;
      }
      diff /= Math.max(windowX.length, 1);
      if (diff < 0.01) {
        const keep = experts[i].pi >= experts[j].pi ? i : j;
        const drop = keep === i ? j : i;
        experts[keep].pi += experts[drop].pi;
        experts[keep].varp = Math.min(experts[keep].varp, experts[drop].varp);
        experts.splice(drop, 1);
        return true;
      }
    }
    return false;
  }
  if (mode === "fixed1") addExpert(new Float64Array(d), 0.25, 1.0);
  if (mode === "fixed4") for (let k = 0; k < K; k++) addExpert(new Float64Array(d), 0.25, 1.0 / K);
  if (mode === "soft8") for (let k = 0; k < 8; k++) {
    const w = new Float64Array(d); for (let j = 0; j < d; j++) w[j] = initRandn();
    addExpert(w, 0.5, 1 / 8);
  }
  if (mode === "softgrowth" || mode === "softgrowth_np") {
    const w = new Float64Array(d); for (let j = 0; j < d; j++) w[j] = initRandn();
    addExpert(w, 0.5, 1.0);
  }
  const lr = 0.02, alphaPi = 0.01, alphaVar = 0.05;
  let errEMA = 0.01;
  let lastGrowth = -1000;
  let mse = 0, cnt = 0;
  let activeSum = 0, effSum = 0, metricCnt = 0; // post-observation responsibility diagnostics, not compute

  for (let t = 0; t < T; t++) {
    const k = Math.floor(t / switchEvery) % K;
    const x = new Float64Array(d); for (let j = 0; j < d; j++) x[j] = dataRandn();
    const y = dot(x, Wt[k]) + noise * dataRandn();
    windowX.push(x); windowY.push(y);
    if (windowX.length > 60) { windowX.shift(); windowY.shift(); }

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

    // soft mixture E-step
    let B = experts.length;
    const logs = new Float64Array(B);
    let maxLog = -Infinity;
    for (let i = 0; i < B; i++) {
      const e = dot(experts[i].w, x) - y;
      logs[i] = Math.log(Math.max(experts[i].pi, 1e-12)) + logGauss(e, Math.max(experts[i].varp, 1e-4));
      if (logs[i] > maxLog) maxLog = logs[i];
    }
    let Z = 0; for (let i = 0; i < B; i++) { logs[i] = Math.exp(logs[i] - maxLog); Z += logs[i]; }
    const r = new Float64Array(B); for (let i = 0; i < B; i++) r[i] = logs[i] / Z;
    let act = 0; for (let i = 0; i < B; i++) if (r[i] > 0.1) act++;
    let ent = 0; for (let i = 0; i < B; i++) if (r[i] > 1e-12) ent -= r[i] * Math.log(r[i]);
    const eff = Math.exp(ent);
    if (t >= T / 2) { activeSum += act; effSum += eff; metricCnt++; }
    let yhat = 0; for (let i = 0; i < B; i++) yhat += r[i] * dot(experts[i].w, x);
    const eMix = yhat - y;
    if (t >= T / 2) { mse += eMix * eMix; cnt++; }
    errEMA = (1 - 0.05) * errEMA + 0.05 * eMix * eMix;

    // M-step: responsibility-weighted LMS, pi, variance
    for (let i = 0; i < B; i++) {
      const e = dot(experts[i].w, x) - y;
      const eff = r[i] * r[i]; // responsibility-squared gate: low-responsibility experts are nearly frozen
      for (let j = 0; j < d; j++) experts[i].w[j] -= lr * eff * e * x[j];
      experts[i].varp = (1 - alphaVar * r[i]) * experts[i].varp + alphaVar * r[i] * e * e;
      if (experts[i].varp < 1e-4) experts[i].varp = 1e-4;
    }
    let pisum = 0;
    for (let i = 0; i < B; i++) { experts[i].pi = (1 - alphaPi) * experts[i].pi + alphaPi * r[i]; pisum += experts[i].pi; }
    for (let i = 0; i < B; i++) experts[i].pi /= pisum;
    // prior floor: inactive experts keep a chance to be re-discovered
    for (let i = 0; i < B; i++) experts[i].pi = Math.max(experts[i].pi, 1e-3);
    pisum = 0; for (let i = 0; i < B; i++) pisum += experts[i].pi;
    for (let i = 0; i < B; i++) experts[i].pi /= pisum;
    // MDL pruning: remove experts that stay unused for a long time
    for (let i = 0; i < B; i++) experts[i].low = experts[i].pi < 0.005 ? (experts[i].low || 0) + 1 : 0;
    if (mode === "softgrowth" && B > 1 && t % 50 === 0) {
      let drop = -1;
      for (let i = 0; i < B; i++) if ((experts[i].low || 0) > 250) { drop = i; break; }
      if (drop >= 0) {
        experts.splice(drop, 1);
        B = experts.length;
        let s = 0; for (let i = 0; i < B; i++) s += experts[i].pi;
        for (let i = 0; i < B; i++) experts[i].pi /= s;
      }
    }

    // growth on surprise (mixture predictive error EWMA)
    if ((mode === "softgrowth" || mode === "softgrowth_np") && B < maxB && t - lastGrowth > 80 && errEMA > 0.05) {
      // reactivation before growth: does an existing expert already explain the window?
      let bestWinErr = Infinity, bestWinIdx = -1;
      for (let i = 0; i < B; i++) {
        let err = 0;
        for (let m = 0; m < windowX.length; m++) {
          const e = dot(experts[i].w, windowX[m]) - windowY[m];
          err += e * e;
        }
        err /= windowX.length;
        if (err < bestWinErr) { bestWinErr = err; bestWinIdx = i; }
      }
      if (bestWinErr < 0.02) {
        experts[bestWinIdx].pi = Math.max(experts[bestWinIdx].pi, 1 / B);
        experts[bestWinIdx].varp = Math.max(bestWinErr + 1e-3, 1e-3);
        let s = 0; for (let i = 0; i < B; i++) s += experts[i].pi;
        for (let i = 0; i < B; i++) experts[i].pi /= s;
        lastGrowth = t;
        errEMA = 0.0025;
      } else {
        const w = fitWindow(windowX, windowY, d);
        let res = 0;
        for (let i = 0; i < windowX.length; i++) { const e = dot(w, windowX[i]) - windowY[i]; res += e * e; }
        const varp = Math.max(res / windowX.length + 1e-3, 1e-3);
        const piNew = 1 / (B + 1);
        for (let i = 0; i < B; i++) experts[i].pi *= B / (B + 1);
        addExpert(w, varp, piNew);
        if (mode === "softgrowth") while (mergeSimilar()) {}
        lastGrowth = t;
        errEMA = 0.0025;
      }
    }
  }
  const active = (mode === "fixed1" || mode === "fixed4") ? 1 : activeSum / Math.max(metricCnt, 1);
  const eff = (mode === "fixed1" || mode === "fixed4") ? 1 : effSum / Math.max(metricCnt, 1);
  return { mse: mse / cnt, B: experts.length, active, eff };
}

console.log("=== Online switching tasks: soft responsibilities vs hard assignment (K=4, T=2000, 10 seeds) ===");
console.log("mode\tMSE mean\tMSE std\tB mean\tposterior-active\tposterior-eff");
const seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
for (const mode of ["fixed1", "fixed4", "soft8", "softgrowth", "softgrowth_np"]) {
  const vals = seeds.map(s => run(s, mode));
  const mses = vals.map(v => v.mse), Bs = vals.map(v => v.B);
  const actives = vals.map(v => v.active), effs = vals.map(v => v.eff);
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
  console.log(`${mode}\t${mean(mses).toFixed(4)}\t${std(mses).toFixed(4)}\t${mean(Bs).toFixed(2)}\t${mean(actives).toFixed(2)}\t${mean(effs).toFixed(2)}`);
}
console.log("conclusion: active/eff are post-observation responsibility diagnostics; this tool computes all B experts and does not verify pre-observation top-k routing cost.");
