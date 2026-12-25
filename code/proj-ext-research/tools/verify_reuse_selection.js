// Non-Python verification: periodic reuse audit for memory-budgeted component selection.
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

function genData(seed, K = 4, d = 6, T = 3000, switchEvery = 250, noise = 0.05) {
  const rng = randnGen(mulberry32(seed));
  const Wt = new Array(K);
  for (let k = 0; k < K; k++) {
    Wt[k] = new Float64Array(d);
    for (let j = 0; j < d; j++) Wt[k][j] = rng();
  }
  const X = new Array(T), Y = new Float64Array(T), task = new Int32Array(T);
  for (let t = 0; t < T; t++) {
    const k = Math.floor(t / switchEvery) % K;
    const x = new Float64Array(d); for (let j = 0; j < d; j++) x[j] = rng();
    X[t] = x; Y[t] = dot(x, Wt[k]) + noise * rng(); task[t] = k;
  }
  return { X, Y, task };
}

function trainGrowth(X, Y, seed, Ttrain = 2000, d = 6, maxB = 8) {
  const initRandn = randnGen(mulberry32(seed + 1000));
  const experts = []; // {w, varp, pi, usage}
  function addExpert(w, varp, pi) { experts.push({ w: Float64Array.from(w), varp, pi, usage: 0 }); }
  {
    const w = new Float64Array(d); for (let j = 0; j < d; j++) w[j] = initRandn();
    addExpert(w, 0.5, 1.0);
  }
  const windowX = [], windowY = [];
  let winW = new Float64Array(d), winVar = 1.0;
  const lr = 0.02, alphaPi = 0.01, alphaVar = 0.05, alphaDP = 1.0;
  let errEMA = 0.01, lastGrowth = -1000;

  for (let t = 0; t < Ttrain; t++) {
    const x = X[t], y = Y[t];
    windowX.push(x); windowY.push(y);
    if (windowX.length > 60) { windowX.shift(); windowY.shift(); }
    if (t % 10 === 0 && windowX.length >= 10) {
      winW = fitWindow(windowX, windowY, d);
      let res = 0;
      for (let i = 0; i < windowX.length; i++) { const e = dot(winW, windowX[i]) - windowY[i]; res += e * e; }
      winVar = Math.max(res / windowX.length + 1e-3, 1e-3);
    }

    const B = experts.length;
    const logs = new Float64Array(B);
    let maxLog = -Infinity;
    for (let i = 0; i < B; i++) {
      const e = dot(experts[i].w, x) - y;
      logs[i] = Math.log(Math.max(experts[i].pi, 1e-12)) + logGauss(e, Math.max(experts[i].varp, 1e-4));
      if (logs[i] > maxLog) maxLog = logs[i];
    }
    let Z = 0; for (let i = 0; i < B; i++) { logs[i] = Math.exp(logs[i] - maxLog); Z += logs[i]; }
    const r = new Float64Array(B); for (let i = 0; i < B; i++) r[i] = logs[i] / Z;
    let yhat = 0; for (let i = 0; i < B; i++) yhat += r[i] * dot(experts[i].w, x);
    const eMix = yhat - y;
    errEMA = (1 - 0.05) * errEMA + 0.05 * eMix * eMix;

    for (let i = 0; i < B; i++) {
      const e = dot(experts[i].w, x) - y;
      const eff = r[i] * r[i];
      for (let j = 0; j < d; j++) experts[i].w[j] -= lr * eff * e * x[j];
      experts[i].varp = (1 - alphaVar * r[i]) * experts[i].varp + alphaVar * r[i] * e * e;
      if (experts[i].varp < 1e-4) experts[i].varp = 1e-4;
      if (t < Ttrain) experts[i].usage += r[i];
    }
    let pisum = 0;
    for (let i = 0; i < B; i++) { experts[i].pi = (1 - alphaPi) * experts[i].pi + alphaPi * r[i]; pisum += experts[i].pi; }
    for (let i = 0; i < B; i++) experts[i].pi /= pisum;
    for (let i = 0; i < B; i++) experts[i].pi = Math.max(experts[i].pi, 1e-3);
    pisum = 0; for (let i = 0; i < B; i++) pisum += experts[i].pi;
    for (let i = 0; i < B; i++) experts[i].pi /= pisum;

    if (B < maxB && t > 250 && t - lastGrowth > 80 && errEMA > 0.05) {
      const w = fitWindow(windowX, windowY, d);
      let res = 0;
      for (let i = 0; i < windowX.length; i++) { const e = dot(w, windowX[i]) - windowY[i]; res += e * e; }
      const varp = Math.max(res / windowX.length + 1e-3, 1e-3);
      const piNew = 1 / (B + 1);
      for (let i = 0; i < B; i++) experts[i].pi *= B / (B + 1);
      addExpert(w, varp, piNew);
      lastGrowth = t;
      errEMA = 0.0025;
    }
  }
  return experts;
}

function continueSelected(snapshot, X, Y, start, end, d = 6) {
  const experts = snapshot.map(e => ({ w: Float64Array.from(e.w), varp: e.varp, pi: e.pi }));
  let pisum = 0; for (const e of experts) pisum += e.pi;
  for (const e of experts) e.pi /= pisum;
  const lr = 0.02, alphaPi = 0.01, alphaVar = 0.05;
  let mse = 0, cnt = 0;
  for (let t = start; t < end; t++) {
    const x = X[t], y = Y[t];
    const B = experts.length;
    const logs = new Float64Array(B);
    let maxLog = -Infinity;
    for (let i = 0; i < B; i++) {
      const e = dot(experts[i].w, x) - y;
      logs[i] = Math.log(Math.max(experts[i].pi, 1e-12)) + logGauss(e, Math.max(experts[i].varp, 1e-4));
      if (logs[i] > maxLog) maxLog = logs[i];
    }
    let Z = 0; for (let i = 0; i < B; i++) { logs[i] = Math.exp(logs[i] - maxLog); Z += logs[i]; }
    const r = new Float64Array(B); for (let i = 0; i < B; i++) r[i] = logs[i] / Z;
    let yhat = 0; for (let i = 0; i < B; i++) yhat += r[i] * dot(experts[i].w, x);
    const eMix = yhat - y; mse += eMix * eMix; cnt++;
    for (let i = 0; i < B; i++) {
      const e = dot(experts[i].w, x) - y;
      const eff = r[i] * r[i];
      for (let j = 0; j < d; j++) experts[i].w[j] -= lr * eff * e * x[j];
      experts[i].varp = (1 - alphaVar * r[i]) * experts[i].varp + alphaVar * r[i] * e * e;
      if (experts[i].varp < 1e-4) experts[i].varp = 1e-4;
    }
    let pisum = 0;
    for (let i = 0; i < B; i++) { experts[i].pi = (1 - alphaPi) * experts[i].pi + alphaPi * r[i]; pisum += experts[i].pi; }
    for (let i = 0; i < B; i++) experts[i].pi /= pisum;
  }
  return mse / cnt;
}

function oracleK(X, Y, task, seed, K = 4, Ttrain = 2000, d = 6) {
  const initRandn = randnGen(mulberry32(seed + 2000));
  const W = new Array(K);
  for (let k = 0; k < K; k++) { W[k] = new Float64Array(d); for (let j = 0; j < d; j++) W[k][j] = initRandn(); }
  const lr = 0.02;
  for (let t = 0; t < Ttrain; t++) {
    const k = task[t], x = X[t], y = Y[t];
    const e = dot(W[k], x) - y;
    for (let j = 0; j < d; j++) W[k][j] -= lr * e * x[j];
  }
  let mse = 0, cnt = 0;
  for (let t = Ttrain; t < X.length; t++) {
    const k = task[t], x = X[t], y = Y[t];
    const e = dot(W[k], x) - y; mse += e * e; cnt++;
  }
  return mse / cnt;
}

console.log("=== Periodic reuse audit: memory budget vs accuracy (K=4, T=3000, 10 seeds) ===");
console.log("Bmax\tMSE mean\tMSE std");
const seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const perB = new Map();
let oracleVals = [];
let fullVals = [];
for (const seed of seeds) {
  const data = genData(seed, 4, 6, 3000, 250, 0.05);
  const snap = trainGrowth(data.X, data.Y, seed, 2000, 6, 8);
  const order = snap.map((e, i) => ({ i, u: e.usage })).sort((a, b) => b.u - a.u).map(o => o.i);
  for (let Bmax = 1; Bmax <= 8; Bmax++) {
    const take = order.slice(0, Math.min(Bmax, snap.length));
    const subset = take.map(i => snap[i]);
    const mse = continueSelected(subset, data.X, data.Y, 2000, 3000, 6);
    if (!perB.has(Bmax)) perB.set(Bmax, []);
    perB.get(Bmax).push(mse);
  }
  oracleVals.push(oracleK(data.X, data.Y, data.task, seed, 4, 2000, 6));
  fullVals.push(continueSelected(snap, data.X, data.Y, 2000, 3000, 6));
}
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
for (let Bmax = 1; Bmax <= 8; Bmax++) {
  const v = perB.get(Bmax);
  console.log(`${Bmax}\t${mean(v).toFixed(4)}\t${std(v).toFixed(4)}`);
}
console.log(`oracle4\t${mean(oracleVals).toFixed(4)}\t${std(oracleVals).toFixed(4)}`);
console.log(`full8\t${mean(fullVals).toFixed(4)}\t${std(fullVals).toFixed(4)}`);
