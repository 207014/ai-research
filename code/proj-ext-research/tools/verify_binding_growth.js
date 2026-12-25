// Non-Python verification: compositional binding + ARD/MDL growth.
// Node.js only. No external deps.

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry32(20261125);
function randnWith(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function randn() { return randnWith(rnd); }
function zeros(n, d) { const a = new Array(n); for (let i = 0; i < n; i++) a[i] = new Float64Array(d); return a; }
function normalize(v) {
  let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) + 1e-12;
  const o = new Float64Array(v.length); for (let i = 0; i < v.length; i++) o[i] = v[i] / s;
  return o;
}
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function cosine(a, b) { return dot(normalize(a), normalize(b)); }
function concat(a, b) { const o = new Float64Array(a.length + b.length); o.set(a); o.set(b, a.length); return o; }
function conv(a, b) { // circular convolution
  const d = a.length, o = new Float64Array(d);
  for (let k = 0; k < d; k++) {
    let s = 0;
    for (let i = 0; i < d; i++) s += a[i] * b[(k - i + d) % d];
    o[k] = s;
  }
  return o;
}
function addRule(s, r, d) { const o = new Float64Array(d); for (let i = 0; i < d; i++) o[i] = s[i] + r[i]; return o; }

// ---------- 1) compositional generalization ----------
function makeBindingData(ruleName, d, n, rng = rnd) {
  const S = zeros(n, d), R = zeros(n, d), O = zeros(n, d);
  for (let i = 0; i < n; i++) {
    for (let t = 0; t < d; t++) { S[i][t] = randnWith(rng); R[i][t] = randnWith(rng); }
    S[i] = normalize(S[i]); R[i] = normalize(R[i]);
    O[i] = ruleName === "add" ? addRule(S[i], R[i], d) : normalize(conv(S[i], R[i]));
  }
  return { S, R, O };
}
function bindingExperiment(ruleName, d = 8, nTrain = 200, nTest = 50, epochs = 150, data = null, fixedTestStart = null, learningRate = 0.3) {
  const n = nTrain + nTest;
  const { S, R, O } = data || makeBindingData(ruleName, d, n);
  // lookup: nearest training (s,r) by concat cosine
  function lookup(s, r) {
    let best = -Infinity, bi = 0;
    const q = concat(s, r);
    for (let i = 0; i < nTrain; i++) {
      const c = cosine(q, concat(S[i], R[i]));
      if (c > best) { best = c; bi = i; }
    }
    return O[bi];
  }
  // fixed HRR (convolution) readout
  function hrr(s, r) { return normalize(conv(s, r)); }
  // bilinear with constant features: o_k = sum_ij W[i,j,k] sa_i ra_j, sa=[s,1], ra=[r,1]
  const dA = d + 1;
  const W = new Float64Array(dA * dA * d);
  const idx = (i, j, k) => (i * dA + j) * d + k;
  const aug = (v) => { const o = new Float64Array(dA); o.set(v); o[d] = 1; return o; };
  const lr = learningRate;
  for (let ep = 0; ep < epochs; ep++) {
    const G = new Float64Array(dA * dA * d);
    for (let m = 0; m < nTrain; m++) {
      const sa = aug(S[m]), ra = aug(R[m]), o = O[m];
      const pred = new Float64Array(d);
      for (let i = 0; i < dA; i++) for (let j = 0; j < dA; j++) {
        const sr = sa[i] * ra[j];
        for (let k = 0; k < d; k++) pred[k] += W[idx(i, j, k)] * sr;
      }
      for (let k = 0; k < d; k++) {
        const e = (pred[k] - o[k]) * 2 / nTrain;
        for (let i = 0; i < dA; i++) for (let j = 0; j < dA; j++) G[idx(i, j, k)] += e * sa[i] * ra[j];
      }
    }
    for (let t = 0; t < W.length; t++) W[t] -= lr * G[t];
  }
  function bilinear(s, r) {
    const sa = aug(s), ra = aug(r);
    const pred = new Float64Array(d);
    for (let i = 0; i < dA; i++) for (let j = 0; j < dA; j++) {
      const sr = sa[i] * ra[j];
      for (let k = 0; k < d; k++) pred[k] += W[idx(i, j, k)] * sr;
    }
    return normalize(pred);
  }
  function evalModel(fn, start, end) {
    let total = 0;
    for (let m = start; m < end; m++) total += cosine(fn(S[m], R[m]), O[m]);
    return total / (end - start);
  }
  const testStart = fixedTestStart ?? nTrain;
  return {
    rule: ruleName,
    lookup_train: evalModel(lookup, 0, nTrain),
    lookup_test: evalModel(lookup, testStart, testStart + nTest),
    hrr_train: evalModel(hrr, 0, nTrain),
    hrr_test: evalModel(hrr, testStart, testStart + nTest),
    bilinear_train: evalModel(bilinear, 0, nTrain),
    bilinear_test: evalModel(bilinear, testStart, testStart + nTest),
  };
}

function solveSpd(A, B) {
  const n = A.length, outputs = B[0].length, L = Array.from({ length: n }, () => Array(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let value = A[i][j];
    for (let k = 0; k < j; k++) value -= L[i][k] * L[j][k];
    if (i === j) L[i][j] = Math.sqrt(Math.max(value, 1e-12));
    else L[i][j] = value / L[j][j];
  }
  const Y = B.map(row => row.slice());
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      const factor = L[i][j];
      for (let k = 0; k < outputs; k++) Y[i][k] -= factor * Y[j][k];
    }
    for (let k = 0; k < outputs; k++) Y[i][k] /= L[i][i];
  }
  const X = Array.from({ length: n }, () => Array(outputs).fill(0));
  for (let i = n - 1; i >= 0; i--) {
    for (let k = 0; k < outputs; k++) {
      let value = Y[i][k];
      for (let j = i + 1; j < n; j++) value -= L[j][i] * X[j][k];
      X[i][k] = value / L[i][i];
    }
  }
  return X;
}
function bindingFeature(s, r) {
  const d = s.length, size = d + 1, feature = new Float64Array(size * size);
  for (let i = 0; i < size; i++) for (let j = 0; j < size; j++) feature[i * size + j] = (i < d ? s[i] : 1) * (j < d ? r[j] : 1);
  return feature;
}
function ridgeBindingExperiment(data, d, nTrain, lambda, testStart = nTrain) {
  const { S, R, O } = data, nTest = 50, features = Array.from({ length: nTrain }, (_, i) => bindingFeature(S[i], R[i]));
  const width = features[0].length;
  let W;
  if (width <= nTrain) {
    const A = Array.from({ length: width }, () => Array(width).fill(0)), B = Array.from({ length: width }, () => Array(d).fill(0));
    for (let i = 0; i < nTrain; i++) for (let a = 0; a < width; a++) {
      B[a] = B[a].map((value, k) => value + features[i][a] * O[i][k]);
      for (let b = 0; b < width; b++) A[a][b] += features[i][a] * features[i][b];
    }
    for (let a = 0; a < width; a++) A[a][a] += lambda;
    W = solveSpd(A, B);
  } else {
    const A = Array.from({ length: nTrain }, () => Array(nTrain).fill(0));
    for (let i = 0; i < nTrain; i++) for (let j = 0; j < nTrain; j++) A[i][j] = dot(features[i], features[j]);
    for (let i = 0; i < nTrain; i++) A[i][i] += lambda;
    const alpha = solveSpd(A, O.slice(0, nTrain));
    W = Array.from({ length: width }, () => Array(d).fill(0));
    for (let i = 0; i < nTrain; i++) for (let a = 0; a < width; a++) for (let k = 0; k < d; k++) W[a][k] += features[i][a] * alpha[i][k];
  }
  const predict = index => {
    const feature = bindingFeature(S[index], R[index]);
    return Float64Array.from({ length: d }, (_, k) => W.reduce((sum, row, a) => sum + row[k] * feature[a], 0));
  };
  const evaluate = (start, end) => {
    let total = 0;
    for (let i = start; i < end; i++) total += cosine(predict(i), O[i]);
    return total / (end - start);
  };
  return { train: evaluate(0, nTrain), test: evaluate(testStart, testStart + nTest) };
}

console.log("=== Compositional generalization: cosine on unseen (s,r) pairs (d=8) ===");
console.log("rule\tlookup_tr\tlookup_te\tHRR_tr\tHRR_te\tbilinear_tr\tbilinear_te");
for (const rule of ["add", "conv"]) {
  const r = bindingExperiment(rule, 8, 200, 50, 150);
  console.log(`${rule}\t${r.lookup_train.toFixed(3)}\t${r.lookup_test.toFixed(3)}\t${r.hrr_train.toFixed(3)}\t${r.hrr_test.toFixed(3)}\t${r.bilinear_train.toFixed(3)}\t${r.bilinear_test.toFixed(3)}`);
}

console.log("\n=== Sample efficiency: 5 fixed datasets, fixed test pairs 200..249 within each seed, epochs=150 ===");
console.log("rule\tnTrain\tbilinear_test_mean\tstd\tmin\tmax\tlookup_mean\tHRR_mean\tbilinear_train_mean");
const sampleMean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
const sampleStd = values => {
  const mean = sampleMean(values);
  return Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1));
};
for (const rule of ["add", "conv"]) {
  const sizes = [10, 20, 50, 100, 200], bySize = new Map(sizes.map(size => [size, []])), gains = [];
  for (let seed = 0; seed < 5; seed++) {
    const sweepRng = mulberry32(20261126 + (rule === "add" ? 0 : 100) + seed);
    const data = makeBindingData(rule, 8, 250, sweepRng);
    let first = null, last = null;
    for (const nTrain of sizes) {
      const r = bindingExperiment(rule, 8, nTrain, 50, 150, data, 200);
      if (![r.lookup_test, r.hrr_test, r.bilinear_train, r.bilinear_test].every(Number.isFinite)) throw new Error("non-finite sample-efficiency score");
      bySize.get(nTrain).push(r);
      if (nTrain === 10) first = r.bilinear_test;
      if (nTrain === 200) last = r.bilinear_test;
    }
    gains.push(last - first);
  }
  for (const nTrain of sizes) {
    const rows = bySize.get(nTrain);
    const test = rows.map(r => r.bilinear_test);
    console.log(`${rule}\t${nTrain}\t${sampleMean(test).toFixed(6)}\t${sampleStd(test).toFixed(6)}\t${Math.min(...test).toFixed(6)}\t${Math.max(...test).toFixed(6)}\t${sampleMean(rows.map(r => r.lookup_test)).toFixed(6)}\t${sampleMean(rows.map(r => r.hrr_test)).toFixed(6)}\t${sampleMean(rows.map(r => r.bilinear_train)).toFixed(6)}`);
  }
  console.log(`${rule} per-seed bilinear test gain 10->200: mean=${sampleMean(gains).toFixed(6)} std=${sampleStd(gains).toFixed(6)} min=${Math.min(...gains).toFixed(6)} max=${Math.max(...gains).toFixed(6)}`);
}

console.log("\n=== Capacity scaling: 3 seeds, 200 train / 50 fixed test, epochs=150 ===");
console.log("rule\td\tbilinear_test_mean\tstd\tmin\tmax\tbilinear_train_mean\texperiment_ms_mean\tms_std");
for (const rule of ["add", "conv"]) for (const d of [4, 8, 16]) {
  const rows = [];
  for (let seed = 0; seed < 3; seed++) {
    const rng = mulberry32(20261200 + (rule === "add" ? 0 : 100) + d * 10 + seed);
    const data = makeBindingData(rule, d, 250, rng);
    const start = process.hrtime.bigint();
    const r = bindingExperiment(rule, d, 200, 50, 150, data, 200);
    const milliseconds = Number(process.hrtime.bigint() - start) / 1e6;
    if (![r.bilinear_test, r.bilinear_train, milliseconds].every(Number.isFinite)) throw new Error("non-finite capacity-scaling result");
    rows.push({ ...r, milliseconds });
  }
  const test = rows.map(r => r.bilinear_test), times = rows.map(r => r.milliseconds);
  console.log(`${rule}\t${d}\t${sampleMean(test).toFixed(6)}\t${sampleStd(test).toFixed(6)}\t${Math.min(...test).toFixed(6)}\t${Math.max(...test).toFixed(6)}\t${sampleMean(rows.map(r => r.bilinear_train)).toFixed(6)}\t${sampleMean(times).toFixed(3)}\t${sampleStd(times).toFixed(3)}`);
}

console.log("\n=== Ridge closed-form diagnostic: 3 seeds, 200 train / 50 fixed test, no test-based lambda selection ===");
console.log("rule\td\tlambda\ttrain_mean\tstd\ttest_mean\tstd\tmin\tmax\tsolve_ms_mean");
for (const rule of ["add", "conv"]) for (const d of [4, 8, 16]) for (const lambda of [1e-6, 1e-3, 0.1]) {
  const rows = [];
  for (let seed = 0; seed < 3; seed++) {
    const rng = mulberry32(20261200 + (rule === "add" ? 0 : 100) + d * 10 + seed);
    const data = makeBindingData(rule, d, 250, rng);
    const start = process.hrtime.bigint();
    const r = ridgeBindingExperiment(data, d, 200, lambda);
    const milliseconds = Number(process.hrtime.bigint() - start) / 1e6;
    if (![r.train, r.test, milliseconds].every(Number.isFinite)) throw new Error("non-finite ridge diagnostic");
    rows.push({ ...r, milliseconds });
  }
  const train = rows.map(r => r.train), test = rows.map(r => r.test);
  console.log(`${rule}\t${d}\t${lambda}\t${sampleMean(train).toFixed(6)}\t${sampleStd(train).toFixed(6)}\t${sampleMean(test).toFixed(6)}\t${sampleStd(test).toFixed(6)}\t${Math.min(...test).toFixed(6)}\t${Math.max(...test).toFixed(6)}\t${sampleMean(rows.map(r => r.milliseconds)).toFixed(3)}`);
}

console.log("\n=== d=16 convolution ridge data scaling: 3 seeds, fixed 850-pair dataset, fixed test 800..849, no test-based lambda selection ===");
console.log("nTrain\tlambda\ttrain_mean\tstd\ttest_mean\tstd\tmin\tmax\tsolve_ms_mean");
for (const nTrain of [200, 400, 800]) for (const lambda of [1e-6, 1e-3, 0.1]) {
  const rows = [];
  for (let seed = 0; seed < 3; seed++) {
    const rng = mulberry32(20261300 + seed);
    const data = makeBindingData("conv", 16, 850, rng);
    const start = process.hrtime.bigint();
    const r = ridgeBindingExperiment(data, 16, nTrain, lambda, 800);
    const milliseconds = Number(process.hrtime.bigint() - start) / 1e6;
    if (![r.train, r.test, milliseconds].every(Number.isFinite)) throw new Error("non-finite ridge data-scaling result");
    rows.push({ ...r, milliseconds });
  }
  const train = rows.map(r => r.train), test = rows.map(r => r.test);
  console.log(`${nTrain}\t${lambda}\t${sampleMean(train).toFixed(6)}\t${sampleStd(train).toFixed(6)}\t${sampleMean(test).toFixed(6)}\t${sampleStd(test).toFixed(6)}\t${Math.min(...test).toFixed(6)}\t${Math.max(...test).toFixed(6)}\t${sampleMean(rows.map(r => r.milliseconds)).toFixed(3)}`);
}

console.log("\n=== d=16 convolution data scaling: 3 seeds, fixed 850-pair dataset, fixed test 800..849, epochs=150 ===");
console.log("nTrain\tbilinear_test_mean\tstd\tmin\tmax\tbilinear_train_mean\texperiment_ms_mean\tms_std");
for (const nTrain of [200, 400, 800]) {
  const rows = [];
  for (let seed = 0; seed < 3; seed++) {
    const rng = mulberry32(20261300 + seed);
    const data = makeBindingData("conv", 16, 850, rng);
    const start = process.hrtime.bigint();
    const r = bindingExperiment("conv", 16, nTrain, 50, 150, data, 800);
    const milliseconds = Number(process.hrtime.bigint() - start) / 1e6;
    if (![r.bilinear_test, r.bilinear_train, milliseconds].every(Number.isFinite)) throw new Error("non-finite d16 data-scaling result");
    rows.push({ ...r, milliseconds });
  }
  const test = rows.map(r => r.bilinear_test), times = rows.map(r => r.milliseconds);
  console.log(`${nTrain}\t${sampleMean(test).toFixed(6)}\t${sampleStd(test).toFixed(6)}\t${Math.min(...test).toFixed(6)}\t${Math.max(...test).toFixed(6)}\t${sampleMean(rows.map(r => r.bilinear_train)).toFixed(6)}\t${sampleMean(times).toFixed(3)}\t${sampleStd(times).toFixed(3)}`);
}

console.log("\n=== d=16 convolution optimization scaling: 3 seeds, 800 train / fixed test 800..849, epochs=150 ===");
console.log("lr\tfinite_seeds\tbilinear_test_mean\tstd\tmin\tmax\tbilinear_train_mean\texperiment_ms_mean");
for (const learningRate of [0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]) {
  const rows = [];
  for (let seed = 0; seed < 3; seed++) {
    const rng = mulberry32(20261300 + seed);
    const data = makeBindingData("conv", 16, 850, rng);
    const start = process.hrtime.bigint();
    const r = bindingExperiment("conv", 16, 800, 50, 150, data, 800, learningRate);
    const milliseconds = Number(process.hrtime.bigint() - start) / 1e6;
    rows.push({ ...r, milliseconds });
  }
  const finite = rows.filter(r => Number.isFinite(r.bilinear_test) && Number.isFinite(r.bilinear_train));
  const test = finite.map(r => r.bilinear_test);
  const mean = test.length ? sampleMean(test).toFixed(6) : "nonfinite";
  const std = test.length > 1 ? sampleStd(test).toFixed(6) : "n/a";
  const min = test.length ? Math.min(...test).toFixed(6) : "n/a";
  const max = test.length ? Math.max(...test).toFixed(6) : "n/a";
  const train = finite.length ? sampleMean(finite.map(r => r.bilinear_train)).toFixed(6) : "nonfinite";
  console.log(`${learningRate}\t${finite.length}/3\t${mean}\t${std}\t${min}\t${max}\t${train}\t${sampleMean(rows.map(r => r.milliseconds)).toFixed(3)}`);
}

console.log("\n=== d=16 convolution epoch scaling: 3 seeds, 800 train / fixed test 800..849, lr=0.3 ===");
console.log("epochs\tfinite_seeds\tbilinear_test_mean\tstd\tmin\tmax\tbilinear_train_mean\texperiment_ms_mean");
for (const epochs of [150, 300, 600]) {
  const rows = [];
  for (let seed = 0; seed < 3; seed++) {
    const rng = mulberry32(20261300 + seed);
    const data = makeBindingData("conv", 16, 850, rng);
    const start = process.hrtime.bigint();
    const r = bindingExperiment("conv", 16, 800, 50, epochs, data, 800, 0.3);
    const milliseconds = Number(process.hrtime.bigint() - start) / 1e6;
    rows.push({ ...r, milliseconds });
  }
  const finite = rows.filter(r => Number.isFinite(r.bilinear_test) && Number.isFinite(r.bilinear_train));
  const test = finite.map(r => r.bilinear_test);
  const mean = test.length ? sampleMean(test).toFixed(6) : "nonfinite";
  const std = test.length > 1 ? sampleStd(test).toFixed(6) : "n/a";
  const min = test.length ? Math.min(...test).toFixed(6) : "n/a";
  const max = test.length ? Math.max(...test).toFixed(6) : "n/a";
  const train = finite.length ? sampleMean(finite.map(r => r.bilinear_train)).toFixed(6) : "nonfinite";
  console.log(`${epochs}\t${finite.length}/3\t${mean}\t${std}\t${min}\t${max}\t${train}\t${sampleMean(rows.map(r => r.milliseconds)).toFixed(3)}`);
}

console.log("\n=== d=16 convolution combined lr=1.0 epoch scaling: 3 seeds, 800 train / fixed test 800..849 ===");
console.log("epochs\tfinite_seeds\tbilinear_test_mean\tstd\tmin\tmax\tbilinear_train_mean\texperiment_ms_mean");
for (const epochs of [300, 600]) {
  const rows = [];
  for (let seed = 0; seed < 3; seed++) {
    const rng = mulberry32(20261300 + seed);
    const data = makeBindingData("conv", 16, 850, rng);
    const start = process.hrtime.bigint();
    const r = bindingExperiment("conv", 16, 800, 50, epochs, data, 800, 1.0);
    const milliseconds = Number(process.hrtime.bigint() - start) / 1e6;
    rows.push({ ...r, milliseconds });
  }
  const finite = rows.filter(r => Number.isFinite(r.bilinear_test) && Number.isFinite(r.bilinear_train));
  const test = finite.map(r => r.bilinear_test);
  const mean = test.length ? sampleMean(test).toFixed(6) : "nonfinite";
  const std = test.length > 1 ? sampleStd(test).toFixed(6) : "n/a";
  const min = test.length ? Math.min(...test).toFixed(6) : "n/a";
  const max = test.length ? Math.max(...test).toFixed(6) : "n/a";
  const train = finite.length ? sampleMean(finite.map(r => r.bilinear_train)).toFixed(6) : "nonfinite";
  console.log(`${epochs}\t${finite.length}/3\t${mean}\t${std}\t${min}\t${max}\t${train}\t${sampleMean(rows.map(r => r.milliseconds)).toFixed(3)}`);
}

// ---------- 2) ARD/MDL growth on a switching linear task ----------
function runGrowth(seed, mode, K = 4, d = 6, T = 2000, switchEvery = 250, noise = 0.05, maxB = 8) {
  const r2 = mulberry32(seed);
  function randn2() { let u = 0, v = 0; while (u === 0) u = r2(); while (v === 0) v = r2(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const Wtask = zeros(K, d);
  for (let k = 0; k < K; k++) for (let j = 0; j < d; j++) Wtask[k][j] = randn2();
  const experts = [];
  const ewma = [];
  let B = 0;
  function addExpert(init, err0, optimistic) {
    experts.push(init ? normalize(init) : normalize(Float64Array.from({ length: d }, () => randn2())));
    ewma.push(optimistic ? 0.0 : (err0 === undefined ? 1.0 : err0));
    B++;
  }
  if (mode === "fixed1") { addExpert(null, 1.0, false); }
  if (mode === "fixed4") { for (let k = 0; k < K; k++) addExpert(null, 1.0, false); }
  if (mode === "growth") { addExpert(null, 1.0, false); }
  const lr = 0.05, a = 0.05;
  const probation = new Int32Array(maxB);
  let mse = 0, cnt = 0;
  let lastGrowth = -1000;
  for (let t = 0; t < T; t++) {
    const k = Math.floor(t / switchEvery) % K;
    const x = new Float64Array(d); for (let j = 0; j < d; j++) x[j] = randn2();
    const y = dot(x, Wtask[k]) + noise * randn2();
    // select expert
    let bi = 0;
    let exploring = false;
    if (mode === "fixed4") {
      bi = k; // oracle task-to-expert assignment
    } else {
      let prob = -1;
      for (let e = 0; e < B; e++) if (probation[e] > t) { prob = e; break; }
      if (prob >= 0) {
        bi = prob;
      } else if (mode === "growth" && rnd() < 0.1) {
        bi = Math.floor(rnd() * B);
        exploring = true;
      } else {
        let best = Infinity;
        for (let e = 0; e < B; e++) if (ewma[e] < best) { best = ewma[e]; bi = e; }
      }
    }
    const pred = dot(x, experts[bi]);
    const err = y - pred;
    const highError = err * err > 0.1;
    if (mode === "growth" && exploring) {
      // evaluation-only exploration: update only if this expert explains the sample
      if (!highError) {
        for (let j = 0; j < d; j++) experts[bi][j] += lr * err * x[j];
      }
    } else if (mode === "growth" && highError && t - lastGrowth > 50 && B < maxB) {
      let onProb = false;
      for (let e = 0; e < B; e++) if (probation[e] > t) { onProb = true; break; }
      if (!onProb) {
        const init = new Float64Array(d); for (let j = 0; j < d; j++) init[j] = experts[bi][j] + 0.1 * randn2();
        addExpert(init, ewma[bi], true);
        probation[B - 1] = t + 100;
        lastGrowth = t;
        // freeze the old expert: do not update it on a task it does not explain
      } else {
        for (let j = 0; j < d; j++) experts[bi][j] += lr * err * x[j];
      }
    } else {
      for (let j = 0; j < d; j++) experts[bi][j] += lr * err * x[j];
    }
    ewma[bi] = (1 - a) * ewma[bi] + a * err * err;
    if (t >= T / 2) { mse += err * err; cnt++; }
  }
  return { mse: mse / cnt, B };
}

console.log("\n=== ARD/MDL growth: switching linear tasks (K=4, T=2000, 10 seeds) ===");
console.log("mode\tMSE mean\tMSE std\tB mean");
const seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
for (const mode of ["fixed1", "fixed4", "growth"]) {
  const vals = seeds.map(s => runGrowth(s, mode));
  const mses = vals.map(v => v.mse), Bs = vals.map(v => v.B);
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
  console.log(`${mode}\t${mean(mses).toFixed(4)}\t${std(mses).toFixed(4)}\t${mean(Bs).toFixed(2)}`);
}
