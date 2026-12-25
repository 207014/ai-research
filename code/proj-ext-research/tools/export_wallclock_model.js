// Non-Python export: train the existing lookup+linear gate and write a compact GPU inference fixture.
// Node.js only. No external deps.

const fs = require("fs");
const paths = [
  "D:/语料/手写语料/01_口语对话.jsonl",
  "D:/语料/手写语料/02_职场场景.jsonl",
  "D:/语料/手写语料/03_生活场景.jsonl",
  "D:/语料/手写语料/04_叙事文学.jsonl",
  "D:/语料/手写语料/05_议论说理.jsonl",
  "D:/语料/手写语料/06_科普说明.jsonl",
  "D:/语料/手写语料/07_内心独白.jsonl",
  "D:/语料/手写语料/08_知识问答.jsonl",
  "D:/语料/手写语料/09_应用实用文本.jsonl"
];
function loadFile(p) {
  let s = "";
  for (const line of fs.readFileSync(p, "utf8").split(/\r?\n/)) {
    if (!line.trim()) continue;
    try { const o = JSON.parse(line); s += (o.text || o.content || "") + "\n"; } catch {}
  }
  return s;
}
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
function buildIds(trainText, testText, Vtarget = 48) {
  const freq = new Map();
  for (const ch of trainText) freq.set(ch, (freq.get(ch) || 0) + 1);
  const top = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, Vtarget - 1).map(x => x[0]);
  const stoi = new Map(); top.forEach((ch, i) => stoi.set(ch, i));
  const UNK = Vtarget - 1;
  const map = s => { const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = stoi.has(s[i]) ? stoi.get(s[i]) : UNK; return a; };
  const trainIds = map(trainText), testIds = map(testText);
  const ids = new Uint8Array(trainIds.length + testIds.length);
  ids.set(trainIds); ids.set(testIds, trainIds.length);
  return { ids, split: trainIds.length, V: Vtarget, UNK };
}
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function trainLinear(ids, split, V, seed, d = 16, K = 6, epochs = 2, lr = 0.05) {
  const randn = randnGen(mulberry32(seed));
  const E = new Float64Array(V * d), U = new Float64Array(d * V), b = new Float64Array(V);
  for (let i = 0; i < E.length; i++) E[i] = randn() * 0.1;
  for (let i = 0; i < U.length; i++) U[i] = randn() * 0.1;
  const aE = new Float64Array(E.length), aU = new Float64Array(U.length), ab = new Float64Array(V);
  const h = new Float64Array(d), gh = new Float64Array(d), logits = new Float64Array(V);
  const eps = 1e-8;
  function forward(t) {
    h.fill(0);
    for (let j = t - K; j < t; j++) { const c = ids[j]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
    for (let v = 0; v < V; v++) { let s = b[v]; for (let q = 0; q < d; q++) s += U[q * V + v] * h[q]; logits[v] = s; }
  }
  function lossAt(t, backward) {
    forward(t);
    let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
    let Z = 0; const p = new Float64Array(V);
    for (let v = 0; v < V; v++) { p[v] = Math.exp(logits[v] - mx); Z += p[v]; }
    for (let v = 0; v < V; v++) p[v] /= Z;
    const loss = -Math.log(Math.max(p[ids[t]], 1e-12));
    if (!backward) return loss;
    const gl = new Float64Array(V); for (let v = 0; v < V; v++) gl[v] = p[v];
    gl[ids[t]] -= 1;
    const gU = new Float64Array(U.length), gb = new Float64Array(V), gE = new Float64Array(E.length);
    for (let v = 0; v < V; v++) { gb[v] = gl[v]; for (let q = 0; q < d; q++) gU[q * V + v] = h[q] * gl[v]; }
    for (let q = 0; q < d; q++) { let s = 0; for (let v = 0; v < V; v++) s += U[q * V + v] * gl[v]; gh[q] = s; }
    for (let j = t - K; j < t; j++) { const c = ids[j]; for (let q = 0; q < d; q++) gE[c * d + q] += gh[q]; }
    const ada = (param, grad, acc) => { for (let i = 0; i < param.length; i++) { acc[i] += grad[i] * grad[i]; param[i] -= lr * grad[i] / (Math.sqrt(acc[i]) + eps); } };
    ada(E, gE, aE); ada(U, gU, aU); ada(b, gb, ab);
    return loss;
  }
  for (let ep = 0; ep < epochs; ep++) for (let t = K; t < split; t++) lossAt(t, true);
  return { E, U, b, d, K, V };
}
function neuralProb(model, ids, t) {
  const { E, U, b, d, K, V } = model;
  const h = new Float64Array(d), logits = new Float64Array(V);
  for (let j = t - K; j < t; j++) { const c = ids[j]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
  for (let v = 0; v < V; v++) { let s = b[v]; for (let q = 0; q < d; q++) s += U[q * V + v] * h[q]; logits[v] = s; }
  let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
  let Z = 0; const p = new Float64Array(V);
  for (let v = 0; v < V; v++) { p[v] = Math.exp(logits[v] - mx); Z += p[v]; }
  for (let v = 0; v < V; v++) p[v] /= Z;
  return p;
}
function buildLookup(ids, split, V, k = 0.1) {
  const counts = Array.from({ length: V }, () => new Float64Array(V));
  const row = new Float64Array(V), uni = new Float64Array(V);
  for (let t = 0; t < split; t++) { const c = ids[t]; uni[c]++; if (t > 0) { counts[ids[t - 1]][c]++; row[ids[t - 1]]++; } }
  let total = 0; for (const v of uni) total += v;
  function dist(prev) {
    const p = new Float64Array(V);
    if (row[prev] > 0) { for (let v = 0; v < V; v++) p[v] = (counts[prev][v] + k) / (row[prev] + k * V); }
    else { for (let v = 0; v < V; v++) p[v] = (uni[v] + k) / (total + k * V); }
    return p;
  }
  return { dist, row };
}
function entropy(p) { let e = 0; for (const x of p) if (x > 0) e -= x * Math.log(x); return e; }
function maxp(p) { let m = 0; for (const x of p) if (x > m) m = x; return m; }
function rawFeatures(pN, pL, lookup, prev, UNK) {
  const hN = entropy(pN), hL = entropy(pL), mN = maxp(pN), mL = maxp(pL);
  return [1, hN, hL, mN, mL, hN - hL, mN - mL, Math.log1p(lookup.row[prev]), prev === UNK ? 1 : 0];
}
function trainGate(model, lookup, ids, split, V, K, UNK, epochs = 2, lr = 0.05, prior = 0.001) {
  const w = new Float64Array(9), aw = new Float64Array(9), gw = new Float64Array(9);
  const mean = new Float64Array(9), std = new Float64Array(9), eps = 1e-8;
  const sum = new Float64Array(9), sum2 = new Float64Array(9); let n = 0;
  for (let t = K; t < split; t++) {
    const f = rawFeatures(neuralProb(model, ids, t), lookup.dist(ids[t - 1]), lookup, ids[t - 1], UNK);
    for (let j = 1; j < 9; j++) { sum[j] += f[j]; sum2[j] += f[j] * f[j]; } n++;
  }
  for (let j = 1; j < 9; j++) { mean[j] = sum[j] / n; std[j] = Math.sqrt(Math.max(sum2[j] / n - mean[j] * mean[j], 1e-8)); }
  const features = (prev, pN, pL) => { const f = rawFeatures(pN, pL, lookup, prev, UNK); const g = new Array(9); g[0] = 1; for (let j = 1; j < 9; j++) g[j] = (f[j] - mean[j]) / std[j]; return g; };
  for (let ep = 0; ep < epochs; ep++) for (let t = K; t < split; t++) {
    const prev = ids[t - 1], pN = neuralProb(model, ids, t), pL = lookup.dist(prev), f = features(prev, pN, pL);
    let z = 0; for (let i = 0; i < 9; i++) z += w[i] * f[i];
    const lam = sigmoid(z), target = ids[t], pMix = Math.max(lam * pN[target] + (1 - lam) * pL[target], 1e-12);
    const dz = (-(pN[target] - pL[target]) / pMix + 2 * prior * z) * lam * (1 - lam);
    for (let i = 0; i < 9; i++) { gw[i] = dz * f[i]; aw[i] += gw[i] * gw[i]; w[i] -= lr * gw[i] / (Math.sqrt(aw[i]) + eps); }
  }
  const lambdas = [];
  for (let t = split; t < ids.length; t++) {
    const prev = ids[t - 1], pN = neuralProb(model, ids, t), pL = lookup.dist(prev), f = features(prev, pN, pL);
    let z = 0; for (let i = 0; i < 9; i++) z += w[i] * f[i];
    lambdas.push(sigmoid(z));
  }
  return lambdas;
}

const all = paths.map(loadFile).join("");
const N = all.length, train = all.slice(0, Math.floor(N * 0.9)), test = all.slice(Math.floor(N * 0.9), N);
const { ids, split, V, UNK } = buildIds(train, test, 48);
const model = trainLinear(ids, split, V, 1, 16, 6, 2, 0.05);
const lookup = buildLookup(ids, split, V);
const lambdas = trainGate(model, lookup, ids, split, V, 6, UNK);
const count = ids.length - split, K = model.K, d = model.d;
const ctx = new Uint8Array(count * K), target = new Uint8Array(count), pL = new Float32Array(count), lam = new Float32Array(count);
for (let i = 0; i < count; i++) {
  const t = split + i;
  for (let j = 0; j < K; j++) ctx[i * K + j] = ids[t - K + j];
  target[i] = ids[t];
  pL[i] = lookup.dist(ids[t - 1])[target[i]];
  lam[i] = lambdas[i];
}
const f32 = a => Float32Array.from(a);
const header = Buffer.alloc(24); header.write("UPRM1", 0, "ascii"); header.writeUInt32LE(V, 8); header.writeUInt32LE(d, 12); header.writeUInt32LE(K, 16); header.writeUInt32LE(count, 20);
const chunks = [header, Buffer.from(f32(model.E).buffer), Buffer.from(f32(model.U).buffer), Buffer.from(f32(model.b).buffer), Buffer.from(ctx), Buffer.from(target), Buffer.from(pL.buffer), Buffer.from(lam.buffer)];
const out = Buffer.concat(chunks);
fs.writeFileSync("D:/研究/tmp/wallclock_model.bin", out);
console.log(`exported V=${V} d=${d} K=${K} N=${count} bytes=${out.length} meanLambda=${(lam.reduce((a, b) => a + b, 0) / count).toFixed(3)}`);
