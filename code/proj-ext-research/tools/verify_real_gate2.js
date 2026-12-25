// Non-Python verification: confidence-based gate between bigram lookup and neural linear context.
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
  "D:/语料/手写语料/09_应用实用文本.jsonl",
];
function loadFile(p) {
  let s = "";
  const raw = fs.readFileSync(p, "utf8");
  for (const line of raw.split(/\r?\n/)) {
    if (!line.trim()) continue;
    try { const o = JSON.parse(line); s += (o.text || o.content || "") + "\n"; } catch (e) {}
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
const files = paths.map(loadFile);
function buildIds(trainText, testText, Vtarget = 48) {
  const freq = new Map();
  for (const ch of trainText) freq.set(ch, (freq.get(ch) || 0) + 1);
  const top = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, Vtarget - 1).map(x => x[0]);
  const stoi = new Map(); top.forEach((ch, i) => stoi.set(ch, i));
  const UNK = Vtarget - 1;
  const map = (s) => { const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = stoi.has(s[i]) ? stoi.get(s[i]) : UNK; return a; };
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
  const gE = new Float64Array(E.length), gU = new Float64Array(U.length), gb = new Float64Array(V);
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
    gU.fill(0); gb.fill(0); gh.fill(0);
    for (let v = 0; v < V; v++) { gb[v] = gl[v]; for (let q = 0; q < d; q++) gU[q * V + v] = h[q] * gl[v]; }
    for (let q = 0; q < d; q++) { let s = 0; for (let v = 0; v < V; v++) s += U[q * V + v] * gl[v]; gh[q] = s; }
    gE.fill(0);
    for (let j = t - K; j < t; j++) { const c = ids[j]; for (let q = 0; q < d; q++) gE[c * d + q] += gh[q]; }
    function ada(param, grad, acc) { for (let i = 0; i < param.length; i++) { acc[i] += grad[i] * grad[i]; param[i] -= lr * grad[i] / (Math.sqrt(acc[i]) + eps); } }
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
  const counts = new Array(V); for (let i = 0; i < V; i++) counts[i] = new Float64Array(V);
  const row = new Float64Array(V), uni = new Float64Array(V);
  for (let t = 0; t < split; t++) { const c = ids[t]; uni[c] += 1; if (t > 0) { counts[ids[t - 1]][c] += 1; row[ids[t - 1]] += 1; } }
  let total = 0; for (let v = 0; v < V; v++) total += uni[v];
  function dist(prev) {
    const p = new Float64Array(V);
    if (row[prev] > 0) { for (let v = 0; v < V; v++) p[v] = (counts[prev][v] + k) / (row[prev] + k * V); }
    else { for (let v = 0; v < V; v++) p[v] = (uni[v] + k) / (total + k * V); }
    return p;
  }
  function prob(prev, target) {
    if (row[prev] > 0) return (counts[prev][target] + k) / (row[prev] + k * V);
    return (uni[target] + k) / (total + k * V);
  }
  return { dist, prob, row, total };
}
function entropy(p) { let e = 0; for (let v = 0; v < p.length; v++) if (p[v] > 0) e -= p[v] * Math.log(p[v]); return e; }
function maxp(p) { let m = 0; for (let v = 0; v < p.length; v++) if (p[v] > m) m = p[v]; return m; }
function rawFeatures(pN, pL, lookup, prev, UNK) {
  const hN = entropy(pN), hL = entropy(pL), mN = maxp(pN), mL = maxp(pL);
  return [1, hN, hL, mN, mL, hN - hL, mN - mL, Math.log1p(lookup.row[prev]), prev === UNK ? 1 : 0];
}

function trainGate(mode, model, lookup, ids, split, V, K, UNK, epochs = 2, lr = 0.05, prior = 0.001) {
  const featLen = mode === "const" ? 1 : 9;
  const w = new Float64Array(featLen);
  const aw = new Float64Array(featLen), gw = new Float64Array(featLen);
  const eps = 1e-8;
  const mean = new Float64Array(featLen), std = new Float64Array(featLen);
  if (mode !== "const") {
    // feature stats over train (dims 1..featLen-1; dim 0 is bias)
    const sum = new Float64Array(featLen), sum2 = new Float64Array(featLen);
    let n = 0;
    for (let t = K; t < split; t++) {
      const pN = neuralProb(model, ids, t), pL = lookup.dist(ids[t - 1]);
      const f = rawFeatures(pN, pL, lookup, ids[t - 1], UNK);
      for (let j = 1; j < featLen; j++) { sum[j] += f[j]; sum2[j] += f[j] * f[j]; }
      n++;
    }
    for (let j = 1; j < featLen; j++) { mean[j] = sum[j] / n; std[j] = Math.sqrt(Math.max(sum2[j] / n - mean[j] * mean[j], 1e-8)); }
  }
  function features(prev, pN, pL) {
    if (mode === "const") return [1];
    const f = rawFeatures(pN, pL, lookup, prev, UNK);
    const g = new Array(featLen); g[0] = 1;
    for (let j = 1; j < featLen; j++) g[j] = (f[j] - mean[j]) / std[j];
    return g;
  }
  function lambda(f) { let z = 0; for (let i = 0; i < featLen; i++) z += w[i] * f[i]; return { z, lam: sigmoid(z) }; }
  for (let ep = 0; ep < epochs; ep++) {
    for (let t = K; t < split; t++) {
      const prev = ids[t - 1];
      const pN = neuralProb(model, ids, t), pL = lookup.dist(prev);
      const f = features(prev, pN, pL);
      const { z, lam } = lambda(f);
      const target = ids[t];
      const pMix = Math.max(lam * pN[target] + (1 - lam) * pL[target], 1e-12);
      let dLdLam = -(pN[target] - pL[target]) / pMix;
      dLdLam += 2 * prior * z; // logit prior keeps the gate away from saturation
      const dz = dLdLam * lam * (1 - lam);
      for (let i = 0; i < featLen; i++) gw[i] = dz * f[i];
      for (let i = 0; i < featLen; i++) { aw[i] += gw[i] * gw[i]; w[i] -= lr * gw[i] / (Math.sqrt(aw[i]) + eps); }
    }
  }
  let loss = 0, cnt = 0, gateSum = 0;
  for (let t = split; t < ids.length; t++) {
    const prev = ids[t - 1];
    const pN = neuralProb(model, ids, t), pL = lookup.dist(prev);
    const f = features(prev, pN, pL);
    const { lam } = lambda(f);
    const target = ids[t];
    loss -= Math.log(Math.max(lam * pN[target] + (1 - lam) * pL[target], 1e-12));
    gateSum += lam; cnt++;
  }
  return { bits: loss / cnt / Math.LN2, gate: gateSum / cnt };
}

function runSetting(name, trainText, testText, Vtarget = 48, seeds = [1, 2, 3]) {
  const { ids, split, V, UNK } = buildIds(trainText, testText, Vtarget);
  console.log(`\n=== ${name} ===`);
  console.log(`train=${split} test=${ids.length - split} vocab=${V}`);
  const lookup = buildLookup(ids, split, V);
  let big = 0, cnt = 0;
  for (let t = split; t < ids.length; t++) {
    big -= Math.log(Math.max(lookup.dist(ids[t - 1])[ids[t]], 1e-12));
    cnt++;
  }
  console.log(`bigram\t${(big / cnt / Math.LN2).toFixed(4)}`);
  const linVals = [], constVals = [], confVals = [], fixed31Vals = [], constG = [], confG = [];
  for (const seed of seeds) {
    const model = trainLinear(ids, split, V, seed, 16, 6, 2, 0.05);
    let lin = 0, fixed31 = 0;
    for (let t = split; t < ids.length; t++) {
      const pN = neuralProb(model, ids, t), pL = lookup.dist(ids[t - 1]);
      lin -= Math.log(Math.max(pN[ids[t]], 1e-12));
      fixed31 -= Math.log(Math.max(0.75 * pN[ids[t]] + 0.25 * pL[ids[t]], 1e-12));
    }
    linVals.push(lin / cnt / Math.LN2);
    fixed31Vals.push(fixed31 / cnt / Math.LN2);
    const gc = trainGate("const", model, lookup, ids, split, V, 6, UNK, 2, 0.05, 0.001);
    constVals.push(gc.bits); constG.push(gc.gate);
    const gf = trainGate("conf", model, lookup, ids, split, V, 6, UNK, 2, 0.05, 0.001);
    confVals.push(gf.bits); confG.push(gf.gate);
  }
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
  console.log(`linear\t${mean(linVals).toFixed(4)}\t(std ${std(linVals).toFixed(4)})`);
  console.log(`mixture-fixed31\t${mean(fixed31Vals).toFixed(4)}\t(std ${std(fixed31Vals).toFixed(4)})`);
  console.log(`mixture-const\t${mean(constVals).toFixed(4)}\t(std ${std(constVals).toFixed(4)})\tgate=${mean(constG).toFixed(3)}`);
  console.log(`mixture-conf\t${mean(confVals).toFixed(4)}\t(std ${std(confVals).toFixed(4)})\tgate=${mean(confG).toFixed(3)}`);
}

module.exports = { files, buildIds, trainLinear, neuralProb, buildLookup, entropy, maxp, rawFeatures };

if (require.main === module) {
  const all = files.join("");
  const N = all.length;
  const inTrain = all.slice(0, Math.floor(N * 0.9));
  const inTest = all.slice(Math.floor(N * 0.9), N);
  runSetting("in-domain full ~80k", inTrain, inTest, 48);

  const trainOOD = files.slice(0, 6).join("").slice(0, 140000);
  const testOOD = files.slice(6, 9).join("").slice(0, 40000);
  runSetting("OOD: train 01-06 / test 07-09", trainOOD, testOOD, 48);
}
