// Non-Python verification: learned allocation between static bigram lookup and neural linear context.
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
  return { dist, row, total };
}
function gateFeatures(lookup, prev, UNK) {
  const p = lookup.dist(prev);
  let ent = 0, mx = 0;
  for (let v = 0; v < p.length; v++) { if (p[v] > mx) mx = p[v]; if (p[v] > 0) ent -= p[v] * Math.log(p[v]); }
  return [1, Math.log1p(lookup.row[prev]), ent, mx, prev === UNK ? 1 : 0];
}
function trainGate(mode, model, lookup, ids, split, V, K, UNK, epochs = 2, lr = 0.05) {
  const featLen = mode === "const" ? 1 : 5;
  const w = new Float64Array(featLen);
  const aw = new Float64Array(featLen), gw = new Float64Array(featLen);
  const eps = 1e-8;
  function lambdaAt(prev) {
    const f = mode === "const" ? [1] : gateFeatures(lookup, prev, UNK);
    let z = 0; for (let i = 0; i < featLen; i++) z += w[i] * f[i];
    return { f, lam: sigmoid(z) };
  }
  for (let ep = 0; ep < epochs; ep++) {
    for (let t = K; t < split; t++) {
      const prev = ids[t - 1];
      const pN = neuralProb(model, ids, t); const pL = lookup.dist(prev);
      const { f, lam } = lambdaAt(prev);
      const target = ids[t];
      const pMix = lam * pN[target] + (1 - lam) * pL[target];
      const dLdLam = -(pN[target] - pL[target]) / Math.max(pMix, 1e-12);
      const dz = dLdLam * lam * (1 - lam);
      for (let i = 0; i < featLen; i++) gw[i] = dz * f[i];
      for (let i = 0; i < featLen; i++) { aw[i] += gw[i] * gw[i]; w[i] -= lr * gw[i] / (Math.sqrt(aw[i]) + eps); }
    }
  }
  let loss = 0, cnt = 0, gateSum = 0;
  for (let t = split; t < ids.length; t++) {
    const prev = ids[t - 1];
    const pN = neuralProb(model, ids, t); const pL = lookup.dist(prev);
    const { lam } = lambdaAt(prev);
    const target = ids[t];
    const pMix = Math.max(lam * pN[target] + (1 - lam) * pL[target], 1e-12);
    loss -= Math.log(pMix); gateSum += lam; cnt++;
  }
  return { bits: loss / cnt / Math.LN2, gate: gateSum / cnt };
}

function runSetting(name, trainText, testText, Vtarget = 48) {
  const { ids, split, V, UNK } = buildIds(trainText, testText, Vtarget);
  console.log(`\n=== ${name} ===`);
  console.log(`train=${split} test=${ids.length - split} vocab=${V}`);
  const model = trainLinear(ids, split, V, 1, 16, 6, 2, 0.05);
  const lookup = buildLookup(ids, split, V);
  // linear bits
  let lin = 0, big = 0, cnt = 0;
  for (let t = split; t < ids.length; t++) {
    const target = ids[t];
    lin -= Math.log(Math.max(neuralProb(model, ids, t)[target], 1e-12));
    big -= Math.log(Math.max(lookup.dist(ids[t - 1])[target], 1e-12));
    cnt++;
  }
  console.log(`bigram\t${(big / cnt / Math.LN2).toFixed(4)}`);
  console.log(`linear\t${(lin / cnt / Math.LN2).toFixed(4)}`);
  for (const mode of ["const", "feat"]) {
    const g = trainGate(mode, model, lookup, ids, split, V, 6, UNK, 2, 0.05);
    console.log(`mixture-${mode}\t${g.bits.toFixed(4)}\tgate=${g.gate.toFixed(3)}`);
  }
}

const all = files.join("");
const N = all.length;
const inTrain = all.slice(0, Math.floor(N * 0.9));
const inTest = all.slice(Math.floor(N * 0.9), N);
runSetting("in-domain full ~80k", inTrain, inTest, 48);

const trainOOD = files.slice(0, 6).join("").slice(0, 140000);
const testOOD = files.slice(6, 9).join("").slice(0, 40000);
runSetting("OOD: train 01-06 / test 07-09", trainOOD, testOOD, 48);
