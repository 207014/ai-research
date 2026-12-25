// Non-Python verification: fault tolerance of the lookup+linear confidence gate.
// Clean-trained gate; corrupt the linear expert or the input; test graceful degradation.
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
  const tr = map(trainText), te = map(testText);
  const ids = new Uint8Array(tr.length + te.length);
  ids.set(tr); ids.set(te, tr.length);
  return { ids, split: tr.length, V: Vtarget, UNK };
}
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function entropy(p) { let e = 0; for (let v = 0; v < p.length; v++) if (p[v] > 0) e -= p[v] * Math.log(p[v]); return e; }
function maxp(p) { let m = 0; for (let v = 0; v < p.length; v++) if (p[v] > m) m = p[v]; return m; }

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
function rawFeatures(pN, pL, lookup, prev, UNK) {
  const hN = entropy(pN), hL = entropy(pL), mN = maxp(pN), mL = maxp(pL);
  return [1, hN, hL, mN, mL, hN - hL, mN - mL, Math.log1p(lookup.row[prev]), prev === UNK ? 1 : 0];
}
function trainGateModel(model, lookup, ids, split, V, K, UNK, epochs = 2, lr = 0.05, prior = 0.001) {
  const featLen = 9;
  const w = new Float64Array(featLen), aw = new Float64Array(featLen), gw = new Float64Array(featLen);
  const eps = 1e-8;
  const mean = new Float64Array(featLen), std = new Float64Array(featLen);
  const sum = new Float64Array(featLen), sum2 = new Float64Array(featLen); let n = 0;
  for (let t = K; t < split; t++) {
    const f = rawFeatures(neuralProb(model, ids, t), lookup.dist(ids[t - 1]), lookup, ids[t - 1], UNK);
    for (let j = 1; j < featLen; j++) { sum[j] += f[j]; sum2[j] += f[j] * f[j]; }
    n++;
  }
  for (let j = 1; j < featLen; j++) { mean[j] = sum[j] / n; std[j] = Math.sqrt(Math.max(sum2[j] / n - mean[j] * mean[j], 1e-8)); }
  function features(prev, pN, pL) {
    const f = rawFeatures(pN, pL, lookup, prev, UNK);
    const g = new Array(featLen); g[0] = 1;
    for (let j = 1; j < featLen; j++) g[j] = (f[j] - mean[j]) / std[j];
    return g;
  }
  for (let ep = 0; ep < epochs; ep++) {
    for (let t = K; t < split; t++) {
      const prev = ids[t - 1];
      const pN = neuralProb(model, ids, t), pL = lookup.dist(prev);
      const f = features(prev, pN, pL);
      let z = 0; for (let i = 0; i < featLen; i++) z += w[i] * f[i];
      const lam = sigmoid(z);
      const target = ids[t];
      const pMix = Math.max(lam * pN[target] + (1 - lam) * pL[target], 1e-12);
      const dLdLam = -(pN[target] - pL[target]) / pMix + 2 * prior * z;
      const dz = dLdLam * lam * (1 - lam);
      for (let i = 0; i < featLen; i++) gw[i] = dz * f[i];
      for (let i = 0; i < featLen; i++) { aw[i] += gw[i] * gw[i]; w[i] -= lr * gw[i] / (Math.sqrt(aw[i]) + eps); }
    }
  }
  return { features, w, mean, std, UNK };
}
function gateLambda(gateModel, prev, pN, pL) {
  const f = gateModel.features(prev, pN, pL);
  let z = 0; for (let i = 0; i < gateModel.w.length; i++) z += gateModel.w[i] * f[i];
  return sigmoid(z);
}
function zeroModel(m) {
  return { E: new Float64Array(m.E.length), U: new Float64Array(m.U.length), b: new Float64Array(m.b.length), d: m.d, K: m.K, V: m.V };
}
function evalAll(model, gate, lookup, ctxIds, targetIds, start, end, V, fallback) {
  let lin = 0, mix = 0, fb = 0, big = 0, cnt = 0, gateSum = 0, fbCount = 0;
  for (let t = start; t < end; t++) {
    const pN = neuralProb(model, ctxIds, t);
    const pL = lookup.dist(ctxIds[t - 1]);
    const target = targetIds[t];
    const lam = gateLambda(gate, ctxIds[t - 1], pN, pL);
    const ent = entropy(pN);
    const useFb = fallback && ent > 3.5;
    const lamEff = useFb ? 0 : lam;
    lin -= Math.log(Math.max(pN[target], 1e-12));
    big -= Math.log(Math.max(pL[target], 1e-12));
    mix -= Math.log(Math.max(lam * pN[target] + (1 - lam) * pL[target], 1e-12));
    fb -= Math.log(Math.max(lamEff * pN[target] + (1 - lamEff) * pL[target], 1e-12));
    gateSum += lam; if (useFb) fbCount++; cnt++;
  }
  return { lin: lin / cnt / Math.LN2, mix: mix / cnt / Math.LN2, fb: fb / cnt / Math.LN2, big: big / cnt / Math.LN2, gate: gateSum / cnt, fbRate: fbCount / cnt };
}

function run(seed) {
  const text = files.join("");
  const N = text.length;
  const train = text.slice(0, Math.floor(N * 0.9));
  const test = text.slice(Math.floor(N * 0.9), N);
  const { ids, split, V, UNK } = buildIds(train, test, 48);
  const model = trainLinear(ids, split, V, seed, 16, 6, 2, 0.05);
  const lookup = buildLookup(ids, split, V);
  const gate = trainGateModel(model, lookup, ids, split, V, 6, UNK, 2, 0.05, 0.001);
  const clean = evalAll(model, gate, lookup, ids, ids, split, ids.length, V, false);
  const cleanFb = evalAll(model, gate, lookup, ids, ids, split, ids.length, V, true);
  const zero = zeroModel(model);
  const zeroEval = evalAll(zero, gate, lookup, ids, ids, split, ids.length, V, false);
  const zeroFb = evalAll(zero, gate, lookup, ids, ids, split, ids.length, V, true);
  // input noise: corrupt 10% of test context chars, targets stay clean
  const ctx = ids.slice();
  const rng = mulberry32(seed + 777);
  for (let t = split; t < ids.length; t++) if (rng() < 0.1) ctx[t] = Math.floor(rng() * V);
  const noisy = evalAll(model, gate, lookup, ctx, ids, split, ids.length, V, false);
  const noisyFb = evalAll(model, gate, lookup, ctx, ids, split, ids.length, V, true);
  return { clean, cleanFb, zeroEval, zeroFb, noisy, noisyFb };
}

console.log("=== Fault tolerance: clean-trained gate, corrupt linear expert / noisy input ===");
console.log("seed\tclean_mix\tclean_fb\tzero_lin\tzero_mix\tzero_fb\tnoisy_lin\tnoisy_mix\tnoisy_fb\tbigram\tfb_rate");
const rows = [];
for (const seed of [1, 2, 3]) {
  const r = run(seed);
  rows.push(r);
  console.log(`${seed}\t${r.clean.mix.toFixed(4)}\t${r.cleanFb.fb.toFixed(4)}\t${r.zeroEval.lin.toFixed(4)}\t${r.zeroEval.mix.toFixed(4)}\t${r.zeroFb.fb.toFixed(4)}\t${r.noisy.lin.toFixed(4)}\t${r.noisy.mix.toFixed(4)}\t${r.noisyFb.fb.toFixed(4)}\t${r.clean.big.toFixed(4)}\t${(r.zeroFb.fbRate*100).toFixed(1)}%`);
}
const avg = fn => rows.reduce((s, r) => s + fn(r), 0) / rows.length;
console.log("--- mean ---");
console.log(`clean_mix\t${avg(r => r.clean.mix).toFixed(4)}`);
console.log(`clean_fb\t${avg(r => r.cleanFb.fb).toFixed(4)}`);
console.log(`zero_lin\t${avg(r => r.zeroEval.lin).toFixed(4)}`);
console.log(`zero_mix\t${avg(r => r.zeroEval.mix).toFixed(4)}`);
console.log(`zero_fb\t${avg(r => r.zeroFb.fb).toFixed(4)}`);
console.log(`noisy_lin\t${avg(r => r.noisy.lin).toFixed(4)}`);
console.log(`noisy_mix\t${avg(r => r.noisy.mix).toFixed(4)}`);
console.log(`noisy_fb\t${avg(r => r.noisyFb.fb).toFixed(4)}`);
console.log(`bigram\t${avg(r => r.clean.big).toFixed(4)}`);
