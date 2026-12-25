// Non-Python verification: noise-aware training for input-corruption tolerance.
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
function makeCtx(ids, t, K, V, noiseRate, rng) {
  const ctx = new Uint8Array(K);
  for (let j = 0; j < K; j++) {
    const c = ids[t - K + j];
    ctx[j] = (noiseRate > 0 && rng() < noiseRate) ? Math.floor(rng() * V) : c;
  }
  return ctx;
}
function trainLinear(ids, split, V, seed, d = 16, K = 6, epochs = 2, lr = 0.05, noiseRate = 0) {
  const randn = randnGen(mulberry32(seed));
  const noiseRng = mulberry32(seed + 999);
  const E = new Float64Array(V * d), U = new Float64Array(d * V), b = new Float64Array(V);
  for (let i = 0; i < E.length; i++) E[i] = randn() * 0.1;
  for (let i = 0; i < U.length; i++) U[i] = randn() * 0.1;
  const aE = new Float64Array(E.length), aU = new Float64Array(U.length), ab = new Float64Array(V);
  const gE = new Float64Array(E.length), gU = new Float64Array(U.length), gb = new Float64Array(V);
  const h = new Float64Array(d), gh = new Float64Array(d), logits = new Float64Array(V);
  const eps = 1e-8;
  function forward(ctx) {
    h.fill(0);
    for (let j = 0; j < K; j++) { const c = ctx[j]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
    for (let v = 0; v < V; v++) { let s = b[v]; for (let q = 0; q < d; q++) s += U[q * V + v] * h[q]; logits[v] = s; }
  }
  function lossAt(t, backward) {
    const ctx = makeCtx(ids, t, K, V, noiseRate, noiseRng);
    forward(ctx);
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
    for (let j = 0; j < K; j++) { const c = ctx[j]; for (let q = 0; q < d; q++) gE[c * d + q] += gh[q]; }
    function ada(param, grad, acc) { for (let i = 0; i < param.length; i++) { acc[i] += grad[i] * grad[i]; param[i] -= lr * grad[i] / (Math.sqrt(acc[i]) + eps); } }
    ada(E, gE, aE); ada(U, gU, aU); ada(b, gb, ab);
    return loss;
  }
  for (let ep = 0; ep < epochs; ep++) for (let t = K; t < split; t++) lossAt(t, true);
  return { E, U, b, d, K, V };
}
function neuralProbCtx(model, ctx) {
  const { E, U, b, d, K, V } = model;
  const h = new Float64Array(d), logits = new Float64Array(V);
  for (let j = 0; j < K; j++) { const c = ctx[j]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
  for (let v = 0; v < V; v++) { let s = b[v]; for (let q = 0; q < d; q++) s += U[q * V + v] * h[q]; logits[v] = s; }
  let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
  let Z = 0; const p = new Float64Array(V);
  for (let v = 0; v < V; v++) { p[v] = Math.exp(logits[v] - mx); Z += p[v]; }
  for (let v = 0; v < V; v++) p[v] /= Z;
  return p;
}
function neuralProb(model, ctxIds, t) {
  const ctx = new Uint8Array(model.K);
  for (let j = 0; j < model.K; j++) ctx[j] = ctxIds[t - model.K + j];
  return neuralProbCtx(model, ctx);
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
function trainGate(model, lookup, ids, split, V, K, UNK, epochs = 2, lr = 0.05, prior = 0.001, noiseRate = 0) {
  const featLen = 9;
  const w = new Float64Array(featLen), aw = new Float64Array(featLen), gw = new Float64Array(featLen);
  const eps = 1e-8;
  const mean = new Float64Array(featLen), std = new Float64Array(featLen);
  const noiseRng = mulberry32(424242 + Math.floor(noiseRate * 1000));
  const sum = new Float64Array(featLen), sum2 = new Float64Array(featLen); let n = 0;
  for (let t = K; t < split; t++) {
    const ctx = makeCtx(ids, t, K, V, noiseRate, noiseRng);
    const pN = neuralProbCtx(model, ctx);
    const pL = lookup.dist(ctx[K - 1]);
    const f = rawFeatures(pN, pL, lookup, ctx[K - 1], UNK);
    for (let j = 1; j < featLen; j++) { sum[j] += f[j]; sum2[j] += f[j] * f[j]; }
    n++;
  }
  for (let j = 1; j < featLen; j++) { mean[j] = sum[j] / n; std[j] = Math.max(Math.sqrt(Math.max(sum2[j] / n - mean[j] * mean[j], 1e-8)), 0.1); }
  function features(prev, pN, pL) {
    const f = rawFeatures(pN, pL, lookup, prev, UNK);
    const g = new Array(featLen); g[0] = 1;
    for (let j = 1; j < featLen; j++) g[j] = Math.max(-5, Math.min(5, (f[j] - mean[j]) / std[j]));
    return g;
  }
  for (let ep = 0; ep < epochs; ep++) {
    for (let t = K; t < split; t++) {
      const ctx = makeCtx(ids, t, K, V, noiseRate, noiseRng);
      const prev = ctx[K - 1];
      const pN = neuralProbCtx(model, ctx), pL = lookup.dist(prev);
      const f = features(prev, pN, pL);
      let z = 0; for (let i = 0; i < featLen; i++) z += w[i] * f[i];
      z = Math.max(-20, Math.min(20, z));
      const lam = sigmoid(z);
      const target = ids[t];
      const pMix = Math.max(lam * pN[target] + (1 - lam) * pL[target], 1e-12);
      const dLdLam = -(pN[target] - pL[target]) / pMix + 2 * prior * z;
      const dz = dLdLam * lam * (1 - lam);
      for (let i = 0; i < featLen; i++) gw[i] = dz * f[i];
      for (let i = 0; i < featLen; i++) { aw[i] += gw[i] * gw[i]; w[i] -= lr * gw[i] / (Math.sqrt(aw[i]) + eps); }
    }
  }
  return { w, mean, std, features };
}
function gateLambda(gate, prev, pN, pL) {
  const f = gate.features(prev, pN, pL);
  let z = 0; for (let i = 0; i < gate.w.length; i++) z += gate.w[i] * f[i];
  return sigmoid(z);
}
function evalAll(model, gate, lookup, ctxIds, targetIds, start, end, V) {
  let lin = 0, mix = 0, big = 0, cnt = 0, gateSum = 0;
  for (let t = start; t < end; t++) {
    const pN = neuralProb(model, ctxIds, t);
    const pL = lookup.dist(ctxIds[t - 1]);
    const target = targetIds[t];
    const lam = gateLambda(gate, ctxIds[t - 1], pN, pL);
    lin -= Math.log(Math.max(pN[target], 1e-12));
    big -= Math.log(Math.max(pL[target], 1e-12));
    mix -= Math.log(Math.max(lam * pN[target] + (1 - lam) * pL[target], 1e-12));
    gateSum += lam; cnt++;
  }
  return { lin: lin / cnt / Math.LN2, mix: mix / cnt / Math.LN2, big: big / cnt / Math.LN2, gate: gateSum / cnt };
}

function buildDetector(ids, split, V, k = 0.1) {
  const counts = new Array(V); for (let i = 0; i < V; i++) counts[i] = new Float64Array(V);
  const row = new Float64Array(V);
  for (let t = 1; t < split; t++) { counts[ids[t - 1]][ids[t]] += 1; row[ids[t - 1]] += 1; }
  function scoreCtx(ctx) {
    let s = 0;
    for (let j = 1; j < ctx.length; j++) {
      const prev = ctx[j - 1], c = ctx[j];
      const p = (counts[prev][c] + k) / (row[prev] + k * V);
      s -= Math.log(p);
    }
    return s / Math.max(ctx.length - 1, 1);
  }
  return { scoreCtx };
}
function quantile(a, q) {
  const b = a.slice().sort((x, y) => x - y);
  return b[Math.floor(q * (b.length - 1))];
}
function evalSwitch(cleanModel, cleanGate, robustModel, robustGate, lookup, ctxIds, targetIds, corruptFlag, start, end, V, threshold, scoreCtx, trackCorrupt) {
  let clean = 0, robust = 0, sw = 0, cnt = 0, flags = 0;
  let anyCorrupt = 0, flaggedCorrupt = 0, flaggedClean = 0, cleanCount = 0;
  const K = cleanModel.K;
  for (let t = start; t < end; t++) {
    const ctx = ctxIds.slice(t - K, t);
    const sc = scoreCtx(ctx);
    const flag = sc > threshold;
    const pL = lookup.dist(ctxIds[t - 1]);
    const pNc = neuralProbCtx(cleanModel, ctx);
    const pNr = neuralProbCtx(robustModel, ctx);
    const lamC = gateLambda(cleanGate, ctxIds[t - 1], pNc, pL);
    const lamR = gateLambda(robustGate, ctxIds[t - 1], pNr, pL);
    const target = targetIds[t];
    const pC = lamC * pNc[target] + (1 - lamC) * pL[target];
    const pR = lamR * pNr[target] + (1 - lamR) * pL[target];
    clean -= Math.log(Math.max(pC, 1e-12));
    robust -= Math.log(Math.max(pR, 1e-12));
    sw -= Math.log(Math.max(flag ? pR : pC, 1e-12));
    let ac = false;
    if (trackCorrupt) for (let j = t - K; j < t; j++) if (corruptFlag[j]) ac = true;
    if (ac) anyCorrupt++;
    else cleanCount++;
    if (flag) { flags++; if (ac) flaggedCorrupt++; else flaggedClean++; }
    cnt++;
  }
  return {
    clean: clean / cnt / Math.LN2,
    robust: robust / cnt / Math.LN2,
    switch: sw / cnt / Math.LN2,
    flagRate: flags / cnt,
    detection: anyCorrupt ? flaggedCorrupt / anyCorrupt : 0,
    fpr: cleanCount ? flaggedClean / cleanCount : 0,
  };
}

const text = files.join("");
const N = text.length;
const train = text.slice(0, Math.floor(N * 0.9));
const test = text.slice(Math.floor(N * 0.9), N);
console.log(`chars=${N} train=${Math.floor(N * 0.9)} test=${N - Math.floor(N * 0.9)}`);
console.log("seed\tclean_model_clean\trobust_model_clean\tswitch_clean\tclean_fpr\tclean_model_noisy\trobust_model_noisy\tswitch_noisy\tdetect");
const rows = [];
for (const seed of [1, 2, 3]) {
  const { ids, split, V } = buildIds(train, test, 48);
  const UNK = V - 1;
  const K = 6;
  const testMid = split + Math.floor((ids.length - split) / 2);
  const cleanModel = trainLinear(ids, split, V, seed, 16, K, 2, 0.05, 0);
  const robustModel = trainLinear(ids, split, V, seed, 16, K, 2, 0.05, 0.1);
  const lookup = buildLookup(ids, split, V);
  const cleanGate = trainGate(cleanModel, lookup, ids, split, V, K, UNK, 2, 0.05, 0.001, 0);
  const robustGate = trainGate(robustModel, lookup, ids, split, V, K, UNK, 2, 0.05, 0.001, 0.1);
  const detector = buildDetector(ids, split, V);
  const cal = [];
  for (let t = split + K; t < testMid; t++) cal.push(detector.scoreCtx(ids.slice(t - K, t)));
  const threshold = quantile(cal, 0.95);
  const cleanEv = evalSwitch(cleanModel, cleanGate, robustModel, robustGate, lookup, ids, ids, null, testMid, ids.length, V, threshold, detector.scoreCtx, false);
  const noisy = ids.slice();
  const cf = new Uint8Array(ids.length);
  const rng = mulberry32(seed + 777);
  for (let t = testMid; t < ids.length; t++) if (rng() < 0.1) { noisy[t] = Math.floor(rng() * V); cf[t] = 1; }
  const noisyEv = evalSwitch(cleanModel, cleanGate, robustModel, robustGate, lookup, noisy, ids, cf, testMid, ids.length, V, threshold, detector.scoreCtx, true);
  rows.push({ cleanEv, noisyEv });
  console.log(`${seed}\t${cleanEv.clean.toFixed(4)}\t${cleanEv.robust.toFixed(4)}\t${cleanEv.switch.toFixed(4)}\t${(cleanEv.flagRate*100).toFixed(1)}%\t${noisyEv.clean.toFixed(4)}\t${noisyEv.robust.toFixed(4)}\t${noisyEv.switch.toFixed(4)}\t${(noisyEv.detection*100).toFixed(1)}%`);
}
const avg = fn => rows.reduce((s, r) => s + fn(r), 0) / rows.length;
console.log("--- mean ---");
console.log(`clean: clean_model=${avg(r => r.cleanEv.clean).toFixed(4)} robust=${avg(r => r.cleanEv.robust).toFixed(4)} switch=${avg(r => r.cleanEv.switch).toFixed(4)} fpr=${(avg(r => r.cleanEv.flagRate)*100).toFixed(1)}%`);
console.log(`noisy: clean_model=${avg(r => r.noisyEv.clean).toFixed(4)} robust=${avg(r => r.noisyEv.robust).toFixed(4)} switch=${avg(r => r.noisyEv.switch).toFixed(4)} detect=${(avg(r => r.noisyEv.detection)*100).toFixed(1)}% fpr=${(avg(r => r.noisyEv.fpr)*100).toFixed(1)}%`);
