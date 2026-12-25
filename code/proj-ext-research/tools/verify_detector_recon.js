// Non-Python verification: context-reconstruction anomaly detection for input corruption.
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
function quantile(a, q) {
  const b = a.slice().sort((x, y) => x - y);
  return b[Math.floor(q * (b.length - 1))];
}
function trainReconstructor(ids, split, V, seed, d = 16, K = 6, epochs = 2, lr = 0.05) {
  const rng = mulberry32(seed + 333);
  function randn() { let u = 0, v = 0; while (u === 0) u = rng(); while (v === 0) v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const E = new Float64Array(V * d), U = new Float64Array(d * V), b = new Float64Array(V);
  for (let i = 0; i < E.length; i++) E[i] = randn() * 0.1;
  for (let i = 0; i < U.length; i++) U[i] = randn() * 0.1;
  const aE = new Float64Array(E.length), aU = new Float64Array(U.length), ab = new Float64Array(V);
  const gE = new Float64Array(E.length), gU = new Float64Array(U.length), gb = new Float64Array(V);
  const h = new Float64Array(d), gh = new Float64Array(d), logits = new Float64Array(V);
  const eps = 1e-8;
  function update(param, grad, acc) { for (let i = 0; i < param.length; i++) { acc[i] += grad[i] * grad[i]; param[i] -= lr * grad[i] / (Math.sqrt(acc[i]) + eps); } }
  for (let ep = 0; ep < epochs; ep++) {
    for (let t = K; t < split; t++) {
      const ctx = ids.slice(t - K, t);
      for (let j = 0; j < K; j++) {
        h.fill(0);
        for (let i = 0; i < K; i++) if (i !== j) { const c = ctx[i]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
        for (let v = 0; v < V; v++) { let s = b[v]; for (let q = 0; q < d; q++) s += U[q * V + v] * h[q]; logits[v] = s; }
        let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
        let Z = 0; const p = new Float64Array(V);
        for (let v = 0; v < V; v++) { p[v] = Math.exp(logits[v] - mx); Z += p[v]; }
        for (let v = 0; v < V; v++) p[v] /= Z;
        const gl = new Float64Array(V); for (let v = 0; v < V; v++) gl[v] = p[v];
        gl[ctx[j]] -= 1;
        gU.fill(0); gb.fill(0); gh.fill(0);
        for (let v = 0; v < V; v++) { gb[v] = gl[v]; for (let q = 0; q < d; q++) gU[q * V + v] = h[q] * gl[v]; }
        for (let q = 0; q < d; q++) { let s = 0; for (let v = 0; v < V; v++) s += U[q * V + v] * gl[v]; gh[q] = s; }
        gE.fill(0);
        for (let i = 0; i < K; i++) if (i !== j) { const c = ctx[i]; for (let q = 0; q < d; q++) gE[c * d + q] += gh[q]; }
        update(E, gE, aE); update(U, gU, aU); update(b, gb, ab);
      }
    }
  }
  return { E, U, b, d, K, V };
}
function reconScores(model, ctx) {
  const { E, U, b, d, K, V } = model;
  let mx = 0, sum = 0;
  const h = new Float64Array(d), logits = new Float64Array(V);
  for (let j = 0; j < K; j++) {
    h.fill(0);
    for (let i = 0; i < K; i++) if (i !== j) { const c = ctx[i]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
    for (let v = 0; v < V; v++) { let s = b[v]; for (let q = 0; q < d; q++) s += U[q * V + v] * h[q]; logits[v] = s; }
    let m = -Infinity; for (let v = 0; v < V; v++) if (logits[v] > m) m = logits[v];
    let Z = 0; for (let v = 0; v < V; v++) Z += Math.exp(logits[v] - m);
    const p = Math.exp(logits[ctx[j]] - m) / Z;
    const nll = -Math.log(Math.max(p, 1e-12));
    if (nll > mx) mx = nll; sum += nll;
  }
  return { max: mx, mean: sum / K };
}
function buildBigram(ids, split, V, k = 0.1) {
  const c = new Array(V); for (let i = 0; i < V; i++) c[i] = new Float64Array(V);
  const row = new Float64Array(V);
  for (let t = 1; t < split; t++) { c[ids[t - 1]][ids[t]] += 1; row[ids[t - 1]] += 1; }
  return { score(ctx) { let s = 0; for (let j = 1; j < ctx.length; j++) { const p = (c[ctx[j - 1]][ctx[j]] + k) / (row[ctx[j - 1]] + k * V); s -= Math.log(p); } return s / (ctx.length - 1); } };
}

function run(seed) {
  const text = files.join("");
  const N = text.length;
  const train = text.slice(0, Math.floor(N * 0.9));
  const test = text.slice(Math.floor(N * 0.9), N);
  const { ids, split, V } = buildIds(train, test, 48);
  const K = 6;
  const testMid = split + Math.floor((ids.length - split) / 2);
  const recon = trainReconstructor(ids, split, V, seed, 16, K, 2, 0.05);
  const big = buildBigram(ids, split, V);
  const rng = mulberry32(seed + 777);
  const cal = { bigram: [], rmax: [], rmean: [] };
  for (let t = split + K; t < testMid; t++) {
    const ctx = ids.slice(t - K, t);
    const r = reconScores(recon, ctx);
    cal.bigram.push(big.score(ctx)); cal.rmax.push(r.max); cal.rmean.push(r.mean);
  }
  const th = { bigram: quantile(cal.bigram, 0.95), rmax: quantile(cal.rmax, 0.95), rmean: quantile(cal.rmean, 0.95) };
  const noisy = ids.slice();
  const cf = new Uint8Array(ids.length);
  for (let t = testMid; t < ids.length; t++) if (rng() < 0.1) { noisy[t] = Math.floor(rng() * V); cf[t] = 1; }
  const det = { bigram: 0, rmax: 0, rmean: 0 }, fpr = { bigram: 0, rmax: 0, rmean: 0 };
  let anyCorrupt = 0, cleanCount = 0;
  for (let t = testMid; t < ids.length; t++) {
    const ctx = noisy.slice(t - K, t);
    const r = reconScores(recon, ctx);
    let ac = false; for (let j = t - K; j < t; j++) if (cf[j]) ac = true;
    if (ac) anyCorrupt++; else cleanCount++;
    if (big.score(ctx) > th.bigram) { if (ac) det.bigram++; else fpr.bigram++; }
    if (r.max > th.rmax) { if (ac) det.rmax++; else fpr.rmax++; }
    if (r.mean > th.rmean) { if (ac) det.rmean++; else fpr.rmean++; }
  }
  return {
    det: { bigram: det.bigram / Math.max(anyCorrupt, 1), rmax: det.rmax / Math.max(anyCorrupt, 1), rmean: det.rmean / Math.max(anyCorrupt, 1) },
    fpr: { bigram: fpr.bigram / Math.max(cleanCount, 1), rmax: fpr.rmax / Math.max(cleanCount, 1), rmean: fpr.rmean / Math.max(cleanCount, 1) },
  };
}
console.log("=== Context-reconstruction detector vs bigram (5% FPR, 10% corruption) ===");
console.log("detector\tdetection\tfpr");
const rows = [1, 2, 3].map(run);
for (const name of ["bigram", "rmax", "rmean"]) {
  const d = rows.reduce((s, r) => s + r.det[name], 0) / rows.length;
  const f = rows.reduce((s, r) => s + r.fpr[name], 0) / rows.length;
  console.log(`${name}\t${(d * 100).toFixed(1)}%\t${(f * 100).toFixed(1)}%`);
}
