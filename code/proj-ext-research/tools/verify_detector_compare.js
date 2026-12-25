// Non-Python verification: detector comparison for input corruption at 5% FPR.
// bigram consistency vs multi-score vs learned logistic anomaly detector.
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
function buildStats(ids, split, V, k = 0.1) {
  const fwd = new Array(V); for (let i = 0; i < V; i++) fwd[i] = new Float64Array(V);
  const rev = new Array(V); for (let i = 0; i < V; i++) rev[i] = new Float64Array(V);
  const fwdRow = new Float64Array(V), revRow = new Float64Array(V);
  const tri = new Map(), triRow = new Map();
  for (let t = 0; t < split; t++) {
    if (t > 0) {
      const a = ids[t - 1], b = ids[t];
      fwd[a][b] += 1; fwdRow[a] += 1;
      rev[b][a] += 1; revRow[b] += 1;
    }
    if (t > 1) {
      const key = ids[t - 2] + "," + ids[t - 1];
      let arr = tri.get(key); if (!arr) { arr = new Float64Array(V); tri.set(key, arr); triRow.set(key, 0); }
      arr[ids[t]] += 1; triRow.set(key, triRow.get(key) + 1);
    }
  }
  return { fwd, rev, fwdRow, revRow, tri, triRow, k, V };
}
function rawFeatures(stats, ctx, UNK) {
  const K = ctx.length, V = stats.V, k = stats.k;
  let fwdSum = 0, revSum = 0, triSum = 0, maxF = 0, unk = 0, triN = 0;
  for (let j = 1; j < K; j++) {
    const a = ctx[j - 1], b = ctx[j];
    let p = (stats.fwd[a][b] + k) / (stats.fwdRow[a] + k * V);
    const n = -Math.log(p); fwdSum += n; if (n > maxF) maxF = n;
    p = (stats.rev[b][a] + k) / (stats.revRow[b] + k * V);
    revSum -= Math.log(p);
  }
  for (let j = 2; j < K; j++) {
    const key = ctx[j - 2] + "," + ctx[j - 1];
    const row = stats.triRow.get(key);
    let p;
    if (row && row > 0) p = (stats.tri.get(key)[ctx[j]] + k) / (row + k * V);
    else p = (stats.fwd[ctx[j - 1]][ctx[j]] + k) / (stats.fwdRow[ctx[j - 1]] + k * V);
    triSum -= Math.log(p); triN++;
  }
  for (let j = 0; j < K; j++) if (ctx[j] === UNK) unk++;
  return [fwdSum / (K - 1), revSum / (K - 1), triSum / Math.max(triN, 1), maxF, unk / K];
}
function stdStats(rows) {
  const d = rows[0].length, mean = new Float64Array(d), std = new Float64Array(d);
  for (const r of rows) for (let j = 0; j < d; j++) mean[j] += r[j];
  for (let j = 0; j < d; j++) mean[j] /= rows.length;
  for (const r of rows) for (let j = 0; j < d; j++) std[j] += (r[j] - mean[j]) ** 2;
  for (let j = 0; j < d; j++) std[j] = Math.sqrt(std[j] / rows.length) + 1e-8;
  return { mean, std };
}
function standardize(f, mean, std) {
  const z = new Array(f.length);
  for (let j = 0; j < f.length; j++) z[j] = (f[j] - mean[j]) / std[j];
  return z;
}
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function quantile(a, q) {
  const b = a.slice().sort((x, y) => x - y);
  return b[Math.floor(q * (b.length - 1))];
}
function trainLogistic(examples, labels, d, epochs = 5, lr = 0.1, l2 = 1e-3) {
  const w = new Float64Array(d);
  let b = 0;
  const aw = new Float64Array(d); let ab = 0;
  const eps = 1e-8;
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = 0; i < examples.length; i++) {
      const z = examples[i];
      let s = b; for (let j = 0; j < d; j++) s += w[j] * z[j];
      const p = sigmoid(s), e = p - labels[i];
      const gw = new Float64Array(d);
      for (let j = 0; j < d; j++) gw[j] = e * z[j] + l2 * w[j];
      for (let j = 0; j < d; j++) { aw[j] += gw[j] * gw[j]; w[j] -= lr * gw[j] / (Math.sqrt(aw[j]) + eps); }
      ab += e * e; b -= lr * e / (Math.sqrt(ab) + eps);
    }
  }
  return { w, b, score: (z) => { let s = b; for (let j = 0; j < d; j++) s += w[j] * z[j]; return sigmoid(s); } };
}

function run(seed) {
  const text = files.join("");
  const N = text.length;
  const train = text.slice(0, Math.floor(N * 0.9));
  const test = text.slice(Math.floor(N * 0.9), N);
  const { ids, split, V, UNK } = buildIds(train, test, 48);
  const K = 6;
  const testMid = split + Math.floor((ids.length - split) / 2);
  const stats = buildStats(ids, split, V);
  // detector training examples from train: clean + 10% corrupted
  const rng = mulberry32(seed + 555);
  const cleanFeats = [], corruptFeats = [];
  for (let t = K; t < split; t += 4) {
    const ctx = ids.slice(t - K, t);
    cleanFeats.push(rawFeatures(stats, ctx, UNK));
    const cc = Uint8Array.from(ctx);
    for (let j = 0; j < K; j++) if (rng() < 0.1) cc[j] = Math.floor(rng() * V);
    corruptFeats.push(rawFeatures(stats, cc, UNK));
  }
  const allFeats = cleanFeats.concat(corruptFeats);
  const ss = stdStats(allFeats);
  const zClean = cleanFeats.map(f => standardize(f, ss.mean, ss.std));
  const zCorrupt = corruptFeats.map(f => standardize(f, ss.mean, ss.std));
  const examples = zClean.concat(zCorrupt);
  const labels = new Float64Array(examples.length);
  for (let i = 0; i < zClean.length; i++) labels[i] = 0;
  for (let i = 0; i < zCorrupt.length; i++) labels[zClean.length + i] = 1;
  const clf = trainLogistic(examples, labels, 5, 5, 0.1, 1e-3);
  function scores(ctx) {
    const f = rawFeatures(stats, ctx, UNK);
    const z = standardize(f, ss.mean, ss.std);
    const multi = Math.max(z[0], z[1], z[2]);
    return { bigram: z[0], multi, learned: clf.score(z) };
  }
  // calibrate on clean first half of test
  const cal = { bigram: [], multi: [], learned: [] };
  for (let t = split + K; t < testMid; t++) {
    const s = scores(ids.slice(t - K, t));
    cal.bigram.push(s.bigram); cal.multi.push(s.multi); cal.learned.push(s.learned);
  }
  const th = { bigram: quantile(cal.bigram, 0.95), multi: quantile(cal.multi, 0.95), learned: quantile(cal.learned, 0.95) };
  // evaluate on clean second half (FPR) and noisy second half (detection)
  const noisy = ids.slice();
  const cf = new Uint8Array(ids.length);
  for (let t = testMid; t < ids.length; t++) if (rng() < 0.1) { noisy[t] = Math.floor(rng() * V); cf[t] = 1; }
  const res = { bigram: [0, 0, 0], multi: [0, 0, 0], learned: [0, 0, 0] }; // [det, fpr, n]
  let anyCorrupt = 0, cleanCount = 0;
  for (let t = testMid; t < ids.length; t++) {
    const ctx = noisy.slice(t - K, t);
    const s = scores(ctx);
    let ac = false; for (let j = t - K; j < t; j++) if (cf[j]) ac = true;
    if (ac) anyCorrupt++; else cleanCount++;
    for (const name of ["bigram", "multi", "learned"]) {
      if (s[name] > th[name]) { if (ac) res[name][0]++; else res[name][1]++; }
    }
  }
  const det = {}, fpr = {};
  for (const name of ["bigram", "multi", "learned"]) {
    det[name] = res[name][0] / Math.max(anyCorrupt, 1);
    fpr[name] = res[name][1] / Math.max(cleanCount, 1);
  }
  return { det, fpr };
}
console.log("=== Detector comparison at 5% FPR (10% context corruption) ===");
console.log("detector\tdetection\tfpr");
const rows = [1, 2, 3].map(run);
for (const name of ["bigram", "multi", "learned"]) {
  const d = rows.reduce((s, r) => s + r.det[name], 0) / rows.length;
  const f = rows.reduce((s, r) => s + r.fpr[name], 0) / rows.length;
  console.log(`${name}\t${(d * 100).toFixed(1)}%\t${(f * 100).toFixed(1)}%`);
}
