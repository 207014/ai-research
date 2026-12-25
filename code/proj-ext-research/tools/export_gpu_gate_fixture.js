// Non-Python export: lookup + learned gate + E/U/b joint GPU training fixture.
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
function entropy(p) { let e = 0; for (const x of p) if (x > 0) e -= x * Math.log(x); return e; }
function maxp(p) { let m = 0; for (const x of p) if (x > m) m = x; return m; }

const all = paths.map(loadFile).join("");
const N = all.length, trainText = all.slice(0, Math.floor(N * 0.9)), testText = all.slice(Math.floor(N * 0.9), N);
const V = Number(process.argv[2] || 48);
const d = Number(process.argv[3] || 16);
const K = 6;
const outPath = process.argv[4] || "D:/研究/tmp/gpu_gate_model.bin";
if (!Number.isInteger(V) || !Number.isInteger(d) || V < 2 || d < 1) throw new Error("usage: node tools/export_gpu_gate_fixture.js [V] [d] [outPath]");
const freq = new Map();
for (const ch of trainText) freq.set(ch, (freq.get(ch) || 0) + 1);
const top = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, V - 1).map(x => x[0]);
const stoi = new Map(); top.forEach((ch, i) => stoi.set(ch, i));
const UNK = V - 1;
const map = s => { const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = stoi.has(s[i]) ? stoi.get(s[i]) : UNK; return a; };
const trainIds = map(trainText), testIds = map(testText);
const ids = new Uint8Array(trainIds.length + testIds.length); ids.set(trainIds); ids.set(testIds, trainIds.length);
const split = trainIds.length;
const rng = randnGen(mulberry32(123));
const E = new Float32Array(V * d), U = new Float32Array(d * V), b = new Float32Array(V);
for (let i = 0; i < E.length; i++) E[i] = rng() * 0.1;
for (let i = 0; i < U.length; i++) U[i] = rng() * 0.1;
function neuralProb(t) {
  const h = new Float64Array(d), logits = new Float64Array(V);
  for (let j = t - K; j < t; j++) { const c = ids[j]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
  for (let v = 0; v < V; v++) { let s = b[v]; for (let q = 0; q < d; q++) s += U[q * V + v] * h[q]; logits[v] = s; }
  let mx = -Infinity; for (const s of logits) if (s > mx) mx = s;
  let z = 0; const p = new Float64Array(V);
  for (let v = 0; v < V; v++) { p[v] = Math.exp(logits[v] - mx); z += p[v]; }
  for (let v = 0; v < V; v++) p[v] /= z;
  return p;
}
const counts = Array.from({ length: V }, () => new Float64Array(V));
const row = new Float64Array(V), uni = new Float64Array(V);
for (let t = 0; t < split; t++) { const c = ids[t]; uni[c]++; if (t > 0) { counts[ids[t - 1]][c]++; row[ids[t - 1]]++; } }
let total = 0; for (const x of uni) total += x;
function lookupDist(prev) {
  const p = new Float64Array(V);
  if (row[prev] > 0) { for (let v = 0; v < V; v++) p[v] = (counts[prev][v] + 0.1) / (row[prev] + 0.1 * V); }
  else { for (let v = 0; v < V; v++) p[v] = (uni[v] + 0.1) / (total + 0.1 * V); }
  return p;
}
function makePart(start, end, withNeural) {
  const count = end - start;
  const ctx = new Uint8Array(count * K), target = new Uint8Array(count);
  const pL = new Float32Array(count), feat = new Float32Array(count * 4);
  const neuralFeat = withNeural ? new Float32Array(count * 2) : null;
  for (let i = 0; i < count; i++) {
    const t = start + i, prev = ids[t - 1];
    for (let j = 0; j < K; j++) ctx[i * K + j] = ids[t - K + j];
    target[i] = ids[t];
    const pl = lookupDist(prev);
    pL[i] = pl[target[i]];
    feat[i * 4] = entropy(pl);
    feat[i * 4 + 1] = maxp(pl);
    feat[i * 4 + 2] = Math.log1p(row[prev]);
    feat[i * 4 + 3] = prev === UNK ? 1 : 0;
    if (withNeural) {
      const pn = neuralProb(t);
      neuralFeat[i * 2] = entropy(pn);
      neuralFeat[i * 2 + 1] = maxp(pn);
    }
  }
  return { ctx, target, pL, feat, neuralFeat };
}
const tr = makePart(K, split, true), te = makePart(split, ids.length, false);
const mean = new Float32Array(9), std = new Float32Array(9);
mean[0] = 0; std[0] = 1;
for (let i = 0; i < tr.neuralFeat.length / 2; i++) {
  mean[1] += tr.neuralFeat[i * 2]; mean[2] += tr.feat[i * 4];
  mean[3] += tr.neuralFeat[i * 2 + 1]; mean[4] += tr.feat[i * 4 + 1];
  mean[5] += tr.neuralFeat[i * 2] - tr.feat[i * 4];
  mean[6] += tr.neuralFeat[i * 2 + 1] - tr.feat[i * 4 + 1];
  mean[7] += tr.feat[i * 4 + 2]; mean[8] += tr.feat[i * 4 + 3];
}
for (let j = 1; j < 9; j++) mean[j] /= tr.target.length;
for (let i = 0; i < tr.target.length; i++) {
  const f = [1, tr.neuralFeat[i * 2], tr.feat[i * 4], tr.neuralFeat[i * 2 + 1], tr.feat[i * 4 + 1], tr.neuralFeat[i * 2] - tr.feat[i * 4], tr.neuralFeat[i * 2 + 1] - tr.feat[i * 4 + 1], tr.feat[i * 4 + 2], tr.feat[i * 4 + 3]];
  for (let j = 1; j < 9; j++) std[j] += (f[j] - mean[j]) ** 2;
}
for (let j = 1; j < 9; j++) std[j] = Math.sqrt(Math.max(std[j] / tr.target.length, 1e-8));
const W = new Float32Array(9);
const header = Buffer.alloc(32); header.write("UPRG1", 0, "ascii"); header.writeUInt32LE(V, 8); header.writeUInt32LE(d, 12); header.writeUInt32LE(K, 16); header.writeUInt32LE(tr.target.length, 20); header.writeUInt32LE(te.target.length, 24);
const out = Buffer.concat([
  header, Buffer.from(E.buffer), Buffer.from(U.buffer), Buffer.from(b.buffer), Buffer.from(W.buffer), Buffer.from(mean.buffer), Buffer.from(std.buffer),
  Buffer.from(tr.ctx), Buffer.from(tr.target), Buffer.from(tr.pL.buffer), Buffer.from(tr.feat.buffer),
  Buffer.from(te.ctx), Buffer.from(te.target), Buffer.from(te.pL.buffer), Buffer.from(te.feat.buffer)
]);
fs.writeFileSync(outPath, out);
console.log(`exported gate fixture V=${V} d=${d} K=${K} Ntr=${tr.target.length} Nte=${te.target.length} bytes=${out.length} path=${outPath}`);
