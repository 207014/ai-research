// Non-Python export: fixed-embedding softmax regression fixture for GPU training verification.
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
const all = paths.map(loadFile).join("");
const N = all.length, trainText = all.slice(0, Math.floor(N * 0.9)), testText = all.slice(Math.floor(N * 0.9), N);
const V = 48, d = 16, K = 6;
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
function makeH(start, end) {
  const count = end - start, h = new Float32Array(count * d), target = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    const t = start + i;
    for (let j = 0; j < K; j++) {
      const c = ids[t - K + j];
      for (let q = 0; q < d; q++) h[i * d + q] += E[c * d + q];
    }
    target[i] = ids[t];
  }
  return { h, target };
}
const tr = makeH(K, split), te = makeH(split, ids.length);
const header = Buffer.alloc(24); header.write("UPRT1", 0, "ascii"); header.writeUInt32LE(V, 8); header.writeUInt32LE(d, 12); header.writeUInt32LE(tr.h.length / d, 16); header.writeUInt32LE(te.h.length / d, 20);
const out = Buffer.concat([header, Buffer.from(U.buffer), Buffer.from(b.buffer), Buffer.from(tr.h.buffer), Buffer.from(tr.target), Buffer.from(te.h.buffer), Buffer.from(te.target)]);
fs.writeFileSync("D:/研究/tmp/gpu_train_model.bin", out);
console.log(`exported train fixture V=${V} d=${d} Ntr=${tr.h.length / d} Nte=${te.h.length / d} bytes=${out.length}`);
