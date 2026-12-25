// Non-Python export: joint embedding/output/bias training fixture for GPU verification.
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
function makeCtx(start, end) {
  const count = end - start, ctx = new Uint8Array(count * K), target = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    const t = start + i;
    for (let j = 0; j < K; j++) ctx[i * K + j] = ids[t - K + j];
    target[i] = ids[t];
  }
  return { ctx, target };
}
const tr = makeCtx(K, split), te = makeCtx(split, ids.length);
const header = Buffer.alloc(28); header.write("UPRT2", 0, "ascii"); header.writeUInt32LE(V, 8); header.writeUInt32LE(d, 12); header.writeUInt32LE(K, 16); header.writeUInt32LE(tr.ctx.length / K, 20); header.writeUInt32LE(te.ctx.length / K, 24);
const out = Buffer.concat([header, Buffer.from(E.buffer), Buffer.from(U.buffer), Buffer.from(b.buffer), Buffer.from(tr.ctx), Buffer.from(tr.target), Buffer.from(te.ctx), Buffer.from(te.target)]);
fs.writeFileSync("D:/研究/tmp/gpu_joint_model.bin", out);
console.log(`exported joint fixture V=${V} d=${d} K=${K} Ntr=${tr.ctx.length / K} Nte=${te.ctx.length / K} bytes=${out.length}`);
