// Non-Python verification: real-text char-level next-char prediction.
// Compares lookup n-grams, linear context (bag), and adjacent-pair binding.
// Node.js only. No external deps.

const fs = require("fs");

function loadText(paths) {
  let s = "";
  for (const p of paths) {
    const raw = fs.readFileSync(p, "utf8");
    for (const line of raw.split(/\r?\n/)) {
      if (!line.trim()) continue;
      try {
        const o = JSON.parse(line);
        s += (o.text || o.content || "") + "\n";
      } catch (e) { /* skip non-JSON */ }
    }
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

const text = loadText([
  "D:/语料/手写语料/04_叙事文学.jsonl",
  "D:/语料/手写语料/05_议论说理.jsonl",
  "D:/语料/手写语料/06_科普说明.jsonl",
]).slice(0, 60000);

// vocab: top V chars + UNK
const Vtarget = 48;
const freq = new Map();
for (const ch of text) freq.set(ch, (freq.get(ch) || 0) + 1);
const top = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, Vtarget - 1).map(x => x[0]);
const stoi = new Map();
top.forEach((ch, i) => stoi.set(ch, i));
const UNK = Vtarget - 1;
const ids = new Uint8Array(text.length);
for (let i = 0; i < text.length; i++) ids[i] = stoi.has(text[i]) ? stoi.get(text[i]) : UNK;
const V = Vtarget;
const split = Math.floor(ids.length * 0.9);
console.log(`chars=${ids.length} train=${split} test=${ids.length - split} vocab=${V}`);
console.log(`top chars: ${top.join("")}`);

function bitsLookup(order, k = 0.1) {
  const maps = [];
  for (let o = 0; o <= order; o++) maps.push(new Map());
  for (let t = 0; t < split; t++) {
    for (let o = 0; o <= order; o++) {
      if (t - o < 0) continue;
      let key = "";
      for (let j = t - o; j < t; j++) key += ids[j] + ",";
      let m = maps[o].get(key);
      if (!m) { m = new Float64Array(V); maps[o].set(key, m); }
      m[ids[t]] += 1;
    }
  }
  function prob(o, key, c) {
    const m = maps[o].get(key);
    if (m) {
      let total = 0; for (let v = 0; v < V; v++) total += m[v];
      if (total > 0) return (m[c] + k) / (total + k * V);
    }
    if (o === 0) return 1 / V;
    let key2 = "";
    for (let j = 1; j < key.split(",").length - 1; j++) key2 += key.split(",")[j] + ",";
    return prob(o - 1, key2, c);
  }
  let loss = 0, cnt = 0;
  for (let t = split; t < ids.length; t++) {
    if (t - order < 0) continue;
    let key = "";
    for (let j = t - order; j < t; j++) key += ids[j] + ",";
    const p = Math.max(prob(order, key, ids[t]), 1e-12);
    loss -= Math.log(p); cnt++;
  }
  return loss / cnt / Math.LN2;
}

function trainNeural(mode, seed, d = 16, K = 6, epochs = 2, lr = 0.05) {
  const rng = mulberry32(seed);
  const randn = randnGen(rng);
  const E = new Float64Array(V * d), U = new Float64Array(d * V), b = new Float64Array(V);
  for (let i = 0; i < E.length; i++) E[i] = randn() * 0.1;
  for (let i = 0; i < U.length; i++) U[i] = randn() * 0.1;
  const aE = new Float64Array(V * d), aU = new Float64Array(d * V), ab = new Float64Array(V);
  const gE = new Float64Array(V * d), gU = new Float64Array(d * V), gb = new Float64Array(V);
  const h = new Float64Array(d), gh = new Float64Array(d), logits = new Float64Array(V);
  const eps = 1e-8;
  function forward(ctx) {
    h.fill(0);
    if (mode === "linear") {
      for (let j = 0; j < K; j++) {
        const c = ctx[j];
        for (let q = 0; q < d; q++) h[q] += E[c * d + q];
      }
    } else {
      for (let j = 0; j < K - 1; j++) {
        const a = ctx[j], bch = ctx[j + 1];
        for (let q = 0; q < d; q++) h[q] += E[a * d + q] * E[bch * d + q];
      }
    }
    for (let v = 0; v < V; v++) {
      let s = b[v];
      for (let q = 0; q < d; q++) s += U[q * V + v] * h[q];
      logits[v] = s;
    }
  }
  function lossAt(t, backward) {
    const ctx = [];
    for (let j = t - K; j < t; j++) ctx.push(ids[j]);
    forward(ctx);
    let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
    let Z = 0; const p = new Float64Array(V);
    for (let v = 0; v < V; v++) { p[v] = Math.exp(logits[v] - mx); Z += p[v]; }
    let loss = 0; for (let v = 0; v < V; v++) p[v] /= Z;
    loss = -Math.log(Math.max(p[ids[t]], 1e-12));
    if (!backward) return loss;
    const gl = new Float64Array(V); for (let v = 0; v < V; v++) gl[v] = p[v];
    gl[ids[t]] -= 1;
    gU.fill(0); gb.fill(0); gh.fill(0);
    for (let v = 0; v < V; v++) { gb[v] = gl[v]; for (let q = 0; q < d; q++) gU[q * V + v] = h[q] * gl[v]; }
    for (let q = 0; q < d; q++) { let s = 0; for (let v = 0; v < V; v++) s += U[q * V + v] * gl[v]; gh[q] = s; }
    gE.fill(0);
    if (mode === "linear") {
      for (let j = 0; j < K; j++) { const c = ctx[j]; for (let q = 0; q < d; q++) gE[c * d + q] += gh[q]; }
    } else {
      for (let j = 0; j < K - 1; j++) {
        const a = ctx[j], bch = ctx[j + 1];
        for (let q = 0; q < d; q++) {
          gE[a * d + q] += gh[q] * E[bch * d + q];
          gE[bch * d + q] += gh[q] * E[a * d + q];
        }
      }
    }
    for (let i = 0; i < E.length; i++) { aE[i] += gE[i] * gE[i]; E[i] -= lr * gE[i] / (Math.sqrt(aE[i]) + eps); }
    for (let i = 0; i < U.length; i++) { aU[i] += gU[i] * gU[i]; U[i] -= lr * gU[i] / (Math.sqrt(aU[i]) + eps); }
    for (let i = 0; i < V; i++) { ab[i] += gb[i] * gb[i]; b[i] -= lr * gb[i] / (Math.sqrt(ab[i]) + eps); }
    return loss;
  }
  for (let ep = 0; ep < epochs; ep++) {
    for (let t = K; t < split; t++) lossAt(t, true);
  }
  let loss = 0, cnt = 0;
  for (let t = split; t < ids.length; t++) { loss += lossAt(t, false); cnt++; }
  return loss / cnt / Math.LN2;
}

console.log("=== Real-text char-level bits/char ===");
console.log("unigram\t" + bitsLookup(0).toFixed(4));
console.log("bigram\t" + bitsLookup(1).toFixed(4));
console.log("trigram\t" + bitsLookup(2).toFixed(4));
const seeds = [1, 2, 3];
for (const mode of ["linear", "binding"]) {
  const vals = seeds.map(s => trainNeural(mode, s, 16, 6, 2, 0.05));
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const std = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length);
  console.log(`${mode}\t${mean.toFixed(4)}\t(std ${std.toFixed(4)})`);
}
