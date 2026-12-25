// Non-Python verification: real-text scale + OOD generalization for linear/binding/gated context models.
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

function buildIds(trainText, testText, Vtarget) {
  const freq = new Map();
  for (const ch of trainText) freq.set(ch, (freq.get(ch) || 0) + 1);
  const top = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, Vtarget - 1).map(x => x[0]);
  const stoi = new Map(); top.forEach((ch, i) => stoi.set(ch, i));
  const UNK = Vtarget - 1;
  const map = (s) => { const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = stoi.has(s[i]) ? stoi.get(s[i]) : UNK; return a; };
  const trainIds = map(trainText), testIds = map(testText);
  const ids = new Uint8Array(trainIds.length + testIds.length);
  ids.set(trainIds); ids.set(testIds, trainIds.length);
  return { ids, split: trainIds.length, V: Vtarget };
}

function bitsLookup(ids, split, V, order, k = 0.1) {
  const maps = [];
  for (let o = 0; o <= order; o++) maps.push(new Map());
  for (let t = 0; t < split; t++) {
    for (let o = 0; o <= order; o++) {
      if (t - o < 0) continue;
      let key = ""; for (let j = t - o; j < t; j++) key += ids[j] + ",";
      let m = maps[o].get(key); if (!m) { m = new Float64Array(V); maps[o].set(key, m); }
      m[ids[t]] += 1;
    }
  }
  const uni = new Float64Array(V); for (let t = 0; t < split; t++) uni[ids[t]] += 1;
  let uniTotal = 0; for (let v = 0; v < V; v++) uniTotal += uni[v];
  function prob(o, t, c) {
    if (o === 0) return (uni[c] + k) / (uniTotal + k * V);
    let key = ""; for (let j = t - o; j < t; j++) key += ids[j] + ",";
    const m = maps[o].get(key);
    if (m) { let total = 0; for (let v = 0; v < V; v++) total += m[v]; if (total > 0) return (m[c] + k) / (total + k * V); }
    return prob(o - 1, t, c);
  }
  let loss = 0, cnt = 0;
  for (let t = split; t < ids.length; t++) {
    if (t - order < 0) continue;
    loss -= Math.log(Math.max(prob(order, t, ids[t]), 1e-12)); cnt++;
  }
  return loss / cnt / Math.LN2;
}

function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

function trainNeural(mode, ids, split, V, seed, d = 16, K = 6, epochs = 2, lr = 0.05) {
  const randn = randnGen(mulberry32(seed));
  const E = new Float64Array(V * d), U = new Float64Array(d * V), b = new Float64Array(V);
  for (let i = 0; i < E.length; i++) E[i] = randn() * 0.1;
  for (let i = 0; i < U.length; i++) U[i] = randn() * 0.1;
  const Wg = mode === "gated" ? new Float64Array(d * 2 * d) : null;
  const bg = mode === "gated" ? new Float64Array(d) : null;
  if (mode === "gated") for (let i = 0; i < Wg.length; i++) Wg[i] = randn() * 0.1;
  const aE = new Float64Array(E.length), aU = new Float64Array(U.length), ab = new Float64Array(V);
  const aWg = mode === "gated" ? new Float64Array(Wg.length) : null;
  const abg = mode === "gated" ? new Float64Array(d) : null;
  const gE = new Float64Array(E.length), gU = new Float64Array(U.length), gb = new Float64Array(V);
  const gWg = mode === "gated" ? new Float64Array(Wg.length) : null;
  const gbg = mode === "gated" ? new Float64Array(d) : null;
  const h = new Float64Array(d), gh = new Float64Array(d), logits = new Float64Array(V);
  const hL = new Float64Array(d), hB = new Float64Array(d), gate = new Float64Array(d);
  const dhL = new Float64Array(d), dhB = new Float64Array(d), dz = new Float64Array(d);
  const concat = mode === "gated" ? new Float64Array(2 * d) : null;
  const eps = 1e-8;
  let gateSum = 0, gateCnt = 0;

  function forward(ctx) {
    h.fill(0); hL.fill(0); hB.fill(0);
    for (let j = 0; j < K; j++) { const c = ctx[j]; for (let q = 0; q < d; q++) hL[q] += E[c * d + q]; }
    for (let j = 0; j < K - 1; j++) {
      const a = ctx[j], bch = ctx[j + 1];
      for (let q = 0; q < d; q++) hB[q] += E[a * d + q] * E[bch * d + q];
    }
    if (mode === "linear") h.set(hL);
    else if (mode === "binding") h.set(hB);
    else {
      concat.set(hL); concat.set(hB, d);
      for (let q = 0; q < d; q++) {
        let z = bg[q];
        for (let q2 = 0; q2 < 2 * d; q2++) z += Wg[q * 2 * d + q2] * concat[q2];
        gate[q] = sigmoid(z);
        h[q] = gate[q] * hB[q] + (1 - gate[q]) * hL[q];
      }
    }
    for (let v = 0; v < V; v++) {
      let s = b[v];
      for (let q = 0; q < d; q++) s += U[q * V + v] * h[q];
      logits[v] = s;
    }
  }
  function lossAt(t, backward) {
    const ctx = []; for (let j = t - K; j < t; j++) ctx.push(ids[j]);
    forward(ctx);
    let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
    let Z = 0; const p = new Float64Array(V);
    for (let v = 0; v < V; v++) { p[v] = Math.exp(logits[v] - mx); Z += p[v]; }
    for (let v = 0; v < V; v++) p[v] /= Z;
    const loss = -Math.log(Math.max(p[ids[t]], 1e-12));
    if (!backward) {
      if (mode === "gated") for (let q = 0; q < d; q++) { gateSum += gate[q]; gateCnt++; }
      return loss;
    }
    const gl = new Float64Array(V); for (let v = 0; v < V; v++) gl[v] = p[v];
    gl[ids[t]] -= 1;
    gU.fill(0); gb.fill(0); gh.fill(0);
    for (let v = 0; v < V; v++) { gb[v] = gl[v]; for (let q = 0; q < d; q++) gU[q * V + v] = h[q] * gl[v]; }
    for (let q = 0; q < d; q++) { let s = 0; for (let v = 0; v < V; v++) s += U[q * V + v] * gl[v]; gh[q] = s; }
    gE.fill(0); dhL.fill(0); dhB.fill(0);
    if (mode === "linear") dhL.set(gh);
    else if (mode === "binding") dhB.set(gh);
    else {
      gWg.fill(0); gbg.fill(0); dz.fill(0);
      for (let q = 0; q < d; q++) {
        dhL[q] += gh[q] * (1 - gate[q]);
        dhB[q] += gh[q] * gate[q];
        dz[q] = gh[q] * (hB[q] - hL[q]) * gate[q] * (1 - gate[q]);
        gbg[q] = dz[q];
      }
      for (let q = 0; q < d; q++) for (let q2 = 0; q2 < 2 * d; q2++) gWg[q * 2 * d + q2] = dz[q] * concat[q2];
      const dconcat = new Float64Array(2 * d);
      for (let q = 0; q < d; q++) for (let q2 = 0; q2 < 2 * d; q2++) dconcat[q2] += Wg[q * 2 * d + q2] * dz[q];
      for (let q = 0; q < d; q++) { dhL[q] += dconcat[q]; dhB[q] += dconcat[d + q]; }
    }
    for (let j = 0; j < K; j++) { const c = ctx[j]; for (let q = 0; q < d; q++) gE[c * d + q] += dhL[q]; }
    for (let j = 0; j < K - 1; j++) {
      const a = ctx[j], bch = ctx[j + 1];
      for (let q = 0; q < d; q++) {
        gE[a * d + q] += dhB[q] * E[bch * d + q];
        gE[bch * d + q] += dhB[q] * E[a * d + q];
      }
    }
    function ada(param, grad, acc) {
      for (let i = 0; i < param.length; i++) { acc[i] += grad[i] * grad[i]; param[i] -= lr * grad[i] / (Math.sqrt(acc[i]) + eps); }
    }
    ada(E, gE, aE); ada(U, gU, aU); ada(b, gb, ab);
    if (mode === "gated") { ada(Wg, gWg, aWg); ada(bg, gbg, abg); }
    return loss;
  }
  for (let ep = 0; ep < epochs; ep++) for (let t = K; t < split; t++) lossAt(t, true);
  let loss = 0, cnt = 0;
  for (let t = split; t < ids.length; t++) { loss += lossAt(t, false); cnt++; }
  return { bits: loss / cnt / Math.LN2, gate: mode === "gated" ? gateSum / Math.max(gateCnt, 1) : null };
}

function runSetting(name, trainText, testText, Vtarget = 48, d = 16, K = 6, epochs = 2, seeds = [1, 2]) {
  const { ids, split, V } = buildIds(trainText, testText, Vtarget);
  console.log(`\n=== ${name} ===`);
  console.log(`train=${split} test=${ids.length - split} vocab=${V}`);
  console.log("unigram\t" + bitsLookup(ids, split, V, 0).toFixed(4));
  console.log("bigram\t" + bitsLookup(ids, split, V, 1).toFixed(4));
  console.log("trigram\t" + bitsLookup(ids, split, V, 2).toFixed(4));
  for (const mode of ["linear", "binding", "gated"]) {
    const vals = seeds.map(s => trainNeural(mode, ids, split, V, s, d, K, epochs));
    const bs = vals.map(v => v.bits);
    const mean = bs.reduce((a, b) => a + b, 0) / bs.length;
    const std = Math.sqrt(bs.reduce((a, b) => a + (b - mean) ** 2, 0) / bs.length);
    const gate = mode === "gated" ? vals.map(v => v.gate).reduce((a, b) => a + b, 0) / vals.length : null;
    console.log(`${mode}\t${mean.toFixed(4)}\t(std ${std.toFixed(4)})` + (gate !== null ? `\tgate=${gate.toFixed(3)}` : ""));
  }
}

const all = files.join("");
const N = Math.min(all.length, 200000);
const inTrain = all.slice(0, Math.floor(N * 0.9));
const inTest = all.slice(Math.floor(N * 0.9), N);
runSetting("in-domain full ~80k", inTrain, inTest, 48, 16, 6, 2, [1, 2]);

const trainOOD = files.slice(0, 6).join("").slice(0, 140000);
const testOOD = files.slice(6, 9).join("").slice(0, 40000);
runSetting("OOD: train 01-06 / test 07-09", trainOOD, testOOD, 48, 16, 6, 2, [1, 2]);
