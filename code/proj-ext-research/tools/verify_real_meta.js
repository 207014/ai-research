// Non-Python verification: validation-based meta-selection among lookup/linear/mixtures.
// Node.js only. No external deps.

const fs = require("fs");
const readline = require("readline");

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
async function loadTextStream(path, maxChars) {
  const stream = fs.createReadStream(path, { encoding: "utf8" });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
  let s = "";
  for await (const line of rl) {
    if (!line.trim()) continue;
    try { const o = JSON.parse(line); s += (o.text || o.content || "") + "\n"; } catch (e) {}
    if (s.length >= maxChars) { rl.close(); stream.destroy(); break; }
  }
  return s.slice(0, maxChars);
}
function buildIds3(trainText, valText, testText, Vtarget = 48) {
  const freq = new Map();
  for (const ch of trainText) freq.set(ch, (freq.get(ch) || 0) + 1);
  const top = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, Vtarget - 1).map(x => x[0]);
  const stoi = new Map(); top.forEach((ch, i) => stoi.set(ch, i));
  const UNK = Vtarget - 1;
  const map = (s) => { const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = stoi.has(s[i]) ? stoi.get(s[i]) : UNK; return a; };
  const tr = map(trainText), va = map(valText), te = map(testText);
  const ids = new Uint8Array(tr.length + va.length + te.length);
  ids.set(tr); ids.set(va, tr.length); ids.set(te, tr.length + va.length);
  return { ids, trainEnd: tr.length, valStart: tr.length, valEnd: tr.length + va.length, testStart: tr.length + va.length, V: Vtarget, UNK };
}
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function entropy(p) { let e = 0; for (let v = 0; v < p.length; v++) if (p[v] > 0) e -= p[v] * Math.log(p[v]); return e; }
function maxp(p) { let m = 0; for (let v = 0; v < p.length; v++) if (p[v] > m) m = p[v]; return m; }

function trainLinear(ids, trainEnd, V, seed, d = 16, K = 6, epochs = 2, lr = 0.05) {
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
  for (let ep = 0; ep < epochs; ep++) for (let t = K; t < trainEnd; t++) lossAt(t, true);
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
function buildLookup(ids, trainEnd, V, k = 0.1) {
  const counts = new Array(V); for (let i = 0; i < V; i++) counts[i] = new Float64Array(V);
  const row = new Float64Array(V), uni = new Float64Array(V);
  for (let t = 0; t < trainEnd; t++) { const c = ids[t]; uni[c] += 1; if (t > 0) { counts[ids[t - 1]][c] += 1; row[ids[t - 1]] += 1; } }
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
function trainGateMeta(mode, model, lookup, ids, trainEnd, valStart, valEnd, testStart, testEnd, V, K, UNK, epochs = 2, lr = 0.05, prior = 0.001) {
  const featLen = mode === "const" ? 1 : 9;
  const w = new Float64Array(featLen), aw = new Float64Array(featLen), gw = new Float64Array(featLen);
  const eps = 1e-8;
  const mean = new Float64Array(featLen), std = new Float64Array(featLen);
  if (mode !== "const") {
    const sum = new Float64Array(featLen), sum2 = new Float64Array(featLen); let n = 0;
    for (let t = K; t < trainEnd; t++) {
      const f = rawFeatures(neuralProb(model, ids, t), lookup.dist(ids[t - 1]), lookup, ids[t - 1], UNK);
      for (let j = 1; j < featLen; j++) { sum[j] += f[j]; sum2[j] += f[j] * f[j]; }
      n++;
    }
    for (let j = 1; j < featLen; j++) { mean[j] = sum[j] / n; std[j] = Math.sqrt(Math.max(sum2[j] / n - mean[j] * mean[j], 1e-8)); }
  }
  function features(prev, pN, pL) {
    if (mode === "const") return [1];
    const f = rawFeatures(pN, pL, lookup, prev, UNK);
    const g = new Array(featLen); g[0] = 1;
    for (let j = 1; j < featLen; j++) g[j] = (f[j] - mean[j]) / std[j];
    return g;
  }
  for (let ep = 0; ep < epochs; ep++) {
    for (let t = K; t < trainEnd; t++) {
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
  function evalRange(start, end) {
    let loss = 0, cnt = 0, gate = 0;
    for (let t = start; t < end; t++) {
      const prev = ids[t - 1];
      const pN = neuralProb(model, ids, t), pL = lookup.dist(prev);
      const f = features(prev, pN, pL);
      let z = 0; for (let i = 0; i < featLen; i++) z += w[i] * f[i];
      const lam = sigmoid(z);
      loss -= Math.log(Math.max(lam * pN[ids[t]] + (1 - lam) * pL[ids[t]], 1e-12));
      gate += lam; cnt++;
    }
    return { bits: loss / cnt / Math.LN2, gate: gate / cnt };
  }
  const va = evalRange(valStart, valEnd), te = evalRange(testStart, testEnd);
  return { valBits: va.bits, testBits: te.bits, gateVal: va.gate, gateTest: te.gate };
}
function bitsBigram(ids, lookup, start, end) {
  let loss = 0, cnt = 0;
  for (let t = start; t < end; t++) { loss -= Math.log(Math.max(lookup.dist(ids[t - 1])[ids[t]], 1e-12)); cnt++; }
  return loss / cnt / Math.LN2;
}
function bitsLinear(model, ids, start, end) {
  let loss = 0, cnt = 0;
  for (let t = start; t < end; t++) { loss -= Math.log(Math.max(neuralProb(model, ids, t)[ids[t]], 1e-12)); cnt++; }
  return loss / cnt / Math.LN2;
}

function runMeta(name, text, Vtarget, d, K, seeds = [1, 2]) {
  const N = text.length;
  const a = Math.floor(N * 0.75), b = Math.floor(N * 0.90);
  const { ids, trainEnd, valStart, valEnd, testStart, V, UNK } = buildIds3(text.slice(0, a), text.slice(a, b), text.slice(b), Vtarget);
  console.log(`\n=== ${name} ===`);
  console.log(`train=${trainEnd} val=${valEnd - valStart} test=${ids.length - testStart} vocab=${V}`);
  const lookup = buildLookup(ids, trainEnd, V);
  const bigVal = bitsBigram(ids, lookup, valStart, valEnd);
  const bigTest = bitsBigram(ids, lookup, testStart, ids.length);
  const names = ["bigram", "linear", "const", "conf"];
  const val = { bigram: bigVal }, test = { bigram: bigTest };
  const chosen = [];
  const testSelected = [], testOracle = [];
  for (const seed of seeds) {
    const model = trainLinear(ids, trainEnd, V, seed, d, K, 2, 0.05);
    val.linear = bitsLinear(model, ids, valStart, valEnd);
    test.linear = bitsLinear(model, ids, testStart, ids.length);
    const gc = trainGateMeta("const", model, lookup, ids, trainEnd, valStart, valEnd, testStart, ids.length, V, K, UNK, 2, 0.05, 0.001);
    const gf = trainGateMeta("conf", model, lookup, ids, trainEnd, valStart, valEnd, testStart, ids.length, V, K, UNK, 2, 0.05, 0.001);
    val.const = gc.valBits; test.const = gc.testBits;
    val.conf = gf.valBits; test.conf = gf.testBits;
    // select by validation
    let bestName = names[0], bestVal = val[names[0]];
    for (const nm of names) if (val[nm] < bestVal) { bestVal = val[nm]; bestName = nm; }
    chosen.push(bestName);
    testSelected.push(test[bestName]);
    testOracle.push(Math.min(...names.map(nm => test[nm])));
    console.log(`seed ${seed}: val ${names.map(nm => `${nm}=${val[nm].toFixed(4)}`).join(" ")} -> choose ${bestName} (test ${test[bestName].toFixed(4)})`);
  }
  const mean = arr => arr.reduce((x, y) => x + y, 0) / arr.length;
  console.log(`--- ${name} summary ---`);
  for (const nm of names) console.log(`${nm}\tval=${val[nm].toFixed(4)}\ttest=${test[nm].toFixed(4)}`);
  console.log(`meta-selected test mean=${mean(testSelected).toFixed(4)}; oracle test mean=${mean(testOracle).toFixed(4)}; choices=${chosen.join(",")}`);
}

(async () => {
  const path = "D:/语料/dialogue_knowledge_v1/knowledge_00.jsonl";
  const text = await loadTextStream(path, 200000);
  runMeta("200k small V48 d16 K6", text, 48, 16, 6, [1, 2]);
  runMeta("200k large V96 d32 K8", text, 96, 32, 8, [1, 2]);
})();
