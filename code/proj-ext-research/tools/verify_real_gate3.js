// Non-Python verification: three-way gate (bigram lookup + linear + binding) on real text.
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
  const trainIds = map(trainText), testIds = map(testText);
  const ids = new Uint8Array(trainIds.length + testIds.length);
  ids.set(trainIds); ids.set(testIds, trainIds.length);
  return { ids, split: trainIds.length, V: Vtarget, UNK };
}
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function softmax(z) {
  let mx = -Infinity; for (const x of z) if (x > mx) mx = x;
  let s = 0; const p = new Float64Array(z.length);
  for (let i = 0; i < z.length; i++) { p[i] = Math.exp(z[i] - mx); s += p[i]; }
  for (let i = 0; i < z.length; i++) p[i] /= s;
  return p;
}
function entropy(p) { let e = 0; for (let v = 0; v < p.length; v++) if (p[v] > 0) e -= p[v] * Math.log(p[v]); return e; }
function maxp(p) { let m = 0; for (let v = 0; v < p.length; v++) if (p[v] > m) m = p[v]; return m; }

function trainNeural(mode, ids, split, V, seed, d = 16, K = 6, epochs = 2, lr = 0.05) {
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
    if (mode === "linear") {
      for (let j = t - K; j < t; j++) { const c = ids[j]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
    } else {
      for (let j = t - K; j < t - 1; j++) {
        const a = ids[j], bch = ids[j + 1];
        for (let q = 0; q < d; q++) h[q] += E[a * d + q] * E[bch * d + q];
      }
    }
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
    if (mode === "linear") {
      for (let j = t - K; j < t; j++) { const c = ids[j]; for (let q = 0; q < d; q++) gE[c * d + q] += gh[q]; }
    } else {
      for (let j = t - K; j < t - 1; j++) {
        const a = ids[j], bch = ids[j + 1];
        for (let q = 0; q < d; q++) {
          gE[a * d + q] += gh[q] * E[bch * d + q];
          gE[bch * d + q] += gh[q] * E[a * d + q];
        }
      }
    }
    function ada(param, grad, acc) { for (let i = 0; i < param.length; i++) { acc[i] += grad[i] * grad[i]; param[i] -= lr * grad[i] / (Math.sqrt(acc[i]) + eps); } }
    ada(E, gE, aE); ada(U, gU, aU); ada(b, gb, ab);
    return loss;
  }
  for (let ep = 0; ep < epochs; ep++) for (let t = K; t < split; t++) lossAt(t, true);
  return { E, U, b, d, K, V, mode };
}
function neuralProb(model, ids, t) {
  const { E, U, b, d, K, V, mode } = model;
  const h = new Float64Array(d), logits = new Float64Array(V);
  if (mode === "linear") {
    for (let j = t - K; j < t; j++) { const c = ids[j]; for (let q = 0; q < d; q++) h[q] += E[c * d + q]; }
  } else {
    for (let j = t - K; j < t - 1; j++) {
      const a = ids[j], bch = ids[j + 1];
      for (let q = 0; q < d; q++) h[q] += E[a * d + q] * E[bch * d + q];
    }
  }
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

function rawFeatures(pL, pN, pB, lookup, prev, UNK) {
  return [1, entropy(pL), entropy(pN), entropy(pB), maxp(pL), maxp(pN), maxp(pB), Math.log1p(lookup.row[prev]), prev === UNK ? 1 : 0];
}

function trainGate3(mode, lin, bind, lookup, ids, split, V, K, UNK, epochs = 2, lr = 0.05, prior = 1e-4) {
  const featLen = mode === "const" ? 1 : 9;
  const W = [new Float64Array(featLen), new Float64Array(featLen), new Float64Array(featLen)];
  const AW = [new Float64Array(featLen), new Float64Array(featLen), new Float64Array(featLen)];
  const GW = [new Float64Array(featLen), new Float64Array(featLen), new Float64Array(featLen)];
  const eps = 1e-8;
  const mean = new Float64Array(featLen), std = new Float64Array(featLen);
  if (mode !== "const") {
    const sum = new Float64Array(featLen), sum2 = new Float64Array(featLen); let n = 0;
    for (let t = K; t < split; t++) {
      const prev = ids[t - 1];
      const f = rawFeatures(lookup.dist(prev), neuralProb(lin, ids, t), neuralProb(bind, ids, t), lookup, prev, UNK);
      for (let j = 1; j < featLen; j++) { sum[j] += f[j]; sum2[j] += f[j] * f[j]; }
      n++;
    }
    for (let j = 1; j < featLen; j++) { mean[j] = sum[j] / n; std[j] = Math.sqrt(Math.max(sum2[j] / n - mean[j] * mean[j], 1e-8)); }
  }
  function features(prev, pL, pN, pB) {
    if (mode === "const") return [1];
    const f = rawFeatures(pL, pN, pB, lookup, prev, UNK);
    const g = new Array(featLen); g[0] = 1;
    for (let j = 1; j < featLen; j++) g[j] = (f[j] - mean[j]) / std[j];
    return g;
  }
  function gate(f) {
    const z = [0, 0, 0];
    for (let k = 0; k < 3; k++) for (let i = 0; i < featLen; i++) z[k] += W[k][i] * f[i];
    return { z, lam: softmax(z) };
  }
  for (let ep = 0; ep < epochs; ep++) {
    for (let t = K; t < split; t++) {
      const prev = ids[t - 1], target = ids[t];
      const pL = lookup.dist(prev), pN = neuralProb(lin, ids, t), pB = neuralProb(bind, ids, t);
      const f = features(prev, pL, pN, pB);
      const { z, lam } = gate(f);
      const ps = [pL[target], pN[target], pB[target]];
      const pMix = Math.max(lam[0] * ps[0] + lam[1] * ps[1] + lam[2] * ps[2], 1e-12);
      const dLdLam = [-ps[0] / pMix, -ps[1] / pMix, -ps[2] / pMix];
      let dot = 0; for (let k = 0; k < 3; k++) dot += lam[k] * dLdLam[k];
      for (let k = 0; k < 3; k++) {
        let dz = lam[k] * (dLdLam[k] - dot) + 2 * prior * z[k];
        for (let i = 0; i < featLen; i++) GW[k][i] = dz * f[i];
        for (let i = 0; i < featLen; i++) { AW[k][i] += GW[k][i] * GW[k][i]; W[k][i] -= lr * GW[k][i] / (Math.sqrt(AW[k][i]) + eps); }
      }
    }
  }
  let loss = 0, cnt = 0; const gm = [0, 0, 0];
  for (let t = split; t < ids.length; t++) {
    const prev = ids[t - 1], target = ids[t];
    const pL = lookup.dist(prev), pN = neuralProb(lin, ids, t), pB = neuralProb(bind, ids, t);
    const f = features(prev, pL, pN, pB);
    const { lam } = gate(f);
    loss -= Math.log(Math.max(lam[0] * pL[target] + lam[1] * pN[target] + lam[2] * pB[target], 1e-12));
    for (let k = 0; k < 3; k++) gm[k] += lam[k];
    cnt++;
  }
  return { bits: loss / cnt / Math.LN2, gates: gm.map(x => x / cnt) };
}

function runSetting(name, trainText, testText, Vtarget = 48, seeds = [1, 2, 3]) {
  const { ids, split, V, UNK } = buildIds(trainText, testText, Vtarget);
  console.log(`\n=== ${name} ===`);
  console.log(`train=${split} test=${ids.length - split} vocab=${V}`);
  const lookup = buildLookup(ids, split, V);
  let big = 0, cnt = 0;
  for (let t = split; t < ids.length; t++) { big -= Math.log(Math.max(lookup.dist(ids[t - 1])[ids[t]], 1e-12)); cnt++; }
  console.log(`bigram\t${(big / cnt / Math.LN2).toFixed(4)}`);
  const linVals = [], bindVals = [], constVals = [], confVals = [];
  const constG = [], confG = [];
  for (const seed of seeds) {
    const lin = trainNeural("linear", ids, split, V, seed, 16, 6, 2, 0.05);
    const bind = trainNeural("binding", ids, split, V, seed + 100, 16, 6, 2, 0.05);
    let linB = 0, bindB = 0;
    for (let t = split; t < ids.length; t++) {
      linB -= Math.log(Math.max(neuralProb(lin, ids, t)[ids[t]], 1e-12));
      bindB -= Math.log(Math.max(neuralProb(bind, ids, t)[ids[t]], 1e-12));
    }
    linVals.push(linB / cnt / Math.LN2); bindVals.push(bindB / cnt / Math.LN2);
    const gc = trainGate3("const", lin, bind, lookup, ids, split, V, 6, UNK, 2, 0.05, 1e-4);
    const gf = trainGate3("conf", lin, bind, lookup, ids, split, V, 6, UNK, 2, 0.05, 1e-4);
    constVals.push(gc.bits); confVals.push(gf.bits);
    constG.push(gc.gates); confG.push(gf.gates);
  }
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
  console.log(`linear\t${mean(linVals).toFixed(4)}\t(std ${std(linVals).toFixed(4)})`);
  console.log(`binding\t${mean(bindVals).toFixed(4)}\t(std ${std(bindVals).toFixed(4)})`);
  console.log(`mixture3-const\t${mean(constVals).toFixed(4)}\t(std ${std(constVals).toFixed(4)})`);
  console.log(`mixture3-conf\t${mean(confVals).toFixed(4)}\t(std ${std(confVals).toFixed(4)})`);
  const gm = [0, 0, 0], cm = [0, 0, 0];
  for (const g of constG) for (let k = 0; k < 3; k++) gm[k] += g[k] / constG.length;
  for (const g of confG) for (let k = 0; k < 3; k++) cm[k] += g[k] / confG.length;
  console.log(`gates-const\tlookup=${gm[0].toFixed(3)} linear=${gm[1].toFixed(3)} binding=${gm[2].toFixed(3)}`);
  console.log(`gates-conf\tlookup=${cm[0].toFixed(3)} linear=${cm[1].toFixed(3)} binding=${cm[2].toFixed(3)}`);
}

const all = files.join("");
const N = all.length;
const inTrain = all.slice(0, Math.floor(N * 0.9));
const inTest = all.slice(Math.floor(N * 0.9), N);
runSetting("in-domain full ~80k", inTrain, inTest, 48);

const trainOOD = files.slice(0, 6).join("").slice(0, 140000);
const testOOD = files.slice(6, 9).join("").slice(0, 40000);
runSetting("OOD: train 01-06 / test 07-09", trainOOD, testOOD, 48);
