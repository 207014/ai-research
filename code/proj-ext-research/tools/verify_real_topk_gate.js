// Non-Python real-corpus audit of pre-observation top-k expert routing.
const { files, buildIds, trainLinear, neuralProb, buildLookup, entropy, maxp } = require("./verify_real_gate2.js");

function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function mean(a) { return a.reduce((s, x) => s + x, 0) / a.length; }
function std(a) { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); }
const all = files.join("");
const K = 6, d = 16, neuralOps = d * 48 + 48, lookupOps = 1, routerOps = K + 7;

function runProtocol(fitRatio, valRatio, epochs) {
  const fitEnd = Math.floor(all.length * fitRatio);
  const valEnd = Math.floor(all.length * (fitRatio + valRatio));
  const { ids, split, V, UNK } = buildIds(all.slice(0, fitEnd), all.slice(fitEnd), 48);
  const lookup = buildLookup(ids, split, V);
  const lookupEntropy = new Float64Array(V), lookupMax = new Float64Array(V);
  for (let prev = 0; prev < V; prev++) {
    const p = lookup.dist(prev);
    lookupEntropy[prev] = entropy(p);
    lookupMax[prev] = maxp(p);
  }
  function cheapFeatures(t) {
    const prev = ids[t - 1], seen = new Set();
    for (let j = t - K; j < t; j++) seen.add(ids[j]);
    return [1, Math.log1p(lookup.row[prev]), lookupEntropy[prev], lookupMax[prev], prev === UNK ? 1 : 0, seen.size / K, ids[t - 1] === ids[t - 2] ? 1 : 0];
  }
  function trainRouter(model) {
    const raw = [], labels = [];
    for (let t = K; t < split; t++) {
      const pN = neuralProb(model, ids, t), target = ids[t];
      const ln = -Math.log(Math.max(pN[target], 1e-12));
      const ll = -Math.log(Math.max(lookup.prob(ids[t - 1], target), 1e-12));
      raw.push(cheapFeatures(t));
      labels.push(ll < ln ? 1 : 0);
    }
    const fcount = raw[0].length;
    const mu = Array(fcount).fill(0), sd = Array(fcount).fill(1);
    for (let j = 1; j < fcount; j++) {
      mu[j] = mean(raw.map(f => f[j]));
      sd[j] = Math.sqrt(Math.max(mean(raw.map(f => (f[j] - mu[j]) ** 2)), 1e-8));
    }
    const x = raw.map(f => f.map((v, j) => j === 0 ? 1 : (v - mu[j]) / sd[j]));
    const w = Array(fcount).fill(0), m = Array(fcount).fill(0), v = Array(fcount).fill(0);
    for (let step = 1; step <= 3; step++) for (let i = 0; i < x.length; i++) {
      const f = x[i];
      let z = 0; for (let j = 0; j < fcount; j++) z += w[j] * f[j];
      const err = sigmoid(z) - labels[i];
      for (let j = 0; j < fcount; j++) {
        const g = err * f[j];
        m[j] = 0.9 * m[j] + 0.1 * g;
        v[j] = 0.999 * v[j] + 0.001 * g * g;
        w[j] -= 0.01 * (m[j] / (1 - 0.9 ** step)) / (Math.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8);
      }
    }
    return f => {
      let z = 0;
      for (let j = 0; j < fcount; j++) z += w[j] * (j === 0 ? 1 : (f[j] - mu[j]) / sd[j]);
      return sigmoid(z);
    };
  }
  const results = [];
  for (const seed of [1, 2, 3]) {
    const model = trainLinear(ids, split, V, seed, d, K, epochs, 0.05);
    const route = trainRouter(model);
    const valSamples = [];
    for (let t = split; t < valEnd; t++) valSamples.push({ pl: lookup.prob(ids[t - 1], ids[t]), pn: neuralProb(model, ids, t)[ids[t]], lambda: route(cheapFeatures(t)) });
    const blocks = 4, blockSize = Math.floor(valSamples.length / blocks);
    const neuralBlockBits = Array.from({ length: blocks }, (_, b) => {
      const part = valSamples.slice(b * blockSize, (b + 1) * blockSize);
      return -part.reduce((s, x) => s + Math.log(Math.max(x.pn, 1e-12)), 0) / part.length / Math.LN2;
    });
    let selectedThreshold = null, bestOps = neuralOps;
    for (const threshold of [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]) {
      let feasible = true, totalOps = 0;
      for (let b = 0; b < blocks; b++) {
        const part = valSamples.slice(b * blockSize, (b + 1) * blockSize);
        let loss = 0, ops = 0;
        for (const s of part) {
          const useLookup = s.lambda >= threshold;
          loss -= Math.log(Math.max(useLookup ? s.pl : s.pn, 1e-12));
          ops += routerOps + (useLookup ? lookupOps : neuralOps);
        }
        totalOps += ops;
        if (loss / part.length / Math.LN2 > neuralBlockBits[b] + 1e-12) feasible = false;
      }
      const avgOps = totalOps / valSamples.length;
      if (feasible && avgOps < bestOps) { bestOps = avgOps; selectedThreshold = threshold; }
    }
    const bypass = selectedThreshold === null;
    let lossNeural = 0, lossSelected = 0, lossTop2 = 0, opsSelected = 0, opsTop2 = 0, lookupRoutes = 0;
    for (let t = valEnd; t < ids.length; t++) {
      const target = ids[t], prev = ids[t - 1];
      const pl = lookup.prob(prev, target), pn = neuralProb(model, ids, t)[target], lambda = route(cheapFeatures(t));
      const useLookup = !bypass && lambda >= selectedThreshold;
      if (useLookup) lookupRoutes++;
      lossNeural -= Math.log(Math.max(pn, 1e-12));
      lossSelected -= Math.log(Math.max(useLookup ? pl : pn, 1e-12));
      lossTop2 -= Math.log(Math.max(lambda * pl + (1 - lambda) * pn, 1e-12));
      opsSelected += bypass ? neuralOps : routerOps + (useLookup ? lookupOps : neuralOps);
      opsTop2 += routerOps + lookupOps + neuralOps;
    }
    const n = ids.length - valEnd;
    results.push({ neural: lossNeural / n / Math.LN2, selected: lossSelected / n / Math.LN2, top2: lossTop2 / n / Math.LN2, selectedOps: opsSelected / n / neuralOps, top2Ops: opsTop2 / n / neuralOps, lookupRoute: lookupRoutes / n, bypass, selectedThreshold });
  }
  return { fitRatio, valRatio, epochs, split, val: valEnd - split, test: ids.length - valEnd, results };
}
const summaries = [];
for (const [fitRatio, valRatio] of [[0.8, 0.1], [0.72, 0.18]]) for (const epochs of [1, 2, 4, 8, 16]) summaries.push(runProtocol(fitRatio, valRatio, epochs));
console.log("=== real pre-observation routing: block-Pareto selection with bypass ===");
for (const s of summaries) {
  const r = s.results;
  console.log(`fit/val=${s.fitRatio}/${s.valRatio} epochs=${s.epochs}: neural=${mean(r.map(x => x.neural)).toFixed(4)}, selected=${mean(r.map(x => x.selected)).toFixed(4)}±${std(r.map(x => x.selected)).toFixed(4)}, ops=${mean(r.map(x => x.selectedOps)).toFixed(4)}, bypass=${r.filter(x => x.bypass).length}/3, labels=${r.map(x => x.bypass ? "bypass" : x.selectedThreshold).join("/")}, test NLL regret=${mean(r.map(x => x.selected - x.neural)).toFixed(4)}, top2=${mean(r.map(x => x.top2)).toFixed(4)}/${mean(r.map(x => x.top2Ops)).toFixed(4)}`);
}
if (!summaries.every(s => s.results.every(r => [r.neural, r.selected, r.top2, r.selectedOps, r.top2Ops].every(Number.isFinite)))) throw new Error("non-finite routing result");
const stable = summaries.every(s => mean(s.results.map(r => r.selectedOps)) <= 1 + 1e-12);
console.log(stable ? "PASS: bypass completes the decision set, so validation-selected routing never costs more than the neural baseline on average across budgets." : "NEGATIVE: validation-selected routing exceeds neural operation cost on at least one budget.");
console.log("NLL and operation counts are reported separately; a zero-saving budget uses bypass rather than paying router overhead.");
