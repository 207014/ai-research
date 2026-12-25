// Non-Python real-corpus two-part MDL growth with held-out model selection.
const { files, buildIds } = require("./verify_real_gate2.js");

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ (t ^ (t >>> 14));
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function logGamma(z) {
  const p = [676.5203681218851, -1259.1392167224028, 771.3234287776531, -176.6150291621406, 12.5073432786869, -0.1385710952657201, 9.9843695780196e-6, 1.5055327353543e-7];
  if (z < 0.5) return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  let x = 0.9999999999998099;
  for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
  const t = z + p.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}
function dirichletMultinomialLog(valCounts, fitCounts, V, alpha) {
  const n = valCounts.reduce((a, b) => a + b, 0);
  let ll = logGamma(alpha * V) - logGamma(alpha * V + n);
  for (let x = 0; x < V; x++) ll += logGamma(alpha + fitCounts[x] + valCounts[x]) - logGamma(alpha + fitCounts[x]);
  return ll;
}
function shuffle(seq, seed) {
  const rng = mulberry32(seed), out = seq.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}
function evaluateFit(fit, val, test, V, alpha = 0.5, forcedExplicitM = null, forcedBayesM = null) {
  const uni = new Float64Array(V);
  const counts = Array.from({ length: V }, () => new Float64Array(V));
  const freq = new Float64Array(V);
  for (const x of fit) uni[x]++;
  for (let t = 1; t < fit.length; t++) { counts[fit[t - 1]][fit[t]]++; freq[fit[t - 1]]++; }
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => freq[b] - freq[a] || a - b);
  const rowCodeBits = Array(V).fill(0);
  for (let prev = 0; prev < V; prev++) {
    let unique = 0;
    for (let x = 0; x < V; x++) if (counts[prev][x] > 0) unique++;
    rowCodeBits[prev] = Math.ceil(Math.log2(V)) + Math.ceil(Math.log2(V + 1));
    for (let x = 0; x < V; x++) if (counts[prev][x] > 0) {
      rowCodeBits[prev] += Math.ceil(Math.log2(V)) + Math.ceil(Math.log2(counts[prev][x] + 1));
    }
  }
  const uniModelBits = V * Math.ceil(Math.log2(fit.length + 1));
  function dataBits(seq, selected) {
    let bits = 0;
    const uniDenom = fit.length + alpha * V;
    for (let t = 1; t < seq.length; t++) {
      const prev = seq[t - 1], x = seq[t];
      if (selected.has(prev) && freq[prev] > 0) bits -= Math.log((counts[prev][x] + alpha) / (freq[prev] + alpha * V)) / Math.LN2;
      else bits -= Math.log((uni[x] + alpha) / uniDenom) / Math.LN2;
    }
    return bits;
  }
  const rows = [];
  let tableBits = 0;
  for (let m = 0; m <= V; m++) {
    if (m > 0) tableBits += rowCodeBits[order[m - 1]];
    const selected = new Set(order.slice(0, m));
    const valBits = dataBits(val, selected);
    rows.push({ m, tableBits, valBits, total: uniModelBits + tableBits + valBits });
  }
  const best = forcedExplicitM === null ? rows.reduce((a, b) => b.total < a.total ? b : a) : rows[forcedExplicitM];
  const valRowCounts = Array.from({ length: V }, () => new Float64Array(V));
  const fallbackValCounts = new Float64Array(V);
  for (let t = 1; t < val.length; t++) { valRowCounts[val[t - 1]][val[t]]++; fallbackValCounts[val[t]]++; }
  let selectedEvidence = 0;
  const bayesRows = [];
  for (let m = 0; m <= V; m++) {
    if (m > 0) {
      const prev = order[m - 1];
      for (let x = 0; x < V; x++) fallbackValCounts[x] -= valRowCounts[prev][x];
      selectedEvidence += dirichletMultinomialLog(valRowCounts[prev], counts[prev], V, alpha);
    }
    const evidenceBits = (dirichletMultinomialLog(fallbackValCounts, uni, V, alpha) + selectedEvidence) / Math.LN2;
    const score = evidenceBits - m * Math.log2(V);
    bayesRows.push({ m, score, evidenceBits });
  }
  const bayesBest = forcedBayesM === null ? bayesRows.reduce((a, b) => b.score > a.score ? b : a) : bayesRows[forcedBayesM];
  const selected = new Set(order.slice(0, best.m));
  const testBits = dataBits(test, selected);
  const bayesSelected = new Set(order.slice(0, bayesBest.m));
  const bayesTestBits = dataBits(test, bayesSelected);
  return { best, bayesBest, uniModelBits, testBits, testPerToken: testBits / test.length, bayesTestPerToken: bayesTestBits / test.length, baselineTest: dataBits(test, new Set()) / test.length };
}

function transitionCounts(seq, V, prev = null) {
  const counts = Array.from({ length: V }, () => new Float64Array(V));
  for (let t = 0; t < seq.length; t++) {
    const p = t === 0 ? prev : seq[t - 1];
    if (p !== null) counts[p][seq[t]]++;
  }
  return counts;
}
function tableCode(counts, V) {
  const bits = Array(V).fill(0);
  for (let prev = 0; prev < V; prev++) {
    let unique = 0;
    for (let x = 0; x < V; x++) if (counts[prev][x] > 0) unique++;
    bits[prev] = Math.ceil(Math.log2(V)) + Math.ceil(Math.log2(V + 1));
    for (let x = 0; x < V; x++) if (counts[prev][x] > 0) bits[prev] += Math.ceil(Math.log2(V)) + Math.ceil(Math.log2(counts[prev][x] + 1));
  }
  return bits;
}
function scoreRollingBlock(block, prev, uni, counts, selected, V, alpha) {
  const valCounts = transitionCounts(block, V, prev);
  const fallbackVal = new Float64Array(V);
  for (const x of block) fallbackVal[x]++;
  const uniTotal = uni.reduce((s, x) => s + x, 0);
  let bits = 0;
  for (let t = 0; t < block.length; t++) {
    const p = t === 0 ? prev : block[t - 1], x = block[t];
    let prob;
    if (selected.has(p)) {
      const rowTotal = counts[p].reduce((s, n) => s + n, 0);
      prob = rowTotal > 0 ? (counts[p][x] + alpha) / (rowTotal + alpha * V) : (uni[x] + alpha) / (uniTotal + alpha * V);
    } else prob = (uni[x] + alpha) / (uniTotal + alpha * V);
    bits -= Math.log(prob) / Math.LN2;
  }
  const fallbackFit = uni.slice();
  for (const p of selected) for (let x = 0; x < V; x++) fallbackFit[x] -= counts[p][x];
  let evidence = dirichletMultinomialLog(fallbackVal, fallbackFit, V, alpha);
  for (const p of selected) evidence += dirichletMultinomialLog(valCounts[p], counts[p], V, alpha);
  return { bits, evidence: evidence / Math.LN2, valCounts };
}
function rollingSelect(fit, V, alpha = 0.5, blocks = 4) {
  const calibrationEnd = Math.floor(fit.length * 0.6);
  const remaining = fit.length - calibrationEnd;
  const blockSize = Math.floor(remaining / blocks);
  if (blockSize < 100) throw new Error("insufficient rolling MDL validation data");
  const calibration = fit.slice(0, calibrationEnd);
  const uni0 = new Float64Array(V), counts0 = Array.from({ length: V }, () => new Float64Array(V));
  for (const x of calibration) uni0[x]++;
  const initialCounts = transitionCounts(calibration, V);
  for (let p = 0; p < V; p++) for (let x = 0; x < V; x++) counts0[p][x] = initialCounts[p][x];
  const freq = counts0.map(row => row.reduce((s, x) => s + x, 0));
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => freq[b] - freq[a] || a - b);
  const rowBits = tableCode(counts0, V), selectionCode = Math.log2(V + 1);
  const validationBlocks = Array.from({ length: blocks }, (_, b) => fit.slice(calibrationEnd + b * blockSize, calibrationEnd + (b + 1) * blockSize));
  const rows = [];
  for (let m = 0; m <= V; m++) {
    const uni = uni0.slice(), counts = counts0.map(row => row.slice());
    const selected = new Set(order.slice(0, m));
    let tableBits = 0;
    for (let j = 0; j < m; j++) tableBits += rowBits[order[j]];
    let valBits = 0, evidenceBits = 0;
    const blockBits = [], blockEvidence = [];
    for (let b = 0; b < blocks; b++) {
      const block = validationBlocks[b];
      const prev = b === 0 ? calibration[calibration.length - 1] : validationBlocks[b - 1][validationBlocks[b - 1].length - 1];
      const score = scoreRollingBlock(block, prev, uni, counts, selected, V, alpha);
      valBits += score.bits; evidenceBits += score.evidence;
      blockBits.push(score.bits); blockEvidence.push(score.evidence);
      for (const x of block) uni[x]++;
      const update = transitionCounts(block, V, prev);
      for (let p = 0; p < V; p++) for (let x = 0; x < V; x++) counts[p][x] += update[p][x];
    }
    rows.push({ m, tableBits, valBits, evidenceBits, blockBits, blockEvidence, explicitTotal: valBits + tableBits + selectionCode, bayesScore: evidenceBits - m * Math.log2(V) - selectionCode });
  }
  const explicit = rows.reduce((a, b) => b.explicitTotal < a.explicitTotal ? b : a);
  const bayes = rows.reduce((a, b) => b.bayesScore > a.bayesScore ? b : a);
  const baseline = rows[0];
  return {
    explicitM: explicit.m, bayesM: bayes.m, selectionCode, blocks,
    explicitWorstRegret: Math.max(...explicit.blockBits.map((x, i) => x - baseline.blockBits[i])),
    bayesWorstRegret: Math.max(...bayes.blockEvidence.map((x, i) => x - baseline.blockEvidence[i])),
    explicit, bayes
  };
}

const all = files.join("");
const fitEnd = Math.floor(all.length * 0.72);
const valEnd = Math.floor(all.length * 0.90);
const fitText = all.slice(0, fitEnd);
const heldoutText = all.slice(fitEnd);
const { ids, split, V } = buildIds(fitText, heldoutText, 48);
const fit = ids.slice(0, split), val = ids.slice(split, valEnd), test = ids.slice(valEnd);
const real = evaluateFit(fit, val, test, V);
const randomized = evaluateFit(shuffle(fit, 20261126), val, test, V);
const realRolling = rollingSelect(fit, V);
const randomizedRolling = rollingSelect(shuffle(fit, 20261126), V);
const realRollingResult = evaluateFit(fit, val, test, V, 0.5, realRolling.explicitM, realRolling.bayesM);
const randomizedRollingResult = evaluateFit(shuffle(fit, 20261126), val, test, V, 0.5, randomizedRolling.explicitM, randomizedRolling.bayesM);
console.log(`=== real-corpus MDL growth: fit=${fit.length}, val=${val.length}, test=${test.length}, V=${V} ===`);
console.log(`real explicit-code: best M=${real.best.m}, table bits=${real.best.tableBits}, val total=${real.best.total.toFixed(1)}, test bits/token=${real.testPerToken.toFixed(4)}, unigram=${real.baselineTest.toFixed(4)}`);
console.log(`real Bayesian-MDL: best M=${real.bayesBest.m}, val evidence=${real.bayesBest.evidenceBits.toFixed(1)} bits, score=${real.bayesBest.score.toFixed(1)}, test bits/token=${real.bayesTestPerToken.toFixed(4)}`);
console.log(`shuffled-fit control: explicit M=${randomized.best.m}, Bayesian M=${randomized.bayesBest.m}, test bits/token=${randomized.bayesTestPerToken.toFixed(4)}, unigram=${randomized.baselineTest.toFixed(4)}`);
console.log(`rolling real: explicit M=${realRolling.explicitM}, table bits=${realRolling.explicit.tableBits}, selection code=${realRolling.selectionCode.toFixed(2)}, worst block regret=${realRolling.explicitWorstRegret.toFixed(2)} bits, test=${realRollingResult.testPerToken.toFixed(4)}; Bayesian M=${realRolling.bayesM}, worst evidence regret=${realRolling.bayesWorstRegret.toFixed(2)} bits, test=${realRollingResult.bayesTestPerToken.toFixed(4)}, unigram=${realRollingResult.baselineTest.toFixed(4)}`);
console.log(`rolling shuffled: explicit M=${randomizedRolling.explicitM}, test=${randomizedRollingResult.testPerToken.toFixed(4)}; Bayesian M=${randomizedRolling.bayesM}, test=${randomizedRollingResult.bayesTestPerToken.toFixed(4)}, unigram=${randomizedRollingResult.baselineTest.toFixed(4)}`);
if (randomized.best.m !== 0) throw new Error("explicit-code shuffled control selected spurious lookup rows");
if (randomized.bayesBest.m !== 0 && randomized.bayesTestPerToken < randomized.baselineTest - 1e-12) throw new Error("Bayesian-MDL shuffled control found a real held-out gain");
if (randomizedRolling.bayesM !== 0 && randomizedRollingResult.bayesTestPerToken < randomizedRollingResult.baselineTest - 1e-12) throw new Error("rolling Bayesian-MDL shuffled control found a real held-out gain");
if (randomizedRolling.explicitM !== 0 && randomizedRollingResult.testPerToken < randomizedRollingResult.baselineTest - 1e-12) throw new Error("rolling explicit-code shuffled control found a real held-out gain");
if (real.bayesBest.m > 0 && real.bayesTestPerToken < real.baselineTest) console.log("POSITIVE: Bayesian-MDL selects real-corpus lookup growth and improves held-out prediction.");
else console.log("NEGATIVE: Bayesian-MDL does not improve real held-out prediction.");
if (randomized.bayesBest.m > 0) console.log(`NEGATIVE control: Bayesian-MDL selects M=${randomized.bayesBest.m} on shuffled fit, but test ${randomized.bayesTestPerToken.toFixed(4)} is not better than unigram ${randomized.baselineTest.toFixed(4)}; single-validation model selection can overfit.`);
console.log("PASS: single-window and rolling selections are both reported with shuffled controls; no held-out gain is forced.");
