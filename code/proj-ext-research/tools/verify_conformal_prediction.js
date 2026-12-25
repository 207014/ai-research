// Non-Python split-conformal audit for categorical next-token prediction.
const { files, buildIds, trainLinear, neuralProb } = require("./verify_real_gate2.js");

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function shuffledIndices(n, seed) {
  const rng = mulberry32(seed), out = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}
function quantile(values, alpha) {
  const sorted = values.slice().sort((a, b) => a - b);
  const rank = Math.ceil((sorted.length + 1) * (1 - alpha));
  return rank > sorted.length ? Infinity : sorted[rank - 1];
}
function empiricalCdfSupDifference(a, b) {
  const left = a.slice().sort((x, y) => x - y), right = b.slice().sort((x, y) => x - y);
  let i = 0, j = 0, maximum = 0;
  while (i < left.length || j < right.length) {
    const next = j >= right.length || (i < left.length && left[i] <= right[j]) ? left[i++] : right[j++];
    while (i < left.length && left[i] <= next) i++;
    while (j < right.length && right[j] <= next) j++;
    maximum = Math.max(maximum, Math.abs(i / left.length - j / right.length));
  }
  return maximum;
}
function boundedShiftAudit() {
  const populationRows = [], simulatedRows = [], deltas = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8];
  for (const alpha of [0.05, 0.1]) for (const delta of deltas) {
    const q = 1 - alpha, coverage = q <= delta ? 0 : q - delta, lower = Math.max(0, 1 - alpha - delta);
    if (coverage + 1e-12 < lower) throw new Error("controlled uniform-shift coverage violated the bounded-CDF bound");
    populationRows.push({ alpha, delta, coverage, lower });
  }
  const rng = mulberry32(20261126), calibrationSize = 500, testSize = 2000, rounds = 100;
  for (const alpha of [0.05, 0.1]) for (const delta of deltas) {
    let coverageSum = 0, minimum = 1;
    for (let round = 0; round < rounds; round++) {
      const calibration = Array.from({ length: calibrationSize }, () => rng()), test = Array.from({ length: testSize }, () => delta + rng());
      const q = quantile(calibration, alpha);
      const coverage = test.filter(score => score <= q).length / testSize;
      coverageSum += coverage; minimum = Math.min(minimum, coverage);
    }
    const row = { alpha, delta, coverage: coverageSum / rounds, minimum, lower: Math.max(0, 1 - alpha - delta) };
    if (row.coverage < row.lower - 0.02) throw new Error(`finite bounded-shift simulation below tolerance: alpha=${alpha}, delta=${delta}`);
    simulatedRows.push(row);
  }
  console.log("=== bounded-CDF conformal shift: population Uniform[0,1] -> Uniform[delta,1+delta] ===");
  for (const alpha of [0.05, 0.1]) console.log(`alpha=${alpha}: ` + populationRows.filter(row => row.alpha === alpha).map(row => `delta=${row.delta.toFixed(2)} coverage=${row.coverage.toFixed(4)} lower=${row.lower.toFixed(4)}`).join("; "));
  console.log(`finite simulation: calibration=${calibrationSize}, test=${testSize}, rounds=${rounds}; worst mean-minus-lower=${Math.max(...simulatedRows.map(row => row.lower - row.coverage)).toFixed(4)} (Monte Carlo tolerance .02)`);
  return { populationRows, simulatedRows };
}
function temperatureProb(p, temperature) {
  const scaled = p.map(x => Math.log(Math.max(x, 1e-300)) / temperature);
  const max = Math.max(...scaled), normalizer = scaled.reduce((s, x) => s + Math.exp(x - max), 0);
  return scaled.map(x => Math.exp(x - max) / normalizer);
}
function fitTemperature(items) {
  const logs = items.map(item => item.p.map(x => Math.log(Math.max(x, 1e-300))));
  const objective = logTemperature => {
    const temperature = Math.exp(logTemperature);
    let loss = 0;
    for (let i = 0; i < items.length; i++) {
      const target = items[i].target, row = logs[i];
      let max = -Infinity;
      for (let v = 0; v < row.length; v++) max = Math.max(max, row[v] / temperature);
      let sum = 0;
      for (let v = 0; v < row.length; v++) sum += Math.exp(row[v] / temperature - max);
      loss -= row[target] / temperature - max - Math.log(sum);
    }
    return loss / items.length;
  };
  let bestLog = 0, bestLoss = objective(0);
  for (let i = -12; i <= 12; i++) {
    const logTemperature = i / 6, loss = objective(logTemperature);
    if (loss < bestLoss) { bestLoss = loss; bestLog = logTemperature; }
  }
  let left = bestLog - 1 / 6, right = bestLog + 1 / 6;
  const phi = (Math.sqrt(5) - 1) / 2;
  let x1 = right - phi * (right - left), x2 = left + phi * (right - left), f1 = objective(x1), f2 = objective(x2);
  for (let iteration = 0; iteration < 24; iteration++) {
    if (f1 < f2) { right = x2; x2 = x1; f2 = f1; x1 = right - phi * (right - left); f1 = objective(x1); }
    else { left = x1; x1 = x2; f1 = f2; x2 = left + phi * (right - left); f2 = objective(x2); }
  }
  return Math.exp((left + right) / 2);
}
function predictionMetrics(items, temperature = 1) {
  const bins = Array.from({ length: 15 }, () => ({ count: 0, confidence: 0, correct: 0 }));
  let logloss = 0, brier = 0;
  for (const item of items) {
    const p = temperature === 1 ? item.p : temperatureProb(item.p, temperature);
    let best = 0;
    for (let v = 1; v < p.length; v++) if (p[v] > p[best]) best = v;
    const confidence = p[best], correct = best === item.target ? 1 : 0, bin = Math.min(14, Math.floor(confidence * 15));
    bins[bin].count++; bins[bin].confidence += confidence; bins[bin].correct += correct;
    logloss -= Math.log(Math.max(p[item.target], 1e-300));
    for (let v = 0; v < p.length; v++) brier += (p[v] - (v === item.target ? 1 : 0)) ** 2;
  }
  const ece = bins.reduce((s, bin) => s + (bin.count === 0 ? 0 : bin.count / items.length * Math.abs(bin.confidence / bin.count - bin.correct / bin.count)), 0);
  return { logloss: logloss / items.length, brier: brier / items.length, ece };
}
function buildScores(trainFiles, evaluationFiles) {
  const trainText = trainFiles.map(i => files[i]).join("");
  const evaluationText = evaluationFiles.map(i => files[i]).join("");
  const { ids, split, V } = buildIds(trainText, evaluationText, 48);
  const model = trainLinear(ids, split, V, 1, 16, 6, 2, 0.05);
  const scores = [], probabilities = [], targets = [];
  for (let t = split; t < ids.length; t++) {
    const p = neuralProb(model, ids, t);
    probabilities.push(p);
    targets.push(ids[t]);
    scores.push(-Math.log(Math.max(p[ids[t]], 1e-12)));
  }
  return { scores, probabilities, targets, V, trainTokens: split, evaluationTokens: scores.length };
}
function auditSetting(name, trainFiles, evaluationFiles, alphas = [0.05, 0.1], seeds = 20) {
  const data = buildScores(trainFiles, evaluationFiles), n = data.scores.length, calibrationSize = Math.floor(n / 2);
  const rows = [];
  for (const alpha of alphas) {
    let coverageSum = 0, minCoverage = 1, maxCoverage = 0, sizeSum = 0, top1Sum = 0;
    for (let seed = 1; seed <= seeds; seed++) {
      const order = shuffledIndices(n, 20261126 + seed), calibration = order.slice(0, calibrationSize), test = order.slice(calibrationSize);
      const q = quantile(calibration.map(i => data.scores[i]), alpha), threshold = Math.exp(-q);
      let covered = 0, setSize = 0, top1 = 0;
      for (const i of test) {
        covered += data.scores[i] <= q;
        let best = 0;
        for (let v = 1; v < data.V; v++) if (data.probabilities[i][v] > data.probabilities[i][best]) best = v;
        top1 += best === data.targets[i];
        let count = 0;
        for (const p of data.probabilities[i]) if (p >= threshold) count++;
        setSize += count;
      }
      const coverage = covered / test.length, meanSize = setSize / test.length;
      coverageSum += coverage;
      minCoverage = Math.min(minCoverage, coverage);
      maxCoverage = Math.max(maxCoverage, coverage);
      sizeSum += meanSize;
      top1Sum += top1 / test.length;
    }
    rows.push({ alpha, coverage: coverageSum / seeds, minCoverage, maxCoverage, meanSize: sizeSum / seeds, top1: top1Sum / seeds });
  }
  console.log(`=== conformal ${name}: train=${data.trainTokens}, evaluation-pool=${n}, calibration/test=${calibrationSize}/${n - calibrationSize}, V=${data.V} ===`);
  for (const row of rows) console.log(`alpha=${row.alpha}: coverage mean/min/max=${row.coverage.toFixed(4)}/${row.minCoverage.toFixed(4)}/${row.maxCoverage.toFixed(4)}; nominal=${(1 - row.alpha).toFixed(2)}, mean-gap=${(row.coverage - (1 - row.alpha)).toFixed(4)}; mean prediction-set size=${row.meanSize.toFixed(2)}/${data.V}; top1=${row.top1.toFixed(4)}`);
  return { name, ...data, rows };
}

function auditTemperatureSetting(name, trainFiles, evaluationFiles, seeds = 10) {
  const data = buildScores(trainFiles, evaluationFiles), items = data.probabilities.map((p, i) => ({ p, target: data.targets[i] }));
  const calibrationSize = Math.floor(items.length / 2);
  const sums = { raw: { logloss: 0, brier: 0, ece: 0 }, scaled: { logloss: 0, brier: 0, ece: 0 } };
  let temperatureSum = 0;
  for (let seed = 1; seed <= seeds; seed++) {
    const order = shuffledIndices(items.length, 20261126 + seed), calibration = order.slice(0, calibrationSize).map(i => items[i]), test = order.slice(calibrationSize).map(i => items[i]);
    const temperature = fitTemperature(calibration);
    temperatureSum += temperature;
    const raw = predictionMetrics(test), scaled = predictionMetrics(test, temperature);
    for (const metric of ["logloss", "brier", "ece"]) { sums.raw[metric] += raw[metric]; sums.scaled[metric] += scaled[metric]; }
  }
  const average = group => Object.fromEntries(Object.entries(group).map(([key, value]) => [key, value / seeds]));
  const result = { name, temperature: temperatureSum / seeds, raw: average(sums.raw), scaled: average(sums.scaled) };
  console.log(`=== temperature calibration ${name}: mean T=${result.temperature.toFixed(4)} ===`);
  console.log(`raw ECE/Brier/logloss=${result.raw.ece.toFixed(5)}/${result.raw.brier.toFixed(5)}/${result.raw.logloss.toFixed(5)}; scaled=${result.scaled.ece.toFixed(5)}/${result.scaled.brier.toFixed(5)}/${result.scaled.logloss.toFixed(5)}`);
  return result;
}

function buildShiftScores(trainFiles, calibrationFiles, testFiles) {
  const trainText = trainFiles.map(i => files[i]).join("");
  const calibrationText = calibrationFiles.map(i => files[i]).join("");
  const testText = testFiles.map(i => files[i]).join("");
  const { ids, split, V } = buildIds(trainText, calibrationText + testText, 48);
  const model = trainLinear(ids, split, V, 1, 16, 6, 2, 0.05);
  const calibration = [], test = [];
  for (let t = split; t < ids.length; t++) {
    const p = neuralProb(model, ids, t), score = -Math.log(Math.max(p[ids[t]], 1e-12));
    (t < split + calibrationText.length ? calibration : test).push({ score, p, target: ids[t] });
  }
  return { calibration, test, V };
}
function auditShift() {
  const data = buildShiftScores([0, 1, 2, 3, 4], [5], [6, 7, 8]);
  const calibrationScores = data.calibration.map(x => x.score), testScores = data.test.map(x => x.score), cdfSup = empiricalCdfSupDifference(calibrationScores, testScores);
  const rows = [];
  for (const alpha of [0.05, 0.1]) {
    const q = quantile(calibrationScores, alpha), threshold = Math.exp(-q);
    let covered = 0, setSize = 0;
    for (const item of data.test) {
      covered += item.score <= q;
      for (const p of item.p) if (p >= threshold) setSize++;
    }
    const coverage = covered / data.test.length, calibrationCdf = calibrationScores.filter(score => score <= q).length / calibrationScores.length;
    const minCdfShift = Math.max(0, calibrationCdf - coverage), guaranteeAtMinShift = Math.max(0, 1 - alpha - minCdfShift);
    rows.push({ alpha, coverage, meanSize: setSize / data.test.length, calibrationCdf, minCdfShift, guaranteeAtMinShift, cdfSup });
  }
  console.log(`=== conformal non-exchangeable shift: domain-calibration=${data.calibration.length}, OOD-test=${data.test.length}, V=${data.V}, empirical-CDF-sup-difference=${cdfSup.toFixed(4)} ===`);
  for (const row of rows) console.log(`alpha=${row.alpha}: OOD coverage=${row.coverage.toFixed(4)} vs nominal=${(1 - row.alpha).toFixed(2)}, gap=${(row.coverage - (1 - row.alpha)).toFixed(4)}; calibration-CDF-at-q=${row.calibrationCdf.toFixed(4)}, minimum-CDF-shift-to-explain-gap=${row.minCdfShift.toFixed(4)}, bounded-guarantee-at-that-shift=${row.guaranteeAtMinShift.toFixed(4)}; mean prediction-set size=${row.meanSize.toFixed(2)}/${data.V}`);
  return rows;
}

function auditTemperatureShift() {
  const data = buildShiftScores([0, 1, 2, 3, 4], [5], [6, 7, 8]);
  const temperature = fitTemperature(data.calibration), raw = predictionMetrics(data.test), scaled = predictionMetrics(data.test, temperature);
  console.log(`=== temperature calibration non-exchangeable shift: T=${temperature.toFixed(4)} ===`);
  console.log(`domain-calibration -> OOD-test raw ECE/Brier/logloss=${raw.ece.toFixed(5)}/${raw.brier.toFixed(5)}/${raw.logloss.toFixed(5)}; scaled=${scaled.ece.toFixed(5)}/${scaled.brier.toFixed(5)}/${scaled.logloss.toFixed(5)}`);
  return { temperature, raw, scaled };
}

const domain = auditSetting("domain", [0, 1, 2, 3, 4], [5]);
const ood = auditSetting("OOD-within-pool", [0, 1, 2, 3, 4, 5], [6, 7, 8]);
const shift = auditShift();
const boundedShift = boundedShiftAudit();
const temperatureDomain = auditTemperatureSetting("domain", [0, 1, 2, 3, 4], [5], 5);
const temperatureOod = auditTemperatureSetting("OOD-within-pool", [0, 1, 2, 3, 4, 5], [6, 7, 8], 5);
const temperatureShift = auditTemperatureShift();
for (const result of [temperatureDomain, temperatureOod, temperatureShift]) {
  const metrics = [result.raw, result.scaled].flatMap(group => [group.ece, group.brier, group.logloss]);
  if (!metrics.every(Number.isFinite) || !Number.isFinite(result.temperature)) throw new Error(`non-finite temperature calibration result: ${result.name || "shift"}`);
}
console.log(`temperature summary: domain ECE ${temperatureDomain.raw.ece.toFixed(5)}->${temperatureDomain.scaled.ece.toFixed(5)}; OOD-pool ECE ${temperatureOod.raw.ece.toFixed(5)}->${temperatureOod.scaled.ece.toFixed(5)}; non-exchangeable shift ECE ${temperatureShift.raw.ece.toFixed(5)}->${temperatureShift.scaled.ece.toFixed(5)}`);
if (!shift.every(row => [row.coverage, row.meanSize].every(Number.isFinite))) throw new Error("non-finite conformal shift result");
for (const setting of [domain, ood]) {
  if (!setting.rows.every(row => [row.coverage, row.minCoverage, row.maxCoverage, row.meanSize, row.top1].every(Number.isFinite))) throw new Error(`non-finite conformal result: ${setting.name}`);
  if (!setting.rows.every(row => row.coverage >= 1 - row.alpha - 0.03)) throw new Error(`conformal mean coverage below nominal tolerance: ${setting.name}`);
}
console.log("PASS: split-conformal thresholds give finite-sample marginal coverage under exchangeable scores, and the bounded-CDF shift audit verifies coverage >= max(0, 1-alpha-epsilon) under an explicit score-CDF drift assumption.");
console.log("Boundary: arbitrary non-exchangeable drift still has no guarantee; the real domain-to-OOD gap quantifies the minimum empirical CDF shift needed to explain it. Prediction sets trade coverage for size, and temperature scaling remains empirical rather than distribution-free.");
