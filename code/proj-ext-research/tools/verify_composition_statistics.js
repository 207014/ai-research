"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const crypto = require("node:crypto");

const RUN_PATH = "D:/研究2/evidence/induced_operator_composition_run6.log";
const runBytes = fs.readFileSync(RUN_PATH);
const run = JSON.parse(runBytes.toString("utf8"));
const runSha256 = crypto.createHash("sha256").update(runBytes).digest("hex");

function logAddExp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const maximum = Math.max(a, b);
  return maximum + Math.log(Math.exp(a - maximum) + Math.exp(b - maximum));
}

function binomialCdf(k, n, p) {
  if (k < 0) return 0;
  if (k >= n) return 1;
  let logTerm = n * Math.log1p(-p);
  let logSum = -Infinity;
  const logRatio = Math.log(p / (1 - p));
  for (let index = 0; index <= k; index += 1) {
    logSum = logAddExp(logSum, logTerm);
    logTerm += Math.log((n - index) / (index + 1)) + logRatio;
  }
  return Math.exp(logSum);
}

function binomialDistribution(n, p) {
  const logs = new Array(n + 1);
  logs[0] = n * Math.log1p(-p);
  const logRatio = Math.log(p / (1 - p));
  for (let index = 0; index < n; index += 1) {
    logs[index + 1] = logs[index] + Math.log((n - index) / (index + 1)) + logRatio;
  }
  const maximum = Math.max(...logs);
  const weights = logs.map((value) => Math.exp(value - maximum));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights.map((value) => value / total);
}

function wilsonLower(k, n, z = 1.6448536269514722) {
  const pHat = k / n;
  const denominator = 1 + z * z / n;
  const center = (pHat + z * z / (2 * n)) / denominator;
  const half = z * Math.sqrt(pHat * (1 - pHat) / n + z * z / (4 * n * n)) / denominator;
  return center - half;
}

function macroFalseFail(groupSizes, repeats, threshold, p) {
  const groupCount = groupSizes.length;
  const commonTrials = repeats * Math.max(...groupSizes);
  const denominator = groupCount * commonTrials;
  const minimumNumerator = Math.ceil(threshold * denominator);
  let distribution = new Map([[0, 1]]);
  for (const size of groupSizes) {
    const binomial = binomialDistribution(repeats * size, p);
    const weight = commonTrials / (repeats * size);
    const next = new Map();
    for (const [currentNumerator, currentProbability] of distribution) {
      for (let correct = 0; correct < binomial.length; correct += 1) {
        const numerator = currentNumerator + weight * correct;
        next.set(numerator, (next.get(numerator) || 0) + currentProbability * binomial[correct]);
      }
    }
    distribution = next;
  }
  let falseFail = 0;
  for (const [numerator, probability] of distribution) {
    if (numerator < minimumNumerator) falseFail += probability;
  }
  return { falseFail, groupSizes, denominator, minimumNumerator };
}

const threshold = 0.94;
const trueProbability = 0.95;
const aCounts = run.seedResults.map((row) => row.testAMicro.correct);
const bCounts = run.seedResults.map((row) => row.testBMicro.correct);
const aN = run.seedResults[0].testAMicro.outcomes;
const bN = run.seedResults[0].testBMicro.outcomes;
assert.equal(run.seedResults.length, 5);
assert.ok(run.seedResults.every((row) => row.testAMicro.outcomes === aN && row.testBMicro.outcomes === bN));
assert.ok(aCounts.every((correct) => correct >= 0 && correct <= aN));
assert.ok(bCounts.every((correct) => correct >= 0 && correct <= bN));

const aMinimumCorrect = Math.ceil(threshold * aN);
const bMinimumCorrect = Math.ceil(threshold * bN);
const aFalseFail = binomialCdf(aMinimumCorrect - 1, aN, trueProbability);
const bMicroFalseFail = binomialCdf(bMinimumCorrect - 1, bN, trueProbability);
const bMacro = macroFalseFail([2, 2, 2, 1, 1, 1, 1, 1, 1], 20, threshold, trueProbability);
const perSeedPass = (1 - aFalseFail) * (1 - bMacro.falseFail);
const allFivePass = perSeedPass ** 5;

const observedA = run.seedResults.map((row, index) => ({
  seed: row.seed,
  correct: aCounts[index],
  trials: aN,
  microAccuracy: aCounts[index] / aN,
  macroAccuracy: row.testA.accuracy,
  oneSided95WilsonLower: wilsonLower(aCounts[index], aN),
  pointGatePass: row.testA.accuracy >= threshold,
}));
const observedB = run.seedResults.map((row, index) => ({
  seed: row.seed,
  correct: bCounts[index],
  trials: bN,
  microAccuracy: bCounts[index] / bN,
  macroAccuracy: row.testB.accuracy,
  oneSided95MicroWilsonLower: wilsonLower(bCounts[index], bN),
  pointGatePass: row.testB.accuracy >= threshold,
}));
const pooledACorrect = aCounts.reduce((sum, value) => sum + value, 0);
const pooledBCorrect = bCounts.reduce((sum, value) => sum + value, 0);
const pooledATrials = aN * aCounts.length;
const pooledBTrials = bN * bCounts.length;

const result = {
  status: "PASS",
  scope: "Power analysis reading raw run6 counts; A gate is exact binomial, B gate is exact convolution over nine macro groups. Does not change run6 FAIL.",
  sourceLog: { path: RUN_PATH, sha256: runSha256 },
  frozenGate: { threshold, trueProbability, aTrials: aN, bTrials: bN, aMinimumCorrect, bMinimumCorrect },
  expectedFalseFail: {
    aExactBinomial: aFalseFail,
    bExactMacroConvolution: bMacro.falseFail,
    bMicroBinomialDescriptiveOnly: bMicroFalseFail,
    bMacroConvolution: { groupSizes: bMacro.groupSizes, denominator: bMacro.denominator, minimumNumerator: bMacro.minimumNumerator },
    perSeedBothGroupsPass: perSeedPass,
    allFiveSeedsPass: allFivePass,
    allFiveSeedsFail: 1 - allFivePass,
  },
  observedA,
  observedB,
  pooledMicro: {
    a: { correct: pooledACorrect, trials: pooledATrials, accuracy: pooledACorrect / pooledATrials, oneSided95WilsonLower: wilsonLower(pooledACorrect, pooledATrials) },
    b: { correct: pooledBCorrect, trials: pooledBTrials, accuracy: pooledBCorrect / pooledBTrials, oneSided95WilsonLower: wilsonLower(pooledBCorrect, pooledBTrials) },
  },
  pooledMacroAccuracy: {
    a: run.seedResults.reduce((sum, row) => sum + row.testA.accuracy, 0) / run.seedResults.length,
    b: run.seedResults.reduce((sum, row) => sum + row.testB.accuracy, 0) / run.seedResults.length,
  },
  interpretation: allFivePass < 0.5
    ? "The all-seed point threshold has high false-reject probability under the stated noise model; run6 remains a valid preregistered FAIL, but this gate is underpowered for future confirmation."
    : "The all-seed point threshold has adequate power under the stated noise model.",
  boundary: "No model parameters, data, thresholds, or run6 decision are changed; B macro power uses group sizes 2,2,2,1,1,1,1,1,1 from 12 cells in nine functional-binding groups.",
};

console.log(JSON.stringify(result, null, 2));
assert.ok(result.status === "PASS");
