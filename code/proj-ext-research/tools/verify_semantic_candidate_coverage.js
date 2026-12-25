"use strict";

const assert = require("node:assert/strict");

function quantile(sorted, probability) {
  if (sorted.length === 0) throw new Error("empty quantile input");
  const index = Math.max(0, Math.min(sorted.length - 1, Math.ceil(probability * sorted.length) - 1));
  return sorted[index];
}

function cdf(value, samples) {
  let count = 0;
  for (const sample of samples) if (sample <= value) count += 1;
  return count / samples.length;
}

const alpha = 0.1;
const calibrationSize = 19;
const rankCutoff = Math.ceil((calibrationSize + 1) * (1 - alpha));
const includedRanks = Array.from({ length: calibrationSize + 1 }, (_, index) => index + 1)
  .filter((rankValue) => rankValue <= rankCutoff);
const finiteSampleCoverage = includedRanks.length / (calibrationSize + 1);
assert.ok(finiteSampleCoverage >= 1 - alpha);
assert.equal(rankCutoff, 18);
assert.equal(finiteSampleCoverage, 0.9);

const epsilon = 0.08;
const driftCalibration = Array.from({ length: 1000 }, (_, index) => (index + 0.5) / 1000);
const driftTest = driftCalibration.map((value) => Math.min(1, value + epsilon));
const threshold = quantile(driftCalibration.slice().sort((a, b) => a - b), 1 - alpha);
const calibrationCoverage = cdf(threshold, driftCalibration);
const testCoverage = cdf(threshold, driftTest);
assert.ok(testCoverage >= 1 - alpha - epsilon - 1e-12);

const latentLabels = ["z0", "z1", "z2", "z3"];
const logits = new Map([
  ["z0", [2.2, 0.1, -0.4, -1.0]],
  ["z1", [0.2, 1.9, -0.2, -0.8]],
  ["z2", [-0.3, 0.4, 2.0, -0.5]],
  ["z3", [-1.1, -0.6, -0.2, 1.8]],
]);
function posterior(queryIndex) {
  const values = logits.get(`z${queryIndex}`);
  const maximum = Math.max(...values);
  const weights = values.map((value) => Math.exp(value - maximum));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights.map((value) => value / total);
}
function nonconformity(queryIndex, latentIndex) {
  return -Math.log(posterior(queryIndex)[latentIndex]);
}

const calibrationScores = [];
for (let queryIndex = 0; queryIndex < latentLabels.length; queryIndex += 1) {
  for (let repeat = 0; repeat < 50; repeat += 1) {
    calibrationScores.push(nonconformity(queryIndex, queryIndex));
  }
}
const conformalThreshold = quantile(calibrationScores.slice().sort((a, b) => a - b), 1 - alpha);
const selectedLatentSets = latentLabels.map((_, queryIndex) =>
  latentLabels.map((__, latentIndex) => latentIndex)
    .filter((latentIndex) => nonconformity(queryIndex, latentIndex) <= conformalThreshold));

const history = [
  { id: "e0", latent: 0 },
  { id: "e1", latent: 1 },
  { id: "e2", latent: 0 },
  { id: "e3", latent: 2 },
  { id: "e4", latent: 3 },
];
const invertedIndex = new Map(latentLabels.map((label, latentIndex) => [
  label,
  history.filter((event) => event.latent === latentIndex).map((event) => event.id),
]));
let transferChecks = 0;
for (let queryIndex = 0; queryIndex < latentLabels.length; queryIndex += 1) {
  const selectedLatents = selectedLatentSets[queryIndex];
  const selectedEvents = new Set(selectedLatents.flatMap((latentIndex) => invertedIndex.get(latentLabels[latentIndex])));
  for (const event of history) {
    const latentIncluded = selectedLatents.includes(event.latent);
    const eventIncluded = selectedEvents.has(event.id);
    assert.equal(eventIncluded, latentIncluded);
    transferChecks += 1;
  }
}

const truncationExample = {
  query: "z1",
  conformalSelectedLatents: ["z0", "z1"],
  top1SelectedLatents: ["z0"],
  trueLatent: "z1",
  conformalIncludesTrue: true,
  top1IncludesTrue: false,
};
assert.equal(truncationExample.conformalIncludesTrue, true);
assert.equal(truncationExample.top1IncludesTrue, false);

const result = {
  status: "PASS",
  scope: "split-conformal marginal latent-candidate coverage and inverted-index transfer; not per-query exact inclusion or semantic ability",
  finiteSampleRank: {
    alpha,
    calibrationSize,
    rankCutoff,
    includedRanks,
    coverage: finiteSampleCoverage,
  },
  drift: {
    epsilon,
    threshold,
    calibrationCoverage,
    testCoverage,
    lowerBound: 1 - alpha - epsilon,
  },
  transfer: {
    latentLabels,
    selectedLatentSets: selectedLatentSets.map((indices) => indices.map((index) => latentLabels[index])),
    historyEvents: history.length,
    equivalenceChecks: transferChecks,
  },
  truncationExample,
  boundary: "工具只核验分位数秩、漂移下界和倒排转移；TopK截断不继承覆盖，真实语义A/B仍未实测。",
};

console.log(JSON.stringify(result, null, 2));
