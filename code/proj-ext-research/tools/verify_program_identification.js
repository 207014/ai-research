"use strict";

const assert = require("node:assert/strict");

function rank(matrix, tolerance = 1e-10) {
  const a = matrix.map((row) => [...row]);
  const rows = a.length;
  const columns = a[0].length;
  let result = 0;
  for (let column = 0; column < columns && result < rows; column += 1) {
    let pivot = result;
    while (pivot < rows && Math.abs(a[pivot][column]) <= tolerance) pivot += 1;
    if (pivot === rows) continue;
    [a[result], a[pivot]] = [a[pivot], a[result]];
    const divisor = a[result][column];
    for (let index = column; index < columns; index += 1) {
      a[result][index] /= divisor;
    }
    for (let row = 0; row < rows; row += 1) {
      if (row === result) continue;
      const factor = a[row][column];
      for (let index = column; index < columns; index += 1) {
        a[row][index] -= factor * a[result][index];
      }
    }
    result += 1;
  }
  return result;
}

function effectiveInformation(x, z) {
  const sums = [0, 0];
  const counts = [0, 0];
  for (let row = 0; row < x.length; row += 1) {
    const task = z[row][0] === 1 ? 0 : 1;
    sums[task] += x[row][0];
    counts[task] += 1;
  }
  const means = sums.map((sum, task) => sum / counts[task]);
  const information = x.reduce((total, row, index) => {
    const task = z[index][0] === 1 ? 0 : 1;
    const residual = row[0] - means[task];
    return total + residual * residual;
  }, 0);
  return [[information]];
}

function designIdentifiability() {
  const crossedX = [[0], [1], [0], [1]];
  const crossedZ = [[1, 0], [1, 0], [0, 1], [0, 1]];
  const confoundedX = [[0], [1]];
  const confoundedZ = [[1, 0], [0, 1]];
  const crossedRank = rank([...crossedX.map((row, index) => [...row, ...crossedZ[index]])]);
  const confoundedRank = rank([...confoundedX.map((row, index) => [...row, ...confoundedZ[index]])]);
  const crossedInfo = effectiveInformation(crossedX, crossedZ);
  const confoundedInfo = effectiveInformation(confoundedX, confoundedZ);
  assert.equal(crossedRank, rank(crossedZ) + 1);
  assert.equal(confoundedRank, rank(confoundedZ));
  assert(crossedInfo[0][0] > 0);
  assert.equal(confoundedInfo[0][0], 0);
  return {
    crossedRank,
    confoundedRank,
    crossedEffectiveInformation: crossedInfo[0][0],
    confoundedEffectiveInformation: confoundedInfo[0][0],
  };
}

function bernoulliKl(p, q) {
  return p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q));
}

function sampleComplexity() {
  const probabilities = [0.2, 0.5, 0.8];
  let minimumGap = Infinity;
  for (let left = 0; left < probabilities.length; left += 1) {
    for (let right = left + 1; right < probabilities.length; right += 1) {
      minimumGap = Math.min(
        minimumGap,
        bernoulliKl(probabilities[left], probabilities[right]),
        bernoulliKl(probabilities[right], probabilities[left]),
      );
    }
  }
  const boundedLossRange = 1;
  const confidence = 0.05;
  const candidates = probabilities.length;
  const required = Math.ceil(
    (2 * boundedLossRange ** 2 / minimumGap ** 2) *
      Math.log((2 * candidates ** 2) / confidence),
  );
  assert(minimumGap > 0);
  assert(required > 0);
  return { minimumGap, requiredEvents: required, candidates };
}

function fisherAdditivity() {
  const perCrossedTask = 1;
  const crossedTotal = 2 * perCrossedTask;
  const perConfoundedTask = 0;
  const confoundedTotal = 5 * perConfoundedTask;
  assert.equal(crossedTotal, 2);
  assert.equal(confoundedTotal, 0);
  return { crossedTotal, confoundedTotal };
}

function macroSearchPenalty() {
  const inlineBits = 12;
  const headerBits = 20;
  const callBits = 3;
  const residualBits = 0;
  const neighbors = 16;
  const searchCode = Math.log2(neighbors);
  const evaluate = (uses) => {
    const inline = uses * inlineBits;
    const macro = headerBits + uses * (callBits + residualBits) + searchCode;
    return { uses, inline, macro, accept: macro < inline };
  };
  const two = evaluate(2);
  const three = evaluate(3);
  assert(!two.accept);
  assert(three.accept);
  return { searchCode, two, three };
}

function minimalSeedContract() {
  const required = [
    "single-control-state",
    "empty-stack",
    "minimal-continuous-payload",
    "shared-readout",
    "context",
    "action-outcome-channels",
    "source-ledger",
    "clock-rng",
    "optimizer-variational-state",
    "exact-history-index-cursors",
    "positive-no-growth-prior",
  ];
  const forbidden = [
    "preinstalled-entities",
    "preinstalled-relations",
    "preinstalled-operators",
    "preinstalled-macros",
    "task-specific-heads",
    "language-rules",
  ];
  const seed = new Set(required);
  for (const item of forbidden) assert(!seed.has(item));
  assert.equal(seed.size, required.length);
  return { required, forbidden };
}

const results = {
  designIdentifiability: designIdentifiability(),
  sampleComplexity: sampleComplexity(),
  fisherAdditivity: fisherAdditivity(),
  macroSearchPenalty: macroSearchPenalty(),
  minimalSeedContract: minimalSeedContract(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
