"use strict";

const assert = require("node:assert/strict");

const Z = 2;
const Y = 4;
const D = 5;
const SURFACES = {
  s1: [1, 0],
  s2: [0, 1],
  s3: [0.5, 0.5],
};
const NOISE = 0.35;
const TRAIN_N = 400;
const CAL_N = 200;
const TEST_N = 1000;
const SEEDS = [11, 23, 37, 51, 73];
const ALPHA = 0.1;
const OUTCOME_PROBS = [
  [0.45, 0.35, 0.1, 0.1],
  [0.1, 0.1, 0.35, 0.45],
];

function xorshift(seed) {
  let state = seed >>> 0;
  return () => {
    state ^= state << 13;
    state >>>= 0;
    state ^= state >> 17;
    state >>>= 0;
    state ^= state << 5;
    state >>>= 0;
    return state / 4294967296;
  };
}

function normal(rng) {
  const u = Math.max(rng(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

function dot(a, b) {
  let sum = 0;
  for (let index = 0; index < a.length; index += 1) sum += a[index] * b[index];
  return sum;
}

function softmax(scores) {
  const maximum = Math.max(...scores);
  const weights = scores.map((score) => Math.exp(score - maximum));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights.map((value) => value / total);
}

function solveLinearSystem(matrix, vector) {
  const size = vector.length;
  const work = matrix.map((row, index) => row.concat(vector[index]));
  for (let column = 0; column < size; column += 1) {
    let best = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(work[row][column]) > Math.abs(work[best][column])) best = row;
    }
    assert.ok(Math.abs(work[best][column]) > 1e-14);
    [work[column], work[best]] = [work[best], work[column]];
    const divisor = work[column][column];
    for (let entry = column; entry <= size; entry += 1) work[column][entry] /= divisor;
    for (let row = column + 1; row < size; row += 1) {
      const factor = work[row][column];
      for (let entry = column; entry <= size; entry += 1) work[row][entry] -= factor * work[column][entry];
    }
  }
  const solution = new Array(size).fill(0);
  for (let row = size - 1; row >= 0; row -= 1) {
    let value = work[row][size];
    for (let column = row + 1; column < size; column += 1) value -= work[row][column] * solution[column];
    solution[row] = value;
  }
  return solution;
}

function rank(matrix, tolerance = 1e-10) {
  const work = matrix.map((row) => row.slice());
  const rows = work.length;
  const columns = work[0].length;
  let pivot = 0;
  for (let column = 0; column < columns && pivot < rows; column += 1) {
    let best = pivot;
    for (let row = pivot + 1; row < rows; row += 1) {
      if (Math.abs(work[row][column]) > Math.abs(work[best][column])) best = row;
    }
    if (Math.abs(work[best][column]) <= tolerance) continue;
    [work[pivot], work[best]] = [work[best], work[pivot]];
    const divisor = work[pivot][column];
    for (let entry = column; entry < columns; entry += 1) work[pivot][entry] /= divisor;
    for (let row = pivot + 1; row < rows; row += 1) {
      const factor = work[row][column];
      for (let entry = column; entry < columns; entry += 1) work[row][entry] -= factor * work[pivot][entry];
    }
    pivot += 1;
  }
  return pivot;
}

function sampleCategorical(rng, probabilities) {
  const draw = rng();
  let cumulative = 0;
  for (let index = 0; index < probabilities.length; index += 1) {
    cumulative += probabilities[index];
    if (draw <= cumulative) return index;
  }
  return probabilities.length - 1;
}

function makeQuery(rng, surface) {
  const latent = rng() < 0.5 ? 0 : 1;
  const prototype = latent === 0 ? [0.9, 0.1, 0] : [0.1, 0.9, 0];
  const context = prototype.map((value) => value + NOISE * normal(rng));
  const feature = SURFACES[surface].concat(context);
  const outcome = sampleCategorical(rng, OUTCOME_PROBS[latent]);
  return { surface, latent, feature, outcome };
}

function latentPosterior(theta, feature) {
  return softmax([dot(theta, feature), 0]);
}

function derivatives(theta, rows) {
  const grad = new Array(D).fill(0);
  const hessian = Array.from({ length: D }, () => new Array(D).fill(0));
  let loss = 0;
  for (const row of rows) {
    const p = latentPosterior(theta, row.feature);
    loss += -Math.log(Math.max(p[row.latent], 1e-300));
    const residual = p[0] - (row.latent === 0 ? 1 : 0);
    const curvature = p[0] * p[1];
    for (let i = 0; i < D; i += 1) {
      grad[i] += residual * row.feature[i];
      for (let j = 0; j < D; j += 1) {
        hessian[i][j] += curvature * row.feature[i] * row.feature[j];
      }
    }
  }
  return { loss, grad, hessian };
}

function fitOperator(rows) {
  let theta = new Array(D).fill(0);
  let iterations = 0;
  for (let iteration = 0; iteration < 100; iteration += 1) {
    const current = derivatives(theta, rows);
    if (Math.max(...current.grad.map(Math.abs)) < 1e-9) break;
    const damped = current.hessian.map((row, index) =>
      row.map((value, column) => value + (index === column ? 1e-12 : 0)));
    const direction = solveLinearSystem(damped, current.grad.map((value) => -value));
    const slope = dot(current.grad, direction);
    let step = 1;
    let accepted = false;
    for (let attempt = 0; attempt < 60; attempt += 1) {
      const candidate = theta.map((value, index) => value + step * direction[index]);
      if (derivatives(candidate, rows).loss <= current.loss + 1e-4 * step * slope) {
        theta = candidate;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;
    iterations = iteration + 1;
  }
  return { theta, iterations, finalLoss: derivatives(theta, rows).loss };
}

function quantile(sorted, probability) {
  const index = Math.max(0, Math.min(sorted.length - 1, Math.ceil(probability * sorted.length) - 1));
  return sorted[index];
}

function fitValueHead(rows) {
  const counts = Array.from({ length: Z }, () => new Array(Y).fill(0));
  const totals = new Array(Z).fill(0);
  const priorCounts = new Array(Y).fill(0);
  for (const row of rows) {
    counts[row.latent][row.outcome] += 1;
    totals[row.latent] += 1;
    priorCounts[row.outcome] += 1;
  }
  const conditional = counts.map((row, latent) =>
    row.map((count) => (count + 1) / (totals[latent] + Y)));
  const priorTotal = rows.length;
  const prior = priorCounts.map((count) => (count + 1) / (priorTotal + Y));
  return { conditional, prior };
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

const surfaceMatrix = [SURFACES.s1, SURFACES.s2, SURFACES.s3];
const surfaceSpanRank = rank(surfaceMatrix);
assert.equal(surfaceSpanRank, 2);

const seedResults = [];
for (const seed of SEEDS) {
  const rng = xorshift(seed);
  const train = Array.from({ length: TRAIN_N }, () => makeQuery(rng, rng() < 0.5 ? "s1" : "s2"));
  const calibration = Array.from({ length: CAL_N }, () => makeQuery(rng, "s3"));
  const test = Array.from({ length: TEST_N }, () => makeQuery(rng, "s3"));
  const history = train;
  const literalHistoryCount = history.filter((event) => event.surface === "s3").length;
  assert.equal(literalHistoryCount, 0);
  assert.ok(train.every((row) => row.surface !== "s3"));
  assert.ok(calibration.every((row) => row.surface === "s3"));
  assert.ok(test.every((row) => row.surface === "s3"));
  assert.ok(calibration.some((row) => row.latent === 0) && calibration.some((row) => row.latent === 1));
  assert.ok(test.some((row) => row.latent === 0) && test.some((row) => row.latent === 1));
  const cellCounts = ["s1", "s2"].map((surface) =>
    Array.from({ length: Z }, (_, latent) => train.filter((row) => row.surface === surface && row.latent === latent).length));
  const crossedComplete = cellCounts.every((row) => row.every((count) => count > 0));
  const operatorDesignRank = rank(train.map((row) => row.feature));
  assert.ok(crossedComplete);
  assert.equal(operatorDesignRank, D);

  const fitted = fitOperator(train);
  const value = fitValueHead(train);
  const calibrationScores = calibration.map((row) => {
    const p = latentPosterior(fitted.theta, row.feature);
    return -Math.log(p[row.latent]);
  });
  const conformalQuantileLevel = Math.ceil((CAL_N + 1) * (1 - ALPHA)) / CAL_N;
  const threshold = quantile(calibrationScores.slice().sort((a, b) => a - b), conformalQuantileLevel);

  const historyLatentCounts = Array.from({ length: Z }, (_, latent) =>
    history.filter((event) => event.latent === latent).length);
  let top1Correct = 0;
  let top1EventRecallTotal = 0;
  let top1EventPrecisionTotal = 0;
  let conformalCovered = 0;
  let conformalEventRecallTotal = 0;
  let conformalEventPrecisionTotal = 0;
  let singletonCount = 0;
  let emptyCandidateCount = 0;
  let candidateSizeTotal = 0;
  let fullSetPrecisionTotal = 0;
  let semanticNllTotal = 0;
  let priorNllTotal = 0;
  for (const row of test) {
    const p = latentPosterior(fitted.theta, row.feature);
    let top1 = 0;
    for (let latent = 1; latent < Z; latent += 1) if (p[latent] > p[top1]) top1 = latent;
    if (top1 === row.latent) top1Correct += 1;
    const top1Hits = top1 === row.latent ? historyLatentCounts[row.latent] : 0;
    top1EventRecallTotal += top1Hits / historyLatentCounts[row.latent];
    top1EventPrecisionTotal += top1Hits / historyLatentCounts[top1];

    const selected = Array.from({ length: Z }, (_, latent) => latent)
      .filter((latent) => -Math.log(p[latent]) <= threshold);
    if (selected.includes(row.latent)) conformalCovered += 1;
    const conformalHits = selected.includes(row.latent) ? historyLatentCounts[row.latent] : 0;
    const conformalSelectedCount = selected.reduce((sum, latent) => sum + historyLatentCounts[latent], 0);
    conformalEventRecallTotal += conformalHits / historyLatentCounts[row.latent];
    conformalEventPrecisionTotal += conformalSelectedCount === 0 ? 0 : conformalHits / conformalSelectedCount;
    if (selected.length === 0) emptyCandidateCount += 1;
    if (selected.length === 1) singletonCount += 1;
    candidateSizeTotal += selected.length;
    fullSetPrecisionTotal += historyLatentCounts[row.latent] / history.length;

    const semanticOutcome = new Array(Y).fill(0);
    for (let latent = 0; latent < Z; latent += 1) {
      for (let outcome = 0; outcome < Y; outcome += 1) {
        semanticOutcome[outcome] += p[latent] * value.conditional[latent][outcome];
      }
    }
    semanticNllTotal += -Math.log(Math.max(semanticOutcome[row.outcome], 1e-300));
    priorNllTotal += -Math.log(Math.max(value.prior[row.outcome], 1e-300));
  }

  const semanticNll = semanticNllTotal / test.length;
  const priorNll = priorNllTotal / test.length;
  const semanticCodeBits = 32 + 16 * 13;
  const literalCodeBits = 32 + 16 * 4;
  const semanticMdl = semanticNll + semanticCodeBits * Math.LN2 / test.length;
  const literalMdl = priorNll + literalCodeBits * Math.LN2 / test.length;
  seedResults.push({
    seed,
    cellCounts,
    operatorDesignRank,
    iterations: fitted.iterations,
    finalTrainLoss: fitted.finalLoss,
    conformalQuantileLevel,
    conformalThreshold: threshold,
    top1LatentRecall: top1Correct / test.length,
    top1EventRecall: top1EventRecallTotal / test.length,
    top1EventPrecision: top1EventPrecisionTotal / test.length,
    literalEventRecall: 0,
    conformalCoverage: conformalCovered / test.length,
    conformalEventRecall: conformalEventRecallTotal / test.length,
    conformalEventPrecision: conformalEventPrecisionTotal / test.length,
    singletonRate: singletonCount / test.length,
    emptyCandidateRate: emptyCandidateCount / test.length,
    meanCandidateSize: candidateSizeTotal / test.length,
    fullSetCoverage: 1,
    fullSetMeanSize: Z,
    fullSetEventPrecision: fullSetPrecisionTotal / test.length,
    precisionGainOverFullSet: top1EventPrecisionTotal / test.length - fullSetPrecisionTotal / test.length,
    semanticNll,
    priorNll,
    nllGain: priorNll - semanticNll,
    semanticCodeBits,
    literalCodeBits,
    semanticMdl,
    literalMdl,
    mdlGain: literalMdl - semanticMdl,
  });
}

const aggregate = {
  meanTop1LatentRecall: mean(seedResults.map((row) => row.top1LatentRecall)),
  meanTop1EventRecall: mean(seedResults.map((row) => row.top1EventRecall)),
  meanTop1EventPrecision: mean(seedResults.map((row) => row.top1EventPrecision)),
  meanLiteralEventRecall: mean(seedResults.map((row) => row.literalEventRecall)),
  meanCoverage: mean(seedResults.map((row) => row.conformalCoverage)),
  minCoverage: Math.min(...seedResults.map((row) => row.conformalCoverage)),
  meanConformalEventRecall: mean(seedResults.map((row) => row.conformalEventRecall)),
  meanConformalEventPrecision: mean(seedResults.map((row) => row.conformalEventPrecision)),
  meanSingletonRate: mean(seedResults.map((row) => row.singletonRate)),
  meanEmptyCandidateRate: mean(seedResults.map((row) => row.emptyCandidateRate)),
  meanCandidateSize: mean(seedResults.map((row) => row.meanCandidateSize)),
  meanFullSetPrecision: mean(seedResults.map((row) => row.fullSetEventPrecision)),
  meanPrecisionGainOverFullSet: mean(seedResults.map((row) => row.precisionGainOverFullSet)),
  meanNllGain: mean(seedResults.map((row) => row.nllGain)),
  meanMdlGain: mean(seedResults.map((row) => row.mdlGain)),
  allSeedNllGainsPositive: seedResults.every((row) => row.nllGain > 0),
  allSeedMdlGainsPositive: seedResults.every((row) => row.mdlGain > 0),
  allOperatorDesignRanksFull: seedResults.every((row) => row.operatorDesignRank === D),
  allCrossedCellsComplete: seedResults.every((row) => row.cellCounts.every((counts) => counts.every((count) => count > 0))),
};

const gates = {
  A: aggregate.meanTop1LatentRecall >= 0.9
    && aggregate.meanTop1EventRecall >= 0.9
    && aggregate.meanTop1EventPrecision >= 0.9
    && aggregate.meanLiteralEventRecall === 0,
  B: aggregate.meanCoverage >= 0.88
    && aggregate.minCoverage >= 0.85
    && aggregate.meanSingletonRate >= 0.8
    && aggregate.meanCandidateSize <= 1.5,
  Prediction: aggregate.meanNllGain >= 0.05 && aggregate.allSeedNllGainsPositive,
  Mdl: aggregate.meanMdlGain > 0 && aggregate.allSeedMdlGainsPositive,
  Leakage: surfaceSpanRank === 2
    && seedResults.length === SEEDS.length
    && aggregate.allOperatorDesignRanksFull
    && aggregate.allCrossedCellsComplete,
};
const overall = gates.A && gates.B && gates.Prediction && gates.Mdl && gates.Leakage;

const result = {
  status: overall ? "PASS" : "FAIL",
  protocol: "SEMANTIC-CANDIDATE-INTEGRATED-V1",
  parameters: { Z, Y, D, noise: NOISE, train: TRAIN_N, calibration: CAL_N, test: TEST_N, seeds: SEEDS, alpha: ALPHA },
  leakage: {
    surfaceSpanRank,
    unseenSurfaceHistoryCount: 0,
    trainSurfaceIds: ["s1", "s2"],
    calibrationTestSurfaceIds: ["s3"],
    calibrationEventsInHistory: false,
    testEventsInHistory: false,
    calibrationTestExchangeable: true,
    operatorDesignRanks: seedResults.map((row) => row.operatorDesignRank),
    crossedCellCounts: seedResults.map((row) => row.cellCounts),
  },
  seedResults,
  aggregate,
  gates,
  boundary: "Synthetic minimal identifiable integration only; not emergent semantics, real-language candidate generation, composition, G2/G7, digital life, or 通用智能.",
};

console.log(JSON.stringify(result, null, 2));
if (!overall) process.exitCode = 1;
