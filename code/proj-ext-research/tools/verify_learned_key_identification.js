"use strict";

const assert = require("node:assert/strict");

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
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sigmoid(value) {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exp = Math.exp(value);
  return exp / (1 + exp);
}

function rankingLoss(score) {
  return Math.log1p(Math.exp(-Math.abs(score))) + Math.max(-score, 0);
}

function dot(a, b) {
  let sum = 0;
  for (let index = 0; index < a.length; index += 1) sum += a[index] * b[index];
  return sum;
}

function rank(matrix, tolerance = 1e-10) {
  if (matrix.length === 0) return 0;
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
      for (let entry = column; entry < columns; entry += 1) {
        work[row][entry] -= factor * work[pivot][entry];
      }
    }
    pivot += 1;
  }
  return pivot;
}

function makeSample(rng, dk, dz, theta) {
  const q = Array.from({ length: dk }, () => normal(rng));
  const x = Array.from({ length: dz }, () => normal(rng));
  let score = 0;
  for (let a = 0; a < dk; a += 1) {
    for (let b = 0; b < dz; b += 1) score += q[a] * theta[a * dz + b] * x[b];
  }
  const y = score >= 0 ? 1 : -1;
  const phi = Array.from({ length: dk * dz }, (_, index) => {
    const a = Math.floor(index / dz);
    const b = index % dz;
    return y * q[a] * x[b];
  });
  return { q, x, y, phi, score };
}

const rng = xorshift(20261127);
const decayResults = [0.9, 0.99, 0.999, 0.999655].map((alpha) => {
  const stationaryNorm = Math.sqrt((1 - alpha) / (1 + alpha));
  return [0, 64, 1000, 20000].map((lag) => {
    const injection = (1 - alpha) * alpha ** lag;
    const snr = injection / stationaryNorm;
    const bound = alpha ** lag * Math.sqrt(1 - alpha * alpha);
    assert.ok(Math.abs(snr - bound) <= 1e-12 * Math.max(1, bound));
    return { alpha, lag, injection, snr, bound };
  });
});

const recurrenceRng = xorshift(71);
const recurrenceAlpha = 0.999;
const recurrenceDim = 4;
const embeddings = Array.from({ length: 160 }, () =>
  Array.from({ length: recurrenceDim }, () => normal(recurrenceRng)));
const recurrent = new Array(recurrenceDim).fill(0);
let recurrenceMaxError = 0;
for (let time = 0; time < embeddings.length; time += 1) {
  for (let coordinate = 0; coordinate < recurrenceDim; coordinate += 1) {
    recurrent[coordinate] = recurrenceAlpha * recurrent[coordinate]
      + (1 - recurrenceAlpha) * embeddings[time][coordinate];
  }
  if (time % 17 === 0 || time === embeddings.length - 1) {
    for (let coordinate = 0; coordinate < recurrenceDim; coordinate += 1) {
      let direct = 0;
      for (let source = 0; source <= time; source += 1) {
        direct += (1 - recurrenceAlpha) * recurrenceAlpha ** (time - source)
          * embeddings[source][coordinate];
      }
      recurrenceMaxError = Math.max(recurrenceMaxError, Math.abs(direct - recurrent[coordinate]));
    }
  }
}
assert.ok(recurrenceMaxError < 1e-12);

const dk = 3;
const dz = 4;
const parameterDim = dk * dz;
const trueTheta = Array.from({ length: parameterDim }, () => 0.2 * normal(rng));
const samples = Array.from({ length: 80 }, () => makeSample(rng, dk, dz, trueTheta));
const design = samples.map((sample) => sample.phi);
const designRank = rank(design);
assert.equal(designRank, parameterDim);

let minHessianQuadratic = Infinity;
for (let trial = 0; trial < 200; trial += 1) {
  const direction = Array.from({ length: parameterDim }, () => normal(rng));
  for (const sample of samples) {
    const score = dot(sample.phi, trueTheta);
    const projection = dot(sample.phi, direction);
    const quadratic = sigmoid(score) * sigmoid(-score) * projection * projection;
    minHessianQuadratic = Math.min(minHessianQuadratic, quadratic);
    assert.ok(quadratic >= -1e-14);
  }
}

function gradient(theta, rows) {
  const result = new Array(parameterDim).fill(0);
  for (const sample of rows) {
    const score = dot(sample.phi, theta);
    const coefficient = -sigmoid(-score);
    for (let index = 0; index < parameterDim; index += 1) {
      result[index] += coefficient * sample.phi[index];
    }
  }
  return result;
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
      for (let entry = column; entry <= size; entry += 1) {
        work[row][entry] -= factor * work[column][entry];
      }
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

function lossGradientHessian(theta, rows) {
  const grad = new Array(parameterDim).fill(0);
  const hessian = Array.from({ length: parameterDim }, () => new Array(parameterDim).fill(0));
  let loss = 0;
  for (const sample of rows) {
    const score = dot(sample.phi, theta);
    loss += rankingLoss(score);
    const first = -sigmoid(-score);
    const second = sigmoid(score) * sigmoid(-score);
    for (let row = 0; row < parameterDim; row += 1) {
      grad[row] += first * sample.phi[row];
      for (let column = 0; column < parameterDim; column += 1) {
        hessian[row][column] += second * sample.phi[row] * sample.phi[column];
      }
    }
  }
  return { loss, grad, hessian };
}

const gradientPoint = Array.from({ length: parameterDim }, () => 0.1 * normal(rng));
const analyticGradient = gradient(gradientPoint, samples.slice(0, 12));
let gradientMaxError = 0;
for (let index = 0; index < parameterDim; index += 1) {
  const epsilon = 1e-6;
  const plus = gradientPoint.slice();
  const minus = gradientPoint.slice();
  plus[index] += epsilon;
  minus[index] -= epsilon;
  const plusLoss = samples.slice(0, 12).reduce((sum, sample) => sum + rankingLoss(dot(sample.phi, plus)), 0);
  const minusLoss = samples.slice(0, 12).reduce((sum, sample) => sum + rankingLoss(dot(sample.phi, minus)), 0);
  const numeric = (plusLoss - minusLoss) / (2 * epsilon);
  gradientMaxError = Math.max(gradientMaxError, Math.abs(numeric - analyticGradient[index]));
}
assert.ok(gradientMaxError < 1e-7);

let theta = new Array(parameterDim).fill(0);
const initialLoss = samples.reduce((sum, sample) => sum + rankingLoss(dot(sample.phi, theta)), 0);
let newtonIterations = 0;
for (let iteration = 0; iteration < 200; iteration += 1) {
  const derivatives = lossGradientHessian(theta, samples);
  if (Math.max(...derivatives.grad.map(Math.abs)) < 1e-10) break;
  const damped = derivatives.hessian.map((row, index) =>
    row.map((value, column) => value + (index === column ? 1e-12 : 0)));
  const direction = solveLinearSystem(damped, derivatives.grad.map((value) => -value));
  const directionalDerivative = dot(derivatives.grad, direction);
  let step = 1;
  let accepted = false;
  for (let attempt = 0; attempt < 60; attempt += 1) {
    const candidate = theta.map((value, index) => value + step * direction[index]);
    const candidateLoss = samples.reduce((sum, sample) => sum + rankingLoss(dot(sample.phi, candidate)), 0);
    if (candidateLoss <= derivatives.loss + 1e-4 * step * directionalDerivative) {
      theta = candidate;
      accepted = true;
      break;
    }
    step *= 0.5;
  }
  if (!accepted) break;
  newtonIterations = iteration + 1;
}
const finalLoss = samples.reduce((sum, sample) => sum + rankingLoss(dot(sample.phi, theta)), 0);
const heldout = Array.from({ length: 40 }, () => makeSample(rng, dk, dz, trueTheta));
const trainTop1 = samples.filter((sample) => dot(sample.phi, theta) > 0).length;
const heldoutTop1 = heldout.filter((sample) => dot(sample.phi, theta) > 0).length;
assert.ok(finalLoss < initialLoss);
assert.equal(trainTop1, samples.length);

const deficientRng = xorshift(99);
const deficientTheta = Array.from({ length: parameterDim }, () => normal(deficientRng));
const deficientSamples = Array.from({ length: 30 }, () => {
  const q = Array.from({ length: dk }, () => normal(deficientRng));
  const x = [1, 0, 0, 0];
  const y = 1;
  const phi = Array.from({ length: parameterDim }, (_, index) => {
    const a = Math.floor(index / dz);
    const b = index % dz;
    return y * q[a] * x[b];
  });
  return { phi };
});
const deficientRank = rank(deficientSamples.map((sample) => sample.phi));
assert.equal(deficientRank, dk);
const nullDirection = Array.from({ length: parameterDim }, (_, index) =>
  index % dz === 1 ? 1 : 0);
for (const sample of deficientSamples) assert.ok(Math.abs(dot(sample.phi, nullDirection)) < 1e-12);

const gaugeRng = xorshift(123);
const gaugeRank = 2;
const queryFeatureDim = 5;
const keyFeatureDim = 4;
const queryEncoder = Array.from({ length: gaugeRank }, () =>
  Array.from({ length: queryFeatureDim }, () => normal(gaugeRng)));
const keyEncoder = Array.from({ length: gaugeRank }, () =>
  Array.from({ length: keyFeatureDim }, () => normal(gaugeRng)));
const gauge = Array.from({ length: gaugeRank }, (_, row) =>
  Array.from({ length: gaugeRank }, (_, column) =>
    (row === column ? 1 : 0) + 0.05 * normal(gaugeRng)));
const gaugeInverseColumns = Array.from({ length: gaugeRank }, (_, column) =>
  solveLinearSystem(gauge, Array.from({ length: gaugeRank }, (_, row) => row === column ? 1 : 0)));
const transformedQuery = gauge.map((row) =>
  Array.from({ length: queryFeatureDim }, (_, column) =>
    row.reduce((sum, value, inner) => sum + value * queryEncoder[inner][column], 0)));
const transformedKey = gaugeInverseColumns.map((columnSolution) =>
  Array.from({ length: keyFeatureDim }, (_, column) =>
    columnSolution.reduce((sum, value, inner) => sum + value * keyEncoder[inner][column], 0)));
function composeOperator(left, right) {
  return Array.from({ length: queryFeatureDim }, (_, row) =>
    Array.from({ length: keyFeatureDim }, (_, column) =>
      left.reduce((sum, _, inner) => sum + left[inner][row] * right[inner][column], 0)));
}
const composed = composeOperator(queryEncoder, keyEncoder);
const transformedComposed = composeOperator(transformedQuery, transformedKey);
let gaugeMaxError = 0;
for (let row = 0; row < queryFeatureDim; row += 1) {
  for (let column = 0; column < keyFeatureDim; column += 1) {
    gaugeMaxError = Math.max(gaugeMaxError, Math.abs(composed[row][column] - transformedComposed[row][column]));
  }
}
assert.ok(gaugeMaxError < 1e-12);
const probeH = Array.from({ length: queryFeatureDim }, () => normal(gaugeRng));
const probeZ = Array.from({ length: keyFeatureDim }, () => normal(gaugeRng));
function operatorScore(operator) {
  let score = 0;
  for (let row = 0; row < queryFeatureDim; row += 1) {
    for (let column = 0; column < keyFeatureDim; column += 1) {
      score += probeH[row] * operator[row][column] * probeZ[column];
    }
  }
  return score;
}
const gaugeScoreError = Math.abs(operatorScore(composed) - operatorScore(transformedComposed));
assert.ok(gaugeScoreError < 1e-12);

const result = {
  status: "PASS",
  scope: "固定查询＋共享线性键＋成对logistic排序的条件子类；不是G7、真实语义检索、联合Q/K学习或通用智能证据",
  decay: {
    alpha999Lag20000: decayResults.find((row) => row[0].alpha === 0.999).find((row) => row.lag === 20000),
    recurrenceMaxError,
  },
  ranking: {
    parameterDim,
    designRank,
    minHessianQuadratic,
    gradientMaxError,
    initialLoss,
    finalLoss,
    trainTop1,
    trainTotal: samples.length,
    heldoutTop1,
    heldoutTotal: heldout.length,
    heldoutAccuracy: heldoutTop1 / heldout.length,
    optimizer: "damped Newton with Armijo backtracking",
    newtonIterations,
    maxIterations: 200,
  },
  identifiability: {
    deficientRank,
    fullRank: parameterDim,
    nullspaceScoreMax: Math.max(...deficientSamples.map((sample) => Math.abs(dot(sample.phi, nullDirection)))),
  },
  composedOperator: {
    gaugeRank,
    queryFeatureDim,
    keyFeatureDim,
    gaugeMaxError,
    gaugeScoreError,
    separateFactorParameters: gaugeRank * (queryFeatureDim + keyFeatureDim),
    gaugeRedundancy: gaugeRank * gaugeRank,
    canonicalFactorParameters: gaugeRank * (queryFeatureDim + keyFeatureDim) - gaugeRank * gaugeRank,
    fullMatrixParameters: queryFeatureDim * keyFeatureDim,
  },
  boundary: "工具只核验代数、有限差分、秩/零空间和固定合成样本；不得外推真实内容寻址或无限上下文能力。",
};

console.log(JSON.stringify(result, null, 2));
