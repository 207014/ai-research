"use strict";

const assert = require("node:assert/strict");

function strongConvexSgd() {
  const mu = 0.5;
  const smoothness = 2;
  const eta = 0.004;
  const variance = 0.1;
  const optimum = 1.3;
  const initial = -2;
  const initialDistanceSquared = (initial - optimum) ** 2;
  const targetRisk = 1e-3;
  let bound = initialDistanceSquared;
  let iterations = 0;
  while ((smoothness / 2) * bound > targetRisk && iterations < 10000) {
    bound = (1 - eta * mu) * bound + eta ** 2 * variance;
    iterations += 1;
  }
  const contraction = 1 - eta * mu;
  const closedForm =
    contraction ** iterations * initialDistanceSquared +
    (eta * variance / mu) * (1 - contraction ** iterations);
  assert(eta <= 1 / (2 * smoothness));
  assert(Math.abs(bound - closedForm) <= 1e-9);
  assert((smoothness / 2) * bound <= targetRisk);
  return {
    mu,
    smoothness,
    eta,
    variance,
    iterations,
    distanceSquaredBound: bound,
    riskBound: (smoothness / 2) * bound,
  };
}

function softmax(values) {
  const maximum = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

function spectralNorm(matrix) {
  let vector = matrix[0].map((_, index) => [0.3, 0.7, -0.2][index] ?? 0.1);
  const initialNorm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  vector = vector.map((value) => value / initialNorm);
  let norm = 0;
  for (let iteration = 0; iteration < 200; iteration += 1) {
    const next = matrix.map((row) =>
      row.reduce((sum, value, index) => sum + value * vector[index], 0),
    );
    norm = Math.sqrt(next.reduce((sum, value) => sum + value * value, 0));
    vector = next.map((value) => value / norm);
  }
  return norm;
}

function matrixCeSmoothness() {
  const feature = [1, 2];
  const payload = [
    [0.2, -0.1],
    [0.4, 0.5],
    [-0.3, 0.7],
  ];
  const logits = payload.map((row) =>
    row.reduce((sum, value, index) => sum + value * feature[index], 0),
  );
  const probability = softmax(logits);
  const hessian = probability.map((value, row) =>
    probability.map((other, column) => (row === column ? value : 0) - value * other),
  );
  const norm = spectralNorm(hessian);
  const bound = 0.5 * feature.reduce((sum, value) => sum + value * value, 0);
  assert(norm <= bound + 1e-12);
  return { probability, hessianNorm: norm, payloadSmoothnessBound: bound };
}

function nonconvexCounterexample() {
  const loss = (value) => (value * value - 1) ** 2 + 0.2 * value;
  const gradient = (value) => 4 * value * (value * value - 1) + 0.2;
  const eta = 0.05;
  const descend = (initial) => {
    let value = initial;
    for (let iteration = 0; iteration < 4000; iteration += 1) {
      value -= eta * gradient(value);
    }
    return { value, loss: loss(value), gradient: gradient(value) };
  };
  const left = descend(-1);
  const right = descend(1);
  assert(Math.abs(left.gradient) < 1e-6);
  assert(Math.abs(right.gradient) < 1e-6);
  assert(Math.abs(left.loss - right.loss) > 1e-3);
  return { left, right, lossGap: Math.abs(left.loss - right.loss) };
}

function quantizationCode() {
  const range = 4;
  const epsilon = 1e-3;
  const dimension = 64;
  const bitsPerParameter = Math.ceil(Math.log2(range / epsilon));
  const payloadBits = bitsPerParameter * dimension;
  const indexBits = 16;
  assert.equal(bitsPerParameter, 12);
  assert.equal(payloadBits, 768);
  return { range, epsilon, dimension, bitsPerParameter, payloadBits, totalWithIndex: payloadBits + indexBits };
}

const results = {
  strongConvexSgd: strongConvexSgd(),
  matrixCeSmoothness: matrixCeSmoothness(),
  nonconvexCounterexample: nonconvexCounterexample(),
  quantizationCode: quantizationCode(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
