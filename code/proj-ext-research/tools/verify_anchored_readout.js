"use strict";

const assert = require("node:assert/strict");

function transpose(matrix) {
  return matrix[0].map((_, column) => matrix.map((row) => row[column]));
}

function matmul(left, right) {
  return left.map((row) =>
    transpose(right).map((column) =>
      row.reduce((sum, value, index) => sum + value * column[index], 0),
    ),
  );
}

function add(left, right) {
  return left.map((row, rowIndex) =>
    row.map((value, columnIndex) => value + right[rowIndex][columnIndex]),
  );
}

function scale(matrix, value) {
  return matrix.map((row) => row.map((entry) => entry * value));
}

function softmax(values) {
  const maximum = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

function rank(matrix, tolerance = 1e-10) {
  const copy = matrix.map((row) => [...row]);
  let result = 0;
  for (let column = 0; column < copy[0].length && result < copy.length; column += 1) {
    let pivot = result;
    while (pivot < copy.length && Math.abs(copy[pivot][column]) <= tolerance) pivot += 1;
    if (pivot === copy.length) continue;
    [copy[result], copy[pivot]] = [copy[pivot], copy[result]];
    const divisor = copy[result][column];
    for (let index = column; index < copy[0].length; index += 1) copy[result][index] /= divisor;
    for (let row = 0; row < copy.length; row += 1) {
      if (row === result) continue;
      const factor = copy[row][column];
      for (let index = column; index < copy[0].length; index += 1) {
        copy[row][index] -= factor * copy[result][index];
      }
    }
    result += 1;
  }
  return result;
}

function readout(u, a, w, q, bias) {
  return add(matmul(matmul(u, a), matmul(w, [[q[0]], [q[1]]])), bias.map((value) => [value])).map((row) => row[0]);
}

function compositionExact() {
  const u = [[1, 0.2], [0.1, 1], [0.3, -0.2], [0.7, 0.4], [-0.1, 0.8]];
  const w = [[1, 0.3], [0.2, -0.4]];
  const a1 = [[0.5, -0.1], [0.2, 0.8]];
  const a2 = [[-0.3, 0.4], [0.6, 0.1]];
  const b1 = [0.1, -0.2, 0.3, 0.0, -0.1];
  const b2 = [-0.2, 0.1, 0.0, 0.4, 0.2];
  const q = [0.7, -0.5];
  const c1 = 0.65;
  const c2 = 0.35;
  const left = readout(u, a1, w, q, b1).map((value, index) => c1 * value + c2 * readout(u, a2, w, q, b2)[index]);
  const combinedA = add(scale(a1, c1), scale(a2, c2));
  const combinedB = b1.map((value, index) => c1 * value + c2 * b2[index]);
  const right = readout(u, combinedA, w, q, combinedB);
  for (let index = 0; index < left.length; index += 1) {
    assert(Math.abs(left[index] - right[index]) <= 1e-12);
  }
  return { maxError: Math.max(...left.map((value, index) => Math.abs(value - right[index]))) };
}

function convexHessian() {
  const u = [[1, 0.2], [0.1, 1], [0.3, -0.2]];
  const w = [[1, 0.3], [0.2, -0.4]];
  const a = [[0.5, -0.1], [0.2, 0.8]];
  const bias = [0.1, -0.2, 0.3];
  const samples = [
    [0.7, -0.5],
    [-0.2, 0.9],
    [1.1, 0.3],
    [0.4, 0.6],
  ];
  const directions = [
    { da: [[0.3, -0.2], [0.1, 0.4]], db: [0.2, -0.1, 0.3] },
    { da: [[-0.1, 0.5], [0.7, -0.3]], db: [-0.4, 0.2, 0.1] },
  ];
  const regularization = 0.05;
  const values = directions.map((direction) => {
    let quadratic = 0;
    for (const q of samples) {
      const logits = readout(u, a, w, q, bias);
      const probability = softmax(logits);
      const delta = readout(u, direction.da, w, q, direction.db);
      const mean = probability.reduce((sum, value, index) => sum + value * delta[index], 0);
      const variance = probability.reduce(
        (sum, value, index) => sum + value * (delta[index] - mean) ** 2,
        0,
      );
      quadratic += variance;
    }
    quadratic /= samples.length;
    quadratic += regularization * direction.da.flat().reduce((sum, value) => sum + value * value, 0);
    return quadratic;
  });
  for (const value of values) assert(value >= -1e-12);
  return { quadraticForms: values };
}

function anchorIdentifiability() {
  const design = [[1, 0], [0, 1], [1, 1], [1, -1]];
  const anchor = [[1, 0.2], [0.3, 0.8]];
  assert.equal(rank(design), 2);
  assert.equal(rank(anchor), 2);
  return { designRank: rank(design), anchorRank: rank(anchor) };
}

function outsideLowRankResidual() {
  const u = [[1], [0.5], [-0.2]];
  const w = [[1, 0.4]];
  const target = [[1, 0], [0, 1]];
  const bestScalar = target[0][1] / (u[0][0] * w[0][1]);
  const approximation = [[bestScalar * u[0][0] * w[0][0], bestScalar * u[0][0] * w[0][1]], [bestScalar * u[1][0] * w[0][0], bestScalar * u[1][0] * w[0][1]]];
  const residual = target.map((row, rowIndex) =>
    row.map((value, columnIndex) => value - approximation[rowIndex][columnIndex]),
  );
  const norm = Math.sqrt(residual.flat().reduce((sum, value) => sum + value * value, 0));
  assert(norm > 0.1);
  return { residualNorm: norm };
}

const results = {
  compositionExact: compositionExact(),
  convexHessian: convexHessian(),
  anchorIdentifiability: anchorIdentifiability(),
  outsideLowRankResidual: outsideLowRankResidual(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
