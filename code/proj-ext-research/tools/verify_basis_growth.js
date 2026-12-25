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

function gramSchmidt(vectors) {
  const basis = [];
  for (const vector of vectors) {
    let residual = [...vector];
    for (const orthonormal of basis) {
      const dot = residual.reduce((sum, value, index) => sum + value * orthonormal[index], 0);
      residual = residual.map((value, index) => value - dot * orthonormal[index]);
    }
    const norm = Math.sqrt(residual.reduce((sum, value) => sum + value * value, 0));
    if (norm > 1e-10) basis.push(residual.map((value) => value / norm));
    if (basis.length === 2) break;
  }
  return basis;
}

function subspaceRecovery() {
  const u = [[1, 0.2], [0.1, 1], [0.3, -0.2], [0.7, 0.4]];
  const w = [[1, 0.3], [0.2, -0.4], [-0.1, 0.8]];
  const a = [[0.5, -0.1], [0.2, 0.8]];
  const target = matmul(matmul(u, a), transpose(w));
  const columnBasis = gramSchmidt(transpose(target));
  const rowBasis = gramSchmidt(target);
  const uhat = transpose(columnBasis);
  const what = transpose(rowBasis);
  const recoveredA = matmul(matmul(transpose(uhat), target), what);
  const reconstructed = matmul(matmul(uhat, recoveredA), transpose(what));
  const error = Math.max(
    ...target.flatMap((row, rowIndex) =>
      row.map((value, columnIndex) => Math.abs(value - reconstructed[rowIndex][columnIndex])),
    ),
  );
  assert.equal(columnBasis.length, 2);
  assert.equal(rowBasis.length, 2);
  assert(error <= 1e-12);
  return { rank: 2, reconstructionError: error };
}

function noiseAngleBound() {
  const sigma = 1;
  const noise = 0.1;
  const direction = [1, noise];
  const norm = Math.sqrt(direction.reduce((sum, value) => sum + value * value, 0));
  const cosine = direction[0] / norm;
  const angle = Math.acos(cosine);
  const bound = noise / (sigma - noise);
  assert(noise < sigma / 2);
  assert(angle <= bound + 1e-12);
  return { angle, bound };
}

function parameterCount(rank, vocab, dimension, tasks) {
  return rank * (vocab + dimension) + (tasks - 2) * rank * rank;
}

function rankGrowthMdl() {
  const vocab = 5;
  const dimension = 4;
  const tasks = 3;
  const rank = 1;
  const bits = 8;
  const indexBits = 4;
  const before = parameterCount(rank, vocab, dimension, tasks);
  const after = parameterCount(rank + 1, vocab, dimension, tasks);
  const delta = after - before;
  const formula = vocab + dimension + (tasks - 2) * (2 * rank + 1);
  const code = delta * bits + indexBits;
  assert.equal(delta, formula);
  const strongSaving = 120;
  const weakSaving = 20;
  assert(strongSaving > code);
  assert(weakSaving < code);
  return { before, after, delta, code, strongSaving, weakSaving };
}

function sharedResidualReuse() {
  const header = 30;
  const sharedPerTask = 1;
  const separatePerTask = 8;
  const fewTasks = 2;
  const manyTasks = 5;
  const sharedFew = header + fewTasks * sharedPerTask;
  const separateFew = fewTasks * separatePerTask;
  const sharedMany = header + manyTasks * sharedPerTask;
  const separateMany = manyTasks * separatePerTask;
  assert(separateFew < sharedFew);
  assert(sharedMany < separateMany);
  return { sharedFew, separateFew, sharedMany, separateMany };
}

function matrixWork() {
  const vocab = 5;
  const dimension = 4;
  const tasks = 3;
  const work = (rank) => (vocab + dimension) * rank + tasks * rank * rank;
  const rank1 = work(1);
  const rank2 = work(2);
  assert.equal(rank1, 12);
  assert.equal(rank2, 30);
  return { rank1, rank2 };
}

const results = {
  subspaceRecovery: subspaceRecovery(),
  noiseAngleBound: noiseAngleBound(),
  rankGrowthMdl: rankGrowthMdl(),
  sharedResidualReuse: sharedResidualReuse(),
  matrixWork: matrixWork(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
