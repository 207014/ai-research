'use strict';
/**
 * verify_p1_real_target.js — 闭 P1：从真实字节流构造锚定 target 矩阵，测低秩子空间恢复是否成立。
 * 依据：NEXT_RESEARCH_TARGET.md P1；研究 §10.12:4603-4608；verify_basis_growth.js:32-52（人工矩阵同款算法）。
 * 与验证器的区别：target 由真实语料统计构造，不是人工 U A W^T。
 * 判据（看结果前冻结）：真实 target 的秩 ≤ r 的恢复误差须显著小于打乱对照；否则 P1 未闭合。
 */

const { readSlice } = require('../impl/life_run.js');
const LOG2 = Math.log2;
const V = 256, r = 2, TRAIN = Number(process.argv[2] || 200000);

function transpose(m) { return m[0].map((_, j) => m.map(row => row[j])); }
function matmul(a, b) {
  const bt = transpose(b);
  return a.map(row => bt.map(col => row.reduce((s, v, i) => s + v * col[i], 0)));
}
function gramColumns(cols) {
  // 输入：列向量数组 [[v0],[v1],...]；输出：正交归一列向量数组（最多 r 个）
  const basis = [];
  for (const c of cols) {
    let v = c.slice();
    for (const o of basis) {
      const d = v.reduce((s, x, i) => s + x * o[i], 0);
      v = v.map((x, i) => x - d * o[i]);
    }
    const n = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
    if (n > 1e-12) basis.push(v.map(x => x / n));
    if (basis.length >= r) break;
  }
  return basis;
}
function colsOfMatrix(M) { return transpose(M); } // 取矩阵的列（列向量数组）
function matrixOfCols(cols) { return transpose(cols); } // 列向量数组组成矩阵
function powerSubspaces(Y, iters = 30) {
  // U: m×r 列正交；W: n×r 列正交。迭代 U=gs(YW), W=gs(Y^T U)。
  let seed = 13 >>> 0;
  const rnd = () => { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed >>>= 0; return seed / 4294967296; };
  let W = gramColumns(Array.from({ length: V }, () => Array.from({ length: r }, () => rnd() - 0.5)));
  for (let t = 0; t < iters; t++) {
    const U = gramColumns(colsOfMatrix(matmul(Y, matrixOfCols(W))));
    W = gramColumns(colsOfMatrix(matmul(transpose(Y), matrixOfCols(U))));
  }
  const U = gramColumns(colsOfMatrix(matmul(Y, matrixOfCols(W))));
  return { U, W };
}
function recoverError(Y, U, W) {
  // A = U^T Y W (r×r)；recon = U A W^T
  const A = matmul(matmul(transpose(U), Y), W);
  const recon = matmul(matmul(U, A), transpose(W));
  let maxErr = 0, sumErr = 0, sumY = 0;
  for (let i = 0; i < Y.length; i++) for (let j = 0; j < Y[i].length; j++) {
    const e = Math.abs(Y[i][j] - recon[i][j]);
    maxErr = Math.max(maxErr, e); sumErr += e * e; sumY += Y[i][j] * Y[i][j];
  }
  return { maxErr, relFro: Math.sqrt(sumErr / Math.max(sumY, 1e-12)) };
}
function buildTarget(bytes, scramble = false) {
  const M = Array.from({ length: V }, () => new Float64Array(V).fill(1));
  let seed = 99 >>> 0;
  const rnd = () => { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed >>>= 0; return seed / 4294967296; };
  for (let i = 1; i < bytes.length; i++) {
    const x = bytes[i - 1], y = scramble ? Math.floor(rnd() * V) : bytes[i];
    M[x][y]++;
  }
  const Y = M.map(row => Array.from(row));
  for (let i = 0; i < V; i++) {
    const total = M[i].reduce((s, v) => s + v, 0);
    for (let j = 0; j < V; j++) Y[i][j] = Math.log2((M[i][j]) / total);
  }
  // 双中心化（中心化 log 概率）
  const rowMean = Y.map(row => row.reduce((s, v) => s + v, 0) / V);
  for (let i = 0; i < V; i++) for (let j = 0; j < V; j++) Y[i][j] -= rowMean[i];
  const colMean = Array.from({ length: V }, (_, j) => Y.reduce((s, row) => s + row[j], 0) / V);
  for (let i = 0; i < V; i++) for (let j = 0; j < V; j++) Y[i][j] -= colMean[j];
  return Y;
}

const bytes = readSlice(0, TRAIN);
const Yreal = buildTarget(bytes, false);
const Yscr = buildTarget(bytes, true);
const real = powerSubspaces(Yreal), scr = powerSubspaces(Yscr);
const er = recoverError(Yreal, real.U, real.W);
const es = recoverError(Yscr, scr.U, scr.W);
const result = {
  trainBytes: TRAIN, rank: r,
  real: { maxErr: +er.maxErr.toFixed(6), relFro: +er.relFro.toFixed(6) },
  scrambled: { maxErr: +es.maxErr.toFixed(6), relFro: +es.relFro.toFixed(6) },
  criterion_real_below_scrambled: er.relFro < es.relFro * 0.5,
  criterion_exact_like_verifier: er.maxErr <= 1e-12,
  boundary: 'P1：真实 target 的低秩前提；不过则 P1 未闭合，不构成能力证据'
};
console.log(JSON.stringify(result, null, 2));
process.exitCode = result.criterion_real_below_scrambled ? 0 : 1;
