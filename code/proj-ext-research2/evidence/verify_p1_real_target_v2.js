'use strict';
/**
 * verify_p1_real_target_v2.js — 全程普通矩阵表示，修 v1 的列/矩阵混淆。
 * 判据同 v1：真实 target 低秩恢复误差须显著小于打乱对照。
 */
const { readSlice } = require('../impl/life_run.js');
const V = 256, r = 2;

function T(M) { return M[0].map((_, j) => M.map(row => row[j])); }
function mul(A, B) {
  const Bt = T(B);
  return A.map(row => Bt.map(col => row.reduce((s, v, i) => s + v * col[i], 0)));
}
// 输入矩阵 M(m×n)，输出其列空间正交基矩阵(m×k)，k<=maxCols
function colBasis(M, maxCols) {
  const cols = T(M); // 每列一个向量
  const B = [];
  for (const c of cols) {
    let v = c.slice();
    for (const o of B) {
      const d = v.reduce((s, x, i) => s + x * o[i], 0);
      v = v.map((x, i) => x - d * o[i]);
    }
    const n2 = v.reduce((s, x) => s + x * x, 0);
    if (n2 > 1e-12) B.push(v.map(x => x / Math.sqrt(n2)));
    if (B.length >= maxCols) break;
  }
  return T(B); // 回到 m×k 矩阵
}
function powerSubspaces(Y, iters = 25) {
  // W: n×r。U=m×r=colBasis(YW)，W=colBasis(Y^T U)
  let seed = 13 >>> 0;
  const rnd = () => { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed >>>= 0; return seed / 4294967296; };
  let W = colBasis(Array.from({ length: V }, () => Array.from({ length: r }, () => rnd() - 0.5)), r);
  for (let t = 0; t < iters; t++) {
    const U = colBasis(mul(Y, W), r);
    W = colBasis(mul(T(Y), U), r);
  }
  const U = colBasis(mul(Y, W), r);
  return { U, W };
}
function err(Y, U, W) {
  const A = mul(mul(T(U), Y), W); // r×r
  const R = mul(mul(U, A), T(W));
  let mx = 0, se = 0, sy = 0;
  for (let i = 0; i < Y.length; i++) for (let j = 0; j < Y[i].length; j++) {
    const d = Math.abs(Y[i][j] - R[i][j]); mx = Math.max(mx, d); se += d * d; sy += Y[i][j] * Y[i][j];
  }
  return { maxErr: +mx.toFixed(6), relFro: +Math.sqrt(se / Math.max(sy, 1e-12)).toFixed(6) };
}
function target(bytes, scramble) {
  const M = Array.from({ length: V }, () => new Float64Array(V).fill(1));
  let seed = 99 >>> 0;
  const rnd = () => { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed >>>= 0; return seed / 4294967296; };
  for (let i = 1; i < bytes.length; i++) M[bytes[i - 1]][scramble ? Math.floor(rnd() * V) : bytes[i]]++;
  const Y = M.map(row => Array.from(row));
  for (let i = 0; i < V; i++) {
    const tot = M[i].reduce((s, v) => s + v, 0);
    for (let j = 0; j < V; j++) Y[i][j] = Math.log2(M[i][j] / tot);
  }
  const rm = Y.map(row => row.reduce((s, v) => s + v, 0) / V);
  for (let i = 0; i < V; i++) for (let j = 0; j < V; j++) Y[i][j] -= rm[i];
  const cm = Array.from({ length: V }, (_, j) => Y.reduce((s, row) => s + row[j], 0) / V);
  for (let i = 0; i < V; i++) for (let j = 0; j < V; j++) Y[i][j] -= cm[j];
  return Y;
}

const N = Number(process.argv[2] || 200000), bytes = readSlice(0, N);
const yr = target(bytes, false), ys = target(bytes, true);
const pr = powerSubspaces(yr), ps = powerSubspaces(ys);
const er = err(yr, pr.U, pr.W), es = err(ys, ps.U, ps.W);
console.log(JSON.stringify({
  trainBytes: N, rank: r, real: er, scrambled: es,
  real_below_scrambled_half: er.relFro < es.relFro * 0.5,
  exact_like_verifier: er.maxErr <= 1e-12,
  boundary: 'P1 真实 target 低秩前提；不是能力证据'
}, null, 2));
process.exitCode = er.relFro < es.relFro * 0.5 ? 0 : 1;
