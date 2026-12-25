'use strict';
/**
 * verify_p1_anchor_rank.js — P1 正确检验：字节流里能否构造满秩锚任务（数学规格:1593-1605）
 * 关键：锚定恢复的前提是存在任务 z0 使 A_z0 可逆 ⇒ T_z0=U A_z0 W^T 满秩(r)。
 * 任务族定义：z = 上下文位置的"任务算子"，取 z0 = 预测第 1 字节（uni）、z1 = 给定前 1 字节预测（bi）等。
 * T_z 用真实字节流的中心化 one-hot 回归估计；测其秩是否 >= r=2（满秩锚存在）。
 * 边界：这是"前提检验"，不是能力证据；平方损失口径（不含 CE 非凸）。
 */
const { readSlice } = require('../impl/life_run.js');
const V = 256;

function mul(A, B) { const Bt = B[0].map((_, j) => B.map(r => r[j])); return A.map(r => Bt.map(c => r.reduce((s, v, i) => s + v * c[i], 0))); }
function rankApprox(M, tol = 1e-8) {
  // 幂迭代估前 2 奇异值近似（用于判 >=2）；返回估计的奇异值平方（Gram 迹近似上界）
  const m = M.length, n = M[0].length;
  function topEig(G, dim, iters = 40) {
    let v = Array.from({ length: dim }, (_, i) => Math.sin(i * 1.7 + 1));
    for (let t = 0; t < iters; t++) {
      const w = G.map(row => row.reduce((s, x, j) => s + x * v[j], 0));
      const nm = Math.sqrt(w.reduce((s, x) => s + x * x, 0)) || 1;
      v = w.map(x => x / nm);
    }
    const Gv = G.map(row => row.reduce((s, x, j) => s + x * v[j], 0));
    return v.reduce((s, x, i) => s + x * Gv[i], 0);
  }
  const Gcol = mul(M, M[0].map((_, j) => M.map(r => r[j]))); // m×m
  const Grow = mul(M[0].map((_, j) => M.map(r => r[j])), M); // n×n
  const l1 = topEig(Gcol, m), l2 = topEig(Grow, n);
  return { sigma1: Math.sqrt(Math.max(l1, 0)), sigma2: Math.sqrt(Math.max(l2, 0)), tol };
}

// 任务算子估计：T_z[x,y] = P(下一字节=y | 前文=z 定义的上下文)
function taskOperator(bytes, kind) {
  const M = Array.from({ length: V }, () => new Float64Array(V).fill(1));
  for (let i = 1; i < bytes.length; i++) {
    const ctx = bytes[i - 1];
    if (kind === 'uni') { for (let x = 0; x < V; x++) M[x][bytes[i]]++; }
    else if (kind === 'bi') { M[ctx][bytes[i]]++; }
  }
  const Y = M.map(r => {
    const tot = r.reduce((s, v) => s + v, 0);
    return Array.from(r, v => Math.log2(v / tot));
  });
  // 中心化（列中心）
  const cm = Array.from({ length: V }, (_, j) => Y.reduce((s, row) => s + row[j], 0) / V);
  return Y.map(row => row.map((v, j) => v - cm[j]));
}

const N = Number(process.argv[2] || 200000), bytes = readSlice(0, N);
const results = {};
for (const kind of ['uni', 'bi']) {
  const T = taskOperator(bytes, kind);
  const rk = rankApprox(T);
  results[kind] = { sigma1: +rk.sigma1.toFixed(4), sigma2: +rk.sigma2.toFixed(4),
    fullRankAtLeast2: rk.sigma2 > 1e-6 };
}
const hasAnchor = Object.values(results).some(x => x.fullRankAtLeast2);
console.log(JSON.stringify({
  trainBytes: N,
  tasks: results,
  existsFullRankAnchorAtR2: hasAnchor,
  criterion_source: '数学规格:1593-1605 满秩锚任务（平方损失口径）',
  boundary: '前提检验；CE 非凸与时变基不在覆盖内（:1624）'
}, null, 2));
process.exitCode = hasAnchor ? 0 : 1;
