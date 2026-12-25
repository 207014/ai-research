'use strict';
/**
 * verify_bilinear_binding_v2.js — 路线1 按理论补全：绑定基可学（解析梯度，无 autograd）
 * v1 失败根因：W1/W2/W3 随机冻结（没按 spec/09 §2③ 做基恢复）。
 * v2 修正：对 Hadamard 三线性形式的绑定基求解析梯度，端到端学习。
 * 只此一次；FAIL 就停，不试 v3。
 */
const d = 8, r = 8, lr = 0.05;
function rand(seed) { let s = seed >>> 0; return () => { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
const rng = rand(13);
const mat = (a, b, sc = 0.5) => Array.from({ length: a }, () => Array.from({ length: b }, () => (rng() * 2 - 1) * sc));

const W = [mat(d, r), mat(d, r), mat(d, r)]; // 三个绑定基，可学
const A = mat(r, 2, 0.2), b = [0, 0];

function encode(bits) { const v = new Float64Array(d); bits.forEach((x, i) => { v[i * 2 + x] = 1; }); return v; }

// 前向：p_j = Wj^T v；q = p1⊙p2⊙p3；z = b + A^T q；softmax
function forward(v) {
  const p = [new Float64Array(r), new Float64Array(r), new Float64Array(r)];
  for (let k = 0; k < 3; k++) for (let j = 0; j < r; j++) {
    let s = 0; for (let i = 0; i < d; i++) s += W[k][i][j] * v[i];
    p[k][j] = s;
  }
  const q = new Float64Array(r);
  for (let j = 0; j < r; j++) q[j] = p[0][j] * p[1][j] * p[2][j];
  const z = [b[0], b[1]];
  for (let j = 0; j < r; j++) { z[0] += q[j] * A[j][0]; z[1] += q[j] * A[j][1]; }
  const mx = Math.max(...z), e = [Math.exp(z[0] - mx), Math.exp(z[1] - mx)], sm = e[0] + e[1];
  return { p, q, prob: [e[0] / sm, e[1] / sm] };
}

const all = [];
for (let a = 0; a < 2; a++) for (let c = 0; c < 2; c++) for (let e = 0; e < 2; e++) all.push([a, c, e]);
const held = [1, 1, 1];
const train = all.filter(x => !x.every((v, i) => v === held[i]));
const yOf = bits => bits[0] ^ bits[1] ^ bits[2];

for (let epoch = 0; epoch < 5000; epoch++) {
  for (const bits of train) {
    const v = encode(bits), f = forward(v), y = yOf(bits);
    const dz = [f.prob[0] - (y === 0 ? 1 : 0), f.prob[1] - (y === 1 ? 1 : 0)];
    // 梯度：dz/dq_j = A[j][0]*dz0 + A[j][1]*dz1；dq_j/dW[k][i][j] = (∏_{h≠k} p[h][j]) * v[i]
    const dq = new Float64Array(r);
    for (let j = 0; j < r; j++) dq[j] = A[j][0] * dz[0] + A[j][1] * dz[1];
    b[0] -= lr * dz[0]; b[1] -= lr * dz[1];
    for (let j = 0; j < r; j++) {
      A[j][0] -= lr * dz[0] * f.q[j];
      A[j][1] -= lr * dz[1] * f.q[j];
      for (let k = 0; k < 3; k++) {
        const others = f.p[(k + 1) % 3][j] * f.p[(k + 2) % 3][j];
        for (let i = 0; i < d; i++) W[k][i][j] -= lr * dq[j] * others * v[i];
      }
    }
  }
}

const fH = forward(encode(held)), trueY = yOf(held);
const correct = fH.prob[trueY] > 0.5;
let tc = 0; for (const bits of train) { const p = forward(encode(bits)).prob; if (p[yOf(bits)] > 0.5) tc++; }

console.log(JSON.stringify({
  theory: 'spec/09 §2③ + §10.12: 绑定基可学（解析梯度，替代 SVD 全局恢复的最小可微实现）',
  heldout: held, trueY, p: fH.prob.map(x => +x.toFixed(6)),
  heldoutCorrect: correct, trainAccuracy: `${tc}/${train.length}`,
  verdict: correct ? 'PASS: 可学绑定基学出未见 XOR3 → 路线1(M1) 数学可行，可进入一体成型实现'
                   : 'FAIL: 仍未学出 → 路线1 此路不通，如实报并停止'
}, null, 2));
process.exitCode = correct ? 0 : 1;
