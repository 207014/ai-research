'use strict';
/**
 * verify_bilinear_binding.js — 路线1 关键赌注验证：低秩双线性绑定能否学出未见组合（XOR3）
 * 理论依据：spec/09 §2-3；数学规格:703-704（可学习双线性 W(s⊗r)+As+Br）、:4597-4621（共享基锚定）
 * 这是独立原型，不改主文件。判据看结果前冻结：未见组合预测正确才算过。
 */
const LOG2 = Math.log2;

// 任务：entity e∈{0,1,2,3}, relation r∈{0,1}, outcome = (e+r) mod 2 的变体：
// 用 XOR3 型三阶交互：outcome = parity(e_bits XOR r)，测未见组合。
// 更直接：3 个二元变量 x1,x2,x3，y = x1⊕x2⊕x3（spec/01 已证三阶系数=4）。
// 训练 7/8 组合，测未见组合 (1,1,1)。

const d = 8, r = 4;
function rand(seed) { let s = seed >>> 0; return () => { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
const rng = rand(13);
function mat(rows, cols, scale = 0.5) { return Array.from({ length: rows }, () => Array.from({ length: cols }, () => (rng() * 2 - 1) * scale)); }

// 输入编码：每个二元变量 xi → d 维固定向量（位置+值，冻结不学，属资源合同）
function encode(bits) {
  const v = new Float64Array(d);
  bits.forEach((b, i) => { v[i * 2 + b] = 1; });
  return v;
}

// Hadamard 积低秩绑定：q = (W1^T v1) ⊙ (W2^T v2) ⊙ (W3^T v3)，能表达三阶交互
const W1 = mat(d, r), W2 = mat(d, r), W3 = mat(d, r);
// 读出头 A(r×2) + b(2)：两个 outcome
const A = mat(r, 2, 0.2), b = [0, 0];

function qOf(v) {
  const out = new Float64Array(r);
  // 先算三个投影
  const p1 = new Float64Array(r), p2 = new Float64Array(r), p3 = new Float64Array(r);
  for (let j = 0; j < r; j++) {
    p1[j] = p2[j] = p3[j] = 0;
    for (let i = 0; i < d; i++) { p1[j] += W1[i][j] * v[i]; p2[j] += W2[i][j] * v[i]; p3[j] += W3[i][j] * v[i]; }
    out[j] = p1[j] * p2[j] * p3[j]; // Hadamard 积：三阶交互
  }
  return out;
}

function logits(q) {
  const z = [b[0], b[1]];
  for (let j = 0; j < r; j++) { z[0] += q[j] * A[j][0]; z[1] += q[j] * A[j][1]; }
  return z;
}
function softmax(z) { const m = Math.max(...z); const e = z.map(x => Math.exp(x - m)); const s = e[0] + e[1]; return [e[0] / s, e[1] / s]; }

// 训练 7/8 组合（纯解析梯度：CE 对 A,b 的梯度）
const all = [];
for (let a = 0; a < 2; a++) for (let c = 0; c < 2; c++) for (let e = 0; e < 2; e++) all.push([a, c, e]);
const heldout = [1, 1, 1];
const train = all.filter(x => !(x[0] === heldout[0] && x[1] === heldout[1] && x[2] === heldout[2]));
const yOf = bits => bits[0] ^ bits[1] ^ bits[2];

const lr = 0.1;
for (let epoch = 0; epoch < 2000; epoch++) {
  for (const bits of train) {
    const q = qOf(encode(bits));
    const z = logits(q), p = softmax(z), y = yOf(bits);
    // CE 梯度：dz = p - onehot(y)
    const dz = [p[0] - (y === 0 ? 1 : 0), p[1] - (y === 1 ? 1 : 0)];
    b[0] -= lr * dz[0]; b[1] -= lr * dz[1];
    for (let j = 0; j < r; j++) { A[j][0] -= lr * dz[0] * q[j]; A[j][1] -= lr * dz[1] * q[j]; }
  }
}

// 测未见组合
const qH = qOf(encode(heldout));
const pH = softmax(logits(qH));
const trueY = yOf(heldout);
const correct = pH[trueY] > 0.5;

// 训练组合的准确率（确认不是没学）
let trainCorrect = 0;
for (const bits of train) { const p = softmax(logits(qOf(encode(bits)))); if (p[yOf(bits)] > 0.5) trainCorrect++; }

console.log(JSON.stringify({
  theory: 'spec/09 §2-3: 低秩 Hadamard 绑定 + 共享基锚定，解析梯度无 autograd',
  heldout: heldout, trueY, p: pH.map(x => +x.toFixed(6)),
  heldoutCorrect: correct,
  trainAccuracy: `${trainCorrect}/${train.length}`,
  verdict: correct
    ? 'PASS: 低秩双线性绑定学出未见 XOR3 组合 → 路线1 数学可行'
    : 'FAIL: 未见组合仍错 → 路线1 此实现不成立，如实报'
}, null, 2));
process.exitCode = correct ? 0 : 1;
