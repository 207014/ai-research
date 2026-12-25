'use strict';
/**
 * life_learner.js — 路线1 可学绑定主体（spec/09；数学规格:703-704、§10.12:4597-4621）
 * v2 原型已证明可学绑定基能学出未见 XOR3。本模块把它适配到真实字节流（自监督）。
 * 独立模块，不改 life_core.js（计数版保留为基线）。
 * 边界：无 do/反事实，不声称因果理解/生命/通用智能。
 */

const { readSlice } = require('./life_run.js');

const D = 16, R = 12, CTX = 3; // 嵌入维度/绑定秩/上下文字节数（资源合同，非能力上限）
const A = 256;

function rand(seed) { let s = seed >>> 0; return () => { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }

class LifeLearner {
  constructor(opts = {}) {
    this.opts = Object.assign({ seed: 13, lr: 0.05 }, opts);
    const rng = rand(this.opts.seed);
    const mat = (a, b, sc) => Array.from({ length: a }, () => Array.from({ length: b }, () => (rng() * 2 - 1) * sc));
    // 字节嵌入 E(256×D)：可学
    this.E = mat(A, D, 0.1);
    // 三个绑定基 W1/W2/W3(D×R)：可学（Hadamard 三线性）
    this.W = [mat(D, R, 0.2), mat(D, R, 0.2), mat(D, R, 0.2)];
    // 读出头 B(R×256)：可学；偏置
    this.B = mat(R, A, 0.02);
    this.b = new Float64Array(A);
    this.eventCount = 0;
    this._nllSum = 0;
  }

  // 固定字节嵌入 → 三个投影 → Hadamard → 读出 logits
  _forward(ctxBytes) {
    const p = [new Float64Array(R), new Float64Array(R), new Float64Array(R)];
    // ctxBytes 最近 CTX 个，分别用 W0/W1/W2 投影
    for (let k = 0; k < CTX; k++) {
      const byte = ctxBytes[ctxBytes.length - CTX + k] || 0;
      for (let j = 0; j < R; j++) {
        let s = 0; for (let i = 0; i < D; i++) s += this.E[byte][i] * this.W[k][i][j];
        p[k][j] = s;
      }
    }
    const q = new Float64Array(R);
    for (let j = 0; j < R; j++) q[j] = p[0][j] * p[1][j] * p[2][j];
    const z = new Float64Array(A);
    for (let y = 0; y < A; y++) {
      let s = this.b[y];
      for (let j = 0; j < R; j++) s += q[j] * this.B[j][y];
      z[y] = s;
    }
    // softmax
    let mx = -Infinity; for (let y = 0; y < A; y++) mx = Math.max(mx, z[y]);
    const prob = new Float64Array(A); let sum = 0;
    for (let y = 0; y < A; y++) { prob[y] = Math.exp(z[y] - mx); sum += prob[y]; }
    for (let y = 0; y < A; y++) prob[y] /= sum;
    return { p, q, prob };
  }

  // 单步：ctx 是最近字节数组，target 是真实下一字节；解析梯度更新
  step(ctxBytes, target) {
    const f = this._forward(ctxBytes);
    const nll = -Math.log(Math.max(f.prob[target], 1e-12)) / Math.LN2;
    this._nllSum += nll; this.eventCount++;
    const lr = this.opts.lr;
    // softmax CE 梯度 dz[y] = prob[y] - 1[y=target]
    const dz = new Float64Array(A);
    for (let y = 0; y < A; y++) dz[y] = f.prob[y] - (y === target ? 1 : 0);
    // B 梯度
    for (let j = 0; j < R; j++) for (let y = 0; y < A; y++) this.B[j][y] -= lr * dz[y] * f.q[j];
    for (let y = 0; y < A; y++) this.b[y] -= lr * dz[y];
    // dq[j] = Σ_y B[j][y]*dz[y]
    const dq = new Float64Array(R);
    for (let j = 0; j < R; j++) { let s = 0; for (let y = 0; y < A; y++) s += this.B[j][y] * dz[y]; dq[j] = s; }
    // 绑定基与嵌入梯度（链式）
    for (let k = 0; k < CTX; k++) {
      const byte = ctxBytes[ctxBytes.length - CTX + k] || 0;
      for (let j = 0; j < R; j++) {
        const others = f.p[(k + 1) % 3][j] * f.p[(k + 2) % 3][j];
        for (let i = 0; i < D; i++) {
          const g = lr * dq[j] * others;
          this.W[k][i][j] -= g * this.E[byte][i];
          this.E[byte][i] -= g * this.W[k][i][j];
        }
      }
    }
    return f.prob;
  }

  predict(ctxBytes) { return Array.from(this._forward(ctxBytes).prob); }

  snapshot() {
    return {
      version: 1, D, R, CTX, A,
      E: this.E.map(r => r.slice()),
      W: this.W.map(m => m.map(r => r.slice())),
      B: this.B.map(r => r.slice()),
      b: Array.from(this.b),
      eventCount: this.eventCount, nllSum: this._nllSum,
      opts: Object.assign({}, this.opts)
    };
  }
  restore(s) {
    if (!s || s.version !== 1 || s.D !== D || s.R !== R) throw new Error('checkpoint 不匹配');
    this.E = s.E.map(r => r.slice());
    this.W = s.W.map(m => m.map(r => r.slice()));
    this.B = s.B.map(r => r.slice());
    this.b = Float64Array.from(s.b);
    this.eventCount = s.eventCount; this._nllSum = s.nllSum;
    this.opts = Object.assign({}, this.opts, s.opts);
    return this;
  }
}

module.exports = { LifeLearner, D, R, CTX };
