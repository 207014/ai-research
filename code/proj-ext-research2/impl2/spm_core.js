"use strict";

/**
 * StructuredPredictiveMemory (SPM) — 唯一核心实现（D:\研究2\impl2）
 *
 * 依据：
 *  - D:\研究2\CORE_DECISION.md:19-36 —— 选 v3.00 §10.6 结构化预测记忆为唯一核心，A(CPC-1) 归档。
 *  - D:\研究\03-统一预测记忆-数学规格-v1.0.md §10.6:4336-4383 —— H=(Q,Γ,Σ,Δ,δ,λ,B,V)，
 *    唯一状态 C_t=(q_t,γ_t,v_t)；一个自由能、一个更新、一个读出、一个 MDL 成本；
 *    矩阵快记忆 = 空栈连续载荷特例（§10.6:4355-4359）；生长门 ΔL_val>ΔΩ+成本（§10.6:4375-4379）。
 *  - §9.11:4025-4043 —— CE 下一事件损失的解析秩一梯度 ∇=(p−e_y)qᵀ，更新 M←αM+η(e_y−p)qᵀ。
 *  - §10.10:4550-4554 —— 载荷码 L(v)=db，b=ceil(log2(R/ε))；量化位进 MDL。
 *  - §10.2:4163-4176 —— 内容寻址回忆；本实现走 v 连续载荷特例，不做单字节哈希、不建第二套答案库。
 *  - §10.11:4562-4595 —— 锚定低秩凸读出；本实现未引入 U/W 锚基（空栈特例直接以 v 读出），
 *    不伪称已做锚定证书检验。
 *
 * 边界声明：无 do/反事实，不声称因果理解/生命/通用智能。
 * 栈扩展未实现，当前为空栈特例（Γ={ε}，Q 由 256 字节控制状态组成，v 为 256×256 关联矩阵）。
 * 不做"手装大脑"：v 初始全零，全部结构来自经历写入；无第二智能中心、无脚手架读出。
 * 上下文只来自连续载荷 v（对所有历史做衰减累积的充分统计）与当前控制状态 q_t，
 * 不存在任何有限窗口截尾作为预测输入。
 */

const VOCAB = 256;
const PARAM_BITS = 10; // ceil(log2(R/eps))，R=10, eps=0.01 → 10 bit/参数（§10.10:4550-4554）

/** 数值稳定 softmax：logits → out（out 与 logits 不共享内存） */
function softmaxInto(logits, out) {
  let maximum = -Infinity;
  for (let j = 0; j < VOCAB; j += 1) {
    if (logits[j] > maximum) maximum = logits[j];
  }
  let total = 0;
  for (let j = 0; j < VOCAB; j += 1) {
    const e = Math.exp(logits[j] - maximum);
    out[j] = e;
    total += e;
  }
  for (let j = 0; j < VOCAB; j += 1) out[j] /= total;
}

class StructuredPredictiveMemory {
  /**
   * 唯一状态对象：state = { q, gamma, v }
   *   q     : 控制状态，-1 = BOS，0..255 = 上一字节（§10.6:4343 的 q_t）
   *   gamma : 栈，恒为 []（空栈特例，§10.6:4355）
   *   v     : Float64Array(256*256)，连续载荷矩阵 M_t，初始全零（§10.6:4375）
   */
  constructor(options = {}) {
    this.alpha = options.alpha !== undefined ? options.alpha : 1.0;
    this.eta = options.eta !== undefined ? options.eta : 0.15;
    this.tau = options.tau !== undefined ? options.tau : 0.1;
    this.beta_m = options.beta_m !== undefined ? options.beta_m : 1e-9;
    this.beta_a = options.beta_a !== undefined ? options.beta_a : 0;

    this.state = {
      q: -1,
      gamma: [],
      v: new Float64Array(VOCAB * VOCAB),
    };

    this.nonzero = 0; // 载荷码 L(v) 的增量计数（非零参数个数）
    this.t = 0;
    this.external = []; // append-only 精确外存（§10.6:4343）
    this.cursor = 0; // 外存游标
    this.rngState = (options.seed !== undefined ? options.seed : 0x9e3779b9) >>> 0;
    this._p = new Float64Array(VOCAB);
  }

  // ---------- 一个读出 ----------

  /** p(e | v_t, q_t)：用 v 做关联回忆，softmax 得 256 类分布；不写状态 */
  readout(prevByte) {
    const p = this._p;
    if (prevByte === undefined || prevByte < 0 || prevByte >= VOCAB) {
      p.fill(1 / VOCAB); // BOS：无历史关联，均匀先验
      return p;
    }
    const M = this.state.v; // 唯一上下文来源：连续载荷
    const base = prevByte * VOCAB;
    softmaxInto(M.subarray(base, base + VOCAB), p);
    return p;
  }

  /** 无学习评估：逐字节读出并累计 NLL，绝不回写 v/q/γ/外存 */
  evaluateWithoutLearning(bytes, prevByte = -1) {
    let nll = 0;
    let count = 0;
    let q = prevByte;
    for (let i = 0; i < bytes.length; i += 1) {
      const b = bytes[i];
      const p = this.readout(q);
      nll += q < 0 ? Math.log(VOCAB) : -Math.log(Math.max(p[b], 1e-300));
      q = b;
      count += 1;
    }
    return { count, nll, ce: count > 0 ? nll / count : NaN, prevByte };
  }

  // ---------- 一个自由能 ----------

  /**
   * F = NLL + τ KL(q||q_{t-1}) + β_m Ω(C) + β_a c
   * 单控制状态 + 空栈 ⇒ 结构后验为点质量，增量 KL = 0；
   * 纯预测无决策前动作 ⇒ c = 0。两项如实记 0，不伪造非零结构后验。
   * Ω 中载荷码按 §10.10:4550-4554 计：非零参数数 × PARAM_BITS（bit），转 nat 后乘 β_m。
   */
  freeEnergy(nll) {
    const omegaBits = this.nonzero * PARAM_BITS;
    const kl = 0;
    const actionCost = 0;
    const klTerm = this.tau * kl;
    const mdlTerm = this.beta_m * omegaBits * Math.LN2;
    const actionTerm = this.beta_a * actionCost;
    return {
      nll,
      klTerm,
      omegaBits,
      mdlTerm,
      actionTerm,
      total: nll + klTerm + mdlTerm + actionTerm,
    };
  }

  // ---------- 生长门（§10.6:4375-4379） ----------

  _growthAccept(deltaLval, deltaOmega, deltaCm, deltaCa) {
    return deltaLval > deltaOmega + this.beta_m * deltaCm + this.beta_a * deltaCa;
  }

  /** 本实现候选结构集为空：栈扩展未实现，故不增长、不冒充。 */
  growDecision() {
    const candidates = [];
    let accepted = false;
    for (const c of candidates) {
      if (this._growthAccept(c.deltaLval, c.deltaOmega, c.deltaCm, c.deltaCa)) accepted = true;
    }
    return {
      growth: accepted,
      reason: accepted
        ? "候选结构通过 ΔL_val>ΔΩ+成本"
        : "空栈特例无结构增长；候选集为空，ΔL_val=0 不大于 ΔΩ+成本（§10.6:4375-4379）",
      deltaLval: 0,
      deltaOmega: 0,
      omegaBitsBefore: this.nonzero * PARAM_BITS,
      omegaBitsAfter: this.nonzero * PARAM_BITS,
    };
  }

  // ---------- 一个更新（step） ----------

  /**
   * step(event)：①预测 ②自由能 ③连续载荷秩一写 ④生长门 ⑤append-only 外存
   * event 为字节整数 0..255（或 {byte:n}）。
   */
  step(event) {
    const byte = typeof event === "object" && event !== null ? event.byte : event;
    if (!Number.isInteger(byte) || byte < 0 || byte >= VOCAB) {
      throw new RangeError(`event byte out of range: ${byte}`);
    }

    const prev = this.state.q;
    const p = this.readout(prev);
    const nll = prev < 0 ? Math.log(VOCAB) : -Math.log(Math.max(p[byte], 1e-300));

    if (prev >= 0) {
      const M = this.state.v;
      // §9.11:4041: M ← αM + η(e_y − p) qᵀ；q 为 prev 的单热向量 ⇒ 只改一行
      if (this.alpha !== 1) {
        for (let i = 0; i < M.length; i += 1) M[i] *= this.alpha;
      }
      const base = prev * VOCAB;
      for (let j = 0; j < VOCAB; j += 1) {
        const old = M[base + j];
        const target = j === byte ? 1 : 0;
        const next = old + this.eta * (target - p[j]);
        if (old === 0 && next !== 0) this.nonzero += 1;
        M[base + j] = next;
      }
    }

    // 控制状态转移到新观测字节；栈保持空
    this.state.q = byte;
    this.external.push(byte);
    this.cursor = this.external.length;
    this.t += 1;

    return {
      t: this.t,
      prev,
      byte,
      nll,
      distribution: Array.prototype.slice.call(p),
      freeEnergy: this.freeEnergy(nll),
      growth: this.growDecision(),
    };
  }

  // ---------- checkpoint：v / q / γ / 外存游标 / RNG 全存 ----------

  snapshot() {
    const bytes = Buffer.from(this.state.v.buffer, this.state.v.byteOffset, this.state.v.byteLength);
    return {
      magic: "SPM1",
      alpha: this.alpha,
      eta: this.eta,
      tau: this.tau,
      beta_m: this.beta_m,
      beta_a: this.beta_a,
      q: this.state.q,
      gamma: this.state.gamma.slice(),
      M: bytes.toString("base64"), // Float64 位级精确
      nonzero: this.nonzero,
      t: this.t,
      external: this.external.slice(),
      cursor: this.cursor,
      rngState: this.rngState,
    };
  }

  restore(snap) {
    if (!snap || snap.magic !== "SPM1") throw new Error("bad snapshot magic");
    this.alpha = snap.alpha;
    this.eta = snap.eta;
    this.tau = snap.tau;
    this.beta_m = snap.beta_m;
    this.beta_a = snap.beta_a;
    this.state.q = snap.q;
    this.state.gamma = snap.gamma.slice();
    const encoded = Buffer.from(snap.M, "base64");
    const buffer = new ArrayBuffer(VOCAB * VOCAB * 8);
    new Uint8Array(buffer).set(encoded.subarray(0, VOCAB * VOCAB * 8));
    this.state.v = new Float64Array(buffer);
    this.nonzero = snap.nonzero;
    this.t = snap.t;
    this.external = snap.external.slice();
    this.cursor = snap.cursor;
    this.rngState = snap.rngState >>> 0;
    return this;
  }

  /** xorshift32：学习本身确定性的；RNG 随 checkpoint 全存以守逐位续活合同 */
  nextRandom() {
    let x = this.rngState;
    x ^= x << 13;
    x >>>= 0;
    x ^= x >>> 17;
    x ^= x << 5;
    x >>>= 0;
    this.rngState = x >>> 0;
    return this.rngState / 4294967296;
  }

  /** 按当前分布采样（使用已入 checkpoint 的 RNG；不参与训练） */
  sampleNext(prevByte) {
    const p = this.readout(prevByte);
    const r = this.nextRandom();
    let cumulative = 0;
    for (let j = 0; j < VOCAB; j += 1) {
      cumulative += p[j];
      if (r <= cumulative) return j;
    }
    return VOCAB - 1;
  }
}

module.exports = { StructuredPredictiveMemory, VOCAB, PARAM_BITS };
