"use strict";

/**
 * SPM v2 — 可变阶上下文后验混合 readout（唯一新增核心文件）
 *
 * 依据（逐条标源）：
 *  - spec/12-可变阶上下文读出升级.md:20-26 —— 升级方案：在 §10.6 唯一状态 C_t=(q,γ,v) 内把
 *    readout 从"单字节查 v 一行"改为"可变阶后验混合"；D=8 资源合同；定深度 O(DV)/token；不用 SAM/LCT。
 *  - spec/12:28-34 —— U1-U5 预注册判据（看结果前冻结，不调参）。
 *  - 数学规格 §6.15:741-749 —— p_d(x|c)=(n_d(c,x)+α)/(Σn_d(c,x')+αV)；
 *    p(x|c)=Σ_{d=0..D} π_t(d) p_d(x|c)；π 按预测码长更新。
 *  - 数学规格 §6.15:800-808 —— 每个 q_d 用完整观测做共轭更新 n_d(c_t,x_t)←+1（不乘权重）；
 *    ρ_{t+1}(d)=(1-α)r_t(d)+α/(D+1)；这是 τ=1,β_m=0 的被动专家混合特例。
 *  - 数学规格 §6.15:755 —— 存储无窗口、无截断；固定 D 时 O(DV)/token；全经历外存保留。
 *  - 数学规格 §1.3.6:421（命题 C）与 §6.19:3534-3544 —— fixed-share 路径先验
 *    q_{t+1}(i)∝[(1-ρ)q_t(i)+ρ/K]，防 π 塌缩；§6.19 实测慢变流最佳 α=.001、快变流 .01。
 *    本实现冻结 ρ=0.001（§6.19 慢变流值），不在此语料上搜索/调参；单一固定 ρ 的条件界见 §6.19/§1.3.6。
 *  - 数学规格 §6.20:3555 —— 真实事件流条件 Dirichlet 后验 α=0.5（冻结先验，不调）。
 *  - 数学规格 v1.41 修订行 :43 —— 真实 Git 流可变阶 NLL 1.2526/1.2173 优于一阶与最佳固定阶，
 *    D=8，但"尚不等于统一算子的无限阶端到端验收"。
 *    注：spec/12:16 把该正例写作 README.md:43；实核 D:\研究2\README.md:43 是证据纪律条款，
 *    正例原文在数学规格修订行 :43。此处按实核来源标注，不照抄错引。
 *  - spm_core.js:166-180 —— 保留 §9.11:4041 CE 秩一写律 M←αM+η(e_y−p)qᵀ（v 仍是效率底座）。
 *
 * 边界（诚实）：
 *  1. 无 do/反事实，不声称因果理解/生命/通用智能。
 *  2. D=8 是有限阶，不是无限上下文；外存计数覆盖全历史，但深度上限固定为资源合同。
 *  3. readout 目前只走 n_d 后验混合，v 的 §9.11 秩一写律保留但**未并入** p(x)；
 *     因此这不是"一个读出"的 §10.6 统一核心，不冒充已统一；两者只作为同一自由能的两个坐标
 *     在同一 step 内更新（§10.6:4353），代码层面的读出统一尚未完成。
 *  4. 深度选择 ρ 固定、未做 §1.3.6 的 α 网格选择码；不声称 fixed-share 证书在本语料成立。
 *  5. 纯 Node.js；不改 v1；无 do/反事实；不碰 D:\试验\seed。
 */

const VOCAB = 256;
const D_MAX = 8;                 // spec/12:24 资源合同（对齐 v1.41 数学规格:43），非能力上限
const DIRICHLET_ALPHA = 0.5;     // 数学规格 §6.20:3555 冻结 α=0.5
const FIXED_SHARE_RHO = 0.001;   // §1.3.6:421 / §6.19:3538 慢变流 α=.001，冻结不调
const PARAM_BITS = 10;           // §10.10:4550-4554，沿用 v1
const HEX = "0123456789abcdef".split("");

/** 把 recent[from..to) 的字节编成定长十六进制 key（ASCII，可安全 JSON 序列化） */
function contextKey(bytes, from, to) {
  let key = "";
  for (let i = from; i < to; i += 1) {
    const b = bytes[i];
    key += HEX[b >> 4] + HEX[b & 15];
  }
  return key;
}

class VariableOrderSPM {
  constructor(options = {}) {
    // v1 连续载荷参数原样保留（spm_core.js:49-54）
    this.alpha = options.alpha !== undefined ? options.alpha : 1.0;
    this.eta = options.eta !== undefined ? options.eta : 0.15;
    this.tau = options.tau !== undefined ? options.tau : 0.1;
    this.beta_m = options.beta_m !== undefined ? options.beta_m : 1e-9;
    this.beta_a = options.beta_a !== undefined ? options.beta_a : 0;

    this.state = { q: -1, gamma: [], v: new Float64Array(VOCAB * VOCAB) };
    this.nonzero = 0;

    // 唯一状态的可变阶附加坐标（同一 C_t 的读出充分统计，不是第二个模型）：
    // ctx[d] : Map<contextKey, Uint32Array(VOCAB)> —— 全历史外存计数，无 slice/maxK
    // pi     : 深度权重（先验）；recent/seen : 仅定义 d 阶后缀所需的最近 D 字节
    this.ctx = [];
    for (let d = 0; d <= D_MAX; d += 1) this.ctx.push(new Map());
    this.pi = new Float64Array(D_MAX + 1).fill(1 / (D_MAX + 1));
    this.recent = new Uint8Array(D_MAX); // 时间顺序：recent[D-1] 是最近一字节
    this.seen = 0;                       // 已积累的有效后缀长度（≤D）

    this.t = 0;
    this.external = [];  // append-only 全历史（§10.6:4343）
    this.cursor = 0;
    this.rngState = (options.seed !== undefined ? options.seed : 0x9e3779b9) >>> 0;
    this._p = new Float64Array(VOCAB);
    this._pd = new Float64Array(D_MAX + 1);
    this._r = new Float64Array(D_MAX + 1);
  }

  // ---------- 一个读出：可变阶后验混合（§6.15:741-749） ----------

  /**
   * predictFrom：只读。p(x)=Σ_d π(d) p_d(x|c_d)。
   * d>seen 时回退到 d=0 的后验（"最深非空层回退"退化特例，§6.15:754），且不写该深度表。
   * observed>=0 时同时把各深度的 p_d(x_observed|c) 写入 this._pd，供 step 的 π 更新使用。
   */
  predictFrom(history, seen, pi, observed = -1) {
    const p = this._p;
    p.fill(0);
    const priorMass = DIRICHLET_ALPHA * VOCAB;
    for (let d = 0; d <= D_MAX; d += 1) {
      const w = pi[d];
      const idx = d <= seen ? d : 0;
      const key = idx === 0 ? "" : contextKey(history, D_MAX - idx, D_MAX);
      const arr = this.ctx[idx].get(key);
      let denom = priorMass;
      if (arr !== undefined) {
        let s = 0;
        for (let x = 0; x < VOCAB; x += 1) s += arr[x];
        denom = s + priorMass;
      }
      if (observed >= 0) {
        const numerator = arr === undefined ? DIRICHLET_ALPHA : arr[observed] + DIRICHLET_ALPHA;
        this._pd[d] = numerator / denom;
      }
      const scale = w / denom;
      if (arr === undefined) {
        const add = w / VOCAB; // α/(αV)=1/V
        for (let x = 0; x < VOCAB; x += 1) p[x] += add;
      } else {
        for (let x = 0; x < VOCAB; x += 1) p[x] += (arr[x] + DIRICHLET_ALPHA) * scale;
      }
    }
    return p;
  }

  /** 兼容 v1 的 readout(prevByte) 形状：prevByte 仅作提示，真实上下文由 this.recent 决定 */
  readout(prevByte = -1) {
    if (prevByte >= 0 && this.seen === 0) {
      // 冷启动且显式给出前驱：只用它作为 1 阶后缀，不伪造更深上下文
      this.recent[D_MAX - 1] = prevByte;
      this.seen = 1;
    }
    return this.predictFrom(this.recent, this.seen, this.pi);
  }

  /** 无学习评估：只读 n_d 与 π，绝不回写任何计数/权重/v/q/γ/外存/RNG */
  evaluateWithoutLearning(bytes, prevByte = -1) {
    let nll = 0;
    let count = 0;
    const history = new Uint8Array(D_MAX);
    let seen = 0;
    if (prevByte >= 0 && prevByte < VOCAB) {
      history[D_MAX - 1] = prevByte;
      seen = 1;
    }
    for (let i = 0; i < bytes.length; i += 1) {
      const b = bytes[i];
      const p = this.predictFrom(history, seen, this.pi);
      nll += seen === 0 ? Math.log(VOCAB) : -Math.log(Math.max(p[b], 1e-300));
      count += 1;
      history.copyWithin(0, 1);
      history[D_MAX - 1] = b;
      seen = Math.min(seen + 1, D_MAX);
    }
    return {
      count,
      nll,
      ce: count > 0 ? nll / count : NaN,
      prevByte,
      depthWeights: Array.from(this.pi),
    };
  }

  // ---------- 一个自由能（沿用 v1 口径，不伪造新增 MDL） ----------

  freeEnergy(nll) {
    const omegaBits = this.nonzero * PARAM_BITS;
    const kl = 0;
    const actionCost = 0;
    let countTableEntries = 0;
    for (let d = 0; d <= D_MAX; d += 1) countTableEntries += this.ctx[d].size;
    return {
      nll,
      klTerm: this.tau * kl,
      omegaBits,
      mdlTerm: this.beta_m * omegaBits * Math.LN2,
      actionTerm: this.beta_a * actionCost,
      countTableEntries, // 诊断字段：未计入 total（本实现未对 n_d 表定价，见文件头边界 4）
      total: nll + this.tau * kl + this.beta_m * omegaBits * Math.LN2 + this.beta_a * actionCost,
    };
  }

  /** 空栈特例：深度集固定为资源合同 D=8，候选结构为空，不冒充增长 */
  growDecision() {
    return {
      growth: false,
      reason: "空栈特例且深度集固定 D=8 资源合同；候选集为空，无结构增长",
      deltaLval: 0,
      deltaOmega: 0,
      omegaBitsBefore: this.nonzero * PARAM_BITS,
      omegaBitsAfter: this.nonzero * PARAM_BITS,
    };
  }

  // ---------- 一个更新（step）：预测 → π 后验 → 计数共轭写 → v 秩一写 → 状态转移 ----------

  step(event) {
    const byte = typeof event === "object" && event !== null ? event.byte : event;
    if (!Number.isInteger(byte) || byte < 0 || byte >= VOCAB) {
      throw new RangeError(`event byte out of range: ${byte}`);
    }

    const prev = this.state.q;
    // ① 预测（用写前计数）：p(x)=Σ_d π_t(d)p_d(x|c)，并取各深度似然
    const p = this.predictFrom(this.recent, this.seen, this.pi, byte);
    const nll = prev < 0 ? Math.log(VOCAB) : -Math.log(Math.max(p[byte], 1e-300));

    // ② π 后验 r_t(d) ∝ π_t(d) p_d(x_t|c_t)（§6.15:749）
    let sum = 0;
    for (let d = 0; d <= D_MAX; d += 1) {
      const w = this.pi[d] * this._pd[d];
      this._r[d] = w;
      sum += w;
    }
    if (sum > 0 && Number.isFinite(sum)) {
      for (let d = 0; d <= D_MAX; d += 1) this._r[d] /= sum;
    } else {
      for (let d = 0; d <= D_MAX; d += 1) this._r[d] = this.pi[d];
    }
    // fixed-share 防塌缩（§1.3.6:421、§6.19:3534-3544）
    const share = FIXED_SHARE_RHO / (D_MAX + 1);
    let pieSum = 0;
    for (let d = 0; d <= D_MAX; d += 1) {
      this.pi[d] = (1 - FIXED_SHARE_RHO) * this._r[d] + share;
      pieSum += this.pi[d];
    }
    for (let d = 0; d <= D_MAX; d += 1) this.pi[d] /= pieSum;

    // ③ 共轭计数：每个深度用完整观测 n_d(c_t,x_t)←+1，不乘 π（§6.15:804）
    for (let d = 0; d <= D_MAX; d += 1) {
      if (d > 0 && d > this.seen) continue; // 后缀不足 d 字节，不建伪上下文
      const key = d === 0 ? "" : contextKey(this.recent, D_MAX - d, D_MAX);
      let arr = this.ctx[d].get(key);
      if (arr === undefined) {
        arr = new Uint32Array(VOCAB);
        this.ctx[d].set(key, arr);
      }
      arr[byte] += 1;
    }

    // ④ 保留 v1 的 CE 秩一写律（§9.11:4041）：M←αM+η(e_y−p)qᵀ，q=prev 单热 ⇒ 只改一行
    if (prev >= 0) {
      const M = this.state.v;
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

    // ⑤ 控制状态/后缀/外存转移
    this.recent.copyWithin(0, 1);
    this.recent[D_MAX - 1] = byte;
    this.seen = Math.min(this.seen + 1, D_MAX);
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
      depthWeights: Array.from(this.pi),
      freeEnergy: this.freeEnergy(nll),
      growth: this.growDecision(),
    };
  }

  // ---------- checkpoint：n_d 计数表 / π / recent / v / q / γ / 游标 / RNG 全存 ----------

  _encodeCounts() {
    const all = [];
    for (let d = 0; d <= D_MAX; d += 1) {
      const entries = [];
      for (const [key, arr] of this.ctx[d]) {
        const buf = Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);
        entries.push([key, buf.toString("base64")]);
      }
      all.push(entries);
    }
    return all;
  }

  _decodeCounts(raw) {
    if (!Array.isArray(raw) || raw.length !== D_MAX + 1) throw new Error("bad counts table");
    const all = [];
    for (let d = 0; d <= D_MAX; d += 1) {
      const map = new Map();
      for (const [key, encoded] of raw[d]) {
        const buf = Buffer.from(encoded, "base64");
        const arr = new Uint32Array(VOCAB);
        new Uint8Array(arr.buffer).set(buf.subarray(0, VOCAB * 4));
        map.set(key, arr);
      }
      all.push(map);
    }
    return all;
  }

  snapshot() {
    const bytes = Buffer.from(this.state.v.buffer, this.state.v.byteOffset, this.state.v.byteLength);
    return {
      magic: "SPM2",
      dirichletAlpha: DIRICHLET_ALPHA,
      fixedShareRho: FIXED_SHARE_RHO,
      dMax: D_MAX,
      alpha: this.alpha,
      eta: this.eta,
      tau: this.tau,
      beta_m: this.beta_m,
      beta_a: this.beta_a,
      q: this.state.q,
      gamma: this.state.gamma.slice(),
      M: bytes.toString("base64"),
      nonzero: this.nonzero,
      pi: Array.from(this.pi),
      recent: Array.from(this.recent),
      seen: this.seen,
      counts: this._encodeCounts(),
      t: this.t,
      external: this.external.slice(),
      cursor: this.cursor,
      rngState: this.rngState,
    };
  }

  restore(snap) {
    if (!snap || snap.magic !== "SPM2") throw new Error("bad snapshot magic");
    if (snap.dMax !== D_MAX || snap.dirichletAlpha !== DIRICHLET_ALPHA || snap.fixedShareRho !== FIXED_SHARE_RHO) {
      throw new Error("snapshot constants mismatch");
    }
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
    if (!Array.isArray(snap.pi) || snap.pi.length !== D_MAX + 1) throw new Error("bad pi");
    for (let d = 0; d <= D_MAX; d += 1) this.pi[d] = snap.pi[d];
    if (!Array.isArray(snap.recent) || snap.recent.length !== D_MAX) throw new Error("bad recent");
    for (let d = 0; d < D_MAX; d += 1) this.recent[d] = snap.recent[d];
    this.seen = snap.seen;
    this.ctx = this._decodeCounts(snap.counts);
    this.t = snap.t;
    this.external = snap.external.slice();
    this.cursor = snap.cursor;
    this.rngState = snap.rngState >>> 0;
    return this;
  }

  /** xorshift32（与 v1 同）；RNG 随 checkpoint 全存 */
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

  /** 按当前混合分布采样（不参与训练） */
  sampleNext(prevByte = -1) {
    const p = this.readout(prevByte);
    const r = this.nextRandom();
    let cumulative = 0;
    for (let j = 0; j < VOCAB; j += 1) {
      cumulative += p[j];
      if (r <= cumulative) return j;
    }
    return VOCAB - 1;
  }

  /** 深度权重快照（U2 用） */
  getDepthWeights() {
    return Array.from(this.pi);
  }
}

module.exports = {
  VariableOrderSPM,
  VOCAB,
  D_MAX,
  DIRICHLET_ALPHA,
  FIXED_SHARE_RHO,
  PARAM_BITS,
};
