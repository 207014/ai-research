'use strict';
/**
 * life_core.js — CPC-1 最小活体主体（主代理一体成型实现，2026-11-27）
 *
 * 边界：无 do 干预/反事实能力，不声称因果理解、生命或 通用智能（CLOSURE.md 三）。
 * 依据：
 *  - 唯一状态 S=(V,E,Λ,trace)：CAUSAL_CORE.md:45-63、spec/01:25-26
 *  - U 六子步为同一函数内代数步骤：CAUSAL_CORE.md:65-82
 *  - MDL 门严格下降才提交：CAUSAL_CORE.md:170-180、spec/01:28
 *  - L(θ|k)=32P、d=24、节点向量归 θ：spec/04:15-17、spec/06:15-26 与 §7 裁决
 *  - 精确保存 + 有界活跃窗口：CAUSAL_CORE.md:196-201、spec/04:21-28
 *  - checkpoint 含游标/RNG/封印：FINAL_ARCHITECTURE.md:118-122
 *
 * 这是可运行、可核、能在真实经历中学习的最小主体，不是数字生命。
 */

const { mdlCodeLength, bindingMdlGate } = require('./cpc1_core.js');
const crypto = require('crypto');

const D = 24;                 // 节点向量宽度（spec/06 §3，d=24，非能力上限）
const ALPHABET = 256;         // 字节值域（CAUSAL_CORE.md:15 观测空间 O）
const LOG2 = Math.log2;

function eliasGammaBits(n) {
  if (n < 1) return 1;
  return 2 * Math.floor(LOG2(n)) + 1;
}

class LifeCore {
  // opts: { seed, interval, valBlock, maxK, minCount }
  constructor(opts = {}) {
    this.opts = Object.assign({
      seed: 13,
      interval: 4096,        // 结构事务间隔（CAUSAL_CORE.md:162 冻结值）
      valBlock: 1024,        // 每验证块事件数（CAUSAL_CORE.md:165 冻结值：4 块各 1024）
      maxK: 3,               // 上下文阶数上限（资源合同，非能力上限）
      minCount: 8            // 层可信度下限（预注册示例值，非结论）
    }, opts);
    this.rngState = this.opts.seed >>> 0;
    this.eventCount = 0;
    this.V = [];             // 节点 id 数组
    this.E = [];             // {from,to,role}
    this.Lambda = {};        // id -> {role, ...}
    this.trace = [];         // append-only：{t,byte,ctx,nll}
    this.layers = [];        // 已提交因子层：{k,phiId,slots,table,seen,nll}
    this.valBuffer = [];     // 结构事务用的验证环形缓冲
    this.commits = [];       // {t,k,deltaBits}
    this.candidateStats = { proposed: 0, rejected: 0 };
    this._nllSum = 0;

    // 内容寻址回忆（spec/08；数学规格:4163-4174）：有界状态 h 承载全部经历的影响。
    // 每条 trace 存 key/value；预测时对全部历史做 TopK 内容检索，门控写回 h。
    // ψ/k/v 由确定性函数产生（同一 θ 的最小实例），不引入未保存的随机参数。
    this.h = new Array(D).fill(0);          // 有界状态向量，d=24（spec/06）
    this.recallTopK = opts.recallTopK || 16; // 活跃检索预算（预注册资源合同，非能力上限）
    this.recallTemp = opts.recallTemp || 1.0; // softmax 温度（预注册待定示例值）

    // 初始只有一个无语义节点（CAUSAL_CORE.md:255-265）
    const seedId = this._newNode({ role: 'seed', vec: new Array(D).fill(0) });
    this.seedId = seedId;
    // k=0 基础层始终存在（unigram），不算"手装大脑"：它是字节值域上的计数基底
    this._addLayer(0, null, []);
  }

  _rand() {
    // xorshift32：确定性 RNG，checkpoint 必须保存（FINAL_ARCHITECTURE.md:121）
    let x = this.rngState;
    x ^= x << 13; x >>>= 0;
    x ^= x >> 17;
    x ^= x << 5;  x >>>= 0;
    this.rngState = x >>> 0;
    return this.rngState / 4294967296;
  }

  _newNode(params) {
    const id = 'n' + this.V.length;
    this.V.push(id);
    this.Lambda[id] = params;
    return id;
  }

  _addLayer(k, phiId, slots) {
    const layer = { k, phiId, slots, table: new Map(), seen: 0, nll: 0 };
    this.layers.push(layer);
    this.layers.sort((a, b) => a.k - b.k);
    return layer;
  }

  _key(k, ctx) {
    // 上下文键：最近 k 字节拼成整数串；k=0 用单键 '*'
    if (k === 0) return '*';
    const s = ctx.slice(ctx.length - k);
    return s.join(',');
  }

  // ---- 内容寻址回忆的数学辅助（spec/08；数学规格:4163-4174） ----
  // 确定性 key：把一个字节映射到 D 维向量（同一 θ 的最小实例：查表式 hash 嵌入）。
  // 不用随机数，保证 checkpoint 只需存 h 与 trace，不丢嵌入参数。
  _byteKey(byte) {
    const v = new Float64Array(D);
    for (let j = 0; j < D; j++) {
      // 确定性整数 hash：byte 与维度 j 的组合，避免所有字节共线性
      const x = ((byte + 1) * (j + 31) * 2654435761) >>> 0;
      v[j] = ((x % 2001) / 1000) - 1; // [-1,1]
    }
    return v;
  }

  _dot(a, b) { let s = 0; for (let j = 0; j < a.length; j++) s += a[j] * b[j]; return s; }

  // 子步1 内的回忆：对全部过去 trace 做内容检索，返回 value 的 256 维分布（spec/08 §2）。
  // 只读 t 之前的经历，无未来泄漏；top-k 只控活跃计算，不删经历。
  _recall(query) {
    if (this.trace.length === 0) return null;
    const scored = [];
    // trace 里每条存 key（由当时的上下文字节产生）与 value（下一字节）
    for (let i = 0; i < this.trace.length; i++) {
      const e = this.trace[i];
      if (!e.key) continue;
      scored.push({ s: this._dot(e.key, query) / Math.sqrt(D), v: e.byte });
    }
    if (scored.length === 0) return null;
    scored.sort((a, b) => b.s - a.s);
    const top = scored.slice(0, this.recallTopK);
    let mx = -Infinity;
    for (const t of top) mx = Math.max(mx, t.s);
    const dist = new Float64Array(ALPHABET);
    let z = 0;
    const w = top.map(t => { const e = Math.exp((t.s - mx) / this.recallTemp); z += e; return e; });
    top.forEach((t, i) => { dist[t.v] += w[i] / z; });
    return dist; // 回忆分布：从全部历史按内容取回的 value 分布
  }

  // 门控写回 h（数学规格:4172 h'=h+σ(Wg[h;m])⊙m；最小实例用回忆分布的一阶矩）
  _writeBack(recallDist) {
    if (!recallDist) return;
    const m = this._byteKeyArgmax(recallDist); // 回忆分布的期望字节对应的 key
    const gate = 1 / (1 + Math.exp(-this._dot(this.h, m))); // σ(⟨h,m⟩) 简化门控
    for (let j = 0; j < D; j++) this.h[j] += gate * m[j]; // h'=h+gate⊙m
  }

  _byteKeyArgmax(dist) {
    let best = 0;
    for (let i = 1; i < ALPHABET; i++) if (dist[i] > dist[best]) best = i;
    return this._byteKey(best);
  }

  // ---- U 的代数子步（按 CAUSAL_CORE.md:73-80 顺序，不拆成独立模块） ----

  // 子步1 绑定：位置键 γ(t+1) + 内容键，更新槽节点（spec/02 §4）
  // 同时把内容寻址回忆作为同一子步的一部分（spec/08：回忆是同一状态转移，非外挂）
  _bind(ctx) {
    // 内容寻址回忆（spec/08）：query 由当前上下文产生，对全部历史检索，门控写回 h。
    // 这是同一 U 的绑定子步，不是独立记忆模块；只用 t 之前 trace。
    if (ctx.length > 0) {
      const query = this._byteKey(ctx[ctx.length - 1]);
      const rec = this._recall(query);
      if (rec) this._writeBack(rec);
      this._lastQuery = query; // 供 trace 存 key：当前上下文的内容键
    }
    for (const L of this.layers) {
      if (L.k === 0) continue;
      for (let i = 0; i < L.slots.length; i++) {
        const v = ctx[ctx.length - L.k + i];
        this.Lambda[L.slots[i]].key = eliasGammaBits(this.eventCount + 1) + ':' + v;
        this.Lambda[L.slots[i]].value = v;
      }
    }
  }

  // 子步2 关系：因子节点已由 MDL 门建好边；此处按共同后果更新边的活动计数
  _relate(byte) {
    for (const L of this.layers) {
      if (L.k === 0) continue;
      for (const s of L.slots) this.Lambda[s].activity = (this.Lambda[s].activity || 0) + 1;
    }
  }

  // 子步4 读出：所有已提交层的贝叶斯混合（权重 ∝ 2^{-该层 bits/byte}，非累计总和）
  _read(ctx) {
    // 权重须用 mean NLL（bits/byte），不是累计总和——累计下溢会让新层权重恒为 0。
    // 每层 nll 存的是 bits/byte（_update 中滚动更新），不是全块总和。
    const weights = this.layers.map(L => Math.pow(2, -Math.min(L.nll, 32)));
    const z = weights.reduce((a, b) => a + b, 0);
    const p = new Float64Array(ALPHABET);
    for (let li = 0; li < this.layers.length; li++) {
      const L = this.layers[li];
      const key = this._key(L.k, ctx);
      const row = L.table.get(key) || { count: 0, sym: new Map() };
      const w = weights[li] / z;
      // add-one 平滑（Laplace-1，预注册示例值非结论）
      const denom = row.count + ALPHABET;
      for (let b = 0; b < ALPHABET; b++) {
        const c = row.sym.get(b) || 0;
        p[b] += w * (c + 1) / denom;
      }
    }
    // 内容寻址回忆（spec/08；数学规格:4163-4174）：把从全部历史取回的分布混入读出。
    // 权重 wRecall 是预注册资源合同（非能力上限），当前固定 0.5，不随结果调。
    if (ctx.length > 0) {
      const rec = this._recall(this._byteKey(ctx[ctx.length - 1]));
      if (rec) {
        const wr = this.recallWeight !== undefined ? this.recallWeight : 0.5;
        for (let b = 0; b < ALPHABET; b++) p[b] = (1 - wr) * p[b] + wr * rec[b];
      }
    }
    return p;
  }

  // 子步3 转移：用真实下一字节做解析增量更新（Möbius 表在 add-one 下等价于计数增量）
  _update(ctx, byte, eventNll) {
    for (const L of this.layers) {
      const key = this._key(L.k, ctx);
      let row = L.table.get(key);
      if (!row) { row = { count: 0, sym: new Map() }; L.table.set(key, row); }
      // 维护该层自身对事件的 NLL 滚动均值（bits/byte），供 _read 权重使用
      const pSelf = ((row.sym.get(byte) || 0) + 1) / (row.count + ALPHABET);
      const selfNll = -LOG2(Math.max(pSelf, 1e-300));
      L.nll = L.seen === 0 ? selfNll : (L.nll * L.seen + selfNll) / (L.seen + 1);
      row.sym.set(byte, (row.sym.get(byte) || 0) + 1);
      row.count++;
      L.seen++;
    }
  }

  // 子步5 结构事务：提出新阶因子节点，用四块 prequential 总码长判定
  _structureTransaction() {
    this.candidateStats.proposed++;
    const maxActive = this.layers.reduce((m, L) => Math.max(m, L.k), 0);
    if (maxActive >= this.opts.maxK) {
      this.candidateStats.rejected++;
      return null;
    }
    const kNew = maxActive + 1;
    const buf = this.valBuffer;
    if (buf.length < this.opts.valBlock * 4) { this.candidateStats.rejected++; return null; }

    // 已回退 spec/07 的码本对齐尝试：实测字节级显式稀疏行码 structBits 1486~1801，
    // 比 32P 均匀码 896 更重（中文 256 字母表 vs 研究 token 级），且引入 4 轮 bug。
    // 依据 evidence/diag_codebook.md：走歪即停，回退到已验证的 5 PASS/1 FAIL 版本。
    const blocks = [
      buf.slice(0, this.opts.valBlock),
      buf.slice(this.opts.valBlock, 2 * this.opts.valBlock),
      buf.slice(2 * this.opts.valBlock, 3 * this.opts.valBlock),
      buf.slice(3 * this.opts.valBlock, 4 * this.opts.valBlock)
    ];
    const cand = { k: kNew, table: new Map(), seen: 0, nll: 0 };
    const fit = (row, ctx, byte) => {
      const key = this._key(kNew, ctx);
      let r = row.get(key);
      if (!r) { r = { count: 0, sym: new Map() }; row.set(key, r); }
      r.sym.set(byte, (r.sym.get(byte) || 0) + 1);
      r.count++;
    };
    for (const ev of blocks[0]) fit(cand.table, ev.ctx, ev.byte);
    for (let bi = 1; bi < 4; bi++) {
      for (const ev of blocks[bi]) {
        const key = this._key(kNew, ev.ctx);
        const r = cand.table.get(key) || { count: 0, sym: new Map() };
        const c = r.sym.get(ev.byte) || 0;
        cand.nll += -LOG2((c + 1) / (r.count + ALPHABET));
      }
    }

    // 判据基准：块 1 拟合候选，块 2-4 做 prequential 验证（CAUSAL_CORE.md:172-178）。
    // 当前模型与"当前+候选混合模型"必须在同一批验证块（块2-4）上比较，否则不可比。
    const val = blocks.slice(1).reduce((a, b) => a.concat(b), []);
    const wCur = 0.5, wCand = 0.5; // 混合权重固定，主体不可调（预注册示例，非 magic number 结论）

    let curNll = 0, candMixedNll = 0;
    for (const ev of val) {
      const pCur = this._read(ev.ctx);                 // 当前模型预测（不学习）
      curNll += -LOG2(Math.max(pCur[ev.byte], 1e-300));
      const key = this._key(kNew, ev.ctx);
      const r = cand.table.get(key) || { count: 0, sym: new Map() };
      const pc = ((r.sym.get(ev.byte) || 0) + 1) / (r.count + ALPHABET); // add-one
      const pm = wCur * pCur[ev.byte] + wCand * pc;
      candMixedNll += -LOG2(Math.max(pm, 1e-300));
    }

    // 新结构码：φ 节点 + k 条边；参数码按 spec/06 §5 固定口径 P=d+2^k（非按表条目膨胀）
    const roleBits = 1;
    const edgeBits = kNew * (eliasGammaBits(kNew) + 3);
    const dLk = roleBits + eliasGammaBits(kNew) + edgeBits;
    const paramCount = D + Math.pow(2, kNew); // spec/06 §5：d=24 + 2^n 项
    const dLtheta = mdlCodeLength(paramCount);

    // 总码长严格下降才提交；deltaBits<0 表示"新层 NLL 改善 > 结构+参数码代价"
    const deltaBits = (candMixedNll - curNll) + dLk + dLtheta;
    const decision = bindingMdlGate(curNll + deltaBits, curNll); // shared=候选总码长, flat=当前总码长
    const accept = decision.commit;

    if (accept) {
      const phi = this._newNode({ role: 'factor', k: kNew, ctx: null });
      const slots = [];
      for (let i = 0; i < kNew; i++) slots.push(this._newNode({ role: 'slot', value: null }));
      for (const s of slots) this.E.push({ from: s, to: phi, role: 'param' });
      const L = this._addLayer(kNew, phi, slots);
      L.table = cand.table; L.seen = cand.seen + this.opts.valBlock;
      L.nll = cand.nll / Math.max(1, 3 * this.opts.valBlock); // bits/byte 均值，非总和（防权重下溢）
      this.commits.push({ t: this.eventCount, k: kNew, deltaBits });
      return { accepted: true, k: kNew, deltaBits };
    }
    this.candidateStats.rejected++;
    return { accepted: false, k: kNew, deltaBits };
  }

  // 子步6 追加 trace
  _appendTrace(ctx, byte, nll) {
    // key = 触发该 value 的前文内容键（本步的 query），value = 当前字节。
    // 这样 (前文 k → 后果 v) 的关联被 append-only 保存，供未来内容寻址取回。
    // 用普通数组存 key（Float64Array 会破坏 JSON checkpoint）。
    const key = this._lastQuery ? Array.from(this._lastQuery) : null;
    this.trace.push({ t: this.eventCount, byte, ctxLen: ctx.length, nll, key });
  }

  /** 单步：读取一字节，返回 {nll, commit} */
  step(byte) {
    const ctx = this.trace.slice(-this.opts.maxK).map(e => e.byte);
    this._bind(ctx);          // 1 绑定
    this._relate(byte);       // 2 关系
    const p = this._read(ctx); // 4 读出（在 3 转移之前，prequential）
    const nll = -LOG2(Math.max(p[byte], 1e-300));
    this._nllSum += nll;
    this._update(ctx, byte, nll);  // 3 转移
    let commit = null;
    if (this.eventCount > 0 && this.eventCount % this.opts.interval === 0) {
      commit = this._structureTransaction(); // 5 结构事务
    }
    this._appendTrace(ctx, byte, nll); // 6 追加 trace
    this.eventCount++;
    if (this.valBuffer.length >= 4 * this.opts.valBlock) this.valBuffer.shift();
    this.valBuffer.push({ ctx, byte });
    return { nll, commit };
  }

  predict() {
    const ctx = this.trace.slice(-this.opts.maxK).map(e => e.byte);
    return Array.from(this._read(ctx));
  }

  snapshot() {
    return {
      version: 2, // v2：加入内容寻址回忆状态 h / recallTopK / recallTemp（spec/08）
      d: D,
      h: this.h.slice(),
      recallTopK: this.recallTopK,
      recallTemp: this.recallTemp,
      rngState: this.rngState,
      eventCount: this.eventCount,
      V: this.V.slice(),
      E: this.E.map(e => Object.assign({}, e)),
      Lambda: JSON.parse(JSON.stringify(this.Lambda)),
      layers: this.layers.map(L => ({
        k: L.k, phiId: L.phiId, slots: L.slots.slice(),
        seen: L.seen, nll: L.nll,
        table: Array.from(L.table.entries()).map(([key, r]) =>
          [key, r.count, Array.from(r.sym.entries())])
      })),
      trace: this.trace.map(e => Object.assign({}, e)),
      valBuffer: this.valBuffer.map(e => ({ ctx: e.ctx.slice(), byte: e.byte })),
      commits: this.commits.slice(),
      candidateStats: Object.assign({}, this.candidateStats),
      nllSum: this._nllSum,
      opts: Object.assign({}, this.opts)
    };
  }

  restore(s) {
    if (!s || (s.version !== 1 && s.version !== 2) || s.d !== D) throw new Error('checkpoint 版本/维度不匹配');
    this.h = s.h ? s.h.slice() : new Array(D).fill(0); // v1 checkpoint 无 h，兼容默认零
    this.recallTopK = s.recallTopK || 16;
    this.recallTemp = s.recallTemp !== undefined ? s.recallTemp : 1.0;
    this._lastQuery = null;
    this.rngState = s.rngState >>> 0;
    this.eventCount = s.eventCount;
    this.V = s.V.slice();
    this.E = s.E.map(e => Object.assign({}, e));
    this.Lambda = JSON.parse(JSON.stringify(s.Lambda));
    this.layers = s.layers.map(L => {
      const table = new Map();
      for (const [key, count, syms] of L.table) table.set(key, { count, sym: new Map(syms) });
      return { k: L.k, phiId: L.phiId, slots: L.slots.slice(), seen: L.seen, nll: L.nll, table };
    });
    this.trace = s.trace.map(e => Object.assign({}, e));
    this.valBuffer = s.valBuffer.map(e => ({ ctx: e.ctx.slice(), byte: e.byte }));
    this.commits = s.commits.slice();
    this.candidateStats = Object.assign({}, s.candidateStats);
    this._nllSum = s.nllSum;
    this.opts = Object.assign({}, this.opts, s.opts);
    return this;
  }

  stats() {
    return {
      eventCount: this.eventCount,
      layers: this.layers.map(L => L.k),
      commits: this.commits.length,
      rejected: this.candidateStats.rejected,
      V: this.V.length, E: this.E.length,
      traceLen: this.trace.length,
      avgNLL: this.eventCount ? this._nllSum / this.eventCount : null
    };
  }
}

module.exports = { LifeCore, D, ALPHABET, eliasGammaBits };
