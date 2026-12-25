'use strict';
/**
 * verify_r1_sam_reference.js — 复用研究已验证的 SparseContextMemory 逻辑跑 R1 判据
 * 逻辑复刻自 D:\研究\tools\verify_sparse_context_memory.js:12-42（该类在 NIAH 50k/500k 精确回忆 64/64，README.md:56/60）。
 * 目的：回答"内容寻址/可变阶是否真能过 20000 步远端测试"，为递归状态方案提供决策数据。
 * 不改模型、不调参；只测研究已验证机制在 owner R1 判据下的表现。
 */
const V = 256, ORDER = 3, ALPHA = 0.5, FILL = 20000, K = 77;

// 复刻研究 verify_sparse_context_memory.js:12-42
class SparseContextMemory {
  constructor(order, categories, alpha = 0.5) {
    this.order = order; this.categories = categories; this.alpha = alpha;
    this.tables = Array.from({ length: order + 1 }, () => new Map());
    this.tables[0].set('', Array(categories).fill(0));
  }
  key(context, depth) { return context.slice(context.length - depth).join(','); }
  counts(context, depth) { return this.tables[depth].get(this.key(context, depth)); }
  predict(context) {
    for (let depth = this.order; depth >= 0; depth--) {
      const row = this.counts(context, depth);
      if (!row) continue;
      const total = row.reduce((s, x) => s + x, 0);
      const probs = row.map(x => (x + this.alpha) / (total + this.alpha * this.categories));
      return { probs, depth };
    }
    throw new Error('missing unigram row');
  }
  observe(context, target) {
    for (let depth = 0; depth < this.tables.length; depth++) {
      const key = this.key(context, depth);
      let row = this.tables[depth].get(key);
      if (!row) { row = Array(this.categories).fill(0); this.tables[depth].set(key, row); }
      row[target]++;
    }
  }
}

function effect(Vtarget, withNeedle, fillerMode) {
  const m = new SparseContextMemory(ORDER, V, ALPHA);
  if (withNeedle) m.observe([K], Vtarget);
  else m.observe([23], 23);
  for (let i = 0; i < FILL; i++) {
    const c = fillerMode === 0 ? (i * 7 + 3) % V : (i * 11 + 5) % V;
    const y = fillerMode === 0 ? (i * 13 + 5) % V : (i * 17 + 9) % V;
    m.observe([c], y);
  }
  return m.predict([K]).probs[Vtarget];
}

const targets = [199, 100, 55, 7];
const rows = targets.map(Vt => {
  const a = effect(Vt, true, 0), b = effect(Vt, false, 0);
  // filler 稳定性：同 needle 换 filler
  const a2 = effect(Vt, true, 1);
  return { target: Vt, pV_with: +a.toFixed(8), pV_without: +b.toFixed(8),
    gap: +(a - b).toFixed(8), gap_other_filler: +(a2 - b).toFixed(8) };
});
const spread = Math.max(...rows.map(r => r.gap)) - Math.min(...rows.map(r => r.gap));
const result = {
  mechanism: 'SparseContextMemory(order=3,V=256) 研究 verify_sparse_context_memory.js:12-42 逻辑',
  design: 'K→V at t=0, 20000 filler, query K, 4 different targets',
  rows, gapSpread: +spread.toFixed(8),
  R1_valueSpecificity: spread > 1e-6,
  verdict: spread > 1e-6 ? 'R1 PASS: 远端信号随 target 特异变化'
                         : 'R1 FAIL: 远端信号未存活或仅分母效应'
};
console.log(JSON.stringify(result, null, 2));
process.exitCode = spread > 1e-6 ? 0 : 1;
