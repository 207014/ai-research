'use strict';
/**
 * verify_niah_fair.js — 按研究规格 verify_sparse_context_memory.js:1100-1131 的 NIAH 判据
 * 公平重测主体：order=3, V=32, pairs=64, repeats=8（研究已验证 64/64 的条件）。
 * 我之前 C2 判据不等价（needle 3 次、k=1），是判据设计错，不是主体机制错。
 * 本脚本只对齐判据，不改模型、不调参。
 */
const { LifeCore } = require('../impl/life_core.js');

function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

function niahFair(T) {
  const V = 32, order = 3, pairs = 64, repeats = 8;
  const rng = mulberry32(20261126 + T), contexts = [], used = new Set();
  while (contexts.length < pairs) {
    const c = Array.from({ length: order }, () => Math.floor(rng() * V));
    const key = c.join(',');
    if (!used.has(key)) { used.add(key); contexts.push({ c, target: (c[0] + c[1] + c[2] + 1) % V }); }
  }
  const seq = Array.from({ length: T }, () => Math.floor(rng() * V));
  // 埋 needle：与研究的 niahAudit 完全相同的构造（重复 8 次）
  for (let p = 0; p < pairs; p++) for (let r = 0; r < repeats; r++) {
    const pos = 100 + ((p * repeats + r) * 97) % (T - 200), { c, target } = contexts[p];
    for (let j = 0; j < order; j++) seq[pos + j] = c[j];
    seq[pos + order] = target;
  }
  // 主体单流学（真实经历）
  // 主体字母表硬编码 256（CAUSAL_CORE.md:15 字节观测空间）；曾试可配置 V=32 但引入 NaN 崩溃且 NIAH 仅 3→5/64，已整体回退。
  // 因此本判据用主体默认 256，needle 值域 V=32 是其子集——不对等对照须在结论里声明。
  const core = new LifeCore({ seed: 13, interval: 4096, maxK: order });
  for (const b of seq) core.step(b);
  // 测：给 order 个上下文，看 target 是否是 top
  let correct = 0;
  for (const { c, target } of contexts) {
    const p = core._read(c); // 用主体的读出（不学习）
    let best = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
    if (best === target) correct++;
  }
  console.log(JSON.stringify({
    T, V, order, pairs, repeats,
    exactRecall: `${correct}/${pairs}`,
    source: '研究 verify_sparse_context_memory.js:1100-1131 niahAudit 同等判据',
    note: '研究 SparseContextMemory 在此判据下 exact=64/64（README.md:56/60）'
  }));
  return correct;
}

const T = Number(process.argv[2] || 4096);
const c = niahFair(T);
process.exitCode = c >= 64 ? 0 : 1;
