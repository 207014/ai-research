'use strict';
/**
 * verify_continuity_recall.js — C2 正确判据：关联式 NIAH（C2_NIAH_CORRECTED.md 冻结）
 * 测：远端藏 (key→value) 关联，查询 key 时能否取回 value。
 * 三组对照排除分母效应与 unigram 背景频率；不过如实报 FAIL。
 */
const { LifeCore } = require('../impl/life_core.js');
const { readSlice } = require('../impl/life_run.js');

const K = 77, V = 199, W = 23, X = 150; // 针 key→value；错关联 key→W；无关 X
const LOG2 = Math.log2;
let pass = 0, fail = 0;
function check(id, name, cond, detail) {
  const tag = cond ? 'PASS' : 'FAIL';
  if (cond) pass++; else fail++;
  console.log(`${id} | ${tag} | ${name} | ${detail}`);
}

const haystackLen = 20000;
const filler = readSlice(200000, haystackLen);
const probeCtx = readSlice(600000, 8);

function run(needle) {
  const m = new LifeCore({ seed: 13, interval: 4096 });
  if (needle !== null) {
    m.step(needle[0]); // key
    m.step(needle[1]); // value
  } else {
    m.step(X); m.step(X); // 等长对照，计数总量相同
  }
  for (const b of filler) m.step(b);   // 20000 字节无关填充
  for (const b of probeCtx.slice(0, -1)) m.step(b);
  m.step(K); // 查询 key
  return m.predict()[V];               // 测 value 的概率
}

const pS1 = run([K, V]);  // 真关联 K→V
const pS2 = run([K, W]);  // 错关联 K→W
const pS0 = run(null);    // 无针

check('N1', '关联回忆：p(V|S1) > p(V|S0)', pS1 > pS0,
  `p(V|K→V)=${pS1.toFixed(6)} p(V|none)=${pS0.toFixed(6)} gap=${(pS1 - pS0).toFixed(6)}`);
check('N2', '特异性：p(V|S2) ≈ p(V|S0)（错关联不提升 V）', Math.abs(pS2 - pS0) < Math.abs(pS1 - pS0) * 0.5,
  `p(V|K→W)=${pS2.toFixed(6)} p(V|none)=${pS0.toFixed(6)} |diff|=${Math.abs(pS2 - pS0).toFixed(6)}`);
check('N3', '真关联 > 错关联', pS1 > pS2,
  `p(V|K→V)=${pS1.toFixed(6)} p(V|K→W)=${pS2.toFixed(6)} margin=${(pS1 - pS2).toFixed(6)}`);

console.log('---');
console.log(`汇总: ${pass} PASS / ${fail} FAIL`);
console.log('边界: 关联式 NIAH 只测长程内容回忆，不声称智能/生命/因果（C2_NIAH_CORRECTED.md）。');
process.exitCode = fail === 0 ? 0 : 1;
