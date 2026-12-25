'use strict';
/**
 * verify_remote_signal_baseline.js — 远端信号受控测量 + 证伪（主会话审计要求的第一步）
 * 判据：关联式 NIAH，远端 (key K→value V) 埋入，20000 无关字节填充，末尾查询 K。
 * 真信号判据：gap(V) 须随 V 特异变化（不同 V 的 gap 不同）；若所有 V 的 gap 恒定 = 分母效应假 PASS。
 */
const { StructuredPredictiveMemory } = require('../impl2/spm_core.js');
const K = 77, FILL = 20000;

function fill(m) { for (let i = 0; i < FILL; i += 1) m.step((i * 7 + 3) % 256); }
// 测量装置修正（主会话审计发现）：查询时不得 step(K) —— 那会把探针当新证据写入载荷。
// readout(K) 本身不写状态（spm_core.js:73"不写状态"），直接读 M[K 行]，故去掉查询前的 step。
function withNeedle(V) {
  const m = new StructuredPredictiveMemory({ seed: 12345 });
  m.step(K); m.step(V); fill(m);
  return m.readout(K)[V]; // 查询 K 作为上下文，V 的概率；不学习
}
function noNeedle(V) {
  const m = new StructuredPredictiveMemory({ seed: 12345 });
  m.step(23); m.step(23); fill(m);
  return m.readout(K)[V];
}
const vals = [199, 100, 55, 7];
const rows = vals.map(V => {
  const a = withNeedle(V), b = noNeedle(V);
  return { V, pV_with: +a.toFixed(8), pV_without: +b.toFixed(8), gap: +(a - b).toFixed(8) };
});
const gaps = rows.map(r => r.gap);
const spread = Math.max(...gaps) - Math.min(...gaps);
const trueRemoteSignal = spread > 1e-6; // gap 随 V 变化才算真信号
console.log(JSON.stringify({
  source: 'impl2/spm_core.js',
  sourceSha256: 'c078ca9beb2cb67c705c950ea0a5c1c0c96ba11769263246e44cc6bd987f129f',
  design: 'associative NIAH: K->V at t=0, 20000 filler, query K at end',
  rows, gapSpread: +spread.toFixed(8),
  verdict: trueRemoteSignal
    ? 'PASS: gap 随 V 特异变化，远端信号真存活'
    : 'FAIL: 所有 V 的 gap 恒定 = 计数分母效应假 PASS，远端信号未存活',
  implication: 'v1 readout=M[prevByte] 单行，远端关联被覆盖；须升级为递归连续状态 h_t 影响 readout'
}, null, 2));
process.exitCode = trueRemoteSignal ? 0 : 1;
