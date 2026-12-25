'use strict';
/**
 * verify_continuity.js — 经历连续性验收（协议见 evidence/CONTINUITY_PROTOCOL.md）
 * 判据 C1-C4 在看结果前已冻结；本脚本只实测，不调阈值。
 * 边界：测经历连续性与记忆，不声称智能/生命/因果。
 */
const { LifeCore } = require('../impl/life_core.js');
const { readSlice } = require('../impl/life_run.js');

const tv = (p, q) => p.reduce((s, v, i) => s + Math.abs(v - q[i]), 0) / 2;
let pass = 0, fail = 0;
function check(id, name, cond, detail) {
  const tag = cond ? 'PASS' : 'FAIL';
  if (cond) pass++; else fail++;
  console.log(`${id} | ${tag} | ${name} | ${detail}`);
}

// ---------- C1：经历改变主体 ----------
// A 经历 E1；B 经历 E1+E2。同一探针 X 上比较预测。
const E1 = readSlice(0, 3000);
const E2 = readSlice(100000, 3000); // 完全不同的经历段
const probe = readSlice(500000, 64); // 独立探针
const A = new LifeCore({ seed: 13, interval: 4096 });
const B = new LifeCore({ seed: 13, interval: 4096 });
for (const b of E1) { A.step(b); B.step(b); }
for (const b of E2) B.step(b);
// 喂相同探针上下文后比较（不把探针后果喂进去）
for (let i = 0; i < probe.length - 1; i++) { A.step(probe[i]); B.step(probe[i]); }
const pA = A.predict(), pB = B.predict();
const d1 = tv(pA, pB);
check('C1', '经历改变主体（E1 vs E1+E2 预测不同）', d1 > 0,
  `TV=${d1.toFixed(6)} probeLen=${probe.length - 1} E1=${E1.length} E2=${E2.length}`);

// ---------- C2：长程依赖（超窗口） ----------
// 信号 S 在开头（特定字节序列），之后 20000 无关填充，探针末尾测 S 里的字节是否被记住。
const signalByte = 222; // 一个在自然中文里罕见的字节
const S = Buffer.from([signalByte, signalByte, signalByte]);
const filler = readSlice(200000, 20000);
const withS = Buffer.concat([S, filler]);
const withoutS = filler;
const tail = readSlice(600000, 32);
const Mwith = new LifeCore({ seed: 13, interval: 4096 });
const Mwithout = new LifeCore({ seed: 13, interval: 4096 });
for (const b of withS) Mwith.step(b);
for (const b of withoutS) Mwithout.step(b);
// 探针：给一段固定上下文后看 signalByte 的概率
const C = readSlice(700000, 16);
for (const b of C) { Mwith.step(b); Mwithout.step(b); }
const pWith = Mwith.predict()[signalByte];
const pWithout = Mwithout.predict()[signalByte];
check('C2', '长程依赖（20000 字节前的信号仍改变预测）', pWith > pWithout,
  `p_with=${pWith.toFixed(6)} p_without=${pWithout.toFixed(6)} gap=${(pWith - pWithout).toFixed(6)} signalAt=0 probeAfter=20000`);

// ---------- C3：无会话归零 ----------
// A 经历完整 E1+E2 后 snapshot→restore；B 全新初始化只喂最近 k 字节。
const snap = JSON.stringify(A.snapshot());
const restored = new LifeCore({ seed: 999, interval: 4096 }).restore(JSON.parse(snap));
const fresh = new LifeCore({ seed: 13, interval: 4096 });
const recent = readSlice(100000, 8);
for (const b of recent) fresh.step(b);
const pR = restored.predict(), pF = fresh.predict();
const d3 = tv(pR, pF);
check('C3', '续活 vs 重开不同（经历未被会话归零）', d3 > 0,
  `TV=${d3.toFixed(6)} restoredEvents=${restored.eventCount} freshEvents=${fresh.eventCount}`);

// ---------- C4：全经历精确保存 ----------
const N = 5000;
const coreC4 = new LifeCore({ seed: 13, interval: 4096 });
const seg = readSlice(0, N);
for (const b of seg) coreC4.step(b);
const exact = coreC4.trace.length === N && coreC4.trace[0].byte === seg[0] && coreC4.trace[N - 1].byte === seg[N - 1];
check('C4', '全经历精确保存（无 shift 丢弃）', exact,
  `traceLen=${coreC4.trace.length} N=${N} first=${coreC4.trace[0] && coreC4.trace[0].byte} last=${coreC4.trace[N - 1] && coreC4.trace[N - 1].byte}`);

console.log('---');
console.log(`汇总: ${pass} PASS / ${fail} FAIL`);
console.log('边界: 本验收只测经历连续性与记忆，不声称智能/生命/因果理解（CONTINUITY_PROTOCOL.md）。');
process.exitCode = fail === 0 ? 0 : 1;
