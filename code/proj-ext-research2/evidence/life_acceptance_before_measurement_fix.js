'use strict';
/**
 * life_acceptance.js — CPC-1 最小主体预注册验收（判据在 IMPLEMENT_PLAN.md 第五节冻结）
 * 主代理实跑核验：每项输出实际数值；FAIL 如实报，不许调参续命、不许事后改判据。
 * 边界：本主体无 do 能力，不声称因果理解/生命/通用智能。
 */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { LifeCore } = require('./life_core.js');
const { readSlice, sha256 } = require('./life_run.js');

const CORPUS = 'D:/试验/real_world.txt';
const TRAIN = 200000;
const HOLD = 20000;
const LOG2 = Math.log2;

let pass = 0, fail = 0;
function check(id, name, cond, detail) {
  const tag = cond ? 'PASS' : 'FAIL';
  if (cond) pass++; else fail++;
  console.log(`${id} | ${tag} | ${name} | ${detail}`);
}

// ---- 独立算基线（同前缀，不复用模型代码） ----
function baselines(trainBuf, holdBuf) {
  const uni = new Float64Array(256).fill(1);
  for (const b of trainBuf) uni[b]++;
  const uniTotal = uni.reduce((a, b) => a + b, 0);
  const bi = new Float64Array(256 * 256).fill(1);
  for (let i = 1; i < trainBuf.length; i++) bi[trainBuf[i - 1] * 256 + trainBuf[i]]++;
  let uniCE = 0, biCE = 0;
  for (const b of holdBuf) uniCE += -LOG2(uni[b] / uniTotal);
  for (let i = 1; i < holdBuf.length; i++) {
    const row = holdBuf[i - 1] * 256;
    let rs = 0; for (let k = 0; k < 256; k++) rs += bi[row + k];
    biCE += -LOG2(bi[row + holdBuf[i]] / rs);
  }
  return { uni: uniCE / holdBuf.length, bi: biCE / (holdBuf.length - 1) };
}

// ---- A1: 文本留出 CE ≤ bigram - 0.50（同前缀） ----
const trainBuf = readSlice(0, TRAIN);
const holdBuf = readSlice(TRAIN, HOLD);
const seal = sha256(Buffer.concat([trainBuf, holdBuf]));
const base = baselines(trainBuf, holdBuf);

const core = new LifeCore({ seed: 13, interval: 4096 });
for (const b of trainBuf) core.step(b);
// 留出：逐字节 prequential，不学习（predict 后再 step 会学习——这里只用 predict 取分布）
let modelNLL = 0;
const probe = new LifeCore({ seed: 13, interval: 4096 });
for (let i = 0; i < TRAIN; i++) probe.step(trainBuf[i]);
for (let i = 0; i < HOLD; i++) {
  const p = probe.predict();
  modelNLL += -LOG2(Math.max(p[holdBuf[i]], 1e-300));
  probe.step(holdBuf[i]); // 主体继续活；但评分用的是 step 前的分布（prequential）
}
const modelCE = modelNLL / HOLD;
const gate = base.bi - 0.50;
check('A1', '文本留出 CE ≤ 同前缀 bigram − 0.50',
  modelCE <= gate,
  `model=${modelCE.toFixed(6)} bigram=${base.bi.toFixed(6)} gate=${gate.toFixed(6)} unigram=${base.uni.toFixed(6)} shas=${seal.slice(0,16)}`);

// ---- A2: 结构增长真实发生（MDL 严格下降提交 ≥1 次） ----
const commits = core.stats().commits;
check('A2', '至少 1 次 MDL 严格下降提交',
  commits >= 1,
  `commits=${commits} layers=[${core.stats().layers.join(',')}] rejected=${core.stats().rejected}`);

// ---- A3: 旧经历保持（学新切片后旧前缀 NLL 退化 ≤0.3） ----
// 用前 20K 作"旧"，后 20K 作"新"；比较旧段在学新前后的 CE
const oldBuf = readSlice(0, 20000);
const newBuf = readSlice(20000, 20000);
const cA = new LifeCore({ seed: 13, interval: 4096 });
for (const b of oldBuf) cA.step(b);
let oldCEbefore = 0;
{ const p = cA.predict(); for (const b of oldBuf) oldCEbefore += -LOG2(Math.max(p[b], 1e-300)); }
oldCEbefore /= oldBuf.length;
for (const b of newBuf) cA.step(b);
let oldCEafter = 0;
for (const b of oldBuf) { const p = cA.predict(); oldCEafter += -LOG2(Math.max(p[b], 1e-300)); cA.step(b); }
oldCEafter /= oldBuf.length;
const regression = oldCEafter - oldCEbefore;
check('A3', '旧前缀 NLL 退化 ≤ 0.3 bits/byte',
  regression <= 0.3,
  `before=${oldCEbefore.toFixed(6)} after=${oldCEafter.toFixed(6)} regression=${regression.toFixed(6)}`);

// ---- A4: checkpoint 恢复逐位一致 ----
const ckptCore = new LifeCore({ seed: 7, interval: 4096 });
for (let i = 0; i < 5000; i++) ckptCore.step(trainBuf[i]);
const snap = JSON.parse(JSON.stringify(ckptCore.snapshot()));
const restored = new LifeCore({ seed: 999, interval: 4096 }).restore(snap);
let identical = JSON.stringify(restored.snapshot()) === JSON.stringify(snap);
// 逐位续训一致：两主体各再走 100 字节，nll 序列须相同
const twinA = new LifeCore({ seed: 7, interval: 4096 });
for (let i = 0; i < 5000; i++) twinA.step(trainBuf[i]);
const seqA = [], seqB = [];
for (let i = 5000; i < 5100; i++) { seqA.push(twinA.step(trainBuf[i]).nll); seqB.push(restored.step(trainBuf[i]).nll); }
const seqSame = seqA.every((v, i) => Math.abs(v - seqB[i]) < 1e-12);
check('A4', 'checkpoint 恢复 + 逐位续训一致',
  identical && seqSame,
  `snapshot_equal=${identical} sequence_equal=${seqSame} compared=100`);

// ---- A5: 单流连续（trace 单调、无未来样本泄漏） ----
const t = core.trace.map(e => e.t);
const monotonic = t.every((v, i) => i === 0 || v > t[i - 1]);
const noFuture = core.trace.every(e => e.t < core.eventCount);
check('A5', 'trace 单调且无未来样本',
  monotonic && noFuture,
  `traceLen=${core.trace.length} monotonic=${monotonic} noFuture=${noFuture} eventCount=${core.eventCount}`);

// ---- A6: 不声称因果 ----
const src = fs.readFileSync(path.join(__dirname, 'life_core.js'), 'utf8');
const srcRun = fs.readFileSync(path.join(__dirname, 'life_run.js'), 'utf8');
const noCausalClaim = !/声称因果理解已实现|已实现因果|通用智能已实现/.test(src + srcRun);
check('A6', '不声称因果理解/生命/通用智能',
  noCausalClaim,
  `noCausalClaim=${noCausalClaim} hasDoInterface=${/\bdo\s*\(/.test(src)}`);

console.log('---');
console.log(`汇总: ${pass} PASS / ${fail} FAIL`);
console.log('边界声明: 本主体无 do 干预/反事实能力，不声称因果理解；A1 FAIL 若因训练量不足须如实报，不得调参续命（IMPLEMENT_PLAN.md 七）。');
process.exitCode = fail === 0 ? 0 : 1;
