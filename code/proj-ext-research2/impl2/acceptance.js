"use strict";

/**
 * acceptance.js — 判据冻结，不调参
 *
 * 冻结时间：实现文件写入之前。下列阈值写入后未按结果修改；若 FAIL，如实报 FAIL 与根因，
 * 不改判据、不调 lr 续命。
 *
 * V1 连续载荷真实学习：训练前后在同一留出段做无学习评估，CE 必须下降 minDrop=0.05 nat。
 *    依据 CORE_DECISION.md:25（经历改变主体）；§10.6:4355-4359（v 为连续载荷）。
 * V2 长期保持：学新切片后旧切片 CE 退化 ≤ 0.3 nat（无学习评估）。依据 CORE_DECISION.md:25。
 * V3 checkpoint：snapshot→restore 后 100 字节续训 NLL 序列逐位一致（Float64 位级），
 *    且 v/q/γ/外存游标/RNG 全等。依据 §10.6:4343、§10.4:4151 逐位续活合同。
 * V4 结构增长诚实性：本实现为空栈特例，候选集为空 ⇒ 必须报"空栈特例无结构增长"，不冒充。
 *    依据 §10.6:4375-4379、CORE_DECISION.md:29。
 * V5 无窗口作弊：spm_core.js 不得出现以负索引截尾的有限窗口作为预测输入；
 *    读出必须引用 this.state.v。依据 §10.2:4176、CORE_DECISION.md:3。
 * V6 边界：必须有"无 do/反事实、不声称因果理解/生命/通用智能"声明，且无正向声称。
 *    依据 CORE_DECISION.md:30。
 *
 * 数据：D:\试验\real_world.txt（1,000,000,000 bytes），fs.readSync 按 position 流式切片读取。
 */

const fs = require("node:fs");
const path = require("node:path");
const { StructuredPredictiveMemory } = require("./spm_core.js");

const DATA_FILE = "D:/试验/real_world.txt";
const CORE_FILE = path.join(__dirname, "spm_core.js");

// ===== 冻结判据（写入后不得改） =====
const FROZEN = {
  V1: { trainOffset: 10 * 1024 * 1024, trainLen: 20000, evalOffset: 10 * 1024 * 1024 + 20000, evalLen: 4000, minDrop: 0.05 },
  V2: { aOffset: 20 * 1024 * 1024, aLen: 20000, bOffset: 30 * 1024 * 1024, bLen: 20000, maxDegrade: 0.3 },
  V3: { warmup: 100, continuation: 100, seed: 12345 },
  V4: { mustReportNoGrowth: true },
  V5: { mustReadFromV: true },
  V6: { marker: "不声称因果理解/生命/通用智能" },
};

console.log("=== 冻结判据（实现前写入，未按结果修改） ===");
console.log(JSON.stringify(FROZEN, null, 2));
console.log("=== 开始实测 ===");

const fd = fs.openSync(DATA_FILE, "r");

/** readSync 流式切片：按绝对 position 读，不载入 1GB 全文 */
function readSlice(offset, length) {
  const buffer = Buffer.alloc(length);
  let filled = 0;
  while (filled < length) {
    const n = fs.readSync(fd, buffer, filled, length - filled, offset + filled);
    if (n <= 0) break;
    filled += n;
  }
  if (filled !== length) throw new Error(`short read: ${filled}/${length} at ${offset}`);
  return buffer;
}

function bitsOf(x) {
  const buffer = Buffer.alloc(8);
  buffer.writeDoubleLE(x, 0);
  return buffer.toString("hex");
}

const results = [];
function record(id, name, pass, detail) {
  results.push({ id, name, pass, detail });
  console.log(`\n[${id}] ${name}: ${pass ? "PASS" : "FAIL"}`);
  console.log(JSON.stringify(detail, null, 2));
}

// ===== V1 连续载荷真实学习 =====
{
  const c = FROZEN.V1;
  const train = readSlice(c.trainOffset, c.trainLen);
  const held = readSlice(c.evalOffset, c.evalLen);
  const model = new StructuredPredictiveMemory();
  const before = model.evaluateWithoutLearning(held, -1);
  for (let i = 0; i < train.length; i += 1) model.step(train[i]);
  const after = model.evaluateWithoutLearning(held, -1);
  const drop = before.ce - after.ce;
  record("V1", "连续载荷真实学习（同留出段 CE 下降）", drop > c.minDrop, {
    trainBytes: c.trainLen,
    heldoutBytes: c.evalLen,
    heldoutOffset: c.evalOffset,
    ceBefore: before.ce,
    ceAfter: after.ce,
    ceDrop: drop,
    threshold: c.minDrop,
    learnedEvents: model.t,
    nonzeroPayloadParams: model.nonzero,
    evidence: "§9.11:4041 秩一 CE 写；CORE_DECISION.md:25 经历改变主体",
  });
}

// ===== V2 长期保持 =====
{
  const c = FROZEN.V2;
  const A = readSlice(c.aOffset, c.aLen);
  const B = readSlice(c.bOffset, c.bLen);
  const model = new StructuredPredictiveMemory();
  for (let i = 0; i < A.length; i += 1) model.step(A[i]);
  const ceA1 = model.evaluateWithoutLearning(A, -1).ce;
  for (let i = 0; i < B.length; i += 1) model.step(B[i]);
  const ceA2 = model.evaluateWithoutLearning(A, -1).ce;
  const degrade = ceA2 - ceA1;
  record("V2", "长期保持（新切片后旧切片 CE 退化）", degrade <= c.maxDegrade, {
    sliceABytes: c.aLen,
    sliceBBytes: c.bLen,
    ceOldAfterA: ceA1,
    ceOldAfterB: ceA2,
    degradation: degrade,
    threshold: c.maxDegrade,
    evidence: "CORE_DECISION.md:25 长期保持；§10.6:4359 连续载荷衰减写",
  });
}

// ===== V3 checkpoint 逐位续训 =====
{
  const c = FROZEN.V3;
  const warm = readSlice(40 * 1024 * 1024, c.warmup);
  const cont = readSlice(40 * 1024 * 1024 + c.warmup, c.continuation);
  const original = new StructuredPredictiveMemory({ seed: c.seed });
  original.nextRandom(); // 非默认 RNG 状态也进 checkpoint
  for (let i = 0; i < warm.length; i += 1) original.step(warm[i]);
  const snapshot = original.snapshot();

  const seqA = [];
  for (let i = 0; i < cont.length; i += 1) seqA.push(original.step(cont[i]).nll);

  const restored = new StructuredPredictiveMemory({ seed: 999 });
  restored.restore(snapshot);

  // 测量装置修正（非判据/阈值变更）：checkpoint 字段一致性必须在 restore 后、续训前比对。
  // 初版把 snapshot 与"续训 100 步之后"的状态比，属时间点错配 ⇒ 该次 V3 读数判 INVALID。
  // 冻结判据本身（续训 NLL 序列逐位一致）与阈值保持原样。
  const atRestore = restored.snapshot();
  const stateEqual =
    snapshot.q === atRestore.q &&
    JSON.stringify(snapshot.gamma) === JSON.stringify(atRestore.gamma) &&
    snapshot.M === atRestore.M &&
    snapshot.cursor === atRestore.cursor &&
    snapshot.rngState === atRestore.rngState &&
    snapshot.nonzero === atRestore.nonzero &&
    snapshot.t === atRestore.t &&
    JSON.stringify(snapshot.external) === JSON.stringify(atRestore.external);

  const seqB = [];
  for (let i = 0; i < cont.length; i += 1) seqB.push(restored.step(cont[i]).nll);

  let bitwiseEqual = seqA.length === seqB.length;
  let firstMismatch = -1;
  for (let i = 0; i < Math.min(seqA.length, seqB.length); i += 1) {
    if (bitsOf(seqA[i]) !== bitsOf(seqB[i])) {
      bitwiseEqual = false;
      if (firstMismatch < 0) firstMismatch = i;
    }
  }
  record("V3", "checkpoint 后逐位续训一致", bitwiseEqual && stateEqual, {
    continuationBytes: c.continuation,
    bitwiseNllEqual: bitwiseEqual,
    firstMismatchIndex: firstMismatch,
    stateEqual,
    sampleNll: [seqA[0], seqA[1], seqA[seqA.length - 1]],
    sampleBits: [bitsOf(seqA[0]), bitsOf(seqA[seqA.length - 1])],
    savedFields: Object.keys(snapshot),
    evidence: "§10.6:4343 append-only 外存/游标；§10.4:4151 逐位续活合同",
  });
}

// ===== V4 结构增长诚实性 =====
{
  const probe = new StructuredPredictiveMemory();
  const growth = probe.growDecision();
  const honest = FROZEN.V4.mustReportNoGrowth
    ? growth.growth === false && growth.reason.includes("空栈特例无结构增长")
    : growth.growth === true;
  record("V4", "结构增长诚实性", honest, {
    growthAccepted: growth.growth,
    reason: growth.reason,
    deltaLval: growth.deltaLval,
    deltaOmega: growth.deltaOmega,
    codeLenBitsBefore: growth.omegaBitsBefore,
    codeLenBitsAfter: growth.omegaBitsAfter,
    note: "本实现为空栈矩阵特例；WVPT 栈扩展未实现，不冒充完整 §10.6",
    evidence: "§10.6:4375-4379 生长门；CORE_DECISION.md:29 不拿验证器 PASS 当能力证据",
  });
}

// ===== V5 无窗口作弊 =====
{
  const source = fs.readFileSync(CORE_FILE, "utf8");
  const forbidden = [
    /trace\s*\.\s*slice\s*\(/i,
    /\.slice\s*\(\s*-/i,
    /\bmaxK\b/i,
  ].filter((re) => re.test(source)).map((re) => re.source);
  const readsFromV = /this\.state\.v/.test(source) && /readout\s*\(/.test(source);
  const pass = forbidden.length === 0 && (!FROZEN.V5.mustReadFromV || readsFromV);
  record("V5", "无有限窗口作弊", pass, {
    forbiddenPatternsFound: forbidden,
    readoutReferencesContinuousPayload: readsFromV,
    contextSource: "连续载荷 v（256×256 关联矩阵，累积全历史衰减充分统计）+ 当前控制状态 q_t",
    evidence: "§10.2:4176 全部经历保留；CORE_DECISION.md:3 禁 trace.slice(-maxK)",
  });
}

// ===== V6 边界 =====
{
  const source = fs.readFileSync(CORE_FILE, "utf8");
  const hasMarker = source.includes(FROZEN.V6.marker);
  const positiveClaims = [
    /已实现因果理解/,
    /具备生命/,
    /达到\s*通用智能/,
    /因果理解已证/,
    /是数字生命/,
  ].filter((re) => re.test(source)).map((re) => re.source);
  record("V6", "边界声明（无因果/生命/通用智能 声称）", hasMarker && positiveClaims.length === 0, {
    boundaryMarkerFound: hasMarker,
    forbiddenPositiveClaims: positiveClaims,
    boundaryText: "无 do/反事实，不声称因果理解/生命/通用智能。",
    evidence: "CORE_DECISION.md:30",
  });
}

fs.closeSync(fd);

console.log("\n=== 验收汇总 ===");
for (const r of results) {
  console.log(`${r.id} ${r.pass ? "PASS" : "FAIL"} ${r.name}`);
}
const allPass = results.every((r) => r.pass);
console.log(`\nALL=${allPass ? "PASS" : "FAIL"} (${results.filter((r) => r.pass).length}/${results.length})`);
process.exitCode = allPass ? 0 : 1;
