'use strict';
/**
 * CPC-1 最小主体预注册验收（判据在 IMPLEMENT_PLAN.md 第五节冻结）
 * 测量硬门：留出不学习；A3 前后同评分路径；运行前后源码/Node/数据哈希绑定。
 * 边界：本主体无 do 干预/反事实能力，不声称因果理解、生命或 通用智能。
 */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { LifeCore } = require('./life_core.js');
const { readSlice, sha256 } = require('./life_run.js');

const TRAIN = 200000;
const HOLD = 20000;
const LOG2 = Math.log2;
const SOURCE_FILES = ['life_core.js', 'life_run.js', 'life_acceptance.js'];

function fileSha256(file) {
  return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
}

function sourceHashes() {
  return Object.fromEntries(SOURCE_FILES.map(name => [name, fileSha256(path.join(__dirname, name))]));
}

function evaluateWithoutLearning(core, bytes, initialContext = []) {
  const context = Array.from(initialContext).slice(-core.opts.maxK);
  let total = 0;
  for (const byte of bytes) {
    const probability = core._read(context);
    total -= LOG2(Math.max(probability[byte], 1e-300));
    context.push(byte);
    if (context.length > core.opts.maxK) context.shift();
  }
  return total / bytes.length;
}

function baselines(trainBuf, holdBuf) {
  const uni = new Float64Array(256).fill(1);
  for (const b of trainBuf) uni[b]++;
  const uniTotal = uni.reduce((a, b) => a + b, 0);
  const bi = new Float64Array(256 * 256).fill(1);
  for (let i = 1; i < trainBuf.length; i++) bi[trainBuf[i - 1] * 256 + trainBuf[i]] += 1;
  let uniCE = 0, biCE = 0;
  for (const b of holdBuf) uniCE += -LOG2(uni[b] / uniTotal);
  for (let i = 1; i < holdBuf.length; i++) {
    const row = holdBuf[i - 1] * 256;
    let rowTotal = 0;
    for (let symbol = 0; symbol < 256; symbol += 1) rowTotal += bi[row + symbol];
    biCE += -LOG2(bi[row + holdBuf[i]] / rowTotal);
  }
  return { uni: uniCE / holdBuf.length, bi: biCE / (holdBuf.length - 1) };
}

const startedAt = new Date().toISOString();
const hashesBefore = sourceHashes();
const nodeVersion = process.version;
const executable = process.execPath;
const platform = process.platform;
const results = [];
let pass = 0, fail = 0;
function check(id, name, cond, detail) {
  const tag = cond ? 'PASS' : 'FAIL';
  if (cond) pass += 1; else fail += 1;
  const row = { id, name, status: tag, detail };
  results.push(row);
  console.log(`${id} | ${tag} | ${name} | ${detail}`);
}

const trainBuf = readSlice(0, TRAIN);
const holdBuf = readSlice(TRAIN, HOLD);
const trainSha = sha256(trainBuf);
const holdSha = sha256(holdBuf);
const seal = sha256(Buffer.concat([trainBuf, holdBuf]));
const base = baselines(trainBuf, holdBuf);

// A1: 留出只评分，不 step、不回写历史或参数。
const core = new LifeCore({ seed: 13, interval: 4096 });
for (const byte of trainBuf) core.step(byte);
const modelCE = evaluateWithoutLearning(core, holdBuf, trainBuf.slice(-core.opts.maxK));
const gate = base.bi - 0.50;
check('A1', '文本留出 CE ≤ 同前缀 bigram − 0.50（留出不学习）',
  modelCE <= gate,
  `model=${modelCE.toFixed(6)} bigram=${base.bi.toFixed(6)} gate=${gate.toFixed(6)} unigram=${base.uni.toFixed(6)} trainSha=${trainSha.slice(0, 16)} holdSha=${holdSha.slice(0, 16)}`);

// A2: 结构增长真实发生。
const stats = core.stats();
check('A2', '至少 1 次 MDL 严格下降提交',
  stats.commits >= 1,
  `commits=${stats.commits} layers=[${stats.layers.join(',')}] rejected=${stats.rejected}`);

// A3: 新旧评分都用同一无学习路径。
const oldBuf = readSlice(0, 20000);
const newBuf = readSlice(20000, 20000);
const oldSha = sha256(oldBuf);
const newSha = sha256(newBuf);
const retention = new LifeCore({ seed: 13, interval: 4096 });
for (const byte of oldBuf) retention.step(byte);
const oldCEbefore = evaluateWithoutLearning(retention, oldBuf, []);
for (const byte of newBuf) retention.step(byte);
const oldCEafter = evaluateWithoutLearning(retention, oldBuf, []);
const regression = oldCEafter - oldCEbefore;
check('A3', '旧前缀 NLL 退化 ≤ 0.3 bits/byte（同评分路径）',
  regression <= 0.3,
  `before=${oldCEbefore.toFixed(6)} after=${oldCEafter.toFixed(6)} regression=${regression.toFixed(6)} oldSha=${oldSha.slice(0, 16)} newSha=${newSha.slice(0, 16)}`);

// A4: 内存 snapshot 恢复＋逐位续训一致（不冒充文件 checkpoint）。
const ckptCore = new LifeCore({ seed: 7, interval: 4096 });
for (let index = 0; index < 5000; index += 1) ckptCore.step(trainBuf[index]);
const snapshot = JSON.parse(JSON.stringify(ckptCore.snapshot()));
const snapshotSha = sha256(JSON.stringify(snapshot));
const restored = new LifeCore({ seed: 999, interval: 4096 }).restore(snapshot);
const identical = JSON.stringify(restored.snapshot()) === JSON.stringify(snapshot);
const twin = new LifeCore({ seed: 7, interval: 4096 });
for (let index = 0; index < 5000; index += 1) twin.step(trainBuf[index]);
const sequenceA = [], sequenceB = [];
for (let index = 5000; index < 5100; index += 1) {
  sequenceA.push(twin.step(trainBuf[index]).nll);
  sequenceB.push(restored.step(trainBuf[index]).nll);
}
const sequenceEqual = sequenceA.every((value, index) => Math.abs(value - sequenceB[index]) < 1e-12);
check('A4', '内存 snapshot 恢复＋逐位续训一致',
  identical && sequenceEqual,
  `snapshot_equal=${identical} sequence_equal=${sequenceEqual} compared=${sequenceA.length} snapshotSha=${snapshotSha.slice(0, 16)}`);

// A5: trace 下标严格等于事件序号；不是弱的 t<eventCount。
const traceExact = core.trace.length === core.eventCount
  && core.trace.every((event, index) => event.t === index);
check('A5', '单流 trace 与事件序号严格一致',
  traceExact,
  `traceLen=${core.trace.length} eventCount=${core.eventCount} exactIndices=${traceExact}`);

// A6: 不声称因果/生命/通用智能。
const sourceText = SOURCE_FILES.map(name => fs.readFileSync(path.join(__dirname, name), 'utf8')).join('\n');
// 修假阳性：A6 只检测被验收的主体源码，不检测验收脚本自身（自身的正则字符串会自我匹配）。
const subjectText = ['life_core.js', 'life_run.js']
  .map(name => fs.readFileSync(path.join(__dirname, name), 'utf8')).join('\n');
const noCausalClaim = !/声称因果理解已实现|已实现因果|通用智能已实现/.test(subjectText);
const hasDoInterface = /\bdo\s*\(/.test(sourceText);
check('A6', '不声称因果理解/生命/通用智能',
  noCausalClaim,
  `noCausalClaim=${noCausalClaim} hasDoInterface=${hasDoInterface}`);

// A0: 运行期间源码不得变化。
const hashesAfter = sourceHashes();
const sourceStable = SOURCE_FILES.every(name => hashesBefore[name] === hashesAfter[name]);
check('A0', '运行期间源码哈希稳定',
  sourceStable,
  sourceStable ? 'all source hashes unchanged' : JSON.stringify({ before: hashesBefore, after: hashesAfter }));

const finishedAt = new Date().toISOString();
const decision = !sourceStable ? 'INVALID' : (fail === 0 ? 'ACCEPT' : 'REJECT');
console.log('---');
console.log(`汇总: ${pass} PASS / ${fail} FAIL | decision=${decision}`);
console.log('边界声明: 留出不学习；本主体无 do 干预/反事实能力，不声称因果理解/生命/通用智能。');
console.log(JSON.stringify({
  decision,
  startedAt,
  finishedAt,
  nodeVersion,
  executable,
  platform,
  sourceHashesBefore: hashesBefore,
  sourceHashesAfter: hashesAfter,
  sourceStable,
  data: { trainSha256: trainSha, holdSha256: holdSha, sealSha256: seal, oldSha256: oldSha, newSha256: newSha },
  metrics: { modelCE, bigramCE: base.bi, unigramCE: base.uni, gate, commits: stats.commits, layers: stats.layers, oldCEbefore, oldCEafter, regression },
  results,
}, null, 2));
process.exitCode = sourceStable && fail === 0 ? 0 : 1;
