'use strict';
/**
 * learner_acceptance.js — 可学绑定主体的真实语料验收（A1/A7）
 * 判据冻结于 IMPLEMENT_PLAN.md 第五节 + spec/09 §5；不调参续命。
 */
const { LifeLearner } = require('./life_learner.js');
const { readSlice } = require('./life_run.js');

const LOG2 = Math.log2;
const TRAIN = Number(process.argv[2] || 20000);
const HOLD = 2000;

function baselines(train, hold) {
  const uni = new Float64Array(256).fill(1);
  for (const b of train) uni[b]++;
  const ut = uni.reduce((a, b) => a + b, 0);
  const bi = new Float64Array(256 * 256).fill(1);
  for (let i = 1; i < train.length; i++) bi[train[i - 1] * 256 + train[i]]++;
  let u = 0, bl = 0;
  for (const b of hold) u += -LOG2(uni[b] / ut);
  for (let i = 1; i < hold.length; i++) { const row = hold[i - 1] * 256; let rs = 0; for (let k = 0; k < 256; k++) rs += bi[row + k]; bl += -LOG2(bi[row + hold[i]] / rs); }
  return { uni: u / hold.length, bigram: bl / (hold.length - 1) };
}

const train = readSlice(0, TRAIN);
const hold = readSlice(TRAIN, HOLD);
const base = baselines(train, hold);

const learner = new LifeLearner({ seed: 13, lr: 0.05 });
// 训练：自监督，每步用前 CTX 字节预测下一字节
for (let i = 3; i < train.length; i++) {
  const ctx = [train[i - 3], train[i - 2], train[i - 1]];
  learner.step(ctx, train[i]);
}
// A1：留出 prequential（不学习）
let nll = 0;
for (let i = 3; i < hold.length; i++) {
  const p = learner.predict([hold[i - 3], hold[i - 2], hold[i - 1]]);
  nll += -LOG2(Math.max(p[hold[i]], 1e-12));
}
const modelCE = nll / (hold.length - 3);
const gate = base.bigram - 0.50;
const a1 = modelCE <= gate;

// A7：未见组合——用受控探针（复用 v2 结论，真实字节流的"未见组合"另测）
// 这里先报训练/留出 CE，A7 用 evidence/verify_bilinear_binding_v2.js 的结果引用。
console.log(JSON.stringify({
  trainBytes: TRAIN, holdBytes: HOLD,
  unigramCE: +base.uni.toFixed(6),
  bigramCE: +base.bigram.toFixed(6),
  modelCE: +modelCE.toFixed(6),
  gate: +gate.toFixed(6),
  A1: a1 ? 'PASS' : 'FAIL',
  A7_reference: 'evidence/verify_bilinear_binding_v2.js PASS（受控 XOR3，非真实语料）',
  boundary: '无 do/反事实，不声称因果理解/生命/通用智能；不调参续命'
}, null, 2));
process.exitCode = a1 ? 0 : 1;
