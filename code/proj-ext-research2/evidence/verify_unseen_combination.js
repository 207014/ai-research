'use strict';
/*
 * verify_unseen_combination.js — A7 未见组合泛化测试（目标要求的第三项验收）
 * 判据来源：IMPLEMENT_PLAN.md:44（看结果前冻结）、spec/05:24（编译器闭包）、
 *           原文数学规格:4218-4223、CAUSAL_CORE.md:278（停止条件）。
 * 判据：模型对未见组合的预测须靠结构而非记忆；若只记住训练见过的组合 → FAIL。
 * 设计：entity(4) × relation(2)，后果 = (entity+relation) mod 2（可学习的 XOR 式规则）。
 *       训练留一个未见组合 (B,r2)，测模型在该组合上的预测。
 * 边界：这不是真实语料，是受控探针；只测"未见组合是否靠结构"，不测其他能力。
 */
const { LifeCore } = require('../impl/life_core.js');

const E = 4, R = 2;
const sym = (e, r) => 10 + e * R + r;
const OUT = x => 20 + x;
const rule = (e, r) => (e + r) % 2;

const train = [], held = { e: 1, r: 1 };
for (let e = 0; e < E; e++) for (let r = 0; r < R; r++) {
  if (e === held.e && r === held.r) continue;
  train.push(sym(e, r), OUT(rule(e, r)));
}

const core = new LifeCore({ seed: 13, interval: 4096 });
for (let rep = 0; rep < 50; rep++) for (const s of train) core.step(s);
core.step(sym(held.e, held.r));
const p = core.predict();
const trueOut = OUT(rule(held.e, held.r));
const pred = p.indexOf(Math.max(...p));
const pTrue = p[trueOut], pPred = Math.max(...p);
const correct = pred === trueOut;

console.log(JSON.stringify({
  heldout: `entity=${held.e} relation=${held.r}`,
  trueOutcome: trueOut,
  predictedSymbol: pred,
  p_true: +pTrue.toFixed(6),
  p_max: +pPred.toFixed(6),
  correct,
  verdict: correct
    ? 'PASS: 未见组合预测靠结构'
    : 'FAIL: 未见组合预测错误 → 只记住训练组合，触发 CAUSAL_CORE.md:278 停止条件',
  stats: core.stats()
}, null, 2));
process.exitCode = correct ? 0 : 1;
