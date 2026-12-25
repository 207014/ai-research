'use strict';
const { LifeCore } = require('../impl/life_core.js');
const { readSlice, sha256 } = require('../impl/life_run.js');

function evaluateWithoutLearning(core, bytes, initialContext = []) {
  const context = Array.from(initialContext).slice(-core.opts.maxK);
  let total = 0;
  for (const byte of bytes) {
    const probability = core._read(context);
    total -= Math.log2(Math.max(probability[byte], 1e-300));
    context.push(byte);
    if (context.length > core.opts.maxK) context.shift();
  }
  return total / bytes.length;
}

function bigram(train, hold) {
  const counts = new Float64Array(256 * 256).fill(1);
  for (let index = 1; index < train.length; index += 1) {
    counts[train[index - 1] * 256 + train[index]] += 1;
  }
  let total = 0;
  for (let index = 1; index < hold.length; index += 1) {
    const row = hold[index - 1] * 256;
    let denominator = 0;
    for (let symbol = 0; symbol < 256; symbol += 1) denominator += counts[row + symbol];
    total -= Math.log2(counts[row + hold[index]] / denominator);
  }
  return total / (hold.length - 1);
}

const train = readSlice(0, 200000);
const hold = readSlice(200000, 20000);
const core = new LifeCore({ seed: 13, interval: 4096 });
for (const byte of train) core.step(byte);
const model = evaluateWithoutLearning(core, hold, train.slice(-core.opts.maxK));
const baseline = bigram(train, hold);

const old = readSlice(0, 20000);
const next = readSlice(20000, 20000);
const retention = new LifeCore({ seed: 13, interval: 4096 });
for (const byte of old) retention.step(byte);
const before = evaluateWithoutLearning(retention, old, []);
for (const byte of next) retention.step(byte);
const after = evaluateWithoutLearning(retention, old, []);

console.log(JSON.stringify({
  source: 'life_core.js',
  trainSha256: sha256(train),
  holdSha256: sha256(hold),
  modelCE: model,
  bigramCE: baseline,
  gate: baseline - 0.5,
  A1: model <= baseline - 0.5,
  commits: core.stats().commits,
  layers: core.stats().layers,
  retentionBefore: before,
  retentionAfter: after,
  retentionDelta: after - before,
  A3: after - before <= 0.3,
}, null, 2));
