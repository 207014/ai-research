'use strict';
/*
 * verify_bigram_baseline.js —— 主代理独立核验尺子（不依赖实现代理的代码）
 * 用途：对 D:\试验\real_world.txt 的固定前缀，独立计算 unigram/bigram 的留出 CE，
 *       用于交叉核验 life_acceptance.js 报的 bigram 基线是否算错。
 * 依据：FINAL_ARCHITECTURE.md:79 同前缀基线、:91 P1 门、:146 历史 bigram 4.0937（17.65M 事件）。
 * 本脚本只读语料，不改任何模型文件；数值为实测，不是结论。
 */
const fs = require('fs');
const crypto = require('crypto');

const CORPUS = 'D:/研究2/../试验/real_world.txt'; // 复用现成语料
const TRAIN_BYTES = Number(process.argv[2] || 200000);   // 训练前缀字节数（默认示例，非结论）
const HOLDOUT_BYTES = Number(process.argv[3] || 20000);  // 留出字节数（默认示例，非结论）
const LOG2 = Math.log2;

const fd = fs.openSync(CORPUS, 'r');
const buf = Buffer.alloc(TRAIN_BYTES + HOLDOUT_BYTES);
const n = fs.readSync(fd, buf, 0, buf.length, 0);
fs.closeSync(fd);
if (n < buf.length) throw new Error('语料不足：need ' + buf.length + ', got ' + n);

const sha = crypto.createHash('sha256').update(buf.subarray(0, n)).digest('hex');
const train = buf.subarray(0, TRAIN_BYTES);
const hold = buf.subarray(TRAIN_BYTES, TRAIN_BYTES + HOLDOUT_BYTES);

// unigram：训练前缀 256 计数 + Laplace-1
const uni = new Float64Array(256).fill(1);
for (let i = 0; i < train.length; i++) uni[train[i]]++;
const uniTotal = uni.reduce((a, b) => a + b, 0);

// bigram：训练前缀 256×256 计数 + Laplace-1，条件于前一字节
const bi = new Float64Array(256 * 256).fill(1);
for (let i = 1; i < train.length; i++) bi[train[i - 1] * 256 + train[i]]++;

function uniCE() {
  let s = 0;
  for (let i = 0; i < hold.length; i++) {
    const c = hold[i];
    s += -LOG2(uni[c] / uniTotal);
  }
  return s / hold.length;
}
function biCE() {
  let s = 0;
  for (let i = 1; i < hold.length; i++) {
    const prev = hold[i - 1], c = hold[i];
    const row = prev * 256;
    let rowSum = 0;
    for (let k = 0; k < 256; k++) rowSum += bi[row + k];
    s += -LOG2(bi[row + c] / rowSum);
  }
  return (hold.length > 1) ? s / (hold.length - 1) : NaN;
}

const r = {
  corpus: CORPUS,
  trainBytes: TRAIN_BYTES,
  holdoutBytes: HOLDOUT_BYTES,
  sha256_prefix: sha,
  unigramCE_bits_per_byte: Number(uniCE().toFixed(6)),
  bigramCE_bits_per_byte: Number(biCE().toFixed(6)),
  P1_gate: 'model CE <= bigram - 0.50',
  note: '历史 17.65M 事件 bigram=4.0937 [FINAL_ARCHITECTURE.md:146]；本脚本前缀较小，数值会不同，用于同前缀交叉核验'
};
console.log(JSON.stringify(r, null, 2));
