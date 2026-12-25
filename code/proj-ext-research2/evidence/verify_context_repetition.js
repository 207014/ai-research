'use strict';
const { readSlice, sha256 } = require('../impl/life_run.js');

const bytes = readSlice(0, 200000);
const rows = [];
for (let k = 1; k <= 4; k += 1) {
  const counts = new Map();
  for (let index = 0; index + k <= bytes.length; index += 1) {
    const key = bytes.subarray(index, index + k).toString('hex');
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  let repeatedContexts = 0;
  let repeatedTokens = 0;
  let singletonContexts = 0;
  for (const count of counts.values()) {
    if (count >= 2) {
      repeatedContexts += 1;
      repeatedTokens += count;
    } else {
      singletonContexts += 1;
    }
  }
  const total = bytes.length - k + 1;
  rows.push({
    k,
    totalContexts: total,
    distinctContexts: counts.size,
    singletonContexts,
    repeatedContexts,
    repeatedTokenCoverage: repeatedTokens / total,
    parameterCountByContract: 24 + 2 ** k,
    parameterCodeBits: 32 * (24 + 2 ** k),
  });
}
console.log(JSON.stringify({
  trainSha256: sha256(bytes),
  bytes: bytes.length,
  rows,
}, null, 2));
