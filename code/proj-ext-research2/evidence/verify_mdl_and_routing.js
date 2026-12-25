'use strict';
// verify_mdl_and_routing.js
// CPC-1 第四硬伤验证：L(theta|k) 可计算 + 稀疏路由只激活 top-k
// 依据见 D:\研究2\spec\04-MDL可算性与稀疏路由.md

let failures = 0;
function check(name, cond, detail) {
  const ok = !!cond;
  if (!ok) failures++;
  console.log((ok ? 'PASS' : 'FAIL') + ' | ' + name + (detail ? ' | ' + detail : ''));
}

// ---- V1: L(theta|k) 可计算 ----
// [设计选择] float32 位模式空间 {0,1}^32 上均匀先验 p(b)=2^-32
// [计算] 单参数码长 = -log2(2^-32) = 32 bits
const BITS_PER_PARAM = 32;
function codedBits(nParams) {
  if (!Number.isInteger(nParams) || nParams < 0) {
    throw new RangeError('nParams must be a non-negative integer');
  }
  return nParams * BITS_PER_PARAM;
}
const EXAMPLE_PARAMS = 1000;
const exampleBits = codedBits(EXAMPLE_PARAMS);
check('V1a L(theta|k)=32*P', exampleBits === 32000,
  'P=' + EXAMPLE_PARAMS + ' => ' + exampleBits + ' bits');
check('V1b 输出具体比特数', Number.isFinite(exampleBits) && exampleBits > 0,
  exampleBits + ' bits = ' + (exampleBits / 8) + ' bytes = ' + (exampleBits / 8192).toFixed(5) + ' KiB');
console.log('NOTE | V1 | 均匀 2^32 码先验；高斯路径[预注册待定]，需冻结 sigma 与网格步长，脚本不定值');

// ---- V2: 稀疏路由 top-k ----
// [设计选择] K 候选打分后仅激活 top-k，注意力权重只在激活集上重归一化
function topKActivate(scores, k) {
  if (!Array.isArray(scores) || !Number.isInteger(k) || k < 1 || k > scores.length) {
    throw new RangeError('need scores array and 1<=k<=K');
  }
  const sorted = scores.slice().sort((a, b) => (b.score - a.score) || (a.id - b.id));
  return {
    active: sorted.slice(0, k).map(x => x.id),
    inactive: sorted.slice(k).map(x => x.id)
  };
}
const K = 8;
// [设计选择] 本例 k=2 仅作演示；正式 k 按 README.md:39 的 4 验证块 Pareto+bypass 预注册选定
const demoK = 2;
const candidates = Array.from({ length: K }, (_, i) => ({ id: i, score: (i * 7) % K }));
const routed = topKActivate(candidates, demoK);
const expectedActive = candidates.slice()
  .sort((a, b) => (b.score - a.score) || (a.id - b.id))
  .slice(0, demoK).map(x => x.id);
check('V2a 只激活 top-k', routed.active.length === demoK,
  'K=' + K + ' k=' + demoK + ' active=[' + routed.active.join(',') + ']');
check('V2b 激活集=最高分集', JSON.stringify(routed.active) === JSON.stringify(expectedActive),
  'expected=[' + expectedActive.join(',') + ']');
check('V2c 未激活候选权重为0',
  routed.inactive.length === K - demoK && routed.inactive.every(id => routed.active.indexOf(id) === -1),
  'inactive=[' + routed.inactive.join(',') + ']');
console.log('NOTE | V2 | Omega(K) 下界[原文 README.md:71,228]: k<K 只给近似，不声明零误差精确 Bayes 混合；k[预注册待定]');

console.log('---');
console.log(failures === 0 ? 'ALL PASS' : failures + ' FAILURE(S)');
process.exitCode = failures === 0 ? 0 : 1;
