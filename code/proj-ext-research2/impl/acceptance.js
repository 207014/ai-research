'use strict';
/**
 * 预注册验收脚本：A1-A5，实跑逐项输出实际数值。
 * 全 PASS 退出码 0，任一 FAIL 退出码 1。
 * 依据 CLOSURE.md:三；spec/01:25-30、spec/02:17、spec/04:13-19/30-34；evidence/verify_*.js
 * 边界：只验四个数学原语，不含 do 干预/反事实；不声称因果理解已实现。
 */
const core = require('./cpc1_core.js');
const factorEncode = core.factorEncode;
const mdlCodeLength = core.mdlCodeLength;
const sparseRoute = core.sparseRoute;
const bindingMdlGate = core.bindingMdlGate;

let pass = 0, fail = 0;
function check(id, name, cond, detail) {
  const ok = !!cond;
  if (ok) pass++; else fail++;
  console.log(id + ' | ' + (ok ? 'PASS' : 'FAIL') + ' | ' + name + ' | ' + detail);
}

function popcount(x) { let c = 0; while (x) { c += x & 1; x >>>= 1; } return c; }
// 独立实现的 Möbius 重建 f(m)=Σ_{S⊆m} a[S]，用于交叉验证因子系数（不复用被测模块内部函数）
function reconstructAt(a, m) {
  let acc = 0;
  for (let S = m; ; S = (S - 1) & m) { acc += a[S]; if (S === 0) break; }
  return acc;
}

// ---- A1: factorEncode 编码 XOR3，8 点逐点复现真值表，三阶系数=4 ----
const xor3Table = Array.from({ length: 8 }, (_, m) => popcount(m) & 1);
const st = factorEncode([1, 2, 3], xor3Table);
const phi = st.Lambda[4];
let repro = 0;
for (let m = 0; m < 8; m++) if (reconstructAt(phi.mobius, m) === xor3Table[m]) repro++;
const structOk = st.V.length === 4 && st.E.length === 3 &&
  st.E.every(e => e.to === 4 && e.from !== 4) &&
  JSON.stringify(st.F) === JSON.stringify([4]) &&
  JSON.stringify(phi.endpoints) === JSON.stringify([1, 2, 3]);
check('A1', 'factorEncode 编码 XOR3 后逐点复现真值表（8 点全对）',
  repro === 8 && phi.mobius[7] === 4 && structOk,
  '复现=' + repro + '/8 三阶系数 c[123]=' + phi.mobius[7] +
  ' φ=4 V=[' + st.V.join(',') + '] 边数=' + st.E.length +
  ' 端点序=[' + phi.endpoints.join(',') + '] F=[' + st.F.join(',') + ']');

// ---- A2: MDL 1000 参数 = 32000 bits ----
const bits1000 = mdlCodeLength(1000);
check('A2', 'MDL 1000 参数 = 32000 bits', bits1000 === 32000,
  'L(θ|k)=32×1000=' + bits1000 + ' bits（=' + (bits1000 / 8) + ' bytes）');

// ---- A3: sparseRoute(K=8,k=2) 只激活最高 2 个、其余权重 0 ----
const K = 8, k = 2;
const candidates = Array.from({ length: K }, (_, i) => ({ id: i, score: (i * 7) % K }));
const routed = sparseRoute(candidates, k);
const expectedActive = candidates.slice()
  .sort((a, b) => (b.score - a.score) || (a.id - b.id)).slice(0, k).map(x => x.id);
const weightSum = routed.weights.reduce((a, b) => a + b, 0);
const a3ok = JSON.stringify(routed.active) === JSON.stringify(expectedActive) &&
  routed.inactive.length === K - k &&
  routed.inactive.every(id => routed.weightById[String(id)] === 0) &&
  Math.abs(weightSum - 1) < 1e-12;
check('A3', 'sparseRoute(K=8,k=2) 只激活最高 2 个、其余权重 0', a3ok,
  'K=' + K + ' k=' + k + ' active=[' + routed.active.join(',') + ']' +
  ' inactive=[' + routed.inactive.join(',') + '] 非活跃权重=[' +
  routed.inactive.map(id => routed.weightById[String(id)]).join(',') +
  '] 活跃权重和=' + weightSum.toFixed(12));

// ---- A4: bindingMdlGate 共享组提交、混淆组回滚 ----
const shared = bindingMdlGate(42.7, 128);
const locked = bindingMdlGate(151.9, 128);
check('A4', 'bindingMdlGate 共享组(42.7<128)提交、混淆组(151.9>128)回滚',
  shared.commit === true && locked.commit === false &&
  shared.decision === 'commit' && locked.decision === 'rollback',
  '共享组: shared=' + shared.sharedBits + ' flat=' + shared.flatBits +
  ' Δ=' + shared.delta.toFixed(1) + ' → ' + shared.decision +
  '；混淆组: shared=' + locked.sharedBits + ' flat=' + locked.flatBits +
  ' Δ=' + locked.delta.toFixed(1) + ' → ' + locked.decision);

// ---- A5: factorEncode 新增的因子表参数被 mdlCodeLength 正确计入（8 float32 → 256 bits）----
const tableParams = phi.table.length;
const tableBits = mdlCodeLength(tableParams);
check('A5', 'factorEncode 因子表参数计入 mdlCodeLength（8×32=256 bits）',
  tableParams === 8 && tableBits === 256 && tableBits === (1 << 3) * 32,
  '因子表参数=' + tableParams + '(2^3) mdlCodeLength(' + tableParams + ')=' + tableBits + ' bits' +
  '（=' + (tableBits / 8) + ' bytes）');

console.log('---');
console.log('汇总: ' + pass + ' PASS / ' + fail + ' FAIL');
console.log('边界声明: 不含 do 干预/反事实能力，不声称因果理解已实现（CLOSURE.md:三）。');
process.exitCode = fail === 0 ? 0 : 1;
