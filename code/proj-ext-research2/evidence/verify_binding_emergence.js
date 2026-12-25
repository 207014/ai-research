'use strict';
// 绑定自组织最小验证：同一关系在不同绑定下重复 vs 绑定/关系同步变化
// 依据: CAUSAL_CORE.md:178 (码长严格下降才提交); 数学规格-v1.0.md:4211,4246,4250,4252
// 所有阈值/规模均为「预注册待定」——以下为可运行示例值，非结论；判定只按实测码长。
const PARAM = Object.freeze({
  entities: 8,            // 预注册待定
  contexts: 16,           // 预注册待定
  outcomes: 2,            // 预注册待定
  segThreshold: 0.5,      // 预注册待定：意外分段信号阈值
});
const LOG2 = Math.log2;

// log2 C(n,k)：残差位置编码，必须计入位移数 k 才能正确计码长 [计算]
function log2Choose(n, k) {
  if (k < 0 || k > n) return Infinity;
  let s = 0;
  for (let i = 1; i <= Math.min(k, n - k); i++) s += LOG2(n - k + i) - LOG2(i);
  return s;
}

// 给定层字节/token 流：event = {ctx, ent, out}
// 共享组：后果 = 实体奇偶，跨语境不变 → 同一关系在不同绑定下重复
// 混淆组：后果 = 实体奇偶 XOR 语境奇偶 → 绑定/关系/目标同步变化 [原文 4252]
function makeData(mode) {
  const ev = [];
  for (let c = 0; c < PARAM.contexts; c++) {
    for (let e = 0; e < PARAM.entities; e++) {
      const par = e % 2;
      const out = mode === 'shared' ? par : par ^ (c % 2);
      ev.push({ ctx: c, ent: e, out });
    }
  }
  return ev;
}

// 步骤1 意外分段：以实体条件读出 p(out|ent) 为基线，-log p 超阈值记一次边界 [原文 4210]
function segment(ev) {
  const cnt = Array.from({ length: PARAM.entities }, () => new Array(PARAM.outcomes).fill(0));
  for (const x of ev) cnt[x.ent][x.out]++;
  let cuts = 0;
  for (const x of ev) {
    const n = cnt[x.ent].reduce((a, b) => a + b, 0);
    const p = (cnt[x.ent][x.out] + 1) / (n + PARAM.outcomes); // Laplace-1 预注册待定
    if (-LOG2(p) > PARAM.segThreshold) cuts++;
  }
  return cuts;
}

// 步骤2/3 码长：Flat=逐(context,entity)表；Shared=全局绑定+共享关系+残差
function codeLengths(ev) {
  const E = PARAM.entities, C = PARAM.contexts, K = PARAM.outcomes;
  const flat = E * C * LOG2(K);              // 每格 log2K
  const bind = E * LOG2(K);                  // 全局 ent→role
  const rel = K * LOG2(K);                   // role→out，共享关系
  let resid = 0;
  for (let e = 0; e < E; e++) {
    const seq = [];
    for (let c = 0; c < C; c++) seq.push(ev.find(x => x.ctx === c && x.ent === e).out);
    const counts = new Array(K).fill(0);
    for (const o of seq) counts[o]++;
    const pred = counts.indexOf(Math.max(...counts)); // 主后果
    const k = seq.filter(o => o !== pred).length;
    resid += log2Choose(C, k) + LOG2(C + 1);           // 偏离位置+位移数
  }
  return { flat, shared: bind + rel + resid };
}

function run(mode) {
  const ev = makeData(mode);
  const cuts = segment(ev);
  const { flat, shared } = codeLengths(ev);
  const commit = shared < flat; // 严格下降才固化 [原文 CAUSAL_CORE.md:178]
  console.log(`[${mode}] segments=${cuts} flat=${flat.toFixed(1)}b shared=${shared.toFixed(1)}b commit=${commit}`);
  return commit;
}

const a = run('shared');
const b = run('locked');
if (!(a === true && b === false)) {
  console.error('REVIEW: 预期 shared 固化、locked 不固化；实测与预注册判据不符，需 owner 裁决，不得调阈值续命 [原文 4258-4268]。');
  process.exitCode = 1;
}
