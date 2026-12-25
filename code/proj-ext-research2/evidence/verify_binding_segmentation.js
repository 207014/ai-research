'use strict';
/*
 * verify_binding_segmentation.js —— 绑定单元「从原始符号流切出 + 固化」验证
 *
 * 与 verify_binding_emergence.js 的区别（本脚本要补的缺口）：
 *   - 旧脚本输入是预切好的 (ctx,ent,out) 事件，segment() 只数 -log p 超阈值的"标记"，
 *     从不产出边界，实测 segments=0；它只验证"给定单元后码长门是否固化共享结构"。
 *   - 本脚本输入是原始符号流（数组），先用增量统计真的切边界（segments>0），
 *     再对切出的片段做重复关系聚类，最后用 spec/02 的码长门判定是否固化。
 *
 * 依据（每条结论均标来源）：
 *   ［原文 D:\试验\CAUSAL_CORE.md:51-55］唯一状态 S_t，初始一个无语义节点、空边集，
 *     N_t 由 MDL 门增长，不预设对象槽/数量/上限。
 *   ［原文 D:\试验\CAUSAL_CORE.md:57-63］trace 是 append-only 基底；检索= U 对 trace 的注意力读出。
 *   ［原文 D:\试验\CAUSAL_CORE.md:75-80］U 六子步：绑定(:75)、关系(:76)、转移(:77)、读出(:78)、
 *     结构事务(:79)、追加 trace(:80)；本脚本只覆盖"分段+固化"，不覆盖完整六子步。
 *   ［原文 D:\试验\CAUSAL_CORE.md:151,154,172-178］L(D)=L(k)+L(θ|k)+L(D|k,θ)；
 *     L(k) 用 Elias gamma；prequential，四块严格下降才提交，否则回滚。
 *   ［原文 D:\研究\03-统一预测记忆-数学规格-v1.0.md:4207-4213］阶段链：
 *     1 意外分段（预测码长异常且后续可重复）→2 重复关系提取（同一关系在多种 s,b 下成立）
 *     →3 表面/潜在分离。
 *   ［原文 同:4247-4253］共享关系需交叉证据；绑定、关系、目标必须独立变化。
 *   ［原文 同:4250］共享是否更短由实际码长决定，不能先验断言。
 *
 * 阈值/规模全部「预注册待定」，下列数值为可运行示例值，非结论。
 * 判定只按实测码长：shared < flat 才提交（［原文 CAUSAL_CORE.md:178］）。
 */
'use strict';

const PARAM = Object.freeze({
  entities: 8,      // 预注册待定（示例值非结论）
  contexts: 16,     // 预注册待定（示例值非结论）
  outcomes: 2,      // 预注册待定（示例值非结论）
  marginBits: 0.5,  // 预注册待定：见 surpriseSegment 的阈值公式；示例值非结论
});
const LOG2 = Math.log2;

// —— 原始符号流的"值域合同"（数据生成合同的公开部分，非学习内容）——
// 每个事件 = [唯一表面标记][语境符号][实体符号][后果符号]；标记在每个 (c,e) 上唯一。
// 标记唯一性使"首次出现的符号"真实发生：增量模型第一次见到它时 p 最小、-log p 最大。
// ［设计选择: 表面标记携带"表面变化但关系不变"的表面自由度；关系是否共享由后果列决定，
//   与标记无关 —— 对应阶段 3 表面/潜在分离（原文 数学规格:4213）］
function offsets(P) {
  const EC = P.entities * P.contexts;
  return {
    EC,
    ctx: EC,                       // [EC, EC+C)
    ent: EC + P.contexts,          // [EC+C, EC+C+E)
    out: EC + P.contexts + P.entities, // [EC+C+E, ...)
  };
}

// 生成原始符号流（无预切事件）。同一关系在不同实体下重复=共享组；
// 后果 = 实体奇偶 XOR 语境奇偶=绑定/关系同步变化的混淆组［原文 数学规格:4252-4253］。
function buildStream(mode, P, O) {
  const stream = [];
  let k = 0;
  for (let c = 0; c < P.contexts; c++) {
    for (let e = 0; e < P.entities; e++) {
      const par = e % 2;
      const out = mode === 'shared' ? par : (par ^ (c % 2));
      stream.push(k++);            // 唯一表面标记（新符号 → 真实意外）
      stream.push(O.ctx + c);
      stream.push(O.ent + e);
      stream.push(O.out + out);
    }
  }
  return stream;
}

// —— 阶段 1：意外分段 ——
// 增量一元模型：count(s) 只统计"此前出现次数"，V_obs=此前见过的不同符号数。
//   p(s) = (count+1)/(N+V_obs+1)   （Laplace-1，预注册待定）
//   surprise(s) = -log2 p(s)
//   阈值 θ = log2(N+V_obs+1) - marginBits（预注册待定/公式，margin 示例值非结论）
// 未见过符号 count=0 ⇒ surprise=log2(N+V_obs+1) > θ（超出 margin）；
// 见过一次 count=1 ⇒ surprise=log2(N+V_obs+1)-1 < θ（因 margin=0.5<1）。
// ⇒ 边界严格落在"首次出现的符号"上。这是真增量统计判定，不是按生成位置塞边界。
// ［计算］阈值把"未见"与"见过一次"分开恰好差 log2((count+1)) 的 1 bit，margin 取 0.5 居中。
function surpriseSegment(stream, P) {
  const counts = new Map();
  const boundaries = [];
  let N = 0;
  for (let i = 0; i < stream.length; i++) {
    const s = stream[i];
    const c = counts.get(s) || 0;
    const Vobs = counts.size;
    const p = (c + 1) / (N + Vobs + 1);
    const surprise = -LOG2(p);
    const theta = LOG2(N + Vobs + 1) - P.marginBits;
    if (surprise > theta) boundaries.push(i); // 仅首次出现者触发
    counts.set(s, c + 1);
    N++;
  }
  // 把边界切成片段
  const segments = [];
  let start = 0;
  for (const b of boundaries) {
    if (b > start) segments.push({ start, end: b, syms: stream.slice(start, b) });
    start = b;
  }
  if (start < stream.length) segments.push({ start, end: stream.length, syms: stream.slice(start) });
  return { boundaries, segments };
}

// 从片段中按值域抽出完整关系候选 (ctx,ent,out)；缺角色的片段是增量模型的"暖机"噪声而丢弃。
// 这是阶段 2 的输入准备：对切出的片段提取重复关系。
function extractEvents(segments, P, O) {
  const ev = [];
  for (const seg of segments) {
    let marker = null, ctx = null, ent = null, out = null;
    for (const s of seg.syms) {
      if (s < O.EC && marker === null) marker = s;
      else if (s >= O.ctx && s < O.ent) ctx = s - O.ctx;
      else if (s >= O.ent && s < O.out) ent = s - O.ent;
      else if (s >= O.out && out === null) out = s - O.out;
    }
    if (marker !== null && ctx !== null && ent !== null && out !== null) {
      ev.push({ ctx, ent, out, marker });
    }
  }
  return ev;
}

// —— 阶段 2：重复关系提取 ——
// 按 (ent,out) 片段聚类；统计每个簇在多少个不同语境（位置）出现。
// 跨≥2 语境成立的关系才是候选绑定单元［原文 数学规格:4211,4212,4246］。
function clusterRelations(ev) {
  const map = new Map();
  for (const x of ev) {
    const key = `${x.ent}:${x.out}`;
    if (!map.has(key)) map.set(key, new Set());
    map.get(key).add(x.ctx);
  }
  const clusters = [];
  for (const [key, ctxs] of map) clusters.push({ key, positions: ctxs.size });
  return clusters;
}

// log2 C(n,k)：残差位置编码，必须计入偏离数 k［计算: 组合数位置编码］
function log2Choose(n, k) {
  if (k < 0 || k > n) return Infinity;
  let s = 0;
  for (let i = 1; i <= Math.min(k, n - k); i++) s += LOG2(n - k + i) - LOG2(i);
  return s;
}

// —— 阶段 3 + 固化：码长门 ——
// Flat = 逐 (context,entity) 表；Shared = 全局 ent→role + role→out + 残差。
// 只在共享表严格短于逐表面表时提交（［原文 CAUSAL_CORE.md:178, 数学规格:4250］）。
function codeLengths(ev, P) {
  const E = P.entities, C = P.contexts, K = P.outcomes;
  const flat = E * C * LOG2(K);
  const bind = E * LOG2(K);
  const rel = K * LOG2(K);
  let resid = 0;
  for (let e = 0; e < E; e++) {
    const seq = [];
    for (const x of ev) if (x.ent === e) seq[x.ctx] = x.out;
    const counts = new Array(K).fill(0);
    for (const o of seq) if (o !== undefined) counts[o]++;
    const pred = counts.indexOf(Math.max(...counts));
    // 缺失格（暖机噪声）按"偏离"计，保守计入码长，不假装数据齐全
    let k = 0;
    for (let c = 0; c < C; c++) if (seq[c] === undefined || seq[c] !== pred) k++;
    resid += log2Choose(C, k) + LOG2(C + 1);
  }
  return { flat, shared: bind + rel + resid };
}

function run(mode) {
  const O = offsets(PARAM);
  const stream = buildStream(mode, PARAM, O);
  const { boundaries, segments } = surpriseSegment(stream, PARAM);
  // ［计算］不变量：不同符号数 = 128 标记 + 16 语境 + 8 实体 + 2 后果 = 154。
  // 边界应恰好落在每个符号的首次出现上 ⇒ boundaries.length 必须 = 154。
  // 这实证分段来自增量 -log p 的"首次出现=最大意外"，而非按生成位置塞边界。
  const expectedFirsts = O.EC + PARAM.contexts + PARAM.entities + PARAM.outcomes;
  const ev = extractEvents(segments, PARAM, O);
  const clusters = clusterRelations(ev);
  const repeated = clusters.filter(cl => cl.positions >= 2).length;
  const { flat, shared } = codeLengths(ev, PARAM);
  const commit = shared < flat;
  console.log(
    `[${mode}] stream=${stream.length} segments=${segments.length} ` +
    `events=${ev.length} clusters=${clusters.length} repeated>=2=${repeated} ` +
    `flat=${flat.toFixed(2)}b shared=${shared.toFixed(2)}b commit=${commit}`
  );
  return { segments: segments.length, commit, boundaries: boundaries.length, expectedFirsts };
}

const a = run('shared');
const b = run('confounded');

// 反抽卡停止条件［原文 数学规格:4259-4268］：不满足则报错，禁止看结果调阈值续命。
const problems = [];
if (a.boundaries !== a.expectedFirsts || b.boundaries !== b.expectedFirsts) {
  problems.push(`边界≠首次出现数 ${a.expectedFirsts}（实测 a=${a.boundaries}, b=${b.boundaries}）：分段非增量意外所致`);
}
if (a.segments <= 0 || b.segments <= 0) problems.push('分段失败：segments 必须为 >0');
if (!(a.commit === true)) problems.push('共享组未固化：shared 应严格 < flat');
if (!(b.commit === false)) problems.push('混淆组不应固化：shared 不应 < flat');
if (problems.length) {
  console.error('REVIEW（不得调阈值续命，需 owner 裁决）：' + problems.join('；'));
  process.exitCode = 1;
} else {
  console.log('PASS: 原始流→意外分段→重复关系提取→码长门固化，实测与预注册判据一致。');
}

// —— 验证边界声明 ——
// 本脚本只覆盖阶段链中「单元切分 + 固化」（阶段 1-2 与结构事务的码长门），
// 不验证 U 的完整六子步（绑定/关系/转移/读出/结构事务/追加 trace，原文 CAUSAL_CORE.md:75-80），
// 不声称因果理解（无动作对照与真实后果回流，原文 数学规格:4233,4257）。
// 阈值/规模/表面标记编码均为预注册待定的示例值，非结论；判定只按实测码长。
