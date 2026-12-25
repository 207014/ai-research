'use strict';
/**
 * cpc1_core.js — CPC-1 四个可验证数学原语（单一模块，不是四个独立智能系统）。
 * 边界：本模块不含 do 干预 / 反事实能力，不声称"因果理解已实现"。
 * 依据 CLOSURE.md:三（总装判定）：只实现可验证的四部分；因果方向与绑定切分仅为前置条件。
 * 纯 Node.js 内置，无 D:\研究2 之外依赖。
 */

const BITS_PER_FLOAT32_PARAM = 32; // 依据 spec/04:15-17：float32 位模式均匀先验 p=2^-32

// ---- 内部纯数学辅助（不导出，非独立系统） ----
function popcount(x) { let c = 0; while (x) { c += x & 1; x >>>= 1; } return c; }

function compareId(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a - b;
  const sa = String(a), sb = String(b);
  return sa < sb ? -1 : sa > sb ? 1 : 0;
}

// Möbius 变换 a[S]=Σ_{T⊆S}(-1)^{|S|-|T|} f(T)；掩码位与变量位同构（口径同 spec/01 §1 的 XOR3 计算）
function mobiusTransform(f, n) {
  const size = 1 << n;
  const a = new Array(size).fill(0);
  for (let S = 0; S < size; S++) {
    let acc = 0;
    for (let T = S; ; T = (T - 1) & S) {
      acc += (popcount(S ^ T) % 2 === 0 ? 1 : -1) * f[T];
      if (T === 0) break;
    }
    a[S] = acc;
  }
  return a;
}

// Möbius 重建 f(m)=Σ_{S⊆m} a[S]：验证"因子表 ↔ 系数"双射、逐点复现真值表
function mobiusReconstruct(a, n) {
  const size = 1 << n;
  const f = new Array(size).fill(0);
  for (let m = 0; m < size; m++) {
    let acc = 0;
    for (let S = m; ; S = (S - 1) & m) {
      acc += a[S];
      if (S === 0) break;
    }
    f[m] = acc;
  }
  return f;
}

// 依据 spec/01:25-30（保持 (V,E,Λ) 三元组；F_t⊆V_t 由 Λ 角色位派生、非第 4 原始结构；n 元超边=1 因子节点 φ+n 条有向参数边且端点 id 排序；Λ_φ 存 n 元表/莫比乌斯系数）
function factorEncode(variables, table) {
  if (!Array.isArray(variables) || variables.length < 1) {
    throw new RangeError('variables: 非空端点 id 数组');
  }
  const n = variables.length;
  const endpoints = variables.slice().sort(compareId); // 端点 id 排序 i_1<...<i_n
  for (let i = 1; i < n; i++) {
    if (compareId(endpoints[i - 1], endpoints[i]) === 0) throw new RangeError('端点 id 不可重复');
  }
  const size = 1 << n;
  if (!Array.isArray(table) || table.length !== size ||
      !table.every(x => typeof x === 'number' && Number.isFinite(x))) {
    throw new RangeError('table: 长度须为 2^n 的有限数值数组');
  }

  // φ 的新 id：数值端点取 max+1；否则生成不与端点冲突的串 id
  let phiId;
  if (endpoints.every(v => typeof v === 'number')) {
    phiId = Math.max.apply(null, endpoints) + 1;
  } else {
    let i = 0;
    do { phiId = 'phi_' + (i++); } while (endpoints.some(v => compareId(v, phiId) === 0));
  }

  const tbl = table.slice();
  const mobius = mobiusTransform(tbl, n);
  const rebuilt = mobiusReconstruct(mobius, n); // 双射自检：重建须逐点等于表
  for (let m = 0; m < size; m++) {
    if (rebuilt[m] !== tbl[m]) throw new Error('内部错误：莫比乌斯重建与因子表不一致');
  }

  // Λ：普通端点节点仅记身份；φ 带角色位 + 元数 + 端点序 + 函数表 + 系数
  const Lambda = {};
  for (const v of endpoints) Lambda[v] = { role: 'endpoint' };
  Lambda[phiId] = {
    role: 'factor',                 // 角色位：F_t 由该位派生
    arity: n,
    endpoints: endpoints.slice(),
    table: tbl,
    mobius: mobius,
    fullArityCoefficient: mobius[size - 1], // n=3 时即三阶系数（XOR3=4）
  };

  const V = endpoints.concat([phiId]);
  const E = endpoints.map(v => ({ from: v, to: phiId })); // n 条有向参数边 v_{i_j}→φ
  const state = { V: V, E: E, Lambda: Lambda };
  // F_t 为派生视图（F_t ⊆ V_t），由 Λ 角色位计算，不作为原始字段存储
  Object.defineProperty(state, 'F', {
    enumerable: true,
    get: function () { return V.filter(v => Lambda[v] && Lambda[v].role === 'factor'); }
  });
  return state;
}

// 依据 spec/04:13-19（均匀 2^32 先验：单参数 -log2(2^-32)=32 bits，故 L(θ|k)=32P，P=参数数）
function mdlCodeLength(P) {
  if (!Number.isInteger(P) || P < 0) throw new RangeError('P 须为非负整数（参数个数）');
  return P * BITS_PER_FLOAT32_PARAM;
}

// 依据 spec/04:30-34（K 候选打分仅激活 top-k；注意力权重只在激活集重归一化；未激活权重为 0；k 为参数非 magic number）
function sparseRoute(scores, k) {
  if (!Array.isArray(scores) || scores.length === 0) throw new RangeError('scores: 非空数组');
  const K = scores.length;
  if (!Number.isInteger(k) || k < 1 || k > K) throw new RangeError('k 须满足 1<=k<=K');
  const items = scores.map((s, i) => {
    if (typeof s === 'number' && Number.isFinite(s)) return { id: i, score: s };
    if (s && typeof s === 'object' && Number.isFinite(s.score)) {
      return { id: (s.id !== undefined ? s.id : i), score: s.score };
    }
    throw new RangeError('scores 元素须为数值或 {id,score}');
  });

  const sorted = items.slice().sort((a, b) => (b.score - a.score) || compareId(a.id, b.id));
  const activeItems = sorted.slice(0, k);
  const active = activeItems.map(x => x.id);
  const inactive = sorted.slice(k).map(x => x.id);

  // softmax 仅在激活集上重归一化；未激活候选权重恒为 0
  let maxScore = -Infinity;
  for (const x of activeItems) maxScore = Math.max(maxScore, x.score);
  const exps = activeItems.map(x => Math.exp(x.score - maxScore));
  const denom = exps.reduce((a, b) => a + b, 0);
  const weightById = {};
  for (const x of items) weightById[String(x.id)] = 0;
  activeItems.forEach((x, i) => { weightById[String(x.id)] = exps[i] / denom; });
  const weights = items.map(x => weightById[String(x.id)]);

  return { K: K, k: k, active: active, inactive: inactive, weights: weights, weightById: weightById };
}

// 依据 spec/02:17 与 evidence/verify_binding_emergence.js:72（码长严格下降才提交，否则回滚）
function bindingMdlGate(sharedBits, flatBits) {
  if (!Number.isFinite(sharedBits) || !Number.isFinite(flatBits)) {
    throw new RangeError('sharedBits / flatBits 须为有限数值');
  }
  const delta = flatBits - sharedBits; // >0 表示共享编码更短
  const commit = sharedBits < flatBits; // 严格下降
  return {
    sharedBits: sharedBits,
    flatBits: flatBits,
    delta: delta,
    commit: commit,
    decision: commit ? 'commit' : 'rollback',
  };
}

module.exports = {
  factorEncode: factorEncode,
  mdlCodeLength: mdlCodeLength,
  sparseRoute: sparseRoute,
  bindingMdlGate: bindingMdlGate,
};
