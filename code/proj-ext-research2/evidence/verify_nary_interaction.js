// D:\研究2\evidence\verify_nary_interaction.js
// 判定目标：三元 XOR 含非零 3 阶交互；成对（≤2 阶）表示不能编码；n 元因子节点可以。
// 用法：node verify_nary_interaction.js   （无依赖，纯 Node.js）
// 依据：D:\试验\CAUSAL_CORE.md:45-55 / :73-80 / :124-126（见 spec/01-高维交互表示.md）

function popcount(x) { let c = 0; while (x) { c += x & 1; x >>>= 1; } return c; }

// Möbius 变换：a[S] = sum_{T subset S} (-1)^(|S|-|T|) f(T)
function mobius(f, n) {
  const a = new Array(1 << n).fill(0);
  for (let S = 0; S < (1 << n); S++) {
    let acc = 0;
    for (let T = S; ; T = (T - 1) & S) {
      acc += (popcount(S ^ T) % 2 === 0 ? 1 : -1) * f(T);
      if (T === 0) break;
    }
    a[S] = acc;
  }
  return a;
}

let pass = 0, fail = 0;
function check(name, cond, detail) {
  if (cond) { pass++; console.log('PASS  ' + name + (detail ? '  ' + detail : '')); }
  else { fail++; console.log('FAIL  ' + name + (detail ? '  ' + detail : '')); }
}

// ---- 1. XOR3 的三阶 Möbius 系数 ----
const xor3 = m => popcount(m) & 1;              // 0/1 编码：奇数为 1
const mx = mobius(xor3, 3);
check('XOR3 三阶 Möbius 系数 = 4', mx[7] === 4, '实际 = ' + mx[7]);
check('XOR3 全部 Möbius 系数', JSON.stringify(mx) === JSON.stringify([0,1,1,-2,1,-2,-2,4]),
      'a[0..7] = [' + mx.join(',') + ']');

// ---- 2. 成对表示的不可能性：8 点 × 7 列（1,x1,x2,x3,x1x2,x1x3,x2x3）线性系统不相容 ----
const basis = [
  () => 1,
  m => (m >> 2) & 1, m => (m >> 1) & 1, m => m & 1,
  m => ((m >> 2) & 1) & ((m >> 1) & 1),
  m => ((m >> 2) & 1) & (m & 1),
  m => ((m >> 1) & 1) & (m & 1),
];
const A = [], y = [];
for (let m = 0; m < 8; m++) { A.push(basis.map(b => b(m))); y.push(xor3(m)); }
const pairwiseZero3 = basis.every(b => mobius(b, 3)[7] === 0);
check('每个 ≤2 阶基函数的三阶系数均为 0', pairwiseZero3);

// 增广矩阵高斯消元，检测 0=非零 的不相容行
function inconsistent(M0) {
  const rows = M0.length, cols = M0[0].length - 1;
  const M = M0.map(r => r.slice());
  let r = 0;
  for (let c = 0; c < cols && r < rows; c++) {
    let p = r;
    while (p < rows && Math.abs(M[p][c]) < 1e-12) p++;
    if (p === rows) continue;
    [M[r], M[p]] = [M[p], M[r]];
    const pv = M[r][c];
    for (let j = c; j <= cols; j++) M[r][j] /= pv;
    for (let i = 0; i < rows; i++) {
      if (i === r) continue;
      const f = M[i][c];
      if (Math.abs(f) < 1e-12) continue;
      for (let j = c; j <= cols; j++) M[i][j] -= f * M[r][j];
    }
    r++;
  }
  for (let i = r; i < rows; i++) {
    let z = true;
    for (let j = 0; j < cols; j++) if (Math.abs(M[i][j]) > 1e-12) { z = false; break; }
    if (z && Math.abs(M[i][cols]) > 1e-12) return true;
  }
  return false;
}
const aug = A.map((row, i) => row.concat([y[i]]));
check('成对线性系统无解（成对边不能编码 XOR3）', inconsistent(aug));

// ---- 3. 新表示：一个 3 元因子节点（因子表 = XOR3）精确编码 ----
const factorTable = Array.from({ length: 8 }, (_, m) => xor3(m));
const reproduced = Array.from({ length: 8 }, (_, m) => factorTable[m] === xor3(m)).every(Boolean);
check('因子节点逐点复现 XOR3', reproduced);
check('因子表三阶系数 = 4', mobius(m => factorTable[m], 3)[7] === 4);

// ---- 4. 可选稀疏基：±1 编码下 XOR3 是单一单项式 ----
const sgn = b => (b ? -1 : 1);
const sparse = Array.from({ length: 8 }, (_, m) =>
  sgn((m >> 2) & 1) * sgn((m >> 1) & 1) * sgn(m & 1) === (xor3(m) ? -1 : 1)
).every(Boolean);
check('±1 基下 XOR3 = 单个 3 阶单项式', sparse);

// ---- 5. MDL 码长（仅结构，不含数据 NLL） ----
function eliasGamma(n) { const b = n.toString(2); return '0'.repeat(b.length - 1) + b; }
const gama = n => eliasGamma(n).length;
const roleBits = 1;
const structBits = roleBits + gama(3) + gama(1) + gama(2) + gama(3);
const tableBits = (1 << 3) * 32;   // §6.1:155 float32 位模式算术码
console.log('MDL  因子元数 3 的结构码 L(k) 增量 = ' + structBits + ' bit (角色位 1 + gamma(3)+gamma(1)+gamma(2)+gamma(3))');
console.log('MDL  因子表 L(theta|k) 增量 = ' + tableBits + ' bit (2^3 x 32 float32)');
console.log('MDL  接纳与否 = 预注册待定（须按 §6.3 prequential 四块总码长严格下降）');

console.log('\n汇总: PASS=' + pass + ' FAIL=' + fail);
process.exitCode = fail ? 1 : 0;
