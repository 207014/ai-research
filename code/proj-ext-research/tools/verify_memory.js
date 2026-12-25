// Non-Python numerical verification for the unified predictive-memory core.
// Node.js only. No external deps.

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry32(12345);
function randn() {
  let u = 0, v = 0;
  while (u === 0) u = rnd();
  while (v === 0) v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function zeros(n, d) {
  const a = new Array(n);
  for (let i = 0; i < n; i++) a[i] = new Float64Array(d);
  return a;
}
function normalize(v) {
  let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) + 1e-12;
  const out = new Float64Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / s;
  return out;
}
function dot(a, b) {
  let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
function cosine(a, b) {
  let sa = 0, sb = 0, ab = 0;
  for (let i = 0; i < a.length; i++) { sa += a[i] * a[i]; sb += b[i] * b[i]; ab += a[i] * b[i]; }
  return ab / (Math.sqrt(sa * sb) + 1e-12);
}
function project(v, R) { // v: d, R: d x b (array of rows)
  const d = v.length, b = R[0].length;
  const out = new Float64Array(b);
  for (let j = 0; j < b; j++) {
    let s = 0; for (let i = 0; i < d; i++) s += v[i] * R[i][j];
    out[j] = s;
  }
  return out;
}
function randMat(d, b, scale) {
  const R = zeros(d, b);
  for (let i = 0; i < d; i++) for (let j = 0; j < b; j++) R[i][j] = randn() * scale;
  return R;
}

// ---------- 1) associative recall ----------
function fullRecall(K, V) {
  const N = K.length, d = K[0].length;
  let total = 0;
  for (let i = 0; i < N; i++) {
    const y = new Float64Array(d);
    for (let j = 0; j < N; j++) {
      const c = dot(K[i], K[j]);
      for (let t = 0; t < d; t++) y[t] += c * V[j][t];
    }
    total += cosine(y, V[i]);
  }
  return total / N;
}
function blockRecall(K, V, B) {
  const N = K.length, d = K[0].length, b = d / B;
  const P = randMat(d, B, 1);
  const block = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    let best = -Infinity, bi = 0;
    for (let j = 0; j < B; j++) {
      let s = 0; for (let t = 0; t < d; t++) s += K[i][t] * P[t][j];
      if (s > best) { best = s; bi = j; }
    }
    block[i] = bi;
  }
  const Rs = []; for (let bi = 0; bi < B; bi++) Rs.push(randMat(d, b, 1 / Math.sqrt(d)));
  let total = 0;
  for (let bi = 0; bi < B; bi++) {
    const idx = []; for (let i = 0; i < N; i++) if (block[i] === bi) idx.push(i);
    if (idx.length === 0) continue;
    const Kb = idx.map(i => normalize(project(K[i], Rs[bi])));
    const Vb = idx.map(i => V[i]);
    for (let a = 0; a < idx.length; a++) {
      const y = new Float64Array(d);
      for (let c = 0; c < idx.length; c++) {
        const coef = dot(Kb[a], Kb[c]);
        for (let t = 0; t < d; t++) y[t] += coef * Vb[c][t];
      }
      total += cosine(y, V[idx[a]]);
    }
  }
  return total / N;
}

// ---------- 2) NIAH ----------
function niahExact(K, V, q) {
  const T = K.length, d = K[0].length;
  let mx = -Infinity; const s = new Float64Array(T);
  for (let i = 0; i < T; i++) { s[i] = dot(K[i], q) / Math.sqrt(d); if (s[i] > mx) mx = s[i]; }
  let z = 0; for (let i = 0; i < T; i++) { s[i] = Math.exp(s[i] - mx); z += s[i]; }
  const y = new Float64Array(d);
  for (let i = 0; i < T; i++) for (let t = 0; t < d; t++) y[t] += (s[i] / z) * V[i][t];
  return y;
}
function niahLinear(K, V, q) {
  const T = K.length, d = K[0].length;
  const y = new Float64Array(d);
  for (let i = 0; i < T; i++) {
    const c = dot(K[i], q);
    for (let t = 0; t < d; t++) y[t] += c * V[i][t];
  }
  return y;
}
function niahBlock(K, V, q, B) {
  const T = K.length, d = K[0].length, b = d / B;
  const P = randMat(d, B, 1);
  const block = new Int32Array(T);
  for (let i = 0; i < T; i++) {
    let best = -Infinity, bi = 0;
    for (let j = 0; j < B; j++) {
      let s = 0; for (let t = 0; t < d; t++) s += K[i][t] * P[t][j];
      if (s > best) { best = s; bi = j; }
    }
    block[i] = bi;
  }
  let qb = 0, best = -Infinity;
  for (let j = 0; j < B; j++) {
    let s = 0; for (let t = 0; t < d; t++) s += q[t] * P[t][j];
    if (s > best) { best = s; qb = j; }
  }
  const idx = []; for (let i = 0; i < T; i++) if (block[i] === qb) idx.push(i);
  const R = randMat(d, b, 1 / Math.sqrt(d));
  const Kb = idx.map(i => normalize(project(K[i], R)));
  const qq = normalize(project(q, R));
  const y = new Float64Array(d);
  for (let c = 0; c < idx.length; c++) {
    const coef = dot(Kb[c], qq);
    for (let t = 0; t < d; t++) y[t] += coef * V[idx[c]][t];
  }
  return y;
}

// ---------- run ----------
const out = {};

console.log("=== Associative recall: mean cosine vs N (d=64, state=d^2=4096, 50 trials) ===");
console.log("N\tfull\tblock4\tblock16\tblock64\texact");
const d = 64, Ns = [10, 20, 40, 80, 160, 320], trials = 50;
out.recall = {};
for (const N of Ns) {
  const acc = { full: 0, b4: 0, b16: 0, b64: 0, exact: 1 };
  for (let tr = 0; tr < trials; tr++) {
    const K = zeros(N, d), V = zeros(N, d);
    for (let i = 0; i < N; i++) for (let t = 0; t < d; t++) { K[i][t] = randn(); V[i][t] = randn(); }
    for (let i = 0; i < N; i++) { K[i] = normalize(K[i]); V[i] = normalize(V[i]); }
    acc.full += fullRecall(K, V);
    acc.b4 += blockRecall(K, V, 4);
    acc.b16 += blockRecall(K, V, 16);
    acc.b64 += blockRecall(K, V, 64);
  }
  const row = {};
  for (const k of ["full", "b4", "b16", "b64", "exact"]) row[k] = acc[k] / trials;
  out.recall[N] = row;
  console.log(`${N}\t${row.full.toFixed(3)}\t${row.b4.toFixed(3)}\t${row.b16.toFixed(3)}\t${row.b64.toFixed(3)}\t1.000`);
}

console.log("\n=== NIAH-like retrieval: cosine to needle value (d=32, query scale=200, 30 trials) ===");
console.log("T\texact(softmax)\tlinear\tblock2\tblock4\tblock8");
const d2 = 32, Ts = [64, 128, 256, 512], trials2 = 30;
out.niah = {};
for (const T of Ts) {
  const acc = { exact: 0, linear: 0, b2: 0, b4: 0, b8: 0 };
  for (let tr = 0; tr < trials2; tr++) {
    const K = zeros(T, d2), V = zeros(T, d2);
    for (let i = 0; i < T; i++) for (let t = 0; t < d2; t++) { K[i][t] = randn(); V[i][t] = randn(); }
    for (let i = 0; i < T; i++) { K[i] = normalize(K[i]); V[i] = normalize(V[i]); }
    const j = Math.floor(rnd() * T);
    const q = new Float64Array(d2); for (let t = 0; t < d2; t++) q[t] = 200 * K[j][t];
    acc.exact += cosine(niahExact(K, V, q), V[j]);
    acc.linear += cosine(niahLinear(K, V, q), V[j]);
    acc.b2 += cosine(niahBlock(K, V, q, 2), V[j]);
    acc.b4 += cosine(niahBlock(K, V, q, 4), V[j]);
    acc.b8 += cosine(niahBlock(K, V, q, 8), V[j]);
  }
  const row = {};
  for (const k of ["exact", "linear", "b2", "b4", "b8"]) row[k] = acc[k] / trials2;
  out.niah[T] = row;
  console.log(`${T}\t${row.exact.toFixed(3)}\t${row.linear.toFixed(3)}\t${row.b2.toFixed(3)}\t${row.b4.toFixed(3)}\t${row.b8.toFixed(3)}`);
}

console.log("\n=== Compute-aware allocation: exact fraction vs beta (heterogeneous benefit) ===");
console.log("beta\tbest_k\tk/N\tobjective");
const N2 = 200, e0 = 0.2, c_e = 1.0, c_c = 0.01;
const s = new Float64Array(N2);
for (let i = 0; i < N2; i++) s[i] = Math.exp(0.8 * randn());
const e = new Float64Array(N2); for (let i = 0; i < N2; i++) e[i] = e0 * (1 + s[i]);
out.allocation = [];
for (const beta of [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]) {
  let k = 0; for (let i = 0; i < N2; i++) if (e[i] > beta * c_e) k++;
  let sumNon = 0, cntNon = 0;
  for (let i = 0; i < N2; i++) if (e[i] <= beta * c_e) { sumNon += e[i]; cntNon++; }
  const obj = (cntNon ? sumNon / cntNon : 0) + beta * (c_e * k / N2 + c_c);
  out.allocation.push({ beta, k, exact_frac: k / N2, objective: obj });
  console.log(`${beta}\t${k}\t${(k / N2).toFixed(3)}\t${obj.toFixed(4)}`);
}

console.log("\n=== Learning efficiency: Bayesian logistic regression, GD vs natural gradient ===");
console.log("iter\tGD_train\tGD_test\tNG_train\tNG_test");
const n = 400, d3 = 20, alpha = 1.0;
const X = zeros(n, d3), wTrue = new Float64Array(d3);
const colScale = new Float64Array(d3);
for (let j = 0; j < d3; j++) colScale[j] = Math.pow(10, -4 * j / (d3 - 1));
for (let i = 0; i < n; i++) for (let j = 0; j < d3; j++) X[i][j] = randn() * colScale[j];
for (let j = 0; j < d3; j++) wTrue[j] = randn();
const y = new Float64Array(n);
for (let i = 0; i < n; i++) { const z = dot(X[i], wTrue); const p = 1 / (1 + Math.exp(-z)); y[i] = rnd() < p ? 1 : 0; }
const ntr = 300;
function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
function loss(w, start, end) {
  let s = 0;
  for (let i = start; i < end; i++) {
    const z = dot(X[i], w);
    s += Math.log1p(Math.exp(-Math.abs(z))) + Math.max(z, 0) - y[i] * z;
  }
  s /= (end - start);
  let reg = 0; for (let j = 0; j < d3; j++) reg += w[j] * w[j];
  return s + 0.5 * alpha * reg;
}
function grad(w, start, end) {
  const g = new Float64Array(d3);
  for (let i = start; i < end; i++) {
    const err = sigmoid(dot(X[i], w)) - y[i];
    for (let j = 0; j < d3; j++) g[j] += err * X[i][j];
  }
  const m = end - start;
  for (let j = 0; j < d3; j++) g[j] = g[j] / m + alpha * w[j];
  return g;
}
function fisher(w, start, end) {
  const H = zeros(d3, d3);
  for (let i = start; i < end; i++) {
    const p = sigmoid(dot(X[i], w)); const wgt = p * (1 - p);
    for (let a = 0; a < d3; a++) for (let b = 0; b < d3; b++) H[a][b] += wgt * X[i][a] * X[i][b];
  }
  const m = end - start;
  for (let a = 0; a < d3; a++) for (let b = 0; b < d3; b++) H[a][b] /= m;
  for (let a = 0; a < d3; a++) H[a][a] += alpha;
  return H;
}
function solve(A, b) {
  const n = b.length;
  const M = A.map((row, i) => { const r = new Float64Array(n + 1); for (let j = 0; j < n; j++) r[j] = row[j]; r[n] = b[i]; return r; });
  for (let col = 0; col < n; col++) {
    let piv = col; for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    const tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
    const dv = M[col][col] || 1e-12;
    for (let j = col; j <= n; j++) M[col][j] /= dv;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      if (f === 0) continue;
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
    }
  }
  const x = new Float64Array(n); for (let i = 0; i < n; i++) x[i] = M[i][n];
  return x;
}
const wGD = new Float64Array(d3), wNG = new Float64Array(d3);
// GD step size: 1/L with L approx max eigenvalue of Hessian at zero + alpha
const H0 = fisher(wGD, 0, ntr);
let L = 0;
for (let i = 0; i < d3; i++) { let s = 0; for (let j = 0; j < d3; j++) s += Math.abs(H0[i][j]); if (s > L) L = s; }
const lr = 1 / L;
out.learning = [];
for (let it = 1; it <= 200; it++) {
  const g1 = grad(wGD, 0, ntr); for (let j = 0; j < d3; j++) wGD[j] -= lr * g1[j];
  const g2 = grad(wNG, 0, ntr); const H = fisher(wNG, 0, ntr); const step = solve(H, g2);
  for (let j = 0; j < d3; j++) wNG[j] -= step[j];
  if ([1, 5, 10, 20, 50, 100, 200].includes(it)) {
    const row = { iter: it, gd_train: loss(wGD, 0, ntr), gd_test: loss(wGD, ntr, n), ng_train: loss(wNG, 0, ntr), ng_test: loss(wNG, ntr, n) };
    out.learning.push(row);
    console.log(`${it}\t${row.gd_train.toFixed(4)}\t${row.gd_test.toFixed(4)}\t${row.ng_train.toFixed(4)}\t${row.ng_test.toFixed(4)}`);
  }
}

console.log("\n=== Learning efficiency: ill-conditioned quadratic, GD vs natural/Newton ===");
console.log("iter\tGD_loss\tNG_loss");
const d4 = 50;
const Hdiag = new Float64Array(d4);
for (let i = 0; i < d4; i++) Hdiag[i] = Math.pow(10, -4 * i / (d4 - 1));
const wStar = new Float64Array(d4), bq = new Float64Array(d4);
for (let i = 0; i < d4; i++) { wStar[i] = randn(); bq[i] = Hdiag[i] * wStar[i]; }
const wGD2 = new Float64Array(d4), wNG2 = new Float64Array(d4);
const lr2 = 1.0; // 1 / max H
function qloss(w) {
  let s = 0; for (let i = 0; i < d4; i++) s += 0.5 * Hdiag[i] * w[i] * w[i] - bq[i] * w[i];
  return s;
}
out.learning2 = [];
for (let it = 1; it <= 50; it++) {
  for (let i = 0; i < d4; i++) { const g = Hdiag[i] * wGD2[i] - bq[i]; wGD2[i] -= lr2 * g; }
  for (let i = 0; i < d4; i++) { const g = Hdiag[i] * wNG2[i] - bq[i]; wNG2[i] -= g / Hdiag[i]; }
  if ([1, 2, 5, 10, 20, 50].includes(it)) {
    const row = { iter: it, gd: qloss(wGD2), ng: qloss(wNG2) };
    out.learning2.push(row);
    console.log(`${it}\t${row.gd.toExponential(3)}\t${row.ng.toExponential(3)}`);
  }
}

require("fs").writeFileSync("verify_memory_results.json", JSON.stringify(out, null, 2));
console.log("\nsaved verify_memory_results.json");
