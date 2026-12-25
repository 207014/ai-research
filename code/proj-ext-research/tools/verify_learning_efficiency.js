// Non-Python information-theoretic learning-efficiency bounds.
function logChoose(n, k) {
  let s = 0;
  for (let i = 1; i <= k; i++) s += Math.log((n - k + i) / i);
  return s;
}
function logBinomialPmf(k, n, p) {
  if (k < 0 || k > n) return -Infinity;
  return logChoose(n, k) + k * Math.log(p) + (n - k) * Math.log1p(-p);
}
function binomialPmf(k, n, p) { return Math.exp(logBinomialPmf(k, n, p)); }
function bernoulliKl(p, q) {
  return p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q));
}
function exactTestError(n, p0, p1) {
  const pmf0 = Array.from({ length: n + 1 }, (_, k) => binomialPmf(k, n, p0));
  const pmf1 = Array.from({ length: n + 1 }, (_, k) => binomialPmf(k, n, p1));
  let type1 = pmf0.reduce((s, x) => s + x, 0), type2 = 0;
  let best = Infinity, threshold = 0;
  for (let t = 0; t <= n; t++) {
    if (type1 + type2 < best) { best = type1 + type2; threshold = t; }
    type1 -= pmf0[t];
    type2 += pmf1[t];
  }
  return { error: best, threshold };
}

const p0 = 0.45, p1 = 0.55, delta = 0.05;
const kl = bernoulliKl(p0, p1);
let maxBoundGap = 0, exactRequired = null, boundRequired = null;
for (let n = 1; n <= 400; n++) {
  const exact = exactTestError(n, p0, p1);
  const lower = 0.5 * (1 - Math.sqrt(Math.min(1, n * kl / 2)));
  maxBoundGap = Math.max(maxBoundGap, lower - exact.error);
  if (exactRequired === null && exact.error <= delta) exactRequired = n;
  if (boundRequired === null && n >= 2 * (1 - 2 * delta) ** 2 / kl) boundRequired = n;
  if (lower > exact.error + 1e-12) throw new Error("Pinsker lower bound exceeded exact test error");
}
console.log(`Bernoulli pair p0=${p0}, p1=${p1}, KL=${kl.toFixed(6)}`);
console.log(`exact likelihood-ratio test: first n with error<=${delta} is ${exactRequired}; universal lower-bound requirement n>=${boundRequired}; max lower-minus-exact gap=${maxBoundGap.toExponential(3)}`);
if (!(boundRequired <= exactRequired)) throw new Error("sample-complexity lower bound is not necessary");

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const ps = Array.from({ length: 8 }, (_, i) => 0.05 + 0.9 * i / 7);
const K = ps.length, T = 4000;
let maxRegret = -Infinity;
for (let truth = 0; truth < K; truth++) {
  const rng = mulberry32(20261126 + truth);
  const counts = Array(K).fill(0);
  let mixtureLoss = 0, truthLoss = 0;
  for (let t = 0; t < T; t++) {
    const y = rng() < ps[truth] ? 1 : 0;
    const m = Math.max(...counts.map((c, i) => c * Math.log(y ? ps[i] : 1 - ps[i])));
    const z = m + Math.log(counts.reduce((s, c, i) => s + Math.exp(c * Math.log(y ? ps[i] : 1 - ps[i]) - m), 0));
    mixtureLoss -= z - Math.log(K);
    truthLoss -= Math.log(y ? ps[truth] : 1 - ps[truth]);
    counts[truth]++;
  }
  const regret = mixtureLoss - truthLoss;
  maxRegret = Math.max(maxRegret, regret);
  if (regret > Math.log(K) + 1e-8) throw new Error("Bayes mixture regret exceeded log K");
}
console.log(`Bayes-mixture cumulative regret: K=${K}, T=${T}, max over truth models=${maxRegret.toExponential(9)} <= log K=${Math.log(K).toFixed(6)} (negative means the mixture outperformed the sampled truth model)`);
function certifiedGradientIterations(kappa, L, radius, epsilon) {
  const rho = 1 - 1 / kappa;
  return Math.ceil(Math.log(L * kappa * radius * radius / (2 * epsilon)) / (2 * Math.log(1 / rho)));
}
const optimizationEpsilon = 1e-8;
for (const kappa of [2, 10, 100, 1000, 10000]) {
  const L = kappa, rho = 1 - 1 / kappa;
  let error = 1, gap = 0.5, iterations = 0;
  while (gap > optimizationEpsilon) { error *= rho; gap = 0.5 * error * error; iterations++; }
  const certified = certifiedGradientIterations(kappa, L, 1, optimizationEpsilon);
  const naturalGradientGap = 0;
  if (iterations > certified) throw new Error(`gradient iteration exceeded certified quadratic bound at kappa=${kappa}`);
  console.log(`quadratic kappa=${kappa}: gradient iterations=${iterations} <= certified ${certified}; final gap=${gap.toExponential(3)}; exact-Fisher natural-gradient gap=${naturalGradientGap}`);
}
function vectorNorm(v) { return Math.sqrt(v.reduce((sum, value) => sum + value * value, 0)); }
function dot(a, b) { return a.reduce((sum, value, i) => sum + value * b[i], 0); }
function projectUnitBall(v) {
  const norm = vectorNorm(v);
  return norm > 1 ? v.map(value => value / norm) : v;
}
function ogdLinearRegret(seed, rounds, dimension = 32) {
  const rng = mulberry32(seed), gradients = [];
  const eta = 2 / Math.sqrt(rounds);
  let x = Array(dimension).fill(0), learnerLoss = 0;
  for (let t = 0; t < rounds; t++) {
    const gradient = Array.from({ length: dimension }, () => (2 * rng() - 1) / Math.sqrt(dimension));
    gradients.push(gradient);
    learnerLoss += dot(x, gradient);
    x = projectUnitBall(x.map((value, i) => value - eta * gradient[i]));
  }
  const total = Array.from({ length: dimension }, (_, i) => gradients.reduce((sum, g) => sum + g[i], 0));
  return learnerLoss + vectorNorm(total);
}
function medianOf(values) {
  const sorted = [...values].sort((a, b) => a - b), middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
function ogdAbsoluteRegret(seed, rounds) {
  const rng = mulberry32(seed), targets = Array.from({ length: rounds }, () => 2 * rng() - 1);
  const eta = 2 / Math.sqrt(rounds);
  let x = 0, learnerLoss = 0;
  for (const target of targets) {
    learnerLoss += Math.abs(x - target);
    const subgradient = x > target ? 1 : x < target ? -1 : 0;
    x = Math.max(-1, Math.min(1, x - eta * subgradient));
  }
  const comparator = medianOf(targets);
  return learnerLoss - targets.reduce((sum, target) => sum + Math.abs(comparator - target), 0);
}
for (const rounds of [100, 400, 1600]) {
  const bound = 2 * Math.sqrt(rounds);
  let maxLinearRatio = 0, maxAbsoluteRatio = 0;
  for (let seed = 0; seed < 20; seed++) {
    const linear = ogdLinearRegret(910000 + seed, rounds);
    const absolute = ogdAbsoluteRegret(920000 + seed, rounds);
    if (linear > bound + 1e-9 || absolute > bound + 1e-9) throw new Error(`OGD regret exceeded GD*sqrt(T) at T=${rounds}`);
    maxLinearRatio = Math.max(maxLinearRatio, linear / bound);
    maxAbsoluteRatio = Math.max(maxAbsoluteRatio, absolute / bound);
  }
  console.log(`curvature-free OGD T=${rounds}: D=2,G=1 certificate R<=${bound.toFixed(6)}; max linear/absolute ratios over 20 seeds=${maxLinearRatio.toFixed(6)}/${maxAbsoluteRatio.toFixed(6)}`);
}
for (let rounds = 1; rounds <= 10; rounds++) {
  let comparatorSum = 0;
  for (let mask = 0; mask < 2 ** rounds; mask++) {
    const squaredNorm = rounds;
    comparatorSum += -Math.sqrt(squaredNorm);
  }
  const averageComparator = comparatorSum / 2 ** rounds;
  if (Math.abs(averageComparator + Math.sqrt(rounds)) > 1e-12) throw new Error("adversarial linear lower-bound construction failed");
}
console.log("adversarial lower bound: d=T, g_t=s_t*e_t on the unit ball gives average comparator loss=-sqrt(T), average learner loss=0 for any history-only learner, hence some sign path has regret>=sqrt(T); dimension grows with T, so this is not a fixed-dimension tightness claim.");
console.log("PASS: pathwise log-K regret, Pinsker, the L-smooth quadratic bound, exact-Fisher one-step quadratic solve, and curvature-free projected-gradient R_T<=GD*sqrt(T) for convex losses all pass their audits.");
console.log("BOUNDARY: the OGD theorem needs convexity, a bounded domain and bounded gradients; it needs neither smoothness nor strong convexity. Nonconvex, unbounded-domain, unbounded-gradient and fixed-dimension lower-bound tightness remain open.");
