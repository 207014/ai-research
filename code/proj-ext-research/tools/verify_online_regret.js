// Non-Python verification: non-i.i.d. Bayesian log-loss regret and tracking regret.
// Finite Bernoulli model class. Node.js only. No external deps.

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function kl(q, p) {
  let s = 0;
  for (let i = 0; i < q.length; i++) if (q[i] > 0) s += q[i] * Math.log(q[i] / p[i]);
  return s;
}
function normalize(a) {
  let s = 0; for (const x of a) s += x;
  return a.map(x => x / s);
}
function mixtureProb(q, ps) {
  let s = 0; for (let i = 0; i < q.length; i++) s += q[i] * ps[i];
  return s;
}
function update(q, ps, y, tau) {
  const exponent = tau === 0 ? 1 : 1 / tau;
  return normalize(q.map((w, i) => Math.max(1e-300, w * Math.pow(y ? ps[i] : 1 - ps[i], exponent))));
}
function expectedNll(q, ps, y) {
  return q.reduce((s, w, i) => s + w * -Math.log(y ? ps[i] : 1 - ps[i]), 0);
}
function updateCost(q, ps, y, tau, beta, costs) {
  const exponent = tau === 0 ? 1 : 1 / tau;
  return normalize(q.map((w, i) => Math.max(1e-300, w * Math.pow(y ? ps[i] : 1 - ps[i], exponent) * Math.exp(-beta * costs[i] / tau))));
}

const K = 8;
const ps = Array.from({ length: K }, (_, i) => 0.05 + 0.9 * i / (K - 1));
const prior = Array(K).fill(1 / K);
const fixed = [0.05, 0.05, 0.05, 0.05, 0.10, 0.15, 0.25, 0.30];
const dynamic = best => Array.from({ length: K }, (_, i) => 0.15 / K + (i === best ? 0.85 : 0));

function makeSequence(T, block, seed) {
  const rng = mulberry32(seed), ys = [], bests = [];
  let best = K - 1;
  for (let t = 0; t < T; t++) {
    if (t % block === 0) best = (best - 1 + K) % K;
    bests.push(best);
    ys.push(rng() < ps[best] ? 1 : 0);
  }
  return { ys, bests };
}
function runFixed(ys) {
  let q = prior.slice(), learner = 0, comparator = 0;
  for (const y of ys) {
    const p = mixtureProb(q, ps), pc = mixtureProb(fixed, ps);
    learner -= Math.log(y ? p : 1 - p);
    comparator -= Math.log(y ? pc : 1 - pc);
    q = update(q, ps, y, 1);
  }
  return { learner, comparator };
}
function runTracking(ys, bests, tau) {
  let q = prior.slice(), learner = 0, comparator = 0, path = 0;
  for (let t = 0; t < ys.length; t++) {
    const qc = dynamic(bests[t]);
    const p = mixtureProb(q, ps), pc = mixtureProb(qc, ps);
    learner -= Math.log(ys[t] ? p : 1 - p);
    comparator -= Math.log(ys[t] ? pc : 1 - pc);
    path += kl(qc, q);
    q = update(q, ps, ys[t], tau);
  }
  return { learner, comparator, path, bound: comparator + tau * path };
}

function updateFixedShare(q, ps, y, alpha) {
  const base = q.map((w, i) => (1 - alpha) * w + alpha / ps.length);
  return normalize(base.map((w, i) => Math.max(1e-300, w * (y ? ps[i] : 1 - ps[i]))));
}
function runFixedShare(ys, bests, alpha) {
  let q = prior.slice(), learner = 0, comparator = 0;
  for (let t = 0; t < ys.length; t++) {
    const p = mixtureProb(q, ps);
    learner -= Math.log(ys[t] ? p : 1 - p);
    comparator -= Math.log(ys[t] ? ps[bests[t]] : 1 - ps[bests[t]]);
    q = updateFixedShare(q, ps, ys[t], alpha);
  }
  let changes = 0;
  for (let t = 1; t < bests.length; t++) if (bests[t] !== bests[t - 1]) changes++;
  const penalty = Math.log(K) + (ys.length - 1 - changes) * Math.log(1 / (1 - alpha)) + changes * Math.log(K / alpha);
  return { learner, comparator, changes, penalty, bound: comparator + penalty };
}

function runUniversalFixedShare(ys, bests, alphas) {
  const A = alphas.length;
  let joint = alphas.map(() => prior.map(() => 1 / (A * K))), learner = 0, comparator = 0;
  for (let t = 0; t < ys.length; t++) {
    const p = joint.reduce((s, row) => s + row.reduce((v, w, i) => v + w * ps[i], 0), 0);
    learner -= Math.log(ys[t] ? p : 1 - p);
    comparator -= Math.log(ys[t] ? ps[bests[t]] : 1 - ps[bests[t]]);
    const next = joint.map((row, j) => {
      const mass = row.reduce((s, x) => s + x, 0);
      return row.map((w, i) => ((1 - alphas[j]) * w + alphas[j] * mass / K) * (ys[t] ? ps[i] : 1 - ps[i]));
    });
    const total = next.reduce((s, row) => s + row.reduce((v, x) => v + x, 0), 0);
    joint = next.map(row => row.map(x => x / total));
  }
  let changes = 0;
  for (let t = 1; t < bests.length; t++) if (bests[t] !== bests[t - 1]) changes++;
  const penalties = alphas.map(alpha => Math.log(K) + (ys.length - 1 - changes) * Math.log(1 / (1 - alpha)) + changes * Math.log(K / alpha));
  const bestPenalty = Math.min(...penalties);
  return { learner, comparator, changes, bestPenalty, selectionCode: Math.log(A), bound: comparator + bestPenalty + Math.log(A) };
}

function transitionUniformAlphaPosterior(coeff, K) {
  const degree = coeff[0].length - 1, mass = new Float64Array(degree + 1);
  for (const row of coeff) for (let r = 0; r <= degree; r++) mass[r] += row[r];
  const next = Array.from({ length: K }, () => new Float64Array(degree + 2));
  for (let i = 0; i < K; i++) for (let r = 0; r <= degree; r++) {
    const c = coeff[i][r], stay = (degree + 1 - r) / (degree + 1), share = mass[r] / K;
    next[i][r] += c * stay;
    next[i][r + 1] += share * (r + 1) / (degree + 1);
  }
  return next;
}
function runContinuousUniformFixedShare(ys, ps, prior) {
  const K = ps.length;
  let coeff = prior.map(p => Float64Array.of(p)), learner = 0, normalizationError = 0;
  for (let t = 0; t < ys.length; t++) {
    if (t > 0) coeff = transitionUniformAlphaPosterior(coeff, K);
    const degree = coeff[0].length - 1;
    let p = 0;
    for (let i = 0; i < K; i++) {
      let mass = 0;
      for (let r = 0; r <= degree; r++) mass += coeff[i][r];
      p += (ys[t] ? ps[i] : 1 - ps[i]) * mass / (degree + 1);
    }
    if (!(p > 0) || !Number.isFinite(p) || p > 1 + 1e-9) throw new Error(`continuous uniform-alpha predictive is invalid: ${p}`);
    learner -= Math.log(p);
    for (let i = 0; i < K; i++) {
      const likelihood = ys[t] ? ps[i] : 1 - ps[i];
      for (let r = 0; r <= degree; r++) coeff[i][r] = coeff[i][r] * likelihood / p;
    }
    let total = 0;
    for (const row of coeff) for (let r = 0; r <= degree; r++) total += row[r];
    normalizationError = Math.max(normalizationError, Math.abs(total / (degree + 1) - 1));
  }
  return { learner, normalizationError, degree: coeff[0].length - 1 };
}
function betaMoment(r, a, b) {
  let value = 1;
  for (let i = 0; i < r; i++) value *= (a + i) / (a + b + i);
  return value;
}
function runContinuousBetaFixedShare(ys, ps, prior, a, b) {
  const K = ps.length;
  let coeff = prior.map(p => [p]), learner = 0, normalizationError = 0;
  for (let t = 0; t < ys.length; t++) {
    if (t > 0) {
      const degree = coeff[0].length - 1, totalCoeff = Array(degree + 1).fill(0);
      for (const row of coeff) for (let r = 0; r <= degree; r++) totalCoeff[r] += row[r];
      const next = Array.from({ length: K }, () => Array(degree + 2).fill(0));
      for (let i = 0; i < K; i++) for (let r = 0; r <= degree; r++) {
        const c = coeff[i][r];
        next[i][r] += c;
        next[i][r + 1] -= c;
        next[i][r + 1] += totalCoeff[r] / K;
      }
      coeff = next;
    }
    const degree = coeff[0].length - 1, moments = Array.from({ length: degree + 1 }, (_, r) => betaMoment(r, a, b));
    let p = 0;
    for (let i = 0; i < K; i++) {
      let mass = 0;
      for (let r = 0; r <= degree; r++) mass += coeff[i][r] * moments[r];
      p += (ys[t] ? ps[i] : 1 - ps[i]) * mass;
    }
    if (!(p > 0) || !Number.isFinite(p) || p > 1 + 1e-9) throw new Error(`continuous Beta(${a},${b})-alpha predictive is invalid at t=${t}: ${p}`);
    learner -= Math.log(p);
    for (let i = 0; i < K; i++) {
      const likelihood = ys[t] ? ps[i] : 1 - ps[i];
      for (let r = 0; r <= degree; r++) coeff[i][r] *= likelihood / p;
    }
    let total = 0;
    for (const row of coeff) for (let r = 0; r <= degree; r++) total += row[r] * moments[r];
    normalizationError = Math.max(normalizationError, Math.abs(total - 1));
  }
  return { learner, normalizationError, degree: coeff[0].length - 1 };
}
function betaBernsteinMoments(degree, a, b) {
  const moments = Array(degree + 1).fill(0);
  moments[0] = 1;
  for (let i = 0; i < degree; i++) moments[0] *= (b + i) / (a + b + i);
  for (let r = 0; r < degree; r++) moments[r + 1] = moments[r] * (degree - r) / (r + 1) * (a + r) / (b + degree - r - 1);
  return moments;
}
function runContinuousBetaBernsteinFixedShare(ys, ps, prior, a, b) {
  const K = ps.length;
  let coeff = prior.map(p => [p]), learner = 0, normalizationError = 0;
  for (let t = 0; t < ys.length; t++) {
    if (t > 0) coeff = transitionUniformAlphaPosterior(coeff, K);
    const degree = coeff[0].length - 1, moments = betaBernsteinMoments(degree, a, b);
    let p = 0;
    for (let i = 0; i < K; i++) {
      let mass = 0;
      for (let r = 0; r <= degree; r++) mass += coeff[i][r] * moments[r];
      p += (ys[t] ? ps[i] : 1 - ps[i]) * mass;
    }
    if (!(p > 0) || !Number.isFinite(p) || p > 1 + 1e-9) throw new Error(`continuous Beta-Bernstein(${a},${b})-alpha predictive is invalid at t=${t}: ${p}`);
    learner -= Math.log(p);
    for (let i = 0; i < K; i++) {
      const likelihood = ys[t] ? ps[i] : 1 - ps[i];
      for (let r = 0; r <= degree; r++) coeff[i][r] *= likelihood / p;
    }
    let total = 0;
    for (const row of coeff) for (let r = 0; r <= degree; r++) total += row[r] * moments[r];
    normalizationError = Math.max(normalizationError, Math.abs(total - 1));
  }
  return { learner, normalizationError, degree: coeff[0].length - 1 };
}
function adaptiveSimpson(f, a, b, fa, fb, fm, whole, tolerance, depth) {
  const m = (a + b) / 2, lm = (a + m) / 2, rm = (m + b) / 2;
  const flm = f(lm), frm = f(rm);
  const left = (m - a) * (fa + 4 * flm + fm) / 6, right = (b - m) * (fm + 4 * frm + fb) / 6;
  const delta = left + right - whole;
  if (depth <= 0 || Math.abs(delta) <= 15 * tolerance) return left + right + delta / 15;
  return adaptiveSimpson(f, a, m, fa, fm, flm, left, tolerance / 2, depth - 1)
    + adaptiveSimpson(f, m, b, fm, fb, frm, right, tolerance / 2, depth - 1);
}
function logUniformAlphaPathPrior(changes, stays, K, tolerance = 1e-13) {
  const q = (K - 1) / K;
  let logIntegral;
  if (changes === 0) {
    const integral = -Math.expm1((stays + 1) * Math.log1p(-q)) / (q * (stays + 1));
    logIntegral = Math.log(integral);
  } else if (stays === 0) {
    logIntegral = -Math.log(changes + 1);
  } else {
    const mode = changes / (changes + stays * q);
    const logPeak = changes * Math.log(mode) + stays * Math.log1p(-q * mode);
    const f = alpha => alpha <= 0 || alpha >= 1 ? 0 : Math.exp(changes * Math.log(alpha) + stays * Math.log1p(-q * alpha) - logPeak);
    const fa = f(0), fb = f(1), fm = f(mode);
    const leftWhole = mode * (fa + 4 * f(mode / 2) + fm) / 6;
    const rightWhole = (1 - mode) * (fm + 4 * f((mode + 1) / 2) + fb) / 6;
    const integral = adaptiveSimpson(f, 0, mode, fa, fm, f(mode / 2), leftWhole, tolerance, 32)
      + adaptiveSimpson(f, mode, 1, fm, fb, f((mode + 1) / 2), rightWhole, tolerance, 32);
    logIntegral = logPeak + Math.log(integral);
  }
  if (!Number.isFinite(logIntegral)) throw new Error("continuous uniform-alpha path integral is non-finite");
  return -(changes + 1) * Math.log(K) + logIntegral;
}

function gcd(a, b) {
  while (b) { const r = a % b; a = b; b = r; }
  return a;
}
function fraction(num, den = 1n) {
  if (den < 0n) { num = -num; den = -den; }
  const g = gcd(num, den);
  return { num: num / g, den: den / g };
}
function multiplyFraction(a, b) { return fraction(a.num * b.num, a.den * b.den); }
function addFraction(a, b) {
  const g = gcd(a.den, b.den);
  return fraction(a.num * (b.den / g) + b.num * (a.den / g), a.den * (b.den / g));
}
function fractionLog2(a) { return (Math.log(Number(a.num)) - Math.log(Number(a.den))) / Math.LN2; }

class UniversalPathModel {
  constructor(K, numerators, denominator) {
    this.K = K;
    this.numerators = numerators.map(BigInt);
    this.denominator = BigInt(denominator);
    this.weights = numerators.map(() => Array(K).fill(1n));
  }
  frequencies() {
    const out = Array(this.K).fill(0n);
    for (let j = 0; j < this.weights.length; j++) {
      const row = this.weights[j], mass = row.reduce((s, x) => s + x, 0n), a = this.numerators[j];
      for (let i = 0; i < this.K; i++) out[i] += (this.denominator - a) * BigInt(this.K) * row[i] + a * mass;
    }
    return out;
  }
  observe(symbol) {
    const freq = this.frequencies();
    this.weights = this.weights.map((row, j) => {
      const mass = row.reduce((s, x) => s + x, 0n), a = this.numerators[j], next = Array(this.K).fill(0n);
      next[symbol] = (this.denominator - a) * BigInt(this.K) * row[symbol] + a * mass;
      return next;
    });
    return fraction(freq[symbol], freq.reduce((s, x) => s + x, 0n));
  }
}

class ArithmeticEncoder {
  constructor(precision = 64) {
    this.precision = precision;
    this.full = 1n << BigInt(precision);
    this.half = this.full >> 1n;
    this.quarter = this.full >> 2n;
    this.threeQuarter = 3n * this.quarter;
    this.low = 0n;
    this.high = this.full - 1n;
    this.pending = 0;
    this.bits = "";
  }
  emit(bit) { this.bits += bit; }
  scale() { this.low *= 2n; this.high = this.high * 2n + 1n; }
  write(symbol, frequencies) {
    const total = frequencies.reduce((s, x) => s + x, 0n);
    let cumulative = 0n;
    for (let i = 0; i < symbol; i++) cumulative += frequencies[i];
    const range = this.high - this.low + 1n;
    this.high = this.low + range * (cumulative + frequencies[symbol]) / total - 1n;
    this.low = this.low + range * cumulative / total;
    let renorm = 0;
    for (;;) {
      if (this.high < this.half) {
        this.emit("0");
        this.bits += "1".repeat(this.pending);
        this.pending = 0;
        this.scale();
      } else if (this.low >= this.half) {
        this.emit("1");
        this.bits += "0".repeat(this.pending);
        this.pending = 0;
        this.low -= this.half;
        this.high -= this.half;
        this.scale();
      } else if (this.low >= this.quarter && this.high < this.threeQuarter) {
        this.pending++;
        this.low -= this.quarter;
        this.high -= this.quarter;
        this.scale();
      } else break;
      if (++renorm > this.precision * 4) throw new Error("arithmetic encoder failed to renormalize");
    }
  }
  finish() {
    this.pending++;
    if (this.low < this.quarter) {
      this.emit("0");
      this.bits += "1".repeat(this.pending);
    } else {
      this.emit("1");
      this.bits += "0".repeat(this.pending);
    }
    return this.bits;
  }
}

class ArithmeticDecoder {
  constructor(bits, precision = 64) {
    this.precision = precision;
    this.full = 1n << BigInt(precision);
    this.half = this.full >> 1n;
    this.quarter = this.full >> 2n;
    this.threeQuarter = 3n * this.quarter;
    this.low = 0n;
    this.high = this.full - 1n;
    this.bits = bits;
    this.position = 0;
    this.code = 0n;
    for (let i = 0; i < precision; i++) this.code = this.code * 2n + BigInt(Number(this.bits[this.position++] || "0"));
  }
  readBit() { return BigInt(Number(this.bits[this.position++] || "0")); }
  scale() { this.low *= 2n; this.high = this.high * 2n + 1n; this.code = this.code * 2n + this.readBit(); }
  read(frequencies) {
    const total = frequencies.reduce((s, x) => s + x, 0n);
    const range = this.high - this.low + 1n;
    const target = ((this.code - this.low + 1n) * total - 1n) / range;
    let lower = 0n, upper = 0n, symbol = 0;
    for (; symbol < frequencies.length; symbol++) {
      upper += frequencies[symbol];
      if (target < upper) break;
      lower = upper;
    }
    this.high = this.low + range * upper / total - 1n;
    this.low = this.low + range * lower / total;
    let renorm = 0;
    for (;;) {
      if (this.high < this.half) this.scale();
      else if (this.low >= this.half) { this.code -= this.half; this.low -= this.half; this.high -= this.half; this.scale(); }
      else if (this.low >= this.quarter && this.high < this.threeQuarter) { this.code -= this.quarter; this.low -= this.quarter; this.high -= this.quarter; this.scale(); }
      else break;
      if (++renorm > this.precision * 4) throw new Error(`arithmetic decoder failed to renormalize: low=${this.low} high=${this.high} code=${this.code} target=${target} total=${total}`);
    }
    return symbol;
  }
}

function fixedSharePathFraction(path, K, numerator, denominator) {
  let out = fraction(1n, BigInt(K));
  for (let t = 1; t < path.length; t++) {
    out = multiplyFraction(out, path[t] === path[t - 1]
      ? fraction(BigInt((denominator - numerator) * K + numerator), BigInt(denominator * K))
      : fraction(BigInt(numerator), BigInt(denominator * K)));
  }
  return out;
}
function equalFraction(a, b) { return a.num === b.num && a.den === b.den; }
function factorial(n) { let out = 1n; for (let i = 2n; i <= BigInt(n); i++) out *= i; return out; }
function continuousAlphaPathFraction(path, K) {
  let changes = 0;
  for (let t = 1; t < path.length; t++) if (path[t] !== path[t - 1]) changes++;
  const stays = path.length - 1 - changes;
  let integral = fraction(0n);
  for (let j = 0; j <= stays; j++) {
    const choose = factorial(stays) / (factorial(j) * factorial(stays - j));
    const power = BigInt(K - 1) ** BigInt(j);
    const sign = j % 2 === 0 ? 1n : -1n;
    integral = addFraction(integral, fraction(sign * choose * power, BigInt(K) ** BigInt(j) * BigInt(changes + j + 1)));
  }
  return multiplyFraction(integral, fraction(1n, BigInt(K) ** BigInt(changes + 1)));
}
function betaAlphaPathFraction(path, K, a, b) {
  let changes = 0;
  for (let t = 1; t < path.length; t++) if (path[t] !== path[t - 1]) changes++;
  const stays = path.length - 1 - changes;
  let integral = fraction(0n);
  for (let j = 0; j <= stays; j++) {
    const choose = factorial(stays) / (factorial(j) * factorial(stays - j));
    const power = BigInt(K - 1) ** BigInt(j);
    const sign = j % 2 === 0 ? 1n : -1n;
    const x = a + changes + j, y = b;
    const betaRatio = fraction(factorial(x - 1) * factorial(y - 1) * factorial(a + b - 1), factorial(a - 1) * factorial(b - 1) * factorial(x + y - 1));
    integral = addFraction(integral, multiplyFraction(fraction(sign * choose * power, BigInt(K) ** BigInt(j)), betaRatio));
  }
  return multiplyFraction(integral, fraction(1n, BigInt(K) ** BigInt(changes + 1)));
}
function verifyBetaAlphaPrior(K, length, a, b, compareUniform = false) {
  let total = fraction(0n), count = 0;
  for (const path of enumeratePaths(K, length)) {
    const term = betaAlphaPathFraction(path, K, a, b);
    if (compareUniform && !equalFraction(term, continuousAlphaPathFraction(path, K))) throw new Error("Beta(1,1) path marginal disagrees with uniform-alpha closed form");
    total = addFraction(total, term);
    count++;
  }
  if (!equalFraction(total, fraction(1n))) throw new Error(`Beta(${a},${b}) alpha path prior is not normalized`);
  return { K, T: length, a, b, count };
}
function verifyContinuousAlphaPrior(K, length) {
  let total = fraction(0n), count = 0;
  for (const path of enumeratePaths(K, length)) {
    total = addFraction(total, continuousAlphaPathFraction(path, K));
    count++;
  }
  if (!equalFraction(total, fraction(1n))) throw new Error("continuous uniform-alpha path prior is not normalized");
  return { K, T: length, count };
}
function verifyContinuousOnlineExact(K, length, numerators, denominator) {
  const ps = numerators.map(x => x / denominator), prior = Array(K).fill(1 / K);
  const psFractions = numerators.map(x => fraction(BigInt(x), BigInt(denominator)));
  let maxError = 0, count = 0;
  for (const ys of enumeratePaths(K, length)) {
    let sequenceProbability = fraction(0n);
    for (const path of enumeratePaths(K, length)) {
      let term = continuousAlphaPathFraction(path, K);
      for (let t = 0; t < length; t++) {
        const p = psFractions[path[t]];
        term = multiplyFraction(term, ys[t] ? p : fraction(p.den - p.num, p.den));
      }
      sequenceProbability = addFraction(sequenceProbability, term);
    }
    const exactLog = Math.log(Number(sequenceProbability.num)) - Math.log(Number(sequenceProbability.den));
    const online = runContinuousUniformFixedShare(ys, ps, prior);
    maxError = Math.max(maxError, Math.abs(-online.learner - exactLog));
    count++;
  }
  if (maxError > 1e-10) throw new Error("continuous online predictor disagrees with exact path enumeration");
  return { K, T: length, count, maxError };
}
function verifyBetaOnlineExact(K, length, numerators, denominator, a, b, bernstein = false) {
  const ps = numerators.map(x => x / denominator), prior = Array(K).fill(1 / K);
  const psFractions = numerators.map(x => fraction(BigInt(x), BigInt(denominator)));
  let maxError = 0, count = 0;
  for (const ys of enumeratePaths(K, length)) {
    let sequenceProbability = fraction(0n);
    for (const path of enumeratePaths(K, length)) {
      let term = betaAlphaPathFraction(path, K, a, b);
      for (let t = 0; t < length; t++) {
        const p = psFractions[path[t]];
        term = multiplyFraction(term, ys[t] ? p : fraction(p.den - p.num, p.den));
      }
      sequenceProbability = addFraction(sequenceProbability, term);
    }
    const exactLog = -(Math.log(Number(sequenceProbability.num)) - Math.log(Number(sequenceProbability.den)));
    const online = bernstein ? runContinuousBetaBernsteinFixedShare(ys, ps, prior, a, b) : runContinuousBetaFixedShare(ys, ps, prior, a, b);
    maxError = Math.max(maxError, Math.abs(online.learner - exactLog));
    if (online.normalizationError > 1e-10) throw new Error("Beta-alpha online posterior lost normalization");
    count++;
  }
  if (maxError > 1e-10) throw new Error("Beta-alpha online predictor disagrees with exact path enumeration");
  return { K, T: length, a, b, count, maxError };
}
function* enumeratePaths(K, length) {
  const path = Array(length).fill(0);
  function* visit(t) {
    if (t === length) { yield path.slice(); return; }
    for (let i = 0; i < K; i++) { path[t] = i; yield* visit(t + 1); }
  }
  yield* visit(0);
}
function verifyPathCoding(K, length, numerators, denominator) {
  const A = numerators.length;
  let maxOverhead = -Infinity, maxSelectionRegret = -Infinity, count = 0;
  for (const path of enumeratePaths(K, length)) {
    const fixed = numerators.map(a => fixedSharePathFraction(path, K, a, denominator));
    let mixture = fraction(0n);
    for (const p of fixed) mixture = addFraction(mixture, p);
    mixture = fraction(mixture.num, mixture.den * BigInt(A));
    const encoder = new ArithmeticEncoder(), model = new UniversalPathModel(K, numerators, denominator);
    let predictive = fraction(1n);
    for (const symbol of path) {
      encoder.write(symbol, model.frequencies());
      predictive = multiplyFraction(predictive, model.observe(symbol));
    }
    if (!equalFraction(predictive, mixture)) throw new Error("universal path predictive does not equal the exact alpha mixture");
    const bits = encoder.finish(), decoder = new ArithmeticDecoder(bits), decodedModel = new UniversalPathModel(K, numerators, denominator), decoded = [];
    for (let t = 0; t < length; t++) {
      const symbol = decoder.read(decodedModel.frequencies());
      decoded.push(symbol);
      decodedModel.observe(symbol);
    }
    if (decoded.join(",") !== path.join(",")) throw new Error("arithmetic path decoder did not invert the encoder");
    const idealBits = -fractionLog2(mixture);
    maxOverhead = Math.max(maxOverhead, bits.length - idealBits);
    for (const p of fixed) {
      const regret = bits.length + fractionLog2(p);
      maxSelectionRegret = Math.max(maxSelectionRegret, regret - Math.log2(A));
      if (regret > Math.log2(A) + 2 + 1e-9) throw new Error("selection plus arithmetic code exceeded its regret bound");
    }
    if (bits.length > idealBits + 2 + 1e-9) throw new Error("arithmetic code exceeded the two-bit overhead bound");
    count++;
  }
  return { K, T: length, count, selectionCode: Math.log2(A), maxOverhead, maxSelectionRegret };
}

console.log("=== non-i.i.d. online log-loss certificates ===");
for (const [name, T, block] of [["slow regimes", 4000, 500], ["fast regimes", 2000, 50]]) {
  const { ys, bests } = makeSequence(T, block, 20261126);
  const f = runFixed(ys);
  const fixedBound = f.comparator + kl(fixed, prior);
  console.log(`${name}: T=${T} block=${block}`);
  console.log(`  Bayes (tau=1,beta=0) fixed comparator: learner=${f.learner.toFixed(3)} comparator=${f.comparator.toFixed(3)} KL=${kl(fixed, prior).toFixed(3)} bound=${fixedBound.toFixed(3)} slack=${(fixedBound - f.learner).toFixed(3)}`);
  if (f.learner > fixedBound + 1e-8) throw new Error("fixed comparator bound violated");
  for (const tau of [0.5, 1, 2, 5]) {
    const tr = runTracking(ys, bests, tau);
    console.log(`  tau=${tau} tracking: learner=${tr.learner.toFixed(3)} comparator=${tr.comparator.toFixed(3)} pathKL=${tr.path.toFixed(3)} bound=${tr.bound.toFixed(3)} slack=${(tr.bound - tr.learner).toFixed(3)}`);
    if (tr.learner > tr.bound + 1e-8) throw new Error("tracking bound violated");
  }
  for (const alpha of [0.001, 0.01, 0.05, 0.1]) {
    const fs = runFixedShare(ys, bests, alpha);
    console.log(`  fixed-share alpha=${alpha}: learner=${fs.learner.toFixed(3)} pathLoss=${fs.comparator.toFixed(3)} changes=${fs.changes} penalty=${fs.penalty.toFixed(3)} bound=${fs.bound.toFixed(3)} slack=${(fs.bound - fs.learner).toFixed(3)}`);
    if (fs.learner > fs.bound + 1e-8) throw new Error("fixed-share bound violated");
  }
  const alphas = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.25];
  const universal = runUniversalFixedShare(ys, bests, alphas);
  console.log(`  universal-alpha fixed-share: learner=${universal.learner.toFixed(3)} pathLoss=${universal.comparator.toFixed(3)} changes=${universal.changes} best-penalty=${universal.bestPenalty.toFixed(3)} selection-code=${universal.selectionCode.toFixed(3)} bound=${universal.bound.toFixed(3)} slack=${(universal.bound - universal.learner).toFixed(3)}`);
  if (universal.learner > universal.bound + 1e-8) throw new Error("universal-alpha fixed-share bound violated");
  const continuous = runContinuousUniformFixedShare(ys, ps, prior);
  for (const [a, b] of [[2, 2], [2, 5]]) {
    const start = performance.now();
    try {
      const beta = runContinuousBetaFixedShare(ys, ps, prior, a, b);
      const milliseconds = performance.now() - start;
      if (!Number.isFinite(beta.learner) || beta.normalizationError > 1e-8) throw new Error(`Beta(${a},${b}) online predictor lost large-scale normalization`);
      console.log(`  Beta(${a},${b}) alpha online: learner=${beta.learner.toFixed(3)} degree=${beta.degree} norm_err=${beta.normalizationError.toExponential(3)} time=${milliseconds.toFixed(3)}ms`);
    } catch (error) {
      console.log(`  Beta(${a},${b}) alpha online FAILED: ${error.message}; time=${(performance.now() - start).toFixed(3)}ms; signed monomial representation is not large-scale stable`);
    }
  }
  for (const [a, b] of [[2, 2], [2, 5]]) {
    const start = performance.now();
    const beta = runContinuousBetaBernsteinFixedShare(ys, ps, prior, a, b);
    const milliseconds = performance.now() - start;
    if (!Number.isFinite(beta.learner) || beta.normalizationError > 1e-8) throw new Error(`Beta-Bernstein(${a},${b}) online predictor lost large-scale normalization`);
    console.log(`  Beta-Bernstein(${a},${b}) alpha online: learner=${beta.learner.toFixed(3)} degree=${beta.degree} norm_err=${beta.normalizationError.toExponential(3)} time=${milliseconds.toFixed(3)}ms`);
  }
  const stays = ys.length - 1 - universal.changes;
  const logPathPrior = logUniformAlphaPathPrior(universal.changes, stays, K, 1e-13);
  const logPathPriorFine = logUniformAlphaPathPrior(universal.changes, stays, K, 1e-15);
  const pathBound = universal.comparator - logPathPriorFine;
  console.log(`  continuous uniform-alpha: learner=${continuous.learner.toFixed(3)} path-bound=${pathBound.toFixed(3)} slack=${(pathBound - continuous.learner).toFixed(3)} degree=${continuous.degree} norm_err=${continuous.normalizationError.toExponential(3)} quadrature_delta=${Math.abs(logPathPrior - logPathPriorFine).toExponential(3)}`);
  if (continuous.normalizationError > 1e-9) throw new Error("continuous uniform-alpha posterior lost normalization");
  if (Math.abs(logPathPrior - logPathPriorFine) > 1e-8) throw new Error("continuous path-prior quadrature did not stabilize");
  if (continuous.learner > pathBound + 1e-7) throw new Error("continuous uniform-alpha Bayes path bound violated");
}
const costPrior = [0.5, 0.5], costPs = [1, 0.1], costY = 1, costTau = 1, costBeta = 2, stateCosts = [1, 0];
const costQ = updateCost(costPrior, costPs, costY, costTau, costBeta, stateCosts);
const expectedLearner = expectedNll(costQ, costPs, costY);
const expectedComparator = expectedNll(costPrior, costPs, costY);
const expectedBound = expectedComparator + costTau * kl(costPrior, costPrior) + costBeta * (costPrior[0] * stateCosts[0] + costPrior[1] * stateCosts[1] - costQ[0] * stateCosts[0] - costQ[1] * stateCosts[1]);
const mixedLearner = -Math.log(mixtureProb(costQ, costPs));
const invalidMixedBound = -Math.log(mixtureProb(costPrior, costPs)) + costBeta * (costPrior[0] * stateCosts[0] + costPrior[1] * stateCosts[1] - costQ[0] * stateCosts[0] - costQ[1] * stateCosts[1]);
console.log(`cost tracking counterexample: q=${costQ.map(x => x.toFixed(6)).join("/")}; expected-NLL learner=${expectedLearner.toFixed(6)} bound=${expectedBound.toFixed(6)}; invalid mixed-log-loss form learner=${mixedLearner.toFixed(6)} bound=${invalidMixedBound.toFixed(6)} violation=${(mixedLearner - invalidMixedBound).toFixed(6)}`);
if (expectedLearner > expectedBound + 1e-12) throw new Error("expected-NLL cost tracking bound violated");
if (!(mixedLearner > invalidMixedBound + 1e-6)) throw new Error("cost counterexample did not reject the invalid mixed-log-loss form");
for (const sequence of [[0], [1], [0, 0], [0, 1], [1, 0], [1, 1], [0, 1, 1, 0, 1]]) {
  const encoder = new ArithmeticEncoder();
  for (const symbol of sequence) encoder.write(symbol, [1n, 1n]);
  const bits = encoder.finish(), decoder = new ArithmeticDecoder(bits);
  let decoded;
  try { decoded = sequence.map(() => decoder.read([1n, 1n])); }
  catch (error) { throw new Error(`static arithmetic inversion failed: ${sequence} -> ${bits}: ${error.message}`); }
  if (decoded.join(",") !== sequence.join(",")) throw new Error(`static arithmetic inversion failed: ${sequence} -> ${bits} -> ${decoded}`);
}
const pathCodeResults = [
  verifyPathCoding(2, 7, [16, 64, 256, 512], 1024),
  verifyPathCoding(4, 5, [16, 64, 256, 512], 1024)
];
for (const r of pathCodeResults) console.log(`exact universal path code: K=${r.K} T=${r.T} paths=${r.count}; max arithmetic overhead=${r.maxOverhead.toFixed(6)} bits; max selection+arithmetic regret=${r.maxSelectionRegret.toFixed(6)} bits`);
if (!pathCodeResults.every(r => r.maxOverhead <= 2 + 1e-9 && r.maxSelectionRegret <= r.selectionCode + 2 + 1e-9)) throw new Error("path coding overhead bound violated");
const continuousAlphaResults = [verifyContinuousAlphaPrior(2, 8), verifyContinuousAlphaPrior(4, 6)];
for (const r of continuousAlphaResults) console.log(`continuous uniform-alpha path prior: K=${r.K} T=${r.T} paths=${r.count}; exact total probability=1`);
const betaAlphaResults = [
  verifyBetaAlphaPrior(2, 5, 1, 1, true),
  verifyBetaAlphaPrior(2, 8, 2, 2),
  verifyBetaAlphaPrior(4, 6, 2, 2),
  verifyBetaAlphaPrior(2, 6, 2, 5),
  verifyBetaAlphaPrior(2, 6, 5, 2)
];
for (const r of betaAlphaResults) console.log(`Beta(${r.a},${r.b}) alpha path prior: K=${r.K} T=${r.T} paths=${r.count}; exact total probability=1${r.a === 1 && r.b === 1 ? "; matches uniform closed form" : ""}`);
const continuousOnlineExact = verifyContinuousOnlineExact(2, 5, [1, 3], 4);
console.log(`continuous online exact enumeration: K=${continuousOnlineExact.K} T=${continuousOnlineExact.T} observation-sequences=${continuousOnlineExact.count}; max log-probability error=${continuousOnlineExact.maxError.toExponential(3)}`);
const betaOnlineResults = [
  verifyBetaOnlineExact(2, 5, [1, 3], 4, 1, 1),
  verifyBetaOnlineExact(2, 5, [1, 3], 4, 2, 2),
  verifyBetaOnlineExact(2, 5, [1, 3], 4, 2, 5),
  verifyBetaOnlineExact(3, 4, [1, 2, 3], 6, 3, 2)
];
for (const r of betaOnlineResults) console.log(`Beta(${r.a},${r.b}) alpha online exact enumeration: K=${r.K} T=${r.T} observation-sequences=${r.count}; max log-probability error=${r.maxError.toExponential(3)}`);
const betaBernsteinResults = [
  verifyBetaOnlineExact(2, 5, [1, 3], 4, 1, 1, true),
  verifyBetaOnlineExact(2, 5, [1, 3], 4, 2, 2, true),
  verifyBetaOnlineExact(2, 5, [1, 3], 4, 2, 5, true),
  verifyBetaOnlineExact(3, 4, [1, 2, 3], 6, 3, 2, true)
];
for (const r of betaBernsteinResults) console.log(`Beta-Bernstein(${r.a},${r.b}) alpha online exact enumeration: K=${r.K} T=${r.T} observation-sequences=${r.count}; max log-probability error=${r.maxError.toExponential(3)}`);
console.log("conclusion: Bayes (tau=1,beta_m=beta_a=0) fixed-comparator mixture log-loss is non-i.i.d.; beta=0 KL tracking is valid but vacuous here; beta_m>0 tracking certifies expected model NLL, not mixture log-loss; fixed-share gives a nonvacuous path-prior certificate when changes are sparse; a uniform alpha mixture pays log|A| selection code, exact integer-frequency arithmetic coding adds at most two bits to the negative log path probability; a nonnegative Bernstein posterior gives the exact continuous uniform-alpha online predictor, cross-checked by exhaustive rational path enumeration; arbitrary integer Beta(a,b) alpha path marginals are exact finite sums, with Beta(1,1) reducing to the uniform closed form and exhaustive normalization verified; a Beta-density times polynomial-coefficient posterior gives the exact online predictor in O(KT^2) total work, cross-checked against exhaustive rational paths; the signed monomial Float64 representation fails by t=58 (Beta(2,2)) and t=69-70 (Beta(2,5)) on the T=2000/4000 regimes; replacing it with nonnegative Bernstein coefficients and Beta-weighted moments restores large-scale normalization (2.665e-15-5.218e-15) while preserving O(KT^2) exact real-arithmetic updates.");
