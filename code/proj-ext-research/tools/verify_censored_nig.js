// Non-Python deterministic quadrature audit for right-censored NIG posteriors.
const { lgamma, regularizedBeta } = require("./verify_temporal_git.js");
function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return sign * y;
}
function normalCdf(x) { return 0.5 * (1 + erfApprox(x / Math.SQRT2)); }
function normalCdfRef(x) {
  const sign = x < 0 ? -1 : 1;
  const a = Math.min(Math.abs(x), 8);
  const n = 128, h = a / n;
  const phi = t => Math.exp(-0.5 * t * t) / Math.sqrt(2 * Math.PI);
  let sum = phi(0) + phi(a);
  for (let i = 1; i < n; i++) sum += (i % 2 ? 4 : 2) * phi(i * h);
  const integral = sum * h / 3;
  return Math.max(0, Math.min(1, 0.5 + sign * integral));
}
function normalLogPdf(x) { return -0.5 * Math.log(2 * Math.PI) - 0.5 * x * x; }
function logsumexp(values) {
  const m = Math.max(...values);
  return m + Math.log(values.reduce((s, x) => s + Math.exp(x - m), 0));
}

class CensoredNig {
  constructor(prior) {
    this.prior = { ...prior };
    this.n = 0;
    this.mean = 0;
    this.m2 = 0;
    this.thresholds = [];
    this.pendingThreshold = null;
    this.order = prior.order || 128;
    this.uSigma = prior.uSigma || 12;
    this.zLimit = prior.zLimit || 10;
    this.normalCdf = prior.normalCdf || normalCdf;
    this.grid = null;
  }
  clone() {
    const m = new CensoredNig({ ...this.prior, order: this.order });
    m.n = this.n; m.mean = this.mean; m.m2 = this.m2;
    m.uSigma = this.uSigma; m.zLimit = this.zLimit; m.normalCdf = this.normalCdf;
    m.thresholds = this.thresholds.slice();
    m.pendingThreshold = this.pendingThreshold;
    return m;
  }
  observe(x) {
    this.n++;
    const delta = x - this.mean;
    this.mean += delta / this.n;
    this.m2 += delta * (x - this.mean);
    this.pendingThreshold = null;
    this.grid = null;
  }
  decay(factor) {
    this.n *= factor;
    this.m2 *= factor;
    this.grid = null;
  }
  censorPending(a) {
    if (!Number.isFinite(a)) throw new Error("non-finite pending censoring threshold");
    this.pendingThreshold = this.pendingThreshold === null ? a : Math.max(this.pendingThreshold, a);
    this.grid = null;
  }
  censor(a) {
    if (!Number.isFinite(a)) throw new Error("non-finite censoring threshold");
    this.thresholds.push(a);
    this.grid = null;
  }
  hyper() {
    const p = this.prior;
    const kappa = p.kappa + this.n;
    const mu = (p.kappa * p.mu + this.n * this.mean) / kappa;
    const alpha = p.alpha + this.n / 2;
    const beta = p.beta + this.m2 / 2 + p.kappa * this.n / (2 * kappa) * (this.mean - p.mu) ** 2;
    return { kappa, mu, alpha, beta };
  }
  build(order = this.order) {
    const { kappa, mu, alpha, beta } = this.hyper();
    const uCenter = Math.log(alpha / beta);
    const uSpread = this.uSigma / Math.sqrt(alpha);
    const uLow = uCenter - uSpread, uHigh = uCenter + uSpread;
    const du = (uHigh - uLow) / order;
    const dz = 2 * this.zLimit / order;
    const nodes = [];
    const thresholds = this.pendingThreshold === null ? this.thresholds : [...this.thresholds, this.pendingThreshold];
    for (let i = 0; i < order; i++) {
      const u = uLow + (i + 0.5) * du;
      const lambda = Math.exp(u);
      const logGammaU = alpha * u - beta * lambda;
      for (let j = 0; j < order; j++) {
        const z = -this.zLimit + (j + 0.5) * dz;
        const mean = mu + z / Math.sqrt(kappa * lambda);
        let logw = logGammaU + normalLogPdf(z);
        for (const a of thresholds) {
          const sf = this.normalCdf(Math.sqrt(lambda) * (mean - a));
          if (sf <= 0) { logw = -Infinity; break; }
          logw += Math.log(sf);
        }
        nodes.push({ mean, lambda, logw });
      }
    }
    const norm = logsumexp(nodes.map(x => x.logw));
    return nodes.map(x => ({ mean: x.mean, lambda: x.lambda, w: Math.exp(x.logw - norm) }));
  }
  weights() {
    if (!this.grid) this.grid = this.build(this.order);
    return this.grid;
  }
  logDensity(y) {
    const grid = this.weights();
    return logsumexp(grid.map(x => Math.log(x.w) + normalLogPdf((y - x.mean) * Math.sqrt(x.lambda)) + 0.5 * Math.log(x.lambda)));
  }
  sf(a) {
    return this.weights().reduce((s, x) => s + x.w * this.normalCdf(Math.sqrt(x.lambda) * (x.mean - a)), 0);
  }
}

module.exports = { CensoredNig, normalCdf, normalCdfRef, normalLogPdf };

if (require.main === module) {
const prior = { mu: 0, kappa: 1, alpha: 2, beta: 1 };
const base = new CensoredNig(prior);
const exactYs = [-1.2, -0.4, 0.3, 0.8, 1.1];
for (const y of exactYs) base.observe(y);
const h = base.hyper();
const analyticScale = Math.sqrt(h.beta * (h.kappa + 1) / (h.alpha * h.kappa));
const testYs = [-3, -1, 0, 1, 3];
let densityError = 0, sfError = 0;
for (const y of testYs) {
  const z = (y - h.mu) / analyticScale;
  const logPdf = lgamma((2 * h.alpha + 1) / 2) - lgamma(h.alpha) - 0.5 * Math.log(2 * h.alpha * Math.PI) - Math.log(analyticScale) - (2 * h.alpha + 1) / 2 * Math.log1p(z * z / (2 * h.alpha));
  const approxPdf = base.logDensity(y);
  densityError = Math.max(densityError, Math.abs(approxPdf - logPdf));
  const analyticSf = 0.5 * regularizedBeta(h.alpha, 0.5, 2 * h.alpha / (2 * h.alpha + z * z));
  sfError = Math.max(sfError, Math.abs(base.sf(y) - (z >= 0 ? analyticSf : 1 - analyticSf)));
}
console.log(`uncensored NIG quadrature: order=${base.order}, max log-density error=${densityError.toExponential(3)}, max SF error=${sfError.toExponential(3)}`);
if (densityError > 2e-3 || sfError > 2e-4) throw new Error("uncensored quadrature does not approximate the analytic Student-t");

const threshold = 0.5;
const censored = base.clone();
censored.censor(threshold);
const baseGrid = base.weights();
const censorMass = baseGrid.reduce((s, x) => s + x.w * normalCdf(Math.sqrt(x.lambda) * (x.mean - threshold)), 0);
let censoringError = Math.abs(censorMass - base.sf(threshold));
for (const d of [0.6, 1, 2, 4]) {
  const jointMass = baseGrid.reduce((s, x) => s + x.w * normalCdf(Math.sqrt(x.lambda) * (x.mean - threshold)) * normalCdf(Math.sqrt(x.lambda) * (x.mean - d)), 0);
  censoringError = Math.max(censoringError, Math.abs(censored.sf(d) - jointMass / censorMass));
}
console.log(`right-censored parameter posterior: max normalizer/joint-SF error=${censoringError.toExponential(3)}`);
if (censoringError > 2e-8) throw new Error("censored quadrature failed the parameter-posterior identity");

const pendingTwice = base.clone(); pendingTwice.censorPending(0.2); pendingTwice.censorPending(0.5);
const pendingOnce = base.clone(); pendingOnce.censorPending(0.5);
let pendingError = 0;
for (const d of [0.6, 1, 2, 4]) pendingError = Math.max(pendingError, Math.abs(pendingTwice.sf(d) - pendingOnce.sf(d)));
console.log(`pending-threshold max semantics: error=${pendingError.toExponential(3)}`);
if (pendingError > 1e-12) throw new Error("repeated pending censoring was incorrectly multiplied");

const refined = base.clone(); refined.order = 192;
const coarse = base.clone(); coarse.order = 96;
let refinementError = 0;
for (const y of testYs) refinementError = Math.max(refinementError, Math.abs(coarse.logDensity(y) - refined.logDensity(y)));
const coarseC = base.clone(); coarseC.order = 96; coarseC.censor(threshold);
const fineC = base.clone(); fineC.order = 192; fineC.censor(threshold);
for (const d of [0.6, 1, 2, 4]) refinementError = Math.max(refinementError, Math.abs(coarseC.sf(d) - fineC.sf(d)));
console.log(`grid refinement 96->192: max predictive change=${refinementError.toExponential(3)}`);
if (refinementError > 2e-3) throw new Error("quadrature refinement is not converged");
const reference = censored.clone();
reference.order = 160; reference.uSigma = 14; reference.zLimit = 12; reference.normalCdf = normalCdfRef;
let referenceSfError = 0, referenceDensityError = 0;
for (const d of [0.6, 1, 2, 4]) referenceSfError = Math.max(referenceSfError, Math.abs(censored.sf(d) - reference.sf(d)));
for (const y of [-2, -1, 0, 1, 2]) referenceDensityError = Math.max(referenceDensityError, Math.abs(censored.logDensity(y) - reference.logDensity(y)));
console.log(`independent reference (order=160, wider domain, Simpson CDF): max SF error=${referenceSfError.toExponential(3)}, max log-density error=${referenceDensityError.toExponential(3)}`);
if (referenceSfError > 2e-4 || referenceDensityError > 2e-3) throw new Error("independent censored-posterior reference disagrees");
console.log("PASS: deterministic quadrature reproduces the uncensored Student-t, is self-consistent under censoring, stable under refinement, and agrees with an independent wider-domain Simpson-CDF reference.");
}
