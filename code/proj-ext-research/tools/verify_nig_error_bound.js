// Non-Python outward-rounded interval certificate for NIG quadrature.
const { CensoredNig, normalCdfRef } = require("./verify_censored_nig.js");
const { readEvents, median, variance } = require("./verify_temporal_git.js");

const buffer = new ArrayBuffer(8);
const floatView = new Float64Array(buffer);
const uintView = new BigUint64Array(buffer);
function bitsOf(x) { floatView[0] = x; return uintView[0]; }
function fromBits(bits) { uintView[0] = bits; return floatView[0]; }
function nextUp(x) {
  if (Number.isNaN(x) || x === Infinity) return x;
  if (x === 0) return Number.MIN_VALUE;
  return fromBits(bitsOf(x) + (x > 0 ? 1n : -1n));
}
function nextDown(x) {
  if (Number.isNaN(x) || x === -Infinity) return x;
  if (x === 0) return -Number.MIN_VALUE;
  return fromBits(bitsOf(x) + (x > 0 ? -1n : 1n));
}
function interval(lo, hi = lo) {
  if (Number.isNaN(lo) || Number.isNaN(hi) || lo > hi) throw new Error("invalid interval");
  return [lo, hi];
}
function add(a, b) { return interval(nextDown(a[0] + b[0]), nextUp(a[1] + b[1])); }
function neg(a) { return interval(-a[1], -a[0]); }
function sub(a, b) { return add(a, neg(b)); }
function mul(a, b) {
  const values = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]];
  return interval(nextDown(Math.min(...values)), nextUp(Math.max(...values)));
}
function div(a, b) {
  if (b[0] <= 0 && b[1] >= 0) throw new Error("interval division through zero");
  return mul(a, interval(nextDown(1 / b[1]), nextUp(1 / b[0])));
}
function expI(a) { return interval(nextDown(Math.exp(a[0])), nextUp(Math.exp(a[1]))); }
function logI(a) {
  if (a[0] <= 0) throw new Error("interval logarithm of nonpositive value");
  return interval(nextDown(Math.log(a[0])), nextUp(Math.log(a[1])));
}
function sqrtI(a) {
  if (a[0] < 0) throw new Error("interval square root of negative value");
  return interval(nextDown(Math.sqrt(a[0])), nextUp(Math.sqrt(a[1])));
}
function squareI(a) {
  if (a[0] <= 0 && a[1] >= 0) return interval(0, nextUp(Math.max(a[0] * a[0], a[1] * a[1])));
  return mul(a, a);
}
function absI(a) { return interval(a[0] >= 0 ? a[0] : a[1] <= 0 ? -a[1] : 0, Math.max(Math.abs(a[0]), Math.abs(a[1]))); }
function width(a) { return nextUp(a[1] - a[0]); }
function clampI(a, lo = 0, hi = 1) { return interval(Math.max(lo, a[0]), Math.min(hi, a[1])); }
function point(x) { return interval(x); }
function constant(x) { return interval(nextDown(x), nextUp(x)); }

const SQRT_2PI = interval(nextDown(Math.sqrt(2 * Math.PI)), nextUp(Math.sqrt(2 * Math.PI)));
function phiI(x) { return div(expI(mul(constant(-0.5), squareI(x))), SQRT_2PI); }
function cdfScalarInterval(x, tolerance) {
  const sign = x < 0 ? -1 : 1, a = Math.abs(x);
  if (a === 0) return point(0.5);
  if (a > 4) {
    const tailCore = div(phiI(point(a)), point(a));
    const tailLower = mul(tailCore, interval(nextDown(1 - 1 / (a * a)), nextUp(1 - 1 / (a * a))))[0];
    const tailUpper = tailCore[1];
    const positive = interval(nextDown(1 - tailUpper), nextUp(1 - tailLower));
    return sign > 0 ? positive : interval(nextDown(tailLower), nextUp(tailUpper));
  }
  const fourthBound = nextUp((a ** 4 + 6 * a * a + 3) / Math.sqrt(2 * Math.PI));
  let n = 16, errorBound = Infinity;
  for (;;) {
    errorBound = nextUp(a ** 5 * fourthBound / (180 * n ** 4));
    if (2 * errorBound <= tolerance) break;
    n *= 2;
    if (n > 65536) throw new Error("normal CDF enclosure did not converge");
  }
  const h = interval(nextDown(a / n), nextUp(a / n));
  let sum = point(0);
  for (let i = 0; i <= n; i++) {
    const weight = i === 0 || i === n ? 1 : i % 2 === 1 ? 4 : 2;
    const phi = phiI(mul(point(i), h));
    sum = add(sum, mul(point(weight), phi));
  }
  const integral = mul(sum, div(h, point(3)));
  const positive = add(point(0.5), interval(nextDown(integral[0] - errorBound), nextUp(integral[1] + errorBound)));
  return sign > 0 ? positive : sub(point(1), positive);
}
function cdfI(x, tolerance = 1e-9) {
  const midpoint = (x[0] + x[1]) / 2;
  const radius = nextUp(Math.max(midpoint - x[0], x[1] - midpoint));
  const closest = x[0] <= 0 && x[1] >= 0 ? 0 : Math.min(Math.abs(x[0]), Math.abs(x[1]));
  const slope = phiI(point(closest))[1];
  const enclosure = cdfScalarInterval(midpoint, tolerance / 2);
  const expansion = nextUp(slope * radius);
  return clampI(interval(nextDown(enclosure[0] - expansion), nextUp(enclosure[1] + expansion)));
}

let maxCdfWidth = 0;
for (const x of [-10, -8, -3, -1, 0, 1, 3, 8, 10]) {
  const enclosure = cdfI(point(x), 1e-9);
  const reference = normalCdfRef(x);
  if (!(reference >= enclosure[0] - 1e-9 && reference <= enclosure[1] + 1e-9)) throw new Error(`normal CDF reference escaped enclosure at ${x}`);
  maxCdfWidth = Math.max(maxCdfWidth, width(enclosure));
}
console.log(`outward-rounded normal CDF: max point enclosure width=${maxCdfWidth.toExponential(3)}`);

function logCdfI(x, tolerance = 1e-9, depth = 0) {
  const enclosure = cdfI(x, tolerance);
  if (enclosure[0] > 0) return logI(enclosure);
  if (depth >= 24) throw new Error("log-CDF enclosure reached zero lower bound");
  const midpoint = (x[0] + x[1]) / 2;
  const left = logCdfI(interval(x[0], midpoint), tolerance, depth + 1);
  const right = logCdfI(interval(midpoint, x[1]), tolerance, depth + 1);
  return interval(nextDown(Math.min(left[0], right[0])), nextUp(Math.max(left[1], right[1])));
}
function cdfRatioI(x, tolerance = 1e-9, depth = 0) {
  const enclosure = cdfI(x, tolerance);
  if (enclosure[0] > 0) return div(phiI(x), enclosure);
  if (depth >= 24) throw new Error("CDF ratio enclosure reached zero denominator");
  const midpoint = (x[0] + x[1]) / 2;
  const left = cdfRatioI(interval(x[0], midpoint), tolerance, depth + 1);
  const right = cdfRatioI(interval(midpoint, x[1]), tolerance, depth + 1);
  return interval(nextDown(Math.min(left[0], right[0])), nextUp(Math.max(left[1], right[1])));
}
function jetConstant(value) { if (typeof value === "number") value = constant(value); return { v: value, gu: point(0), gz: point(0), huu: point(0), huz: point(0), hzz: point(0) }; }
function jetVariable(value, coordinate) {
  return { v: value, gu: point(coordinate === 0 ? 1 : 0), gz: point(coordinate === 1 ? 1 : 0), huu: point(0), huz: point(0), hzz: point(0) };
}
function jetAdd(a, b) { return { v: add(a.v, b.v), gu: add(a.gu, b.gu), gz: add(a.gz, b.gz), huu: add(a.huu, b.huu), huz: add(a.huz, b.huz), hzz: add(a.hzz, b.hzz) }; }
function jetNeg(a) { return { v: neg(a.v), gu: neg(a.gu), gz: neg(a.gz), huu: neg(a.huu), huz: neg(a.huz), hzz: neg(a.hzz) }; }
function jetSub(a, b) { return jetAdd(a, jetNeg(b)); }
function jetMul(a, b) {
  return {
    v: mul(a.v, b.v),
    gu: add(mul(a.gu, b.v), mul(a.v, b.gu)),
    gz: add(mul(a.gz, b.v), mul(a.v, b.gz)),
    huu: add(add(mul(a.huu, b.v), mul(point(2), mul(a.gu, b.gu))), mul(a.v, b.huu)),
    huz: add(add(add(mul(a.huz, b.v), mul(a.gu, b.gz)), mul(a.gz, b.gu)), mul(a.v, b.huz)),
    hzz: add(add(mul(a.hzz, b.v), mul(point(2), mul(a.gz, b.gz))), mul(a.v, b.hzz))
  };
}
function jetScale(a, scalar) { return jetMul(a, jetConstant(scalar)); }
function jetUnary(a, value, first, second) {
  return {
    v: value,
    gu: mul(first, a.gu), gz: mul(first, a.gz),
    huu: add(mul(first, a.huu), mul(second, mul(a.gu, a.gu))),
    huz: add(mul(first, a.huz), mul(second, mul(a.gu, a.gz))),
    hzz: add(mul(first, a.hzz), mul(second, mul(a.gz, a.gz)))
  };
}
function jetExp(a) { const value = expI(a.v); return jetUnary(a, value, value, value); }
function jetSqrt(a) { const value = sqrtI(a.v); return jetUnary(a, value, div(point(0.5), value), neg(div(point(0.25), mul(value, a.v)))); }
function jetCdf(a) { return jetUnary(a, cdfI(a.v), phiI(a.v), neg(mul(a.v, phiI(a.v)))); }
function jetLogCdf(a) {
  const ratio = cdfRatioI(a.v);
  return jetUnary(a, logCdfI(a.v), ratio, sub(neg(a.v), squareI(ratio)));
}
function normalLogPdfJet(z) { return jetSub(jetConstant(constant(-0.5 * Math.log(2 * Math.PI))), jetScale(jetMul(z, z), 0.5)); }
function nigParts(hyper, u, z) {
  const lambda = jetExp(u), root = jetSqrt(jetScale(lambda, hyper.kappa));
  const mean = jetAdd(jetConstant(point(hyper.mu)), jetMul(z, jetUnary(root, div(point(1), root.v), neg(div(point(1), mul(root.v, root.v))), div(point(2), mul(mul(root.v, root.v), root.v)))));
  return { lambda, root, mean };
}
function nigIntegrandJet(hyper, u, z, thresholds) {
  const { lambda, mean } = nigParts(hyper, u, z);
  let logw = jetAdd(jetScale(u, hyper.alpha), jetNeg(jetScale(lambda, hyper.beta)));
  logw = jetAdd(logw, normalLogPdfJet(z));
  for (const threshold of thresholds) {
    const argument = jetMul(jetSqrt(lambda), jetSub(mean, jetConstant(point(threshold))));
    logw = jetAdd(logw, jetLogCdf(argument));
  }
  return jetExp(logw);
}
function sfObservableJet(hyper, u, z, threshold) {
  const { lambda, mean } = nigParts(hyper, u, z);
  return jetCdf(jetMul(jetSqrt(lambda), jetSub(mean, jetConstant(point(threshold)))));
}
function densityObservableJet(hyper, u, z, y) {
  const { lambda, mean } = nigParts(hyper, u, z);
  const standardized = jetMul(jetSub(jetConstant(point(y)), mean), jetSqrt(lambda));
  return jetExp(jetAdd(jetScale(u, 0.5), normalLogPdfJet(standardized)));
}
function upperAbs(value) { return absI(value)[1]; }
function integrationDomain(hyper) {
  const center = Math.log(hyper.alpha / hyper.beta), spread = 12 / Math.sqrt(hyper.alpha);
  return { center, uLow: center - spread, uHigh: center + spread, zLow: -10, zHigh: 10 };
}
function baseTailBound(hyper, domain) {
  const { center, uLow, uHigh, zLow, zHigh } = domain;
  const gLow = hyper.alpha * uLow - hyper.beta * Math.exp(uLow), gHigh = hyper.alpha * uHigh - hyper.beta * Math.exp(uHigh);
  const leftSlope = hyper.alpha - hyper.beta * Math.exp(uLow), rightSlope = hyper.beta * Math.exp(uHigh) - hyper.alpha;
  if (!(leftSlope > 0 && rightSlope > 0)) throw new Error("NIG integration domain does not bracket both tails");
  const uTail = nextUp(Math.exp(gLow) / leftSlope + Math.exp(gHigh) / rightSlope);
  const zTail = nextUp(2 * Math.exp(-0.5 * zHigh * zHigh) / (Math.sqrt(2 * Math.PI) * zHigh) * Math.exp(hyper.alpha * center - hyper.alpha) * (uHigh - uLow));
  return nextUp(uTail + zTail);
}
function integralCertificate(hyper, thresholds, order, boundOrder, observableFactory = null, observableMax = 1) {
  const domain = integrationDomain(hyper), { uLow, uHigh, zLow, zHigh } = domain;
  const du = (uHigh - uLow) / order, dz = (zHigh - zLow) / order;
  const evaluate = (u, z) => {
    const uJet = jetVariable(u, 0), zJet = jetVariable(z, 1);
    const base = nigIntegrandJet(hyper, uJet, zJet, thresholds);
    return observableFactory ? jetMul(base, observableFactory(hyper, uJet, zJet)) : base;
  };
  let approximate = point(0), secondU = point(0), secondZ = point(0);
  for (let i = 0; i < order; i++) for (let j = 0; j < order; j++) {
    const u = uLow + (i + 0.5) * du, z = zLow + (j + 0.5) * dz;
    approximate = add(approximate, evaluate(point(u), point(z)).v);
  }
  approximate = mul(approximate, interval(nextDown(du * dz), nextUp(du * dz)));
  const cellU = (uHigh - uLow) / boundOrder, cellZ = (zHigh - zLow) / boundOrder;
  for (let i = 0; i < boundOrder; i++) for (let j = 0; j < boundOrder; j++) {
    const u = interval(uLow + i * cellU, uLow + (i + 1) * cellU), z = interval(zLow + j * cellZ, zLow + (j + 1) * cellZ);
    const jet = evaluate(u, z), area = interval(nextDown(cellU * cellZ), nextUp(cellU * cellZ));
    secondU = add(secondU, mul(point(upperAbs(jet.huu)), area));
    secondZ = add(secondZ, mul(point(upperAbs(jet.hzz)), area));
  }
  const quadratureError = add(mul(point(nextUp(du * du / 24)), secondU), mul(point(nextUp(dz * dz / 24)), secondZ))[1];
  const tail = nextUp(baseTailBound(hyper, domain) * observableMax);
  const trueInterval = interval(nextDown(approximate[0] - quadratureError - tail), nextUp(approximate[1] + quadratureError + tail));
  return { approximate, quadratureError, tail, trueInterval, ...domain };
}
function ratioInterval(numerator, denominator) {
  if (denominator[0] <= 0 || numerator[0] < 0) throw new Error("nonpositive ratio enclosure");
  return interval(nextDown(numerator[0] / denominator[1]), nextUp(numerator[1] / denominator[0]));
}

function certifyPredictive(model, y, thresholds, order = 128, boundOrder = 128) {
  const denominator = integralCertificate(model.hyper(), thresholds, order, boundOrder);
  const densityMax = nextUp(Math.exp(denominator.uHigh / 2) / Math.sqrt(2 * Math.PI));
  const numerator = integralCertificate(model.hyper(), thresholds, order, boundOrder, (hyper, u, z) => densityObservableJet(hyper, u, z, y), densityMax);
  const densityRange = ratioInterval(numerator.trueInterval, denominator.trueInterval);
  return { denominator, numerator, densityRange, logDensityRange: logI(densityRange) };
}

const prior = { mu: 0, kappa: 1, alpha: 2, beta: 1 };
const base = new CensoredNig(prior);
for (const y of [-1.2, -0.4, 0.3, 0.8, 1.1]) base.observe(y);
const certificate = integralCertificate(base.hyper(), [], 128, 128);
console.log(`NIG partition certificate: approximate=[${certificate.approximate[0].toExponential(6)},${certificate.approximate[1].toExponential(6)}], midpoint-error<=${certificate.quadratureError.toExponential(3)}, tail<=${certificate.tail.toExponential(3)}, true=[${certificate.trueInterval[0].toExponential(6)},${certificate.trueInterval[1].toExponential(6)}]`);

const censored = base.clone(); censored.censor(0.5);
const censoredDenominator = integralCertificate(base.hyper(), [0.5], 128, 128);
const censoredNumerator = integralCertificate(base.hyper(), [0.5], 128, 128, (hyper, u, z) => sfObservableJet(hyper, u, z, 0.6));
const censoredSfRange = ratioInterval(censoredNumerator.trueInterval, censoredDenominator.trueInterval);
console.log(`censored SF certificate: denominator=[${censoredDenominator.trueInterval[0].toExponential(6)},${censoredDenominator.trueInterval[1].toExponential(6)}], numerator-error<=${censoredNumerator.quadratureError.toExponential(3)}, SF=[${censoredSfRange[0].toExponential(6)},${censoredSfRange[1].toExponential(6)}]`);
if (!(censored.sf(0.6) >= censoredSfRange[0] - 1e-6 && censored.sf(0.6) <= censoredSfRange[1] + 1e-6)) throw new Error("censored SF escaped rigorous interval certificate");

const densityMax = nextUp(Math.exp(censoredDenominator.uHigh / 2) / Math.sqrt(2 * Math.PI));
const densityNumerator = integralCertificate(base.hyper(), [0.5], 128, 128, (hyper, u, z) => densityObservableJet(hyper, u, z, 0), densityMax);
const densityRange = ratioInterval(densityNumerator.trueInterval, censoredDenominator.trueInterval);
const logDensityRange = logI(densityRange);
console.log(`censored log-density certificate: numerator-error<=${densityNumerator.quadratureError.toExponential(3)}, density=[${densityRange[0].toExponential(6)},${densityRange[1].toExponential(6)}], log-density=[${logDensityRange[0].toExponential(6)},${logDensityRange[1].toExponential(6)}], implementation=${censored.logDensity(0).toExponential(6)}`);
if (!(censored.logDensity(0) >= logDensityRange[0] - 1e-6 && censored.logDensity(0) <= logDensityRange[1] + 1e-6)) throw new Error("censored log-density escaped rigorous interval certificate");
console.log(`PASS: outward-rounded interval arithmetic encloses the true censored NIG normalizer, SF and log-density; certified widths SF=${width(censoredSfRange).toExponential(3)}, log-density=${width(logDensityRange).toExponential(3)} (conservative, not grid-refinement estimates).`);

let maxStreamNllWidth = 0, streamChecks = 0;
for (const repo of ["D:/幻梦", "D:/贝叶斯大脑"]) {
  const { events } = readEvents(repo), warmLogs = events.slice(0, 20).filter(e => e.dt > 0).map(e => Math.log(e.dt));
  const streamPrior = { mu: median(warmLogs), kappa: 1, alpha: 2, beta: 2 * Math.max(variance(warmLogs), 0.1) };
  for (const cutoff of [50, 80, 110]) {
    const model = new CensoredNig(streamPrior);
    for (let i = 0; i < cutoff; i++) if (events[i].dt > 0) model.observe(Math.log(events[i].dt));
    const dt = events[cutoff].dt, y = Math.log(dt);
    model.censorPending(y);
    const thresholds = model.pendingThreshold === null ? model.thresholds : [...model.thresholds, model.pendingThreshold];
    const certificate = certifyPredictive(model, y, thresholds, 96, 96);
    const nllRange = interval(y - certificate.logDensityRange[1], y - certificate.logDensityRange[0]);
    const implementation = -model.logDensity(y) + y;
    if (!(implementation >= nllRange[0] - 1e-6 && implementation <= nllRange[1] + 1e-6)) throw new Error(`stream NIG wait NLL escaped certificate: ${repo} cutoff=${cutoff}`);
    maxStreamNllWidth = Math.max(maxStreamNllWidth, width(nllRange));
    streamChecks++;
    console.log(`stream NIG certificate ${repo.split(/[\\/]/).pop()} cutoff=${cutoff}: wait-NLL=[${nllRange[0].toExponential(6)},${nllRange[1].toExponential(6)}], implementation=${implementation.toExponential(6)}`);
  }
}
console.log(`PASS: all ${streamChecks} actual continuous-loop pending-time NIG points are enclosed; max certified wait-NLL width=${maxStreamNllWidth.toExponential(3)}.`);

