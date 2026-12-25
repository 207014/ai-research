"use strict";

const { readEvents, TemporalModel, median, variance, timeNll } = require("./verify_temporal_git.js");

const repo = process.argv[2];
if (!repo) {
  console.error("usage: node tools/verify_task_mixture_certificate.js <local-git-repo>");
  process.exit(1);
}

const { events } = readEvents(repo);
if (events.length < 130) throw new Error("need at least 130 events");
const categories = Math.max(...events.map(event => event.bin)) + 1;
const warmup = 20;
const warmLogs = events.slice(0, warmup).filter(event => event.dt > 0).map(event => Math.log(event.dt));
if (warmLogs.length < 2) throw new Error("need two positive warmup intervals");
const prior = { mu: median(warmLogs), kappa: 1, alpha: 2, beta: 2 * Math.max(variance(warmLogs), 0.1) };
const WINDOWS = [50, 80, 110];
const VALIDATION_EVENTS = 20;
const TEST_EVENTS = 20;
const K_GRID = [1, 2, 4, 8];
const RHO = 0.1;
const J_EPSILON = 1e-7;
const COMPUTE_PRICE_NATS = 1e-6;
const FLOAT_BITS = 32;
const TEMPORAL_PREDICT_PRIMITIVES = 2 * categories + 12;
const TEMPORAL_OBSERVE_PRIMITIVES = categories + 8;

const buffer = new ArrayBuffer(8);
const floatView = new Float64Array(buffer);
const uintView = new BigUint64Array(buffer);
function bitsOf(value) { floatView[0] = value; return uintView[0]; }
function fromBits(bits) { uintView[0] = bits; return floatView[0]; }
function nextUp(value) {
  if (Number.isNaN(value) || value === Infinity) return value;
  if (value === 0) return Number.MIN_VALUE;
  return fromBits(bitsOf(value) + (value > 0 ? 1n : -1n));
}
function nextDown(value) {
  if (Number.isNaN(value) || value === -Infinity) return value;
  if (value === 0) return -Number.MIN_VALUE;
  return fromBits(bitsOf(value) + (value > 0 ? -1n : 1n));
}
function interval(lo, hi = lo) {
  if (Number.isNaN(lo) || Number.isNaN(hi) || lo > hi) throw new Error("invalid interval");
  return [lo, hi];
}
function point(value) { return interval(nextDown(value), nextUp(value)); }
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
function width(a) { return nextUp(a[1] - a[0]); }
function scale(a, value) { return mul(a, point(value)); }
function sumIntervals(values) { return values.reduce(add, point(0)); }
function midpoint(a) { return (a[0] + a[1]) / 2; }

const LN2 = interval(nextDown(Math.log(2)), nextUp(Math.log(2)));

function studentNormalization(nu) {
  if (!Number.isInteger(nu) || nu < 4) throw new Error("TemporalModel Student-t df must be integer >=4");
  let value = point(3 / 8);
  for (let current = 4; current < nu; current += 2) {
    const ratio = mul(div(point(current + 1), point(current)), sqrtI(div(point(current), point(current + 2))));
    value = mul(value, ratio);
  }
  return value;
}

function digammaHalfDifference(nu) {
  if (!Number.isInteger(nu) || nu < 1) throw new Error("digamma difference needs integer df");
  let harmonic = point(0), oddHarmonic = point(0);
  if (nu % 2 === 0) {
    const m = nu / 2;
    for (let k = 1; k <= m; k++) oddHarmonic = add(oddHarmonic, div(point(1), point(2 * k - 1)));
    for (let k = 1; k <= m - 1; k++) harmonic = add(harmonic, div(point(1), point(k)));
    return sub(sub(scale(oddHarmonic, 2), harmonic), scale(LN2, 2));
  }
  const m = (nu - 1) / 2;
  for (let k = 1; k <= m; k++) {
    oddHarmonic = add(oddHarmonic, div(point(1), point(2 * k - 1)));
    harmonic = add(harmonic, div(point(1), point(k)));
  }
  return add(sub(harmonic, scale(oddHarmonic, 2)), scale(LN2, 2));
}

function studentDensityInterval(u, nu, normalization) {
  const base = add(point(1), div(squareI(u), point(nu)));
  return mul(normalization, expI(scale(logI(base), -(nu + 1) / 2)));
}

function simpsonCentralIntegral(nu, d, c, normalization, radius, tolerance) {
  const power = (nu + 1) / 2;
  const maximumDensity = mul(normalization, expI(scale(logI(point(4 / 3)), power)));
  const derivativeBounds = [
    maximumDensity,
    mul(maximumDensity, div(point(2), sqrtI(point(nu)))),
    mul(maximumDensity, div(point(8), point(nu))),
    mul(maximumDensity, div(point(48), expI(scale(logI(point(nu)), 1.5)))),
    mul(maximumDensity, div(point(384), point(nu * nu))),
  ];
  const cAbs = interval(0, nextUp(Math.max(Math.abs(c[0]), Math.abs(c[1]))));
  const cUpper = point(cAbs[1]);
  const dAbs = interval(0, nextUp(Math.max(Math.abs(d[0]), Math.abs(d[1]))));
  const hMaximum = logI(add(point(1), squareI(add(dAbs, mul(cAbs, point(radius))))));
  const fourthBound = sumIntervals([
    scale(mul(cAbs, derivativeBounds[0]), 6),
    scale(mul(expI(scale(logI(cUpper), 3)), derivativeBounds[1]), 16),
    scale(mul(squareI(cAbs), derivativeBounds[2]), 12),
    scale(mul(cAbs, derivativeBounds[3]), 4),
    mul(hMaximum, derivativeBounds[4]),
  ]);
  let subdivisions = 16;
  for (;;) {
    const step = div(point(2 * radius), point(subdivisions));
    const errorUpper = nextUp(radius * step[1] ** 4 * fourthBound[1] / 90);
    if (errorUpper < tolerance) break;
    subdivisions *= 2;
    if (subdivisions > 65536) throw new Error("Student-t Simpson enclosure did not converge");
  }
  const step = div(point(2 * radius), point(subdivisions));
  let sum = point(0);
  for (let index = 0; index <= subdivisions; index++) {
    const u = add(point(-radius), scale(step, index));
    const z = add(d, mul(c, u));
    const h = logI(add(point(1), squareI(z)));
    const value = mul(h, studentDensityInterval(u, nu, normalization));
    const weight = index === 0 || index === subdivisions ? 1 : index % 2 === 1 ? 4 : 2;
    sum = add(sum, scale(value, weight));
  }
  const integral = mul(sum, div(step, point(3)));
  const errorUpper = nextUp(radius * step[1] ** 4 * fourthBound[1] / 90);
  return interval(nextDown(integral[0] - errorUpper), nextUp(integral[1] + errorUpper));
}

function studentCrossExpectation(task, baseline) {
  const nu = task.df, nu0 = baseline.df;
  const d = scale(sub(point(task.loc), point(baseline.loc)), 1 / (baseline.scale * Math.sqrt(nu0)));
  const c = point(task.scale / (baseline.scale * Math.sqrt(nu0)));
  if (Math.abs(midpoint(c)) < 1e-15) return logI(add(point(1), squareI(d)));
  const normalization = studentNormalization(nu);
  const cConstant = scale(add(point(1), scale(squareI(c), 4)), 2);
  let radius = Math.max(1, Math.abs(midpoint(d)) / Math.abs(midpoint(c)) + 1);
  let tailUpper = Infinity;
  for (;;) {
    const logRadius = logI(point(radius));
    const inversePower = expI(scale(logRadius, -nu));
    const first = mul(add(logI(cConstant), scale(logRadius, 2)),
      mul(scale(div(normalization, point(nu)), 2), inversePower));
    const second = mul(scale(div(normalization, point(nu * nu)), 4), inversePower);
    tailUpper = nextUp(add(first, second)[1]);
    if (tailUpper < J_EPSILON / 2) break;
    radius *= 2;
    if (radius > 1e12) throw new Error("Student-t tail radius did not converge");
  }
  const central = simpsonCentralIntegral(nu, d, c, normalization, radius, J_EPSILON / 2);
  return interval(nextDown(central[0]), nextUp(central[1] + tailUpper));
}

function studentKl(task, baseline) {
  const logNormalizationTask = sub(logI(studentNormalization(task.df)), logI(point(task.scale)));
  const logNormalizationBaseline = sub(logI(studentNormalization(baseline.df)), logI(point(baseline.scale)));
  const cross = studentCrossExpectation(task, baseline);
  return add(sub(logNormalizationTask, logNormalizationBaseline),
    add(scale(digammaHalfDifference(task.df), -(task.df + 1) / 2),
      scale(cross, (baseline.df + 1) / 2)));
}

function timeKl(taskModel, baselineModel, bin) {
  const taskPrediction = taskModel.predictAt(bin, null), baselinePrediction = baselineModel.predictAt(bin, null);
  const p0 = point(taskPrediction.p0), p00 = point(baselinePrediction.p0);
  const oneMinus = sub(point(1), p0), oneMinus0 = sub(point(1), p00);
  const zero = mul(p0, div(logI(p0), logI(p00)));
  const mass = mul(oneMinus, div(logI(oneMinus), logI(oneMinus0)));
  const positive = mul(oneMinus, studentKl(taskModel.stats[bin].predictive(), baselineModel.stats[bin].predictive()));
  return add(add(zero, mass), positive);
}

function categoryDistribution(model, previousBin) {
  return Array.from({ length: categories }, (_, bin) => point(model.predictAt(bin, previousBin).p));
}

function categoryKl(task, baseline) {
  return sumIntervals(task.map((probability, bin) =>
    mul(probability, div(logI(probability), logI(baseline[bin])))));
}

function entropy(weights) {
  return neg(sumIntervals(weights.map(weight => {
    const probability = point(weight);
    return mul(probability, logI(probability));
  })));
}

function jointKl(taskModel, baselineModel, previousBin) {
  const taskCategory = categoryDistribution(taskModel, previousBin);
  const baselineCategory = categoryDistribution(baselineModel, previousBin);
  const categorical = categoryKl(taskCategory, baselineCategory);
  const temporal = sumIntervals(taskCategory.map((probability, bin) =>
    mul(probability, timeKl(taskModel, baselineModel, bin))));
  return add(categorical, temporal);
}

function buildModel(end) {
  const model = new TemporalModel({ ...prior, transitionAlpha: 0.5 });
  for (let index = 0; index < end; index++) model.observe(events[index].bin, events[index].dt);
  return model;
}

function structureCodeNats(taskCount, countBound) {
  if (taskCount === 1) return point(0);
  const countBits = Math.ceil(Math.log2(countBound + 1));
  const bits = Math.log2(taskCount) + taskCount * (
    (categories * categories + 2 * categories + 3) * countBits
    + (2 * categories + 2) * FLOAT_BITS + Math.ceil(Math.log2(categories))
  ) + taskCount * FLOAT_BITS;
  return scale(LN2, bits);
}

function extraComputeNats(taskCount, eventCount) {
  if (taskCount === 1) return point(0);
  const primitives = eventCount * ((taskCount - 1) * (TEMPORAL_PREDICT_PRIMITIVES + TEMPORAL_OBSERVE_PRIMITIVES) + taskCount);
  return point(primitives * COMPUTE_PRICE_NATS);
}

function runTaskCount(taskCount, cutoff) {
  const trainEnd = cutoff - VALIDATION_EVENTS;
  const testEnd = cutoff + TEST_EVENTS;
  const pooled = new TemporalModel({ ...prior, transitionAlpha: 0.5 });
  const models = Array.from({ length: taskCount }, () => new TemporalModel({ ...prior, transitionAlpha: 0.5 }));
  let weights = new Array(taskCount).fill(1 / taskCount);
  let validationGain = point(0), validationMixtureLoss = 0, validationBaselineLoss = 0;
  let testMixtureLoss = 0, testBaselineLoss = 0, maximumJWidth = 0, finite = true;

  for (let index = 0; index < testEnd; index++) {
    const event = events[index];
    const previousBin = index > 0 ? events[index - 1].bin : null;
    const priorWeights = weights.map(weight => (1 - RHO) * weight + RHO / taskCount);
    const predictions = models.map(model => model.predictAt(event.bin, previousBin));
    const baselinePrediction = pooled.predictAt(event.bin, previousBin);
    const likelihoods = predictions.map(prediction => prediction.p * Math.exp(-timeNll(event.dt, prediction)));
    const baselineLikelihood = baselinePrediction.p * Math.exp(-timeNll(event.dt, baselinePrediction));
    if (!likelihoods.every(value => Number.isFinite(value) && value > 0) || !(baselineLikelihood > 0)) finite = false;
    const mixtureLikelihood = priorWeights.reduce((sum, weight, policy) => sum + weight * likelihoods[policy], 0);
    const mixtureLoss = -Math.log(mixtureLikelihood), baselineLoss = -Math.log(baselineLikelihood);

    if (index >= trainEnd && index < cutoff && taskCount > 1) {
      const divergences = models.map(model => jointKl(model, pooled, previousBin));
      maximumJWidth = Math.max(maximumJWidth, ...divergences.map(value => width(value)));
      const weighted = sumIntervals(priorWeights.map((weight, policy) => scale(divergences[policy], weight)));
      validationGain = add(validationGain, sub(weighted, entropy(priorWeights)));
      validationMixtureLoss += mixtureLoss;
      validationBaselineLoss += baselineLoss;
    } else if (index >= cutoff) {
      testMixtureLoss += mixtureLoss;
      testBaselineLoss += baselineLoss;
    }

    weights = priorWeights.map((weight, policy) => weight * likelihoods[policy] / mixtureLikelihood);
    for (const model of models) model.observe(event.bin, event.dt);
    pooled.observe(event.bin, event.dt);
  }

  const code = structureCodeNats(taskCount, events.length);
  const validationCompute = extraComputeNats(taskCount, VALIDATION_EVENTS);
  const testCompute = extraComputeNats(taskCount, TEST_EVENTS);
  const gate = sub(sub(validationGain, code), validationCompute);
  const testImprovement = testBaselineLoss - testMixtureLoss;
  return {
    taskCount, validationGain, code, validationCompute, gate,
    validationMixtureLoss, validationBaselineLoss,
    validationImprovement: validationBaselineLoss - validationMixtureLoss,
    testMixtureLoss, testBaselineLoss, testImprovement,
    testCompute, testNetImprovement: testImprovement - midpoint(testCompute),
    maximumJWidth, finite, finalWeights: weights,
  };
}

function runWindow(cutoff) {
  const candidates = K_GRID.map(taskCount => runTaskCount(taskCount, cutoff));
  candidates.sort((a, b) => b.gate[0] - a.gate[0] || a.taskCount - b.taskCount);
  const selected = candidates[0];
  const uncertain = selected.gate[0] <= 0 && selected.gate[1] > 0;
  const positive = selected.taskCount > 1 && selected.gate[0] > 0
    && selected.testImprovement > 0 && selected.testNetImprovement > 0;
  const status = uncertain ? "PENDING" : positive ? "POSITIVE_DIAGNOSTIC" : "NEGATIVE_DIAGNOSTIC";
  return { cutoff, selectedTaskCount: selected.taskCount, status, selected, candidates };
}

const results = WINDOWS.map(runWindow);
const mathPass = results.every(result => result.candidates.every(candidate => candidate.finite));
const positiveDiagnostic = mathPass && results.every(result => result.status === "POSITIVE_DIAGNOSTIC");
const pending = results.some(result => result.status === "PENDING");
console.log(JSON.stringify({
  repo: repo.split(/[\\/]/).filter(Boolean).pop(),
  node: process.version,
  status: mathPass ? (pending ? "PENDING" : "PASS") : "FAIL",
  capability: positiveDiagnostic ? "POSITIVE_DIAGNOSTIC" : pending ? "PENDING" : "NEGATIVE_DIAGNOSTIC",
  continualLearningClosed: false,
  results,
}, null, 2));
if (!mathPass) process.exitCode = 1;
