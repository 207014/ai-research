"use strict";

const { execFileSync } = require("node:child_process");
const { TemporalModel, median, variance, timeNll } = require("./verify_temporal_git.js");

const repo = process.argv[2];
if (!repo) {
  console.error("usage: node tools/verify_task_key_certificate.js <local-git-repo>");
  process.exit(1);
}

function eventBin(fileCount) {
  if (fileCount <= 1) return 0;
  if (fileCount === 2) return 1;
  if (fileCount <= 4) return 2;
  return 3;
}

function primaryTaskKey(paths) {
  if (paths.length === 0) return "__root__";
  const counts = new Map();
  for (const path of paths) {
    const key = path.replace(/\\/g, "/").split("/")[0] || "__root__";
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0][0];
}

function readTaskEvents() {
  const raw = execFileSync("git", ["-C", repo, "log", "--reverse", "--no-merges", "--format=%H%x09%at", "--name-only"], {
    encoding: "utf8", maxBuffer: 16 * 1024 * 1024,
  });
  const commits = [];
  let current = null;
  for (const line of raw.split(/\r?\n/)) {
    const match = line.match(/^([0-9a-f]{40})\t(\d+)$/);
    if (match) {
      current = { at: Number(match[2]), paths: [] };
      commits.push(current);
    } else if (current && line.trim()) {
      current.paths.push(line.trim());
    }
  }
  const events = [];
  for (let index = 1; index < commits.length; index++) {
    events.push({
      bin: eventBin(commits[index].paths.length),
      dt: (commits[index].at - commits[index - 1].at) / 86400,
      at: commits[index].at,
      taskKey: primaryTaskKey(commits[index].paths),
    });
  }
  return events;
}

const events = readTaskEvents();
if (events.length < 130) throw new Error("need at least 130 events");
const categories = Math.max(...events.map(event => event.bin)) + 1;
const warmup = 20;
const warmLogs = events.slice(0, warmup).filter(event => event.dt > 0).map(event => Math.log(event.dt));
if (warmLogs.length < 2) throw new Error("need two positive warmup intervals");
const prior = { mu: median(warmLogs), kappa: 1, alpha: 2, beta: 2 * Math.max(variance(warmLogs), 0.1) };
const WINDOWS = [50, 80, 110];
const VALIDATION_EVENTS = 20;
const TEST_EVENTS = 20;
const MAX_TASK_KEYS = 8;
const J_EPSILON = 1e-5;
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
  return point(eventCount * (TEMPORAL_PREDICT_PRIMITIVES + TEMPORAL_OBSERVE_PRIMITIVES + 1) * COMPUTE_PRICE_NATS);
}

function frozenTaskMapping(trainEnd) {
  const counts = new Map([["__none__", 1]]);
  for (let index = 0; index < trainEnd - 1; index++) {
    const key = events[index].taskKey;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const kept = ranked.slice(0, MAX_TASK_KEYS).map(entry => entry[0]);
  const keys = [...new Set([...kept, "__other__"])];
  const mapping = new Map(kept.map(key => [key, key]));
  return { keys, mapping };
}

function runWindow(cutoff) {
  const trainEnd = cutoff - VALIDATION_EVENTS;
  const testEnd = cutoff + TEST_EVENTS;
  const { keys, mapping } = frozenTaskMapping(trainEnd);
  const taskIndex = new Map(keys.map((key, index) => [key, index]));
  const models = keys.map(() => new TemporalModel({ ...prior, transitionAlpha: 0.5 }));
  const pooled = new TemporalModel({ ...prior, transitionAlpha: 0.5 });
  let validationGain = point(0), validationTaskLoss = 0, validationBaselineLoss = 0;
  let testTaskLoss = 0, testBaselineLoss = 0, maximumJWidth = 0, finite = true;

  for (let index = 0; index < testEnd; index++) {
    const event = events[index];
    const previousBin = index > 0 ? events[index - 1].bin : null;
    const rawKey = index === 0 ? "__none__" : events[index - 1].taskKey;
    const key = mapping.get(rawKey) || "__other__";
    const model = models[taskIndex.get(key)];
    const taskPrediction = model.predictAt(event.bin, previousBin);
    const baselinePrediction = pooled.predictAt(event.bin, previousBin);
    const taskLikelihood = taskPrediction.p * Math.exp(-timeNll(event.dt, taskPrediction));
    const baselineLikelihood = baselinePrediction.p * Math.exp(-timeNll(event.dt, baselinePrediction));
    if (!(taskLikelihood > 0 && Number.isFinite(taskLikelihood)) || !(baselineLikelihood > 0 && Number.isFinite(baselineLikelihood))) finite = false;
    const taskLoss = -Math.log(taskLikelihood), baselineLoss = -Math.log(baselineLikelihood);

    if (index >= trainEnd && index < cutoff && keys.length > 1) {
      const divergence = jointKl(model, pooled, previousBin);
      maximumJWidth = Math.max(maximumJWidth, width(divergence));
      validationGain = add(validationGain, divergence);
      validationTaskLoss += taskLoss;
      validationBaselineLoss += baselineLoss;
    } else if (index >= cutoff) {
      testTaskLoss += taskLoss;
      testBaselineLoss += baselineLoss;
    }

    model.observe(event.bin, event.dt);
    pooled.observe(event.bin, event.dt);
  }

  const code = structureCodeNats(keys.length, events.length);
  const validationCompute = extraComputeNats(keys.length, VALIDATION_EVENTS);
  const testCompute = extraComputeNats(keys.length, TEST_EVENTS);
  const gate = sub(sub(validationGain, code), validationCompute);
  const testImprovement = testBaselineLoss - testTaskLoss;
  const uncertain = gate[0] <= 0 && gate[1] > 0;
  const positive = keys.length > 1 && gate[0] > 0 && testImprovement > 0
    && testImprovement - midpoint(testCompute) > 0;
  const status = uncertain ? "PENDING" : positive ? "POSITIVE_DIAGNOSTIC" : "NEGATIVE_DIAGNOSTIC";
  return {
    cutoff, taskKeys: keys, taskCount: keys.length, status, validationGain, code,
    validationCompute, gate, validationTaskLoss, validationBaselineLoss,
    validationImprovement: validationBaselineLoss - validationTaskLoss,
    testTaskLoss, testBaselineLoss, testImprovement, testCompute,
    testNetImprovement: testImprovement - midpoint(testCompute), maximumJWidth, finite,
  };
}

const results = WINDOWS.map(runWindow);
const mathPass = results.every(result => result.finite);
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
