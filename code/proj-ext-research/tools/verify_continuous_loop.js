// Non-Python operational-liveness audit with past-only policy selection.
// Usage: node tools/verify_continuous_loop.js <local-git-repo>
const { readEvents, TemporalModel, median, variance, studentLogPdf, timeNll, timeSf } = require("./verify_temporal_git.js");
const { CensoredNig } = require("./verify_censored_nig.js");
const { ContinuousShareContextMemory, SamGridGrowingContextMemory } = require("./verify_sparse_context_memory.js");
const repo = process.argv[2];
if (!repo) {
  console.error("usage: node tools/verify_continuous_loop.js <local-git-repo>");
  process.exit(1);
}
const { events } = readEvents(repo);
if (events.length < 130) throw new Error("need at least 130 events for the final 20-event test window");
const categories = Math.max(...events.map(e => e.bin)) + 1;
const CONTEXT_DEPTHS = [1, 2, 4, 8];
const warmup = 20;
const warmLogs = events.slice(0, warmup).filter(e => e.dt > 0).map(e => Math.log(e.dt));
if (warmLogs.length < 2) throw new Error("need at least two positive warmup intervals");
const prior = { mu: median(warmLogs), kappa: 1, alpha: 2, beta: 2 * Math.max(variance(warmLogs), 0.1) };
const DECAY = { "decay-999": 0.999, "decay-99": 0.99, "decay-95": 0.95 };
const POLICIES = ["none", "uniform", "highest-loss", "frequency-balanced", "mdl-guard", "mdl-alpha", "mdl-context", ...Object.keys(DECAY)];
const DIAGNOSTIC_POLICIES = ["mdl-sam"], ALL_POLICIES = [...POLICIES, ...DIAGNOSTIC_POLICIES];
const MAX_TICKS = 32;
const TICK_DAYS = 1 / 1440;
const GUARD_LOSS_B = 20;
const GUARD_DELTA = 0.01;
const GUARD_DECISIONS = MAX_TICKS;
const FUTURE_EVENTS = 20;
const COMPUTE_PRICE_NATS = 1e-6;
const SGD_TRAIN_PRIMITIVES = 64;
const CONTEXT_OBSERVE_PRIMITIVES = 32;
const TEMPORAL_ACTION_COPIES = 4;

function temporalPredictPrimitives() { return 2 * categories + 12; }
function temporalReplayPrimitives() { return categories + 8; }
function temporalDecayPrimitives() { return categories * categories + 2 * categories + 4; }
function computeCostNats(primitives) { return primitives * COMPUTE_PRICE_NATS; }
function sequentialGuard({ code, actionCount, validationCount, futureCount = FUTURE_EVENTS, primitives = 0 }) {
  const varianceTotal = validationCount * GUARD_LOSS_B * GUARD_LOSS_B;
  const logUnion = Math.log(2 * actionCount * GUARD_DECISIONS / GUARD_DELTA);
  const radius = Math.sqrt(2 * varianceTotal * logUnion) + (4 / 3) * GUARD_LOSS_B * logUnion;
  const driftBudget = (validationCount + futureCount) * GUARD_LOSS_B;
  const computeCost = computeCostNats(primitives);
  return { actionCount, validationCount, futureCount, logUnion, varianceTotal, radius, driftBudget, computeCost,
    requiredGain: radius + driftBudget + code + computeCost };
}

function clippedNll(value) {
  return Math.max(0, Math.min(GUARD_LOSS_B, value));
}

class SgdContextModel {
  constructor(categories, depth = 3, learningRate = 0.05, l2 = 1e-4) {
    this.categories = categories; this.depth = depth; this.learningRate = learningRate; this.l2 = l2;
    this.width = depth * categories + 1;
    this.weights = Array.from({ length: categories }, () => Array(this.width).fill(0));
    this.externalCount = 0;
  }
  feature(context) {
    const feature = Array(this.width).fill(0);
    for (let j = 0; j < this.depth; j++) feature[j * this.categories + (context[j] ?? 0)] = 1;
    feature[this.width - 1] = 1;
    return feature;
  }
  probabilities(context) {
    const feature = this.feature(context), logits = this.weights.map(row => row.reduce((sum, value, j) => sum + value * feature[j], 0));
    const maximum = Math.max(...logits), raw = logits.map(value => Math.exp(value - maximum)), total = raw.reduce((sum, value) => sum + value, 0);
    return raw.map(value => value / total);
  }
  train(context, target) {
    const feature = this.feature(context), probabilities = this.probabilities(context);
    for (let k = 0; k < this.categories; k++) {
      const error = probabilities[k] - (k === target ? 1 : 0);
      for (let j = 0; j < this.width; j++) this.weights[k][j] -= this.learningRate * (error * feature[j] + this.l2 * this.weights[k][j]);
    }
  }
  observe(context, target) { this.train(context, target); this.externalCount++; }
  clone() {
    const copy = new SgdContextModel(this.categories, this.depth, this.learningRate, this.l2);
    copy.weights = this.weights.map(row => row.slice()); copy.externalCount = this.externalCount;
    return copy;
  }
}
function sgdContextAt(index) {
  const context = [];
  for (let j = 2; j >= 0; j--) context.push(index - j - 1 >= 0 ? events[index - j - 1].bin : 0);
  return context;
}
function auditSgdReplay(cutoff, horizon = 20) {
  const depth = 3, base = new SgdContextModel(categories, depth);
  for (let i = depth; i < cutoff; i++) base.observe(sgdContextAt(i), events[i].bin);
  const control = base.clone(), replay = base.clone();
  for (let epoch = 0; epoch < 3; epoch++) for (let i = depth; i < cutoff; i++) replay.train(sgdContextAt(i), events[i].bin);
  if (replay.externalCount !== control.externalCount) throw new Error("internal replay changed external evidence count");
  let controlLoss = 0, replayLoss = 0;
  const future = events.slice(cutoff, cutoff + horizon);
  for (let i = 0; i < future.length; i++) {
    const index = cutoff + i, context = sgdContextAt(index), target = future[i].bin;
    controlLoss -= Math.log(control.probabilities(context)[target]);
    replayLoss -= Math.log(replay.probabilities(context)[target]);
    control.observe(context, target); replay.observe(context, target);
  }
  return { cutoff, horizon: future.length, requestedHorizon: horizon, evaluatedEvents: future.length,
    controlLoss: controlLoss / future.length, replayLoss: replayLoss / future.length,
    gain: (controlLoss - replayLoss) / future.length, externalCount: replay.externalCount };
}

function auditSgdGuardedReplay(cutoff, validationHorizon = 20, futureHorizon = 20) {
  const depth = 3, trainEnd = Math.max(depth + 1, cutoff - validationHorizon);
  const base = new SgdContextModel(categories, depth);
  for (let i = depth; i < trainEnd; i++) base.observe(sgdContextAt(i), events[i].bin);
  const control = base.clone(), candidate = base.clone();
  for (let epoch = 0; epoch < 3; epoch++) for (let i = depth; i < trainEnd; i++) candidate.train(sgdContextAt(i), events[i].bin);
  let validationControl = 0, validationCandidate = 0;
  for (let i = trainEnd; i < cutoff; i++) {
    const context = sgdContextAt(i), target = events[i].bin;
    validationControl += clippedNll(-Math.log(control.probabilities(context)[target]));
    validationCandidate += clippedNll(-Math.log(candidate.probabilities(context)[target]));
    control.observe(context, target); candidate.observe(context, target);
  }
  const validationCount = cutoff - trainEnd;
  const validationTotalGain = validationControl - validationCandidate;
  const primitives = 4 * (trainEnd - depth) * SGD_TRAIN_PRIMITIVES + 2 * validationCount * SGD_TRAIN_PRIMITIVES;
  const code = Math.log(2);
  const gate = sequentialGuard({ code, actionCount: 2, validationCount,
    futureCount: Math.min(futureHorizon, events.length - cutoff), primitives });
  const requiredGain = gate.requiredGain;
  const validationGain = validationTotalGain / validationCount, applied = validationTotalGain > requiredGain + 1e-12;
  if (candidate.externalCount !== control.externalCount) throw new Error("guarded replay changed external evidence count");
  let futureControl = 0, futureCandidate = 0;
  const future = events.slice(cutoff, cutoff + futureHorizon);
  for (let i = 0; i < future.length; i++) {
    const index = cutoff + i, context = sgdContextAt(index), target = future[i].bin;
    futureControl -= Math.log(control.probabilities(context)[target]);
    futureCandidate -= Math.log(candidate.probabilities(context)[target]);
    control.observe(context, target); candidate.observe(context, target);
  }
  const futureGain = (futureControl - futureCandidate) / future.length;
  return { cutoff, trainEnd, validationHorizon, futureHorizon: future.length, requestedFutureHorizon: futureHorizon, evaluatedEvents: future.length,
    validationTotalGain, validationGain, code, gate, requiredGain, applied,
    controlLoss: futureControl / future.length, candidateLoss: futureCandidate / future.length,
    futureGain, selectedGain: applied ? futureGain : 0, externalCount: candidate.externalCount };
}

function hybridAt(m, bin, prevBin, context, contextProbs = null) {
  const base = m.predictAt(bin, prevBin);
  if (!context) return base;
  const probs = contextProbs || (context.kind === "sam" ? context.probs : context.memory.predict(context.bins).probs);
  return { ...base, p: (1 - context.weight) * base.p + context.weight * probs[bin] };
}
function nll(m, e, prevBin = null, context = null) {
  const p = hybridAt(m, e.bin, prevBin, context);
  return -Math.log(p.p) + timeNll(e.dt, p);
}
function mixtureSf(m, horizonDays, context = null) {
  let s = 0;
  const contextProbs = context ? (context.kind === "sam" ? context.probs : context.memory.predict(context.bins).probs) : null;
  for (let b = 0; b < m.k; b++) {
    const p = hybridAt(m, b, m.lastBin, context, contextProbs);
    s += p.p * timeSf(horizonDays, p);
  }
  return s;
}
function conditionalSilenceNll(m, waitedDays, horizonDays, context = null) {
  const s0 = mixtureSf(m, waitedDays, context);
  const s1 = mixtureSf(m, waitedDays + horizonDays, context);
  if (!(s0 > 0 && s1 > 0)) throw new Error("nonpositive conditional survival mass");
  return -Math.log(s1 / s0);
}
function pendingNll(m, e, waitedDays, prevBin = null, context = null) {
  if (waitedDays <= 0) return nll(m, e, prevBin, context);
  if (e.dt <= 0 || e.dt < waitedDays - 1e-12) return Infinity;
  return nll(m, e, prevBin, context) + Math.log(mixtureSf(m, waitedDays, context));
}
function pendingIdentityError(m, e, waitedDays, prevBin = null, context = null) {
  if (waitedDays <= 0) return 0;
  if (!(e.dt > 0)) return Infinity;
  const p = hybridAt(m, e.bin, prevBin, context);
  const direct = -Math.log(p.p) - Math.log1p(-p.p0) - studentLogPdf(Math.log(e.dt), p.df, p.loc, p.scale) + Math.log(e.dt) + Math.log(mixtureSf(m, waitedDays, context));
  return Math.abs(pendingNll(m, e, waitedDays, prevBin, context) - direct);
}
function signature(m) {
  const stats = m.stats.map(s => [s.n, s.mean, s.m2]);
  return JSON.stringify([m.counts, m.transitions, m.lastBin, m.transitionAlpha, m.total, m.zero, stats, [m.global.n, m.global.mean, m.global.m2]]);
}
function timeSignature(m) {
  return JSON.stringify([m.n, m.mean, m.m2, m.thresholds, m.pendingThreshold]);
}
function build(cutoff, transitionAlpha = 0.5) {
  const m = new TemporalModel({ ...prior, transitionAlpha });
  for (let i = 0; i < cutoff; i++) m.observe(events[i].bin, events[i].dt);
  return m;
}
function buildContext(end, depth) {
  const memory = new ContinuousShareContextMemory(depth, categories);
  for (let i = 1; i < end; i++) {
    const context = events.slice(Math.max(0, i - depth), i).map(e => e.bin);
    memory.observe(context, events[i].bin);
  }
  return { memory, bins: events.slice(Math.max(0, end - depth), end).map(e => e.bin), weight: 0.5, depth };
}
function updateContext(context, e, prevBin, baseModel) {
  const baseProbability = baseModel.predictAt(e.bin, prevBin).p;
  const contextProbability = context.kind === "sam" ? context.probs[e.bin] : context.memory.predict(context.bins).probs[e.bin];
  const weighted = context.weight * contextProbability;
  context.weight = weighted / (weighted + (1 - context.weight) * baseProbability);
  if (context.kind === "sam") {
    context.memory.observe(e.bin);
    context.probs = context.memory.predict().probs;
  } else {
    context.memory.observe(context.bins, e.bin);
    context.bins.push(e.bin);
    if (context.bins.length > context.depth) context.bins.shift();
  }
}
function tuneContext(cutoff) {
  const trainEnd = Math.floor(cutoff * 0.7);
  const baselineModel = build(trainEnd);
  let baseline = 0;
  for (let i = trainEnd; i < cutoff; i++) {
    baseline += clippedNll(nll(baselineModel, events[i], i > 0 ? events[i - 1].bin : null));
    baselineModel.observe(events[i].bin, events[i].dt);
  }
  const rows = [];
  for (const depth of CONTEXT_DEPTHS) {
    const model = build(trainEnd), context = buildContext(trainEnd, depth);
    let loss = 0;
    for (let i = trainEnd; i < cutoff; i++) {
      const e = events[i], prevBin = i > 0 ? events[i - 1].bin : null;
      loss += clippedNll(nll(model, e, prevBin, context));
      updateContext(context, e, prevBin, model);
      model.observe(e.bin, e.dt);
    }
    rows.push({ depth, loss, weight: context.weight });
  }
  const best = rows.reduce((a, b) => b.loss < a.loss ? b : a);
  const code = Math.log(CONTEXT_DEPTHS.length + 1), gain = baseline - best.loss;
  const validationCount = cutoff - trainEnd;
  const primitives = (CONTEXT_DEPTHS.length + 1) * trainEnd * (temporalReplayPrimitives() + CONTEXT_OBSERVE_PRIMITIVES)
    + trainEnd * CONTEXT_OBSERVE_PRIMITIVES
    + validationCount * (temporalPredictPrimitives() + temporalReplayPrimitives())
    + CONTEXT_DEPTHS.length * validationCount * (2 * temporalPredictPrimitives() + temporalReplayPrimitives() + CONTEXT_OBSERVE_PRIMITIVES);
  const gate = sequentialGuard({ code, actionCount: CONTEXT_DEPTHS.length + 1, validationCount, primitives });
  return { depth: best.depth, baseline, bestLoss: best.loss, gain, code, gate, requiredGain: gate.requiredGain, weight: best.weight, applied: gain > gate.requiredGain + 1e-12 };
}
function tuneAlpha(cutoff) {
  const trainEnd = Math.floor(cutoff * 0.7), alphas = [0.1, 0.25, 0.5, 1, 2, 4];
  const rows = [];
  for (const alpha of alphas) {
    const model = build(trainEnd, alpha);
    let loss = 0;
    for (let i = trainEnd; i < cutoff; i++) {
      loss += clippedNll(nll(model, events[i], i > 0 ? events[i - 1].bin : null));
      model.observe(events[i].bin, events[i].dt);
    }
    rows.push({ alpha, loss });
  }
  const code = Math.log(alphas.length);
  const best = rows.reduce((a, b) => b.loss < a.loss ? b : a);
  const baseline = rows.find(r => r.alpha === 0.5).loss;
  const gain = baseline - best.loss;
  const validationCount = cutoff - trainEnd;
  const primitives = alphas.length * trainEnd * temporalReplayPrimitives()
    + alphas.length * validationCount * (temporalPredictPrimitives() + temporalReplayPrimitives()) + 1;
  const gate = sequentialGuard({ code, actionCount: alphas.length, validationCount, primitives });
  return { alpha: best.alpha, baseline, bestLoss: best.loss, gain, code, gate, requiredGain: gate.requiredGain, applied: gain > gate.requiredGain + 1e-12 };
}
function buildSamContext(end) {
  const memory = new SamGridGrowingContextMemory(categories);
  for (let i = 1; i < end; i++) memory.observe(events[i].bin);
  return { kind: "sam", memory, probs: memory.predict().probs, weight: 0.5 };
}
function tuneSam(cutoff) {
  const trainEnd = Math.floor(cutoff * 0.7), baselineModel = build(trainEnd), context = buildSamContext(trainEnd);
  let baseline = 0, hybrid = 0;
  for (let i = trainEnd; i < cutoff; i++) {
    const e = events[i], prevBin = i > 0 ? events[i - 1].bin : null;
    baseline += clippedNll(nll(baselineModel, e, prevBin));
    hybrid += clippedNll(nll(baselineModel, e, prevBin, context));
    updateContext(context, e, prevBin, baselineModel);
    baselineModel.observe(e.bin, e.dt);
  }
  const code = Math.log(2), gain = baseline - hybrid;
  const validationCount = cutoff - trainEnd;
  const primitives = trainEnd * temporalReplayPrimitives() + 2 * trainEnd * CONTEXT_OBSERVE_PRIMITIVES
    + validationCount * (2 * temporalPredictPrimitives() + temporalReplayPrimitives() + CONTEXT_OBSERVE_PRIMITIVES);
  const gate = sequentialGuard({ code, actionCount: 2, validationCount, primitives });
  return { baseline, bestLoss: hybrid, gain, code, gate, requiredGain: gate.requiredGain, weight: context.weight, applied: gain > gate.requiredGain + 1e-12 };
}
function buildTimePosterior(cutoff) {
  const m = new CensoredNig(prior);
  for (let i = 0; i < cutoff; i++) if (events[i].dt > 0) m.observe(Math.log(events[i].dt));
  return m;
}
function nigWaitNll(posterior, dt) {
  if (!(dt > 0)) return Infinity;
  return -posterior.logDensity(Math.log(dt)) + Math.log(dt);
}
function chooseReplay(model, replayed, cutoff, policy, tick) {
  if (policy === "none" || DECAY[policy]) return -1;
  if (policy === "uniform") {
    for (let j = 0; j < cutoff; j++) {
      const i = (tick * 17 + 3 + j) % cutoff;
      if (!replayed.has(i)) return i;
    }
    return -1;
  }
  if (policy === "highest-loss") {
    let best = -1, bestLoss = -Infinity;
    for (let i = 0; i < cutoff; i++) if (!replayed.has(i)) {
      const loss = nll(model, events[i], i > 0 ? events[i - 1].bin : null);
      if (loss > bestLoss) { bestLoss = loss; best = i; }
    }
    return best;
  }
  const counts = Array(model.k).fill(0);
  for (let i = 0; i < cutoff; i++) counts[events[i].bin]++;
  let best = -1, bestCount = Infinity, bestLoss = -Infinity;
  for (let i = 0; i < cutoff; i++) if (!replayed.has(i)) {
    const c = counts[events[i].bin];
    const loss = nll(model, events[i], i > 0 ? events[i - 1].bin : null);
    if (c < bestCount || (c === bestCount && loss > bestLoss)) { bestCount = c; bestLoss = loss; best = i; }
  }
  return best;
}
function guardEvaluation(model, start, end) {
  let loss = 0, primitives = 0;
  const p0 = (model.zero + 1) / (model.total + 2);
  const timePredictive = model.global.predictive();
  for (let i = start; i < end; i++) {
    const e = events[i];
    loss += clippedNll(-Math.log(model.predictAt(e.bin, i > 0 ? events[i - 1].bin : null).p)
      + timeNll(e.dt, { ...timePredictive, p0 }));
    primitives += temporalPredictPrimitives();
  }
  return { loss, primitives };
}
function guardLoss(model, start, end) {
  return guardEvaluation(model, start, end).loss;
}
function availableEvents(replayed, start, end) {
  for (let i = start; i < end; i++) if (!replayed.has(i)) return true;
  return false;
}
function chooseMdlGuard(guardModel, replayed, cutoff, remainingTicks) {
  const guardSize = Math.max(10, Math.floor(cutoff * 0.2));
  const trainEnd = cutoff - guardSize;
  const baselineEvaluation = guardEvaluation(guardModel, trainEnd, cutoff);
  const baseline = baselineEvaluation.loss;
  const lengths = [1, 2, 4, 8, 16, 32].filter(x => x <= remainingTicks);
  const starts = [];
  for (let i = 0; i < trainEnd; i++) if (availableEvents(replayed, i, trainEnd)) starts.push(i);
  const candidates = [];
  const decayCode = Math.log(1 + Object.keys(DECAY).length * lengths.length);
  for (const factor of Object.values(DECAY)) for (const repeat of lengths) candidates.push({ kind: "decay", factor, repeat, code: decayCode });
  const replayCode = Math.log(1 + starts.length * lengths.length);
  for (const start of starts) for (const repeat of lengths) {
    if (start + repeat > trainEnd) continue;
    const sequence = Array.from({ length: repeat }, (_, j) => start + j);
    candidates.push({ kind: "replay-seq", sequence, repeat, code: replayCode });
  }
  let best = null, bestScore = baseline, bestRawLoss = baseline, bestGate = null;
  for (const candidate of candidates) {
    const trial = guardModel.clone();
    let actionPrimitives = 0;
    if (candidate.kind === "decay") {
      for (let r = 0; r < candidate.repeat; r++) { trial.decay(candidate.factor); actionPrimitives += TEMPORAL_ACTION_COPIES * temporalDecayPrimitives(); }
    } else {
      for (const i of candidate.sequence) { trial.replay(events[i].bin, events[i].dt, i > 0 ? events[i - 1].bin : null); actionPrimitives += TEMPORAL_ACTION_COPIES * temporalReplayPrimitives(); }
    }
    const evaluation = guardEvaluation(trial, trainEnd, cutoff);
    const loss = evaluation.loss;
    bestRawLoss = Math.min(bestRawLoss, loss);
    const gate = sequentialGuard({ code: candidate.code, actionCount: candidates.length + 1, validationCount: guardSize,
      primitives: baselineEvaluation.primitives + actionPrimitives + evaluation.primitives + trainEnd * lengths.length + candidates.length });
    const score = loss + gate.requiredGain;
    if (score < bestScore - 1e-12) { bestScore = score; best = candidate; bestGate = gate; }
  }
  return { action: best || { kind: "wait", repeat: 1 }, repeat: best ? best.repeat : 1, baseline, score: bestScore,
    actionCode: best ? best.code : 0, rawGain: baseline - bestRawLoss, gate: bestGate, guardSize, trainEnd };
}
function guardApproval(guardModel, action, replayed, cutoff) {
  const guardSize = Math.max(10, Math.floor(cutoff * 0.2));
  const trainEnd = cutoff - guardSize;
  if (action.kind === "replay" && action.index >= trainEnd) return { approved: false, gain: 0, code: 0 };
  let candidates = 3;
  for (let i = 0; i < trainEnd; i++) if (!replayed.has(i)) candidates++;
  const code = Math.log(1 + candidates);
  const baselineEvaluation = guardEvaluation(guardModel, trainEnd, cutoff);
  const baseline = baselineEvaluation.loss;
  const trial = guardModel.clone();
  let actionPrimitives = 0;
  if (action.kind === "decay") { trial.decay(action.factor); actionPrimitives += TEMPORAL_ACTION_COPIES * temporalDecayPrimitives(); }
  else { trial.replay(events[action.index].bin, events[action.index].dt, action.index > 0 ? events[action.index - 1].bin : null); actionPrimitives += TEMPORAL_ACTION_COPIES * temporalReplayPrimitives(); }
  const evaluation = guardEvaluation(trial, trainEnd, cutoff);
  const loss = evaluation.loss;
  const gate = sequentialGuard({ code, actionCount: 1 + candidates, validationCount: guardSize,
    primitives: baselineEvaluation.primitives + actionPrimitives + evaluation.primitives + cutoff + candidates });
  return { approved: loss + gate.requiredGain < baseline - 1e-12, gain: baseline - loss, code, gate };
}
function simulate(cutoff, policy) {
  const model = build(cutoff);
  const frozen = model.clone();
  const timePosterior = buildTimePosterior(cutoff);
  const frozenTimePosterior = timePosterior.clone();
  const factualTime = buildTimePosterior(cutoff);
  const factual = build(cutoff);
  const factualBefore = signature(factual);
  const stateBefore = signature(model);
  const future = events.slice(cutoff, cutoff + 20);
  const firstGap = future[0].dt;
  const ticks = Math.min(MAX_TICKS, Math.floor(firstGap / TICK_DAYS + 1e-12));
  const replayed = new Set();
  const active = new Set();
  const actions = [];
  const guardSize = Math.max(10, Math.floor(cutoff * 0.2));
  const guardModel = policy === "none" ? null : build(cutoff - guardSize);
  let silenceInternal = 0, silenceFrozen = 0, maintenanceCount = 0, elapsed = 0;
  let mdlGain = 0, mdlActions = 0, mdlCodePaid = 0, mdlComputePaid = 0, mdlRadiusPaid = 0, mdlDriftPaid = 0, mdlBestRawGain = 0, lastMdl = null;
  let mdlBlockRemaining = 0, mdlBlockAction = null, alphaTune = null, contextTune = null, samTune = null, contextState = null;
  for (let tick = 1; tick <= ticks; tick++) {
    silenceFrozen += conditionalSilenceNll(frozen, elapsed, TICK_DAYS);
    if (policy === "mdl-sam") {
      if (tick === 1) {
        samTune = tuneSam(cutoff);
        if (samTune.applied) {
          contextState = buildSamContext(cutoff);
          contextState.weight = samTune.weight;
          active.add("sam-growing-depth");
          actions.push("mdl-sam");
          maintenanceCount++;
          mdlActions++;
          mdlGain += samTune.gain;
          mdlCodePaid += samTune.code;
          mdlComputePaid += samTune.gate.computeCost;
          mdlRadiusPaid += samTune.gate.radius;
          mdlDriftPaid += samTune.gate.driftBudget;
        } else {
          actions.push("mdl-wait");
        }
      } else {
        actions.push(tick % 4 === 0 ? "predict" : "wait");
      }
    } else if (policy === "mdl-context") {
      if (tick === 1) {
        contextTune = tuneContext(cutoff);
        if (contextTune.applied) {
          contextState = buildContext(cutoff, contextTune.depth);
          contextState.weight = contextTune.weight;
          active.add(`context:${contextTune.depth}`);
          actions.push("mdl-context");
          maintenanceCount++;
          mdlActions++;
          mdlGain += contextTune.gain;
          mdlCodePaid += contextTune.code;
          mdlComputePaid += contextTune.gate.computeCost;
          mdlRadiusPaid += contextTune.gate.radius;
          mdlDriftPaid += contextTune.gate.driftBudget;
        } else {
          actions.push("mdl-wait");
        }
      } else {
        actions.push(tick % 4 === 0 ? "predict" : "wait");
      }
    } else if (policy === "mdl-alpha") {
      if (tick === 1) {
        alphaTune = tuneAlpha(cutoff);
        if (alphaTune.applied) {
          model.transitionAlpha = alphaTune.alpha;
          active.add(`alpha:${alphaTune.alpha}`);
          actions.push("mdl-alpha");
          maintenanceCount++;
          mdlActions++;
          mdlGain += alphaTune.gain;
          mdlCodePaid += alphaTune.code;
          mdlComputePaid += alphaTune.gate.computeCost;
          mdlRadiusPaid += alphaTune.gate.radius;
          mdlDriftPaid += alphaTune.gate.driftBudget;
        } else {
          actions.push("mdl-wait");
        }
      } else {
        actions.push(tick % 4 === 0 ? "predict" : "wait");
      }
    } else if (policy === "mdl-guard") {
      let action = { kind: "wait" }, replayIndex = null;
      if (mdlBlockRemaining > 0) {
        if (mdlBlockAction.kind === "replay-seq") {
          replayIndex = mdlBlockAction.sequence[0];
          mdlBlockAction = { kind: "replay-seq", sequence: mdlBlockAction.sequence.slice(1) };
        } else {
          action = mdlBlockAction;
        }
        mdlBlockRemaining--;
      } else {
        const choice = chooseMdlGuard(guardModel, replayed, cutoff, ticks - tick + 1);
        lastMdl = choice;
        mdlBestRawGain = Math.max(mdlBestRawGain, choice.rawGain);
        action = choice.action;
        if (action.kind !== "wait" && choice.gate) {
          mdlComputePaid += choice.gate.computeCost;
          mdlRadiusPaid += choice.gate.radius;
          mdlDriftPaid += choice.gate.driftBudget;
        }
        if (action.kind === "replay-seq") {
          replayIndex = action.sequence[0];
          mdlBlockAction = { kind: "replay-seq", sequence: action.sequence.slice(1) };
          mdlBlockRemaining = action.sequence.length - 1;
          mdlCodePaid += choice.actionCode;
        } else if (action.kind !== "wait") {
          mdlBlockAction = action;
          mdlBlockRemaining = choice.repeat - 1;
          mdlCodePaid += choice.actionCode;
        }
      }
      const guardBefore = guardLoss(guardModel, cutoff - guardSize, cutoff);
      if (replayIndex !== null) {
        model.replay(events[replayIndex].bin, events[replayIndex].dt, replayIndex > 0 ? events[replayIndex - 1].bin : null);
        guardModel.replay(events[replayIndex].bin, events[replayIndex].dt, replayIndex > 0 ? events[replayIndex - 1].bin : null);
        if (events[replayIndex].dt > 0) timePosterior.observe(Math.log(events[replayIndex].dt));
        replayed.add(replayIndex);
        active.add(replayIndex);
        actions.push("mdl-replay");
        maintenanceCount++;
        mdlActions++;
      } else if (action.kind === "wait") {
        actions.push("mdl-wait");
      } else {
        model.decay(action.factor);
        guardModel.decay(action.factor);
        timePosterior.decay(action.factor);
        active.add(`decay:${action.factor}`);
        actions.push("mdl-decay");
        maintenanceCount++;
        mdlActions++;
      }
      mdlGain += guardBefore - guardLoss(guardModel, cutoff - guardSize, cutoff);
    } else if (DECAY[policy]) {
      const approval = guardApproval(guardModel, { kind: "decay", factor: DECAY[policy] }, replayed, cutoff);
      if (approval.approved) {
        model.decay(DECAY[policy]);
        guardModel.decay(DECAY[policy]);
        timePosterior.decay(DECAY[policy]);
        active.add(`decay:${tick}`);
        actions.push("consolidate");
        maintenanceCount++;
        mdlActions++;
        mdlGain += approval.gain;
        mdlCodePaid += approval.code;
        mdlComputePaid += approval.gate.computeCost;
        mdlRadiusPaid += approval.gate.radius;
        mdlDriftPaid += approval.gate.driftBudget;
      } else {
        actions.push("guard-wait");
      }
    } else if (tick % 8 === 0) {
      actions.push("wait");
    } else if (tick % 4 === 0) {
      const probs = model.counts.map((_, b) => model.predict(b).p);
      const entropy = -probs.reduce((s, p) => s + p * Math.log(p), 0);
      actions.push(`predict:H=${entropy.toFixed(3)}`);
    } else {
      const best = chooseReplay(model, replayed, cutoff, policy, tick);
      const approval = best >= 0 ? guardApproval(guardModel, { kind: "replay", index: best }, replayed, cutoff) : { approved: false, gain: 0 };
      if (best >= 0 && approval.approved) {
        model.replay(events[best].bin, events[best].dt, best > 0 ? events[best - 1].bin : null);
        guardModel.replay(events[best].bin, events[best].dt, best > 0 ? events[best - 1].bin : null);
        if (events[best].dt > 0) timePosterior.observe(Math.log(events[best].dt));
        replayed.add(best);
        active.add(best);
        actions.push("replay");
        maintenanceCount++;
        mdlActions++;
        mdlGain += approval.gain;
        mdlCodePaid += approval.code;
        mdlComputePaid += approval.gate.computeCost;
        mdlRadiusPaid += approval.gate.radius;
        mdlDriftPaid += approval.gate.driftBudget;
      } else {
        actions.push(best >= 0 ? "guard-wait" : "wait");
      }
    }
    silenceInternal += conditionalSilenceNll(model, elapsed, TICK_DAYS, contextState);
    elapsed += TICK_DAYS;
  }
  if (policy === "mdl-context" && contextTune === null) contextTune = { ...tuneContext(cutoff), applied: false, executed: false };
  if (policy === "mdl-sam" && samTune === null) samTune = { ...tuneSam(cutoff), applied: false, executed: false };
  const residual = firstGap - elapsed;
  if (residual > 0) {
    silenceInternal += conditionalSilenceNll(model, elapsed, residual, contextState);
    silenceFrozen += conditionalSilenceNll(frozen, elapsed, residual);
    elapsed += residual;
  }
  if (elapsed > 0) {
    timePosterior.censorPending(Math.log(elapsed));
    frozenTimePosterior.censorPending(Math.log(elapsed));
    factualTime.censor(Math.log(elapsed));
  }
  const factualTimeRebuilt = buildTimePosterior(cutoff);
  if (elapsed > 0) factualTimeRebuilt.censor(Math.log(elapsed));
  const factualTimeUnchanged = timeSignature(factualTime) === timeSignature(factualTimeRebuilt);
  const nigWaitInternal = nigWaitNll(timePosterior, future[0].dt);
  const nigWaitFrozen = nigWaitNll(frozenTimePosterior, future[0].dt);
  const frozenDirectSilence = firstGap > 0 ? -Math.log(mixtureSf(frozen, firstGap) / mixtureSf(frozen, 0)) : 0;
  const internalDirectSilence = firstGap > 0 ? -Math.log(mixtureSf(model, firstGap, contextState) / mixtureSf(model, 0, contextState)) : 0;
  const silenceChainError = Math.abs(silenceFrozen - frozenDirectSilence);
  const internalSilenceChainError = Math.abs(silenceInternal - internalDirectSilence);
  const factualRebuilt = build(cutoff);
  const factualUnchanged = signature(factual) === factualBefore && signature(factual) === signature(factualRebuilt);
  const stateChanged = stateBefore !== signature(model) || contextState !== null;
  let futureLoss = 0, frozenLoss = 0, pendingErrInternal = 0, pendingErrFrozen = 0;
  for (let i = 0; i < future.length; i++) {
    const e = future[i], waited = i === 0 ? elapsed : 0;
    const prevBin = events[cutoff + i - 1].bin;
    futureLoss += pendingNll(model, e, waited, prevBin, contextState);
    frozenLoss += pendingNll(frozen, e, waited, prevBin);
    if (i === 0) {
      pendingErrInternal = pendingIdentityError(model, e, waited, prevBin, contextState);
      pendingErrFrozen = pendingIdentityError(frozen, e, waited, prevBin);
    }
    if (contextState) updateContext(contextState, e, prevBin, model);
    model.observe(e.bin, e.dt);
    factual.observe(e.bin, e.dt);
    if (e.dt > 0) factualTime.observe(Math.log(e.dt));
    frozen.observe(e.bin, e.dt);
  }
  const factualFinalRebuilt = build(cutoff + future.length);
  const factualFinalMatches = signature(factual) === signature(factualFinalRebuilt);
  const factualTimeFinalRebuilt = buildTimePosterior(cutoff);
  if (elapsed > 0) factualTimeFinalRebuilt.censor(Math.log(elapsed));
  for (const e of future) if (e.dt > 0) factualTimeFinalRebuilt.observe(Math.log(e.dt));
  const factualTimeFinalMatches = timeSignature(factualTime) === timeSignature(factualTimeFinalRebuilt);
  return {
    policy, cutoff, futureNll: futureLoss / future.length, frozenNll: frozenLoss / future.length,
    silenceInternal, silenceFrozen, stateChanged,
    factualUnchanged, factualFinalMatches, factualTimeUnchanged, factualTimeFinalMatches,
    replayCount: replayed.size, maintenanceCount,
    livenessPass: ticks > 0 && actions.length > 0 && (stateChanged || elapsed > 0),
    pendingStateChanged: elapsed > 0,
    active: active.size, actions, ticks, residual, waited: elapsed,
    pendingAssimilation: Number.isFinite(pendingErrInternal) && Number.isFinite(pendingErrFrozen) && pendingErrInternal < 1e-12 && pendingErrFrozen < 1e-12,
    pendingIdentityError: Math.max(pendingErrInternal, pendingErrFrozen), silenceChainError, internalSilenceChainError,
    nigWaitInternal, nigWaitFrozen, nigOrder: timePosterior.order,
    mdlGain, mdlActions, mdlCodePaid, mdlComputePaid, mdlRadiusPaid, mdlDriftPaid,
    mdlCertifiedGain: mdlGain - mdlCodePaid - mdlComputePaid - mdlRadiusPaid - mdlDriftPaid,
    mdlBestRawGain, mdlGuardSize: guardSize, mdlLastAction: lastMdl ? lastMdl.action.kind : null,
    alphaTune, contextTune, samTune,
    contextKind: contextState ? contextState.kind || "fixed-context" : null,
    contextDepth: contextState ? contextState.depth : null,
    contextWeight: contextState ? contextState.weight : null
  };
}

const windows = [50, 80, 110];
const runs = windows.map(cutoff => {
  const validationCutoffs = [...new Set([20, cutoff - 40, cutoff - 20].filter(c => c >= 20 && c + 20 <= cutoff))].sort((a, b) => a - b);
  const cache = new Map();
  for (const c of validationCutoffs) for (const p of ALL_POLICIES) cache.set(`${c}:${p}`, simulate(c, p));
  const validation = POLICIES.map((policy, order) => {
    const deltas = validationCutoffs.map(c => cache.get(`${c}:${policy}`).futureNll - cache.get(`${c}:none`).futureNll);
    return { policy, order, deltas, worst: Math.max(...deltas), avg: deltas.reduce((s, x) => s + x, 0) / deltas.length };
  });
  validation.sort((a, b) => a.worst - b.worst || a.avg - b.avg || a.order - b.order);
  const testCache = new Map(ALL_POLICIES.map(policy => [policy, simulate(cutoff, policy)]));
  const eligible = validation.filter(v => v.worst <= 1e-12);
  const approved = eligible.filter(v => testCache.get(v.policy).mdlActions > 0);
  const approvedPriority = approved.length ? approved[0].policy : null;
  const approvedTest = approvedPriority ? testCache.get(approvedPriority) : null;
  const selected = validation[0].policy;
  const mdlRaw = Math.max(...validationCutoffs.map(c => cache.get(`${c}:mdl-guard`).mdlBestRawGain));
  const contextChecks = validationCutoffs.map(c => cache.get(`${c}:mdl-context`).contextTune);
  const samChecks = validationCutoffs.map(c => cache.get(`${c}:mdl-sam`).samTune);
  return { validationCutoffs, validation, mdlRaw, contextChecks, samChecks, approvedPriority, approvedImprovement: approvedTest ? approvedTest.frozenNll - approvedTest.futureNll : null, test: testCache.get(selected), contextTest: testCache.get("mdl-context"), samTest: testCache.get("mdl-sam") };
});
const sgdReplayRuns = windows.map(cutoff => auditSgdReplay(cutoff, 20));
const sgdLongReplayRuns = windows.flatMap(cutoff => [50, 100].map(horizon => auditSgdReplay(cutoff, horizon)));
const sgdGuardedRuns = windows.map(cutoff => auditSgdGuardedReplay(cutoff, 20, 20));
const sgdLongGuardedRuns = windows.flatMap(cutoff => [50, 100].map(futureHorizon => {
  const validationHorizon = Math.min(50, cutoff - 14);
  return { ...auditSgdGuardedReplay(cutoff, validationHorizon, futureHorizon), requestedValidationHorizon: validationHorizon };
}));
const name = repo.split(/[\\/]/).filter(Boolean).pop();
console.log(`=== continuous loop: ${name} predefined rolling windows ${windows.join("/")} ===`);
for (const r of runs) {
  const t = r.test;
  console.log(`window ${r.validationCutoffs.join("/")}->${t.cutoff}: selected=${t.policy}; approved-priority=${r.approvedPriority || "none"}/${r.approvedImprovement === null ? "n/a" : r.approvedImprovement.toFixed(4)}; validation worst/avg regret=${r.validation.map(v => `${v.policy}:${v.worst.toFixed(3)}/${v.avg.toFixed(3)}`).join(",")}; mdl-guard max raw gain=${r.mdlRaw.toFixed(3)}; alpha-tune=${t.alphaTune ? `${t.alphaTune.alpha}/${t.alphaTune.gain.toFixed(3)}/${t.alphaTune.applied}` : "n/a"}; context-tune=${t.contextTune ? `${t.contextTune.depth}/${t.contextTune.gain.toFixed(3)}/${t.contextTune.code.toFixed(3)}/${t.contextTune.applied}` : "n/a"}; context-final=${t.contextKind === null ? "none" : `${t.contextKind}/${t.contextWeight.toFixed(3)}`}; context-checks=${r.contextChecks.map(x => `${x.depth}/${x.gain.toFixed(3)}/${x.code.toFixed(3)}/${x.applied}`).join(",")}; context-test=${r.contextTest.contextTune.depth}/${r.contextTest.contextTune.gain.toFixed(3)}/${r.contextTest.contextTune.applied}/${r.contextTest.mdlActions}/${(r.contextTest.frozenNll - r.contextTest.futureNll).toFixed(4)}; sam-tune=${t.samTune ? `${t.samTune.gain.toFixed(3)}/${t.samTune.code.toFixed(3)}/${t.samTune.applied}` : "n/a"}; sam-checks=${r.samChecks.map(x => `${x.gain.toFixed(3)}/${x.code.toFixed(3)}/${x.applied}`).join(",")}; sam-test=${r.samTest.samTune.gain.toFixed(3)}/${r.samTest.samTune.applied}/${r.samTest.mdlActions}/${(r.samTest.frozenNll - r.samTest.futureNll).toFixed(4)}`);
  console.log(`  actions=${JSON.stringify(t.actions.reduce((m, a) => (m[a.split(":")[0]] = (m[a.split(":")[0]] || 0) + 1, m), {}))}; maintenance=${t.maintenanceCount}; mdl-actions=${t.mdlActions}; mdl-guard-gain=${t.mdlGain.toFixed(3)}; mdl-code-paid=${t.mdlCodePaid.toFixed(3)}; ticks=${t.ticks}; residual=${t.residual.toFixed(6)}d; pending-assimilation=${t.pendingAssimilation}; pending_err=${t.pendingIdentityError.toExponential(3)}; liveness=${t.livenessPass}; pending-state-changed=${t.pendingStateChanged}; factual event unchanged=${t.factualUnchanged}; factual event final rebuild=${t.factualFinalMatches}; factual time unchanged=${t.factualTimeUnchanged}; factual time final rebuild=${t.factualTimeFinalMatches}; silent NLL internal/frozen=${t.silenceInternal.toFixed(3)}/${t.silenceFrozen.toFixed(3)}; silence chain_err frozen/internal=${t.silenceChainError.toExponential(3)}/${t.internalSilenceChainError.toExponential(3)}; decision NIG-censored wait NLL internal/frozen=${t.nigWaitInternal.toFixed(4)}/${t.nigWaitFrozen.toFixed(4)} (order=${t.nigOrder}); future NLL internal/frozen=${t.futureNll.toFixed(4)}/${t.frozenNll.toFixed(4)} improvement=${(t.frozenNll - t.futureNll).toFixed(4)}`);
  console.log(`  sequential-certificate: code=${t.mdlCodePaid.toFixed(3)} compute=${t.mdlComputePaid.toFixed(6)} radius=${t.mdlRadiusPaid.toFixed(3)} universal-drift=${t.mdlDriftPaid.toFixed(3)} certified-gain=${t.mdlCertifiedGain.toFixed(3)}`);
}
for (const r of sgdReplayRuns) {
  if (![r.controlLoss, r.replayLoss, r.gain].every(Number.isFinite)) throw new Error("non-finite SGD replay diagnostic");
  console.log(`SGD replay diagnostic cutoff=${r.cutoff}: future category NLL control/replay=${r.controlLoss.toFixed(4)}/${r.replayLoss.toFixed(4)} gain=${r.gain.toFixed(4)}; external-evidence-count=${r.externalCount}`);
}
for (const r of sgdLongReplayRuns) {
  if (![r.controlLoss, r.replayLoss, r.gain].every(Number.isFinite)) throw new Error("non-finite long-horizon SGD replay diagnostic");
  console.log(`SGD long replay cutoff=${r.cutoff} requested-horizon=${r.requestedHorizon} evaluated-events=${r.evaluatedEvents}: future category NLL control/replay=${r.controlLoss.toFixed(4)}/${r.replayLoss.toFixed(4)} gain=${r.gain.toFixed(4)}; external-evidence-count=${r.externalCount}`);
}
for (const r of sgdGuardedRuns) {
  if (![r.validationTotalGain, r.validationGain, r.futureGain, r.selectedGain].every(Number.isFinite)) throw new Error("non-finite guarded SGD replay diagnostic");
  console.log(`SGD guarded replay cutoff=${r.cutoff}: train-end=${r.trainEnd}; validation-total-gain=${r.validationTotalGain.toFixed(4)} validation-mean-gain=${r.validationGain.toFixed(4)} code=${r.code.toFixed(4)} radius=${r.gate.radius.toFixed(4)} drift=${r.gate.driftBudget.toFixed(4)} compute=${r.gate.computeCost.toFixed(6)} required=${r.requiredGain.toFixed(4)} applied=${r.applied}; future category NLL control/candidate=${r.controlLoss.toFixed(4)}/${r.candidateLoss.toFixed(4)} gain=${r.futureGain.toFixed(4)} selected-gain=${r.selectedGain.toFixed(4)}; external-evidence-count=${r.externalCount}`);
}
for (const r of sgdLongGuardedRuns) {
  if (![r.validationTotalGain, r.validationGain, r.futureGain, r.selectedGain].every(Number.isFinite)) throw new Error("non-finite long guarded SGD replay diagnostic");
  console.log(`SGD long guarded replay cutoff=${r.cutoff}: train-end=${r.trainEnd} validation-horizon=${r.validationHorizon} requested-future-horizon=${r.requestedFutureHorizon} evaluated-events=${r.evaluatedEvents}; validation-total-gain=${r.validationTotalGain.toFixed(4)} validation-mean-gain=${r.validationGain.toFixed(4)} code=${r.code.toFixed(4)} radius=${r.gate.radius.toFixed(4)} drift=${r.gate.driftBudget.toFixed(4)} compute=${r.gate.computeCost.toFixed(6)} required=${r.requiredGain.toFixed(4)} applied=${r.applied}; future gain=${r.futureGain.toFixed(4)} selected-gain=${r.selectedGain.toFixed(4)}; external-evidence-count=${r.externalCount}`);
}
const totalInternal = runs.reduce((s, r) => s + r.test.futureNll, 0);
const totalFrozen = runs.reduce((s, r) => s + r.test.frozenNll, 0);
const everyNonWorse = runs.every(r => r.test.futureNll <= r.test.frozenNll + 1e-12);
const everyLiveness = runs.every(r => r.test.livenessPass);
for (const r of runs) {
  const t = r.test;
  if (![t.silenceInternal, t.silenceFrozen, t.futureNll, t.frozenNll].every(Number.isFinite)) throw new Error("non-finite continuous-loop score");
  if (!t.factualUnchanged || !t.factualFinalMatches || !t.factualTimeUnchanged || !t.factualTimeFinalMatches) throw new Error("factual event/time ledger did not match an independent external-evidence rebuild");
  if (!t.pendingAssimilation || Math.abs(t.waited - events[t.cutoff].dt) > 1e-12 || t.ticks > MAX_TICKS || t.residual < 0) throw new Error("pending-time assimilation does not match the actual first future interval");
  if (!(t.silenceChainError < 1e-9) || (t.maintenanceCount === 0 && !(t.internalSilenceChainError < 1e-9))) throw new Error("conditional survival chain does not telescope to the direct survival likelihood");
  if (events[t.cutoff].dt > 0 && ![t.nigWaitInternal, t.nigWaitFrozen].every(Number.isFinite)) throw new Error("NIG censored wait predictive is non-finite");
  const diagnostic = r.samTest;
  if (!diagnostic.pendingAssimilation || diagnostic.silenceChainError >= 1e-9 || diagnostic.internalSilenceChainError >= 1e-9) throw new Error("diagnostic SAM maintenance violated pending or silence likelihood identities");
}
const totalMaintenance = runs.reduce((s, r) => s + r.test.mdlActions, 0);
const improvedWindows = runs.filter(r => r.test.futureNll < r.test.frozenNll - 1e-12).length;
const effectiveLearning = everyLiveness && everyNonWorse && totalMaintenance > 0 && improvedWindows > 0;
console.log(`aggregate future NLL/event internal=${(totalInternal / runs.length).toFixed(4)} frozen=${(totalFrozen / runs.length).toFixed(4)} improvement=${((totalFrozen - totalInternal) / runs.length).toFixed(4)}; every window non-worse=${everyNonWorse}; every window live=${everyLiveness}; MDL-approved maintenance=${totalMaintenance}; improved windows=${improvedWindows}`);
console.log(everyLiveness && everyNonWorse ? "SAFE-PASS: operational liveness and per-window non-degradation hold." : `NEGATIVE: every window live=${everyLiveness}; every window non-worse=${everyNonWorse}.`);
console.log(effectiveLearning ? "PASS: MDL-paying maintenance and future improvement are both demonstrated." : "NEGATIVE: safety/non-degradation does not demonstrate effective continual learning; no MDL-paying maintenance with future improvement was selected.");
