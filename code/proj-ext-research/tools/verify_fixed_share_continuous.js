"use strict";

const { readEvents, TemporalModel, median, variance, studentLogPdf, timeNll, timeSf } = require("./verify_temporal_git.js");

const repo = process.argv[2];
if (!repo) {
  console.error("usage: node tools/verify_fixed_share_continuous.js <local-git-repo>");
  process.exit(1);
}

const { events } = readEvents(repo);
if (events.length < 130) throw new Error("need at least 130 events for cutoff 110 plus 20 future events");
const categories = Math.max(...events.map(event => event.bin)) + 1;
const warmup = 20;
const warmLogs = events.slice(0, warmup).filter(event => event.dt > 0).map(event => Math.log(event.dt));
if (warmLogs.length < 2) throw new Error("need at least two positive warmup intervals");
const prior = { mu: median(warmLogs), kappa: 1, alpha: 2, beta: 2 * Math.max(variance(warmLogs), 0.1) };
const WINDOWS = [50, 80, 110];
const HORIZON = 20;
const TICK_DAYS = 1 / 1440;
const MAX_TICKS = 32;
const RHO = 0.1;
const SWITCH_GRID = [0, 1, 2, 4, 8];
const COMPUTE_PRICE_NATS = 1e-6;
const TEMPORAL_PREDICT_PRIMITIVES = 2 * categories + 12;
const REPLAY_ACTION_PRIMITIVES = 4 * (categories + 8);
const DECAY_ACTION_PRIMITIVES = 4 * (categories * categories + 2 * categories + 4);
const POLICY_NAMES = ["none", "replay", "decay-999", "decay-99", "decay-95"];
const DECAY_FACTORS = { "decay-999": 0.999, "decay-99": 0.99, "decay-95": 0.95 };
const POLICY_COUNT = POLICY_NAMES.length;

function logSumExp(values) {
  const maximum = Math.max(...values);
  return maximum + Math.log(values.reduce((sum, value) => sum + Math.exp(value - maximum), 0));
}

function buildModel(cutoff) {
  const model = new TemporalModel({ ...prior, transitionAlpha: 0.5 });
  for (let index = 0; index < cutoff; index++) model.observe(events[index].bin, events[index].dt);
  return model;
}

function modelSignature(model) {
  const stats = model.stats.map(stat => [stat.n, stat.mean, stat.m2]);
  return JSON.stringify([model.counts, model.transitions, model.lastBin, model.transitionAlpha,
    model.total, model.zero, stats, [model.global.n, model.global.mean, model.global.m2]]);
}

function logSurvival(model, waitedDays) {
  if (waitedDays <= 0) return 0;
  const terms = [];
  for (let bin = 0; bin < model.k; bin++) {
    const prediction = model.predictAt(bin, model.lastBin);
    const survival = timeSf(waitedDays, prediction);
    if (!(prediction.p > 0 && survival > 0 && Number.isFinite(survival))) {
      throw new Error("nonpositive or non-finite policy survival");
    }
    terms.push(Math.log(prediction.p) + Math.log(survival));
  }
  return logSumExp(terms);
}

function logEventJoint(model, event, previousBin) {
  const prediction = model.predictAt(event.bin, previousBin);
  const timeLoss = timeNll(event.dt, prediction);
  if (!(prediction.p > 0 && Number.isFinite(timeLoss))) throw new Error("nonpositive or non-finite event likelihood");
  return Math.log(prediction.p) - timeLoss;
}

function pendingIdentityError(model, event, previousBin, waitedDays) {
  if (waitedDays <= 0) return 0;
  if (!(event.dt > 0)) return Infinity;
  const prediction = model.predictAt(event.bin, previousBin);
  const conditional = -logEventJoint(model, event, previousBin) + logSurvival(model, waitedDays);
  const direct = -Math.log(prediction.p) - Math.log1p(-prediction.p0)
    - studentLogPdf(Math.log(event.dt), prediction.df, prediction.loc, prediction.scale)
    + Math.log(event.dt) + logSurvival(model, waitedDays);
  return Math.abs(conditional - direct);
}

function createPolicies(cutoff) {
  return POLICY_NAMES.map(name => ({
    name, model: buildModel(cutoff), cursor: 0, actionCount: 0, externalCount: 0,
  }));
}

function applyMaintenance(policy, cutoff, globalTick) {
  if (policy.name === "none") return 0;
  if (policy.name === "replay") {
    const index = (17 * globalTick + 3) % cutoff;
    policy.model.replay(events[index].bin, events[index].dt, index > 0 ? events[index - 1].bin : null);
    policy.cursor = index;
    policy.actionCount++;
    return REPLAY_ACTION_PRIMITIVES;
  }
  policy.model.decay(DECAY_FACTORS[policy.name]);
  policy.actionCount++;
  return DECAY_ACTION_PRIMITIVES;
}

function bestSwitchPathLosses(stepLosses) {
  const maximumSwitches = SWITCH_GRID[SWITCH_GRID.length - 1];
  let dp = Array.from({ length: POLICY_COUNT }, () => new Array(maximumSwitches + 1).fill(Infinity));
  for (let policy = 0; policy < POLICY_COUNT; policy++) dp[policy][0] = 0;
  for (const losses of stepLosses) {
    const next = Array.from({ length: POLICY_COUNT }, () => new Array(maximumSwitches + 1).fill(Infinity));
    for (let previous = 0; previous < POLICY_COUNT; previous++) {
      for (let switches = 0; switches <= maximumSwitches; switches++) {
        if (!Number.isFinite(dp[previous][switches])) continue;
        for (let policy = 0; policy < POLICY_COUNT; policy++) {
          const nextSwitches = switches + (policy === previous ? 0 : 1);
          if (nextSwitches > maximumSwitches) continue;
          next[policy][nextSwitches] = Math.min(next[policy][nextSwitches],
            dp[previous][switches] + losses[policy]);
        }
      }
    }
    dp = next;
  }
  return Object.fromEntries(SWITCH_GRID.map(switches => [switches, Math.min(...dp.map(row => row[switches]))]));
}

function runWindow(cutoff) {
  const policies = createPolicies(cutoff);
  const factual = buildModel(cutoff);
  const future = events.slice(cutoff, cutoff + HORIZON);
  let weights = new Array(POLICY_COUNT).fill(1 / POLICY_COUNT);
  let mixtureLoss = 0, mixtureSilenceLoss = 0, mixtureEventLoss = 0;
  let noneSilenceLoss = 0, noneDirectSilenceLoss = 0, noneSilenceMaxError = 0;
  let pendingMaxError = 0, computePrimitives = 0, minimumPriorMass = 1;
  let silenceSteps = 0, eventSteps = 0, tickCount = 0, residualSteps = 0, finitePositive = true;
  const stepLosses = [];
  const policySilenceLosses = new Array(POLICY_COUNT).fill(0);
  const policyEventLosses = new Array(POLICY_COUNT).fill(0);

  function accumulate(logLikelihoods, kind) {
    const logPrior = weights.map(weight => Math.log((1 - RHO) * weight + RHO / POLICY_COUNT));
    minimumPriorMass = Math.min(minimumPriorMass, ...logPrior.map(Math.exp));
    const logTerms = logPrior.map((value, index) => value + logLikelihoods[index]);
    const logMixture = logSumExp(logTerms);
    const losses = logLikelihoods.map(value => -value);
    if (!losses.every(value => Number.isFinite(value)) || !Number.isFinite(logMixture)) finitePositive = false;
    stepLosses.push(losses);
    mixtureLoss -= logMixture;
    if (kind === "silence") {
      silenceSteps++;
      mixtureSilenceLoss -= logMixture;
      noneSilenceLoss += losses[0];
      for (let policy = 0; policy < POLICY_COUNT; policy++) policySilenceLosses[policy] += losses[policy];
      computePrimitives += POLICY_COUNT * (POLICY_COUNT + categories * TEMPORAL_PREDICT_PRIMITIVES);
    } else {
      eventSteps++;
      mixtureEventLoss -= logMixture;
      for (let policy = 0; policy < POLICY_COUNT; policy++) policyEventLosses[policy] += losses[policy];
      computePrimitives += POLICY_COUNT * (POLICY_COUNT + TEMPORAL_PREDICT_PRIMITIVES);
    }
    weights = logTerms.map(value => Math.exp(value - logMixture));
  }

  for (let eventIndex = 0; eventIndex < future.length; eventIndex++) {
    const event = future[eventIndex];
    const previousBin = cutoff + eventIndex - 1 >= 0 ? events[cutoff + eventIndex - 1].bin : null;
    let elapsed = 0;
    if (event.dt > 0) {
      const ticks = Math.min(MAX_TICKS, Math.floor(event.dt / TICK_DAYS + 1e-12));
      for (let tick = 0; tick < ticks; tick++) {
        for (const policy of policies) computePrimitives += applyMaintenance(policy, cutoff, tickCount);
        tickCount++;
        const logLikelihoods = policies.map(policy =>
          logSurvival(policy.model, elapsed + TICK_DAYS) - logSurvival(policy.model, elapsed));
        accumulate(logLikelihoods, "silence");
        elapsed += TICK_DAYS;
      }
      const residual = event.dt - elapsed;
      if (residual > 1e-12) {
        const logLikelihoods = policies.map(policy =>
          logSurvival(policy.model, event.dt) - logSurvival(policy.model, elapsed));
        accumulate(logLikelihoods, "silence");
        residualSteps++;
        elapsed = event.dt;
      }
    }

    noneDirectSilenceLoss -= logSurvival(policies[0].model, event.dt);
    noneSilenceMaxError = Math.max(noneSilenceMaxError, Math.abs(noneSilenceLoss - noneDirectSilenceLoss));
    const logLikelihoods = policies.map(policy => {
      pendingMaxError = Math.max(pendingMaxError, pendingIdentityError(policy.model, event, previousBin, elapsed));
      return logEventJoint(policy.model, event, previousBin) - logSurvival(policy.model, elapsed);
    });
    accumulate(logLikelihoods, "event");
    for (const policy of policies) {
      policy.model.observe(event.bin, event.dt);
      policy.externalCount++;
    }
    factual.observe(event.bin, event.dt);
  }

  const rebuilt = buildModel(cutoff + future.length);
  const factualMatches = modelSignature(factual) === modelSignature(rebuilt);
  const externalCountsMatch = policies.every(policy => policy.externalCount === future.length);
  const bestPathLosses = bestSwitchPathLosses(stepLosses);
  const penalties = Object.fromEntries(SWITCH_GRID.map(switches => {
    const penalty = Math.log(POLICY_COUNT) + (stepLosses.length - 1 - switches) * Math.log(1 / (1 - RHO))
      + switches * Math.log(POLICY_COUNT / RHO);
    return [switches, penalty];
  }));
  const boundSlacks = Object.fromEntries(SWITCH_GRID.map(switches =>
    [switches, bestPathLosses[switches] + penalties[switches] - mixtureLoss]));
  const policyLosses = POLICY_NAMES.map((_, policy) => policySilenceLosses[policy] + policyEventLosses[policy]);
  const noneLoss = policyLosses[0];
  const computeCost = computePrimitives * COMPUTE_PRICE_NATS;
  const checks = {
    A1_finitePositive: finitePositive,
    A2_pathBounds: Object.values(boundSlacks).every(value => value >= -1e-8),
    A3_noneSilenceIdentity: noneSilenceMaxError < 1e-8,
    A4_pendingIdentity: pendingMaxError < 1e-8,
    A5_factualAndExternalCounts: factualMatches && externalCountsMatch,
  };
  return {
    cutoff, horizon: future.length, steps: stepLosses.length, silenceSteps, eventSteps, tickCount, residualSteps,
    policyNames: POLICY_NAMES, weights, minimumPriorMass, mixtureLoss, mixtureSilenceLoss, mixtureEventLoss,
    policySilenceLosses, policyEventLosses, policyLosses, noneLoss,
    bestFixedPolicyLoss: Math.min(...policyLosses), bestPathLosses, penalties, boundSlacks,
    eventImprovement: (policyEventLosses[0] - mixtureEventLoss) / future.length,
    silenceImprovement: noneSilenceLoss - mixtureSilenceLoss,
    totalImprovement: noneLoss - mixtureLoss,
    computePrimitives, computeCost, netImprovement: noneLoss - mixtureLoss - computeCost,
    actions: Object.fromEntries(policies.map(policy => [policy.name, policy.actionCount])),
    externalCounts: policies.map(policy => policy.externalCount),
    noneSilenceMaxError, pendingMaxError, factualMatches, externalCountsMatch, checks,
    status: Object.values(checks).every(Boolean) ? "PASS" : "FAIL",
  };
}

const results = WINDOWS.map(runWindow);
const mathPass = results.every(result => result.status === "PASS");
const positiveDiagnostic = results.every(result =>
  result.eventImprovement > 0 && result.totalImprovement > 0 && result.netImprovement > 0);
console.log(JSON.stringify({
  repo: repo.split(/[\\/]/).filter(Boolean).pop(),
  node: process.version,
  status: mathPass ? "PASS" : "FAIL",
  capability: positiveDiagnostic ? "POSITIVE_DIAGNOSTIC" : "NEGATIVE_DIAGNOSTIC",
  continualLearningClosed: false,
  results,
}, null, 2));
if (!mathPass) process.exitCode = 1;
