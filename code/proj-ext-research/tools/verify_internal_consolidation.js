"use strict";

const assert = require("node:assert/strict");

function normalize(values) {
  const total = values.reduce((sum, value) => sum + value, 0);
  return values.map((value) => value / total);
}

function kl(p, q) {
  return p.reduce((sum, value, index) =>
    sum + (value > 0 ? value * Math.log(value / Math.max(q[index], 1e-300)) : 0), 0);
}

function posterior(prior, probabilities, observations) {
  return normalize(prior.map((weight, index) => {
    const ones = observations.reduce((sum, value) => sum + value, 0);
    return weight * probabilities[index] ** ones * (1 - probabilities[index]) ** (observations.length - ones);
  }));
}

function predictive(weights, probabilities) {
  const p1 = weights.reduce((sum, weight, index) => sum + weight * probabilities[index], 0);
  return [1 - p1, p1];
}

function expectedNll(weights, probabilities, target) {
  const prediction = predictive(weights, probabilities);
  return -target.reduce((sum, value, index) => sum + value * Math.log(Math.max(prediction[index], 1e-300)), 0);
}

function posteriorCeiling() {
  const probabilities = [0.05, 0.3, 0.7, 0.95];
  const observations = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1];
  const exact = posterior([0.25, 0.25, 0.25, 0.25], probabilities, observations);
  const target = predictive(exact, probabilities);
  const approximations = [
    [0.25, 0.25, 0.25, 0.25],
    [0.4, 0.3, 0.2, 0.1],
    [0.05, 0.15, 0.6, 0.2],
  ];
  const rows = approximations.map((weights) => {
    const prediction = predictive(weights, probabilities);
    const nllGap = expectedNll(weights, probabilities, target) - expectedNll(exact, probabilities, target);
    const klGap = kl(target, prediction);
    assert(Math.abs(nllGap - klGap) <= 1e-12);
    assert(klGap >= -1e-12);
    return { weights, nllGap, klGap };
  });
  const exactGap = expectedNll(exact, probabilities, target) - expectedNll(exact, probabilities, target);
  assert.equal(exactGap, 0);
  return { rows, exactGap };
}

function consolidationMonotonic() {
  const probabilities = [0.05, 0.3, 0.7, 0.95];
  const observations = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1];
  const targetWeights = posterior([0.25, 0.25, 0.25, 0.25], probabilities, observations);
  const target = predictive(targetWeights, probabilities);
  let weights = [0.25, 0.25, 0.25, 0.25];
  let previous = expectedNll(weights, probabilities, target);
  const initial = previous;
  let maxIncrease = 0;
  for (let step = 0; step < 400; step += 1) {
    const prediction = predictive(weights, probabilities);
    const gradient = probabilities.map((probability, index) => {
      const derivative = probability - (1 - probability);
      return (target[0] / Math.max(1 - prediction[0], 1e-300)) * derivative
        - (target[1] / Math.max(prediction[1], 1e-300)) * derivative;
    });
    let stepSize = 0.2;
    let candidateWeights = weights;
    let current = previous;
    for (let attempt = 0; attempt < 30; attempt += 1) {
      const logits = weights.map((weight, index) => Math.log(weight) - stepSize * gradient[index]);
      const maximum = Math.max(...logits);
      candidateWeights = normalize(logits.map((value) => Math.exp(value - maximum)));
      current = expectedNll(candidateWeights, probabilities, target);
      if (current <= previous + 1e-12) break;
      stepSize *= 0.5;
    }
    assert(current <= previous + 1e-12);
    weights = candidateWeights;
    maxIncrease = Math.max(maxIncrease, current - previous);
    previous = current;
  }
  assert(previous < initial);
  return { initial, final: previous, maxIncrease, targetWeights };
}

function guardAlgebra() {
  const actions = 3;
  const boundedRange = 1;
  const delta = 0.05;
  const validationSamples = 40;
  const epsilon = boundedRange * Math.sqrt(Math.log(2 * actions / delta) / (2 * validationSamples));
  const trueRisks = [0.5, 0.25, 0.4];
  const empiricalRisks = [0.48, 0.36, 0.39];
  const paidCosts = [0, 0.02, 0.03];
  const rows = trueRisks.map((trueRisk, index) => {
    const empiricalSaving = validationSamples * (empiricalRisks[0] - empiricalRisks[index]);
    const oldAccept = empiricalSaving > paidCosts[index];
    const guardedAccept = empiricalSaving > 2 * validationSamples * epsilon + paidCosts[index];
    const upperBound = validationSamples * (trueRisk - trueRisks[0]);
    assert(upperBound <= empiricalSaving + 2 * validationSamples * epsilon + 1e-12 || index === 0);
    if (guardedAccept) assert(upperBound <= -paidCosts[index]);
    return { index, empiricalSaving, paidCost: paidCosts[index], oldAccept, guardedAccept, upperBound };
  });
  assert(rows[1].oldAccept);
  assert(!rows[1].guardedAccept);
  return { epsilon, validationSamples, rows };
}

function sequentialGuardAlgebra() {
  const boundedRange = 1;
  const actionCount = 4;
  const decisionCount = 3;
  const delta = 0.05;
  const validationSamples = 40;
  const conditionalVarianceTotal = 6.4;
  const driftBudget = 1;
  const structureCode = 0.5;
  const computeCost = 0.2;
  const logUnion = Math.log(2 * actionCount * decisionCount / delta);
  const radius = Math.sqrt(2 * conditionalVarianceTotal * logUnion) + (4 / 3) * boundedRange * logUnion;
  const evaluate = (empiricalGain, drift, futureLength) => {
    if (!Number.isFinite(drift)) return { status: "PENDING", accepted: false };
    const threshold = radius + drift + structureCode + computeCost;
    const accepted = empiricalGain > threshold + 1e-12;
    const riskUpper = -empiricalGain + radius + drift;
    const netRiskUpper = riskUpper + structureCode + computeCost;
    if (accepted) assert(netRiskUpper < 0);
    return { status: accepted ? "PASS" : "REJECT", accepted, threshold, riskUpper, netRiskUpper, futureLength };
  };
  const accepted = evaluate(20, driftBudget, 25);
  const rejected = evaluate(18, driftBudget, 25);
  const shortFuture = evaluate(20, driftBudget, 7);
  const missingDrift = evaluate(20, Infinity, 25);
  assert(accepted.accepted && accepted.netRiskUpper < 0);
  assert(!rejected.accepted && rejected.netRiskUpper > 0);
  assert.equal(shortFuture.riskUpper, accepted.riskUpper);
  assert.equal(missingDrift.status, "PENDING");
  const unionFailure = actionCount * decisionCount * Math.exp(-logUnion);
  assert(Math.abs(unionFailure - delta / 2) <= 1e-12);
  return {
    boundedRange,
    actionCount,
    decisionCount,
    delta,
    validationSamples,
    conditionalVarianceTotal,
    logUnion,
    radius,
    unionFailure,
    driftBudget,
    structureCode,
    computeCost,
    accepted,
    rejected,
    shortFuture,
    missingDrift,
  };
}

function regimeDriftCertificate({ estimates, sampleCount, actionCount, regimeCount, delta, futureCount,
  calibrationRegimes, futureRegimes }) {
  const applicable = futureRegimes.every((regime) => calibrationRegimes.includes(regime));
  if (!applicable) return { applicable: false, finite: false, status: "PENDING", driftBudget: Infinity };
  const boundedRange = 1;
  const eta = boundedRange * Math.sqrt(Math.log(2 * actionCount * regimeCount / delta) / (2 * sampleCount));
  const spread = Math.max(...estimates) - Math.min(...estimates);
  const perEventDrift = spread + 2 * eta;
  const driftBudget = futureCount * perEventDrift;
  return { applicable: true, status: "CERTIFIED", eta, spread, perEventDrift, driftBudget,
    universalDriftBudget: (sampleCount + futureCount) * boundedRange };
}

function regimeDriftMonteCarlo() {
  const boundedRange = 1;
  const actionCount = 2;
  const trueMeans = [0.05, 0.25, 0.45];
  const regimeCount = trueMeans.length;
  const sampleCount = 200;
  const futureCount = 100;
  const delta = 0.05;
  const validationWeights = [0.2, 0.3, 0.5];
  const trials = 2000;
  let failures = 0, budgetSum = 0, universalSum = 0;
  for (let seed = 1; seed <= trials; seed++) {
    const rngState = { value: seed >>> 0 };
    const random = () => {
      rngState.value ^= rngState.value << 13;
      rngState.value ^= rngState.value >>> 17;
      rngState.value ^= rngState.value << 5;
      return (rngState.value >>> 0) / 4294967296;
    };
    const estimates = trueMeans.map((mean) => {
      let sum = 0;
      for (let index = 0; index < sampleCount; index++) sum += random() < mean ? 1 : 0;
      return sum / sampleCount;
    });
    const certificate = regimeDriftCertificate({ estimates, sampleCount, actionCount, regimeCount, delta,
      futureCount, calibrationRegimes: [0, 1, 2], futureRegimes: [0, 1, 2] });
    const draws = [random(), random(), random()];
    const total = draws.reduce((sum, value) => sum + value, 0);
    const futureWeights = draws.map((value) => value / total);
    const validationMean = validationWeights.reduce((sum, weight, index) => sum + weight * trueMeans[index], 0);
    const futureMean = futureWeights.reduce((sum, weight, index) => sum + weight * trueMeans[index], 0);
    const actualDrift = futureCount * Math.abs(futureMean - validationMean);
    if (!(actualDrift <= certificate.driftBudget + 1e-12)) failures++;
    budgetSum += certificate.driftBudget;
    universalSum += certificate.universalDriftBudget;
  }
  const unseen = regimeDriftCertificate({ estimates: [0.1, 0.2], sampleCount, actionCount, regimeCount: 2,
    delta, futureCount, calibrationRegimes: [0, 1], futureRegimes: [0, 2] });
  assert.equal(unseen.status, "PENDING");
  assert.equal(unseen.driftBudget, Infinity);
  assert(failures / trials <= delta);
  return { trials, failures, failureRate: failures / trials, meanTightBudget: budgetSum / trials,
    meanUniversalBudget: universalSum / trials, unseen };
}

function unseenRegimeMonitorBoundary() {
  const prefixes = [[0], [1], [1, 0]];
  const knownFutureGain = 0.3;
  const unseenFutureGain = -0.2;
  const maintenanceCost = 0.1;
  assert(knownFutureGain > maintenanceCost);
  assert(unseenFutureGain < maintenanceCost);
  const monitorCount = 2 ** prefixes.length;
  let usefulMonitors = 0, safeMonitors = 0, minimumFalseCertificates = Infinity;
  for (let mask = 0; mask < monitorCount; mask++) {
    let certifiedPrefixes = 0, falseCertificates = 0;
    for (let index = 0; index < prefixes.length; index++) {
      if ((mask & (1 << index)) === 0) continue;
      certifiedPrefixes++;
      falseCertificates++;
    }
    if (certifiedPrefixes > 0) {
      usefulMonitors++;
      minimumFalseCertificates = Math.min(minimumFalseCertificates, falseCertificates);
    }
    if (falseCertificates === 0) safeMonitors++;
  }
  assert.equal(usefulMonitors, monitorCount - 1);
  assert.equal(safeMonitors, 1);
  assert.equal(minimumFalseCertificates, 1);
  const safeMonitor = { mask: 0, certifiedPrefixes: 0 };
  return { prefixes, knownFutureGain, unseenFutureGain, maintenanceCost, monitorCount,
    usefulMonitors, safeMonitors, minimumFalseCertificates, safeMonitor };
}

function fixedShareMaintenanceTracking() {
  const policyCount = 3;
  const horizon = 6;
  const rho = 0.1;
  const maxSwitches = 2;
  const probabilities = [
    [0.8, 0.6, 0.4],
    [0.7, 0.8, 0.5],
    [0.4, 0.7, 0.9],
    [0.3, 0.5, 0.8],
    [0.6, 0.4, 0.7],
    [0.9, 0.6, 0.3],
  ];
  const computeCosts = [
    [0, 0.1, 0.2],
    [0, 0.1, 0.2],
    [0, 0.1, 0.2],
    [0, 0.1, 0.2],
    [0, 0.1, 0.2],
    [0, 0.1, 0.2],
  ];
  let predictiveWeights = new Array(policyCount).fill(1 / policyCount);
  let costAwareWeights = new Array(policyCount).fill(1 / policyCount);
  let predictiveLoss = 0, costAwareLoss = 0, allPolicyComputeCost = 0;
  for (let time = 0; time < horizon; time++) {
    const predictivePrior = predictiveWeights.map((weight) => (1 - rho) * weight + rho / policyCount);
    const predictiveJoint = predictivePrior.map((weight, policy) => weight * probabilities[time][policy]);
    const predictiveNormalizer = predictiveJoint.reduce((sum, value) => sum + value, 0);
    predictiveLoss -= Math.log(predictiveNormalizer);
    predictiveWeights = predictiveJoint.map((value) => value / predictiveNormalizer);

    const costAwarePrior = costAwareWeights.map((weight) => (1 - rho) * weight + rho / policyCount);
    const costAwareJoint = costAwarePrior.map((weight, policy) =>
      weight * probabilities[time][policy] * Math.exp(-computeCosts[time][policy]));
    const costAwareNormalizer = costAwareJoint.reduce((sum, value) => sum + value, 0);
    costAwareLoss -= Math.log(costAwareNormalizer);
    costAwareWeights = costAwareJoint.map((value) => value / costAwareNormalizer);
    allPolicyComputeCost += computeCosts[time].reduce((sum, value) => sum + value, 0);
  }
  let bestPredictiveLoss = Infinity, bestCostAwareLoss = Infinity, bestPath = null, comparatorCount = 0;
  const pathCount = policyCount ** horizon;
  for (let code = 0; code < pathCount; code++) {
    let value = code;
    const path = [];
    for (let time = 0; time < horizon; time++) {
      path.push(value % policyCount);
      value = Math.floor(value / policyCount);
    }
    let switches = 0;
    for (let time = 1; time < horizon; time++) if (path[time] !== path[time - 1]) switches++;
    if (switches > maxSwitches) continue;
    comparatorCount++;
    const pathPredictiveLoss = path.reduce((sum, policy, time) => sum - Math.log(probabilities[time][policy]), 0);
    const pathComputeCost = path.reduce((sum, policy, time) => sum + computeCosts[time][policy], 0);
    const pathCostAwareLoss = pathPredictiveLoss + pathComputeCost;
    if (pathCostAwareLoss < bestCostAwareLoss) {
      bestCostAwareLoss = pathCostAwareLoss;
      bestPath = path;
    }
    bestPredictiveLoss = Math.min(bestPredictiveLoss, pathPredictiveLoss);
  }
  const penalty = Math.log(policyCount) + (horizon - 1 - maxSwitches) * Math.log(1 / (1 - rho))
    + maxSwitches * Math.log(policyCount / rho);
  assert(comparatorCount > 0);
  assert(predictiveLoss <= bestPredictiveLoss + penalty + 1e-12);
  assert(costAwareLoss <= bestCostAwareLoss + penalty + 1e-12);
  return { policyCount, horizon, rho, maxSwitches, pathCount, comparatorCount, predictiveLoss,
    bestPredictiveLoss, costAwareLoss, bestCostAwareLoss, allPolicyComputeCost, bestPath, penalty,
    predictiveSlack: bestPredictiveLoss + penalty - predictiveLoss,
    costAwareSlack: bestCostAwareLoss + penalty - costAwareLoss };
}

const results = {
  posteriorCeiling: posteriorCeiling(),
  consolidationMonotonic: consolidationMonotonic(),
  guardAlgebra: guardAlgebra(),
  sequentialGuardAlgebra: sequentialGuardAlgebra(),
  regimeDriftMonteCarlo: regimeDriftMonteCarlo(),
  unseenRegimeMonitorBoundary: unseenRegimeMonitorBoundary(),
  fixedShareMaintenanceTracking: fixedShareMaintenanceTracking(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
