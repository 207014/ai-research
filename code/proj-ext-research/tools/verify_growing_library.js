"use strict";

const assert = require("node:assert/strict");

const sequence = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1];

function likelihood(probability, observation) {
  return observation ? probability : 1 - probability;
}

function codeLength(probability) {
  assert(probability > 0 && Number.isFinite(probability));
  return -Math.log2(probability);
}

function countablePriorBound() {
  const candidates = [
    { name: "short-wrong", probability: 0.2, programBits: 3 },
    { name: "medium-wrong", probability: 0.5, programBits: 2 },
    { name: "true", probability: 0.7, programBits: 5 },
    { name: "long-wrong", probability: 0.9, programBits: 4 },
  ];
  let mixtureProbability = 0;
  let trueProbability = 1;
  for (const candidate of candidates) {
    let candidateProbability = 2 ** -candidate.programBits;
    for (const observation of sequence) {
      candidateProbability *= likelihood(candidate.probability, observation);
    }
    mixtureProbability += candidateProbability;
    if (candidate.name === "true") trueProbability = candidateProbability;
  }
  const mixtureCode = codeLength(mixtureProbability);
  const trueCode = codeLength(trueProbability);
  const bound = trueCode + 5;
  assert(mixtureCode <= bound + 1e-12);
  return { mixtureCode, trueCode, bound, slack: bound - mixtureCode };
}

function reserveMassTracking() {
  let library = [{ name: "initial", probability: 0.5, weight: 1 }];
  let discoveredAt = null;
  let suffixMixtureCode = 0;
  let suffixTrueCode = 0;
  let suffixPrice = 0;
  for (let step = 0; step < sequence.length; step += 1) {
    if (step === 1 || step === 4) {
      const reserve = step === 1 ? 0.3 : 0.2;
      for (const candidate of library) candidate.weight *= 1 - reserve;
      if (step === 1) {
        library.push(
          { name: "wrong-a", probability: 0.2, weight: reserve / 2 },
          { name: "true", probability: 0.7, weight: reserve / 2 },
        );
        discoveredAt = step + 1;
      } else {
        library.push({ name: "wrong-b", probability: 0.9, weight: reserve });
      }
    }
    const trueCandidate = library.find((candidate) => candidate.name === "true");
    if (trueCandidate && discoveredAt !== null) {
      suffixPrice += codeLength(trueCandidate.weight);
    }
    const predictive = library.reduce(
      (sum, candidate) =>
        sum + candidate.weight * likelihood(candidate.probability, sequence[step]),
      0,
    );
    if (discoveredAt !== null) {
      suffixMixtureCode += codeLength(predictive);
      suffixTrueCode += codeLength(likelihood(0.7, sequence[step]));
    }
    for (const candidate of library) {
      candidate.weight *= likelihood(candidate.probability, sequence[step]);
    }
    const total = library.reduce((sum, candidate) => sum + candidate.weight, 0);
    for (const candidate of library) candidate.weight /= total;
  }
  const bound = suffixTrueCode + suffixPrice;
  assert(discoveredAt === 2);
  assert(suffixMixtureCode <= bound + 1e-12);
  return {
    discoveredAt,
    suffixMixtureCode,
    suffixTrueCode,
    suffixPrice,
    bound,
    slack: bound - suffixMixtureCode,
  };
}

function validationConfidence() {
  const candidates = 16;
  const samples = 100;
  const boundedRange = 1;
  const eta = 0.05;
  const epsilon = Math.sqrt(
    (boundedRange ** 2 / (2 * samples)) * Math.log((2 * candidates) / eta),
  );
  const estimates = [
    { name: "real-gain", empiricalGain: 0.25, cost: 0.05 },
    { name: "noise", empiricalGain: 0.1, cost: 0.15 },
  ];
  const decisions = estimates.map((candidate) => {
    const lowerBound = candidate.empiricalGain - epsilon;
    return { ...candidate, lowerBound, accept: lowerBound > candidate.cost };
  });
  assert(decisions[0].accept);
  assert(!decisions[1].accept);
  return { epsilon, decisions };
}

function pruningPrice() {
  const weights = [0.7, 0.2, 0.08, 0.02];
  const threshold = 0.1;
  const removed = weights.filter((weight) => weight <= threshold);
  const retained = weights.filter((weight) => weight > threshold);
  const removedMass = removed.reduce((sum, value) => sum + value, 0);
  const retainedMass = retained.reduce((sum, value) => sum + value, 0);
  const price = codeLength(retainedMass);
  assert(Math.abs(removedMass - 0.1) <= 1e-12);
  assert(Math.abs(retainedMass - 0.9) <= 1e-12);
  return { removedMass, retainedMass, price };
}

function complexity() {
  const neighbors = 16;
  const active = 64;
  const evaluationCost = 10;
  const updateCost = 2;
  const dedupCost = 1;
  const pruneCost = 3;
  const eventCost = 1;
  const surprise = neighbors * evaluationCost + active * updateCost + dedupCost + pruneCost;
  const ordinary = active * eventCost;
  assert.equal(surprise, 292);
  assert.equal(ordinary, 64);
  return { surprise, ordinary };
}

const results = {
  countablePriorBound: countablePriorBound(),
  reserveMassTracking: reserveMassTracking(),
  validationConfidence: validationConfidence(),
  pruningPrice: pruningPrice(),
  complexity: complexity(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
