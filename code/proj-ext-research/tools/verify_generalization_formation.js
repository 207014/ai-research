"use strict";

const assert = require("node:assert/strict");

function log2(value) {
  assert(value > 0 && Number.isFinite(value));
  return Math.log2(value);
}

function mdlDecomposition() {
  const compatible = {
    sharedProgram: 6,
    adapters: [1, 1],
    likelihoods: [5, 5],
    independentPrograms: [6, 6],
    independentLikelihoods: [5, 5],
  };
  const incompatible = {
    sharedProgram: 6,
    adapters: [8, 8],
    likelihoods: [5, 5],
    independentPrograms: [6, 6],
    independentLikelihoods: [5, 5],
  };
  const score = (item) =>
    item.sharedProgram +
    item.adapters.reduce((sum, value) => sum + value, 0) +
    item.likelihoods.reduce((sum, value) => sum + value, 0);
  const independentScore = (item) =>
    item.independentPrograms.reduce((sum, value) => sum + value, 0) +
    item.independentLikelihoods.reduce((sum, value) => sum + value, 0);
  const compatibleShared = score(compatible);
  const compatibleIndependent = independentScore(compatible);
  const incompatibleShared = score(incompatible);
  const incompatibleIndependent = independentScore(incompatible);
  assert(compatibleShared < compatibleIndependent);
  assert(incompatibleShared > incompatibleIndependent);
  return {
    compatibleShared,
    compatibleIndependent,
    incompatibleShared,
    incompatibleIndependent,
  };
}

function crossedTaskIdentification() {
  const sharedMappingBits = 2;
  const swapAdapterBits = 1;
  const independentMappingBits = 4;
  const shared = sharedMappingBits + swapAdapterBits;
  assert(shared < independentMappingBits);
  return { shared, independent: independentMappingBits };
}

function bayesMixtureBound() {
  const priors = [0.2, 0.3, 0.5];
  const likelihoods = [0.01, 0.25, 0.9];
  const mixture = priors.reduce(
    (sum, prior, index) => sum + prior * likelihoods[index],
    0,
  );
  let maxViolation = -Infinity;
  for (let index = 0; index < priors.length; index += 1) {
    const bound =
      -log2(likelihoods[index]) + -log2(priors[index]);
    const mixtureCode = -log2(mixture);
    maxViolation = Math.max(maxViolation, mixtureCode - bound);
    assert(mixtureCode <= bound + 1e-12);
  }
  return { mixture, maxViolation };
}

function finiteCandidateCumulativeBound() {
  const sequence = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0];
  const probabilities = [0.2, 0.5, 0.8];
  const priors = probabilities.map(() => 1 / probabilities.length);
  let mixtureProbability = 1;
  const modelProbabilities = probabilities.map(() => 1);
  for (const observation of sequence) {
    const stepMixture = priors.reduce(
      (sum, prior, modelIndex) =>
        sum +
        prior *
          (observation
            ? probabilities[modelIndex]
            : 1 - probabilities[modelIndex]),
      0,
    );
    mixtureProbability *= stepMixture;
    for (let index = 0; index < probabilities.length; index += 1) {
      const probability = observation
        ? probabilities[index]
        : 1 - probabilities[index];
      modelProbabilities[index] *= probability;
    }
  }
  const mixtureCode = -log2(mixtureProbability);
  let maxViolation = -Infinity;
  for (let index = 0; index < probabilities.length; index += 1) {
    const bound = -log2(modelProbabilities[index]) + log2(probabilities.length);
    maxViolation = Math.max(maxViolation, mixtureCode - bound);
    assert(mixtureCode <= bound + 1e-12);
  }
  return { mixtureCode, maxViolation };
}

function causalObservationalEquivalence() {
  const states = [0, 1];
  const observationalM1 = states.map((u) => ({ u, a: u, y: u }));
  const observationalM2 = states.map((u) => ({ u, a: u, y: u }));
  assert.deepEqual(observationalM1, observationalM2);
  const interventionM1 = states.map((u) => ({ u, doA: 1, y: 1 }));
  const interventionM2 = states.map((u) => ({ u, doA: 1, y: u }));
  assert.notDeepEqual(interventionM1, interventionM2);
  return {
    observationallyEquivalent: true,
    interventionM1,
    interventionM2,
  };
}

function compositionClosure() {
  const modulus = 5;
  const transformations = [
    (value) => (value + 1) % modulus,
    (value) => (value * 2) % modulus,
  ];
  const compile = (value, first, second) =>
    transformations[second](transformations[first](value));
  for (let value = 0; value < modulus; value += 1) {
    for (let first = 0; first < transformations.length; first += 1) {
      for (let second = 0; second < transformations.length; second += 1) {
        const direct =
          second === 0
            ? (transformations[first](value) + 1) % modulus
            : (transformations[first](value) * 2) % modulus;
        assert.equal(compile(value, first, second), direct);
      }
    }
  }
  const unknown = (value) => (value + 3) % modulus;
  let residualCount = 0;
  for (let value = 0; value < modulus; value += 1) {
    if (compile(value, 0, 0) !== unknown(value)) residualCount += 1;
  }
  assert(residualCount > 0);
  return { closedCombinations: modulus * transformations.length ** 2, residualCount };
}

const results = {
  mdlDecomposition: mdlDecomposition(),
  crossedTaskIdentification: crossedTaskIdentification(),
  bayesMixtureBound: bayesMixtureBound(),
  finiteCandidateCumulativeBound: finiteCandidateCumulativeBound(),
  causalObservationalEquivalence: causalObservationalEquivalence(),
  compositionClosure: compositionClosure(),
};

assert(results.bayesMixtureBound.maxViolation <= 1e-12);
assert(results.finiteCandidateCumulativeBound.maxViolation <= 1e-12);
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
