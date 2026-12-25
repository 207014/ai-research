"use strict";

const assert = require("node:assert/strict");

const Y = 4;
const K = 3;
const D = 3;
const R = 20;
const NOISE = 0.05;
const CONTEXT_NOISE = 0.35;
const SEEDS = [11, 23, 37, 51, 73];
const PERMUTATIONS = [
  [0, 1, 2, 3],
  [1, 0, 2, 3],
  [1, 2, 3, 0],
];
const CENTERS = [[-1, 0, 0], [1, 1, 0], [0, 1, 1]];
const ANCHOR_PAIRS = [[0, 1], [1, 0], [1, 2], [2, 2]];
const TEST_PAIRS = [[0, 0], [0, 2], [1, 1], [2, 0], [2, 1]];
const NONCOMMUTING_TEST_PAIRS = [[2, 1]];
const COMMUTING_PAIRS = [[0, 0], [1, 1], [2, 2]];
const LAWS = ["leftAfterRight", "rightAfterLeft"];
const TRUE_LAW = 0;
const DIRECT_FEATURE_DIM = 2 * D + Y;
const DIRECT_PARAMETER_COUNT = (Y - 1) * DIRECT_FEATURE_DIM;

function xorshift(seed) {
  let state = seed >>> 0;
  return () => {
    state ^= state << 13;
    state >>>= 0;
    state ^= state >> 17;
    state >>>= 0;
    state ^= state << 5;
    state >>>= 0;
    return state / 4294967296;
  };
}

function normal(rng) {
  const u = Math.max(rng(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

function dot(a, b) {
  let sum = 0;
  for (let index = 0; index < a.length; index += 1) sum += a[index] * b[index];
  return sum;
}

function softmax(values) {
  const maximum = Math.max(...values);
  const weights = values.map((value) => Math.exp(value - maximum));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights.map((value) => value / total);
}

function logsumexp(values) {
  const maximum = Math.max(...values);
  return maximum + Math.log(values.reduce((sum, value) => sum + Math.exp(value - maximum), 0));
}

function argmax(values) {
  let best = 0;
  for (let index = 1; index < values.length; index += 1) if (values[index] > values[best]) best = index;
  return best;
}

function sampleCategorical(rng, probabilities) {
  const draw = rng();
  let cumulative = 0;
  for (let index = 0; index < probabilities.length; index += 1) {
    cumulative += probabilities[index];
    if (draw <= cumulative) return index;
  }
  return probabilities.length - 1;
}

function solveLinearSystem(matrix, vector) {
  const size = vector.length;
  const work = matrix.map((row, index) => row.concat(vector[index]));
  for (let column = 0; column < size; column += 1) {
    let best = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(work[row][column]) > Math.abs(work[best][column])) best = row;
    }
    assert.ok(Math.abs(work[best][column]) > 1e-14, "singular linear system");
    [work[column], work[best]] = [work[best], work[column]];
    const divisor = work[column][column];
    for (let entry = column; entry <= size; entry += 1) work[column][entry] /= divisor;
    for (let row = column + 1; row < size; row += 1) {
      const factor = work[row][column];
      for (let entry = column; entry <= size; entry += 1) work[row][entry] -= factor * work[column][entry];
    }
  }
  const solution = new Array(size).fill(0);
  for (let row = size - 1; row >= 0; row -= 1) {
    let value = work[row][size];
    for (let column = row + 1; column < size; column += 1) value -= work[row][column] * solution[column];
    solution[row] = value;
  }
  return solution;
}

function rank(matrix, tolerance = 1e-10) {
  const work = matrix.map((row) => row.slice());
  const rows = work.length;
  const columns = work[0].length;
  let pivot = 0;
  for (let column = 0; column < columns && pivot < rows; column += 1) {
    let best = pivot;
    for (let row = pivot + 1; row < rows; row += 1) {
      if (Math.abs(work[row][column]) > Math.abs(work[best][column])) best = row;
    }
    if (Math.abs(work[best][column]) <= tolerance) continue;
    [work[pivot], work[best]] = [work[best], work[pivot]];
    const divisor = work[pivot][column];
    for (let entry = column; entry < columns; entry += 1) work[pivot][entry] /= divisor;
    for (let row = pivot + 1; row < rows; row += 1) {
      const factor = work[row][column];
      for (let entry = column; entry < columns; entry += 1) work[row][entry] -= factor * work[pivot][entry];
    }
    pivot += 1;
  }
  return pivot;
}

function newtonOptimize(initial, objective, maxIterations = 200) {
  let params = initial.slice();
  for (let iteration = 0; iteration < maxIterations; iteration += 1) {
    const current = objective(params);
    if (Math.max(...current.grad.map(Math.abs)) < 1e-9) break;
    const size = params.length;
    const damped = current.hessian.map((row, rowIndex) =>
      row.map((value, columnIndex) => value + (rowIndex === columnIndex ? 1e-8 : 0)));
    let direction;
    try {
      direction = solveLinearSystem(damped, current.grad.map((value) => -value));
    } catch {
      direction = current.grad.map((value) => -value);
    }
    let slope = dot(current.grad, direction);
    if (!(slope < 0)) {
      direction = current.grad.map((value) => -value);
      slope = -dot(current.grad, current.grad);
    }
    let step = 1;
    let accepted = false;
    for (let attempt = 0; attempt < 50; attempt += 1) {
      const candidate = params.map((value, index) =>
        Math.max(-32, Math.min(32, value + step * direction[index])));
      if (objective(candidate).loss <= current.loss + 1e-4 * step * slope) {
        params = candidate;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;
  }
  return { params, loss: objective(params).loss };
}

function noisyDistribution(truth) {
  return Array.from({ length: Y }, (_, outcome) =>
    outcome === truth ? 1 - NOISE : NOISE / (Y - 1));
}

function programLogProbability(permutation, base, outcome) {
  return Math.log(permutation[base] === outcome ? 1 - NOISE : NOISE / (Y - 1));
}

function compose(left, right, lawIndex) {
  return Array.from({ length: Y }, (_, base) =>
    lawIndex === 0 ? left[right[base]] : right[left[base]]);
}

function makeContext(rng, primitive) {
  return CENTERS[primitive].map((value) => value + CONTEXT_NOISE * normal(rng));
}

function makeOutcomes(rng, permutation, base) {
  return Array.from({ length: R }, () => sampleCategorical(rng, noisyDistribution(permutation[base])));
}

function makePrimitiveQuery(rng, primitive) {
  const base = Math.floor(rng() * Y);
  return {
    kind: "primitive",
    context: makeContext(rng, primitive),
    base,
    primitive,
    outcomes: makeOutcomes(rng, PERMUTATIONS[primitive], base),
  };
}

function makeComposedQuery(rng, left, right) {
  const base = Math.floor(rng() * Y);
  const permutation = compose(PERMUTATIONS[left], PERMUTATIONS[right], TRUE_LAW);
  return {
    kind: "composed",
    leftContext: makeContext(rng, left),
    rightContext: makeContext(rng, right),
    base,
    pair: [left, right],
    law: TRUE_LAW,
    outcomes: makeOutcomes(rng, permutation, base),
  };
}

function generateData(seed) {
  const trainRng = xorshift(seed);
  const testRng = xorshift((seed ^ 0x9e3779b9) >>> 0);
  const controlRng = xorshift((seed ^ 0x85ebca6b) >>> 0);
  const primitiveTrain = Array.from({ length: 180 }, (_, index) => makePrimitiveQuery(trainRng, index % K));
  const anchors = ANCHOR_PAIRS.flatMap(([left, right]) =>
    Array.from({ length: 30 }, () => makeComposedQuery(trainRng, left, right)));
  const primitiveTest = Array.from({ length: 120 }, (_, index) => makePrimitiveQuery(testRng, index % K));
  const composedTest = TEST_PAIRS.flatMap(([left, right]) =>
    Array.from({ length: 40 }, () => makeComposedQuery(testRng, left, right)));
  const commutingAnchors = COMMUTING_PAIRS.flatMap(([left, right]) =>
    Array.from({ length: 30 }, () => makeComposedQuery(controlRng, left, right)));
  return { primitiveTrain, anchors, primitiveTest, composedTest, commutingAnchors };
}

function gateLogits(params, context) {
  const logits = Array.from({ length: K }, () => 0);
  for (let primitive = 0; primitive < K - 1; primitive += 1) {
    logits[primitive] = dot(params.slice(primitive * D, (primitive + 1) * D), context);
  }
  return logits;
}

function gateProbability(params, context) {
  return softmax(gateLogits(params, context));
}

function primitiveLogWeights(params, query) {
  const prior = gateProbability(params, query.context);
  return prior.map((probability, primitive) =>
    Math.log(Math.max(probability, 1e-300))
      + query.outcomes.reduce((sum, outcome) =>
        sum + programLogProbability(PERMUTATIONS[primitive], query.base, outcome), 0));
}

function primitiveE(params, queries) {
  const responsibilities = [];
  let nll = 0;
  for (const query of queries) {
    const weights = primitiveLogWeights(params, query);
    const normalizer = logsumexp(weights);
    nll -= normalizer;
    responsibilities.push(weights.map((value) => Math.exp(value - normalizer)));
  }
  return { responsibilities, nll };
}

function gateObjective(params, queries, responsibilities) {
  const parameterCount = (K - 1) * D;
  const grad = new Array(parameterCount).fill(0);
  const hessian = Array.from({ length: parameterCount }, () => new Array(parameterCount).fill(0));
  let loss = 0;
  for (let queryIndex = 0; queryIndex < queries.length; queryIndex += 1) {
    const context = queries[queryIndex].context;
    const probabilities = gateProbability(params, context);
    const target = responsibilities[queryIndex];
    for (let primitive = 0; primitive < K; primitive += 1) {
      loss -= target[primitive] * Math.log(Math.max(probabilities[primitive], 1e-300));
    }
    for (let a = 0; a < K - 1; a += 1) {
      for (let d = 0; d < D; d += 1) {
        grad[a * D + d] += (probabilities[a] - target[a]) * context[d];
        for (let b = 0; b < K - 1; b += 1) {
          const factor = (a === b ? probabilities[a] : 0) - probabilities[a] * probabilities[b];
          for (let e = 0; e < D; e += 1) {
            hessian[a * D + d][b * D + e] += factor * context[d] * context[e];
          }
        }
      }
    }
  }
  return { loss, grad, hessian };
}

function squaredDistance(a, b) {
  return a.reduce((sum, value, index) => sum + (value - b[index]) ** 2, 0);
}

function prototypeInitialization(queries, mode) {
  if (mode === "zero") return new Array((K - 1) * D).fill(0);
  let prototypes;
  if (mode === "farthest") {
    const first = queries[0].context;
    let second = queries[1].context;
    let farthest = -1;
    for (const query of queries) {
      const distance = squaredDistance(query.context, first);
      if (distance > farthest) {
        farthest = distance;
        second = query.context;
      }
    }
    let third = queries[0].context;
    let best = -1;
    for (const query of queries) {
      const distance = Math.min(squaredDistance(query.context, first), squaredDistance(query.context, second));
      if (distance > best) {
        best = distance;
        third = query.context;
      }
    }
    prototypes = [first, second, third];
  } else {
    const sorted = queries.slice().sort((a, b) => a.context[0] - b.context[0]);
    prototypes = Array.from({ length: K }, (_, primitive) => {
      const rows = sorted.slice(Math.floor(primitive * sorted.length / K), Math.floor((primitive + 1) * sorted.length / K));
      return Array.from({ length: D }, (_, dimension) =>
        rows.reduce((sum, row) => sum + row.context[dimension], 0) / rows.length);
    });
  }
  const params = new Array((K - 1) * D).fill(0);
  for (let primitive = 0; primitive < K - 1; primitive += 1) {
    for (let dimension = 0; dimension < D; dimension += 1) {
      params[primitive * D + dimension] = 2 * prototypes[primitive][dimension];
    }
  }
  return params;
}

function fitPrimitiveEm(initial, queries, name) {
  let params = initial.slice();
  let previous = primitiveE(params, queries).nll;
  let iterations = 0;
  for (let iteration = 0; iteration < 100; iteration += 1) {
    const e = primitiveE(params, queries);
    const fitted = newtonOptimize(params, (candidate) => gateObjective(candidate, queries, e.responsibilities));
    const next = primitiveE(fitted.params, queries);
    assert.ok(next.nll <= previous + 1e-8, "EM likelihood decreased");
    iterations = iteration + 1;
    const change = Math.abs(previous - next.nll);
    params = fitted.params;
    previous = next.nll;
    if (change < 1e-9) break;
  }
  const e = primitiveE(params, queries);
  const mass = e.responsibilities.reduce((sum, row) =>
    sum.map((value, primitive) => value + row[primitive] / queries.length), new Array(K).fill(0));
  const collapse = Math.min(...mass) < 0.01;
  return { name, params, trainNll: e.nll, iterations, collapse, componentMass: mass };
}

function pairPrior(params, query) {
  const left = gateProbability(params, query.leftContext);
  const right = gateProbability(params, query.rightContext);
  return left.map((leftProbability) => right.map((rightProbability) => leftProbability * rightProbability));
}

function lawLogLikelihood(params, queries, lawIndex, candidatePairs) {
  let total = 0;
  for (const query of queries) {
    const prior = pairPrior(params, query);
    const logWeights = [];
    for (const [left, right] of candidatePairs) {
      const permutation = compose(PERMUTATIONS[left], PERMUTATIONS[right], lawIndex);
      let value = Math.log(Math.max(prior[left][right], 1e-300));
      for (const outcome of query.outcomes) value += programLogProbability(permutation, query.base, outcome);
      logWeights.push(value);
    }
    total += logsumexp(logWeights);
  }
  return total;
}

function allPairs() {
  return Array.from({ length: K }, (_, left) =>
    Array.from({ length: K }, (_, right) => [left, right])).flat();
}

function selectLaw(params, queries, candidatePairs = allPairs()) {
  const logLikelihoods = LAWS.map((_, lawIndex) => lawLogLikelihood(params, queries, lawIndex, candidatePairs));
  const difference = logLikelihoods[0] - logLikelihoods[1];
  const selected = Math.abs(difference) <= 1e-9 ? "AMBIGUOUS" : LAWS[difference > 0 ? 0 : 1];
  return { selected, logLikelihoods, difference };
}

function sequentialPair(params, query, lawIndex) {
  const posterior = pairPrior(params, query).flat();
  let nll = 0;
  let correct = 0;
  let count = 0;
  for (const outcome of query.outcomes) {
    const prediction = new Array(Y).fill(0);
    for (let left = 0; left < K; left += 1) {
      for (let right = 0; right < K; right += 1) {
        const index = left * K + right;
        const permutation = compose(PERMUTATIONS[left], PERMUTATIONS[right], lawIndex);
        const distribution = noisyDistribution(permutation[query.base]);
        for (let label = 0; label < Y; label += 1) prediction[label] += posterior[index] * distribution[label];
      }
    }
    nll -= Math.log(Math.max(prediction[outcome], 1e-300));
    if (argmax(prediction) === outcome) correct += 1;
    count += 1;
    for (let left = 0; left < K; left += 1) {
      for (let right = 0; right < K; right += 1) {
        const index = left * K + right;
        const permutation = compose(PERMUTATIONS[left], PERMUTATIONS[right], lawIndex);
        posterior[index] *= Math.exp(programLogProbability(permutation, query.base, outcome));
      }
    }
    const total = posterior.reduce((sum, value) => sum + value, 0);
    for (let index = 0; index < posterior.length; index += 1) posterior[index] /= total;
  }
  return { nll, correct, count };
}

function contextOnlyPrediction(params, query, lawIndex) {
  const prior = pairPrior(params, query);
  const prediction = new Array(Y).fill(0);
  for (let left = 0; left < K; left += 1) {
    for (let right = 0; right < K; right += 1) {
      const permutation = compose(PERMUTATIONS[left], PERMUTATIONS[right], lawIndex);
      const distribution = noisyDistribution(permutation[query.base]);
      for (let label = 0; label < Y; label += 1) prediction[label] += prior[left][right] * distribution[label];
    }
  }
  return prediction;
}

function directFeature(query) {
  const left = query.kind === "primitive" ? query.context : query.leftContext;
  const right = query.kind === "primitive" ? new Array(D).fill(0) : query.rightContext;
  const base = Array.from({ length: Y }, (_, label) => label === query.base ? 1 : 0);
  return left.concat(right, base);
}

function directProbability(params, query) {
  const feature = directFeature(query);
  const logits = Array.from({ length: Y }, () => 0);
  for (let label = 0; label < Y - 1; label += 1) {
    logits[label] = dot(params.slice(label * DIRECT_FEATURE_DIM, (label + 1) * DIRECT_FEATURE_DIM), feature);
  }
  return softmax(logits);
}

function directObjective(params, queries) {
  const parameterCount = DIRECT_PARAMETER_COUNT;
  const grad = new Array(parameterCount).fill(0);
  const hessian = Array.from({ length: parameterCount }, () => new Array(parameterCount).fill(0));
  let loss = 0;
  for (const query of queries) {
    const feature = directFeature(query);
    const counts = new Array(Y).fill(0);
    for (const outcome of query.outcomes) counts[outcome] += 1;
    const probabilities = directProbability(params, query);
    for (let outcome = 0; outcome < Y; outcome += 1) loss -= counts[outcome] * Math.log(Math.max(probabilities[outcome], 1e-300));
    for (let a = 0; a < Y - 1; a += 1) {
      for (let d = 0; d < DIRECT_FEATURE_DIM; d += 1) {
        grad[a * DIRECT_FEATURE_DIM + d] += (Y * probabilities[a] - counts[a]) * feature[d];
        for (let b = 0; b < Y - 1; b += 1) {
          const factor = Y * ((a === b ? probabilities[a] : 0) - probabilities[a] * probabilities[b]);
          for (let e = 0; e < DIRECT_FEATURE_DIM; e += 1) {
            hessian[a * DIRECT_FEATURE_DIM + d][b * DIRECT_FEATURE_DIM + e] += factor * feature[d] * feature[e];
          }
        }
      }
    }
  }
  return { loss, grad, hessian };
}

function adaptiveNll(params, query) {
  const prior = directProbability(params, query);
  const counts = new Array(Y).fill(0);
  let nll = 0;
  let seen = 0;
  for (const outcome of query.outcomes) {
    const probabilities = counts.map((count, label) => (count + 5 * prior[label]) / (seen + 5));
    nll -= Math.log(Math.max(probabilities[outcome], 1e-300));
    counts[outcome] += 1;
    seen += 1;
  }
  return nll;
}

function trueConditionalNll(query) {
  const [left, right] = query.pair;
  const permutation = compose(PERMUTATIONS[left], PERMUTATIONS[right], TRUE_LAW);
  return query.outcomes.reduce((sum, outcome) => sum - programLogProbability(permutation, query.base, outcome), 0);
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function evaluateSeed(seed) {
  const data = generateData(seed);
  const initializations = ["zero", "farthest", "median"].map((mode) =>
    prototypeInitialization(data.primitiveTrain, mode));
  const runs = initializations.map((initial, index) =>
    fitPrimitiveEm(initial, data.primitiveTrain, ["zero", "farthest", "median"][index]));
  runs.sort((a, b) => a.trainNll - b.trainNll);
  const selected = runs[0];
  const law = selectLaw(selected.params, data.anchors);
  const commuting = selectLaw(selected.params, data.commutingAnchors, COMMUTING_PAIRS);
  const direct = newtonOptimize(new Array(DIRECT_PARAMETER_COUNT).fill(0),
    (params) => directObjective(params, data.primitiveTrain.concat(data.anchors)));

  let primitiveCorrect = 0;
  for (const query of data.primitiveTest) {
    const weights = primitiveLogWeights(selected.params, query);
    const posterior = weights.map((value) => Math.exp(value - logsumexp(weights)));
    if (argmax(posterior) === query.primitive) primitiveCorrect += 1;
  }

  let structuredNll = 0;
  let structuredCorrect = 0;
  let wrongNll = 0;
  let wrongCorrect = 0;
  let directNll = 0;
  let directCorrect = 0;
  let adaptiveNllSum = 0;
  let conditionalNll = 0;
  let contextOnlyCorrect = 0;
  let wrongContextOnlyCorrect = 0;
  let noncommutingQueryCount = 0;
  let count = 0;
  assert.notEqual(law.selected, "AMBIGUOUS", "main anchors must identify a law");
  for (const query of data.composedTest) {
    const structured = sequentialPair(selected.params, query, LAWS.indexOf(law.selected));
    const wrong = sequentialPair(selected.params, query, 1 - LAWS.indexOf(law.selected));
    const directDistribution = directProbability(direct.params, query);
    const isNoncommutingTest = NONCOMMUTING_TEST_PAIRS.some(([left, right]) =>
      left === query.pair[0] && right === query.pair[1]);
    if (isNoncommutingTest) {
      const selectedLawIndex = LAWS.indexOf(law.selected);
      const contextPrediction = contextOnlyPrediction(selected.params, query, selectedLawIndex);
      const wrongContextPrediction = contextOnlyPrediction(selected.params, query, 1 - selectedLawIndex);
      const firstOutcome = query.outcomes[0];
      if (argmax(contextPrediction) === firstOutcome) contextOnlyCorrect += 1;
      if (argmax(wrongContextPrediction) === firstOutcome) wrongContextOnlyCorrect += 1;
      noncommutingQueryCount += 1;
    }
    for (const outcome of query.outcomes) {
      directNll -= Math.log(Math.max(directDistribution[outcome], 1e-300));
      if (argmax(directDistribution) === outcome) directCorrect += 1;
      count += 1;
    }
    structuredNll += structured.nll;
    wrongNll += wrong.nll;
    structuredCorrect += structured.correct;
    wrongCorrect += wrong.correct;
    adaptiveNllSum += adaptiveNll(direct.params, query);
    conditionalNll += trueConditionalNll(query);
  }

  const structuredTrainNll = selected.trainNll - law.logLikelihoods[LAWS.indexOf(law.selected)];
  const structuredBits = structuredTrainNll / Math.log(2) + 6 * 16 + 24 + 1;
  const directBits = direct.loss / Math.log(2) + DIRECT_PARAMETER_COUNT * 16;
  const trainTestDisjoint = ANCHOR_PAIRS.every((anchor) =>
    !TEST_PAIRS.some((test) => anchor[0] === test[0] && anchor[1] === test[1]));

  return {
    seed,
    contextCenterRank: rank(CENTERS),
    contextSampleRank: rank(data.primitiveTrain.map((query) => query.context)),
    restarts: runs,
    selectedRestart: selected.name,
    collapse: selected.collapse,
    law,
    commutingLaw: commuting,
    primitiveRecovery: primitiveCorrect / data.primitiveTest.length,
    composedAccuracy: structuredCorrect / count,
    wrongLawOnlineAccuracy: wrongCorrect / count,
    contextOnlyNoncommutingAccuracy: contextOnlyCorrect / noncommutingQueryCount,
    wrongLawContextOnlyNoncommutingAccuracy: wrongContextOnlyCorrect / noncommutingQueryCount,
    noncommutingQueryCount,
    directAccuracy: directCorrect / count,
    structuredNll: structuredNll / count,
    wrongLawNll: wrongNll / count,
    directNll: directNll / count,
    adaptiveNll: adaptiveNllSum / count,
    conditionalNll: conditionalNll / count,
    nllGainVsDirect: (directNll - structuredNll) / count,
    nllGainVsAdaptive: (adaptiveNllSum - structuredNll) / count,
    structuredTrainNll,
    directTrainNll: direct.loss,
    structuredBits,
    directBits,
    mdlGain: directBits - structuredBits,
    structuredHeldoutBits: structuredNll / Math.log(2),
    directHeldoutBits: directNll / Math.log(2),
    maxAbsStructuredParameter: Math.max(...selected.params.map(Math.abs)),
    maxAbsDirectParameter: Math.max(...direct.params.map(Math.abs)),
    trainTestDisjoint,
  };
}

const seedResults = SEEDS.map(evaluateSeed);
const aggregate = {
  primitiveRecovery: mean(seedResults.map((row) => row.primitiveRecovery)),
  composedAccuracy: mean(seedResults.map((row) => row.composedAccuracy)),
  wrongLawOnlineAccuracy: mean(seedResults.map((row) => row.wrongLawOnlineAccuracy)),
  contextOnlyNoncommutingAccuracy: mean(seedResults.map((row) => row.contextOnlyNoncommutingAccuracy)),
  wrongLawContextOnlyNoncommutingAccuracy: mean(seedResults.map((row) => row.wrongLawContextOnlyNoncommutingAccuracy)),
  wrongLawAccuracy: mean(seedResults.map((row) => row.wrongLawContextOnlyNoncommutingAccuracy)),
  directAccuracy: mean(seedResults.map((row) => row.directAccuracy)),
  structuredNll: mean(seedResults.map((row) => row.structuredNll)),
  directNll: mean(seedResults.map((row) => row.directNll)),
  adaptiveNll: mean(seedResults.map((row) => row.adaptiveNll)),
  conditionalNll: mean(seedResults.map((row) => row.conditionalNll)),
  nllGainVsDirect: mean(seedResults.map((row) => row.nllGainVsDirect)),
  nllGainVsAdaptive: mean(seedResults.map((row) => row.nllGainVsAdaptive)),
  mdlGain: mean(seedResults.map((row) => row.mdlGain)),
  structuredHeldoutBits: mean(seedResults.map((row) => row.structuredHeldoutBits)),
  directHeldoutBits: mean(seedResults.map((row) => row.directHeldoutBits)),
  correctLawSelections: seedResults.filter((row) => row.law.selected === LAWS[TRUE_LAW]).length,
  ambiguousCommutingSelections: seedResults.filter((row) => row.commutingLaw.selected === "AMBIGUOUS").length,
};

const gates = {
  PrimitiveInduction: aggregate.primitiveRecovery >= 0.95
    && seedResults.every((row) => row.primitiveRecovery >= 0.9)
    && seedResults.every((row) => !row.collapse)
    && seedResults.every((row) => row.contextCenterRank === D && row.contextSampleRank === D && row.restarts.length === 3),
  LawInduction: aggregate.correctLawSelections === SEEDS.length
    && aggregate.ambiguousCommutingSelections === SEEDS.length,
  UnseenComposition: aggregate.composedAccuracy >= 0.90
    && seedResults.every((row) => row.composedAccuracy >= 0.85)
    && aggregate.nllGainVsDirect >= 0.05
    && seedResults.every((row) => row.nllGainVsDirect > 0 && row.mdlGain > 0)
    && seedResults.every((row) => row.contextOnlyNoncommutingAccuracy - row.wrongLawContextOnlyNoncommutingAccuracy >= 0.2)
    && seedResults.every((row) => row.maxAbsStructuredParameter <= 32 && row.maxAbsDirectParameter <= 32),
  Leakage: seedResults.every((row) => row.trainTestDisjoint),
};
const overall = Object.values(gates).every(Boolean);

const result = {
  status: overall ? "PASS" : "FAIL",
  protocol: "LATENT-PROGRAM-COMPOSITION-V1",
  evidenceClass: "fixed finite permutation DSL logic test; latent primitive selection and unseen ordered-pair extrapolation, not DSL induction or real semantics",
  parameters: {
    labels: Y,
    primitives: K,
    contextDim: D,
    repeats: R,
    noise: NOISE,
    contextNoiseStd: CONTEXT_NOISE,
    seeds: SEEDS,
    permutations: PERMUTATIONS,
    anchorPairs: ANCHOR_PAIRS,
    testPairs: TEST_PAIRS,
    noncommutingTestPairs: NONCOMMUTING_TEST_PAIRS,
    parameterQuantization: "16-bit sign+magnitude over [-32,32]",
    directFeatureDim: DIRECT_FEATURE_DIM,
    directParameterCount: DIRECT_PARAMETER_COUNT,
  },
  seedResults,
  aggregate,
  gates,
  boundary: "Fixed finite permutation library and two candidate composition laws. The experiment tests latent primitive selection and extrapolation to unseen ordered pairs, not induction of the DSL, unbounded program composition, natural-language semantics, grammar/stack emergence, G2/G7, digital life, or 通用智能.",
};

console.log(JSON.stringify(result, null, 2));
assert.equal(result.status, "PASS");
