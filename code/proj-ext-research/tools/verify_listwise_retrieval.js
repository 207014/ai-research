"use strict";

const assert = require("node:assert/strict");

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

function solveLinearSystem(matrix, vector) {
  const size = vector.length;
  const work = matrix.map((row, index) => row.concat(vector[index]));
  for (let column = 0; column < size; column += 1) {
    let best = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(work[row][column]) > Math.abs(work[best][column])) best = row;
    }
    assert.ok(Math.abs(work[best][column]) > 1e-14);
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

const rng = xorshift(20261127);
const queryDim = 3;
const keyDim = 4;
const parameterDim = queryDim * keyDim;
const candidateCount = 6;
const outcomeVocab = 5;
const trueTheta = Array.from({ length: parameterDim }, () => 0.2 * normal(rng));

function candidateFeature(query, key) {
  return Array.from({ length: parameterDim }, (_, index) => {
    const row = Math.floor(index / keyDim);
    const column = index % keyDim;
    return query[row] * key[column];
  });
}

function makeQuery() {
  const query = Array.from({ length: queryDim }, () => normal(rng));
  const keys = Array.from({ length: candidateCount }, () =>
    Array.from({ length: keyDim }, () => normal(rng)));
  const scores = keys.map((key) => dot(candidateFeature(query, key), trueTheta));
  let positive = 0;
  for (let index = 1; index < scores.length; index += 1) if (scores[index] > scores[positive]) positive = index;
  return {
    query,
    keys,
    positive,
    features: keys.map((key) => candidateFeature(query, key)),
    values: keys.map((_, index) => index % outcomeVocab),
  };
}

function probabilities(theta, query) {
  const scores = query.features.map((feature) => dot(feature, theta));
  const maximum = Math.max(...scores);
  const weights = scores.map((score) => Math.exp(score - maximum));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights.map((value) => value / total);
}

function loss(theta, query) {
  const p = probabilities(theta, query);
  return -Math.log(Math.max(p[query.positive], 1e-300));
}

function derivatives(theta, query) {
  const p = probabilities(theta, query);
  const grad = new Array(parameterDim).fill(0);
  const hessian = Array.from({ length: parameterDim }, () => new Array(parameterDim).fill(0));
  const mean = new Array(parameterDim).fill(0);
  for (let candidate = 0; candidate < candidateCount; candidate += 1) {
    for (let row = 0; row < parameterDim; row += 1) {
      mean[row] += p[candidate] * query.features[candidate][row];
      for (let column = 0; column < parameterDim; column += 1) {
        hessian[row][column] += p[candidate] * query.features[candidate][row] * query.features[candidate][column];
      }
    }
  }
  for (let row = 0; row < parameterDim; row += 1) {
    grad[row] = mean[row] - query.features[query.positive][row];
    for (let column = 0; column < parameterDim; column += 1) {
      hessian[row][column] -= mean[row] * mean[column];
    }
  }
  return { grad, hessian };
}

function totalDerivatives(theta, queries) {
  const grad = new Array(parameterDim).fill(0);
  const hessian = Array.from({ length: parameterDim }, () => new Array(parameterDim).fill(0));
  let totalLoss = 0;
  for (const query of queries) {
    totalLoss += loss(theta, query);
    const local = derivatives(theta, query);
    for (let row = 0; row < parameterDim; row += 1) {
      grad[row] += local.grad[row];
      for (let column = 0; column < parameterDim; column += 1) hessian[row][column] += local.hessian[row][column];
    }
  }
  return { loss: totalLoss, grad, hessian };
}

const train = Array.from({ length: 60 }, makeQuery);
const heldout = Array.from({ length: 40 }, makeQuery);
const gradientPoint = Array.from({ length: parameterDim }, () => 0.1 * normal(rng));
const analytic = totalDerivatives(gradientPoint, train.slice(0, 8));
let gradientMaxError = 0;
for (let index = 0; index < parameterDim; index += 1) {
  const epsilon = 1e-6;
  const plus = gradientPoint.slice();
  const minus = gradientPoint.slice();
  plus[index] += epsilon;
  minus[index] -= epsilon;
  const plusLoss = train.slice(0, 8).reduce((sum, query) => sum + loss(plus, query), 0);
  const minusLoss = train.slice(0, 8).reduce((sum, query) => sum + loss(minus, query), 0);
  gradientMaxError = Math.max(gradientMaxError, Math.abs((plusLoss - minusLoss) / (2 * epsilon) - analytic.grad[index]));
}
assert.ok(gradientMaxError < 1e-7);

let minHessianQuadratic = Infinity;
for (let trial = 0; trial < 100; trial += 1) {
  const direction = Array.from({ length: parameterDim }, () => normal(rng));
  for (const query of train) {
    const local = derivatives(gradientPoint, query);
    let quadratic = 0;
    for (let row = 0; row < parameterDim; row += 1) {
      for (let column = 0; column < parameterDim; column += 1) {
        quadratic += direction[row] * local.hessian[row][column] * direction[column];
      }
    }
    minHessianQuadratic = Math.min(minHessianQuadratic, quadratic);
    assert.ok(quadratic >= -1e-12);
  }
}

let theta = new Array(parameterDim).fill(0);
const initialLoss = totalDerivatives(theta, train).loss;
let iterations = 0;
for (let iteration = 0; iteration < 200; iteration += 1) {
  const current = totalDerivatives(theta, train);
  if (Math.max(...current.grad.map(Math.abs)) < 1e-9) break;
  const damped = current.hessian.map((row, index) =>
    row.map((value, column) => value + (index === column ? 1e-12 : 0)));
  const direction = solveLinearSystem(damped, current.grad.map((value) => -value));
  const slope = dot(current.grad, direction);
  let step = 1;
  let accepted = false;
  for (let attempt = 0; attempt < 60; attempt += 1) {
    const candidate = theta.map((value, index) => value + step * direction[index]);
    const candidateLoss = totalDerivatives(candidate, train).loss;
    if (candidateLoss <= current.loss + 1e-4 * step * slope) {
      theta = candidate;
      accepted = true;
      break;
    }
    step *= 0.5;
  }
  if (!accepted) break;
  iterations = iteration + 1;
}
const finalLoss = totalDerivatives(theta, train).loss;
assert.ok(finalLoss < initialLoss);

function top1(theta, query) {
  const p = probabilities(theta, query);
  let best = 0;
  for (let index = 1; index < p.length; index += 1) if (p[index] > p[best]) best = index;
  return best === query.positive;
}
const trainTop1 = train.filter((query) => top1(theta, query)).length;
const heldoutTop1 = heldout.filter((query) => top1(theta, query)).length;

const mixtureQuery = train[0];
const mixtureP = probabilities(theta, mixtureQuery);
const mixture = new Array(outcomeVocab).fill(0);
for (let candidate = 0; candidate < candidateCount; candidate += 1) {
  mixture[mixtureQuery.values[candidate]] += mixtureP[candidate];
}
const mixtureTotal = mixture.reduce((sum, value) => sum + value, 0);
assert.ok(Math.abs(mixtureTotal - 1) < 1e-12);
let mixtureReferenceError = 0;
for (let outcome = 0; outcome < outcomeVocab; outcome += 1) {
  let reference = 0;
  for (let candidate = 0; candidate < candidateCount; candidate += 1) {
    if (mixtureQuery.values[candidate] === outcome) reference += mixtureP[candidate];
  }
  mixtureReferenceError = Math.max(mixtureReferenceError, Math.abs(reference - mixture[outcome]));
}

const conditionalOutcome = Array.from({ length: candidateCount }, (_, candidate) => {
  const row = Array.from({ length: outcomeVocab }, (_, outcome) => 1 + ((candidate * 3 + outcome * 5) % 4));
  const total = row.reduce((sum, value) => sum + value, 0);
  return row.map((value) => value / total);
});
const trueCandidate = mixtureQuery.positive;
const trueOutcome = mixtureQuery.values[trueCandidate];
const chainP = probabilities(gradientPoint, mixtureQuery);
const retrievalNll = -Math.log(chainP[trueCandidate]);
const valueNll = -Math.log(conditionalOutcome[trueCandidate][trueOutcome]);
const jointNll = retrievalNll + valueNll;
const jointProbability = chainP[trueCandidate] * conditionalOutcome[trueCandidate][trueOutcome];
const marginalOutcome = new Array(outcomeVocab).fill(0);
for (let candidate = 0; candidate < candidateCount; candidate += 1) {
  for (let outcome = 0; outcome < outcomeVocab; outcome += 1) {
    marginalOutcome[outcome] += chainP[candidate] * conditionalOutcome[candidate][outcome];
  }
}
const marginalNll = -Math.log(marginalOutcome[trueOutcome]);
const chainRuleError = Math.abs(jointNll + Math.log(jointProbability));
const marginalizationError = Math.max(...marginalOutcome.map((value, outcome) => {
  let reference = 0;
  for (let candidate = 0; candidate < candidateCount; candidate += 1) {
    reference += chainP[candidate] * conditionalOutcome[candidate][outcome];
  }
  return Math.abs(value - reference);
}));
assert.ok(chainRuleError < 1e-12);
assert.ok(marginalizationError < 1e-12);

const result = {
  status: "PASS",
  scope: "复合线性A＋决策前固定候选集＋listwise CE＋真实值混合的条件子类；不是候选集自主生成、真实语义或G7证据",
  parameters: { queryDim, keyDim, parameterDim, candidateCount, outcomeVocab, trainQueries: train.length, heldoutQueries: heldout.length },
  calculus: { gradientMaxError, minHessianQuadratic },
  optimization: { optimizer: "damped Newton with Armijo backtracking", iterations, initialLoss, finalLoss },
  ranking: { trainTop1, trainTotal: train.length, heldoutTop1, heldoutTotal: heldout.length, heldoutAccuracy: heldoutTop1 / heldout.length },
  mixture: { total: mixtureTotal, referenceError: mixtureReferenceError, distribution: mixture },
  chainRule: { retrievalNll, valueNll, jointNll, jointProbability, marginalNll, chainRuleError, marginalizationError },
  boundary: "工具只核验固定合成候选集上的精确CE、凸性、优化和混合归一；不证明全历史候选生成、索引近似、语义或通用智能。",
};

console.log(JSON.stringify(result, null, 2));
