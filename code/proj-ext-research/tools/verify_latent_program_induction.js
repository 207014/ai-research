"use strict";

const K = 2;
const Y = 4;
const D = 3;
const R = 20;
const TRAIN_N = 200;
const TEST_N = 200;
const SEEDS = [11, 23, 37, 51, 73];
const NOISE = 0.8;
const CENTER = 0.5;
const TRUE_P = [
  [0.45, 0.35, 0.1, 0.1],
  [0.1, 0.1, 0.35, 0.45],
];
const TRUE_G = [-0.9375, 0, 0];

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
    assertPivot(work[best][column]);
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

function assertPivot(value) {
  if (!(Math.abs(value) > 1e-14)) throw new Error("singular linear system");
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

function normalizeDistribution(values) {
  const floor = values.map((value) => Math.max(value, 1e-6));
  const total = floor.reduce((sum, value) => sum + value, 0);
  return floor.map((value) => value / total);
}

function empirical(query) {
  const counts = new Array(Y).fill(1);
  for (const outcome of query.outcomes) counts[outcome] += 1;
  const total = counts.reduce((sum, value) => sum + value, 0);
  return counts.map((value) => value / total);
}

function hellinger(a, b) {
  return Math.sqrt(a.reduce((sum, value, index) => sum + (Math.sqrt(value) - Math.sqrt(b[index])) ** 2, 0));
}

function principalDirection(distributions) {
  const mean = Array.from({ length: Y }, (_, outcome) =>
    distributions.reduce((sum, row) => sum + row[outcome], 0) / distributions.length);
  const covariance = Array.from({ length: Y }, () => new Array(Y).fill(0));
  for (const row of distributions) {
    const centered = row.map((value, index) => value - mean[index]);
    for (let a = 0; a < Y; a += 1) {
      for (let b = 0; b < Y; b += 1) covariance[a][b] += centered[a] * centered[b] / distributions.length;
    }
  }
  let direction = Array.from({ length: Y }, (_, index) => index === 0 ? 1 : 0);
  for (let iteration = 0; iteration < 80; iteration += 1) {
    const next = covariance.map((row) => dot(row, direction));
    const norm = Math.sqrt(dot(next, next));
    if (norm < 1e-14) break;
    direction = next.map((value) => value / norm);
  }
  return direction;
}

function makeInitializations(queries) {
  const distributions = queries.map(empirical);
  let farthest = [0, 1];
  let farthestDistance = -1;
  for (let a = 0; a < distributions.length; a += 1) {
    for (let b = a + 1; b < distributions.length; b += 1) {
      const distance = hellinger(distributions[a], distributions[b]);
      if (distance > farthestDistance) {
        farthestDistance = distance;
        farthest = [a, b];
      }
    }
  }
  const contexts = queries.map((query) => query.x[0]).slice().sort((a, b) => a - b);
  const median = contexts[Math.floor(contexts.length / 2)];
  const lower = queries.filter((query) => query.x[0] <= median).map(empirical);
  const upper = queries.filter((query) => query.x[0] > median).map(empirical);
  const average = (rows) => Array.from({ length: Y }, (_, outcome) =>
    rows.reduce((sum, row) => sum + row[outcome], 0) / rows.length);
  const direction = principalDirection(distributions);
  const projections = distributions.map((row) => dot(row, direction));
  const minIndex = projections.indexOf(Math.min(...projections));
  const maxIndex = projections.indexOf(Math.max(...projections));
  const componentPairs = [
    [distributions[farthest[0]], distributions[farthest[1]]],
    [average(lower), average(upper)],
    [distributions[minIndex], distributions[maxIndex]],
  ];
  return componentPairs.map((pair, index) => {
    const p0 = normalizeDistribution(pair[0]);
    const p1 = normalizeDistribution(pair[1]);
    const b0 = p0.slice(0, Y - 1).map((value) => Math.log(value / p0[Y - 1]));
    const b1 = p1.slice(0, Y - 1).map((value) => Math.log(value / p1[Y - 1]));
    return {
      name: ["farthest", "median-context", "principal-direction"][index],
      params: new Array(D).fill(0).concat(b0, b1),
    };
  });
}

function unpack(params) {
  return {
    g: params.slice(0, D),
    b0: params.slice(D, D + Y - 1),
    b1: params.slice(D + Y - 1, D + 2 * (Y - 1)),
  };
}

function gateProbability(g, x) {
  return softmax([dot(g, x), 0])[0];
}

function programProbability(b) {
  return softmax(b.concat(0));
}

function latentLogWeights(params, query) {
  const { g, b0, b1 } = unpack(params);
  const pi0 = gateProbability(g, query.x);
  const p0 = programProbability(b0);
  const p1 = programProbability(b1);
  const log0 = Math.log(Math.max(pi0, 1e-300))
    + query.outcomes.reduce((sum, outcome) => sum + Math.log(Math.max(p0[outcome], 1e-300)), 0);
  const log1 = Math.log(Math.max(1 - pi0, 1e-300))
    + query.outcomes.reduce((sum, outcome) => sum + Math.log(Math.max(p1[outcome], 1e-300)), 0);
  return [log0, log1];
}

function latentE(params, queries) {
  const responsibilities = [];
  let nll = 0;
  for (const query of queries) {
    const weights = latentLogWeights(params, query);
    const normalizer = logsumexp(weights);
    nll -= normalizer;
    responsibilities.push(weights.map((value) => Math.exp(value - normalizer)));
  }
  return { responsibilities, nll };
}

function fitGate(g, queries, responsibilities) {
  let current = g.slice();
  for (let iteration = 0; iteration < 60; iteration += 1) {
    const grad = new Array(D).fill(0);
    const hessian = Array.from({ length: D }, () => new Array(D).fill(0));
    for (let index = 0; index < queries.length; index += 1) {
      const pi0 = gateProbability(current, queries[index].x);
      const residual = pi0 - responsibilities[index][0];
      for (let a = 0; a < D; a += 1) {
        grad[a] += residual * queries[index].x[a];
        for (let b = 0; b < D; b += 1) {
          hessian[a][b] += pi0 * (1 - pi0) * queries[index].x[a] * queries[index].x[b];
        }
      }
    }
    if (Math.max(...grad.map(Math.abs)) < 1e-9) break;
    const damped = hessian.map((row, rowIndex) =>
      row.map((value, columnIndex) => value + (rowIndex === columnIndex ? 1e-10 : 0)));
    const direction = solveLinearSystem(damped, grad.map((value) => -value));
    const slope = dot(grad, direction);
    let step = 1;
    let accepted = false;
    const loss = (candidate) => {
      let total = 0;
      for (let index = 0; index < queries.length; index += 1) {
        const pi0 = gateProbability(candidate, queries[index].x);
        total -= responsibilities[index][0] * Math.log(Math.max(pi0, 1e-300))
          + responsibilities[index][1] * Math.log(Math.max(1 - pi0, 1e-300));
      }
      return total;
    };
    const currentLoss = loss(current);
    for (let attempt = 0; attempt < 50; attempt += 1) {
      const candidate = current.map((value, index) => value + step * direction[index]);
      if (loss(candidate) <= currentLoss + 1e-4 * step * slope) {
        current = candidate;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;
  }
  return current;
}

function fitLatent(initial, queries, name) {
  let params = initial.params.slice();
  let previous = latentE(params, queries).nll;
  let iterations = 0;
  for (let iteration = 0; iteration < 100; iteration += 1) {
    const e = latentE(params, queries);
    const { g } = unpack(params);
    const nextG = fitGate(g, queries, e.responsibilities);
    const counts = Array.from({ length: K }, () => new Array(Y).fill(0));
    for (let queryIndex = 0; queryIndex < queries.length; queryIndex += 1) {
      for (const outcome of queries[queryIndex].outcomes) {
        for (let latent = 0; latent < K; latent += 1) {
          counts[latent][outcome] += e.responsibilities[queryIndex][latent];
        }
      }
    }
    const programs = counts.map((row) => {
      const total = row.reduce((sum, value) => sum + value, 0);
      return row.map((value) => (value + 1e-12) / (total + Y * 1e-12));
    });
    const b0 = programs[0].slice(0, Y - 1).map((value) => Math.log(value / programs[0][Y - 1]));
    const b1 = programs[1].slice(0, Y - 1).map((value) => Math.log(value / programs[1][Y - 1]));
    params = nextG.concat(b0, b1);
    const next = latentE(params, queries).nll;
    if (next > previous + 1e-8) throw new Error("EM likelihood decreased");
    iterations = iteration + 1;
    if (Math.abs(previous - next) < 1e-9) break;
    previous = next;
  }
  const e = latentE(params, queries);
  const mass0 = e.responsibilities.reduce((sum, row) => sum + row[0], 0) / queries.length;
  const p0 = programProbability(unpack(params).b0);
  const p1 = programProbability(unpack(params).b1);
  const separation = p0.reduce((sum, value, index) => sum + value * Math.log(value / p1[index]), 0)
    + p1.reduce((sum, value, index) => sum + value * Math.log(value / p0[index]), 0);
  const collapse = Math.min(mass0, 1 - mass0) < 0.01 || separation < 1e-6;
  return { name, params, trainNll: e.nll, iterations, collapse, componentMass: [mass0, 1 - mass0], separation };
}

function directProbability(params, x) {
  const { g, b0, b1 } = unpack(params);
  const pi0 = gateProbability(g, x);
  const p0 = programProbability(b0);
  const p1 = programProbability(b1);
  return p0.map((value, outcome) => pi0 * value + (1 - pi0) * p1[outcome]);
}

function directLossGrad(params, queries) {
  const grad = new Array(D + 2 * (Y - 1)).fill(0);
  let loss = 0;
  let count = 0;
  for (const query of queries) {
    const { g, b0, b1 } = unpack(params);
    const pi0 = gateProbability(g, query.x);
    const p0 = programProbability(b0);
    const p1 = programProbability(b1);
    for (const outcome of query.outcomes) {
      const probability = pi0 * p0[outcome] + (1 - pi0) * p1[outcome];
      loss -= Math.log(Math.max(probability, 1e-300));
      count += 1;
      const inverse = -1 / Math.max(probability, 1e-300);
      for (let dimension = 0; dimension < D; dimension += 1) {
        grad[dimension] += inverse * pi0 * (1 - pi0) * (p0[outcome] - p1[outcome]) * query.x[dimension];
      }
      for (let index = 0; index < Y - 1; index += 1) {
        grad[D + index] += inverse * pi0 * p0[outcome] * ((outcome === index ? 1 : 0) - p0[index]);
        grad[D + Y - 1 + index] += inverse * (1 - pi0) * p1[outcome] * ((outcome === index ? 1 : 0) - p1[index]);
      }
    }
  }
  return { loss: loss / count, grad: grad.map((value) => value / count) };
}

function finiteDifferenceNewton(initial, lossGrad, maxIterations = 60) {
  let params = initial.slice();
  for (let iteration = 0; iteration < maxIterations; iteration += 1) {
    const current = lossGrad(params);
    if (Math.max(...current.grad.map(Math.abs)) < 1e-8) break;
    const size = params.length;
    const hessian = Array.from({ length: size }, () => new Array(size).fill(0));
    const epsilon = 1e-5;
    for (let column = 0; column < size; column += 1) {
      const plus = params.slice();
      const minus = params.slice();
      plus[column] += epsilon;
      minus[column] -= epsilon;
      const plusGrad = lossGrad(plus).grad;
      const minusGrad = lossGrad(minus).grad;
      for (let row = 0; row < size; row += 1) hessian[row][column] = (plusGrad[row] - minusGrad[row]) / (2 * epsilon);
    }
    for (let row = 0; row < size; row += 1) {
      for (let column = row + 1; column < size; column += 1) {
        const value = (hessian[row][column] + hessian[column][row]) / 2;
        hessian[row][column] = value;
        hessian[column][row] = value;
      }
      hessian[row][row] += 1e-8;
    }
    let direction;
    try {
      direction = solveLinearSystem(hessian, current.grad.map((value) => -value));
    } catch {
      direction = current.grad.map((value) => -value);
    }
    const slope = dot(current.grad, direction);
    if (!(slope < 0)) direction = current.grad.map((value) => -value);
    let step = 1;
    let accepted = false;
    for (let attempt = 0; attempt < 50; attempt += 1) {
      const candidate = params.map((value, index) => value + step * direction[index]);
      if (lossGrad(candidate).loss <= current.loss + 1e-4 * step * dot(current.grad, direction)) {
        params = candidate;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;
  }
  return { params, loss: lossGrad(params).loss };
}

function fitDirect(initial, queries) {
  const fitted = finiteDifferenceNewton(initial.params, (params) => directLossGrad(params, queries));
  return { name: initial.name, params: fitted.params, averageObservationNll: fitted.loss, trainNll: fitted.loss * queries.length * R };
}

function linearProbability(params, x) {
  const logits = new Array(Y).fill(0);
  for (let outcome = 0; outcome < Y - 1; outcome += 1) {
    logits[outcome] = dot(params.slice(outcome * D, (outcome + 1) * D), x);
  }
  return softmax(logits);
}

function linearLossGrad(params, queries) {
  const grad = new Array((Y - 1) * D).fill(0);
  let loss = 0;
  let count = 0;
  for (const query of queries) {
    for (const outcome of query.outcomes) {
      const p = linearProbability(params, query.x);
      loss -= Math.log(Math.max(p[outcome], 1e-300));
      count += 1;
      for (let index = 0; index < Y - 1; index += 1) {
        const residual = p[index] - (outcome === index ? 1 : 0);
        for (let dimension = 0; dimension < D; dimension += 1) {
          grad[index * D + dimension] += residual * query.x[dimension];
        }
      }
    }
  }
  return { loss: loss / count, grad: grad.map((value) => value / count) };
}

function fitLinear(queries) {
  const fitted = finiteDifferenceNewton(new Array((Y - 1) * D).fill(0), (params) => linearLossGrad(params, queries));
  return { params: fitted.params, trainNll: fitted.loss * queries.length * R };
}

function sequentialLatent(params, query) {
  const { g, b0, b1 } = unpack(params);
  const programs = [programProbability(b0), programProbability(b1)];
  let q = [gateProbability(g, query.x), 1 - gateProbability(g, query.x)];
  let nll = 0;
  for (const outcome of query.outcomes) {
    const prediction = q.map((value, latent) => value * programs[latent][outcome]);
    nll -= Math.log(Math.max(prediction[0] + prediction[1], 1e-300));
    q = q.map((value, latent) => value * programs[latent][outcome]);
    const total = q[0] + q[1];
    q = q.map((value) => value / total);
  }
  return { nll: nll / query.outcomes.length, posterior: q };
}

function sequentialDirect(params, query) {
  const p = directProbability(params, query.x);
  const nll = query.outcomes.reduce((sum, outcome) => sum - Math.log(Math.max(p[outcome], 1e-300)), 0);
  return { nll: nll / query.outcomes.length };
}

function sequentialAdaptive(params, query) {
  const prior = directProbability(params, query.x);
  const counts = new Array(Y).fill(0);
  const strength = 5;
  let nll = 0;
  for (const outcome of query.outcomes) {
    const seen = counts.reduce((sum, value) => sum + value, 0);
    const probability = (counts[outcome] + strength * prior[outcome]) / (seen + strength);
    nll -= Math.log(Math.max(probability, 1e-300));
    counts[outcome] += 1;
  }
  return { nll: nll / query.outcomes.length };
}

function sequentialBayes(query) {
  const pi0 = softmax([dot(TRUE_G, query.x), 0])[0];
  let q = [pi0, 1 - pi0];
  let nll = 0;
  for (const outcome of query.outcomes) {
    const prediction = q.map((value, latent) => value * TRUE_P[latent][outcome]);
    nll -= Math.log(Math.max(prediction[0] + prediction[1], 1e-300));
    q = q.map((value, latent) => value * TRUE_P[latent][outcome]);
    const total = q[0] + q[1];
    q = q.map((value) => value / total);
  }
  return { nll: nll / query.outcomes.length, posterior: q };
}

function conditionalEntropy(query) {
  return query.outcomes.reduce((sum, outcome) => sum - Math.log(TRUE_P[query.z][outcome]), 0) / query.outcomes.length;
}

function kl(a, b) {
  return a.reduce((sum, value, index) => sum + value * Math.log(value / b[index]), 0);
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

const seedResults = [];
for (const seed of SEEDS) {
  const rng = xorshift(seed);
  const train = Array.from({ length: TRAIN_N }, () => {
    const z = rng() < 0.5 ? 0 : 1;
    const surface = rng() < 0.5 ? "s1" : "s2";
    const context = (z === 0 ? 0.2 : 0.8) + NOISE * normal(rng) - CENTER;
    const x = [context, normal(rng), normal(rng)];
    const outcomes = Array.from({ length: R }, () => sampleCategorical(rng, TRUE_P[z]));
    return { x, z, surface, outcomes };
  });
  const test = Array.from({ length: TEST_N }, () => {
    const z = rng() < 0.5 ? 0 : 1;
    const leftPool = train.filter((row) => row.z === z && row.surface === "s1");
    const rightPool = train.filter((row) => row.z === z && row.surface === "s2");
    const left = leftPool[Math.floor(rng() * leftPool.length)];
    const right = rightPool[Math.floor(rng() * rightPool.length)];
    const x = left.x.map((value, index) => (value + right.x[index]) / 2);
    const outcomes = Array.from({ length: R }, () => sampleCategorical(rng, TRUE_P[z]));
    return { x, z, surface: "s3", outcomes, hullParents: [left, right] };
  });
  const cellCounts = ["s1", "s2"].map((surface) =>
    Array.from({ length: K }, (_, z) => train.filter((row) => row.surface === surface && row.z === z).length));
  const featureRank = rank(train.map((row) => row.x));
  const initializations = makeInitializations(train);
  const latentRuns = initializations.map((initial) => fitLatent(initial, train, initial.name));
  latentRuns.sort((a, b) => a.trainNll - b.trainNll);
  const selected = latentRuns[0];
  const directRuns = initializations.map((initial) => fitDirect(initial, train));
  directRuns.sort((a, b) => a.trainNll - b.trainNll);
  const selectedDirect = directRuns[0];
  const linear = fitLinear(train);

  const latentRows = test.map((query) => sequentialLatent(selected.params, query));
  const directRows = test.map((query) => sequentialDirect(selectedDirect.params, query));
  const adaptiveRows = test.map((query) => sequentialAdaptive(selectedDirect.params, query));
  const bayesRows = test.map(sequentialBayes);
  const entropyRows = test.map(conditionalEntropy);
  const recoveryRaw = test.map((query, index) =>
    (latentRows[index].posterior[1] > 0.5 ? 1 : 0) === query.z ? 1 : 0);
  const recovery = Math.max(mean(recoveryRaw), 1 - mean(recoveryRaw));
  const latentNll = mean(latentRows.map((row) => row.nll));
  const directNll = mean(directRows.map((row) => row.nll));
  const adaptiveNll = mean(adaptiveRows.map((row) => row.nll));
  const bayesNll = mean(bayesRows.map((row) => row.nll));
  const entropy = mean(entropyRows);
  const gainVsDirect = latentRows.map((row, index) => directRows[index].nll - row.nll);
  const gainVsAdaptive = latentRows.map((row, index) => adaptiveRows[index].nll - row.nll);
  const trainGain = selectedDirect.trainNll - selected.trainNll;
  const codeBits = 9 * 16 + 1;
  const mdlGain = trainGain;
  const componentMass = selected.componentMass;
  const collapseRate = latentRuns.filter((run) => run.collapse).length / latentRuns.length;

  seedResults.push({
    seed,
    cellCounts,
    featureRank,
    latentRuns: latentRuns.map((run) => ({
      name: run.name,
      trainNll: run.trainNll,
      iterations: run.iterations,
      collapse: run.collapse,
      componentMass: run.componentMass,
      separation: run.separation,
    })),
    selectedRestart: selected.name,
    directRuns: directRuns.map((run) => ({ name: run.name, trainNll: run.trainNll })),
    selectedDirectRestart: selectedDirect.name,
    linearTrainNll: linear.trainNll,
    collapseRate,
    componentMass,
    componentSeparation: selected.separation,
    recovery,
    latentNll,
    directNll,
    adaptiveNll,
    bayesNll,
    conditionalEntropy: entropy,
    nllGainVsDirect: mean(gainVsDirect),
    nllGainVsAdaptive: mean(gainVsAdaptive),
    positiveQueryFractionVsDirect: gainVsDirect.filter((value) => value > 0).length / test.length,
    positiveQueryFractionVsAdaptive: gainVsAdaptive.filter((value) => value > 0).length / test.length,
    trainQueryNllGain: trainGain,
    mdlGain,
    gapToBayesRisk: latentNll - bayesNll,
  });
}

const aggregate = {
  meanRecovery: mean(seedResults.map((row) => row.recovery)),
  collapseRate: mean(seedResults.map((row) => row.collapseRate)),
  meanTrainQueryNllGain: mean(seedResults.map((row) => row.trainQueryNllGain)),
  meanMdlGain: mean(seedResults.map((row) => row.mdlGain)),
  meanNllGainVsDirect: mean(seedResults.map((row) => row.nllGainVsDirect)),
  meanNllGainVsAdaptive: mean(seedResults.map((row) => row.nllGainVsAdaptive)),
  meanGapToBayesRisk: mean(seedResults.map((row) => row.gapToBayesRisk)),
  allSeedMdlGainsPositive: seedResults.every((row) => row.mdlGain > 0),
  allSeedDirectGainsPositive: seedResults.every((row) => row.nllGainVsDirect > 0),
  allSeedAdaptiveGainsPositive: seedResults.every((row) => row.nllGainVsAdaptive > 0),
  allFeatureRanksFull: seedResults.every((row) => row.featureRank === D),
  allCrossedCellsComplete: seedResults.every((row) => row.cellCounts.every((counts) => counts.every((count) => count > 0))),
};

const gates = {
  Induction: aggregate.meanRecovery >= 0.8 && aggregate.collapseRate === 0,
  SequenceFit: aggregate.meanTrainQueryNllGain > 0 && aggregate.meanMdlGain >= 0.001 && aggregate.allSeedMdlGainsPositive,
  OnlinePrediction: aggregate.meanNllGainVsDirect >= 0.02
    && aggregate.meanNllGainVsAdaptive >= 0.01
    && aggregate.allSeedDirectGainsPositive
    && aggregate.allSeedAdaptiveGainsPositive
    && aggregate.meanGapToBayesRisk <= 0.1,
  Leakage: aggregate.allFeatureRanksFull
    && aggregate.allCrossedCellsComplete
    && seedResults.every((row) => Math.min(...row.componentMass) >= 0.01 && row.componentSeparation >= 0.01),
};
const overall = gates.Induction && gates.SequenceFit && gates.OnlinePrediction && gates.Leakage;

const result = {
  status: overall ? "PASS" : "FAIL",
  protocol: "LATENT-PROGRAM-INDUCTION-V1",
  parameters: { K, Y, D, R, trainQueries: TRAIN_N, testQueries: TEST_N, seeds: SEEDS, noise: NOISE, center: CENTER },
  design: {
    surfaceEnteringModelFeatures: false,
    testFeaturesAreMidpointsOfSameProgramTrainPairs: true,
    latentLabelsUsedOnlyForDataGenerationAndEvaluation: true,
    statisticsUnit: "query",
    directMarginalSameFunctionClassAndParameterCount: true,
  },
  seedResults,
  aggregate,
  gates,
  boundary: "Synthetic query-level latent induction only; not latent program algebra, unseen composition, real semantics, G2/G7, digital life, or 通用智能.",
};

console.log(JSON.stringify(result, null, 2));
if (!overall) process.exitCode = 1;
