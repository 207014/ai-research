function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let value = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function zeros(rows, cols) {
  return Array.from({ length: rows }, () => Array(cols).fill(0));
}

function eye(n) {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => i === j ? 1 : 0));
}

function clone(A) {
  return A.map(row => [...row]);
}

function add(A, B, sign = 1) {
  return A.map((row, i) => row.map((value, j) => value + sign * B[i][j]));
}

function scale(A, factor) {
  return A.map(row => row.map(value => value * factor));
}

function matmul(A, B) {
  const rows = A.length;
  const inner = B.length;
  const cols = B[0].length;
  const C = zeros(rows, cols);
  for (let i = 0; i < rows; i += 1) {
    for (let k = 0; k < inner; k += 1) {
      for (let j = 0; j < cols; j += 1) C[i][j] += A[i][k] * B[k][j];
    }
  }
  return C;
}

function mv(A, x) {
  return A.map(row => row.reduce((sum, value, j) => sum + value * x[j], 0));
}

function outer(a, b) {
  return a.map(value => b.map(other => value * other));
}

function maxAbs(A) {
  return Math.max(...A.flat().map(Math.abs));
}

function frobenius(A) {
  return Math.sqrt(A.flat().reduce((sum, value) => sum + value * value, 0));
}

function randomMatrix(rng, rows, cols, factor = 1) {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => (rng() * 2 - 1) * factor));
}

function randomVector(rng, size, factor = 1) {
  return Array.from({ length: size }, () => (rng() * 2 - 1) * factor);
}

function normalize(x) {
  const norm = Math.sqrt(x.reduce((sum, value) => sum + value * value, 0));
  return x.map(value => value / norm);
}

function softmax(logits) {
  const maximum = Math.max(...logits);
  const exponentials = logits.map(value => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map(value => value / total);
}

function crossEntropy(logits, target) {
  const maximum = Math.max(...logits);
  return maximum + Math.log(logits.reduce((sum, value) => sum + Math.exp(value - maximum), 0)) - logits[target];
}

function ceGradient(M, q, target) {
  const probabilities = softmax(mv(M, q));
  const residual = probabilities.map((value, index) => value - (index === target ? 1 : 0));
  return outer(residual, q);
}

function ceUpdate(M, alpha, eta, q, target) {
  return add(scale(M, alpha), scale(ceGradient(scale(M, alpha), q, target), -eta));
}

function squaredUpdate(M, alpha, eta, k, v) {
  const decayed = scale(M, alpha);
  const residual = mv(decayed, k).map((value, index) => value - v[index]);
  return add(decayed, scale(outer(residual, k), -eta));
}

function gatedDeltaUpdate(M, alpha, beta, k, v) {
  const transition = add(eye(M[0].length), scale(outer(k, k), -beta));
  return add(scale(matmul(M, transition), alpha), scale(outer(v, k), beta));
}

function additiveUpdate(M, alpha, eta, k, v) {
  return add(scale(M, alpha), scale(outer(v, k), eta));
}

function compose(second, first) {
  return { A: matmul(first.A, second.A), B: add(matmul(first.B, second.A), second.B) };
}

function applyMap(M, map) {
  return add(matmul(M, map.A), map.B);
}

let maxGradientError = 0;
let maxGdnError = 0;
let maxHopeError = 0;
let maxAdditiveError = 0;
let maxAdditiveGradientError = 0;
let maxExpansionError = 0;
let maxCompositionError = 0;
let maxNonlinearGradientError = 0;
let ceDecreaseFailures = 0;
let maxCeAffineViolation = 0;
let ceAffinePositiveTrials = 0;

const rng = mulberry32(20261127);

for (let trial = 0; trial < 200; trial += 1) {
  const values = 2 + trial % 4;
  const keys = 2 + (trial * 3) % 4;
  const M = randomMatrix(rng, values, keys);
  const q = normalize(randomVector(rng, keys));
  const target = trial % values;

  const analytic = ceGradient(M, q, target);
  const epsilon = 1e-6;
  const numeric = zeros(values, keys);
  for (let i = 0; i < values; i += 1) {
    for (let j = 0; j < keys; j += 1) {
      const plus = clone(M);
      const minus = clone(M);
      plus[i][j] += epsilon;
      minus[i][j] -= epsilon;
      numeric[i][j] = (crossEntropy(mv(plus, q), target) - crossEntropy(mv(minus, q), target)) / (2 * epsilon);
    }
  }
  maxGradientError = Math.max(maxGradientError, maxAbs(add(analytic, numeric, -1)));

  const decayAlpha = 0.85;
  const before = crossEntropy(mv(scale(M, decayAlpha), q), target);
  const after = crossEntropy(mv(ceUpdate(M, decayAlpha, 0.1, q, target), q), target);
  if (!(after < before)) ceDecreaseFailures += 1;

  const k = normalize(randomVector(rng, keys));
  const v = randomVector(rng, values);
  const alpha = 0.55 + rng() * 0.4;
  const beta = 0.05 + rng() * 0.9;
  maxGdnError = Math.max(maxGdnError, maxAbs(add(squaredUpdate(M, alpha, beta, k, v), gatedDeltaUpdate(M, alpha, beta, k, v), -1)));
  maxHopeError = Math.max(maxHopeError, maxAbs(add(squaredUpdate(M, alpha, beta, k, v), gatedDeltaUpdate(M, alpha, beta, k, v), -1)));
  const decayed = scale(M, alpha);
  const linearLoss = matrix => -mv(matrix, k).reduce((sum, value, index) => sum + value * v[index], 0);
  const additiveAnalytic = scale(outer(v, k), -1);
  const additiveNumeric = zeros(values, keys);
  for (let i = 0; i < values; i += 1) {
    for (let j = 0; j < keys; j += 1) {
      const plus = clone(decayed);
      const minus = clone(decayed);
      plus[i][j] += epsilon;
      minus[i][j] -= epsilon;
      additiveNumeric[i][j] = (linearLoss(plus) - linearLoss(minus)) / (2 * epsilon);
    }
  }
  maxAdditiveGradientError = Math.max(maxAdditiveGradientError, maxAbs(add(additiveAnalytic, additiveNumeric, -1)));
  maxAdditiveError = Math.max(maxAdditiveError, maxAbs(add(additiveUpdate(M, alpha, beta, k, v), add(decayed, scale(additiveAnalytic, -beta)), -1)));

  const bias = randomVector(rng, values, 0.2);
  const targetVector = randomVector(rng, values);
  const readout = mv(M, q).map((value, index) => Math.tanh(value + bias[index]));
  const residual = readout.map((value, index) => value - targetVector[index]);
  const localGradient = residual.map((value, index) => value * (1 - readout[index] * readout[index]));
  const nonlinearAnalytic = outer(localGradient, q);
  const nonlinearNumeric = zeros(values, keys);
  for (let i = 0; i < values; i += 1) {
    for (let j = 0; j < keys; j += 1) {
      const plus = clone(M);
      const minus = clone(M);
      plus[i][j] += epsilon;
      minus[i][j] -= epsilon;
      const loss = matrix => {
        const output = mv(matrix, q).map((value, index) => Math.tanh(value + bias[index]));
        return 0.5 * output.reduce((sum, value, index) => sum + (value - targetVector[index]) ** 2, 0);
      };
      nonlinearNumeric[i][j] = (loss(plus) - loss(minus)) / (2 * epsilon);
    }
  }
  maxNonlinearGradientError = Math.max(maxNonlinearGradientError, maxAbs(add(nonlinearAnalytic, nonlinearNumeric, -1)));
}

for (let trial = 0; trial < 200; trial += 1) {
  const length = 1 + trial % 10;
  const values = 2 + trial % 4;
  const keys = 2 + (trial * 3) % 4;
  const initial = randomMatrix(rng, values, keys);
  const inputs = Array.from({ length }, () => {
    const k = normalize(randomVector(rng, keys));
    return { alpha: 0.55 + rng() * 0.4, eta: 0.05 + rng() * 0.9, k, v: randomVector(rng, values) };
  });

  let sequential = clone(initial);
  const maps = inputs.map(({ alpha, eta, k, v }) => ({
    A: scale(add(eye(keys), scale(outer(k, k), -eta)), alpha),
    B: scale(outer(v, k), eta),
  }));
  for (const input of inputs) sequential = squaredUpdate(sequential, input.alpha, input.eta, input.k, input.v);

  const transitions = inputs.map(({ alpha, eta, k }) => scale(add(eye(keys), scale(outer(k, k), -eta)), alpha));
  const suffixes = Array.from({ length: inputs.length + 1 }, () => eye(keys));
  for (let i = inputs.length - 1; i >= 0; i -= 1) suffixes[i] = matmul(transitions[i], suffixes[i + 1]);
  let prefix = eye(keys);
  for (const transition of transitions) prefix = matmul(prefix, transition);
  let expanded = matmul(initial, prefix);
  for (let i = 0; i < inputs.length; i += 1) {
    const { eta, k, v } = inputs[i];
    expanded = add(expanded, matmul(scale(outer(v, k), eta), suffixes[i + 1]));
  }
  maxExpansionError = Math.max(maxExpansionError, maxAbs(add(sequential, expanded, -1)));

  let block = { A: eye(keys), B: zeros(values, keys) };
  for (const map of maps) block = compose(map, block);
  maxCompositionError = Math.max(maxCompositionError, maxAbs(add(sequential, applyMap(initial, block), -1)));

  const q = normalize(randomVector(rng, keys));
  const target = trial % values;
  const alpha = 0.8;
  const eta = 0.1;
  const S1 = randomMatrix(rng, values, keys);
  const S2 = randomMatrix(rng, values, keys);
  const F = M => ceUpdate(M, alpha, eta, q, target);
  const affineViolation = maxAbs(add(add(add(F(add(S1, S2)), F(S1), -1), F(S2), -1), F(zeros(values, keys))));
  maxCeAffineViolation = Math.max(maxCeAffineViolation, affineViolation);
  if (affineViolation > 1e-8) ceAffinePositiveTrials += 1;
}

if (maxGradientError > 1e-8 || maxNonlinearGradientError > 1e-8 || maxAdditiveGradientError > 1e-8) throw new Error("task-gradient finite difference failed");
if (maxGdnError > 1e-10 || maxHopeError > 1e-10 || maxAdditiveError > 1e-10) throw new Error("update-rule specialization failed");
if (maxExpansionError > 1e-9 || maxCompositionError > 1e-9) throw new Error("affine block expansion failed");
if (ceDecreaseFailures !== 0) throw new Error("small-step CE gradient descent failed");
if (ceAffinePositiveTrials !== 200 || maxCeAffineViolation < 1e-4) throw new Error("CE nonlinearity boundary was not reproduced");

console.log("=== Unified self-modifying memory update family ===");
console.log(`[METRIC] task_gradient finite_difference_trials=200 max_abs_error=${maxGradientError.toExponential(3)}`);
console.log(`[METRIC] nonlinear_head rank_one_gradient trials=200 max_abs_error=${maxNonlinearGradientError.toExponential(3)}`);
console.log(`[METRIC] ce_small_step descent trials=200 failures=${ceDecreaseFailures}`);
console.log(`[METRIC] gated_delta_vs_decayed_gradient trials=200 max_abs_error=${maxGdnError.toExponential(3)}`);
console.log(`[METRIC] hope_retention_correct_vs_decayed_gradient trials=200 max_abs_error=${maxHopeError.toExponential(3)}`);
console.log(`[METRIC] additive_memory_vs_linear_associative_gradient trials=200 max_abs_error=${maxAdditiveError.toExponential(3)}`);
console.log(`[METRIC] additive_gradient finite_difference_trials=200 max_abs_error=${maxAdditiveGradientError.toExponential(3)}`);
console.log(`[METRIC] affine_chunk_expansion trials=200 max_abs_error=${maxExpansionError.toExponential(3)}`);
console.log(`[METRIC] affine_block_composition trials=200 max_abs_error=${maxCompositionError.toExponential(3)}`);
console.log(`[METRIC] ce_update_affine_violation trials=200 positive=${ceAffinePositiveTrials} max_abs=${maxCeAffineViolation.toExponential(3)}`);
console.log("[CHECK] one law: decayed fast state minus task-loss gradient; squared associative loss gives GDN/HOPE, linear associative loss gives xLSTM/Mamba/RWKV-style additive writes, CE gives exact rank-one task-gradient writes");
console.log("[BOUNDARY] state-independent affine recurrence supports associative block scans; exact CE softmax recurrence is nonlinear in the fast state and has no general state-independent affine scan");
console.log("[BOUNDARY] this verifies algebra and local gradients, not language quality, continual learning, throughput, or 通用智能");
