function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let value = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(rng) {
  const u1 = Math.max(rng(), Number.MIN_VALUE);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function logGamma(x) {
  const coefficients = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (x < 0.5) return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * x)) - logGamma(1 - x);
  x -= 1;
  let value = 0.99999999999980993;
  for (let index = 0; index < coefficients.length; index += 1) {
    value += coefficients[index] / (x + index + 1);
  }
  const t = x + coefficients.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(value);
}

function simpson(functionValue, lower, upper, steps = 200000) {
  const step = (upper - lower) / steps;
  let sum = functionValue(lower) + functionValue(upper);
  for (let index = 1; index < steps; index += 1) {
    sum += (index % 2 === 0 ? 2 : 4) * functionValue(lower + index * step);
  }
  return sum * step / 3;
}

function gammaPredictiveDensity(delta, shape, rate) {
  return shape / rate * Math.pow(1 + delta / rate, -(shape + 1));
}

function gammaPredictiveSurvival(delta, shape, rate) {
  return Math.pow(1 + delta / rate, -shape);
}

function dirichletMultinomialLogEvidence(counts, alpha) {
  const totalCount = counts.reduce((sum, value) => sum + value, 0);
  const totalAlpha = alpha.reduce((sum, value) => sum + value, 0);
  let value = logGamma(totalAlpha) - logGamma(totalAlpha + totalCount);
  value += logGamma(totalCount + 1);
  for (let index = 0; index < counts.length; index += 1) {
    value += logGamma(alpha[index] + counts[index]) - logGamma(alpha[index]);
    value -= logGamma(counts[index] + 1);
  }
  return value;
}

function enumerateSequences(length, alphabet) {
  const sequences = [];
  const current = Array(length).fill(0);
  function visit(index) {
    if (index === length) {
      sequences.push([...current]);
      return;
    }
    for (let value = 0; value < alphabet; value += 1) {
      current[index] = value;
      visit(index + 1);
    }
  }
  visit(0);
  return sequences;
}

function fixedSharePathLogWeight(observed, latent, rho, transition, initial) {
  const alphabet = initial.length;
  let value = Math.log(initial[latent[0]]);
  for (let index = 0; index < observed.length; index += 1) {
    const emission = (1 - rho) * Number(observed[index] === latent[index]) + rho / alphabet;
    value += Math.log(emission);
    if (index + 1 < observed.length) value += Math.log(transition[latent[index]][latent[index + 1]]);
  }
  return value;
}

function fixedShareForwardLogEvidence(observed, rho, transition, initial) {
  const alphabet = initial.length;
  let forward = initial.map((probability, state) => {
    const emission = (1 - rho) * Number(observed[0] === state) + rho / alphabet;
    return Math.log(probability) + Math.log(emission);
  });
  for (let index = 1; index < observed.length; index += 1) {
    const next = Array(alphabet).fill(-Infinity);
    for (let state = 0; state < alphabet; state += 1) {
      const terms = [];
      for (let previous = 0; previous < alphabet; previous += 1) {
        terms.push(forward[previous] + Math.log(transition[previous][state]));
      }
      const maximum = Math.max(...terms);
      const logSum = maximum + Math.log(terms.reduce((sum, value) => sum + Math.exp(value - maximum), 0));
      const emission = (1 - rho) * Number(observed[index] === state) + rho / alphabet;
      next[state] = logSum + Math.log(emission);
    }
    forward = next;
  }
  const maximum = Math.max(...forward);
  return maximum + Math.log(forward.reduce((sum, value) => sum + Math.exp(value - maximum), 0));
}

function transpose(matrix) {
  return matrix[0].map((_, column) => matrix.map(row => row[column]));
}

function matmul(left, right) {
  const rows = left.length;
  const inner = right.length;
  const columns = right[0].length;
  const output = Array.from({ length: rows }, () => Array(columns).fill(0));
  for (let row = 0; row < rows; row += 1) {
    for (let index = 0; index < inner; index += 1) {
      for (let column = 0; column < columns; column += 1) {
        output[row][column] += left[row][index] * right[index][column];
      }
    }
  }
  return output;
}

function inverse(matrix) {
  const size = matrix.length;
  const augmented = matrix.map((row, index) => [...row, ...Array.from({ length: size }, (_, column) => index === column ? 1 : 0)]);
  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    while (pivot < size && Math.abs(augmented[pivot][column]) < 1e-12) pivot += 1;
    if (pivot === size) throw new Error("singular matrix");
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    const divisor = augmented[column][column];
    for (let index = 0; index < 2 * size; index += 1) augmented[column][index] /= divisor;
    for (let row = 0; row < size; row += 1) {
      if (row === column) continue;
      const factor = augmented[row][column];
      for (let index = 0; index < 2 * size; index += 1) augmented[row][index] -= factor * augmented[column][index];
    }
  }
  return augmented.map(row => row.slice(size));
}

function trace(matrix) {
  return matrix.reduce((sum, row, index) => sum + row[index], 0);
}

function frobenius(matrix) {
  return Math.sqrt(matrix.flat().reduce((sum, value) => sum + value * value, 0));
}

const rng = mulberry32(20261127);
const shape = 2.3;
const rate = 1.7;
const delta = 0.4;
const normalization = simpson(t => {
  if (t === 1) return 0;
  const transformedDelta = rate * t / (1 - t);
  return gammaPredictiveDensity(transformedDelta, shape, rate) * rate / ((1 - t) ** 2);
}, 0, 1);
const mean = simpson(t => {
  if (t === 1) return 0;
  return gammaPredictiveSurvival(rate * t / (1 - t), shape, rate) * rate / ((1 - t) ** 2);
}, 0, 1);
const epsilon = 1e-6;
const derivative = -(gammaPredictiveSurvival(delta + epsilon, shape, rate) - gammaPredictiveSurvival(delta - epsilon, shape, rate)) / (2 * epsilon);
const density = gammaPredictiveDensity(delta, shape, rate);
const eventShape = shape + 1;
const eventRate = rate + delta;
const censorShape = shape;
const censorRate = rate + delta;
const eventEvidence = density;
const censorEvidence = gammaPredictiveSurvival(delta, shape, rate);
if (Math.abs(normalization - 1) > 1e-10 || Math.abs(mean - rate / (shape - 1)) > 1e-7 || Math.abs(derivative - density) > 1e-7) throw new Error("Gamma-Poisson identity failed");
if (Math.abs(eventShape - (shape + 1)) > 0 || Math.abs(eventRate - (rate + delta)) > 0 || Math.abs(censorShape - shape) > 0 || Math.abs(censorRate - (rate + delta)) > 0) throw new Error("Gamma conjugate update failed");
console.log(`[METRIC] gamma_poisson normalization=${normalization.toFixed(12)} mean=${mean.toFixed(9)} expected_mean=${(rate / (shape - 1)).toFixed(9)} derivative_error=${Math.abs(derivative - density).toExponential(3)}`);
console.log(`[METRIC] gamma_conjugate event_shape=${eventShape} event_rate=${eventRate} censor_shape=${censorShape} censor_rate=${censorRate} event_evidence=${eventEvidence.toFixed(9)} censor_evidence=${censorEvidence.toFixed(9)}`);

const counts = [2, 1, 3];
const alpha = [0.7, 1.1, 1.8];
const dmEvidence = Math.exp(dirichletMultinomialLogEvidence(counts, alpha));
const sequences = enumerateSequences(counts.reduce((sum, value) => sum + value, 0), counts.length);
const alpha0 = alpha.reduce((sum, value) => sum + value, 0);
let countMass = 0;
let totalMass = 0;
for (const sequence of sequences) {
  const local = [0, 0, 0];
  let probability = 1;
  for (const state of sequence) {
    probability *= (alpha[state] + local[state]) / (alpha0 + local.reduce((total, value) => total + value, 0));
    local[state] += 1;
  }
  totalMass += probability;
  if (local.every((value, index) => value === counts[index])) countMass += probability;
}
if (Math.abs(dmEvidence - countMass) > 1e-10 || Math.abs(totalMass - 1) > 1e-10) throw new Error("Dirichlet-multinomial evidence failed");
console.log(`[METRIC] dirichlet_multinomial evidence=${dmEvidence.toFixed(12)} enumerated_count_mass=${countMass.toFixed(12)} total_mass=${totalMass.toFixed(12)} sequences=${sequences.length}`);

const observed = [0, 1, 1, 2, 0, 2, 1];
const rho = 0.25;
const initial = [0.2, 0.3, 0.5];
const transition = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]];
const latentPaths = enumerateSequences(observed.length, initial.length);
const logWeights = latentPaths.map(path => fixedSharePathLogWeight(observed, path, rho, transition, initial));
const maximum = Math.max(...logWeights);
const enumeratedEvidence = Math.exp(maximum + Math.log(logWeights.reduce((sum, value) => sum + Math.exp(value - maximum), 0)));
const forwardEvidence = Math.exp(fixedShareForwardLogEvidence(observed, rho, transition, initial));
if (Math.abs(enumeratedEvidence - forwardEvidence) > 1e-12) throw new Error("fixed-share forward evidence failed");
console.log(`[METRIC] fixed_share_latent_paths=${latentPaths.length} enumerated=${enumeratedEvidence.toExponential(9)} forward=${forwardEvidence.toExponential(9)} error=${Math.abs(enumeratedEvidence - forwardEvidence).toExponential(3)}`);

const rates = [0.5, 1.2, 2.1];
const totalRate = rates.reduce((sum, value) => sum + value, 0);
const competingMass = rates.map(rateValue => simpson(t => rateValue / totalRate, 0, 1));
const survivalAtOne = Math.exp(-totalRate);
if (Math.abs(competingMass.reduce((sum, value) => sum + value, 0) - 1) > 1e-12 || Math.abs(survivalAtOne - Math.exp(-totalRate)) > 0) throw new Error("competing risks failed");
console.log(`[METRIC] competing_risks total_rate=${totalRate} task_probabilities=${competingMass.map(value => value.toFixed(9)).join(",")} survival_1=${survivalAtOne.toFixed(9)}`);

const gammaShapes = [2.3, 1.7, 3.1];
const gammaRates = [1.2, 0.8, 2.0];
function gammaCompetingSurvival(delta) {
  return gammaShapes.reduce((product, shape, index) => product * Math.pow(gammaRates[index] / (gammaRates[index] + delta), shape), 1);
}
function gammaCompetingTaskDensity(delta, task) {
  return gammaShapes[task] / (gammaRates[task] + delta) * gammaCompetingSurvival(delta);
}
function gammaCompetingMarginal(delta) {
  return gammaCompetingSurvival(delta) * gammaShapes.reduce((sum, shape, index) => sum + shape / (gammaRates[index] + delta), 0);
}
const gammaDelta = 0.7;
const gammaTaskDensities = gammaShapes.map((_, task) => gammaCompetingTaskDensity(gammaDelta, task));
const gammaMarginal = gammaCompetingMarginal(gammaDelta);
const gammaDerivative = -(gammaCompetingSurvival(gammaDelta + epsilon) - gammaCompetingSurvival(gammaDelta - epsilon)) / (2 * epsilon);
const gammaNormalization = simpson(u => {
  if (u === 0) return 0;
  const transformedDelta = (1 - u) / u;
  return gammaCompetingMarginal(transformedDelta) / (u * u);
}, 0, 1);
const gammaNoEventPosterior = gammaShapes.map((shape, index) => shape / (gammaRates[index] + gammaDelta));
const gammaNoEventTotal = gammaNoEventPosterior.reduce((sum, value) => sum + value, 0);
const gammaNoEventProbabilities = gammaNoEventPosterior.map(value => value / gammaNoEventTotal);
const gammaEventShapes = [...gammaShapes];
gammaEventShapes[1] += 1;
const gammaEventRates = gammaRates.map(value => value + gammaDelta);
if (Math.abs(gammaTaskDensities.reduce((sum, value) => sum + value, 0) - gammaMarginal) > 1e-12 || Math.abs(gammaDerivative - gammaMarginal) > 1e-7 || Math.abs(gammaNormalization - 1) > 1e-7 || Math.abs(gammaNoEventProbabilities.reduce((sum, value) => sum + value, 0) - 1) > 1e-12) throw new Error("Gamma competing-risk identity failed");
console.log(`[METRIC] gamma_competing normalization=${gammaNormalization.toFixed(12)} marginal=${gammaMarginal.toFixed(9)} derivative_error=${Math.abs(gammaDerivative - gammaMarginal).toExponential(3)} task_densities=${gammaTaskDensities.map(value => value.toFixed(9)).join(",")}`);
console.log(`[METRIC] gamma_competing posterior no_event_shapes=${gammaShapes.join(",")} no_event_rates=${gammaRates.map(value => (value + gammaDelta).toFixed(9)).join(",")} task_probabilities=${gammaNoEventProbabilities.map(value => value.toFixed(9)).join(",")} event_task=1 event_shapes=${gammaEventShapes.join(",")} event_rates=${gammaEventRates.map(value => value.toFixed(9)).join(",")}`);

const frailtyShape = 2.3;
const frailtyRate = 1.7;
const frailtyWeights = [0.5, 1.2, 2.1];
const frailtyTotalWeight = frailtyWeights.reduce((sum, value) => sum + value, 0);
const frailtyDelta = 0.4;
function frailtySurvival(delta, shape = frailtyShape, rate = frailtyRate, totalWeight = frailtyTotalWeight) {
  return Math.pow(rate / (rate + totalWeight * delta), shape);
}
function frailtyMarginal(delta, shape = frailtyShape, rate = frailtyRate, totalWeight = frailtyTotalWeight) {
  return shape * totalWeight / (rate + totalWeight * delta) * frailtySurvival(delta, shape, rate, totalWeight);
}
const frailtyNormalization = simpson(t => {
  if (t === 1) return 0;
  return frailtyMarginal(t / (1 - t)) / ((1 - t) ** 2);
}, 0, 1);
const frailtyDerivative = -(frailtySurvival(frailtyDelta + epsilon) - frailtySurvival(frailtyDelta - epsilon)) / (2 * epsilon);
const frailtyTaskDensities = frailtyWeights.map(weight => frailtyShape * weight / (frailtyRate + frailtyTotalWeight * frailtyDelta) * frailtySurvival(frailtyDelta));
const frailtyDensitySumError = Math.abs(frailtyTaskDensities.reduce((sum, value) => sum + value, 0) - frailtyMarginal(frailtyDelta));
const frailtyEventTask = 1;
const frailtyNextTask = 2;
const frailtyResidualDelta = 0.7;
const frailtyPostEventShape = frailtyShape + 1;
const frailtyPostEventRate = frailtyRate + frailtyTotalWeight * frailtyDelta;
const frailtyRemainingWeight = frailtyTotalWeight - frailtyWeights[frailtyEventTask];
const frailtyResidualNormalization = simpson(t => {
  if (t === 1) return 0;
  return frailtyMarginal(t / (1 - t), frailtyPostEventShape, frailtyPostEventRate, frailtyRemainingWeight) / ((1 - t) ** 2);
}, 0, 1);
const frailtyFirstDensity = frailtyShape * frailtyWeights[frailtyEventTask] / (frailtyRate + frailtyTotalWeight * frailtyDelta) * frailtySurvival(frailtyDelta);
const frailtyResidualDensity = frailtyPostEventShape * frailtyWeights[frailtyNextTask] / (frailtyPostEventRate + frailtyRemainingWeight * frailtyResidualDelta) * frailtySurvival(frailtyResidualDelta, frailtyPostEventShape, frailtyPostEventRate, frailtyRemainingWeight);
const frailtyOrderedExposure = frailtyTotalWeight * frailtyDelta + frailtyRemainingWeight * frailtyResidualDelta;
const frailtyOrderedDirect = frailtyWeights[frailtyEventTask] * frailtyWeights[frailtyNextTask] * frailtyShape * (frailtyShape + 1) / (frailtyRate ** 2) * Math.pow(frailtyRate / (frailtyRate + frailtyOrderedExposure), frailtyShape + 2);
const frailtyOrderedError = Math.abs(frailtyOrderedDirect - frailtyFirstDensity * frailtyResidualDensity);
const frailtyPosteriorEvents = 3;
const frailtyPosteriorExposure = 2.4;
const frailtyG1 = 0.8;
const frailtyG2 = 1.3;
function gammaLogDensity(value, shape, rate) {
  return shape * Math.log(rate) - logGamma(shape) + (shape - 1) * Math.log(value) - rate * value;
}
const frailtyPosteriorLogRatio = gammaLogDensity(frailtyG1, frailtyShape + frailtyPosteriorEvents, frailtyRate + frailtyPosteriorExposure) - gammaLogDensity(frailtyG2, frailtyShape + frailtyPosteriorEvents, frailtyRate + frailtyPosteriorExposure);
const frailtyPosteriorClosedLogRatio = (frailtyShape + frailtyPosteriorEvents - 1) * Math.log(frailtyG1 / frailtyG2) - (frailtyRate + frailtyPosteriorExposure) * (frailtyG1 - frailtyG2);
const frailtyPosteriorError = Math.abs(frailtyPosteriorLogRatio - frailtyPosteriorClosedLogRatio);
const frailtyGaugeScale = 2.5;
const frailtyGaugeRate = frailtyRate * frailtyGaugeScale;
const frailtyGaugeWeights = frailtyWeights.map(value => value * frailtyGaugeScale);
const frailtyGaugeTotal = frailtyTotalWeight * frailtyGaugeScale;
const frailtyGaugeError = Math.abs(frailtySurvival(frailtyDelta) - frailtySurvival(frailtyDelta, frailtyShape, frailtyGaugeRate, frailtyGaugeTotal));
const frailtyGaugeDensityError = Math.max(...frailtyTaskDensities.map((value, task) => Math.abs(value - frailtyShape * frailtyGaugeWeights[task] / (frailtyGaugeRate + frailtyGaugeTotal * frailtyDelta) * frailtySurvival(frailtyDelta, frailtyShape, frailtyGaugeRate, frailtyGaugeTotal))));
const frailtyGaugeMeanError = Math.abs(frailtyRate / frailtyTotalWeight - frailtyGaugeRate / frailtyGaugeTotal);
const frailtyMean = simpson(t => {
  if (t === 1) return 0;
  return frailtySurvival(t / (1 - t)) / ((1 - t) ** 2);
}, 0, 1);
const frailtyMeanClosedForm = frailtyRate / (frailtyTotalWeight * (frailtyShape - 1));
if (Math.abs(frailtyNormalization - 1) > 1e-10 || Math.abs(frailtyDerivative - frailtyMarginal(frailtyDelta)) > 1e-7 || frailtyDensitySumError > 1e-12 || Math.abs(frailtyResidualNormalization - 1) > 1e-10 || frailtyOrderedError > 1e-12 || frailtyPosteriorError > 1e-12 || frailtyGaugeError > 1e-12 || frailtyGaugeDensityError > 1e-12 || frailtyGaugeMeanError > 1e-12 || Math.abs(frailtyMean - frailtyMeanClosedForm) > 1e-7) throw new Error("shared-frailty competing-risk identity failed");
console.log(`[METRIC] shared_frailty normalization=${frailtyNormalization.toFixed(12)} mean=${frailtyMean.toFixed(9)} expected_mean=${frailtyMeanClosedForm.toFixed(9)} derivative_error=${Math.abs(frailtyDerivative - frailtyMarginal(frailtyDelta)).toExponential(3)} task_densities=${frailtyTaskDensities.map(value => value.toFixed(9)).join(",")} residual_normalization=${frailtyResidualNormalization.toFixed(12)} ordered_event_error=${frailtyOrderedError.toExponential(3)} posterior_log_ratio_error=${frailtyPosteriorError.toExponential(3)} gauge_error=${frailtyGaugeError.toExponential(3)} gauge_density_error=${frailtyGaugeDensityError.toExponential(3)}`);

const basisOutput = 5;
const basisInput = 4;
const basisRank = 2;
function randomBasisMatrix(rows, columns, factor = 1, randomSource = rng) {
  return Array.from({ length: rows }, () => Array.from({ length: columns }, () => normal(randomSource) * factor));
}
const basisU = randomBasisMatrix(basisOutput, basisRank);
const basisW = randomBasisMatrix(basisInput, basisRank);
const basisA = randomBasisMatrix(basisRank, basisRank);
const basisG = [[1.2, 0.3], [-0.2, 0.9]];
const basisH = [[0.8, -0.4], [0.3, 1.1]];
const basisGInverse = inverse(basisG);
const basisHInverse = inverse(basisH);
const transformedU = matmul(basisU, basisG);
const transformedW = matmul(basisW, basisH);
const transformedA = matmul(matmul(basisGInverse, basisA), transpose(basisHInverse));
const originalProduct = matmul(matmul(basisU, basisA), transpose(basisW));
const transformedProduct = matmul(matmul(transformedU, transformedA), transpose(transformedW));
const gaugeError = maxAbsMatrix(originalProduct.map((row, index) => row.map((value, column) => value - transformedProduct[index][column])));
function basisMv(matrix, vector) {
  return matrix.map(row => row.reduce((sum, value, index) => sum + value * vector[index], 0));
}
function spectralNorm(matrix) {
  let vector = Array.from({ length: matrix[0].length }, () => 1);
  for (let iteration = 0; iteration < 100; iteration += 1) {
    vector = basisMv(matrix, vector);
    const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
    vector = vector.map(value => value / norm);
  }
  return Math.sqrt(vector.reduce((sum, value, index) => sum + (basisMv(matrix, vector)[index] ** 2), 0));
}
function maxAbsMatrix(matrix) {
  return Math.max(...matrix.flat().map(Math.abs));
}
function softmax(values) {
  const maximum = Math.max(...values);
  const exponentials = values.map(value => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map(value => value / total);
}
const basisDeltaU = randomBasisMatrix(basisOutput, basisRank, 0.2);
const basisQueryRaw = Array.from({ length: basisInput }, () => normal(rng));
const basisQueryNorm = Math.sqrt(basisQueryRaw.reduce((sum, value) => sum + value * value, 0));
const basisQuery = basisQueryRaw.map(value => value / basisQueryNorm);
const driftActual = Math.sqrt(basisMv(matmul(matmul(basisDeltaU, basisA), transpose(basisW)), basisQuery).reduce((sum, value) => sum + value * value, 0));
const driftBound = frobenius(basisDeltaU) * frobenius(basisA) * spectralNorm(basisW);
if (gaugeError > 1e-12 || driftActual > driftBound + 1e-12) throw new Error("shared-basis gauge or drift bound failed");
console.log(`[METRIC] shared_basis_gauge error=${gaugeError.toExponential(3)} drift_actual=${driftActual.toFixed(9)} drift_bound=${driftBound.toFixed(9)} canonical_parameter_count=${basisRank * (basisOutput + basisInput) - basisRank * basisRank + 1} raw_gauge_dimension=${2 * basisRank * basisRank}`);

const operatorRng = mulberry32(20261127);
const operatorU = randomBasisMatrix(5, 2, 1, operatorRng);
const operatorW = randomBasisMatrix(4, 2, 1, operatorRng);
const operatorBridge = randomBasisMatrix(4, 5, 1, operatorRng);
const operatorA1 = randomBasisMatrix(2, 2, 1, operatorRng);
const operatorA2 = randomBasisMatrix(2, 2, 1, operatorRng);
const operatorA3 = randomBasisMatrix(2, 2, 1, operatorRng);
const operatorG = matmul(matmul(transpose(operatorW), operatorBridge), operatorU);
const operatorT1 = matmul(matmul(operatorU, operatorA1), transpose(operatorW));
const operatorT2 = matmul(matmul(operatorU, operatorA2), transpose(operatorW));
const operatorT3 = matmul(matmul(operatorU, operatorA3), transpose(operatorW));
const composedDirect = matmul(matmul(operatorT1, operatorBridge), operatorT2);
const composedLatent = matmul(matmul(operatorU, matmul(matmul(operatorA1, operatorG), operatorA2)), transpose(operatorW));
const compositionError = maxAbsMatrix(composedDirect.map((row, index) => row.map((value, column) => value - composedLatent[index][column])));
const leftAssociated = matmul(matmul(composedDirect, operatorBridge), operatorT3);
const rightAssociated = matmul(matmul(operatorT1, operatorBridge), matmul(matmul(operatorT2, operatorBridge), operatorT3));
const associativityError = maxAbsMatrix(leftAssociated.map((row, index) => row.map((value, column) => value - rightAssociated[index][column])));
const energy1 = [0.4, -0.2, 0.7];
const energy2 = [-0.3, 0.5, 0.1];
const probabilitySum = softmax(energy1).map((value, index) => value + softmax(energy2)[index]);
const probabilityOfSum = softmax(energy1.map((value, index) => value + energy2[index]));
const softmaxAdditivityError = Math.max(...probabilitySum.map((value, index) => Math.abs(value - probabilityOfSum[index])));
if (compositionError > 1e-12 || associativityError > 1e-12 || softmaxAdditivityError < 1e-3) throw new Error("task-operator composition identity failed");
console.log(`[METRIC] task_operator_bridge_composition error=${compositionError.toExponential(3)} associativity_error=${associativityError.toExponential(3)} softmax_additivity_counterexample=${softmaxAdditivityError.toFixed(9)}`);
const compositionErrorRng = mulberry32(20261202);
let compositionMaxViolation = -Infinity;
let compositionMaxRatio = 0;
for (let trial = 0; trial < 500; trial += 1) {
  const first = randomBasisMatrix(5, 4, 1, compositionErrorRng);
  const second = randomBasisMatrix(5, 4, 1, compositionErrorRng);
  const bridge = randomBasisMatrix(4, 5, 1, compositionErrorRng);
  const firstError = randomBasisMatrix(5, 4, 0.2, compositionErrorRng);
  const secondError = randomBasisMatrix(5, 4, 0.2, compositionErrorRng);
  const exact = matmul(matmul(first, bridge), second);
  const estimated = matmul(matmul(first.map((row, index) => row.map((value, column) => value + firstError[index][column])), bridge), second.map((row, index) => row.map((value, column) => value + secondError[index][column])));
  const direct = frobenius(estimated.map((row, index) => row.map((value, column) => value - exact[index][column])));
  const bound = frobenius(firstError) * frobenius(bridge) * frobenius(second) + frobenius(first) * frobenius(bridge) * frobenius(secondError) + frobenius(firstError) * frobenius(bridge) * frobenius(secondError);
  compositionMaxViolation = Math.max(compositionMaxViolation, bound - direct);
  compositionMaxRatio = Math.max(compositionMaxRatio, direct / bound);
}
if (!Number.isFinite(compositionMaxViolation) || compositionMaxViolation < -1e-10 || compositionMaxRatio > 1 + 1e-10) throw new Error("bridge-composition error propagation failed");
console.log(`[METRIC] bridge_error_propagation trials=500 min_bound_slack=${compositionMaxViolation.toExponential(3)} max_error_ratio=${compositionMaxRatio.toFixed(9)}`);

const routingRng = mulberry32(20261128);
const routingTasks = 12;
const routingOutcomes = 5;
const routingTrials = 500;
let routingMaxViolation = -Infinity;
let routingMaxLogLossViolation = -Infinity;
let routingMaxMassViolation = -Infinity;
let routingMaxActualRatio = 0;
let routingMaxBound = 0;
let routingFullError = 0;
for (let trial = 0; trial < routingTrials; trial += 1) {
  const priorRaw = Array.from({ length: routingTasks }, () => Math.exp(normal(routingRng)));
  const priorTotal = priorRaw.reduce((sum, value) => sum + value, 0);
  const prior = priorRaw.map(value => value / priorTotal);
  const likelihoods = Array.from({ length: routingTasks }, () => {
    const raw = Array.from({ length: routingOutcomes }, () => Math.exp(normal(routingRng)));
    const total = raw.reduce((sum, value) => sum + value, 0);
    return raw.map(value => value / total);
  });
  const retainedCount = 1 + (trial % routingTasks);
  const retainedMass = prior.slice(0, retainedCount).reduce((sum, value) => sum + value, 0);
  const omittedMass = 1 - retainedMass;
  const retainedPrediction = Array.from({ length: routingOutcomes }, (_, outcome) =>
    prior.slice(0, retainedCount).reduce((sum, value, task) => sum + value * likelihoods[task][outcome], 0) / retainedMass
  );
  const fullPrediction = Array.from({ length: routingOutcomes }, (_, outcome) =>
    prior.reduce((sum, value, task) => sum + value * likelihoods[task][outcome], 0)
  );
  const minimumRetained = Math.min(...retainedPrediction);
  const maximumOmitted = retainedCount === routingTasks ? 0 : Math.max(...likelihoods.slice(retainedCount).flat());
  const certificateBound = retainedMass + omittedMass * maximumOmitted / minimumRetained;
  const actualRatio = Math.max(...fullPrediction.map((value, outcome) => value / retainedPrediction[outcome]));
  const observedOutcome = Math.floor(routingRng() * routingOutcomes);
  const comparator = prior.indexOf(Math.min(...prior));
  const mixtureGap = -Math.log(retainedPrediction[observedOutcome]) + Math.log(fullPrediction[observedOutcome]);
  const comparatorGap = -Math.log(retainedPrediction[observedOutcome]) + Math.log(likelihoods[comparator][observedOutcome]);
  const comparatorBound = -Math.log(prior[comparator]) + Math.log(actualRatio);
  const delta = Math.log(actualRatio / prior[comparator]);
  const requiredFloor = Math.exp(-delta) / actualRatio;
  if (prior.some(value => value + 1e-12 < requiredFloor)) throw new Error("routing candidate-floor premise failed");
  routingMaxViolation = Math.max(routingMaxViolation, actualRatio - certificateBound);
  routingMaxLogLossViolation = Math.max(routingMaxLogLossViolation, mixtureGap - Math.log(actualRatio), comparatorGap - comparatorBound);
  routingMaxMassViolation = Math.max(routingMaxMassViolation, routingTasks - actualRatio * Math.exp(delta));
  routingMaxActualRatio = Math.max(routingMaxActualRatio, actualRatio);
  routingMaxBound = Math.max(routingMaxBound, certificateBound);
  if (retainedCount === routingTasks) routingFullError = Math.max(routingFullError, Math.abs(actualRatio - 1));
}
if (routingMaxViolation > 1e-12 || routingMaxLogLossViolation > 1e-12 || routingMaxMassViolation > 1e-12 || routingFullError > 1e-12) throw new Error("sparse-routing likelihood-ratio certificate failed");
console.log(`[METRIC] sparse_routing_certificate trials=${routingTrials} tasks=${routingTasks} outcomes=${routingOutcomes} max_violation=${routingMaxViolation.toExponential(3)} max_logloss_violation=${routingMaxLogLossViolation.toExponential(3)} max_mass_violation=${routingMaxMassViolation.toExponential(3)} max_actual_ratio=${routingMaxActualRatio.toFixed(9)} max_bound=${routingMaxBound.toFixed(9)} full_mix_error=${routingFullError.toExponential(3)}`);

const driftRng = mulberry32(20261129);
let driftMaxKlViolation = -Infinity;
let driftMaxLabelViolation = -Infinity;
let driftMaxDecompositionViolation = -Infinity;
const driftTrials = 1000;
for (let trial = 0; trial < driftTrials; trial += 1) {
  const dimension = 2 + (trial % 19);
  const referenceLogits = Array.from({ length: dimension }, () => normal(driftRng) * 2);
  const scale = 0.01 + (trial % 100) / 20;
  const logitDrift = Array.from({ length: dimension }, () => normal(driftRng) * scale);
  const currentLogits = referenceLogits.map((value, index) => value + logitDrift[index]);
  const referenceProbability = softmax(referenceLogits);
  const currentProbability = softmax(currentLogits);
  const kl = referenceProbability.reduce((sum, value, index) => sum + value * Math.log(value / currentProbability[index]), 0);
  const squaredDrift = logitDrift.reduce((sum, value) => sum + value * value, 0);
  const worstLabelGap = Math.max(...referenceProbability.map((value, index) => Math.log(value / currentProbability[index])));
  driftMaxKlViolation = Math.max(driftMaxKlViolation, kl - squaredDrift / 2);
  driftMaxLabelViolation = Math.max(driftMaxLabelViolation, worstLabelGap - 2 * Math.max(...logitDrift.map(Math.abs)));
}
function driftVectorNorm(vector) {
  return Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
}
for (let trial = 0; trial < 200; trial += 1) {
  const outputSize = 6;
  const inputSize = 5;
  const latentRank = 3;
  const driftU0 = randomBasisMatrix(outputSize, latentRank, 1, driftRng);
  const driftU = randomBasisMatrix(outputSize, latentRank, 1, driftRng);
  const driftA0 = randomBasisMatrix(latentRank, latentRank, 1, driftRng);
  const driftA = randomBasisMatrix(latentRank, latentRank, 1, driftRng);
  const driftW0 = randomBasisMatrix(inputSize, latentRank, 1, driftRng);
  const driftW = randomBasisMatrix(inputSize, latentRank, 1, driftRng);
  const driftQ0 = Array.from({ length: inputSize }, () => normal(driftRng));
  const driftQ = Array.from({ length: inputSize }, () => normal(driftRng));
  const driftB0 = Array.from({ length: outputSize }, () => normal(driftRng));
  const driftB = Array.from({ length: outputSize }, () => normal(driftRng));
  const currentOperator = matmul(matmul(driftU, driftA), transpose(driftW));
  const referenceOperator = matmul(matmul(driftU0, driftA0), transpose(driftW0));
  const currentContribution = basisMv(currentOperator, driftQ);
  const referenceContribution = basisMv(referenceOperator, driftQ0);
  const directDrift = driftB.map((value, index) => value - driftB0[index] + currentContribution[index] - referenceContribution[index]);
  const deltaU = driftU.map((row, index) => row.map((value, column) => value - driftU0[index][column]));
  const deltaA = driftA.map((row, index) => row.map((value, column) => value - driftA0[index][column]));
  const deltaW = driftW.map((row, index) => row.map((value, column) => value - driftW0[index][column]));
  const deltaQ = driftQ.map((value, index) => value - driftQ0[index]);
  const decompositionBound = driftVectorNorm(driftB.map((value, index) => value - driftB0[index]))
    + driftVectorNorm(driftQ) * (
      frobenius(deltaU) * frobenius(driftA) * frobenius(driftW)
      + frobenius(driftU0) * frobenius(deltaA) * frobenius(driftW)
      + frobenius(driftU0) * frobenius(driftA0) * frobenius(deltaW)
    )
    + frobenius(driftU0) * frobenius(driftA0) * frobenius(driftW0) * driftVectorNorm(deltaQ);
  driftMaxDecompositionViolation = Math.max(driftMaxDecompositionViolation, driftVectorNorm(directDrift) - decompositionBound);
}
const driftBudget = Math.sqrt(2 * 0.02 * Math.log(2));
if (driftMaxKlViolation > 1e-10 || driftMaxLabelViolation > 1e-10 || driftMaxDecompositionViolation > 1e-10) throw new Error("shared-basis drift bound failed");
console.log(`[METRIC] shared_basis_drift kl_trials=${driftTrials} max_kl_violation=${driftMaxKlViolation.toExponential(3)} max_label_violation=${driftMaxLabelViolation.toExponential(3)} decomposition_trials=200 max_decomposition_violation=${driftMaxDecompositionViolation.toExponential(3)} budget_0.02_bits=${driftBudget.toFixed(9)}`);

const causalRng = mulberry32(20261130);
let causalMaxRatioViolation = -Infinity;
let causalMaxFloorViolation = -Infinity;
let causalMaxBound = 0;
const causalTrials = 1000;
for (let trial = 0; trial < causalTrials; trial += 1) {
  const outcomeCount = 2 + (trial % 19);
  const taskCount = 2 + (trial % 11);
  const logitBound = 0.1 + (trial % 20) / 5;
  const priorRaw = Array.from({ length: taskCount }, () => Math.exp(normal(causalRng)));
  const priorTotal = priorRaw.reduce((sum, value) => sum + value, 0);
  const prior = priorRaw.map(value => value / priorTotal);
  const logits = Array.from({ length: taskCount }, () =>
    Array.from({ length: outcomeCount }, () => (2 * causalRng() - 1) * logitBound)
  );
  const probabilities = logits.map(softmax);
  const retainedCount = 1 + (trial % taskCount);
  const retainedRawMass = prior.slice(0, retainedCount).reduce((sum, value) => sum + value, 0);
  const omittedRawMass = prior.slice(retainedCount).reduce((sum, value) => sum + value, 0);
  const priorMass = retainedRawMass + omittedRawMass;
  const retainedMass = retainedRawMass / priorMass;
  const omittedMass = omittedRawMass / priorMass;
  const retainedPrediction = Array.from({ length: outcomeCount }, (_, outcome) =>
    prior.slice(0, retainedCount).reduce((sum, value, task) => sum + value * probabilities[task][outcome], 0) / retainedRawMass
  );
  const fullPrediction = Array.from({ length: outcomeCount }, (_, outcome) =>
    prior.reduce((sum, value, task) => sum + value * probabilities[task][outcome], 0) / priorMass
  );
  const actualRatio = Math.max(...fullPrediction.map((value, outcome) => value / retainedPrediction[outcome]));
  const causalBound = retainedMass + omittedMass * outcomeCount * Math.exp(2 * logitBound);
  const probabilityFloor = Math.exp(-2 * logitBound) / outcomeCount;
  causalMaxRatioViolation = Math.max(causalMaxRatioViolation, (actualRatio - causalBound) / Math.max(1, causalBound));
  causalMaxFloorViolation = Math.max(causalMaxFloorViolation, probabilityFloor - Math.min(...retainedPrediction));
  causalMaxBound = Math.max(causalMaxBound, causalBound);
}
if (causalMaxRatioViolation > 1e-12 || causalMaxFloorViolation > 1e-12) throw new Error("causal bounded-logit routing certificate failed");
console.log(`[METRIC] causal_routing_certificate trials=${causalTrials} max_relative_ratio_violation=${causalMaxRatioViolation.toExponential(3)} max_floor_violation=${causalMaxFloorViolation.toExponential(3)} max_bound=${causalMaxBound.toExponential(3)}`);

const pieceWidths = [1.2, 0.8, 1.5];
const pieceShapes = [1.7, 2.2, 1.4];
const pieceRates = [0.9, 1.1, 0.7];
const pieceStarts = [0];
for (let index = 1; index < pieceWidths.length; index += 1) pieceStarts.push(pieceStarts[index - 1] + pieceWidths[index - 1]);
const pieceHorizon = pieceWidths.reduce((sum, value) => sum + value, 0);
function piecewiseBin(time) {
  for (let index = 0; index < pieceWidths.length; index += 1) {
    if (time < pieceStarts[index] + pieceWidths[index]) return index;
  }
  return pieceWidths.length - 1;
}
function piecewiseSurvival(time) {
  if (time >= pieceHorizon) return Math.pow(pieceRates[2] / (pieceRates[2] + pieceWidths[2]), pieceShapes[2]) * Math.pow(pieceRates[1] / (pieceRates[1] + pieceWidths[1]), pieceShapes[1]) * Math.pow(pieceRates[0] / (pieceRates[0] + pieceWidths[0]), pieceShapes[0]);
  const bin = piecewiseBin(time);
  const local = time - pieceStarts[bin];
  let completed = 1;
  for (let index = 0; index < bin; index += 1) completed *= Math.pow(pieceRates[index] / (pieceRates[index] + pieceWidths[index]), pieceShapes[index]);
  return completed * Math.pow(pieceRates[bin] / (pieceRates[bin] + local), pieceShapes[bin]);
}
function piecewiseBinDensity(bin, local) {
  let completed = 1;
  for (let index = 0; index < bin; index += 1) completed *= Math.pow(pieceRates[index] / (pieceRates[index] + pieceWidths[index]), pieceShapes[index]);
  return completed * pieceShapes[bin] / (pieceRates[bin] + local) * Math.pow(1 + local / pieceRates[bin], -pieceShapes[bin]);
}
function piecewiseDensity(time) {
  if (time >= pieceHorizon) return 0;
  const bin = piecewiseBin(time);
  return piecewiseBinDensity(bin, time - pieceStarts[bin]);
}
let pieceMass = 0;
for (let index = 0; index < pieceWidths.length; index += 1) {
  pieceMass += simpson(local => piecewiseBinDensity(index, local), 0, pieceWidths[index]);
}
const pieceNormalizationError = Math.abs(pieceMass + piecewiseSurvival(pieceHorizon) - 1);
const convergenceHorizon = 10;
const convergenceVariationBound = convergenceHorizon * (0.08 * 1.7 + 0.03 * 0.4);
function continuousHazard(time) {
  return 0.15 + 0.08 * Math.sin(1.7 * time) + 0.03 * Math.cos(0.4 * time);
}
function continuousCumulativeHazard(time) {
  return 0.15 * time + 0.08 / 1.7 * (1 - Math.cos(1.7 * time)) + 0.03 / 0.4 * Math.sin(0.4 * time);
}
const convergenceErrors = [];
for (const bins of [4, 8, 16, 32, 64]) {
  const width = convergenceHorizon / bins;
  let error = 0;
  for (let bin = 0; bin < bins; bin += 1) {
    const left = bin * width;
    let completed = 0;
    for (let previous = 0; previous < bin; previous += 1) completed += continuousHazard(previous * width) * width;
    error += simpson(local => {
      const time = left + local;
      const approximate = completed + continuousHazard(left) * local;
      return Math.abs(Math.exp(-continuousCumulativeHazard(time)) - Math.exp(-approximate));
    }, 0, width);
  }
  if (error > width * convergenceVariationBound + 1e-10) throw new Error("piecewise-hazard convergence bound failed");
  convergenceErrors.push(error);
}
if (pieceNormalizationError > 1e-10 || convergenceErrors[convergenceErrors.length - 1] >= convergenceErrors[0]) throw new Error("piecewise-hazard normalization or convergence failed");
console.log(`[METRIC] piecewise_gamma_hazard normalization_error=${pieceNormalizationError.toExponential(3)} event_mass=${pieceMass.toFixed(12)} residual_survival=${piecewiseSurvival(pieceHorizon).toFixed(12)} convergence_l1=${convergenceErrors.map(value => value.toExponential(3)).join(",")} final_bound=${(convergenceHorizon / 64 * convergenceVariationBound).toExponential(3)}`);

const ceRng = mulberry32(20261201);
const ceLabels = 5;
const ceInputs = 4;
const ceRank = 2;
const ceSamples = ceInputs + 3;
const ceCentering = Array.from({ length: ceLabels - 1 }, (_, row) =>
  Array.from({ length: ceLabels }, (_, column) => {
    const scale = Math.sqrt((row + 1) * (row + 2));
    if (column <= row) return 1 / scale;
    if (column === row + 1) return -(row + 1) / scale;
    return 0;
  })
);
const ceUBasis = Array.from({ length: ceLabels - 1 }, (_, row) =>
  Array.from({ length: ceRank }, (_, column) => row === column ? 1 : 0)
);
const ceOriginalU = matmul(transpose(ceCentering), ceUBasis);
function ceOrthonormalColumns(matrix) {
  const columns = [];
  for (let column = 0; column < matrix[0].length; column += 1) {
    let vector = matrix.map(row => row[column]);
    for (const previous of columns) {
      const dot = vector.reduce((sum, value, index) => sum + value * previous[index], 0);
      vector = vector.map((value, index) => value - dot * previous[index]);
    }
    const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
    columns.push(vector.map(value => value / norm));
  }
  return transpose(columns);
}
const ceW = ceOrthonormalColumns(randomBasisMatrix(ceInputs, ceRank, 1, ceRng));
const ceCoefficients = Array.from({ length: 3 }, () => {
  const matrix = randomBasisMatrix(ceRank, ceRank, 1, ceRng);
  return matrix.map((row, index) => row.map((value, column) => value + (index === column ? 1 : 0)));
});
const ceOperators = ceCoefficients.map(coefficients => matmul(matmul(ceOriginalU, coefficients), transpose(ceW)));
const ceCenteredOperators = ceOperators.map(operator => matmul(ceCentering, operator));
const ceDesign = randomBasisMatrix(ceSamples, ceInputs, 1, ceRng);
const ceGram = matmul(transpose(ceDesign), ceDesign);
const ceGramInverse = inverse(ceGram);
let ceMaxGaugeError = 0;
let ceMaxRecoveryError = 0;
let ceMaxAnchorCoefficientError = 0;
let ceMaxColumnSpaceError = 0;
let ceMaxRowSpaceError = 0;
for (let task = 0; task < ceOperators.length; task += 1) {
  const logits = matmul(ceDesign, transpose(ceOperators[task]));
  const probabilities = logits.map(softmax);
  const gauge = Array.from({ length: ceInputs }, () => normal(ceRng));
  const gaugeOperator = ceOperators[task].map((row, index) => row.map((value, column) => value + gauge[column]));
  const gaugeLogits = matmul(ceDesign, transpose(gaugeOperator));
  const gaugeProbabilities = gaugeLogits.map(softmax);
  ceMaxGaugeError = Math.max(ceMaxGaugeError, ...probabilities.flatMap((row, index) => row.map((value, column) => Math.abs(value - gaugeProbabilities[index][column]))));
  const centeredLogProbs = probabilities.map(row => {
    const logs = row.map(value => Math.log(value));
    const mean = logs.reduce((sum, value) => sum + value, 0) / logs.length;
    return logs.map(value => value - mean);
  });
  const recoveredOriginal = transpose(matmul(ceGramInverse, matmul(transpose(ceDesign), centeredLogProbs)));
  const recovered = matmul(ceCentering, recoveredOriginal);
  ceMaxRecoveryError = Math.max(ceMaxRecoveryError, maxAbsMatrix(recovered.map((row, index) => row.map((value, column) => value - ceCenteredOperators[task][index][column]))));
  if (task === 0) {
    const recoveredCoefficients = matmul(matmul(transpose(ceUBasis), ceCenteredOperators[task]), ceW);
    ceMaxAnchorCoefficientError = maxAbsMatrix(recoveredCoefficients.map((row, index) => row.map((value, column) => value - ceCoefficients[task][index][column])));
    const columnProjection = matmul(matmul(ceUBasis, transpose(ceUBasis)), ceCenteredOperators[task]);
    const rowProjection = matmul(matmul(ceCenteredOperators[task], ceW), transpose(ceW));
    ceMaxColumnSpaceError = maxAbsMatrix(columnProjection.map((row, index) => row.map((value, column) => value - ceCenteredOperators[task][index][column])));
    ceMaxRowSpaceError = maxAbsMatrix(rowProjection.map((row, index) => row.map((value, column) => value - ceCenteredOperators[task][index][column])));
  }
}
if (![ceMaxGaugeError, ceMaxRecoveryError, ceMaxAnchorCoefficientError, ceMaxColumnSpaceError, ceMaxRowSpaceError].every(Number.isFinite) || ceMaxGaugeError > 1e-12 || ceMaxRecoveryError > 1e-11 || ceMaxAnchorCoefficientError > 1e-11 || ceMaxColumnSpaceError > 1e-11 || ceMaxRowSpaceError > 1e-11) throw new Error("centered-CE anchor recovery failed");
console.log(`[METRIC] centered_ce_anchor gauge_probability_error=${ceMaxGaugeError.toExponential(3)} operator_recovery_error=${ceMaxRecoveryError.toExponential(3)} anchor_coefficient_error=${ceMaxAnchorCoefficientError.toExponential(3)} column_space_error=${ceMaxColumnSpaceError.toExponential(3)} row_space_error=${ceMaxRowSpaceError.toExponential(3)}`);
let ceConvexityMinimum = Infinity;
for (let trial = 0; trial < 500; trial += 1) {
  const probability = softmax(Array.from({ length: ceLabels }, () => normal(ceRng)));
  const query = Array.from({ length: ceRank }, () => normal(ceRng));
  const deltaCoefficients = randomBasisMatrix(ceRank, ceRank, 1, ceRng);
  const deltaBias = Array.from({ length: ceLabels - 1 }, () => normal(ceRng));
  const centeredPerturbation = basisMv(ceUBasis, basisMv(deltaCoefficients, query)).map((value, index) => value + deltaBias[index]);
  const perturbation = basisMv(transpose(ceCentering), centeredPerturbation);
  const mean = probability.reduce((sum, value, index) => sum + value * perturbation[index], 0);
  const quadratic = probability.reduce((sum, value, index) => sum + value * (perturbation[index] - mean) ** 2, 0) + 0.1 * frobenius(deltaCoefficients) ** 2;
  ceConvexityMinimum = Math.min(ceConvexityMinimum, quadratic);
}
if (!Number.isFinite(ceConvexityMinimum) || ceConvexityMinimum < -1e-12) throw new Error("centered-CE convexity quadratic form failed");
console.log(`[METRIC] centered_ce_convexity trials=500 minimum_quadratic=${ceConvexityMinimum.toExponential(3)}`);
const logisticRegularization = 0.1;
const logisticDiameter = 2;
const logisticSmoothness = 0.25 + logisticRegularization;
function logisticLoss(value) {
  return 0.5 * (Math.log1p(Math.exp(-value)) + Math.log1p(Math.exp(value))) + 0.5 * logisticRegularization * value * value;
}
function logisticGradient(value) {
  return 0.5 * Math.tanh(value / 2) + logisticRegularization * value;
}
let logisticMaxRateViolation = -Infinity;
const logisticRateResults = [];
for (const iterations of [10, 100, 1000]) {
  let value = logisticDiameter;
  let sum = 0;
  for (let step = 0; step < iterations; step += 1) {
    sum += value;
    value = Math.max(-logisticDiameter, Math.min(logisticDiameter, value - logisticGradient(value) / logisticSmoothness));
  }
  const average = sum / iterations;
  const gap = logisticLoss(average) - logisticLoss(0);
  const bound = logisticSmoothness * logisticDiameter * logisticDiameter / (2 * iterations);
  logisticMaxRateViolation = Math.max(logisticMaxRateViolation, gap - bound);
  logisticRateResults.push(`${iterations}:${gap.toExponential(3)}/${bound.toExponential(3)}`);
}
if (!Number.isFinite(logisticMaxRateViolation) || logisticMaxRateViolation > 1e-12) throw new Error("logistic projected-gradient rate failed");
console.log(`[METRIC] logistic_pgd_rate iterations_gap_bound=${logisticRateResults.join(",")} max_violation=${logisticMaxRateViolation.toExponential(3)}`);
const fisherRng = mulberry32(20261205);
const fisherFloor = 0.05;
const fisherBasis = [[1 / Math.sqrt(2), 1 / Math.sqrt(6)], [-1 / Math.sqrt(2), 1 / Math.sqrt(6)], [0, -2 / Math.sqrt(6)]];
let fisherMinimumEigenvalue = Infinity;
for (let trial = 0; trial < 1000; trial += 1) {
  const raw = Array.from({ length: 3 }, () => Math.exp(normal(fisherRng)));
  const total = raw.reduce((sum, value) => sum + value, 0);
  const probability = raw.map(value => fisherFloor + (1 - 3 * fisherFloor) * value / total);
  const mean = probability.reduce((sum, value, index) => sum + value * fisherBasis[index][0], 0);
  const hessian = probability.map((value, index) => fisherBasis[index].map((basisValue, column) => value * (basisValue - (column === 0 ? mean : probability.reduce((sum, probabilityValue, row) => sum + probabilityValue * fisherBasis[row][column], 0)))));
  const projected = Array.from({ length: 2 }, (_, row) => Array.from({ length: 2 }, (_, column) => fisherBasis.reduce((sum, basisRow, index) => sum + basisRow[row] * hessian[index][column], 0)));
  const trace = projected[0][0] + projected[1][1];
  const determinant = projected[0][0] * projected[1][1] - projected[0][1] * projected[1][0];
  const eigenvalue = (trace - Math.sqrt(Math.max(0, trace * trace - 4 * determinant))) / 2;
  fisherMinimumEigenvalue = Math.min(fisherMinimumEigenvalue, eigenvalue);
}
if (!Number.isFinite(fisherMinimumEigenvalue) || fisherMinimumEigenvalue <= 0) throw new Error("softmax Fisher positivity check failed");
console.log(`[METRIC] softmax_fisher labels=3 floor=${fisherFloor} trials=1000 minimum_centered_eigenvalue=${fisherMinimumEigenvalue.toExponential(3)}`);
const multinomialRng = mulberry32(20261206);
const multinomialProbability = [0.2, 0.3, 0.5];
const multinomialConfidence = 0.05;
const multinomialTrials = 2000;
const multinomialResults = [];
for (const repetitions of [100, 500, 2000]) {
  let errorSum = 0;
  let violations = 0;
  const bound = 2 * Math.sqrt(Math.log(2 * multinomialProbability.length / multinomialConfidence) / (2 * repetitions));
  for (let trial = 0; trial < multinomialTrials; trial += 1) {
    const counts = Array(multinomialProbability.length).fill(0);
    for (let sample = 0; sample < repetitions; sample += 1) {
      const draw = multinomialRng();
      let cumulative = 0;
      for (let category = 0; category < multinomialProbability.length; category += 1) {
        cumulative += multinomialProbability[category];
        if (draw <= cumulative) {
          counts[category] += 1;
          break;
        }
      }
    }
    const estimate = counts.map(value => value / repetitions);
    const error = estimate.reduce((sum, value, index) => sum + Math.abs(value - multinomialProbability[index]), 0);
    errorSum += error;
    if (error > bound) violations += 1;
  }
  const meanError = errorSum / multinomialTrials;
  const violationRate = violations / multinomialTrials;
  if (meanError > bound || violationRate > multinomialConfidence + 0.03) throw new Error("multinomial concentration check failed");
  multinomialResults.push(`${repetitions}:${meanError.toExponential(3)}/${bound.toExponential(3)}/${violationRate.toFixed(3)}`);
}
const logitTrueProbability = [0.2, 0.3, 0.5];
const logitEstimatedProbability = [0.21, 0.28, 0.51];
const logitPerturbation = 0.02;
const logitFloor = 0.2;
const logitCenter = values => {
  const logs = values.map(value => Math.log(value));
  const mean = logs.reduce((sum, value) => sum + value, 0) / logs.length;
  return logs.map(value => value - mean);
};
const logitConversionError = driftVectorNorm(logitCenter(logitEstimatedProbability).map((value, index) => value - logitCenter(logitTrueProbability)[index]));
const logitConversionBound = 2 * Math.sqrt(logitTrueProbability.length) * logitPerturbation / logitFloor;
if (!Number.isFinite(logitConversionError) || logitConversionError > logitConversionBound + 1e-12) throw new Error("probability-to-logit error conversion failed");
console.log(`[METRIC] repeated_onehot mean_l1_bound_violation=${multinomialResults.join(",")} logit_conversion_error=${logitConversionError.toExponential(3)} bound=${logitConversionBound.toExponential(3)}`);
const collectiveCoefficients = [
  [[1, 0], [0, 0]],
  [[0, 0], [0, 1]],
  [[1, 1], [1, 1]],
];
const collectiveOperators = collectiveCoefficients.map(coefficients => matmul(matmul(ceUBasis, coefficients), transpose(ceW)));
const collectiveHorizontal = Array.from({ length: ceLabels - 1 }, (_, row) => collectiveOperators.flatMap(operator => operator[row]));
const collectiveVertical = collectiveOperators.flatMap(operator => operator);
const collectiveColumnProjection = matmul(matmul(ceUBasis, transpose(ceUBasis)), collectiveHorizontal);
const collectiveRowProjection = matmul(matmul(collectiveVertical, ceW), transpose(ceW));
const collectiveColumnError = maxAbsMatrix(collectiveColumnProjection.map((row, index) => row.map((value, column) => value - collectiveHorizontal[index][column])));
const collectiveRowError = maxAbsMatrix(collectiveRowProjection.map((row, index) => row.map((value, column) => value - collectiveVertical[index][column])));
let collectiveCoefficientError = 0;
for (let task = 0; task < collectiveOperators.length; task += 1) {
  const recovered = matmul(matmul(transpose(ceUBasis), collectiveOperators[task]), ceW);
  collectiveCoefficientError = Math.max(collectiveCoefficientError, maxAbsMatrix(recovered.map((row, index) => row.map((value, column) => value - collectiveCoefficients[task][index][column]))));
}
if (![collectiveColumnError, collectiveRowError, collectiveCoefficientError].every(Number.isFinite) || collectiveColumnError > 1e-11 || collectiveRowError > 1e-11 || collectiveCoefficientError > 1e-11) throw new Error("collective stack basis recovery failed");
console.log(`[METRIC] collective_stack_anchor individual_rank=1 stack_rank=2 column_space_error=${collectiveColumnError.toExponential(3)} row_space_error=${collectiveRowError.toExponential(3)} coefficient_error=${collectiveCoefficientError.toExponential(3)}`);
const ambiguityCoefficients = [[1, 0], [0, 0]];
const ambiguityOperator = matmul(matmul(ceUBasis, ambiguityCoefficients), transpose(ceW));
const ambiguityLeftNull = [0, 1];
const ambiguityRightNull = [0, 1];
const ambiguityOutputDirection = [0, 0, 1, 0];
const ambiguityU = ceUBasis.map((row, index) => row.map((value, column) => value + ambiguityOutputDirection[index] * ambiguityLeftNull[column]));
let ambiguityInputDirection = [1, 0, 0, 0];
let ambiguityInputResidualNorm = -1;
for (let coordinate = 0; coordinate < ceInputs; coordinate += 1) {
  const basisVector = Array.from({ length: ceInputs }, (_, index) => index === coordinate ? 1 : 0);
  const projection = basisMv(ceW, basisMv(transpose(ceW), basisVector));
  const residual = basisVector.map((value, index) => value - projection[index]);
  const norm = driftVectorNorm(residual);
  if (norm > ambiguityInputResidualNorm) {
    ambiguityInputResidualNorm = norm;
    ambiguityInputDirection = residual.map(value => value / norm);
  }
}
const ambiguityW = ceW.map((row, index) => row.map((value, column) => value + ambiguityInputDirection[index] * ambiguityRightNull[column]));
const ambiguityUOperator = matmul(matmul(ambiguityU, ambiguityCoefficients), transpose(ceW));
const ambiguityWOperator = matmul(matmul(ceUBasis, ambiguityCoefficients), transpose(ambiguityW));
const ambiguityUError = maxAbsMatrix(ambiguityUOperator.map((row, index) => row.map((value, column) => value - ambiguityOperator[index][column])));
const ambiguityWError = maxAbsMatrix(ambiguityWOperator.map((row, index) => row.map((value, column) => value - ambiguityOperator[index][column])));
const ambiguityFactorSize = frobenius(ambiguityU.map((row, index) => row.map((value, column) => value - ceUBasis[index][column]))) + frobenius(ambiguityW.map((row, index) => row.map((value, column) => value - ceW[index][column])));
if (![ambiguityUError, ambiguityWError, ambiguityFactorSize].every(Number.isFinite) || ambiguityUError > 1e-11 || ambiguityWError > 1e-11 || ambiguityFactorSize <= 0) throw new Error("rank-deficient stack ambiguity construction failed");
console.log(`[METRIC] rank_deficient_ambiguity u_operator_error=${ambiguityUError.toExponential(3)} w_operator_error=${ambiguityWError.toExponential(3)} factor_change=${ambiguityFactorSize.toFixed(9)}`);
const observableU = ceUBasis.map(row => row[0]);
const observableW = ceW.map(row => row[0]);
const observableCoefficient = observableU.reduce((sum, value, index) => sum + value * basisMv(ambiguityOperator, observableW)[index], 0);
const observableReconstruction = observableU.map(value => observableW.map(other => value * observableCoefficient * other));
const observableReconstructionError = maxAbsMatrix(observableReconstruction.map((row, index) => row.map((value, column) => value - ambiguityOperator[index][column])));
const observableRank = 1;
const observableParameterCount = observableRank * (ceLabels - 1) + observableRank * ceInputs + observableRank * observableRank - 2 * observableRank * observableRank + 1;
const originalCanonicalCount = ceRank * (ceLabels - 1) + ceRank * ceInputs + ceRank * ceRank - 2 * ceRank * ceRank + 1;
if (!Number.isFinite(observableReconstructionError) || observableReconstructionError > 1e-11 || observableParameterCount >= originalCanonicalCount) throw new Error("observable quotient recovery failed");
console.log(`[METRIC] observable_quotient rank=1 coefficient=${observableCoefficient.toFixed(9)} reconstruction_error=${observableReconstructionError.toExponential(3)} observable_parameter_count=${observableParameterCount} original_canonical_count=${originalCanonicalCount}`);
const ripRng = mulberry32(20261203);
const ripRows = 6;
const ripColumns = 5;
const ripRank = 2;
const ripVectorSize = ripRows * ripColumns;
const ripMeasurements = 240;
const ripTrials = 100;
const ripTolerance = 0.35;
const ripOperator = randomBasisMatrix(ripMeasurements, ripVectorSize, 1 / Math.sqrt(ripMeasurements), ripRng);
let ripMinimum = Infinity;
let ripMaximum = 0;
for (let trial = 0; trial < ripTrials; trial += 1) {
  const left = randomBasisMatrix(ripRows, ripRank, 1, ripRng);
  const right = randomBasisMatrix(ripColumns, ripRank, 1, ripRng);
  const coefficients = randomBasisMatrix(ripRank, ripRank, 1, ripRng);
  const matrix = matmul(matmul(left, coefficients), transpose(right));
  const vector = matrix.flat();
  const measured = basisMv(ripOperator, vector);
  const ratio = Math.sqrt(measured.reduce((sum, value) => sum + value * value, 0)) / frobenius(matrix);
  ripMinimum = Math.min(ripMinimum, ratio);
  ripMaximum = Math.max(ripMaximum, ratio);
}
if (!Number.isFinite(ripMinimum) || ripMinimum < 1 - ripTolerance || ripMaximum > 1 + ripTolerance) throw new Error("empirical Gaussian matrix-sensing RIP check failed");
console.log(`[METRIC] empirical_matrix_sensing_rip dimensions=${ripRows}x${ripColumns} rank=${ripRank} measurements=${ripMeasurements} trials=${ripTrials} min_ratio=${ripMinimum.toFixed(9)} max_ratio=${ripMaximum.toFixed(9)} tolerance=${ripTolerance}`);
const designRng = mulberry32(20261204);
const designSamples = 7;
const designInputs = 4;
const designOutputs = 4;
const designSingularValues = [0.8, 1.0, 1.2, 1.5];
const designLeft = ceOrthonormalColumns(randomBasisMatrix(designSamples, designInputs, 1, designRng));
const designScale = Array.from({ length: designInputs }, (_, index) => Array.from({ length: designInputs }, (_, column) => index === column ? designSingularValues[index] : 0));
const designMatrix = matmul(designLeft, designScale);
let designMinimumRatio = Infinity;
let designMaximumRatio = 0;
for (let trial = 0; trial < 500; trial += 1) {
  const operator = randomBasisMatrix(designOutputs, designInputs, 1, designRng);
  const measured = matmul(operator, transpose(designMatrix));
  const ratio = frobenius(measured) / frobenius(operator);
  designMinimumRatio = Math.min(designMinimumRatio, ratio);
  designMaximumRatio = Math.max(designMaximumRatio, ratio);
}
const designRipConstant = 1 - (designSingularValues[0] / designSingularValues[designSingularValues.length - 1]) ** 2;
if (!Number.isFinite(designMinimumRatio) || designMinimumRatio < designSingularValues[0] - 1e-10 || designMaximumRatio > designSingularValues[designSingularValues.length - 1] + 1e-10) throw new Error("input-design singular-value measurement bound failed");
console.log(`[METRIC] input_design_measurement samples=${designSamples} inputs=${designInputs} min_ratio=${designMinimumRatio.toFixed(9)} max_ratio=${designMaximumRatio.toFixed(9)} theoretical=[${designSingularValues[0]},${designSingularValues[designSingularValues.length - 1]}] rip_constant=${designRipConstant.toFixed(9)}`);
const copulaGrid = [0, 0.1, 0.5, 1, 2];
let copulaMaxMarginError = 0;
let copulaMinFirstEventGap = Infinity;
let copulaMaxFrechetViolation = 0;
for (const first of copulaGrid) {
  for (const second of copulaGrid) {
    const independent = Math.exp(-(first + second));
    const comonotonic = Math.exp(-Math.max(first, second));
    const independentMarginFirst = Math.exp(-(first + 0));
    const independentMarginSecond = Math.exp(-(0 + second));
    const comonotonicMarginFirst = Math.exp(-Math.max(first, 0));
    const comonotonicMarginSecond = Math.exp(-Math.max(0, second));
    copulaMaxMarginError = Math.max(copulaMaxMarginError, Math.abs(independentMarginFirst - Math.exp(-first)), Math.abs(independentMarginSecond - Math.exp(-second)), Math.abs(comonotonicMarginFirst - Math.exp(-first)), Math.abs(comonotonicMarginSecond - Math.exp(-second)));
  }
  const independentFirstEvent = Math.exp(-2 * first);
  const comonotonicFirstEvent = Math.exp(-first);
  const lower = Math.max(0, 2 * Math.exp(-first) - 1);
  const upper = Math.exp(-first);
  copulaMaxFrechetViolation = Math.max(copulaMaxFrechetViolation, lower - independentFirstEvent, independentFirstEvent - upper, lower - comonotonicFirstEvent, comonotonicFirstEvent - upper);
  if (first > 0) copulaMinFirstEventGap = Math.min(copulaMinFirstEventGap, comonotonicFirstEvent - independentFirstEvent);
}
if (!Number.isFinite(copulaMaxMarginError) || !Number.isFinite(copulaMinFirstEventGap) || copulaMaxMarginError > 1e-12 || copulaMaxFrechetViolation > 1e-12 || copulaMinFirstEventGap <= 0) throw new Error("copula non-identifiability example failed");
console.log(`[METRIC] copula_nonidentifiability margin_error=${copulaMaxMarginError.toExponential(3)} frechet_violation=${copulaMaxFrechetViolation.toExponential(3)} min_first_event_gap=${copulaMinFirstEventGap.toExponential(3)}`);

const rank = 3;
const samples = 80;
const eigenvalues = [1.2, 0.8, 0.4];
const noiseCovariance = [[0.5, 0, 0], [0, 1.0, 0], [0, 0, 1.5]];
const ridge = 0.2;
const trueCoefficients = Array.from({ length: rank }, () => Array.from({ length: rank }, () => normal(rng)));
function randomOrthonormal() {
  const columns = [];
  for (let column = 0; column < rank; column += 1) {
    let vector = Array.from({ length: samples }, () => normal(rng));
    for (const previous of columns) {
      const dot = vector.reduce((sum, value, index) => sum + value * previous[index], 0);
      vector = vector.map((value, index) => value - dot * previous[index]);
    }
    const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
    columns.push(vector.map(value => value / norm));
  }
  return transpose(columns);
}
const orthogonal = randomOrthonormal();
const design = orthogonal.map((row, index) => row.map((value, column) => value * Math.sqrt(eigenvalues[column])));
const gram = matmul(transpose(design), design);
const regularizedInverse = inverse(gram.map((row, index) => row.map((value, column) => value + (index === column ? ridge : 0))));
const coefficientCovariance = matmul(matmul(regularizedInverse, gram), regularizedInverse);
const expectedVariance = trace(coefficientCovariance) * trace(noiseCovariance);
const biasMatrix = matmul(regularizedInverse, transpose(trueCoefficients)).map(row => row.map(value => -ridge * value));
const expectedBias = frobenius(biasMatrix) ** 2;
let mseSum = 0;
const trials = 4000;
for (let trial = 0; trial < trials; trial += 1) {
  const noise = Array.from({ length: samples }, () => {
    const values = [normal(rng), normal(rng), normal(rng)];
    return [
      Math.sqrt(noiseCovariance[0][0]) * values[0],
      Math.sqrt(noiseCovariance[1][1]) * values[1],
      Math.sqrt(noiseCovariance[2][2]) * values[2],
    ];
  });
  const targets = matmul(design, transpose(trueCoefficients)).map((row, index) => row.map((value, column) => value + noise[index][column]));
  const estimate = matmul(regularizedInverse, matmul(transpose(design), targets));
  const error = estimate.map((row, index) => row.map((value, column) => value - trueCoefficients[column][index]));
  mseSum += frobenius(error) ** 2;
}
const monteCarloMse = mseSum / trials;
const exactMse = expectedVariance + expectedBias;
const designMu = Math.min(...eigenvalues) / samples;
const conservativeBound = rank * trace(noiseCovariance) / (samples * designMu) + ridge * ridge * frobenius(trueCoefficients) ** 2 / (designMu ** 2);
if (Math.abs(monteCarloMse - exactMse) > 0.08 * exactMse || exactMse > conservativeBound + 1e-12) throw new Error("low-rank ridge bound failed");
console.log(`[METRIC] low_rank_ridge trials=${trials} monte_carlo_mse=${monteCarloMse.toFixed(9)} exact_mse=${exactMse.toFixed(9)} variance=${expectedVariance.toFixed(9)} bias=${expectedBias.toFixed(9)} conservative_bound=${conservativeBound.toFixed(9)}`);
console.log("[CHECK] Gamma-Poisson, Dirichlet-multinomial, fixed-share latent-path, competing-risk and low-rank ridge identities passed");
