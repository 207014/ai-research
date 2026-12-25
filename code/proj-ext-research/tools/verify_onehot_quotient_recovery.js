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

function randomMatrix(rng, rows, columns, scale = 1) {
  return Array.from({ length: rows }, () => Array.from({ length: columns }, () => normal(rng) * scale));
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

function orthonormalColumns(rng, rows, columns) {
  const output = [];
  for (let column = 0; column < columns; column += 1) {
    let vector = Array.from({ length: rows }, () => normal(rng));
    for (const previous of output) {
      const dot = vector.reduce((sum, value, index) => sum + value * previous[index], 0);
      vector = vector.map((value, index) => value - dot * previous[index]);
    }
    const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
    output.push(vector.map(value => value / norm));
  }
  return transpose(output);
}

function jacobiEigen(matrix) {
  const size = matrix.length;
  const a = matrix.map(row => [...row]);
  const vectors = Array.from({ length: size }, (_, row) => Array.from({ length: size }, (_, column) => row === column ? 1 : 0));
  for (let iteration = 0; iteration < 100 * size * size; iteration += 1) {
    let p = 0;
    let q = 1;
    let largest = 0;
    for (let row = 0; row < size; row += 1) {
      for (let column = row + 1; column < size; column += 1) {
        if (Math.abs(a[row][column]) > largest) {
          largest = Math.abs(a[row][column]);
          p = row;
          q = column;
        }
      }
    }
    if (largest < 1e-13) break;
    const angle = 0.5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]);
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    for (let index = 0; index < size; index += 1) {
      if (index === p || index === q) continue;
      const aip = a[index][p];
      const aiq = a[index][q];
      a[index][p] = a[p][index] = cosine * aip - sine * aiq;
      a[index][q] = a[q][index] = sine * aip + cosine * aiq;
    }
    a[p][p] = cosine * cosine * app - 2 * sine * cosine * apq + sine * sine * aqq;
    a[q][q] = sine * sine * app + 2 * sine * cosine * apq + cosine * cosine * aqq;
    a[p][q] = a[q][p] = 0;
    for (let index = 0; index < size; index += 1) {
      const vip = vectors[index][p];
      const viq = vectors[index][q];
      vectors[index][p] = cosine * vip - sine * viq;
      vectors[index][q] = sine * vip + cosine * viq;
    }
  }
  const order = Array.from({ length: size }, (_, index) => index).sort((left, right) => a[right][right] - a[left][left]);
  return {
    values: order.map(index => a[index][index]),
    vectors: order.map(index => vectors.map(row => row[index])),
  };
}

function softmax(values) {
  const maximum = Math.max(...values);
  const exponentials = values.map(value => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map(value => value / total);
}

function sampleCategorical(rng, probability) {
  const draw = rng();
  let cumulative = 0;
  for (let index = 0; index < probability.length; index += 1) {
    cumulative += probability[index];
    if (draw <= cumulative) return index;
  }
  return probability.length - 1;
}

function mv(matrix, vector) {
  return matrix.map(row => row.reduce((sum, value, index) => sum + value * vector[index], 0));
}

function frobenius(matrix) {
  return Math.sqrt(matrix.flat().reduce((sum, value) => sum + value * value, 0));
}

function klDivergence(left, right) {
  return left.reduce((sum, value, index) => sum + (value > 0 ? value * Math.log(value / right[index]) : 0), 0);
}

function centeredLogProbability(probability) {
  const logs = probability.map(value => Math.log(value));
  const mean = logs.reduce((sum, value) => sum + value, 0) / logs.length;
  return logs.map(value => value - mean);
}

const labels = 5;
const centeredOutputs = labels - 1;
const inputs = 4;
const rank = 2;
const tasks = 3;
const designSamples = 7;
const testSamples = 80;
const seeds = 20;
const centering = Array.from({ length: centeredOutputs }, (_, row) =>
  Array.from({ length: labels }, (_, column) => {
    const scale = Math.sqrt((row + 1) * (row + 2));
    if (column <= row) return 1 / scale;
    if (column === row + 1) return -(row + 1) / scale;
    return 0;
  })
);

function run(seed, repetitions, assumedRank = rank, designScales = [0.8, 1.0, 1.2, 1.5], trueRank = rank) {
  const rng = mulberry32(seed);
  const outputBasis = orthonormalColumns(rng, centeredOutputs, trueRank);
  const inputBasis = orthonormalColumns(rng, inputs, trueRank);
  const coefficients = Array.from({ length: tasks }, () => randomMatrix(rng, trueRank, trueRank, 0.6));
  const operators = coefficients.map(coefficient => matmul(matmul(outputBasis, coefficient), transpose(inputBasis)));
  const designLeft = orthonormalColumns(rng, designSamples, inputs);
  const designScale = Array.from({ length: inputs }, (_, row) => Array.from({ length: inputs }, (_, column) => row === column ? designScales[row] : 0));
  const design = matmul(designLeft, designScale);
  const gramInverse = inverse(matmul(transpose(design), design));
  const estimatedOperators = [];
  const trainingCounts = [];
  for (let task = 0; task < tasks; task += 1) {
    const rows = [];
    const taskCounts = [];
    for (let sample = 0; sample < designSamples; sample += 1) {
      const query = design[sample];
      const centeredLogits = mv(operators[task], query);
      const probability = softmax(mv(transpose(centering), centeredLogits));
      const counts = Array(labels).fill(0);
      for (let repetition = 0; repetition < repetitions; repetition += 1) counts[sampleCategorical(rng, probability)] += 1;
      taskCounts.push([...counts]);
      const estimate = counts.map(value => (value + 0.5) / (repetitions + 0.5 * labels));
      rows.push(mv(centering, centeredLogProbability(estimate)));
    }
    const recovered = matmul(matmul(transpose(rows), design), gramInverse);
    estimatedOperators.push(recovered);
    trainingCounts.push(taskCounts);
  }
  const horizontal = Array.from({ length: centeredOutputs }, (_, row) => estimatedOperators.flatMap(operator => operator[row]));
  const vertical = estimatedOperators.flatMap(operator => operator);
  const outputEigen = jacobiEigen(matmul(horizontal, transpose(horizontal)));
  const inputEigen = jacobiEigen(matmul(transpose(vertical), vertical));
  const estimatedOutputBasis = transpose(outputEigen.vectors.slice(0, assumedRank));
  const estimatedInputBasis = transpose(inputEigen.vectors.slice(0, assumedRank));
  const reconstructedOperators = estimatedOperators.map(operator => {
    const coefficient = matmul(matmul(transpose(estimatedOutputBasis), operator), estimatedInputBasis);
    return matmul(matmul(estimatedOutputBasis, coefficient), transpose(estimatedInputBasis));
  });
  let squaredRelativeError = 0;
  let totalKl = 0;
  for (let task = 0; task < tasks; task += 1) {
    squaredRelativeError += (frobenius(reconstructedOperators[task].map((row, rowIndex) => row.map((value, column) => value - operators[task][rowIndex][column]))) / frobenius(operators[task])) ** 2;
    for (let sample = 0; sample < testSamples; sample += 1) {
      const query = Array.from({ length: inputs }, () => normal(rng));
      const trueProbability = softmax(mv(transpose(centering), mv(operators[task], query)));
      const estimatedProbability = softmax(mv(transpose(centering), mv(reconstructedOperators[task], query)));
      totalKl += klDivergence(trueProbability, estimatedProbability);
    }
  }
  let totalTrainNll = 0;
  for (let task = 0; task < tasks; task += 1) {
    for (let sample = 0; sample < designSamples; sample += 1) {
      const probability = softmax(mv(transpose(centering), mv(reconstructedOperators[task], design[sample])));
      totalTrainNll -= trainingCounts[task][sample].reduce((sum, count, category) => sum + count * Math.log(probability[category]), 0);
    }
  }
  return {
    relativeError: Math.sqrt(squaredRelativeError / tasks),
    kl: totalKl / (tasks * testSamples),
    trainNll: totalTrainNll,
  };
}

function summarize(results) {
  const errors = results.map(result => result.relativeError).sort((left, right) => left - right);
  const kls = results.map(result => result.kl).sort((left, right) => left - right);
  return {
    meanError: errors.reduce((sum, value) => sum + value, 0) / errors.length,
    maxError: errors[errors.length - 1],
    meanKl: kls.reduce((sum, value) => sum + value, 0) / kls.length,
    maxKl: kls[kls.length - 1],
  };
}

const low = summarize(Array.from({ length: seeds }, (_, index) => run(1000 + index, 200)));
const high = summarize(Array.from({ length: seeds }, (_, index) => run(1000 + index, 1000)));
if (![low.meanError, low.maxError, low.meanKl, low.maxKl, high.meanError, high.maxError, high.meanKl, high.maxKl].every(Number.isFinite)) throw new Error("non-finite recovery metric");
if (high.meanError >= low.meanError || high.meanKl >= low.meanKl) throw new Error("more repetitions did not improve recovery");
console.log(`[METRIC] onehot_quotient_recovery labels=${labels} inputs=${inputs} rank=${rank} tasks=${tasks} design=${designSamples} seeds=${seeds}`);
console.log(`[METRIC] repetitions=200 mean_relative_error=${low.meanError.toFixed(9)} max_relative_error=${low.maxError.toFixed(9)} mean_kl=${low.meanKl.toFixed(9)} max_kl=${low.maxKl.toFixed(9)}`);
console.log(`[METRIC] repetitions=1000 mean_relative_error=${high.meanError.toFixed(9)} max_relative_error=${high.maxError.toFixed(9)} mean_kl=${high.meanKl.toFixed(9)} max_kl=${high.maxKl.toFixed(9)}`);
const conditionResults = [];
for (const condition of [1.5, 3, 10, 100]) {
  const scales = [1, 1, 1, condition];
  const summary = summarize(Array.from({ length: 10 }, (_, index) => run(2000 + index, 1000, rank, scales, rank)));
  conditionResults.push({ condition, ...summary });
}
const rankResults = [];
for (const assumedRank of [1, 2, 3]) {
  const summary = summarize(Array.from({ length: 10 }, (_, index) => run(3000 + index, 1000, assumedRank, [0.8, 1.0, 1.2, 1.5], rank)));
  rankResults.push({ assumedRank, ...summary });
}
function selectMdlRank(seed, trueRank) {
  const candidates = [];
  for (let candidateRank = 1; candidateRank <= 4; candidateRank += 1) {
    const result = run(seed, 1000, candidateRank, [0.8, 1.0, 1.2, 1.5], trueRank);
    const parameterCount = candidateRank * centeredOutputs + candidateRank * inputs + tasks * candidateRank * candidateRank - 2 * candidateRank * candidateRank;
    const score = result.trainNll + 0.5 * Math.log(1000) * parameterCount + Math.log(4);
    candidates.push({ candidateRank, parameterCount, score, ...result });
  }
  return candidates.sort((left, right) => left.score - right.score);
}
const selectionRecords = [];
for (let seed = 4000; seed < 4000 + seeds; seed += 1) {
  selectionRecords.push(selectMdlRank(seed, rank)[0]);
}
const selectedSummary = summarize(selectionRecords);
const selectedRankCounts = Array.from({ length: 4 }, (_, index) => selectionRecords.filter(record => record.candidateRank === index + 1).length);
const crossRankResults = [];
for (let trueRank = 1; trueRank <= 4; trueRank += 1) {
  const records = [];
  for (let index = 0; index < seeds; index += 1) {
    const seed = 5000 + (trueRank - 1) * seeds + index;
    records.push(selectMdlRank(seed, trueRank)[0]);
  }
  crossRankResults.push({
    trueRank,
    counts: Array.from({ length: 4 }, (_, index) => records.filter(record => record.candidateRank === index + 1).length),
    ...summarize(records),
  });
}
const rankSchedule = [1, 2, 3, 2, 4, 1];
const dynamicWindows = rankSchedule.map((trueRank, window) => ({ window, trueRank, adaptive: [], fixed: [] }));
for (let index = 0; index < seeds; index += 1) {
  for (let window = 0; window < rankSchedule.length; window += 1) {
    const seed = 6000 + index * rankSchedule.length + window;
    const candidates = selectMdlRank(seed, rankSchedule[window]);
    dynamicWindows[window].adaptive.push(candidates[0]);
    dynamicWindows[window].fixed.push(candidates.find(candidate => candidate.candidateRank === 2));
  }
}
const dynamicResults = dynamicWindows.map(window => ({
  ...window,
  correct: window.adaptive.filter(record => record.candidateRank === window.trueRank).length,
  adaptiveSummary: summarize(window.adaptive),
  fixedSummary: summarize(window.fixed),
}));
const dynamicAdaptiveSummary = summarize(dynamicWindows.flatMap(window => window.adaptive));
const dynamicFixedSummary = summarize(dynamicWindows.flatMap(window => window.fixed));
const dynamicCorrect = dynamicResults.reduce((sum, result) => sum + result.correct, 0);
const dynamicTotal = seeds * rankSchedule.length;
const allStressMetrics = [...conditionResults, ...rankResults].flatMap(result => [result.meanError, result.maxError, result.meanKl, result.maxKl]);
if (!allStressMetrics.every(Number.isFinite)) throw new Error("non-finite stress metric");
if (conditionResults[conditionResults.length - 1].meanError <= conditionResults[0].meanError || conditionResults[conditionResults.length - 1].meanKl <= conditionResults[0].meanKl) throw new Error("condition-number stress trend failed");
if (rankResults[0].meanError <= rankResults[1].meanError) throw new Error("rank-underfit stress trend failed");
for (const result of conditionResults) console.log(`[METRIC] condition_stress kappa=${result.condition} mean_error=${result.meanError.toFixed(9)} max_error=${result.maxError.toFixed(9)} mean_kl=${result.meanKl.toFixed(9)} max_kl=${result.maxKl.toFixed(9)}`);
for (const result of rankResults) console.log(`[METRIC] rank_stress assumed=${result.assumedRank} true=${rank} mean_error=${result.meanError.toFixed(9)} max_error=${result.maxError.toFixed(9)} mean_kl=${result.meanKl.toFixed(9)} max_kl=${result.maxKl.toFixed(9)}`);
if (![selectedSummary.meanError, selectedSummary.maxError, selectedSummary.meanKl, selectedSummary.maxKl].every(Number.isFinite) || selectedRankCounts[1] < Math.ceil(0.8 * seeds)) throw new Error("MDL rank-selection accuracy gate failed");
console.log(`[METRIC] mdl_rank_selection counts_1_2_3_4=${selectedRankCounts.join(",")} selected_mean_error=${selectedSummary.meanError.toFixed(9)} selected_max_error=${selectedSummary.maxError.toFixed(9)} selected_mean_kl=${selectedSummary.meanKl.toFixed(9)} selected_max_kl=${selectedSummary.maxKl.toFixed(9)}`);
for (const result of crossRankResults) {
  if (![result.meanError, result.maxError, result.meanKl, result.maxKl].every(Number.isFinite) || result.counts[result.trueRank - 1] < Math.ceil(0.8 * seeds)) throw new Error("cross-rank MDL accuracy gate failed");
  console.log(`[METRIC] mdl_cross_rank true=${result.trueRank} selected_1_2_3_4=${result.counts.join(",")} mean_error=${result.meanError.toFixed(9)} max_error=${result.maxError.toFixed(9)} mean_kl=${result.meanKl.toFixed(9)} max_kl=${result.maxKl.toFixed(9)}`);
}
if (![dynamicAdaptiveSummary.meanError, dynamicAdaptiveSummary.meanKl, dynamicFixedSummary.meanError, dynamicFixedSummary.meanKl].every(Number.isFinite) || dynamicCorrect < Math.ceil(0.9 * dynamicTotal) || dynamicAdaptiveSummary.meanKl >= dynamicFixedSummary.meanKl) throw new Error("dynamic-rank MDL tracking gate failed");
for (const result of dynamicResults) console.log(`[METRIC] dynamic_rank window=${result.window} true=${result.trueRank} correct=${result.correct}/${seeds} adaptive_kl=${result.adaptiveSummary.meanKl.toFixed(9)} fixed_rank2_kl=${result.fixedSummary.meanKl.toFixed(9)}`);
console.log(`[METRIC] dynamic_rank_total correct=${dynamicCorrect}/${dynamicTotal} adaptive_mean_error=${dynamicAdaptiveSummary.meanError.toFixed(9)} adaptive_mean_kl=${dynamicAdaptiveSummary.meanKl.toFixed(9)} fixed_rank2_mean_error=${dynamicFixedSummary.meanError.toFixed(9)} fixed_rank2_mean_kl=${dynamicFixedSummary.meanKl.toFixed(9)}`);
console.log("[CHECK] repeated one-hot recovery, stress, cross-rank MDL selection and dynamic-rank tracking pipelines passed");
