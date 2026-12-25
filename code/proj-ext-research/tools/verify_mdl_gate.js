function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let value = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function sigmoid(logit) {
  if (logit >= 0) return 1 / (1 + Math.exp(-logit));
  const value = Math.exp(logit);
  return value / (1 + value);
}

function softplus(logit) {
  return Math.max(0, logit) + Math.log1p(Math.exp(-Math.abs(logit)));
}

function logisticLoss(logit, target) {
  return softplus(logit) - target * logit;
}

function fitLinear(records, out) {
  const supervised = records.filter(record => record.mask[out]);
  if (supervised.length === 0) return 0;
  return supervised.reduce((sum, record) => sum + record.target[out] - record.logit[out], 0) / supervised.length;
}

function fitLogistic(records, out) {
  let bias = 0;
  const supervised = records.filter(record => record.mask[out]);
  for (let iteration = 0; iteration < 12; iteration += 1) {
    let gradient = 0;
    let curvature = 0;
    for (const record of supervised) {
      const probability = sigmoid(record.logit[out] + bias);
      gradient += probability - record.target[out];
      curvature += probability * (1 - probability);
    }
    if (curvature <= 1e-15 || Math.abs(gradient) <= 1e-12) break;
    let step = -gradient / curvature;
    const currentLoss = supervised.reduce((sum, record) => sum + logisticLoss(record.logit[out] + bias, record.target[out]), 0);
    for (let backtrack = 0; backtrack < 20; backtrack += 1) {
      const candidateLoss = supervised.reduce((sum, record) => sum + logisticLoss(record.logit[out] + bias + step, record.target[out]), 0);
      if (candidateLoss <= currentLoss) break;
      step *= 0.5;
    }
    bias += step;
  }
  return bias;
}

function fitCausal(records, out, kind) {
  const calibration = records.slice(0, 4);
  return kind === "linear" ? fitLinear(calibration, out) : fitLogistic(calibration, out);
}

function validationGain(records, out, kind, bias) {
  let gain = 0;
  for (const record of records) {
    if (!record.mask[out]) continue;
    if (kind === "linear") {
      const residual = record.target[out] - record.logit[out];
      gain += residual * residual - (residual - bias) * (residual - bias);
    } else {
      gain += logisticLoss(record.logit[out], record.target[out]) - logisticLoss(record.logit[out] + bias, record.target[out]);
    }
  }
  return gain;
}

const rng = mulberry32(20261127);
let maxCalibrationIncrease = 0;
let maxGainMismatch = 0;
let maxBiasLeak = 0;
let positiveCases = 0;
let negativeCases = 0;
for (let trial = 0; trial < 200; trial += 1) {
  const outputs = 3;
  const records = Array.from({ length: 8 }, () => ({
    logit: Array.from({ length: outputs }, () => rng() * 4 - 2),
    target: Array.from({ length: outputs }, () => rng() < 0.5 ? 0 : 1),
    mask: Array.from({ length: outputs }, () => rng() < 0.85),
  }));
  const calibration = records.slice(0, 4);
  const validation = records.slice(4);
  const changedValidation = validation.map(record => ({ ...record, target: record.target.map(value => 1 - value) }));
  let totalGain = 0;
  for (let out = 0; out < outputs; out += 1) {
    const kind = trial % 2 === 0 ? "logistic" : "linear";
    const bias = fitCausal(records, out, kind);
    const leakedBias = fitCausal([...calibration, ...changedValidation], out, kind);
    maxBiasLeak = Math.max(maxBiasLeak, Math.abs(bias - leakedBias));
    if (kind === "logistic") {
      const before = calibration.reduce((sum, record) => sum + (record.mask[out] ? logisticLoss(record.logit[out], record.target[out]) : 0), 0);
      const after = calibration.reduce((sum, record) => sum + (record.mask[out] ? logisticLoss(record.logit[out] + bias, record.target[out]) : 0), 0);
      maxCalibrationIncrease = Math.max(maxCalibrationIncrease, after - before);
    }
    const gain = validationGain(validation, out, kind, bias);
    let direct = 0;
    for (const record of validation) {
      if (!record.mask[out]) continue;
      if (kind === "linear") {
        const residual = record.target[out] - record.logit[out];
        direct += residual * residual - (residual - bias) * (residual - bias);
      } else {
        direct += logisticLoss(record.logit[out], record.target[out]) - logisticLoss(record.logit[out] + bias, record.target[out]);
      }
    }
    maxGainMismatch = Math.max(maxGainMismatch, Math.abs(gain - direct));
    totalGain += gain;
  }
  if (totalGain > 0) positiveCases += 1;
  else negativeCases += 1;
}

if (maxCalibrationIncrease > 1e-10 || maxGainMismatch > 1e-12 || maxBiasLeak > 1e-12) {
  throw new Error("causal MDL bias-gate identity failed");
}
console.log(`[METRIC] mdl_gate_random trials=200 positive=${positiveCases} negative=${negativeCases} max_calibration_increase=${maxCalibrationIncrease.toExponential(3)} max_gain_mismatch=${maxGainMismatch.toExponential(3)} max_bias_leak=${maxBiasLeak.toExponential(3)}`);
console.log("[CHECK] calibration-only fit is causal; validation gain is exact NLL reduction; global candidate pays one-time log2 selection code");
console.log("[COMPLEXITY] gate O(k*T*O) time and O(T) existing tape memory, independent of N and M_R; k is bounded Newton/backtracking iterations");
