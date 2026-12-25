function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let value = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function eventSignGate(residuals, beta) {
  let ema = 0;
  let active = 0;
  let conditionalActive = 0;
  let conditionalCount = 0;
  for (const residual of residuals) {
    const fire = residual !== 0 && (ema === 0 || (residual < 0) !== (ema < 0));
    active += Number(fire);
    if (ema !== 0) {
      conditionalActive += Number(fire);
      conditionalCount += 1;
    }
    ema = beta * ema + (1 - beta) * residual;
  }
  return { active, conditionalActive, conditionalCount };
}

const window = 64;
const alternating = Array.from({ length: window * 4 }, (_, index) => index % 2 === 0 ? 1 : -1);
let aggregateActiveWindows = 0;
let eventReversals = 0;
let aggregateEma = 0;
for (let start = 0; start < alternating.length; start += window) {
  const block = alternating.slice(start, start + window);
  const credit = block.reduce((sum, value) => sum + value, 0);
  aggregateActiveWindows += Number(credit !== 0 && (aggregateEma === 0 || (credit < 0) !== (aggregateEma < 0)));
  aggregateEma = 0.99 * aggregateEma + 0.01 * credit;
  for (let index = 1; index < block.length; index += 1) {
    eventReversals += Number(block[index] !== block[index - 1]);
  }
}
if (aggregateActiveWindows !== 0 || eventReversals !== 4 * (window - 1)) {
  throw new Error("alternating cancellation counterexample failed");
}
console.log(`[METRIC] surprise_gate_alternating windows=4 window=${window} aggregate_active=${aggregateActiveWindows} adjacent_event_reversals=${eventReversals}`);

for (const beta of [0, 0.5, 0.9, 0.99, 0.999]) {
  for (let length = 1; length <= 12; length += 1) {
    const paths = 2 ** length;
    let totalActive = 0;
    for (let mask = 0; mask < paths; mask += 1) {
      const residuals = Array.from({ length }, (_, index) => mask & (1 << index) ? 1 : -1);
      totalActive += eventSignGate(residuals, beta).active;
    }
    const fraction = totalActive / (paths * length);
    if (fraction < 0.5 - 1e-15) {
      throw new Error(`event sign gate fell below 1/2 at beta=${beta}, T=${length}: ${fraction}`);
    }
  }

  const seeds = 32;
  const events = 20000;
  let activeSum = 0;
  let conditionalActiveSum = 0;
  let conditionalCountSum = 0;
  for (let seed = 1; seed <= seeds; seed += 1) {
    const rng = mulberry32(20261127 + seed);
    const residuals = Array.from({ length: events }, () => rng() < 0.5 ? 1 : -1);
    const result = eventSignGate(residuals, beta);
    activeSum += result.active;
    conditionalActiveSum += result.conditionalActive;
    conditionalCountSum += result.conditionalCount;
  }
  const mean = activeSum / (seeds * events);
  const conditionalMean = conditionalActiveSum / conditionalCountSum;
  if (Math.abs(mean - 0.5) > 0.01 || Math.abs(conditionalMean - 0.5) > 0.01) {
    throw new Error(`Rademacher simulation violated the 1/2 boundary at beta=${beta}`);
  }
  console.log(`[METRIC] surprise_gate_rademacher beta=${beta} seeds=${seeds} events_per_seed=${events} mean_active=${mean.toFixed(9)} conditional_active=${conditionalMean.toFixed(9)} theorem_lower=0.5`);
}

console.log("[CHECK] aggregate sign gate can miss every alternating event; event output sign gate has expected Omega(T) activations on Rademacher residuals");
console.log("[COMPLEXITY] output-residual gate O(T*O + O + M_R); exact per-event cell-credit gate O(T*M_R), dense readout M_R=N*O gives O(T*N*O)");
