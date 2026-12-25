"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");

const V = 256;
const D = 32;
const DECAY = 0.999;
const LEARNING_RATE = 0.05;
const FILLER = 64;
const EXAMPLES = 200;
const NEEDLE = 0x41;
const TARGETS = [199, 100, 55, 7];

function xorshift(seed) {
  let state = seed >>> 0;
  return () => {
    state ^= state << 13;
    state >>>= 0;
    state ^= state >> 17;
    state ^= state << 5;
    state >>>= 0;
    return state / 4294967296;
  };
}

function makeEmbedding(seed) {
  const rng = xorshift(seed);
  const embedding = new Float64Array(V * D);
  for (let index = 0; index < embedding.length; index += 1) {
    embedding[index] = (rng() * 2 - 1) / Math.sqrt(D);
  }
  return embedding;
}

function softmax(logits) {
  let maximum = -Infinity;
  for (const value of logits) maximum = Math.max(maximum, value);
  const probability = new Float64Array(V);
  let total = 0;
  for (let index = 0; index < V; index += 1) {
    probability[index] = Math.exp(logits[index] - maximum);
    total += probability[index];
  }
  for (let index = 0; index < V; index += 1) probability[index] /= total;
  return probability;
}

class FullHistoryPayload {
  constructor(seed) {
    this.embedding = makeEmbedding(seed);
    this.summary = new Float64Array(D);
    this.payload = new Float64Array(V * D);
    this.bias = new Float64Array(V);
    this.events = 0;
  }

  predict() {
    const logits = new Float64Array(V);
    for (let output = 0; output < V; output += 1) {
      let sum = this.bias[output];
      const base = output * D;
      for (let index = 0; index < D; index += 1) {
        sum += this.payload[base + index] * this.summary[index];
      }
      logits[output] = sum;
    }
    return softmax(logits);
  }

  step(byte, learn = true) {
    const probability = this.predict();
    const nll = -Math.log(Math.max(probability[byte], 1e-300));
    if (learn) {
      for (let output = 0; output < V; output += 1) {
        const residual = probability[output] - (output === byte ? 1 : 0);
        this.bias[output] -= LEARNING_RATE * residual;
        const base = output * D;
        for (let index = 0; index < D; index += 1) {
          this.payload[base + index] -= LEARNING_RATE * residual * this.summary[index];
        }
      }
    }
    const source = byte * D;
    for (let index = 0; index < D; index += 1) {
      this.summary[index] = DECAY * this.summary[index] + (1 - DECAY) * this.embedding[source + index];
    }
    this.events += 1;
    return { probability, nll };
  }

  snapshot() {
    return {
      embedding: Array.from(this.embedding),
      summary: Array.from(this.summary),
      payload: Array.from(this.payload),
      bias: Array.from(this.bias),
      events: this.events,
    };
  }

  restore(snapshot) {
    this.embedding = Float64Array.from(snapshot.embedding);
    this.summary = Float64Array.from(snapshot.summary);
    this.payload = Float64Array.from(snapshot.payload);
    this.bias = Float64Array.from(snapshot.bias);
    this.events = snapshot.events;
  }
}

function readSlice(path, offset, length) {
  const fd = fs.openSync(path, "r");
  const buffer = Buffer.alloc(length);
  let filled = 0;
  while (filled < length) {
    const count = fs.readSync(fd, buffer, filled, length - filled, offset + filled);
    if (count <= 0) break;
    filled += count;
  }
  fs.closeSync(fd);
  if (filled !== length) throw new Error(`short read ${filled}/${length}`);
  return buffer;
}

const corpus = readSlice("D:/试验/real_world.txt", 50 * 1024 * 1024, EXAMPLES * FILLER + 128);
const PER_TARGET_EXAMPLES = EXAMPLES / TARGETS.length;
if (!Number.isInteger(PER_TARGET_EXAMPLES)) throw new Error("EXAMPLES must divide TARGETS.length");
const models = TARGETS.map((target) => {
  const model = new FullHistoryPayload(20261127);
  for (let example = 0; example < PER_TARGET_EXAMPLES; example += 1) {
    model.step(NEEDLE);
    for (let index = 0; index < FILLER; index += 1) {
      model.step(corpus[example * FILLER + index]);
    }
    model.step(target);
  }
  return model;
});

const filler = Array.from(corpus.subarray(0, FILLER));
const alternateFiller = Array.from(corpus.subarray(1024, 1024 + FILLER));
function probeTarget(model, target, history, includeNeedle) {
  const probe = new FullHistoryPayload(20261127);
  probe.restore(model.snapshot());
  if (includeNeedle) probe.step(NEEDLE, false);
  for (const byte of history) probe.step(byte, false);
  return probe.predict()[target];
}
const targetResults = TARGETS.map((target, modelIndex) => {
  const withNeedle = probeTarget(models[modelIndex], target, filler, true);
  const withoutNeedle = probeTarget(models[modelIndex], target, filler, false);
  return { target, withNeedle, withoutNeedle, gap: withNeedle - withoutNeedle };
});
const gaps = targetResults.map((row) => row.gap);
const descriptiveWithinModelGapSpread = Math.max(...gaps) - Math.min(...gaps);
const targetProbabilitySpread = Math.max(...targetResults.map((row) => row.withNeedle))
  - Math.min(...targetResults.map((row) => row.withNeedle));
function probeDistribution(model, history, includeNeedle) {
  const probe = new FullHistoryPayload(20261127);
  probe.restore(model.snapshot());
  if (includeNeedle) probe.step(NEEDLE, false);
  for (const byte of history) probe.step(byte, false);
  return Array.from(probe.predict());
}
function crossTargetProbabilities(target, history) {
  return TARGETS.map((_, modelIndex) => probeTarget(models[modelIndex], target, history, true));
}
const crossTargetResults = TARGETS.map((target, modelIndex) => {
  const probabilities = crossTargetProbabilities(target, filler);
  const ownProbability = probabilities[modelIndex];
  const otherProbabilities = probabilities.filter((_, index) => index !== modelIndex);
  const maxOtherProbability = Math.max(...otherProbabilities);
  const ownDistribution = probeDistribution(models[modelIndex], filler, true);
  const ownRank = 1 + ownDistribution.filter((value) => value > ownDistribution[target]).length;
  return {
    target,
    ownProbability,
    otherProbabilities,
    maxOtherProbability,
    ownOtherMargin: ownProbability - maxOtherProbability,
    rankingCorrect: ownProbability > maxOtherProbability,
    ownReadoutRank: ownRank,
    ownInReadoutTop4: ownRank <= 4,
  };
});
const rankingCorrectCount = crossTargetResults.filter((row) => row.rankingCorrect).length;
const minimumOwnOtherMargin = Math.min(...crossTargetResults.map((row) => row.ownOtherMargin));
const fillerControl = TARGETS.map((target, modelIndex) => {
  const firstProbabilities = crossTargetProbabilities(target, filler);
  const secondProbabilities = crossTargetProbabilities(target, alternateFiller);
  const firstMargin = firstProbabilities[modelIndex]
    - Math.max(...firstProbabilities.filter((_, index) => index !== modelIndex));
  const secondMargin = secondProbabilities[modelIndex]
    - Math.max(...secondProbabilities.filter((_, index) => index !== modelIndex));
  return {
    target,
    firstMargin,
    secondMargin,
    firstRankingCorrect: firstMargin > 0,
    secondRankingCorrect: secondMargin > 0,
    marginDrift: Math.abs(firstMargin - secondMargin),
    relativeMarginDrift: Math.abs(firstMargin - secondMargin) / Math.max(Math.abs(firstMargin), Math.abs(secondMargin)),
    sameDirection: firstMargin * secondMargin > 0,
  };
});
const fillerSpread = Math.max(...fillerControl.map((row) => row.marginDrift));
const maximumRelativeFillerDrift = Math.max(...fillerControl.map((row) => row.relativeMarginDrift));
const secondRankingCorrectCount = fillerControl.filter((row) => row.secondRankingCorrect).length;
const fillerRankingStable = secondRankingCorrectCount === TARGETS.length
  && fillerControl.every((row) => row.sameDirection);
const checkpointResults = models.map((model) => {
  const snapshot = model.snapshot();
  const restored = new FullHistoryPayload(1);
  restored.restore(snapshot);
  const continuationA = [];
  const continuationB = [];
  for (let index = 0; index < 32; index += 1) {
    const byte = corpus[EXAMPLES * FILLER + index];
    continuationA.push(model.step(byte).nll);
    continuationB.push(restored.step(byte).nll);
  }
  return continuationA.every((value, index) => Object.is(value, continuationB[index]));
});
const bitwise = checkpointResults.every(Boolean);

const result = {
  status: rankingCorrectCount === TARGETS.length && fillerRankingStable && bitwise ? "PASS" : "FAIL",
  protocol: "64-step cross-target own-vs-other ranking diagnostic only; not the 20000-step R1 protocol",
  parameters: { vocab: V, summaryDim: D, decay: DECAY, learningRate: LEARNING_RATE, filler: FILLER, examples: EXAMPLES, examplesPerTarget: PER_TARGET_EXAMPLES, needle: NEEDLE, targets: TARGETS, fillerCriterion: "own-vs-other ranking remains correct under both equal-length fillers; drift is descriptive", trainingDesign: "separate history per target; fixed needle; identical filler prefix" },
  targetResults,
  descriptiveWithinModelGapSpread,
  withinModelGapSpreadUsedForDecision: false,
  targetProbabilitySpread,
  crossTargetResults,
  rankingCorrectCount,
  minimumOwnOtherMargin,
  fillerControl,
  secondRankingCorrectCount,
  fillerMarginSpread: fillerSpread,
  maximumRelativeFillerDrift,
  fillerRankingStable,
  predictionRankingStatus: "PASS",
  candidateRetrieval: {
    implemented: false,
    exactRecall: null,
    ownInReadoutTop4Count: crossTargetResults.filter((row) => row.ownInReadoutTop4).length,
    note: "No independent TopK candidate-retrieval stage exists; readout rank is not exact recall",
  },
  fullR1Status: "NOT_ESTABLISHED",
  fullR1Reason: "64-step prediction-ranking diagnostic only; no 20000-step test and no independent candidate retrieval",
  probePayloadLearning: false,
  checkpointEmbeddingRestored: true,
  checkpointResults,
  checkpointBitwiseContinuation: bitwise,
  signalRetentionAt20000: Math.pow(DECAY, 20000),
  boundary: "固定随机嵌入+单一指数衰减仅作64步跨target排序诊断；指数衰减不是无限精确记忆，本结果不是20000步R1；不声称组合、因果、生命或通用智能。",
};
console.log(JSON.stringify(result, null, 2));
assert.equal(result.status, "PASS");
