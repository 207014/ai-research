"use strict";

const assert = require("node:assert/strict");

const B = 3;
const ATOMS = ["a", "b", "c", "d"];
const ATOM_MAPS = {
  a: [0, 1, 2],
  b: [1, 0, 2],
  c: [1, 2, 0],
  d: [0, 2, 1],
};
const OUTPUT_NOISE = 0.05;
const SIDE_PROBABILITY = 0.2;
const REPETITIONS = 3000;
const FUTURE_REPETITIONS = 4000;
const FAMILY_DELTA = 0.05;
const OUTPUT_TOLERANCE = 0.12;
const SIDE_EFFECT_TOLERANCE = 0.08;
const FUTURE_MARGIN = 0.05;
const TOKEN_BITS = 3;
const SCHEMA_ID_BITS = 4;
const ARGUMENT_BITS = 3;
const SELECTION_BITS = 1;
const COMPUTE_COST_BITS = 2;
const CALL_BITS = SCHEMA_ID_BITS + ARGUMENT_BITS;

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

function sampleCategorical(rng, probabilities) {
  const draw = rng();
  let cumulative = 0;
  for (let index = 0; index < probabilities.length; index += 1) {
    cumulative += probabilities[index];
    if (draw <= cumulative) return index;
  }
  return probabilities.length - 1;
}

function leaf(name) {
  return { kind: "leaf", name };
}

function wildcard() {
  return { kind: "wildcard" };
}

function node(left, right) {
  return { kind: "node", left, right };
}

function treeKey(tree) {
  if (tree.kind === "leaf") return tree.name;
  if (tree.kind === "wildcard") return "X";
  return `(${treeKey(tree.left)} o ${treeKey(tree.right)})`;
}

function stream(tree) {
  if (tree.kind === "leaf") return [tree.name];
  if (tree.kind === "wildcard") return ["X"];
  return ["CALL", ...stream(tree.left), ...stream(tree.right), "RET"];
}

function parseAll(tokens) {
  if (tokens.length === 0) return [];
  if (tokens[0] !== "CALL") {
    return ATOMS.includes(tokens[0]) && tokens.length === 1 ? [leaf(tokens[0])] : [];
  }
  if (tokens[tokens.length - 1] !== "RET") return [];
  const parses = [];
  for (let split = 1; split < tokens.length - 1; split += 1) {
    const leftParses = parseAll(tokens.slice(1, split));
    const rightParses = parseAll(tokens.slice(split, tokens.length - 1));
    for (const left of leftParses) {
      for (const right of rightParses) parses.push(node(left, right));
    }
  }
  return parses;
}

function evaluate(tree, binding) {
  if (tree.kind === "leaf") return ATOM_MAPS[tree.name][binding];
  if (tree.kind === "call") return evaluate(instantiate(tree.schema, tree.argument), binding);
  return evaluate(tree.left, evaluate(tree.right, binding));
}

function functionKey(tree) {
  return Array.from({ length: B }, (_, binding) => evaluate(tree, binding)).join(",");
}

function matchPattern(tree, pattern) {
  if (pattern.kind === "wildcard") return tree.kind === "leaf" ? tree.name : null;
  if (pattern.kind === "leaf") return tree.kind === "leaf" && tree.name === pattern.name ? "" : null;
  if (tree.kind !== "node") return null;
  const left = matchPattern(tree.left, pattern.left);
  if (left === null) return null;
  const right = matchPattern(tree.right, pattern.right);
  if (right === null) return null;
  return left || right;
}

function instantiate(pattern, substitution) {
  if (pattern.kind === "wildcard") return leaf(substitution);
  if (pattern.kind === "leaf") return pattern;
  return node(instantiate(pattern.left, substitution), instantiate(pattern.right, substitution));
}

function rewriteWithPattern(tree, pattern) {
  const substitution = matchPattern(tree, pattern);
  if (substitution !== null) return { kind: "call", schema: pattern, argument: substitution };
  if (tree.kind !== "node") return tree;
  return node(rewriteWithPattern(tree.left, pattern), rewriteWithPattern(tree.right, pattern));
}

function collectMatches(tree, pattern, path = "root") {
  const substitution = matchPattern(tree, pattern);
  if (substitution !== null) return [{ substitution, context: path }];
  if (tree.kind !== "node") return [];
  return collectMatches(tree.left, pattern, `${path}.L`)
    .concat(collectMatches(tree.right, pattern, `${path}.R`));
}

function tokenCount(tree) {
  if (tree.kind !== "node") return 1;
  return 2 + tokenCount(tree.left) + tokenCount(tree.right);
}

function encodeWithPattern(tree, pattern) {
  if (matchPattern(tree, pattern) !== null) return CALL_BITS;
  if (tree.kind !== "node") return TOKEN_BITS;
  return 2 * TOKEN_BITS + encodeWithPattern(tree.left, pattern) + encodeWithPattern(tree.right, pattern);
}

function expectedDistribution(truth) {
  return Array.from({ length: B }, (_, outcome) =>
    outcome === truth ? 1 - OUTPUT_NOISE : OUTPUT_NOISE / (B - 1));
}

function equivalenceStatus(observed, expected, epsilon, tolerance) {
  const deviation = Math.abs(observed - expected);
  if (deviation + epsilon <= tolerance) return "PASS";
  if (deviation - epsilon > tolerance) return "FAIL";
  return "PENDING";
}

function futureStatus(meanDelta, epsilon, margin) {
  if (meanDelta + epsilon < margin) return "PASS";
  if (meanDelta - epsilon >= margin) return "FAIL";
  return "PENDING";
}

function combineGates(gates) {
  const values = Object.values(gates);
  if (values.includes("FAIL")) return "REJECT";
  if (values.includes("PENDING")) return "PENDING";
  return "ACCEPT";
}

const pattern = node(wildcard(), leaf("c"));
assert.equal(matchPattern(node(leaf("a"), leaf("d")), pattern), null);
assert.equal(collectMatches(node(leaf("a"), leaf("d")), pattern).length, 0);
assert.equal(rewriteWithPattern(node(leaf("a"), leaf("c")), pattern).kind, "call");
const trainTrees = [
  node(leaf("a"), leaf("c")),
  node(leaf("b"), leaf("c")),
  node(leaf("a"), node(leaf("b"), leaf("c"))),
  node(node(leaf("a"), leaf("c")), leaf("a")),
  node(node(leaf("b"), leaf("c")), leaf("a")),
];
const validationTrees = [
  node(leaf("d"), leaf("c")),
  node(leaf("c"), leaf("d")),
  node(leaf("a"), node(leaf("d"), leaf("c"))),
  node(node(leaf("d"), leaf("c")), leaf("b")),
  node(leaf("b"), node(leaf("d"), leaf("c"))),
];
const futureTrees = [
  node(leaf("d"), leaf("c")),
  node(node(leaf("d"), leaf("c")), leaf("a")),
  node(leaf("a"), node(leaf("d"), leaf("c"))),
  node(leaf("b"), node(leaf("d"), leaf("c"))),
  node(node(leaf("d"), leaf("c")), leaf("d")),
];

function evaluateCase(name, options = {}) {
  const repetitions = options.repetitions !== undefined ? options.repetitions : REPETITIONS;
  const futureRepetitions = options.futureRepetitions !== undefined ? options.futureRepetitions : FUTURE_REPETITIONS;
  const headerBits = options.headerBits !== undefined ? options.headerBits : 16;
  const overheadBits = headerBits + SELECTION_BITS + COMPUTE_COST_BITS;
  const rng = xorshift(options.seed !== undefined ? options.seed : 20261127);
  const allTrees = trainTrees.concat(validationTrees, futureTrees);
  const parseCounts = allTrees.map((tree) => parseAll(stream(tree)).length);
  const rewriteChecks = allTrees.map((tree) => ({
    original: functionKey(tree),
    rewritten: functionKey(rewriteWithPattern(tree, pattern)),
  }));
  const g1 = parseCounts.every((count) => count === 1)
    && rewriteChecks.every((row) => row.original === row.rewritten) ? "PASS" : "FAIL";

  const occurrences = trainTrees.flatMap((tree) => collectMatches(tree, pattern));
  const contextCounts = new Map();
  for (const row of occurrences) contextCounts.set(row.context, (contextCounts.get(row.context) || 0) + 1);
  const contexts = [...contextCounts.keys()];
  const substitutions = [...new Set(occurrences.map((row) => row.substitution))];
  const minimumSupport = 1;
  const supportOk = contexts.every((context) => contextCounts.get(context) >= minimumSupport);
  const leaveOneOutOk = contexts.every((removed) => {
    const remaining = occurrences.filter((row) => row.context !== removed);
    return new Set(remaining.map((row) => row.context)).size >= 2
      && new Set(remaining.map((row) => row.substitution)).size >= 2;
  });
  const g2 = contexts.length >= 2 && substitutions.length >= 2 && supportOk && leaveOneOutOk ? "PASS" : "FAIL";

  const comparisonCount = occurrences.length * B * (B + 1);
  const epsilon = Math.sqrt(Math.log(2 * comparisonCount / FAMILY_DELTA) / (2 * repetitions));
  const minimumOutputN = Math.ceil(2 * Math.log(2 * comparisonCount / FAMILY_DELTA) / (OUTPUT_TOLERANCE * OUTPUT_TOLERANCE));
  const minimumSideEffectN = Math.ceil(2 * Math.log(2 * comparisonCount / FAMILY_DELTA) / (SIDE_EFFECT_TOLERANCE * SIDE_EFFECT_TOLERANCE));
  const localPowerAdequate = repetitions >= Math.max(minimumOutputN, minimumSideEffectN);
  const localChecks = [];
  for (const occurrence of occurrences) {
    for (let binding = 0; binding < B; binding += 1) {
      const schemaTruth = evaluate(instantiate(pattern, occurrence.substitution), binding);
      const observedTruth = options.functionalConflict && occurrence.context === "root.R"
        ? (schemaTruth + 1) % B
        : schemaTruth;
      const expected = expectedDistribution(schemaTruth);
      const samplingDistribution = expectedDistribution(observedTruth);
      const counts = new Array(B).fill(0);
      for (let repeat = 0; repeat < repetitions; repeat += 1) {
        counts[sampleCategorical(rng, samplingDistribution)] += 1;
      }
      for (let outcome = 0; outcome < B; outcome += 1) {
        const observed = counts[outcome] / repetitions;
        localChecks.push({
          kind: "output",
          context: occurrence.context,
          substitution: occurrence.substitution,
          binding,
          outcome,
          count: counts[outcome],
          schemaTruth,
          observedTruth,
          observed,
          expected: expected[outcome],
          status: equivalenceStatus(observed, expected[outcome], epsilon, OUTPUT_TOLERANCE),
        });
      }
      const samplingSideProbability = options.sideEffectConflict && occurrence.context === "root.R" ? 0.8 : SIDE_PROBABILITY;
      let sideCount = 0;
      for (let repeat = 0; repeat < repetitions; repeat += 1) if (rng() < samplingSideProbability) sideCount += 1;
      const observedSide = sideCount / repetitions;
      localChecks.push({
        kind: "sideEffect",
        context: occurrence.context,
        substitution: occurrence.substitution,
        binding,
        count: sideCount,
        samplingProbability: samplingSideProbability,
        observed: observedSide,
        expected: SIDE_PROBABILITY,
        status: equivalenceStatus(observedSide, SIDE_PROBABILITY, epsilon, SIDE_EFFECT_TOLERANCE),
      });
    }
  }
  const g3 = localChecks.some((row) => row.status === "FAIL")
    ? "FAIL"
    : !localPowerAdequate || localChecks.some((row) => row.status === "PENDING") ? "PENDING" : "PASS";

  const validationInlineBits = validationTrees.reduce((sum, tree) => sum + tokenCount(tree) * TOKEN_BITS, 0);
  const validationCallBits = validationTrees.reduce((sum, tree) => sum + encodeWithPattern(tree, pattern), 0);
  const validationGain = validationInlineBits - (overheadBits + validationCallBits);
  const g4 = validationGain > 0 ? "PASS" : "FAIL";

  const futureByContext = new Map();
  for (const tree of futureTrees) {
    for (const occurrence of collectMatches(tree, pattern)) {
      if (!futureByContext.has(occurrence.context)) futureByContext.set(occurrence.context, []);
      futureByContext.get(occurrence.context).push({ tree, substitution: occurrence.substitution });
    }
  }
  const futureChecks = [];
  for (const [context, rows] of futureByContext) {
    let baselineNllSum = 0;
    let candidateNllSum = 0;
    let count = 0;
    for (const row of rows) {
      for (let binding = 0; binding < B; binding += 1) {
        const truth = evaluate(instantiate(pattern, row.substitution), binding);
        const baseline = expectedDistribution(truth);
        const candidate = options.futureDegradation ? new Array(B).fill(1 / B) : baseline;
        for (let repeat = 0; repeat < futureRepetitions; repeat += 1) {
          const outcome = sampleCategorical(rng, baseline);
          const baselineNll = -Math.log(baseline[outcome]);
          const candidateNll = -Math.log(candidate[outcome]);
          baselineNllSum += baselineNll;
          candidateNllSum += candidateNll;
          count += 1;
        }
      }
    }
    const meanDelta = (candidateNllSum - baselineNllSum) / count;
    const futureEpsilon = Math.sqrt(Math.log(2 * futureByContext.size / FAMILY_DELTA) / (2 * count));
    futureChecks.push({
      context,
      count,
      baselineMeanNll: baselineNllSum / count,
      candidateMeanNll: candidateNllSum / count,
      meanDelta,
      epsilon: futureEpsilon,
      status: futureStatus(meanDelta, futureEpsilon, FUTURE_MARGIN),
    });
  }
  const futureCodeGain = futureTrees.reduce((sum, tree) => sum + tokenCount(tree) * TOKEN_BITS, 0)
    - (overheadBits + futureTrees.reduce((sum, tree) => sum + encodeWithPattern(tree, pattern), 0));
  const minimumFutureN = Math.ceil(2 * Math.log(2 * futureByContext.size / FAMILY_DELTA) / (FUTURE_MARGIN * FUTURE_MARGIN));
  const futurePowerAdequate = futureChecks.every((row) => row.count >= minimumFutureN);
  const g5 = futureChecks.some((row) => row.status === "FAIL") || futureCodeGain <= 0
    ? "FAIL"
    : !futurePowerAdequate || futureChecks.some((row) => row.status === "PENDING") ? "PENDING" : "PASS";

  const gates = { G1BoundaryAndRewrite: g1, G2IndependentRepetition: g2, G3NoisyLocalConsistency: g3, G4ValidationNetCodeGain: g4, G5FutureNoninferiority: g5 };
  return {
    name,
    decision: combineGates(gates),
    gates,
    evidence: {
      parseCounts,
      rewriteChecks,
      occurrences,
      contextCounts: Object.fromEntries(contextCounts),
      contexts,
      substitutions,
      minimumSupport,
      supportOk,
      leaveOneOutOk,
      repetitions,
      futureRepetitions,
      comparisonCount,
      localEpsilon: epsilon,
      minimumOutputN,
      minimumSideEffectN,
      localPowerAdequate,
      localChecks,
      headerBits,
      overheadBits,
      validationInlineBits,
      validationCallBits,
      validationGain,
      futureCodeGain,
      minimumFutureN,
      futurePowerAdequate,
      futureChecks,
    },
  };
}

const cases = [
  evaluateCase("positive"),
  evaluateCase("functionalConflict", { functionalConflict: true }),
  evaluateCase("sideEffectConflict", { sideEffectConflict: true }),
  evaluateCase("noTotalCodeGain", { headerBits: 100 }),
  evaluateCase("futureDegradation", { futureDegradation: true }),
  evaluateCase("lowPower", { repetitions: 20, futureRepetitions: 20 }),
];
const expected = {
  positive: "ACCEPT",
  functionalConflict: "REJECT",
  sideEffectConflict: "REJECT",
  noTotalCodeGain: "REJECT",
  futureDegradation: "REJECT",
  lowPower: "PENDING",
};
const checks = cases.map((row) => ({ name: row.name, expected: expected[row.name], actual: row.decision, matches: row.decision === expected[row.name] }));
const overall = checks.every((row) => row.matches);

const result = {
  status: overall ? "PASS" : "FAIL",
  protocol: "NOISY-GRAMMAR-GROWTH-GATE-V1",
  evidenceClass: "fixed-pattern stochastic logic unit test with sampled observations and confidence intervals; not grammar induction or learned future prediction",
  validationMode: "fixed validation trees disjoint from training trees; used for G1 safety and G4 total-code gain, never for fitting",
  futureDeltaMode: "paired NLL measured on newly sampled future observations; candidate and baseline distributions are fixed before sampling",
  powerDefinition: "minimum sample size bounds the Hoeffding interval half-width by tolerance; it is not 80% hypothesis-test power",
  parameters: { B, outputNoise: OUTPUT_NOISE, sideEffectProbability: SIDE_PROBABILITY, repetitions: REPETITIONS, futureRepetitions: FUTURE_REPETITIONS, seed: 20261127, familyDelta: FAMILY_DELTA, outputTolerance: OUTPUT_TOLERANCE, sideEffectTolerance: SIDE_EFFECT_TOLERANCE, futureMargin: FUTURE_MARGIN },
  cases,
  checks,
  boundary: "Fixed prefix encoding, fixed candidate pattern, stochastic categorical outputs, Bernoulli side effects, bounded NLL, and Hoeffding intervals. Candidate predictions are schema-induced rather than learned; side effects are equivalence probes, not a real cost model. Does not prove grammar/stack emergence, unbounded side effects, real semantics, G2/G7, digital life, or 通用智能.",
};

console.log(JSON.stringify(result, null, 2));
assert.equal(result.status, "PASS");
