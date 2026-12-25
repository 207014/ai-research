"use strict";

const B = 3;
const SURFACES = ["s1", "s2", "s3", "s4"];
const TEST_SURFACES = ["s1", "s3", "s4"];
const TRUE_MAPS = {
  s1: [0, 1, 2],
  s2: [0, 1, 2],
  s3: [1, 0, 2],
  s4: [1, 2, 0],
};
const NOISE = 0.05;
const REPEATS = 20;
const SEEDS = [11, 23, 37, 51, 73];
const OPERATOR_NAMES = ["leftAfterRight", "rightAfterLeft", "ignoreRight", "ignoreLeft"];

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

function noisyOutcome(rng, truth) {
  if (rng() < 1 - NOISE) return truth;
  const alternatives = Array.from({ length: B }, (_, index) => index).filter((index) => index !== truth);
  return alternatives[Math.floor(rng() * alternatives.length)];
}

function leaf(surface) {
  return { kind: "leaf", surface };
}

function node(left, right) {
  return { kind: "node", left, right };
}

function expressionKey(expression) {
  if (expression.kind === "leaf") return expression.surface;
  return `(${expressionKey(expression.left)} o ${expressionKey(expression.right)})`;
}

function applyOperator(name, left, right, binding) {
  if (name === "leftAfterRight") return left[right[binding]];
  if (name === "rightAfterLeft") return right[left[binding]];
  if (name === "ignoreRight") return left[binding];
  return right[binding];
}

function trueEvaluate(expression, binding) {
  if (expression.kind === "leaf") return TRUE_MAPS[expression.surface][binding];
  return trueEvaluate(expression.left, trueEvaluate(expression.right, binding));
}

function trueMap(expression) {
  return Array.from({ length: B }, (_, binding) => trueEvaluate(expression, binding));
}

function properBinarySubtreeKeys(expression) {
  if (expression.kind === "leaf") return [];
  const keys = [];
  if (expression.left.kind === "node") keys.push(expressionKey(expression.left));
  if (expression.right.kind === "node") keys.push(expressionKey(expression.right));
  return keys.concat(properBinarySubtreeKeys(expression.left), properBinarySubtreeKeys(expression.right));
}

function leafSurface(expression) {
  while (expression.kind === "node") expression = expression.left;
  return expression.surface;
}

function estimateMaps(atomicRows) {
  const counts = Object.fromEntries(SURFACES.map((surface) => [
    surface,
    Array.from({ length: B }, () => new Array(B).fill(0)),
  ]));
  for (const row of atomicRows) {
    const surface = row.surface || row.expression.surface;
    for (const outcome of row.outcomes) counts[surface][row.binding][outcome] += 1;
  }
  const maps = {};
  for (const surface of SURFACES) {
    maps[surface] = counts[surface].map((row) => {
      let best = 0;
      for (let outcome = 1; outcome < B; outcome += 1) if (row[outcome] > row[best]) best = outcome;
      return best;
    });
  }
  return maps;
}

function clusterMaps(maps) {
  const keys = [...new Set(SURFACES.map((surface) => maps[surface].join(",")))].sort();
  const programs = keys.map((key) => key.split(",").map(Number));
  const surfaceToProgram = Object.fromEntries(SURFACES.map((surface) => [surface, keys.indexOf(maps[surface].join(","))]));
  return { programs, surfaceToProgram };
}

function fitOperator(trainBinary, maps, surfaceToProgram, programs) {
  const likelihoods = {};
  for (const name of OPERATOR_NAMES) {
    let logLikelihood = 0;
    for (const row of trainBinary) {
      const left = programs[surfaceToProgram[row.expression.left.surface]];
      const right = programs[surfaceToProgram[row.expression.right.surface]];
      const prediction = applyOperator(name, left, right, row.binding);
      for (const outcome of row.outcomes) {
        logLikelihood += Math.log(outcome === prediction ? 1 - NOISE : NOISE / (B - 1));
      }
    }
    likelihoods[name] = logLikelihood;
  }
  let selected = OPERATOR_NAMES[0];
  for (const name of OPERATOR_NAMES) if (likelihoods[name] > likelihoods[selected]) selected = name;
  return { selected, likelihoods };
}

function evaluateWithStack(expression, binding, maps, surfaceToProgram, programs, operator) {
  const stack = [{ kind: "eval", expression, binding }];
  let value = null;
  while (stack.length > 0) {
    const frame = stack.pop();
    if (frame.kind === "leaf") {
      value = programs[surfaceToProgram[frame.surface]][frame.binding];
      continue;
    }
    if (frame.kind === "applyLeft") {
      stack.push({ kind: "eval", expression: frame.left, binding: value });
      continue;
    }
    if (frame.expression.kind === "leaf") {
      value = programs[surfaceToProgram[frame.expression.surface]][frame.binding];
      continue;
    }
    stack.push({ kind: "applyLeft", left: frame.expression.left });
    stack.push({ kind: "eval", expression: frame.expression.right, binding: frame.binding });
  }
  return value;
}

function depth1Evaluate(expression, binding, maps, surfaceToProgram, programs, operator) {
  if (expression.kind === "leaf") return programs[surfaceToProgram[expression.surface]][binding];
  if (expression.left.kind === "leaf" && expression.right.kind === "leaf") {
    const left = programs[surfaceToProgram[expression.left.surface]];
    const right = programs[surfaceToProgram[expression.right.surface]];
    return applyOperator(operator, left, right, binding);
  }
  return programs[surfaceToProgram[leafSurface(expression)]][binding];
}

function predictionDistribution(prediction) {
  return Array.from({ length: B }, (_, outcome) => outcome === prediction ? 1 - NOISE : NOISE / (B - 1));
}

function uniformDistribution() {
  return new Array(B).fill(1 / B);
}

function nll(distribution, outcome) {
  return -Math.log(Math.max(distribution[outcome], 1e-300));
}

function makeRows(rng, expressions) {
  const rows = [];
  for (const expression of expressions) {
    for (let binding = 0; binding < B; binding += 1) {
      const truth = trueEvaluate(expression, binding);
      const outcomes = Array.from({ length: REPEATS }, () => noisyOutcome(rng, truth));
      rows.push({ expression, binding, truth, outcomes, key: expressionKey(expression) });
    }
  }
  return rows;
}

function flatPrediction(row, table) {
  const counts = table.get(`${row.key}|${row.binding}`);
  if (!counts) return null;
  let best = 0;
  for (let outcome = 1; outcome < B; outcome += 1) if (counts[outcome] > counts[best]) best = outcome;
  return best;
}

function buildFlatTable(rows) {
  const table = new Map();
  for (const row of rows) {
    const key = `${row.key}|${row.binding}`;
    if (!table.has(key)) table.set(key, new Array(B).fill(0));
    const counts = table.get(key);
    for (const outcome of row.outcomes) counts[outcome] += 1;
  }
  return table;
}

function rowMetrics(row, predictor) {
  let correct = 0;
  let totalNll = 0;
  for (const outcome of row.outcomes) {
    const prediction = predictor(row);
    const distribution = prediction === null ? uniformDistribution() : predictionDistribution(prediction);
    if (prediction === outcome) correct += 1;
    totalNll += nll(distribution, outcome);
  }
  return { accuracy: correct / row.outcomes.length, nll: totalNll / row.outcomes.length };
}

function detailedRowMetrics(row, predictor) {
  const prediction = predictor(row);
  let correct = 0;
  let totalNll = 0;
  const errorOutcomes = new Array(B).fill(0);
  for (const outcome of row.outcomes) {
    const distribution = prediction === null ? uniformDistribution() : predictionDistribution(prediction);
    if (prediction === outcome) correct += 1;
    else errorOutcomes[outcome] += 1;
    totalNll += nll(distribution, outcome);
  }
  return {
    expression: row.key,
    binding: row.binding,
    truth: row.truth,
    prediction,
    predictionMatchesTruth: prediction === row.truth,
    correct,
    trials: row.outcomes.length,
    errors: row.outcomes.length - correct,
    accuracy: correct / row.outcomes.length,
    nll: totalNll / row.outcomes.length,
    errorOutcomes,
  };
}

function microMetrics(rows, predictor) {
  let correct = 0;
  let totalNll = 0;
  let count = 0;
  for (const row of rows) {
    const metrics = rowMetrics(row, predictor);
    correct += metrics.accuracy * row.outcomes.length;
    totalNll += metrics.nll * row.outcomes.length;
    count += row.outcomes.length;
  }
  return { correct, accuracy: correct / count, nll: totalNll / count, outcomes: count };
}

function macroMetrics(rows, predictor) {
  const groups = new Map();
  for (const row of rows) {
    const key = `${trueMap(row.expression).join(",")}|${row.binding}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(rowMetrics(row, predictor));
  }
  const groupMetrics = [...groups.values()].map((metrics) => ({
    accuracy: metrics.reduce((sum, row) => sum + row.accuracy, 0) / metrics.length,
    nll: metrics.reduce((sum, row) => sum + row.nll, 0) / metrics.length,
  }));
  return {
    accuracy: groupMetrics.reduce((sum, row) => sum + row.accuracy, 0) / groupMetrics.length,
    nll: groupMetrics.reduce((sum, row) => sum + row.nll, 0) / groupMetrics.length,
    functionalBindingGroups: groupMetrics.length,
  };
}

function mapErrorBound() {
  const cellBound = 2 * Math.exp(-2 * REPEATS * ((1 - NOISE) - NOISE / (B - 1)) ** 2);
  return { perCellHoeffdingBound: cellBound, unionBound12Cells: Math.min(1, SURFACES.length * B * cellBound) };
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

const trainBinaryExpressions = [
  node(leaf("s1"), leaf("s3")),
  node(leaf("s3"), leaf("s1")),
  node(leaf("s3"), leaf("s4")),
  node(leaf("s4"), leaf("s3")),
];
const testBinaryExpressions = [
  node(leaf("s1"), leaf("s1")),
  node(leaf("s4"), leaf("s4")),
  node(leaf("s3"), leaf("s3")),
  node(leaf("s1"), leaf("s4")),
  node(leaf("s4"), leaf("s1")),
];
const testAExpressions = [
  node(node(leaf("s1"), leaf("s3")), leaf("s1")),
  node(node(leaf("s3"), leaf("s1")), leaf("s3")),
  node(node(leaf("s3"), leaf("s4")), leaf("s4")),
];
const testBExpressions = [
  node(node(leaf("s1"), leaf("s4")), leaf("s3")),
  node(node(leaf("s4"), leaf("s1")), leaf("s4")),
  node(node(leaf("s1"), leaf("s1")), leaf("s3")),
  node(node(leaf("s4"), leaf("s4")), leaf("s1")),
];
const allTestExpressions = testBinaryExpressions.concat(testAExpressions, testBExpressions);
const bound = mapErrorBound();
const seedResults = [];

for (const seed of SEEDS) {
  const rng = xorshift(seed);
  const atomicRows = makeRows(rng, SURFACES.map(leaf));
  const trainBinaryRows = makeRows(rng, trainBinaryExpressions);
  const testBinaryRows = makeRows(rng, testBinaryExpressions);
  const testARows = makeRows(rng, testAExpressions);
  const testBRows = makeRows(rng, testBExpressions);
  const allTestRows = testBinaryRows.concat(testARows, testBRows);
  const maps = estimateMaps(atomicRows);
  const exactMapCells = SURFACES.reduce((sum, surface) =>
    sum + maps[surface].filter((value, binding) => value === TRUE_MAPS[surface][binding]).length, 0);
  const { programs, surfaceToProgram } = clusterMaps(maps);
  const operator = fitOperator(trainBinaryRows, maps, surfaceToProgram, programs);
  const sortedOperatorLikelihoods = Object.values(operator.likelihoods).sort((a, b) => b - a);
  const operatorLikelihoodMargin = sortedOperatorLikelihoods[0] - sortedOperatorLikelihoods[1];
  const flatTable = buildFlatTable(atomicRows.concat(trainBinaryRows));

  const compositionPredictor = (row) => evaluateWithStack(row.expression, row.binding, maps, surfaceToProgram, programs, operator.selected);
  const flatPredictor = (row) => flatPrediction(row, flatTable);
  const rootPredictor = (row) => programs[surfaceToProgram[leafSurface(row.expression)]][row.binding];
  const depth1Predictor = (row) => depth1Evaluate(row.expression, row.binding, maps, surfaceToProgram, programs, operator.selected);

  const binaryComposition = macroMetrics(testBinaryRows, compositionPredictor);
  const testAComposition = macroMetrics(testARows, compositionPredictor);
  const testBComposition = macroMetrics(testBRows, compositionPredictor);
  const nestedComposition = macroMetrics(testARows.concat(testBRows), compositionPredictor);
  const flat = microMetrics(allTestRows, flatPredictor);
  const root = microMetrics(allTestRows, rootPredictor);
  const depth1 = microMetrics(allTestRows, depth1Predictor);
  const depth1Nested = microMetrics(testARows.concat(testBRows), depth1Predictor);
  const composition = microMetrics(allTestRows, compositionPredictor);

  const testOutcomes = composition.outcomes;
  const compositionalMdl = composition.nll + 44 * Math.LN2 / testOutcomes;
  const flatMdl = flat.nll + 74 * Math.LN2 / testOutcomes;
  const rootMdl = root.nll + 34 * Math.LN2 / testOutcomes;
  const depth1Mdl = depth1.nll + 36 * Math.LN2 / testOutcomes;

  const trainPairs = new Set(atomicRows.concat(trainBinaryRows).map((row) => `${row.key}|${row.binding}`));
  const testPairsDisjoint = allTestRows.every((row) => !trainPairs.has(`${row.key}|${row.binding}`));
  const aliasAbsent = allTestRows.every((row) => !expressionKey(row.expression).includes("s2"));
  const trainSubtreeKeys = new Set(trainBinaryExpressions.map(expressionKey));
  const testAAllSeen = testAExpressions.every((expression) =>
    properBinarySubtreeKeys(expression).every((key) => trainSubtreeKeys.has(key)));
  const testBHasUnseen = testBExpressions.some((expression) =>
    properBinarySubtreeKeys(expression).some((key) => !trainSubtreeKeys.has(key)));
  const aliasClusterPurity = maps.s1.join(",") === maps.s2.join(",");
  const differentProgramsNotMerged = new Set(SURFACES.filter((surface) => surface !== "s2").map((surface) => maps[surface].join(","))).size === 3;

  seedResults.push({
    seed,
    exactMapCells,
    totalMapCells: SURFACES.length * B,
    estimatedMaps: maps,
    canonicalPrograms: programs,
    surfaceToProgram,
    aliasClusterPurity,
    differentProgramsNotMerged,
    operatorLikelihoods: operator.likelihoods,
    selectedOperator: operator.selected,
    operatorLikelihoodMargin,
    binary: binaryComposition,
    testA: testAComposition,
    testB: testBComposition,
    testAMicro: microMetrics(testARows, compositionPredictor),
    testBMicro: microMetrics(testBRows, compositionPredictor),
    testADetails: testARows.map((row) => detailedRowMetrics(row, compositionPredictor)),
    testBDetails: testBRows.map((row) => detailedRowMetrics(row, compositionPredictor)),
    nested: nestedComposition,
    composition,
    flat,
    root,
    depth1,
    depth1Nested,
    nllGainVsFlat: flat.nll - composition.nll,
    nllGainVsRoot: root.nll - composition.nll,
    nestedNllGainVsDepth1: depth1Nested.nll - nestedComposition.nll,
    mdl: { compositionalMdl, flatMdl, rootMdl, depth1Mdl, learnedStructureBits: 34, fixedDslStackNoiseBits: 10 },
    mdlGainVsFlat: flatMdl - compositionalMdl,
    mdlGainVsRoot: rootMdl - compositionalMdl,
    mdlGainVsDepth1: depth1Mdl - compositionalMdl,
    leakage: { testPairsDisjoint, aliasAbsent, testAProperSubtreesSeen: testAAllSeen, testBHasUnseenProperSubtree: testBHasUnseen },
  });
}

const aggregate = {
  meanExactMapCells: mean(seedResults.map((row) => row.exactMapCells)),
  meanBinaryAccuracy: mean(seedResults.map((row) => row.binary.accuracy)),
  meanTestAAccuracy: mean(seedResults.map((row) => row.testA.accuracy)),
  meanTestBAccuracy: mean(seedResults.map((row) => row.testB.accuracy)),
  meanNestedAccuracy: mean(seedResults.map((row) => row.nested.accuracy)),
  meanNllGainVsFlat: mean(seedResults.map((row) => row.nllGainVsFlat)),
  meanNllGainVsRoot: mean(seedResults.map((row) => row.nllGainVsRoot)),
  meanNestedNllGainVsDepth1: mean(seedResults.map((row) => row.nestedNllGainVsDepth1)),
  meanMdlGainVsFlat: mean(seedResults.map((row) => row.mdlGainVsFlat)),
  meanMdlGainVsRoot: mean(seedResults.map((row) => row.mdlGainVsRoot)),
  meanMdlGainVsDepth1: mean(seedResults.map((row) => row.mdlGainVsDepth1)),
  allOperatorsRecovered: seedResults.every((row) => row.selectedOperator === "leftAfterRight"),
  minOperatorLikelihoodMargin: Math.min(...seedResults.map((row) => row.operatorLikelihoodMargin)),
  allSeedsCompositionThreshold: seedResults.every((row) => row.testA.accuracy >= 0.94 && row.testB.accuracy >= 0.94),
  allSeedPredictionGainsPositive: seedResults.every((row) => row.nllGainVsFlat > 0 && row.nllGainVsRoot > 0 && row.nestedNllGainVsDepth1 > 0),
  allSeedMdlGainsPositive: seedResults.every((row) => row.mdlGainVsFlat > 0 && row.mdlGainVsRoot > 0 && row.mdlGainVsDepth1 > 0),
  allLeakageChecks: seedResults.every((row) => Object.values(row.leakage).every(Boolean)),
  allMapChecks: seedResults.every((row) => row.exactMapCells === row.totalMapCells && row.aliasClusterPurity && row.differentProgramsNotMerged),
};

const gates = {
  MapRecovery: aggregate.allMapChecks,
  OperatorRecovery: aggregate.allOperatorsRecovered && aggregate.minOperatorLikelihoodMargin >= 1e-6,
  Composition: aggregate.meanTestAAccuracy >= 0.94 && aggregate.meanTestBAccuracy >= 0.94 && aggregate.allSeedsCompositionThreshold,
  Prediction: aggregate.meanNllGainVsFlat >= 0.5
    && aggregate.meanNllGainVsRoot >= 0.1
    && aggregate.meanNestedNllGainVsDepth1 >= 0.2
    && aggregate.allSeedPredictionGainsPositive,
  Mdl: aggregate.meanMdlGainVsFlat > 0 && aggregate.meanMdlGainVsRoot > 0 && aggregate.meanMdlGainVsDepth1 > 0 && aggregate.allSeedMdlGainsPositive,
  Leakage: aggregate.allLeakageChecks,
};
const overall = Object.values(gates).every(Boolean);
const allDetails = seedResults.flatMap((row) => row.testADetails.concat(row.testBDetails));
const predictionMismatchCells = allDetails.filter((row) => !row.predictionMatchesTruth).length;
const totalObservedErrors = allDetails.reduce((sum, row) => sum + row.errors, 0);
const mechanismAttributedErrors = allDetails.filter((row) => !row.predictionMatchesTruth)
  .reduce((sum, row) => sum + row.errors, 0);
const noiseAttributedErrors = totalObservedErrors - mechanismAttributedErrors;

const result = {
  status: overall ? "PASS" : "FAIL",
  protocol: "INDUCED-OPERATOR-COMPOSITION-V1",
  parameters: { B, surfaces: SURFACES, testSurfaces: TEST_SURFACES, noise: NOISE, repeats: REPEATS, seeds: SEEDS },
  atomicMapErrorBound: bound,
  randomBaseline: { accuracy: 1 / B, nll: Math.log(B) },
  seedResults,
  aggregate,
  gates,
  errorAttribution: {
    cells: allDetails.length,
    predictionMismatchCells,
    totalObservedErrors,
    mechanismAttributedErrors,
    noiseAttributedErrors,
  },
  boundary: "Fixed visible-tree DSL with induced atom maps and operator law; not emergent grammar/stack, open program induction, macro growth, real semantics, G2/G7, digital life, or 通用智能.",
};

console.log(JSON.stringify(result, null, 2));
if (!overall) process.exitCode = 1;
