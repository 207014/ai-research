"use strict";

const B = 3;
const SURFACES = ["s1", "s2", "s3", "s4"];
const TRUE_MAPS = {
  s1: [0, 1, 2],
  s2: [1, 0, 2],
  s3: [1, 2, 0],
  s4: [0, 2, 1],
};
const NOISE = 0.05;
const REPEATS = 20;
const SEEDS = [11, 23, 37, 51, 73];
const TOKEN_BITS = 3;
const SCHEMA_ID_BITS = 4;
const ARG_TOKEN_BITS = 3;
const SCHEMA_CALL_BITS = SCHEMA_ID_BITS + ARG_TOKEN_BITS;
const EXACT_ID_BITS = 4;
const EXACT_CALL_BITS = 4;
const OPERATORS = ["leftAfterRight", "rightAfterLeft", "ignoreRight", "ignoreLeft"];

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

function wildcard() {
  return { kind: "wildcard" };
}

function node(left, right) {
  return { kind: "node", left, right };
}

function treeKey(tree) {
  if (tree.kind === "leaf") return tree.surface;
  if (tree.kind === "wildcard") return "X";
  return `(${treeKey(tree.left)} o ${treeKey(tree.right)})`;
}

function toStream(tree) {
  if (tree.kind === "leaf") return [tree.surface];
  if (tree.kind === "wildcard") return ["X"];
  return ["CALL", ...toStream(tree.left), ...toStream(tree.right), "RET"];
}

function parseStream(tokens) {
  let index = 0;
  function parse() {
    const token = tokens[index++];
    if (token === "CALL") {
      const left = parse();
      const right = parse();
      if (tokens[index++] !== "RET") throw new Error("unbalanced CALL/RET stream");
      return node(left, right);
    }
    if (!SURFACES.includes(token)) throw new Error(`unknown stream token: ${token}`);
    return leaf(token);
  }
  const tree = parse();
  if (index !== tokens.length) throw new Error("trailing stream tokens");
  return tree;
}

function applyOperator(name, left, right, binding) {
  if (name === "leftAfterRight") return left[right[binding]];
  if (name === "rightAfterLeft") return right[left[binding]];
  if (name === "ignoreRight") return left[binding];
  return right[binding];
}

function evaluate(tree, binding, maps, operator) {
  if (tree.kind === "leaf") return maps[tree.surface][binding];
  if (operator === "leftAfterRight") {
    return evaluate(tree.left, evaluate(tree.right, binding, maps, operator), maps, operator);
  }
  if (operator === "rightAfterLeft") {
    return evaluate(tree.right, evaluate(tree.left, binding, maps, operator), maps, operator);
  }
  if (operator === "ignoreRight") return evaluate(tree.left, binding, maps, operator);
  return evaluate(tree.right, binding, maps, operator);
}

function functionKey(tree, maps, operator) {
  return Array.from({ length: B }, (_, binding) => evaluate(tree, binding, maps, operator)).join(",");
}

function tokenCount(tree) {
  if (tree.kind !== "node") return 1;
  return 2 + tokenCount(tree.left) + tokenCount(tree.right);
}

function subtrees(tree) {
  if (tree.kind !== "node") return [];
  return [tree, ...subtrees(tree.left), ...subtrees(tree.right)];
}

function replaceLeafWithWildcard(tree, target) {
  if (tree.kind === "leaf") return tree === target ? wildcard() : tree;
  return node(replaceLeafWithWildcard(tree.left, target), replaceLeafWithWildcard(tree.right, target));
}

function leaves(tree) {
  if (tree.kind === "leaf") return [tree];
  if (tree.kind === "wildcard") return [];
  return leaves(tree.left).concat(leaves(tree.right));
}

function instantiate(pattern, substitution) {
  if (pattern.kind === "wildcard") return leaf(substitution);
  if (pattern.kind === "leaf") return pattern;
  return node(instantiate(pattern.left, substitution), instantiate(pattern.right, substitution));
}

function matchPattern(tree, pattern) {
  if (pattern.kind === "wildcard") return tree.kind === "leaf" ? tree.surface : null;
  if (pattern.kind === "leaf") return tree.kind === "leaf" && tree.surface === pattern.surface ? "" : null;
  if (tree.kind !== "node") return null;
  const left = matchPattern(tree.left, pattern.left);
  if (left === null) return null;
  const right = matchPattern(tree.right, pattern.right);
  if (right === null) return null;
  return left || right;
}

function countMatches(tree, pattern) {
  if (matchPattern(tree, pattern) !== null) return 1;
  if (tree.kind !== "node") return 0;
  return countMatches(tree.left, pattern) + countMatches(tree.right, pattern);
}

function encodeWithPattern(tree, pattern, callBits) {
  if (matchPattern(tree, pattern) !== null) return callBits;
  if (tree.kind !== "node") return TOKEN_BITS;
  return 2 * TOKEN_BITS + encodeWithPattern(tree.left, pattern, callBits) + encodeWithPattern(tree.right, pattern, callBits);
}

function evaluateWithPattern(tree, binding, maps, operator, pattern) {
  const substitution = matchPattern(tree, pattern);
  if (substitution !== null) return evaluate(instantiate(pattern, substitution), binding, maps, operator);
  if (tree.kind !== "node") return evaluate(tree, binding, maps, operator);
  const right = evaluateWithPattern(tree.right, binding, maps, operator, pattern);
  return evaluateWithPattern(tree.left, right, maps, operator, pattern);
}

function estimateAtomMaps(atomicRows) {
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

function fitOperator(rows, maps) {
  const likelihoods = {};
  for (const operator of OPERATORS) {
    let logLikelihood = 0;
    for (const row of rows) {
      const prediction = evaluate(row.expression, row.binding, maps, operator);
      for (const outcome of row.outcomes) {
        logLikelihood += Math.log(outcome === prediction ? 1 - NOISE : NOISE / (B - 1));
      }
    }
    likelihoods[operator] = logLikelihood;
  }
  let selected = OPERATORS[0];
  for (const operator of OPERATORS) if (likelihoods[operator] > likelihoods[selected]) selected = operator;
  return { selected, likelihoods };
}

function induceSchema(trainTrees) {
  const candidates = new Map();
  for (const tree of trainTrees) {
    for (const subtree of subtrees(tree)) {
      for (const targetLeaf of leaves(subtree)) {
        const pattern = replaceLeafWithWildcard(subtree, targetLeaf);
        const key = treeKey(pattern);
        if (!candidates.has(key)) candidates.set(key, { pattern, substitutions: [], occurrences: 0 });
        const candidate = candidates.get(key);
        const substitution = matchPattern(subtree, pattern);
        candidate.substitutions.push(substitution);
        candidate.occurrences += 1;
      }
    }
  }
  const evaluated = [...candidates.values()].map((candidate) => {
    const distinct = [...new Set(candidate.substitutions)].sort();
    const inlineBits = tokenCount(candidate.pattern) * TOKEN_BITS;
    const headerBits = inlineBits + SCHEMA_ID_BITS;
    const totalBits = headerBits + candidate.occurrences * SCHEMA_CALL_BITS;
    return {
      pattern: candidate.pattern,
      key: treeKey(candidate.pattern),
      substitutions: candidate.substitutions,
      distinctSubstitutions: distinct,
      occurrences: candidate.occurrences,
      inlineBits,
      headerBits,
      callBits: SCHEMA_CALL_BITS,
      totalBits,
      saving: candidate.occurrences * inlineBits - totalBits,
    };
  }).filter((candidate) => candidate.distinctSubstitutions.length >= 2);
  evaluated.sort((a, b) => b.saving - a.saving || a.key.localeCompare(b.key));
  return evaluated;
}

function induceExactCache(trainTrees) {
  const candidates = new Map();
  for (const tree of trainTrees) {
    for (const subtree of subtrees(tree)) {
      const key = treeKey(subtree);
      if (!candidates.has(key)) candidates.set(key, { pattern: subtree, occurrences: 0 });
      candidates.get(key).occurrences += 1;
    }
  }
  const evaluated = [...candidates.values()].map((candidate) => {
    const inlineBits = tokenCount(candidate.pattern) * TOKEN_BITS;
    const headerBits = inlineBits + EXACT_ID_BITS;
    const totalBits = headerBits + candidate.occurrences * EXACT_CALL_BITS;
    return {
      pattern: candidate.pattern,
      key: treeKey(candidate.pattern),
      occurrences: candidate.occurrences,
      inlineBits,
      headerBits,
      callBits: EXACT_CALL_BITS,
      totalBits,
      saving: candidate.occurrences * inlineBits - totalBits,
    };
  });
  evaluated.sort((a, b) => b.saving - a.saving || a.key.localeCompare(b.key));
  return evaluated;
}

function makeRows(rng, expressions, maps) {
  const rows = [];
  for (const expression of expressions) {
    for (let binding = 0; binding < B; binding += 1) {
      const truth = evaluate(expression, binding, maps, "leftAfterRight");
      const outcomes = Array.from({ length: REPEATS }, () => noisyOutcome(rng, truth));
      rows.push({ expression, binding, truth, outcomes });
    }
  }
  return rows;
}

function metrics(rows, predictor) {
  let correct = 0;
  let totalNll = 0;
  let count = 0;
  for (const row of rows) {
    const prediction = predictor(row.expression, row.binding);
    for (const outcome of row.outcomes) {
      if (prediction === outcome) correct += 1;
      totalNll += -Math.log(outcome === prediction ? 1 - NOISE : NOISE / (B - 1));
      count += 1;
    }
  }
  return { correct, accuracy: correct / count, nll: totalNll / count, outcomes: count };
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

const trainExpressions = [
  node(leaf("s1"), leaf("s3")),
  node(leaf("s2"), leaf("s3")),
  node(leaf("s1"), node(leaf("s2"), leaf("s3"))),
  node(node(leaf("s1"), leaf("s3")), leaf("s1")),
  node(node(leaf("s2"), leaf("s3")), leaf("s1")),
];
const testExpressions = [
  node(leaf("s4"), leaf("s3")),
  node(node(leaf("s4"), leaf("s3")), leaf("s1")),
  node(leaf("s1"), node(leaf("s4"), leaf("s3"))),
  node(leaf("s2"), node(leaf("s4"), leaf("s3"))),
  node(node(leaf("s4"), leaf("s3")), leaf("s4")),
];
const trainTrees = trainExpressions.map((expression) => parseStream(toStream(expression)));
const testTrees = testExpressions.map((expression) => parseStream(toStream(expression)));
const schemaCandidates = induceSchema(trainTrees);
const exactCandidates = induceExactCache(trainTrees);
const selectedSchema = schemaCandidates[0] && schemaCandidates[0].saving > 0 ? schemaCandidates[0] : null;
const selectedExact = exactCandidates[0] && exactCandidates[0].saving > 0 ? exactCandidates[0] : null;
const seedResults = [];

for (const seed of SEEDS) {
  const rng = xorshift(seed);
  const atomicRows = makeRows(rng, SURFACES.map(leaf), TRUE_MAPS);
  const maps = estimateAtomMaps(atomicRows);
  const operatorRows = makeRows(rng, trainExpressions.slice(0, 2), maps);
  const operator = fitOperator(operatorRows, maps);
  const testRows = makeRows(rng, testExpressions, maps);

  const noMacro = metrics(testRows, (expression, binding) => evaluate(expression, binding, maps, operator.selected));
  const schemaMetrics = selectedSchema
    ? metrics(testRows, (expression, binding) => evaluateWithPattern(expression, binding, maps, operator.selected, selectedSchema.pattern))
    : null;
  const exactMetrics = selectedExact
    ? metrics(testRows, (expression, binding) => evaluateWithPattern(expression, binding, maps, operator.selected, selectedExact.pattern))
    : null;
  const schemaPredictionMismatchCells = selectedSchema
    ? testRows.filter((row) =>
      evaluate(row.expression, row.binding, maps, operator.selected)
      !== evaluateWithPattern(row.expression, row.binding, maps, operator.selected, selectedSchema.pattern)).length
    : testRows.length;

  const schemaCallsByTree = testTrees.map((tree) => countMatches(tree, selectedSchema ? selectedSchema.pattern : wildcard()));
  const exactCallsByTree = testTrees.map((tree) => countMatches(tree, selectedExact ? selectedExact.pattern : wildcard()));
  const schemaCoveredTrees = schemaCallsByTree.filter((count) => count > 0).length;
  const unseenSubstitutions = selectedSchema
    ? testTrees.flatMap((tree) => {
      const found = [];
      function visit(node) {
        const substitution = matchPattern(node, selectedSchema.pattern);
        if (substitution !== null) {
          found.push(substitution);
          return;
        }
        if (node.kind === "node") {
          visit(node.left);
          visit(node.right);
        }
      }
      visit(tree);
      return found;
    }).filter((surface) => !selectedSchema.distinctSubstitutions.includes(surface))
    : [];
  const exactFallbackCells = testRows.filter((row) => countMatches(row.expression, selectedExact ? selectedExact.pattern : wildcard()) === 0).length;

  const trainInlineBits = trainTrees.reduce((sum, tree) => sum + tokenCount(tree) * TOKEN_BITS, 0);
  const testInlineBits = testTrees.reduce((sum, tree) => sum + tokenCount(tree) * TOKEN_BITS, 0);
  const trainSchemaBits = selectedSchema
    ? selectedSchema.headerBits + trainTrees.reduce((sum, tree) => sum + encodeWithPattern(tree, selectedSchema.pattern, SCHEMA_CALL_BITS), 0)
    : trainInlineBits;
  const testSchemaConditionalBits = selectedSchema
    ? testTrees.reduce((sum, tree) => sum + encodeWithPattern(tree, selectedSchema.pattern, SCHEMA_CALL_BITS), 0)
    : testInlineBits;
  const testSchemaTotalBits = selectedSchema ? selectedSchema.headerBits + testSchemaConditionalBits : testInlineBits;
  const testExactConditionalBits = selectedExact
    ? testTrees.reduce((sum, tree) => sum + encodeWithPattern(tree, selectedExact.pattern, EXACT_CALL_BITS), 0)
    : testInlineBits;
  const testExactTotalBits = selectedExact ? selectedExact.headerBits + testExactConditionalBits : testInlineBits;

  const trainFunctions = new Set(trainTrees.map((tree) => functionKey(tree, maps, operator.selected)));
  const testFunctions = new Set(testTrees.map((tree) => functionKey(tree, maps, operator.selected)));
  const trainKeys = new Set(trainTrees.map(treeKey));
  const testKeys = new Set(testTrees.map(treeKey));

  seedResults.push({
    seed,
    atomMapsExact: SURFACES.every((surface) => maps[surface].join(",") === TRUE_MAPS[surface].join(",")),
    operator,
    noMacro,
    schema: schemaMetrics,
    exactCache: exactMetrics,
    schemaPredictionMismatchCells,
    schemaCallsByTree,
    schemaCoveredTrees,
    schemaTreeCoverage: schemaCoveredTrees / testTrees.length,
    unseenSubstitutions,
    exactFallbackCells,
    code: {
      trainInlineBits,
      trainSchemaBits,
      trainSchemaSaving: trainInlineBits - trainSchemaBits,
      testInlineBits,
      testSchemaConditionalBits,
      testSchemaTotalBits,
      testSchemaSaving: testInlineBits - testSchemaTotalBits,
      testExactConditionalBits,
      testExactTotalBits,
      testExactSaving: testInlineBits - testExactTotalBits,
    },
    leakage: {
      wholeTreeKeysDisjoint: [...testKeys].every((key) => !trainKeys.has(key)),
      functionalClassesDisjoint: [...testFunctions].every((key) => !trainFunctions.has(key)),
      trainFunctionalClasses: [...trainFunctions],
      testFunctionalClasses: [...testFunctions],
    },
  });
}

const aggregate = {
  meanSchemaTreeCoverage: mean(seedResults.map((row) => row.schemaTreeCoverage)),
  meanTrainSchemaSaving: mean(seedResults.map((row) => row.code.trainSchemaSaving)),
  meanTestSchemaSaving: mean(seedResults.map((row) => row.code.testSchemaSaving)),
  meanTestExactSaving: mean(seedResults.map((row) => row.code.testExactSaving)),
  schemaPredictionMismatchCells: seedResults.reduce((sum, row) => sum + row.schemaPredictionMismatchCells, 0),
  allAtomMapsExact: seedResults.every((row) => row.atomMapsExact),
  allOperatorsRecovered: seedResults.every((row) => row.operator.selected === "leftAfterRight"),
  allLeakageChecks: seedResults.every((row) => row.leakage.wholeTreeKeysDisjoint && row.leakage.functionalClassesDisjoint),
  allTestSavingsPositive: seedResults.every((row) => row.code.testSchemaSaving > 0),
};

const gates = {
  Induction: Boolean(selectedSchema)
    && selectedSchema.key === "(X o s3)"
    && selectedSchema.distinctSubstitutions.length >= 2
    && seedResults.every((row) => row.unseenSubstitutions.includes("s4"))
    && aggregate.meanTrainSchemaSaving > 0,
  Reuse: aggregate.meanSchemaTreeCoverage >= 0.8
    && aggregate.schemaPredictionMismatchCells === 0
    && seedResults.every((row) => row.exactFallbackCells > 0)
    && aggregate.allTestSavingsPositive,
  Leakage: aggregate.allLeakageChecks && aggregate.allAtomMapsExact && aggregate.allOperatorsRecovered,
};
const overall = Object.values(gates).every(Boolean);

const result = {
  status: overall ? "PASS" : "FAIL",
  protocol: "SCHEMA-MACRO-INDUCTION-V1",
  parameters: { B, surfaces: SURFACES, noise: NOISE, repeats: REPEATS, seeds: SEEDS, tokenBits: TOKEN_BITS, schemaCallBits: SCHEMA_CALL_BITS },
  selectedSchema: selectedSchema && {
    key: selectedSchema.key,
    substitutions: selectedSchema.substitutions,
    distinctSubstitutions: selectedSchema.distinctSubstitutions,
    occurrences: selectedSchema.occurrences,
    inlineBits: selectedSchema.inlineBits,
    headerBits: selectedSchema.headerBits,
    callBits: selectedSchema.callBits,
    totalBits: selectedSchema.totalBits,
    saving: selectedSchema.saving,
  },
  schemaCandidateCount: schemaCandidates.length,
  selectedExactCache: selectedExact && {
    key: selectedExact.key,
    occurrences: selectedExact.occurrences,
    inlineBits: selectedExact.inlineBits,
    headerBits: selectedExact.headerBits,
    callBits: selectedExact.callBits,
    totalBits: selectedExact.totalBits,
    saving: selectedExact.saving,
  },
  seedResults,
  aggregate,
  gates,
  boundary: "Fixed prefix encoding and visible parser; schema macros are lossless compression and substitution reuse, not grammar/stack emergence, open program induction, real semantics, G2/G7, digital life, or 通用智能.",
};

console.log(JSON.stringify(result, null, 2));
if (!overall) process.exitCode = 1;
