"use strict";

const assert = require("node:assert/strict");

const ATOMS = ["a", "b", "c", "d"];
const ATOM_MAPS = {
  a: [0, 1, 2],
  b: [1, 0, 2],
  c: [1, 2, 0],
  d: [0, 2, 1],
};
const TOKEN_BITS = 3;
const SCHEMA_ID_BITS = 4;
const ARGUMENT_BITS = 3;
const SELECTION_BITS = 1;
const COMPUTE_COST_BITS = 2;
const CALL_BITS = SCHEMA_ID_BITS + ARGUMENT_BITS;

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
  return Array.from({ length: 3 }, (_, binding) => evaluate(tree, binding)).join(",");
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

const pattern = node(wildcard(), leaf("c"));
assert.equal(matchPattern(node(leaf("a"), leaf("d")), pattern), null);
assert.equal(collectMatches(node(leaf("a"), leaf("d")), pattern).length, 0);
assert.equal(rewriteWithPattern(node(leaf("a"), leaf("c")), pattern).kind, "call");
const positiveTrain = [
  node(leaf("a"), leaf("c")),
  node(leaf("b"), leaf("c")),
  node(leaf("a"), node(leaf("b"), leaf("c"))),
  node(node(leaf("a"), leaf("c")), leaf("a")),
  node(node(leaf("b"), leaf("c")), leaf("a")),
];
const positiveFuture = [
  node(leaf("d"), leaf("c")),
  node(node(leaf("d"), leaf("c")), leaf("a")),
  node(leaf("a"), node(leaf("d"), leaf("c"))),
  node(leaf("b"), node(leaf("d"), leaf("c"))),
  node(node(leaf("d"), leaf("c")), leaf("d")),
];

function evaluateCase(name, trainTrees, futureTrees, options = {}) {
  const headerBits = options.headerBits !== undefined
    ? options.headerBits
    : tokenCount(pattern) * TOKEN_BITS + SCHEMA_ID_BITS;
  const overheadBits = headerBits + SELECTION_BITS + COMPUTE_COST_BITS;
  const allTrees = trainTrees.concat(futureTrees);
  const parseCounts = allTrees.map((tree) => parseAll(stream(tree)).length);
  const rewriteChecks = allTrees.map((tree) => ({
    original: functionKey(tree),
    rewritten: functionKey(rewriteWithPattern(tree, pattern)),
  }));
  const boundaryValid = parseCounts.every((count) => count === 1)
    && rewriteChecks.every((row) => row.original === row.rewritten);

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
  const independentRepetition = contexts.length >= 2 && substitutions.length >= 2 && supportOk && leaveOneOutOk;

  const consistency = occurrences.map((row, index) => {
    const expected = functionKey(instantiate(pattern, row.substitution));
    const observed = options.conflict && index === 1
      ? expected.split("").map((value) => value === "0" ? "1" : "0").join("")
      : expected;
    return { expected, observed, matches: expected === observed };
  });
  const localConsistency = consistency.every((row) => row.matches);

  const trainInlineBits = trainTrees.reduce((sum, tree) => sum + tokenCount(tree) * TOKEN_BITS, 0);
  const trainCallBits = trainTrees.reduce((sum, tree) => sum + encodeWithPattern(tree, pattern), 0);
  const trainMacroBits = overheadBits + trainCallBits;
  const validationGain = trainInlineBits - trainMacroBits;

  const futureInlineBits = futureTrees.reduce((sum, tree) => sum + tokenCount(tree) * TOKEN_BITS, 0);
  const futureCallBits = futureTrees.reduce((sum, tree) => sum + encodeWithPattern(tree, pattern), 0);
  const futureMacroBits = overheadBits + futureCallBits;
  const futureCodeGain = futureInlineBits - futureMacroBits;
  const futureNllDelta = options.futureNllDelta !== undefined ? options.futureNllDelta : 0;
  const futureNondegradation = futureCodeGain > 0 && futureNllDelta <= 0;

  const gates = {
    G1BoundaryAndRewrite: boundaryValid,
    G2IndependentRepetition: independentRepetition,
    G3LocalConsistency: localConsistency,
    G4ValidationNetCodeGain: validationGain > 0,
    G5FutureNondegradation: futureNondegradation,
  };
  return {
    name,
    accepted: Object.values(gates).every(Boolean),
    gates,
    evidence: {
      parseCounts,
      rewriteChecks,
      occurrenceCount: occurrences.length,
      contextCounts: Object.fromEntries(contextCounts),
      contexts,
      substitutions,
      minimumSupport,
      leaveOneOutOk,
      consistency,
      headerBits,
      selectionBits: SELECTION_BITS,
      computeCostBits: COMPUTE_COST_BITS,
      overheadBits,
      trainInlineBits,
      trainCallBits,
      trainMacroBits,
      validationGain,
      futureInlineBits,
      futureCallBits,
      futureMacroBits,
      futureCodeGain,
      futureNllDelta,
    },
  };
}

const cases = [
  evaluateCase("positive", positiveTrain, positiveFuture),
  evaluateCase("singleOccurrence", [positiveTrain[0]], positiveFuture),
  evaluateCase("sameContext", [positiveTrain[0], positiveTrain[0]], positiveFuture),
  evaluateCase("functionalConflict", positiveTrain, positiveFuture, { conflict: true }),
  evaluateCase("noTotalCodeGain", positiveTrain, positiveFuture, { headerBits: 100 }),
  evaluateCase("futureDegradation", positiveTrain, positiveFuture, { futureNllDelta: 0.1 }),
];

const expectedFailures = {
  singleOccurrence: ["G2IndependentRepetition", "G4ValidationNetCodeGain"],
  sameContext: ["G2IndependentRepetition", "G4ValidationNetCodeGain"],
  functionalConflict: ["G3LocalConsistency"],
  noTotalCodeGain: ["G4ValidationNetCodeGain", "G5FutureNondegradation"],
  futureDegradation: ["G5FutureNondegradation"],
};
const positive = cases.find((row) => row.name === "positive");
const negativeChecks = cases.filter((row) => row.name !== "positive").map((row) => {
  const actualFailures = Object.entries(row.gates).filter(([, pass]) => !pass).map(([gate]) => gate);
  return {
    name: row.name,
    accepted: row.accepted,
    actualFailures,
    expectedFailures: expectedFailures[row.name],
    matches: JSON.stringify(actualFailures) === JSON.stringify(expectedFailures[row.name]),
  };
});
const overall = positive.accepted && negativeChecks.every((row) => !row.accepted && row.matches);

const result = {
  status: overall ? "PASS" : "FAIL",
  protocol: "GRAMMAR-GROWTH-GATE-V1",
  evidenceClass: "fixed-pattern deterministic logic unit test; not grammar induction, independent validation, or future prediction capability",
  pattern: treeKey(pattern),
  validationMode: "code gain computed on the same fixed training trees; no independent validation set",
  futureDeltaMode: "futureNllDelta is an injected option, not a measured future prediction",
  cases,
  negativeChecks,
  boundary: "Fixed prefix encoding, visible parser, deterministic pure functions, exact functional equality, context-class support, and total-code admission. Does not prove grammar/stack emergence, open program induction, noisy semantic consistency, real semantics, G2/G7, digital life, or 通用智能.",
};

console.log(JSON.stringify(result, null, 2));
assert.equal(result.status, "PASS");
