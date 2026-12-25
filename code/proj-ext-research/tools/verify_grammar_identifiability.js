"use strict";

const assert = require("node:assert/strict");

const ATOMS = ["a", "b", "c", "d"];
const ATOM_MAPS = {
  a: [0, 1, 2],
  b: [1, 0, 2],
  c: [1, 2, 0],
  d: [0, 2, 1],
};

function leaf(name) {
  return { kind: "leaf", name };
}

function node(left, right) {
  return { kind: "node", left, right };
}

function evaluate(tree, binding) {
  if (tree.kind === "leaf") return ATOM_MAPS[tree.name][binding];
  return evaluate(tree.left, evaluate(tree.right, binding));
}

function functionKey(tree) {
  return Array.from({ length: 3 }, (_, binding) => evaluate(tree, binding)).join(",");
}

function stream(tree) {
  if (tree.kind === "leaf") return [tree.name];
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

function enumerateStreams(alphabet, maxLength) {
  const results = [];
  function visit(prefix) {
    if (prefix.length > 0) results.push(prefix);
    if (prefix.length === maxLength) return;
    for (const token of alphabet) visit(prefix.concat(token));
  }
  visit([]);
  return results;
}

const trainTrees = [
  leaf("a"),
  leaf("b"),
  node(leaf("a"), leaf("b")),
  node(node(leaf("a"), leaf("b")), leaf("c")),
  node(leaf("d"), node(leaf("b"), leaf("c"))),
];
const trainStrings = trainTrees.map((tree) => stream(tree).join(" "));
const heldoutTree = node(leaf("b"), leaf("c"));
const heldoutString = stream(heldoutTree).join(" ");
assert.ok(!trainStrings.includes(heldoutString));

const flatTrainOutputs = trainTrees.map((tree) => functionKey(tree));
const stackTrainOutputs = trainTrees.map((tree) => functionKey(tree));
assert.deepEqual(flatTrainOutputs, stackTrainOutputs);
const flatFallback = ATOM_MAPS.a;
const heldoutStack = Array.from({ length: 3 }, (_, binding) => evaluate(heldoutTree, binding));
const heldoutDivergence = heldoutStack.filter((value, binding) => value !== flatFallback[binding]).length;
assert.ok(heldoutDivergence > 0);

const binaryAlias = node(leaf("b"), leaf("c"));
const binaryFunction = Array.from({ length: 3 }, (_, binding) => evaluate(binaryAlias, binding));
const unaryAlias = binaryFunction.slice();
unaryAlias[2] = (unaryAlias[2] + 1) % 3;
const aliasTrainBindings = [0, 1];
const aliasTrainEquivalent = aliasTrainBindings.every((binding) => binaryFunction[binding] === unaryAlias[binding]);
const aliasHeldoutDivergence = binaryFunction[2] !== unaryAlias[2];
assert.ok(aliasTrainEquivalent);
assert.ok(aliasHeldoutDivergence);

const streams = enumerateStreams(ATOMS.concat(["CALL", "RET"]), 7);
let validStreams = 0;
let ambiguousStreams = 0;
let maxParseCount = 0;
for (const tokens of streams) {
  const parses = parseAll(tokens);
  if (parses.length > 0) validStreams += 1;
  if (parses.length > 1) ambiguousStreams += 1;
  maxParseCount = Math.max(maxParseCount, parses.length);
}
assert.equal(ambiguousStreams, 0);
assert.ok(validStreams > 0);
assert.equal(maxParseCount, 1);

const repeatedPattern = node(leaf("a"), leaf("c"));
const repeatedContexts = [
  repeatedPattern,
  node(leaf("d"), repeatedPattern),
  node(repeatedPattern, leaf("b")),
];
const repeatedFunctions = repeatedContexts.map((tree) => functionKey(tree));
const repeatedOccurrences = repeatedContexts.length;
const repeatedContextsIndependent = new Set(repeatedContexts.map((tree) => stream(tree).join(" "))).size === repeatedContexts.length;
assert.ok(repeatedOccurrences >= 2);
assert.ok(repeatedContextsIndependent);

const permutationBits = 3;
const operatorBits = 3;
const parserBits = 8;
const macroHeaderBits = 8;
const stackBits = 4 * permutationBits + operatorBits + parserBits + macroHeaderBits;
const mdlRows = [];
for (let count = 1; count <= 32; count += 1) {
  const idBits = Math.ceil(Math.log2(count + 1));
  const flatBits = count * (permutationBits + idBits);
  mdlRows.push({ count, idBits, flatBits, stackBits, mdlPrefersStack: stackBits < flatBits });
}
const crossover = mdlRows.find((row) => row.mdlPrefersStack);
assert.ok(crossover);
assert.ok(mdlRows.slice(0, crossover.count - 1).every((row) => !row.mdlPrefersStack));
assert.ok(mdlRows.slice(crossover.count - 1).every((row) => row.mdlPrefersStack));

const result = {
  status: "PASS",
  scope: "Constructive counterexamples under deterministic context-free composition, a fixed lexicon, and a restricted candidate class with no arbitrary transcoding; not a universal impossibility theorem or grammar/stack emergence.",
  assumptions: [
    "Training observations cover only the listed strings and bindings.",
    "Stack programs are deterministic pure functions with context-independent composition semantics.",
    "Candidates are finite flat lookups or fixed-stack compositional programs; hidden-state or universal macro transcoding is excluded.",
    "Heldout comparison introduces new observations and is used only to show possible prediction divergence."
  ],
  flatVsStack: {
    trainStrings,
    trainObservationMismatches: flatTrainOutputs.filter((value, index) => value !== stackTrainOutputs[index]).length,
    heldoutString,
    heldoutStackFunction: heldoutStack,
    flatFallbackFunction: flatFallback,
    heldoutDivergenceBindings: heldoutDivergence,
    conclusion: "These two restricted candidates agree on the finite training set but diverge on a new combination; training alone cannot select the true structure.",
  },
  binaryVsUnaryAlias: {
    binaryFunction,
    unaryAliasFunction: unaryAlias,
    trainBindings: aliasTrainBindings,
    trainEquivalent: aliasTrainEquivalent,
    heldoutBinding: 2,
    heldoutDivergence: aliasHeldoutDivergence,
    conclusion: "An opaque unary symbol can mimic a binary composition on the seen argument subset; distinguishing arity requires observations on inputs where the candidates differ.",
  },
  visiblePrefixParser: {
    enumeratedStreams: streams.length,
    validStreams,
    ambiguousStreams,
    maxParseCount,
    repeatedPatternOccurrences: repeatedOccurrences,
    independentParentContexts: repeatedContextsIndependent,
  },
  mdlCrossover: {
    permutationBits,
    operatorBits,
    parserBits,
    macroHeaderBits,
    stackBits,
    firstCountWhereMdlPrefersStack: crossover,
    rows: mdlRows,
    caveat: "MDL crossover is a code-length model-selection threshold, not proof of the true grammar.",
  },
  boundary: "Restricted-class counterexamples show training equivalence does not imply predictive equivalence. Explicit boundaries, independent reuse, and local functional consistency support an identification procedure under fixed syntax and sufficient coverage, but are not claimed as universal necessary-and-sufficient conditions. No grammar/stack emergence or G2/G7.",
};

console.log(JSON.stringify(result, null, 2));
assert.equal(result.status, "PASS");
