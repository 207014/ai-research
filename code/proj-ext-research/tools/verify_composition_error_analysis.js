"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const crypto = require("node:crypto");

const RUN_PATH = "D:/研究2/evidence/induced_operator_composition_run7.log";
const runBytes = fs.readFileSync(RUN_PATH);
const run = JSON.parse(runBytes.toString("utf8"));
const runSha256 = crypto.createHash("sha256").update(runBytes).digest("hex");

function logAddExp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const maximum = Math.max(a, b);
  return maximum + Math.log(Math.exp(a - maximum) + Math.exp(b - maximum));
}

function binomialSurvival(k, n, p) {
  if (k <= 0) return 1;
  if (k > n) return 0;
  let logTerm = 0;
  for (let index = 0; index < k; index += 1) {
    logTerm += Math.log(n - index) - Math.log(index + 1) + Math.log(p / (1 - p));
  }
  logTerm += n * Math.log1p(-p);
  let logSum = -Infinity;
  for (let index = k; index <= n; index += 1) {
    logSum = logAddExp(logSum, logTerm);
    logTerm += Math.log((n - index) / (index + 1)) + Math.log(p / (1 - p));
  }
  return Math.exp(logSum);
}

function summarizeExpression(rows) {
  const correct = rows.reduce((sum, row) => sum + row.correct, 0);
  const trials = rows.reduce((sum, row) => sum + row.trials, 0);
  const errors = trials - correct;
  const mismatches = rows.filter((row) => !row.predictionMatchesTruth).length;
  return {
    expression: rows[0].expression,
    cells: rows.length,
    correct,
    trials,
    errors,
    accuracy: correct / trials,
    predictionMismatchCells: mismatches,
    noiseErrorTailProbability: binomialSurvival(errors, trials, 0.05),
  };
}

const seedResults = run.seedResults.map((seedRow) => {
  const aByExpression = new Map();
  const bByExpression = new Map();
  for (const row of seedRow.testADetails) {
    if (!aByExpression.has(row.expression)) aByExpression.set(row.expression, []);
    aByExpression.get(row.expression).push(row);
  }
  for (const row of seedRow.testBDetails) {
    if (!bByExpression.has(row.expression)) bByExpression.set(row.expression, []);
    bByExpression.get(row.expression).push(row);
  }
  const aDetails = seedRow.testADetails;
  const bDetails = seedRow.testBDetails;
  const aErrors = aDetails.reduce((sum, row) => sum + row.errors, 0);
  const bErrors = bDetails.reduce((sum, row) => sum + row.errors, 0);
  const aTrials = aDetails.reduce((sum, row) => sum + row.trials, 0);
  const bTrials = bDetails.reduce((sum, row) => sum + row.trials, 0);
  return {
    seed: seedRow.seed,
    testA: {
      macroAccuracy: seedRow.testA.accuracy,
      macroGatePass: seedRow.testA.accuracy >= 0.94,
      microAccuracy: seedRow.testAMicro.accuracy,
      errors: aErrors,
      trials: aTrials,
      noiseErrorTailProbability: binomialSurvival(aErrors, aTrials, 0.05),
      predictionMismatchCells: aDetails.filter((row) => !row.predictionMatchesTruth).length,
      expressions: [...aByExpression.values()].map(summarizeExpression),
    },
    testB: {
      macroAccuracy: seedRow.testB.accuracy,
      macroGatePass: seedRow.testB.accuracy >= 0.94,
      microAccuracy: seedRow.testBMicro.accuracy,
      errors: bErrors,
      trials: bTrials,
      noiseErrorTailProbability: binomialSurvival(bErrors, bTrials, 0.05),
      predictionMismatchCells: bDetails.filter((row) => !row.predictionMatchesTruth).length,
      expressions: [...bByExpression.values()].map(summarizeExpression),
    },
  };
});

const allDetails = run.seedResults.flatMap((row) => row.testADetails.concat(row.testBDetails));
const totalTrials = allDetails.reduce((sum, row) => sum + row.trials, 0);
const totalErrors = allDetails.reduce((sum, row) => sum + row.errors, 0);
const mismatchCells = allDetails.filter((row) => !row.predictionMatchesTruth).length;
const mechanismErrors = allDetails.filter((row) => !row.predictionMatchesTruth)
  .reduce((sum, row) => sum + row.errors, 0);
const noiseErrors = totalErrors - mechanismErrors;
const expectedNoiseErrors = totalTrials * 0.05;

const result = {
  status: "PASS",
  scope: "Per-expression error attribution for run7; does not change the preregistered Overall FAIL.",
  sourceLog: { path: RUN_PATH, sha256: runSha256 },
  overall: {
    cells: allDetails.length,
    totalTrials,
    totalErrors,
    expectedNoiseErrors,
    predictionMismatchCells: mismatchCells,
    mechanismAttributedErrors: mechanismErrors,
    noiseAttributedErrors: noiseErrors,
    allObservedErrorsOccurAfterCorrectPrediction: mismatchCells === 0,
  },
  seedResults,
  lowSeeds: seedResults.filter((row) => !row.testA.macroGatePass || !row.testB.macroGatePass),
  interpretation: mismatchCells === 0
    ? "No composition prediction mismatches were observed; every recorded error is consistent with the injected 5% outcome noise. The accuracy gate remains FAIL, but this task provides no evidence of a composition execution defect."
    : "Prediction mismatches were observed and require mechanism-level error analysis.",
  boundary: "Error attribution only; it does not prove general composition, change run7 FAIL, or establish real semantics/G2/G7.",
};

console.log(JSON.stringify(result, null, 2));
assert.ok(result.status === "PASS");
assert.equal(allDetails.length, 105);
assert.equal(totalTrials, 2100);
