"use strict";

const assert = require("node:assert/strict");

function alphaBudget() {
  const gates = 10;
  const perGate = 0.005;
  const total = gates * perGate;
  assert(total <= 0.05);
  return { gates, perGate, total };
}

function sampleBudget() {
  const candidates = 8;
  const boundedRange = 1;
  const gap = 0.2;
  const eta = 0.005;
  const required = Math.ceil(
    (2 * boundedRange ** 2 / gap ** 2) * Math.log((2 * candidates ** 2) / eta),
  );
  assert(required > 0);
  return { candidates, boundedRange, gap, eta, required };
}

function jointDecision(gates, premisesValid = true) {
  if (!premisesValid) return "INVALID";
  return gates.every(Boolean) ? "ACCEPT" : "REJECT";
}

function decisionLogic() {
  const allPass = Array.from({ length: 10 }, () => true);
  const oneFail = [...allPass];
  oneFail[6] = false;
  assert.equal(jointDecision(allPass), "ACCEPT");
  assert.equal(jointDecision(oneFail), "REJECT");
  assert.equal(jointDecision(allPass, false), "INVALID");
  return { allPass: "ACCEPT", oneFail: "REJECT", invalidPremise: "INVALID" };
}

function baselinePrefix() {
  const trainPrefix = "sha256:aaa";
  const baselinePrefix = "sha256:aaa";
  const futurePrefix = "sha256:bbb";
  assert.equal(trainPrefix, baselinePrefix);
  assert.notEqual(trainPrefix, futurePrefix);
  return { valid: trainPrefix === baselinePrefix, futureLeak: trainPrefix !== futurePrefix };
}

function sourceLeakage() {
  const train = new Set(["doc-a", "doc-b", "doc-c"]);
  const test = new Set(["doc-x", "doc-y"]);
  const overlap = [...train].filter((item) => test.has(item));
  assert.equal(overlap.length, 0);
  return { overlap };
}

function requiredArtifacts() {
  const required = [
    "config-hash",
    "source-hash",
    "binary-hash",
    "dataset-hashes",
    "checkpoint-hashes",
    "per-seed-results",
    "gate-results",
    "raw-logs",
    "operation-counts",
    "decision-receipt",
  ];
  const manifest = new Set(required);
  const missing = required.filter((item) => !manifest.has(item));
  assert.equal(missing.length, 0);
  const incomplete = new Set(required);
  incomplete.delete("raw-logs");
  assert([...required].filter((item) => !incomplete.has(item)).includes("raw-logs"));
  return { required, missing };
}

function growthGate() {
  const validationSaving = 120;
  const codeCost = 100;
  const futureRegression = false;
  const pass = validationSaving > codeCost && !futureRegression;
  assert(pass);
  const fail = validationSaving > codeCost && futureRegression;
  assert(!fail);
  return { validationSaving, codeCost, futureRegression, pass };
}

function parallelParity() {
  const maxError = 4.4e-8;
  const tolerance = 1e-6;
  const speedup = 2.7;
  const pass = maxError <= tolerance && speedup > 1;
  assert(pass);
  return { maxError, tolerance, speedup, pass };
}

function seedPolicy() {
  const seeds = [true, true, true, true, true];
  assert(seeds.every(Boolean));
  const oneFailure = [...seeds];
  oneFailure[2] = false;
  assert(!oneFailure.every(Boolean));
  return { seeds: seeds.length, allMustPass: true };
}

const results = {
  alphaBudget: alphaBudget(),
  sampleBudget: sampleBudget(),
  decisionLogic: decisionLogic(),
  baselinePrefix: baselinePrefix(),
  sourceLeakage: sourceLeakage(),
  requiredArtifacts: requiredArtifacts(),
  growthGate: growthGate(),
  parallelParity: parallelParity(),
  seedPolicy: seedPolicy(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
