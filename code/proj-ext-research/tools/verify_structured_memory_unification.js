"use strict";

const assert = require("node:assert/strict");

function close(actual, expected, tolerance = 1e-12) {
  assert(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}`);
}

function softmax(logits) {
  const maximum = Math.max(...logits);
  const exponentials = logits.map((value) => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

function matrixSpecialCase() {
  const alpha = 0.8;
  const eta = 0.05;
  const previous = [
    [0.2, -0.1, 0.3],
    [0.4, 0.5, -0.2],
  ];
  const feature = [0.7, -0.4, 0.9];
  const target = 1;
  const logits = previous.map((row) =>
    row.reduce((sum, value, index) => sum + value * feature[index], 0),
  );
  const probability = softmax(logits);
  const residual = probability.map((value, index) => value - (index === target ? 1 : 0));
  const viaGradient = previous.map((row, output) =>
    row.map((value, input) => alpha * value - eta * residual[output] * feature[input]),
  );
  const viaRankOne = previous.map((row, output) =>
    row.map((value, input) =>
      alpha * value + eta * ((output === target ? 1 : 0) - probability[output]) * feature[input],
    ),
  );
  for (let output = 0; output < viaGradient.length; output += 1) {
    for (let input = 0; input < viaGradient[output].length; input += 1) {
      close(viaGradient[output][input], viaRankOne[output][input]);
    }
  }
  return {
    alpha,
    eta,
    probability,
    matrix: viaRankOne,
    emptyStack: ["epsilon"],
  };
}

function runWvpt(symbols) {
  const calls = new Map([
    ["q0|call|S0", { state: "q1", push: "S1" }],
    ["q1|call|S1", { state: "q2", push: "S2" }],
  ]);
  const internals = new Map([
    ["q1|x", { state: "q1", output: "a" }],
    ["q2|x", { state: "q2", output: "a" }],
    ["q0|x", { state: "q0", output: "c" }],
  ]);
  const returns = new Map([
    ["q1|return|S1", { state: "q0", output: "b" }],
    ["q2|return|S2", { state: "q1", output: "c" }],
  ]);
  let config = { state: "q0", stack: ["S0"], payload: 1 };
  const outputs = [];
  for (const symbol of symbols) {
    const top = config.stack[config.stack.length - 1];
    const call = calls.get(`${config.state}|${symbol}|${top}`);
    if (call) {
      config = { ...config, state: call.state, stack: [...config.stack, call.push] };
      continue;
    }
    const internal = internals.get(`${config.state}|${symbol}`);
    if (internal) {
      outputs.push(internal.output);
      config = { ...config, state: internal.state };
      continue;
    }
    const returned = returns.get(`${config.state}|${symbol}|${top}`);
    if (returned) {
      outputs.push(returned.output);
      config = {
        ...config,
        state: returned.state,
        stack: config.stack.slice(0, -1),
      };
      continue;
    }
    throw new Error("missing transition");
  }
  assert.equal(config.payload, 1);
  return { outputs, config };
}

function wvptSpecialCase() {
  const result = runWvpt(["call", "call", "x", "return", "return", "x"]);
  assert.deepEqual(result.outputs, ["a", "c", "b", "c"]);
  assert.deepEqual(result.config, { state: "q0", stack: ["S0"], payload: 1 });
  return result;
}

function klDiscrete(left, right) {
  return left.reduce(
    (sum, value, index) => sum + value * Math.log(value / right[index]),
    0,
  );
}

function unifiedFreeEnergy() {
  const prior = [0.5, 0.5];
  const posterior = [0.7, 0.3];
  const likelihoods = [0.2, 0.8];
  const stateCosts = [0.1, 0.4];
  const tau = 0.6;
  const beta = 0.25;
  const betaAction = 0.1;
  const actionCost = 0.2;
  const actionPrice = betaAction * actionCost;
  const expectedNll = posterior.reduce(
    (sum, weight, index) => sum - weight * Math.log(likelihoods[index]),
    0,
  );
  const incrementalKl = tau * klDiscrete(posterior, prior);
  const expectedCost = beta * posterior.reduce(
    (sum, weight, index) => sum + weight * stateCosts[index],
    0,
  );
  const direct = expectedNll + incrementalKl + expectedCost + actionPrice;
  const expanded =
    posterior.reduce((sum, weight, index) => {
      const component =
        -weight * Math.log(likelihoods[index]) +
        tau * weight * Math.log(weight / prior[index]) +
        beta * weight * stateCosts[index];
      return sum + component;
    }, 0) + actionPrice;
  close(direct, expanded);
  return { expectedNll, incrementalKl, expectedCost, actionPrice, total: direct };
}

function mdlStructureChoice() {
  const payloadBits = 20;
  const matrixAdapters = [10, 10];
  const structuredAdapters = [3, 3];
  const stackBits = 5;
  const matrix = payloadBits + matrixAdapters.reduce((sum, value) => sum + value, 0);
  const structured =
    payloadBits + stackBits + structuredAdapters.reduce((sum, value) => sum + value, 0);
  assert(structured < matrix);
  const noSaving =
    payloadBits + stackBits + matrixAdapters.reduce((sum, value) => sum + value, 0);
  assert(noSaving > matrix);
  return { matrix, structured, noSaving };
}

function complexityBoundaries() {
  const d = 4;
  const vocab = 5;
  const rank = 2;
  const dense = d * d + vocab * d;
  const lowRank = d * rank + rank * rank + vocab * rank;
  const q = 3;
  const gamma = 3;
  const sigma = 3;
  const delta = 3;
  const wvptDense = q * q * sigma * (gamma * gamma + delta + gamma * delta);
  const wvptActive = 7;
  assert.equal(dense, 36);
  assert.equal(lowRank, 22);
  assert.equal(wvptDense, 567);
  return { dense, lowRank, wvptDense, wvptActive };
}

const results = {
  matrixSpecialCase: matrixSpecialCase(),
  wvptSpecialCase: wvptSpecialCase(),
  unifiedFreeEnergy: unifiedFreeEnergy(),
  mdlStructureChoice: mdlStructureChoice(),
  complexityBoundaries: complexityBoundaries(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
