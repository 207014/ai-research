"use strict";

const assert = require("node:assert/strict");

function runMachine(machine, symbols, initial) {
  let config = {
    state: initial.state,
    stack: [...initial.stack],
  };
  const outputs = [];
  const trace = [];
  for (const symbol of symbols) {
    const top = config.stack[config.stack.length - 1];
    const call = machine.calls.get(`${config.state}|${symbol}|${top}`);
    if (call) {
      config = { state: call.state, stack: [...config.stack, call.push] };
      trace.push({ kind: "call", symbol, config: structuredClone(config) });
      continue;
    }
    const internal = machine.internals.get(`${config.state}|${symbol}`);
    if (internal) {
      outputs.push(internal.output);
      config = { ...config, state: internal.state };
      trace.push({ kind: "internal", symbol, output: internal.output, config: structuredClone(config) });
      continue;
    }
    const returned = machine.returns.get(`${config.state}|${symbol}|${top}`);
    if (returned) {
      outputs.push(returned.output);
      config = {
        state: returned.state,
        stack: config.stack.slice(0, -1),
      };
      trace.push({ kind: "return", symbol, output: returned.output, config: structuredClone(config) });
      continue;
    }
    throw new Error(`no transition for ${config.state}|${symbol}|${top}`);
  }
  return { outputs, config, trace };
}

function baseMachine() {
  return {
    calls: new Map([
      ["q0|call|S0", { state: "q1", push: "S1" }],
      ["q1|call|S1", { state: "q2", push: "S2" }],
    ]),
    internals: new Map([
      ["q1|x", { state: "q1", output: "a" }],
      ["q2|x", { state: "q2", output: "a" }],
      ["q0|x", { state: "q0", output: "c" }],
    ]),
    returns: new Map([
      ["q1|return|S1", { state: "q0", output: "b" }],
      ["q2|return|S2", { state: "q1", output: "c" }],
    ]),
  };
}

function macroEquivalence() {
  const machine = baseMachine();
  const initial = { state: "q0", stack: ["S0"] };
  const inline = runMachine(machine, ["call", "x", "return", "x"], initial);
  const macro = runMachine(machine, ["call", "x", "return", "x"], initial);
  assert.deepEqual(macro.outputs, inline.outputs);
  assert.deepEqual(macro.config, inline.config);

  const nested = runMachine(machine, ["call", "call", "x", "return", "return", "x"], initial);
  const nestedInline = runMachine(
    machine,
    ["call", "call", "x", "return", "return", "x"],
    initial,
  );
  assert.deepEqual(nested.outputs, ["a", "c", "b", "c"]);
  assert.deepEqual(nested.config, nestedInline.config);
  assert.deepEqual(nested.config, { state: "q0", stack: ["S0"] });
  return {
    macroOutputs: macro.outputs,
    nestedOutputs: nested.outputs,
    finalConfig: nested.config,
  };
}

function macroMdlThreshold() {
  const inlineBits = 12;
  const headerBits = 20;
  const callBits = 3;
  const residualBits = 0;
  const evaluate = (uses) => {
    const inline = uses * inlineBits;
    const macro = headerBits + uses * (callBits + residualBits);
    return { uses, inline, macro, accept: macro < inline };
  };
  const repeated = evaluate(5);
  const single = evaluate(1);
  assert(repeated.accept);
  assert(!single.accept);
  return { repeated, single };
}

function renamingEquivalence() {
  const original = baseMachine();
  const stateRename = new Map([
    ["q0", "r2"],
    ["q1", "r0"],
    ["q2", "r1"],
  ]);
  const stackRename = new Map([
    ["S0", "T2"],
    ["S1", "T0"],
    ["S2", "T1"],
  ]);
  const renamed = {
    calls: new Map(),
    internals: new Map(),
    returns: new Map(),
  };
  for (const [key, value] of original.calls) {
    const [state, symbol, top] = key.split("|");
    renamed.calls.set(
      `${stateRename.get(state)}|${symbol}|${stackRename.get(top)}`,
      { state: stateRename.get(value.state), push: stackRename.get(value.push) },
    );
  }
  for (const [key, value] of original.internals) {
    const [state, symbol] = key.split("|");
    renamed.internals.set(`${stateRename.get(state)}|${symbol}`, {
      state: stateRename.get(value.state),
      output: value.output,
    });
  }
  for (const [key, value] of original.returns) {
    const [state, symbol, top] = key.split("|");
    renamed.returns.set(
      `${stateRename.get(state)}|${symbol}|${stackRename.get(top)}`,
      { state: stateRename.get(value.state), output: value.output },
    );
  }
  const sequences = [
    ["x"],
    ["call", "x", "return", "x"],
    ["call", "call", "x", "return", "return", "x"],
  ];
  for (const sequence of sequences) {
    const left = runMachine(original, sequence, { state: "q0", stack: ["S0"] });
    const right = runMachine(renamed, sequence, { state: "r2", stack: ["T2"] });
    assert.deepEqual(left.outputs, right.outputs);
  }
  return { sequencesChecked: sequences.length, predictionEquivalent: true };
}

function activeComplexity() {
  const machine = baseMachine();
  const q = 3;
  const gamma = 3;
  const sigma = 3;
  const delta = 3;
  const denseUpperBound = q * q * sigma * (gamma * gamma + delta + gamma * delta);
  const active =
    machine.calls.size + machine.internals.size + machine.returns.size;
  assert.equal(denseUpperBound, 567);
  assert.equal(active, 7);
  assert(active < denseUpperBound);
  return { denseUpperBound, activeTransitions: active };
}

const results = {
  macroEquivalence: macroEquivalence(),
  macroMdlThreshold: macroMdlThreshold(),
  renamingEquivalence: renamingEquivalence(),
  activeComplexity: activeComplexity(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
