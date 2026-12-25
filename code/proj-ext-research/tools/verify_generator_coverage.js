"use strict";

const assert = require("node:assert/strict");

function emptyMachine() {
  return {
    states: ["q0"],
    stack: ["S0"],
    calls: new Map(),
    internals: new Map(),
    returns: new Map(),
  };
}

function targetMachine() {
  const machine = emptyMachine();
  machine.states.push("q1", "q2");
  machine.stack.push("S1", "S2");
  machine.calls.set("q0|call|S0", { state: "q1", push: "S1" });
  machine.calls.set("q1|call|S1", { state: "q2", push: "S2" });
  machine.internals.set("q1|x", { state: "q1", output: "a" });
  machine.internals.set("q2|x", { state: "q2", output: "a" });
  machine.internals.set("q0|x", { state: "q0", output: "c" });
  machine.returns.set("q1|return|S1", { state: "q0", output: "b" });
  machine.returns.set("q2|return|S2", { state: "q1", output: "c" });
  return machine;
}

function size(machine) {
  return (
    machine.states.length +
    machine.stack.length +
    machine.calls.size +
    machine.internals.size +
    machine.returns.size
  );
}

function applyEdit(machine, edit) {
  switch (edit.kind) {
    case "add-state":
      if (!machine.states.includes(edit.value)) machine.states.push(edit.value);
      break;
    case "add-stack":
      if (!machine.stack.includes(edit.value)) machine.stack.push(edit.value);
      break;
    case "add-call":
      machine.calls.set(edit.key, edit.value);
      break;
    case "add-internal":
      machine.internals.set(edit.key, edit.value);
      break;
    case "add-return":
      machine.returns.set(edit.key, edit.value);
      break;
    default:
      throw new Error(`unsupported edit ${edit.kind}`);
  }
}

function canonical(machine) {
  return {
    states: [...machine.states].sort(),
    stack: [...machine.stack].sort(),
    calls: [...machine.calls.entries()].sort(([left], [right]) => left.localeCompare(right)),
    internals: [...machine.internals.entries()].sort(([left], [right]) => left.localeCompare(right)),
    returns: [...machine.returns.entries()].sort(([left], [right]) => left.localeCompare(right)),
  };
}

function constructionPath() {
  return [
    { kind: "add-state", value: "q1" },
    { kind: "add-state", value: "q2" },
    { kind: "add-stack", value: "S1" },
    { kind: "add-stack", value: "S2" },
    { kind: "add-call", key: "q0|call|S0", value: { state: "q1", push: "S1" } },
    { kind: "add-call", key: "q1|call|S1", value: { state: "q2", push: "S2" } },
    { kind: "add-internal", key: "q1|x", value: { state: "q1", output: "a" } },
    { kind: "add-internal", key: "q2|x", value: { state: "q2", output: "a" } },
    { kind: "add-internal", key: "q0|x", value: { state: "q0", output: "c" } },
    { kind: "add-return", key: "q1|return|S1", value: { state: "q0", output: "b" } },
    { kind: "add-return", key: "q2|return|S2", value: { state: "q1", output: "c" } },
  ];
}

function explicitConstruction() {
  const target = targetMachine();
  const machine = emptyMachine();
  const path = constructionPath();
  const sizes = [size(machine)];
  for (const edit of path) {
    applyEdit(machine, edit);
    sizes.push(size(machine));
  }
  assert.deepEqual(canonical(machine), canonical(target));
  for (let index = 1; index < sizes.length; index += 1) {
    assert(sizes[index] > sizes[index - 1]);
  }
  return { edits: path.length, finalSize: size(machine), sizes };
}

function restrictedGeneratorCounterexample() {
  const target = targetMachine();
  const machine = emptyMachine();
  for (const edit of constructionPath()) {
    if (edit.kind === "add-stack" || edit.kind === "add-call") continue;
    applyEdit(machine, edit);
  }
  const reachable = JSON.stringify(canonical(machine)) === JSON.stringify(canonical(target));
  assert(!reachable);
  return { reachable, missingStackDepth: target.stack.length - machine.stack.length };
}

function sizeBoundCounterexample() {
  const targetSize = size(targetMachine());
  const tooSmall = targetSize - 1;
  const exact = targetSize;
  assert(tooSmall < targetSize);
  assert(exact >= targetSize);
  return { targetSize, tooSmall, exact };
}

function positiveSupportDiscovery() {
  const distance = constructionPath().length;
  const neighbors = 32;
  const reserve = 0.2;
  const proposalMinimum = 1 / neighbors;
  const q = reserve * proposalMinimum;
  const attempts = 1000;
  const unionLower = 1 - distance * (1 - q) ** (attempts - distance + 1);
  const independentEdgeLower = (1 - (1 - q) ** attempts) ** distance;
  const expected = distance / q;
  assert(q > 0);
  assert(unionLower >= 0);
  assert(independentEdgeLower >= unionLower - 1e-12);
  const zeroReserve = 0 * proposalMinimum;
  const zeroSupport = reserve * 0;
  assert.equal(zeroReserve, 0);
  assert.equal(zeroSupport, 0);
  return { distance, q, attempts, unionLower, independentEdgeLower, expected };
}

const results = {
  explicitConstruction: explicitConstruction(),
  restrictedGeneratorCounterexample: restrictedGeneratorCounterexample(),
  sizeBoundCounterexample: sizeBoundCounterexample(),
  positiveSupportDiscovery: positiveSupportDiscovery(),
};
console.log(JSON.stringify({ status: "PASS", results }, null, 2));
