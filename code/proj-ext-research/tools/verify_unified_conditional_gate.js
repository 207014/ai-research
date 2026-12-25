"use strict";

const assert = require("node:assert/strict");
const { performance } = require("node:perf_hooks");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const { Worker } = require("node:worker_threads");

const SYMBOLS = ["a", "b", "c", "d"];
const ACTIONS = 9;
const OUTCOMES = 4;
const OUTPUT_NOISE = 0.1;
const COMPUTE_PRICE_NATS = 1e-6;
const ADMISSION_BATCH = 4;
const READOUT_TOP_K = 2;
const SCAFFOLD_VARIANTS = 16;
const PARALLEL_BATCH_SIZES = [8000, 16000];
const PARALLEL_WORKERS = 8;
const WAIT_PROBE_DELTA = 8;
const WAIT_PROBE_DATA_TICKS = 3;
const WAIT_PREFIX_LENGTHS = [0, 1, 2, 3, 5, 7];
const ACTION_TABLE_REPEATS = 32;
const WAIT_TABLE_REPEATS = 32;
const INTERVENTION_PROBES = 256;
const G1_BOUNDED_RANGE = 0.2;
const G1_GAP = 0.02;
const G1_ETA = 0.001;
const MAX_CANDIDATES = 128;
const SEEDS = [11, 23, 37, 51, 73];
const FROZEN_PREREG_SHA256 = "1bb22170e3369e5169310d56b6aca9010a5e4437db59796f9101e7117152911d";
const PREREG_REVISION = 22;
const ARTIFACT_SUFFIX = "_r22";
const SOURCES = ["PRETRAIN", "WORLD", "SELF", "REPLAY", "IDLE"];
let STREAM_SERIAL = 0;

function sha256(value) {
  return createHash("sha256").update(value).digest("hex");
}

function encodeSnapshot(value) {
  return JSON.stringify(value, (_key, item) => {
    if (item instanceof Map) return [...item];
    if (typeof item === "number" && !Number.isFinite(item)) return String(item);
    return item;
  });
}

function decodeSnapshot(text) {
  return JSON.parse(text, (key, item) => {
    if (key === "eventPositions" && Array.isArray(item)) return new Map(item);
    if (item === "Infinity") return Infinity;
    if (item === "-Infinity") return -Infinity;
    if (item === "NaN") return NaN;
    return item;
  });
}

function mixSeed(...values) {
  let state = 2166136261;
  for (const value of values) {
    state ^= value >>> 0;
    state = Math.imul(state, 16777619);
    state ^= state >>> 13;
  }
  return state >>> 0;
}

function xorshift(seed) {
  let state = seed >>> 0;
  return () => {
    state ^= state << 13;
    state >>>= 0;
    state ^= state >> 17;
    state >>>= 0;
    state ^= state << 5;
    state >>>=0;
    return state / 4294967296;
  };
}

function exponential(rng, rate) {
  return -Math.log(Math.max(1 - rng(), 1e-12)) / rate;
}

function sampleCategorical(rng, probabilities) {
  const draw = rng();
  let cumulative = 0;
  for (let index = 0; index < probabilities.length; index += 1) {
    cumulative += probabilities[index];
    if (draw < cumulative) return index;
  }
  return probabilities.length - 1;
}

function softmax(values) {
  const maximum = Math.max(...values);
  const weights = values.map((value) => Math.exp(value - maximum));
  const total = weights.reduce((sum, value) => sum + value, 0);
  if (!Number.isFinite(total) || total <= 0) return values.map(() => 1 / values.length);
  return weights.map((value) => value / total);
}

function logsumexp(values) {
  const maximum = Math.max(...values);
  return maximum + Math.log(values.reduce((sum, value) => sum + Math.exp(value - maximum), 0));
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function klDivergence(p, q) {
  return p.reduce((sum, value, index) => sum + (value > 0 ? value * Math.log(value / Math.max(q[index], 1e-300)) : 0), 0);
}

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

function keyOf(...parts) {
  return parts.join("|");
}

function seedMachine() {
  return { states: ["q0"], stack: ["S0"], calls: {}, internals: {}, returns: {}, defaultInternalIdentity: true };
}

function stackScaffoldMachine(innerOutput = 0, outerOutput = 1) {
  const machine = clone(seedMachine());
  machine.states.push("q1", "q2", "q3");
  machine.stack.push("S1");
  machine.calls[keyOf("q0", "S0", 0)] = { state: "q1", push: "S1" };
  machine.calls[keyOf("q1", "S1", 0)] = { state: "q1", push: "S1" };
  machine.returns[keyOf("q1", "S1", 0)] = { state: "q0", output: innerOutput };
  machine.returns[keyOf("q0", "S1", 0)] = { state: "q0", output: outerOutput };
  for (let symbol = 0; symbol < SYMBOLS.length; symbol++) {
    for (let action = 3; action < ACTIONS; action++) {
      const group = Math.floor((action - 1) / 2);
      machine.internals[keyOf("q0", "S0", SYMBOLS[symbol], action)] = { state: "q0", output: (symbol + group) % OUTCOMES };
    }
    machine.internals[keyOf("q0", "S0", SYMBOLS[symbol], 0)] = { state: "q2", output: symbol };
    machine.internals[keyOf("q2", "S0", SYMBOLS[symbol], 0)] = { state: "q0", output: symbol };
    machine.internals[keyOf("q1", "S1", SYMBOLS[symbol], 0)] = { state: "q3", output: symbol };
    machine.internals[keyOf("q3", "S1", SYMBOLS[symbol], 0)] = { state: "q1", output: symbol };
  }
  return canonical(machine);
}

function stackScaffoldFamily() {
  const family = [];
  for (let innerOutput = 0; innerOutput < OUTCOMES; innerOutput += 1) {
    for (let outerOutput = 0; outerOutput < OUTCOMES; outerOutput += 1) {
      family.push(stackScaffoldMachine(innerOutput, outerOutput));
    }
  }
  return family;
}

function canonical(machine) {
  const compare = (a, b) => a < b ? -1 : a > b ? 1 : 0;
  const sortedObject = (object) => Object.fromEntries(Object.entries(object).sort(([a], [b]) => compare(a, b)));
  return {
    states: [...machine.states].sort(compare),
    stack: [...machine.stack].sort(compare),
    calls: sortedObject(machine.calls),
    internals: sortedObject(machine.internals),
    returns: sortedObject(machine.returns),
    defaultInternalIdentity: machine.defaultInternalIdentity === true,
  };
}

function machineKey(machine) {
  return JSON.stringify(canonical(machine));
}

function compareStrings(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function codeBits(machine) {
  return 4 * (machine.states.length + machine.stack.length)
    + 16 * (Object.keys(machine.calls).length + Object.keys(machine.internals).length + Object.keys(machine.returns).length)
    + 8 + (machine.defaultInternalIdentity ? 1 : 0);
}

function neighbors(machine) {
  const result = [];
  const add = (candidate) => result.push(canonical(candidate));
  const nextState = ["q1", "q2", "q3"][machine.states.length - 1];
  if (nextState) {
    const candidate = clone(machine);
    candidate.states.push(nextState);
    add(candidate);
  }
  if (machine.stack.length < 2) {
    const candidate = clone(machine);
    candidate.stack.push("S1");
    add(candidate);
  }
  for (const state of machine.states) {
    for (const top of machine.stack) {
      for (let action = 0; action < ACTIONS; action += 1) {
        const callKey = keyOf(state, top, action);
        if (!machine.calls[callKey]) {
          for (const target of machine.states) {
            for (const push of machine.stack) {
              const candidate = clone(machine);
              candidate.calls[callKey] = { state: target, push };
              add(candidate);
            }
          }
        }
        const returnKey = keyOf(state, top, action);
        if (!machine.returns[returnKey]) {
          for (const target of machine.states) {
            for (let output = 0; output < OUTCOMES; output += 1) {
              const candidate = clone(machine);
              candidate.returns[returnKey] = { state: target, output };
              add(candidate);
            }
          }
        }
        for (const symbol of SYMBOLS) {
          const internalKey = keyOf(state, top, symbol, action);
          if (!machine.internals[internalKey]) {
            for (const target of machine.states) {
              for (let output = 0; output < OUTCOMES; output += 1) {
                if (machine.defaultInternalIdentity && target === state && output === SYMBOLS.indexOf(symbol)) continue;
                const candidate = clone(machine);
                candidate.internals[internalKey] = { state: target, output };
                add(candidate);
              }
            }
          }
        }
      }
    }
  }
  return result;
}

function enumerateLibrary() {
  const seed = canonical(seedMachine());
  const scaffolds = stackScaffoldFamily();
  const library = [seed, ...scaffolds];
  const seen = new Set(library.map(machineKey));
  for (let cursor = 0; cursor < library.length && library.length < MAX_CANDIDATES; cursor += 1) {
    for (const candidate of neighbors(library[cursor])) {
      const key = machineKey(candidate);
      if (seen.has(key)) continue;
      seen.add(key);
      library.push(candidate);
      if (library.length >= MAX_CANDIDATES) break;
    }
  }
  return library;
}

function transition(machine, config, symbol, action) {
  const top = config.stack[config.stack.length - 1];
  if (symbol === "CALL") {
    const rule = machine.calls[keyOf(config.state, top, action)];
    if (!rule) return { valid: false };
    return {
      valid: true,
      kind: "call",
      output: null,
      config: { state: rule.state, stack: [...config.stack, rule.push] },
      rate: 0.4 + 0.15 * machine.states.indexOf(rule.state) + 0.1 * config.stack.length,
    };
  }
  if (symbol === "RET") {
    const rule = machine.returns[keyOf(config.state, top, action)];
    if (!rule || config.stack.length <= 1) return { valid: false };
    return {
      valid: true,
      kind: "return",
      output: rule.output,
      config: { state: rule.state, stack: config.stack.slice(0, -1) },
      rate: 0.4 + 0.15 * machine.states.indexOf(rule.state) + 0.1 * (config.stack.length - 1),
    };
  }
  const rule = machine.internals[keyOf(config.state, top, symbol, action)];
  if (!rule && !machine.defaultInternalIdentity) return { valid: false };
  const target = rule ? rule.state : config.state;
  const output = rule ? rule.output : SYMBOLS.indexOf(symbol);
  return {
    valid: true,
    kind: "internal",
    output,
    config: { state: target, stack: [...config.stack] },
    rate: 0.4 + 0.15 * machine.states.indexOf(target) + 0.1 * (config.stack.length - 1),
  };
}

function stackReady(machine) {
  let config = { state: "q0", stack: ["S0"] };
  for (const symbol of ["CALL", "CALL", "RET", "RET"]) {
    const result = transition(machine, config, symbol, 0);
    if (!result.valid) return false;
    config = result.config;
  }
  return config.state === "q0" && config.stack.length === 1;
}

function categoricalFor(output, bias, valid = true) {
  if (!valid) return new Array(OUTCOMES).fill(1 / OUTCOMES);
  if (output === null) return softmax(bias);
  const logits = Array.from({ length: OUTCOMES }, (_, outcome) =>
    Math.log(outcome === output ? 1 - OUTPUT_NOISE : OUTPUT_NOISE / (OUTCOMES - 1)));
  return softmax(logits.map((value, outcome) => value + bias[outcome]));
}

function createWorld(seed) {
  const shift = mixSeed(seed, 0) % 4;
  return {
    seed,
    objects: [0, 1, 2, 3].map((position, id) => ({ id, position: (position + shift + mixSeed(seed, id + 1)) % 4 })),
    bodyPosition: shift,
    energy: 100,
    time: 0,
    goal: 0,
  };
}

function observeSymbol(world) {
  const deltas = world.objects.map((object) => (object.position - world.bodyPosition + 4) % 4);
  if (deltas.includes(0)) return "a";
  if (deltas.includes(1)) return "b";
  if (deltas.includes(3)) return "c";
  return "d";
}

function legalActions() {
  return Array.from({ length: ACTIONS }, (_, action) => action);
}

function stepWorld(world, action, outcome) {
  let effect = false;
  let cost = 0;
  if (action > 0) {
    const slot = Math.floor((action - 1) / 2);
    const direction = action % 2 === 1 ? 1 : 3;
    const object = world.objects[slot];
    object.position = (object.position + direction) % 4;
    world.bodyPosition = outcome;
    effect = true;
    cost = 0.1;
  }
  world.energy = Math.max(0, world.energy - cost);
  world.time += 1;
  return { effect, cost };
}

class UnifiedModel {
  constructor(library, options = {}) {
    this.library = library;
    this.dynamic = options.dynamic !== false;
    this.fullPrior = softmax(library.map((machine) => -Math.log(2) * codeBits(machine)));
    this.admissionLog = [];
    this.active = [0];
    this.hotPositions = [0];
    this.weights = [1];
    this.configs = [{ state: "q0", stack: ["S0"] }];
    this.bias = [0, 0, 0, 0];
    this.nextAdmit = 1;
    this.currentTaskId = null;
    this.currentStreamId = null;
    this.eventPositions = new Map();
    this.conflictCount = 0;
    this.lastNll = null;
    this.mdlCost = this.library.length > 0 ? codeBits(this.library[0]) : 0;
    this.operations = 0;
    this.readoutOperations = 0;
    this.records = [];
    this.sourceOffsets = Object.fromEntries(SOURCES.map((source) => [source, []]));
    this.contentIndex = new Map();
    this.duplicateIndex = new Map();
    this.duplicateEvidenceSkipped = 0;
    this.recentTokens = [];
  }

  prior(index) {
    return this.fullPrior[index];
  }

  wakeContent(context, k, evidenceEnd) {
    const offsets = this.contentIndex.get(context) || [];
    let low = 0;
    let high = offsets.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (offsets[middle] <= evidenceEnd) low = middle + 1;
      else high = middle;
    }
    return offsets.slice(Math.max(0, low - k), low);
  }

  configForPrefix(machine) {
    let config = { state: "q0", stack: ["S0"] };
    const seenEvidence = new Set();
    const positions = new Map();
    for (const record of this.records) {
      if (record.taskId !== this.currentTaskId || record.streamId !== this.currentStreamId) continue;
      const evidenceKey = record.evidenceId || JSON.stringify({ symbol: record.symbol, action: record.action, outcome: record.outcome, wait: record.wait, source: record.source, goal: record.goal });
      const positionKey = JSON.stringify([record.streamId, record.taskId, record.eventIndex]);
      const signature = JSON.stringify({ symbol: record.symbol, action: record.action, outcome: record.outcome, wait: record.wait, source: record.source, goal: record.goal });
      if (seenEvidence.has(evidenceKey)) continue;
      if (positions.has(positionKey) && positions.get(positionKey) !== signature) continue;
      seenEvidence.add(evidenceKey);
      positions.set(positionKey, signature);
      this.operations += 1;
      const result = transition(machine, config, record.symbol, record.action);
      if (result.valid) config = result.config;
    }
    return config;
  }

  maybeAdmit() {
    if (!this.dynamic || this.lastNll === null || this.lastNll <= Math.log(2) || this.nextAdmit >= this.library.length) return;
    const admitted = [];
    for (let index = this.nextAdmit; index < Math.min(this.library.length, this.nextAdmit + ADMISSION_BATCH); index += 1) {
      admitted.push(index);
    }
    if (admitted.length === 0) return;
    this.operations += admitted.length;
    const reserve = 0.1;
    const admittedPriorMass = admitted.reduce((sum, index) => sum + this.prior(index), 0);
    if (!(admittedPriorMass > 0)) return;
    this.weights = this.weights.map((weight) => weight * (1 - reserve));
    const newWeights = admitted.map((index) => reserve * this.prior(index) / admittedPriorMass);
    for (let position = 0; position < admitted.length; position += 1) {
      this.active.push(admitted[position]);
      this.weights.push(newWeights[position]);
      this.configs.push(this.configForPrefix(this.library[admitted[position]]));
    }
    const total = this.weights.reduce((sum, weight) => sum + weight, 0);
    this.weights = this.weights.map((weight) => weight / total);
    this.admissionLog.push({ admitted: [...admitted], reserve, admittedPriorMass });
    this.nextAdmit += admitted.length;
    this.mdlCost += admitted.reduce((sum, index) => sum + codeBits(this.library[index]), 0) + Math.log2(admitted.length);
    this.updateHotPositions();
  }

  updateHotPositions() {
    this.operations += this.active.length;
    this.hotPositions = this.active.map((_index, position) => position)
      .sort((left, right) => this.weights[right] - this.weights[left])
      .slice(0, READOUT_TOP_K);
  }

  predictFull(symbol, action, options = {}) {
    if (options.allowAdmission !== false) this.maybeAdmit();
    const rows = [];
    let validMass = 0;
    for (let position = 0; position < this.active.length; position += 1) {
      const index = this.active[position];
      const result = transition(this.library[index], this.configs[position], symbol, action);
      const distribution = categoricalFor(result.output, this.bias, result.valid);
      const weight = this.weights[position];
      if (result.valid) validMass += weight;
      rows.push({ index, position, result, distribution, weight, rate: result.valid ? result.rate : 0.1 });
    }
    const waitOnly = action === 0 && SYMBOLS.includes(symbol);
    const scoringRows = waitOnly ? rows : validMass > 0 ? rows.filter((row) => row.result.valid) : rows;
    const waitMass = rows.reduce((sum, row) => sum + row.weight, 0);
    const denominator = waitOnly ? (waitMass > 0 ? waitMass : 1) : validMass > 0 ? validMass : 1;
    const mixture = new Array(OUTCOMES).fill(0);
    for (const row of scoringRows) {
      for (let outcome = 0; outcome < OUTCOMES; outcome += 1) mixture[outcome] += row.weight * row.distribution[outcome] / denominator;
    }
    if (validMass === 0) mixture.fill(1 / OUTCOMES);
    this.operations += this.active.length;
    return {
      rows,
      outcome: mixture,
      waitDensity: (wait) => scoringRows.reduce((sum, row) => sum + row.weight * row.rate * Math.exp(-row.rate * wait), 0) / denominator,
    };
  }

  predict(symbol, action, options = {}) {
    if (options.allowAdmission !== false) this.maybeAdmit();
    const positions = [...this.hotPositions];
    const rows = [];
    let validMass = 0;
    for (const position of positions) {
      const index = this.active[position];
      const result = transition(this.library[index], this.configs[position], symbol, action);
      const distribution = categoricalFor(result.output, this.bias, result.valid);
      const weight = this.weights[position];
      if (result.valid) validMass += weight;
      rows.push({ index, position, result, distribution, weight, rate: result.valid ? result.rate : 0.1 });
    }
    const waitOnly = action === 0 && SYMBOLS.includes(symbol);
    const scoringRows = waitOnly ? rows : validMass > 0 ? rows.filter((row) => row.result.valid) : rows;
    const waitMass = rows.reduce((sum, row) => sum + row.weight, 0);
    const denominator = waitOnly ? (waitMass > 0 ? waitMass : 1) : validMass > 0 ? validMass : 1;
    const mixture = new Array(OUTCOMES).fill(0);
    for (const row of scoringRows) {
      for (let outcome = 0; outcome < OUTCOMES; outcome += 1) mixture[outcome] += row.weight * row.distribution[outcome] / denominator;
    }
    if (!waitOnly && validMass === 0) mixture.fill(1 / OUTCOMES);
    this.readoutOperations += positions.length;
    return {
      rows,
      outcome: mixture,
      waitDensity: (wait) => scoringRows.reduce((sum, row) => sum + row.weight * row.rate * Math.exp(-row.rate * wait), 0) / denominator,
    };
  }

  observe(event, options = {}) {
    const update = options.update !== false;
    if (event.streamId !== this.currentStreamId || event.taskId !== this.currentTaskId) {
      this.currentStreamId = event.streamId;
      this.currentTaskId = event.taskId;
      this.configs = this.configs.map(() => ({ state: "q0", stack: ["S0"] }));
    }
    const duplicateKey = event.evidenceId || JSON.stringify({ symbol: event.symbol, action: event.action, outcome: event.outcome, wait: event.wait, source: event.source, goal: event.goal });
    const positionKey = JSON.stringify([event.streamId, event.taskId, event.eventIndex]);
    const contentSignature = JSON.stringify({ symbol: event.symbol, action: event.action, outcome: event.outcome, wait: event.wait, source: event.source, goal: event.goal });
    const conflict = update && this.eventPositions.has(positionKey) && this.eventPositions.get(positionKey) !== contentSignature;
    if (conflict) {
      this.conflictCount += 1;
      this.appendRecord(event, duplicateKey);
      return { nll: Infinity, prediction: this.predict(event.symbol, event.action, { allowAdmission: false }), duplicate: false, conflict: true };
    }
    const duplicate = update && this.duplicateIndex.has(duplicateKey);
    if (update && !duplicate && options.allowAdmission !== false) this.maybeAdmit();
    const prediction = update || options.skipSparseReadout ? null : this.predict(event.symbol, event.action, { allowAdmission: false });
    const fullPrediction = this.predictFull(event.symbol, event.action, { allowAdmission: false });
    let likelihood = 0;
    const nextWeights = [];
    const nextConfigs = [];
    for (const row of fullPrediction.rows) {
      const waitOnly = event.action === 0 && SYMBOLS.includes(event.symbol);
      const outcomeLikelihood = event.outcome === null || waitOnly ? 1 : row.distribution[event.outcome];
      const structureLikelihood = waitOnly ? 1 : row.result.valid ? 1 : 1e-6;
      const rowLikelihood = outcomeLikelihood * structureLikelihood * row.rate * Math.exp(-row.rate * event.wait);
      likelihood += row.weight * rowLikelihood;
      nextWeights.push(row.weight * rowLikelihood);
      nextConfigs.push(row.result.valid ? row.result.config : this.configs[row.position]);
    }
    const nll = -Math.log(Math.max(likelihood, 1e-300));
    if (!(likelihood > 0) || !Number.isFinite(likelihood)) {
      return { nll: Infinity, prediction: prediction || fullPrediction, fullPrediction, likelihood, duplicate, conflict: false };
    }
    if (!duplicate) {
      this.weights = nextWeights.map((weight) => weight / likelihood);
      this.configs = nextConfigs;
      this.updateHotPositions();
      if (update) this.lastNll = nll;
    }
    if (update) {
      this.eventPositions.set(positionKey, contentSignature);
      if (duplicate) this.duplicateEvidenceSkipped += 1;
      this.appendRecord(event, duplicateKey);
    }
    return { nll, prediction: prediction || fullPrediction, fullPrediction, likelihood, duplicate, conflict: false };
  }

  appendRecord(event, duplicateKey) {
    this.operations += 1;
    const ordinal = this.records.length;
    const token = `${event.symbol}:${event.action}:${event.outcome}:${event.source}`;
    this.recentTokens.push(token);
    if (this.recentTokens.length > 16) this.recentTokens.shift();
    const context = JSON.stringify(this.recentTokens);
    const record = { ordinal, ...event, context };
    this.records.push(record);
    this.sourceOffsets[event.source].push(ordinal);
    if (!this.contentIndex.has(context)) this.contentIndex.set(context, []);
    this.contentIndex.get(context).push(ordinal);
    const stats = this.duplicateIndex.get(duplicateKey) || { first: ordinal, latest: ordinal, count: 0 };
    stats.latest = ordinal;
    stats.count += 1;
    this.duplicateIndex.set(duplicateKey, stats);
  }

  hotMemoryBytes() {
    const positions = [...this.hotPositions];
    return Buffer.byteLength(JSON.stringify({
      positions,
      machines: positions.map((position) => this.library[this.active[position]]),
      weights: positions.map((position) => this.weights[position]),
      configs: positions.map((position) => this.configs[position]),
      bias: this.bias,
      recentTokens: this.recentTokens,
    }));
  }

  activeMemoryBytes() {
    return Buffer.byteLength(JSON.stringify({
      machines: this.active.map((index) => this.library[index]),
      weights: this.weights,
      configs: this.configs,
      bias: this.bias,
      recentTokens: this.recentTokens,
    }));
  }

  memoryBytes() {
    return Buffer.byteLength(encodeSnapshot({
      state: this.snapshot(),
      contentIndex: [...this.contentIndex],
      duplicateIndex: [...this.duplicateIndex],
    }));
  }

  snapshot() {
    return structuredClone({
      version: 1,
      library: this.library,
      fullPrior: this.fullPrior,
      dynamic: this.dynamic,
      active: this.active,
      hotPositions: this.hotPositions,
      weights: this.weights,
      configs: this.configs,
      bias: this.bias,
      nextAdmit: this.nextAdmit,
      currentTaskId: this.currentTaskId,
      currentStreamId: this.currentStreamId,
      eventPositions: this.eventPositions,
      conflictCount: this.conflictCount,
      lastNll: this.lastNll,
      mdlCost: this.mdlCost,
      operations: this.operations,
      readoutOperations: this.readoutOperations,
      admissionLog: this.admissionLog,
      duplicateEvidenceSkipped: this.duplicateEvidenceSkipped,
      records: this.records,
      sourceOffsets: this.sourceOffsets,
      recentTokens: this.recentTokens,
    });
  }

  fork() {
    const copy = new UnifiedModel(this.library, { dynamic: this.dynamic });
    copy.restore(this.snapshot());
    return copy;
  }

  restore(snapshot) {
    const state = structuredClone(snapshot);
    assert.equal(state.version, 1);
    this.library = state.library;
    this.fullPrior = state.fullPrior;
    this.dynamic = state.dynamic;
    this.active = state.active;
    this.hotPositions = state.hotPositions || [0];
    this.weights = state.weights;
    this.configs = state.configs;
    this.bias = state.bias;
    assert(this.bias.length === OUTCOMES && this.bias.every((value) => value === 0));
    this.nextAdmit = state.nextAdmit;
    this.currentTaskId = state.currentTaskId ?? null;
    this.currentStreamId = state.currentStreamId ?? null;
    this.conflictCount = state.conflictCount || 0;
    this.lastNll = state.lastNll;
    this.mdlCost = state.mdlCost;
    this.operations = state.operations;
    this.readoutOperations = state.readoutOperations || 0;
    this.admissionLog = state.admissionLog;
    this.duplicateEvidenceSkipped = state.duplicateEvidenceSkipped || 0;
    this.records = state.records;
    this.sourceOffsets = state.sourceOffsets;
    this.recentTokens = state.recentTokens;
    this.contentIndex = new Map();
    this.duplicateIndex = new Map();
    this.eventPositions = new Map();
    for (const record of this.records) {
      const positionKey = JSON.stringify([record.streamId, record.taskId, record.eventIndex]);
      const contentSignature = JSON.stringify({ symbol: record.symbol, action: record.action, outcome: record.outcome, wait: record.wait, source: record.source, goal: record.goal });
      if (!this.eventPositions.has(positionKey)) this.eventPositions.set(positionKey, contentSignature);
      if (!this.contentIndex.has(record.context)) this.contentIndex.set(record.context, []);
      this.contentIndex.get(record.context).push(record.ordinal);
      const duplicateKey = record.evidenceId || JSON.stringify({ symbol: record.symbol, action: record.action, outcome: record.outcome, wait: record.wait, source: record.source, goal: record.goal });
      const stats = this.duplicateIndex.get(duplicateKey) || { first: record.ordinal, latest: record.ordinal, count: 0 };
      stats.latest = record.ordinal;
      stats.count += 1;
      this.duplicateIndex.set(duplicateKey, stats);
    }
  }
}

function generateEvents(env, taskCount, depth, source, _rng, options = {}) {
  const events = [];
  const dataTicks = options.dataTicks || 6;
  const baseSeed = env.world.seed;
  const streamId = sha256(JSON.stringify({ source, streamOrdinal: STREAM_SERIAL++, taskCount, depth, dataTicks }));
  for (let task = 0; task < taskCount; task += 1) {
    const taskRng = xorshift(mixSeed(baseSeed, task, source.length, depth, dataTicks));
    env.config = { state: "q0", stack: ["S0"] };
    env.world = createWorld(mixSeed(baseSeed, task, source.length, depth, dataTicks, 1));
    env.world.goal = Math.floor(taskRng() * OUTCOMES);
    const sequence = [];
    for (let level = 0; level < depth; level += 1) sequence.push("CALL");
    for (let tick = 0; tick < dataTicks; tick += 1) sequence.push("DATA");
    for (let level = 0; level < depth; level += 1) sequence.push("RET");
    for (let eventIndex = 0; eventIndex < sequence.length; eventIndex += 1) {
      const kind = sequence[eventIndex];
      const symbol = kind === "DATA" ? observeSymbol(env.world) : kind;
      const action = kind === "DATA" ? (options.forceDataAction ?? 1 + Math.floor(taskRng() * (ACTIONS - 1))) : 0;
      const hidden = transition(env.machine, env.config, symbol, action);
      if (kind !== "DATA" && !hidden.valid) throw new Error("hidden stack program has an invalid boundary transition");
      const truth = kind === "DATA" && action === 0 ? env.world.bodyPosition : hidden.valid ? hidden.output : kind === "DATA" ? env.world.bodyPosition : null;
      const truthDistribution = truth === null
        ? null
        : kind === "DATA" && action === 0
          ? Array.from({ length: OUTCOMES }, (_, outcome) => outcome === env.world.bodyPosition ? 1 : 0)
          : categoricalFor(truth, [0, 0, 0, 0], true);
      const outcome = truthDistribution === null ? null : sampleCategorical(taskRng, truthDistribution);
      if (kind === "DATA") stepWorld(env.world, action, outcome);
      else env.world.time += 1;
      const wait = exponential(taskRng, hidden.valid ? hidden.rate : 0.5);
      const eventSource = kind === "DATA" && action === 0 ? "IDLE" : source;
      const evidenceId = sha256(JSON.stringify({ streamId, taskId: task, eventIndex, symbol, action, outcome, wait, source: eventSource, goal: env.world.goal }));
      events.push({
        streamId,
        taskId: task,
        eventIndex,
        evidenceId,
        symbol,
        action,
        outcome,
        wait,
        truth,
        truthDistribution,
        source: eventSource,
        goal: env.world.goal,
      });
      env.config = hidden.valid ? hidden.config : env.config;
    }
  }
  env.world.seed = baseSeed;
  return events;
}

function visibleEvidenceId(event) {
  return sha256(JSON.stringify({
    streamId: event.streamId,
    taskId: event.taskId,
    eventIndex: event.eventIndex,
    symbol: event.symbol,
    action: event.action,
    outcome: event.outcome,
    wait: event.wait,
    source: event.source,
    goal: event.goal,
  }));
}

function controlledActionEvents(machine, baseSeed, repeats) {
  const events = [];
  const streamId = sha256(JSON.stringify({ source: "PRETRAIN", streamOrdinal: STREAM_SERIAL++, kind: "ACTION_TABLE", repeats }));
  let taskId = 0;
  for (let symbol = 0; symbol < SYMBOLS.length; symbol++) {
    for (let action = 1; action < ACTIONS; action++) {
      for (let repeat = 0; repeat < repeats; repeat++) {
        const layouts = [[0, 1, 2, 3], [1, 2, 3, 1], [3, 2, 2, 2], [2, 2, 2, 2]];
        const world = {
          seed: 0,
          objects: layouts[symbol].map((position, id) => ({ id, position })),
          bodyPosition: 0,
          energy: 100,
          time: 0,
          goal: 0,
        };
        assert.equal(observeSymbol(world), SYMBOLS[symbol]);
        const rng = xorshift(mixSeed(baseSeed, 901, symbol, action, repeat));
        const config = { state: "q0", stack: ["S0"] };
        const result = transition(machine, config, SYMBOLS[symbol], action);
        const truthDistribution = categoricalFor(result.output, [0, 0, 0, 0], true);
        const event = {
          streamId,
          taskId: taskId++,
          eventIndex: 0,
          symbol: SYMBOLS[symbol],
          action,
          outcome: sampleCategorical(rng, truthDistribution),
          wait: exponential(rng, result.rate),
          truth: result.output,
          truthDistribution,
          source: "PRETRAIN",
          goal: (world.bodyPosition + 1 + Math.floor(rng() * (OUTCOMES - 1))) % OUTCOMES,
        };
        event.evidenceId = visibleEvidenceId(event);
        events.push(event);
      }
    }
  }
  return events;
}

function controlledWaitEvents(machine, baseSeed, repeats) {
  const events = [];
  const streamId = sha256(JSON.stringify({ source: "PRETRAIN", streamOrdinal: STREAM_SERIAL++, kind: "WAIT_TABLE", repeats }));
  let taskId = 0;
  for (const nested of [false, true]) {
    for (let symbol = 0; symbol < SYMBOLS.length; symbol++) {
      for (let repeat = 0; repeat < repeats; repeat++) {
        const rng = xorshift(mixSeed(baseSeed, 910, Number(nested), symbol, repeat));
        const world = createWorld(mixSeed(baseSeed, 911, Number(nested), symbol, repeat));
        const goal = (world.bodyPosition + 1 + Math.floor(rng() * (OUTCOMES - 1))) % OUTCOMES;
        let config = { state: "q0", stack: ["S0"] };
        let eventIndex = 0;
        if (nested) {
          for (let level = 0; level < 2; level++) {
            const result = transition(machine, config, "CALL", 0);
            const event = {
              streamId,
              taskId,
              eventIndex: eventIndex++,
              symbol: "CALL",
              action: 0,
              outcome: null,
              wait: exponential(rng, result.rate),
              truth: null,
              truthDistribution: null,
              source: "PRETRAIN",
              goal,
            };
            event.evidenceId = visibleEvidenceId(event);
            events.push(event);
            config = result.config;
          }
        }
        const result = transition(machine, config, SYMBOLS[symbol], 0);
        const truthDistribution = Array.from({ length: OUTCOMES }, (_unused, outcome) => outcome === world.bodyPosition ? 1 : 0);
        const event = {
          streamId,
          taskId,
          eventIndex,
          symbol: SYMBOLS[symbol],
          action: 0,
          outcome: world.bodyPosition,
          wait: exponential(rng, result.rate),
          truth: world.bodyPosition,
          truthDistribution,
          source: "IDLE",
          goal,
        };
        event.evidenceId = visibleEvidenceId(event);
        events.push(event);
        taskId++;
      }
    }
  }
  return events;
}

function actionTableRecovery(model, events) {
  let correct = 0;
  const rows = [];
  for (const event of events) {
    const evaluator = model.fork();
    evaluator.configs = evaluator.configs.map(() => ({ state: "q0", stack: ["S0"] }));
    const prediction = evaluator.predict(event.symbol, event.action, { allowAdmission: false }).outcome;
    const predicted = prediction.indexOf(Math.max(...prediction));
    const truth = event.truth;
    if (predicted === truth) correct++;
    rows.push({ symbol: event.symbol, action: event.action, truth, predicted, probability: prediction[truth] });
  }
  return { correct, count: events.length, accuracy: correct / events.length, rows };
}

function predictiveKl(p, q) {
  return p.reduce((sum, value, index) => value > 0 ? sum + value * Math.log(value / Math.max(q[index], 1e-300)) : sum, 0);
}

function waitDensityKl(before, after, horizon) {
  const bins = 64;
  const p = [], q = [];
  for (let index = 1; index <= bins; index++) {
    const wait = horizon * index / bins;
    p.push(before(wait));
    q.push(after(wait));
  }
  const pTotal = p.reduce((sum, value) => sum + value, 0);
  const qTotal = q.reduce((sum, value) => sum + value, 0);
  return predictiveKl(p.map((value) => value / pTotal), q.map((value) => value / qTotal));
}

function remoteRetOutput(machine) {
  let config = { state: "q0", stack: ["S0"] };
  let result = null;
  for (const symbol of ["CALL", "CALL", "RET"]) {
    result = transition(machine, config, symbol, 0);
    if (!result.valid) return null;
    config = result.config;
  }
  return result.output;
}

function remoteRetDistribution(model, full = false) {
  const positions = full ? model.active.map((_unused, position) => position) : model.hotPositions;
  const outcome = new Array(OUTCOMES).fill(0);
  let total = 0;
  for (const position of positions) {
    const index = model.active[position];
    const output = remoteRetOutput(model.library[index]);
    if (output === null) continue;
    const distribution = categoricalFor(output, [0, 0, 0, 0], true);
    const weight = model.weights[position];
    total += weight;
    for (let value = 0; value < OUTCOMES; value++) outcome[value] += weight * distribution[value];
  }
  if (!(total > 0)) return new Array(OUTCOMES).fill(1 / OUTCOMES);
  return outcome.map((value) => value / total);
}

function contentHistory(library, candidateIndex, output, streamId) {
  const machine = library[candidateIndex];
  const events = [];
  for (let taskId = 0; taskId < 8; taskId++) {
    let config = { state: "q0", stack: ["S0"] };
    for (let eventIndex = 0; eventIndex < 3; eventIndex++) {
      const symbol = ["CALL", "CALL", "RET"][eventIndex];
      const result = transition(machine, config, symbol, 0);
      const truth = symbol === "RET" ? output : null;
      const truthDistribution = truth === null ? null : categoricalFor(truth, [0, 0, 0, 0], true);
      const event = {
        streamId,
        taskId,
        eventIndex,
        symbol,
        action: 0,
        outcome: truth,
        wait: exponential(xorshift(mixSeed(700, taskId, eventIndex)), result.rate),
        truth,
        truthDistribution,
        source: "WORLD",
        goal: 0,
      };
      event.evidenceId = visibleEvidenceId(event);
      events.push(event);
      config = result.config;
    }
  }
  return events;
}

function buildContentProbe(library) {
  const calibrationStream = sha256(JSON.stringify({ source: "WORLD", streamOrdinal: STREAM_SERIAL++, kind: "CONTENT_CALIBRATION" }));
  const specs = [
    { symbol: "CALL", action: 0, outcome: null, truth: null },
    { symbol: "CALL", action: 0, outcome: null, truth: null },
    { symbol: "RET", action: 0, outcome: 0, truth: 0 },
    { symbol: "a", action: 3, outcome: 1, truth: 1 },
  ];
  const calibrationEvents = specs.map((spec, eventIndex) => {
    const truthDistribution = spec.truth === null ? null : categoricalFor(spec.truth, [0, 0, 0, 0], true);
    const event = {
      streamId: calibrationStream,
      taskId: 0,
      eventIndex,
      symbol: spec.symbol,
      action: spec.action,
      outcome: spec.outcome,
      wait: 0.5,
      truth: spec.truth,
      truthDistribution,
      source: "WORLD",
      goal: 0,
    };
    event.evidenceId = visibleEvidenceId(event);
    return event;
  });
  const calibration = new UnifiedModel(library, { dynamic: true });
  scoreEvents(calibration, calibrationEvents, true);
  const candidates = calibration.active.map((index, position) => ({
    position,
    index,
    mass: calibration.weights[position],
    output: remoteRetOutput(library[index]),
  })).filter((row) => row.index >= 1 && row.index <= SCAFFOLD_VARIANTS && row.mass >= 0.01 && row.output !== null)
    .sort((left, right) => right.mass - left.mass || left.index - right.index);
  const first = candidates[0];
  const second = candidates.find((row) => row.output !== first?.output);
  const pair = first && second ? [first, second] : candidates;
  const valid = Boolean(first && second);
  if (!valid) return { valid: false, pair, eventsA: [], eventsB: [], eventsC: [] };
  const streamId = sha256(JSON.stringify({ source: "WORLD", streamOrdinal: STREAM_SERIAL++, kind: "CONTENT_PROBE" }));
  const eventsA = contentHistory(library, pair[0].index, pair[0].output, streamId);
  const eventsB = contentHistory(library, pair[1].index, pair[1].output, streamId);
  const eventsC = clone(eventsA);
  const contentA = calibration.fork();
  const contentB = calibration.fork();
  const contentC = calibration.fork();
  scoreEvents(contentA, eventsA, true);
  scoreEvents(contentB, eventsB, true);
  scoreEvents(contentC, eventsC, true);
  const deployedA = remoteRetDistribution(contentA);
  const deployedB = remoteRetDistribution(contentB);
  const deployedC = remoteRetDistribution(contentC);
  const fullA = remoteRetDistribution(contentA, true);
  const fullB = remoteRetDistribution(contentB, true);
  return {
    valid: true,
    pair,
    eventsA,
    eventsB,
    eventsC,
    contentEffect: predictiveKl(deployedA, deployedB),
    sameContentEffect: predictiveKl(deployedA, deployedC),
    fullContentEffect: predictiveKl(fullA, fullB),
    deployedA,
    deployedB,
    deployedC,
  };
}

function taskDataSequences(events) {
  const tasks = new Map();
  for (const event of events) {
    if (!SYMBOLS.includes(event.symbol)) continue;
    if (!tasks.has(event.taskId)) tasks.set(event.taskId, []);
    tasks.get(event.taskId).push(event.symbol);
  }
  return [...tasks.values()].map((sequence) => sequence.join(""));
}

function selectUnseenTasks(events, seenSequences, limit) {
  const tasks = new Map();
  for (const event of events) {
    if (!tasks.has(event.taskId)) tasks.set(event.taskId, []);
    tasks.get(event.taskId).push(event);
  }
  const selected = [];
  for (const taskEvents of tasks.values()) {
    const sequence = taskDataSequences(taskEvents)[0];
    if (seenSequences.has(sequence)) continue;
    selected.push(...taskEvents);
    if (selected.length >= limit * 8) break;
  }
  return selected;
}

function scoreEvents(model, events, update = false, options = {}) {
  const target = update ? model : model.fork();
  const operationsBefore = target.operations;
  let readoutOperations = 0;
  let nll = 0;
  let outcomeNll = 0;
  let klSum = 0;
  let correct = 0;
  let count = 0;
  for (const event of events) {
    const result = target.observe(visibleEvent(event), { update, skipSparseReadout: options.fullReadout === true });
    const prediction = options.fullReadout ? result.fullPrediction : result.prediction;
    readoutOperations += prediction.rows.length;
    nll += result.nll;
    const scoredOutcome = event.outcome !== null && (event.action !== 0 || event.symbol === "RET");
    if (scoredOutcome) {
      outcomeNll -= Math.log(Math.max(prediction.outcome[event.outcome], 1e-300));
      if (event.truthDistribution) klSum += klDivergence(event.truthDistribution, prediction.outcome);
      let best = 0;
      for (let outcome = 1; outcome < OUTCOMES; outcome += 1) {
        if (prediction.outcome[outcome] > prediction.outcome[best]) best = outcome;
      }
      if (best === event.outcome) correct += 1;
      count += 1;
    }
  }
  assert(Number.isFinite(nll) && Number.isFinite(outcomeNll) && Number.isFinite(correct));
  assert(klSum === 0 || Number.isFinite(klSum));
  return {
    nll: nll / events.length,
    outcomeNll: outcomeNll / count,
    outcomeCount: count,
    kl: eventHasTruth(events) ? klSum / count : null,
    accuracy: correct / count,
    count,
    eventCount: events.length,
    operations: target.operations - operationsBefore,
    readoutOperations,
  };
}

function visibleEvent(event) {
  const { truth, truthDistribution, ...visible } = event;
  return visible;
}

function eventHasTruth(events) {
  return events.some((event) => event.outcome !== null && event.truthDistribution);
}

function fitEmpirical(events, options = {}) {
  const table = new Map();
  const marginal = new Map();
  let waitSum = 0;
  let waitCount = 0;
  for (const event of events) {
    const waitOnly = event.action === 0 && SYMBOLS.includes(event.symbol);
    if (options.observationOnly && !waitOnly) continue;
    if (!waitOnly) {
      const key = options.ignoreAction ? event.symbol : `${event.symbol}:${event.action}`;
      if (!table.has(key)) table.set(key, new Array(OUTCOMES).fill(0));
      if (event.outcome !== null) table.get(key)[event.outcome] += 1;
      if (!marginal.has(event.symbol)) marginal.set(event.symbol, new Array(OUTCOMES).fill(0));
      if (event.outcome !== null) marginal.get(event.symbol)[event.outcome] += 1;
    }
    waitSum += event.wait;
    waitCount += 1;
  }
  const meanWait = waitCount > 0 ? waitSum / waitCount : 1;
  const distribution = (counts) => {
    const total = counts.reduce((sum, value) => sum + value, 0);
    return counts.map((value) => (value + 1) / (total + OUTCOMES));
  };
  const baseline = {
    operations: 0,
    readoutOperations: 0,
    predict(event) {
      baseline.operations += 1;
      baseline.readoutOperations += 1;
      const counts = table.get(options.ignoreAction ? event.symbol : `${event.symbol}:${event.action}`)
        || marginal.get(event.symbol)
        || new Array(OUTCOMES).fill(0);
      const outcome = distribution(counts);
      return { outcome, waitDensity: (wait) => Math.exp(-wait / meanWait) / meanWait };
    },
    memoryBytes: Buffer.byteLength(JSON.stringify({ table: [...table], marginal: [...marginal], meanWait })),
  };
  return baseline;
}

function scoreBaseline(baseline, events) {
  let nll = 0;
  const operationsBefore = baseline.operations;
  const readoutOperationsBefore = baseline.readoutOperations;
  let outcomeNll = 0;
  let klSum = 0;
  let correct = 0;
  let count = 0;
  for (const event of events) {
    const prediction = baseline.predict(event);
    const scoredOutcome = event.outcome !== null && (event.action !== 0 || event.symbol === "RET");
    if (scoredOutcome) {
      outcomeNll -= Math.log(Math.max(prediction.outcome[event.outcome], 1e-300));
      if (event.truthDistribution) klSum += klDivergence(event.truthDistribution, prediction.outcome);
    }
    nll -= Math.log(Math.max(prediction.waitDensity(event.wait), 1e-300));
    if (scoredOutcome) {
      nll -= Math.log(Math.max(prediction.outcome[event.outcome], 1e-300));
      let best = 0;
      for (let outcome = 1; outcome < OUTCOMES; outcome += 1) {
        if (prediction.outcome[outcome] > prediction.outcome[best]) best = outcome;
      }
      if (best === event.outcome) correct += 1;
      count += 1;
    }
  }
  assert(Number.isFinite(nll) && Number.isFinite(outcomeNll) && Number.isFinite(correct));
  assert(klSum === 0 || Number.isFinite(klSum));
  return {
    nll: nll / events.length,
    outcomeNll: outcomeNll / count,
    outcomeCount: count,
    kl: eventHasTruth(events) ? klSum / count : null,
    accuracy: correct / count,
    count,
    operations: baseline.operations - operationsBefore,
    readoutOperations: baseline.readoutOperations - readoutOperationsBefore,
  };
}

function pairedHoeffding(deltas, familyDelta, boundedRange = 1) {
  const clipped = deltas.map((value) => Math.max(-boundedRange, Math.min(boundedRange, value)));
  const radius = boundedRange * Math.sqrt(2 * Math.log(2 / familyDelta) / deltas.length);
  const average = mean(clipped);
  return { average, radius, lower: average - radius, upper: average + radius, boundedRange, clipped };
}

function taskMeanDeltas(events, deltas) {
  const groups = new Map();
  for (let index = 0; index < events.length; index += 1) {
    const task = events[index].taskId;
    if (!groups.has(task)) groups.set(task, []);
    groups.get(task).push(deltas[index]);
  }
  return [...groups.values()].map(mean);
}

function literalProbe(model, probes) {
  let recalled = 0;
  let correctReturned = 0;
  let totalReturned = 0;
  for (const probe of probes) {
    const returned = model.wakeContent(probe.context, 8, model.records.length - 1);
    if (returned.includes(probe.ordinal)) recalled += 1;
    correctReturned += returned.filter((ordinal) => model.records[ordinal]?.context === probe.context).length;
    totalReturned += returned.length;
  }
  return {
    recall: probes.length === 0 ? 0 : recalled / probes.length,
    precision: totalReturned === 0 ? 0 : correctReturned / totalReturned,
    probes: probes.length,
    probeHash: createHash("sha256").update(JSON.stringify(probes)).digest("hex"),
    historyLength: model.records.length,
    historyHash: createHash("sha256").update(JSON.stringify(model.records)).digest("hex"),
  };
}

function buildReferenceRecords(events) {
  const records = [];
  const sourceOffsets = Object.fromEntries(SOURCES.map((source) => [source, []]));
  const duplicateCounts = new Map();
  const eventPositions = new Map();
  let conflictCount = 0;
  const recentTokens = [];
  for (const rawEvent of events) {
    const event = visibleEvent(rawEvent);
    const ordinal = records.length;
    const token = `${event.symbol}:${event.action}:${event.outcome}:${event.source}`;
    recentTokens.push(token);
    if (recentTokens.length > 16) recentTokens.shift();
    const context = JSON.stringify(recentTokens);
    records.push({ ordinal, ...event, context });
    sourceOffsets[event.source].push(ordinal);
    const positionKey = JSON.stringify([event.streamId, event.taskId, event.eventIndex]);
    const contentSignature = JSON.stringify({ symbol: event.symbol, action: event.action, outcome: event.outcome, wait: event.wait, source: event.source, goal: event.goal });
    if (eventPositions.has(positionKey) && eventPositions.get(positionKey) !== contentSignature) conflictCount += 1;
    else if (!eventPositions.has(positionKey)) eventPositions.set(positionKey, contentSignature);
    const key = event.evidenceId || JSON.stringify({ symbol: event.symbol, action: event.action, outcome: event.outcome, wait: event.wait, source: event.source, goal: event.goal });
    duplicateCounts.set(key, (duplicateCounts.get(key) || 0) + 1);
  }
  return {
    records,
    sourceOffsets,
    duplicateCounts,
    eventPositions,
    conflictCount,
    duplicateCount: records.length - duplicateCounts.size,
    hash: sha256(JSON.stringify(records)),
  };
}

function conflictFailClosedControl(library, event) {
  const run = (mutate) => {
    const model = new UnifiedModel(library, { dynamic: false });
    model.observe(visibleEvent(event), { update: true });
    const learningState = () => JSON.stringify({ active: model.active, weights: model.weights, configs: model.configs, bias: model.bias, lastNll: model.lastNll, mdlCost: model.mdlCost });
    const before = learningState();
    const conflicting = visibleEvent(event);
    mutate(conflicting);
    const result = model.observe(conflicting, { update: true });
    return { detected: result.conflict, stateUnchanged: before === learningState() };
  };
  const outcome = run((conflicting) => { conflicting.outcome = (conflicting.outcome + 1) % OUTCOMES; });
  const waitOnly = run((conflicting) => { conflicting.wait = conflicting.wait + 1; conflicting.evidenceId = visibleEvidenceId(conflicting); });
  return { outcome, waitOnly, detected: outcome.detected && waitOnly.detected, stateUnchanged: outcome.stateUnchanged && waitOnly.stateUnchanged };
}

function interventionScore(model, env, observationBaseline, probeCount, rng) {
  const evaluator = model.fork();
  evaluator.dynamic = false;
  evaluator.currentTaskId = 0;
  evaluator.currentStreamId = "INTERVENTION";
  evaluator.configs = evaluator.configs.map(() => ({ state: "q0", stack: ["S0"] }));
  let modelNll = 0;
  let observationNll = 0;
  let modelSuccess = 0;
  let randomSuccess = 0;
  const successDeltas = [];
  let count = 0;
  const trials = [];
  const interventionActions = legalActions();
  for (let probe = 0; probe < probeCount; probe += 1) {
    const symbol = observeSymbol(env.world);
    const goal = (env.world.bodyPosition + 1 + Math.floor(rng() * (OUTCOMES - 1))) % OUTCOMES;
    const waitPrediction = Array.from({ length: OUTCOMES }, (_, outcome) => outcome === env.world.bodyPosition ? 1 : 0);
    const predictions = interventionActions.map((action) => action === 0
      ? waitPrediction
      : evaluator.predict(symbol, action, { allowAdmission: false }).outcome);
    const observationPredictions = interventionActions.map((action) => action === 0
      ? waitPrediction
      : observationBaseline.predict({ symbol, action }).outcome);
    let bestIndex = 0;
    for (let index = 1; index < interventionActions.length; index += 1) {
      if (predictions[index][goal] > predictions[bestIndex][goal]) bestIndex = index;
    }
    const bestAction = interventionActions[bestIndex];
    const outcomes = interventionActions.map((action) => {
      const branchWorld = clone(env.world);
      const hidden = transition(env.machine, env.config, symbol, action);
      const truth = action === 0 ? branchWorld.bodyPosition : hidden.valid ? hidden.output : branchWorld.bodyPosition;
      const distribution = action === 0
        ? Array.from({ length: OUTCOMES }, (_, outcome) => outcome === truth ? 1 : 0)
        : categoricalFor(truth, [0, 0, 0, 0], true);
      const outcome = sampleCategorical(rng, distribution);
      stepWorld(branchWorld, action, outcome);
      return outcome;
    });
    const actual = outcomes[bestIndex];
    modelNll -= Math.log(Math.max(predictions[bestIndex][actual], 1e-300));
    observationNll -= Math.log(Math.max(observationPredictions[bestIndex][actual], 1e-300));
    const modelHit = actual === goal ? 1 : 0;
    const randomHit = outcomes.filter((outcome) => outcome === goal).length / interventionActions.length;
    if (modelHit) modelSuccess += 1;
    randomSuccess += randomHit;
    successDeltas.push(modelHit - randomHit);
    trials.push({ symbol, goal, bestAction, predictions, observationPredictions, outcomes, actual });
    count += 1;
  }
  assert(Number.isFinite(modelNll) && Number.isFinite(observationNll) && Number.isFinite(modelSuccess) && Number.isFinite(randomSuccess));
  const successGain = successDeltas.reduce((sum, value) => sum + value, 0) / count;
  const successRadius = Math.sqrt(Math.log(2 / 0.05) / (2 * count));
  return {
    modelNll: modelNll / count,
    observationNll: observationNll / count,
    modelSuccess: modelSuccess / count,
    randomSuccess: randomSuccess / count,
    successGain,
    successRadius,
    successLower: successGain - successRadius,
    count,
    trials,
  };
}

function evaluateCandidates(tasks, symbol, action, wait) {
  const rows = tasks.map((task) => {
    const result = transition(task.machine, task.config, symbol, action);
    return { ...task, valid: result.valid, distribution: categoricalFor(result.output, task.bias, result.valid), rate: result.valid ? result.rate : 0.1 };
  });
  const waitOnly = action === 0 && SYMBOLS.includes(symbol);
  const validMass = rows.reduce((sum, row) => sum + (row.valid ? row.weight : 0), 0);
  const scoringRows = waitOnly ? rows : validMass > 0 ? rows.filter((row) => row.valid) : rows;
  const waitMass = rows.reduce((sum, row) => sum + row.weight, 0);
  const denominator = waitOnly ? (waitMass > 0 ? waitMass : 1) : validMass > 0 ? validMass : 1;
  const outcome = new Array(OUTCOMES).fill(0);
  for (const row of scoringRows) {
    for (let index = 0; index < OUTCOMES; index += 1) outcome[index] += row.weight * row.distribution[index] / denominator;
  }
  if (!waitOnly && validMass === 0) outcome.fill(1 / OUTCOMES);
  const waitDensity = scoringRows.reduce((sum, row) => sum + row.weight * row.rate * Math.exp(-row.rate * wait), 0) / denominator;
  return { outcome, waitDensity };
}

async function createParallelPool(tasks, workerCount) {
  const workerSource = `
    const { parentPort } = require("node:worker_threads");
    const OUTCOMES = 4;
    const SYMBOLS = ${JSON.stringify(SYMBOLS)};
    const OUTPUT_NOISE = ${OUTPUT_NOISE};
    const keyOf = ${keyOf.toString()};
    const softmax = ${softmax.toString()};
    const transition = ${transition.toString()};
    const categoricalFor = ${categoricalFor.toString()};
    const evaluateCandidates = ${evaluateCandidates.toString()};
    let tasks = null;
    parentPort.on("message", (message) => {
      if (message.type === "init") {
        tasks = message.tasks;
        parentPort.postMessage({ type: "ready" });
        return;
      }
      const results = message.requests.map((request) => ({
        index: request.index,
        result: evaluateCandidates(tasks, request.symbol, request.action, request.wait),
      }));
      parentPort.postMessage({ type: "result", id: message.id, results });
    });
  `;
  const coldStart = performance.now();
  const pool = { workers: [], workerCount, coldElapsed: 0, tasks, error: null };
  try {
    for (let index = 0; index < workerCount; index++) {
      const worker = new Worker(workerSource, { eval: true });
      worker.on("error", (error) => { pool.error = error; });
      pool.workers.push(worker);
    }
    await Promise.all(pool.workers.map((worker) => new Promise((resolve, reject) => {
      const onError = reject;
      const onMessage = (message) => {
        if (message.type !== "ready") return;
        worker.off("error", onError);
        resolve();
      };
      worker.once("message", onMessage);
      worker.once("error", onError);
      worker.postMessage({ type: "init", tasks });
    })));
  } catch (error) {
    await Promise.all(pool.workers.map((worker) => worker.terminate()));
    throw error;
  }
  pool.coldElapsed = performance.now() - coldStart;
  return pool;
}

async function runParallelBatch(pool, requests) {
  if (pool.error) throw pool.error;
  const tasks = pool.tasks;
  const serialStart = performance.now();
  const serial = requests.map((request, index) => ({ index: requests[index].index, result: evaluateCandidates(tasks, request.symbol, request.action, request.wait) }))
    .sort((left, right) => left.index - right.index)
    .map((row) => row.result);
  const serialElapsed = performance.now() - serialStart;
  const chunks = Array.from({ length: pool.workerCount }, () => []);
  requests.forEach((request, index) => chunks[index % pool.workerCount].push(request));
  const runId = Math.floor(performance.now() * 1000);
  const start = performance.now();
  const resolved = await Promise.all(pool.workers.map((worker, index) => new Promise((resolve, reject) => {
    const cleanup = () => {
      worker.off("message", onMessage);
      worker.off("error", onError);
    };
    const onMessage = (message) => {
      if (message.type !== "result" || message.id !== runId) return;
      cleanup();
      resolve(message.results);
    };
    const onError = (error) => {
      cleanup();
      reject(error);
    };
    worker.on("message", onMessage);
    worker.on("error", onError);
    worker.postMessage({ type: "run", id: runId, requests: chunks[index] });
  })));
  const parallel = resolved.flat().sort((left, right) => left.index - right.index).map((row) => row.result);
  const elapsed = performance.now() - start;
  const maxError = Math.max(...serial.flatMap((result, index) => [
    ...result.outcome.map((value, outcome) => Math.abs(value - parallel[index].outcome[outcome])),
    Math.abs(result.waitDensity - parallel[index].waitDensity),
  ]));
  return { serialElapsed, elapsed, workerCount: pool.workerCount, maxError, batchSize: requests.length };
}

async function closeParallelPool(pool) {
  const start = performance.now();
  await Promise.all(pool.workers.map((worker) => worker.terminate()));
  return performance.now() - start;
}

async function runSeed(seed, library) {
  const rng = xorshift(seed);
  const hiddenCandidates = library.map((machine, index) => ({ machine, index }))
    .filter((row) => row.index >= 1 && row.index <= SCAFFOLD_VARIANTS && stackReady(row.machine));
  assert.equal(hiddenCandidates.length, SCAFFOLD_VARIANTS, "generated library must contain exactly 16 stack-ready composite scaffolds");
  const hidden = hiddenCandidates[seed % hiddenCandidates.length];
  const trainEnv = { machine: hidden.machine, config: { state: "q0", stack: ["S0"] }, world: createWorld(seed + 1000) };
  const trainEvents = generateEvents(trainEnv, 30, 1, "PRETRAIN", rng, { dataTicks: 6 });
  const compositionTrainEvents = generateEvents(trainEnv, 16, 2, "PRETRAIN", rng, { dataTicks: 4 });
  const actionPretrain = controlledActionEvents(hidden.machine, seed + 1800, ACTION_TABLE_REPEATS);
  const waitPretrain = controlledWaitEvents(hidden.machine, seed + 1900, WAIT_TABLE_REPEATS);
  const allTrainEvents = [...trainEvents, ...compositionTrainEvents, ...actionPretrain, ...waitPretrain];
  const baselineSelectionEvents = generateEvents(trainEnv, 12, 1, "WORLD", rng, { dataTicks: 5 });
  const validationEvents = generateEvents(trainEnv, 12, 1, "WORLD", rng, { dataTicks: 6 });
  const actionValidationEvents = controlledActionEvents(hidden.machine, seed + 2800, 1);
  const seenCompositionSequences = new Set(taskDataSequences(compositionTrainEvents));
  const compositionPool = generateEvents(trainEnv, 256, 2, "WORLD", rng, { dataTicks: 4 });
  const compositionEvents = selectUnseenTasks(compositionPool, seenCompositionSequences, 16);
  assert.equal(new Set(compositionEvents.map((event) => event.taskId)).size, 16);
  const testEnv = { machine: hidden.machine, config: { state: "q0", stack: ["S0"] }, world: createWorld(seed + 2000) };
  const testEvents = generateEvents(testEnv, 2000, 2, "WORLD", rng, { dataTicks: 4 });
  const oldEnv = { machine: hidden.machine, config: { state: "q0", stack: ["S0"] }, world: createWorld(seed + 3000) };
  const oldEvents = generateEvents(oldEnv, 12, 1, "WORLD", rng, { dataTicks: 4 });
  const newEnv = { machine: hidden.machine, config: { state: "q0", stack: ["S0"] }, world: createWorld(seed + 4000) };
  const newEvents = generateEvents(newEnv, 20, 1, "SELF", rng, { dataTicks: 4 });

  const model = new UnifiedModel(library, { dynamic: true });
  scoreEvents(model, allTrainEvents, true);
  const candidateTrainMemory = model.memoryBytes();
  const candidateTrainHotMemory = model.hotMemoryBytes();
  const validation = scoreEvents(model, validationEvents, false);
  const actionValidation = actionTableRecovery(model, actionValidationEvents);
  const composition = scoreEvents(model, compositionEvents, false);
  const operationsAfterTrain = model.operations;
  const admittedCodeBits = model.admissionLog.flatMap((entry) => entry.admitted)
    .reduce((sum, index) => sum + codeBits(library[index]), 0);
  const empirical = fitEmpirical(allTrainEvents);
  const observation = fitEmpirical(allTrainEvents, { observationOnly: true });
  const empiricalSelection = scoreBaseline(empirical, baselineSelectionEvents);
  const observationSelection = scoreBaseline(observation, baselineSelectionEvents);
  const empiricalValidation = scoreBaseline(empirical, validationEvents);
  const observationValidation = scoreBaseline(observation, validationEvents);
  const empiricalComposition = scoreBaseline(empirical, compositionEvents);
  const baseline = empiricalSelection.nll <= observationSelection.nll ? empirical : observation;
  const baselineName = baseline === empirical ? "EMPIRICAL" : "OBSERVATION_ONLY";
  const testModel = model.fork();
  const test = scoreEvents(testModel, testEvents, false);
  const candidateHotMemory = testModel.hotMemoryBytes();
  const denseTestModel = model.fork();
  const denseTest = scoreEvents(denseTestModel, testEvents, false, { fullReadout: true });
  const candidateActiveMemory = denseTestModel.activeMemoryBytes();
  const baselineTest = scoreBaseline(baseline, testEvents);
  const pairedModel = model.fork();
  const taskDeltas = taskMeanDeltas(testEvents, testEvents.map((event) => {
    const candidate = pairedModel.observe(visibleEvent(event), { update: false }).nll;
    return candidate - scoreBaseline(baseline, [event]).nll;
  }));
  const paired = pairedHoeffding(taskDeltas, G1_ETA, G1_BOUNDED_RANGE);
  const identificationRequired = Math.ceil((2 * G1_BOUNDED_RANGE ** 2 / G1_GAP ** 2) * Math.log(2 / G1_ETA));
  const interventionModel = model.fork();
  const replayEvents = trainEvents.slice(0, 24).map((event) => {
    const updated = { ...event, streamId: `REPLAY:${event.streamId}`, source: "REPLAY" };
    updated.evidenceId = visibleEvidenceId(updated);
    return updated;
  });

  const noGrowth = new UnifiedModel(library, { dynamic: false });
  scoreEvents(noGrowth, allTrainEvents, true);
  const noGrowthValidation = scoreEvents(noGrowth, validationEvents, false);
  const growthComputeNats = (operationsAfterTrain + validation.operations) * COMPUTE_PRICE_NATS;
  const noGrowthComputeNats = (noGrowth.operations + noGrowthValidation.operations) * COMPUTE_PRICE_NATS;
  const growthValidationNats = validation.nll * validation.eventCount + growthComputeNats;
  const noGrowthValidationNats = noGrowthValidation.nll * noGrowthValidation.eventCount + noGrowthComputeNats;
  const growthControlled = model.fork();
  const noGrowthControlled = noGrowth.fork();
  const continuation = [...newEvents, ...replayEvents];

  const oldBefore = scoreEvents(model, oldEvents, false);
  scoreEvents(model, continuation, true);
  scoreEvents(growthControlled, continuation, true);
  scoreEvents(noGrowthControlled, continuation, true);
  const oldAfter = scoreEvents(model, oldEvents, false);
  const growthFutureTest = scoreEvents(growthControlled, testEvents, false);
  const noGrowthFutureTest = scoreEvents(noGrowthControlled, testEvents, false);
  const futureRegression = growthFutureTest.nll > noGrowthFutureTest.nll + 1e-12;
  const interventionEnv = { machine: hidden.machine, config: { state: "q0", stack: ["S0"] }, world: createWorld(seed + 5500) };
  const intervention = interventionScore(interventionModel, interventionEnv, observation, INTERVENTION_PROBES, rng);

  const wrongEnv = { machine: hidden.machine, config: { state: "q0", stack: ["S0"] }, world: createWorld(seed + 5000) };
  const wrongTrain = generateEvents(wrongEnv, 20, 2, "WORLD", rng, { dataTicks: 4 }).map((event) => {
    if (event.symbol !== "RET") return event;
    const truth = (event.truth + 1) % OUTCOMES;
    const truthDistribution = categoricalFor(truth, [0, 0, 0, 0], true);
    const outcome = sampleCategorical(rng, truthDistribution);
    const updated = { ...event, truth, truthDistribution, outcome };
    updated.evidenceId = visibleEvidenceId(updated);
    return updated;
  });
  const wrongModel = new UnifiedModel(library, { dynamic: true });
  scoreEvents(wrongModel, wrongTrain, true);
  const wrongComposition = scoreEvents(wrongModel, compositionEvents, false);
  const conflictEvent = trainEvents.find((event) => event.outcome !== null && event.action > 0);
  assert.ok(conflictEvent, "no outcome event for conflict control");
  const conflictControl = conflictFailClosedControl(library, conflictEvent);

  const parallelTasks = model.hotPositions.map((position) => ({
    position,
    machine: model.library[model.active[position]],
    config: model.configs[position],
    bias: model.bias,
    weight: model.weights[position],
  }));
  assert.ok(os.cpus().length >= PARALLEL_WORKERS, "r17 requires exactly eight logical CPUs for the fixed Worker protocol");
  const parallelPool = await createParallelPool(parallelTasks, PARALLEL_WORKERS);
  const largestBatch = PARALLEL_BATCH_SIZES[PARALLEL_BATCH_SIZES.length - 1];
  const warmupRequests = Array.from({ length: 256 }, (_unused, index) => {
    const event = testEvents[Math.floor(index * testEvents.length / 256)];
    return { index, symbol: event.symbol, action: event.action, wait: event.wait };
  });
  const parallelBatchMetrics = [];
  let parallelRequestHash = null;
  try {
    await runParallelBatch(parallelPool, warmupRequests);
    for (const batchSize of PARALLEL_BATCH_SIZES) {
      const requests = Array.from({ length: batchSize }, (_unused, index) => {
        const event = testEvents[Math.min(testEvents.length - 1, Math.floor(index * testEvents.length / batchSize))];
        return { index, symbol: event.symbol, action: event.action, wait: event.wait };
      });
      if (batchSize === largestBatch) parallelRequestHash = sha256(JSON.stringify(requests));
      const repeats = [];
      for (let repeat = 0; repeat < 5; repeat++) repeats.push(await runParallelBatch(parallelPool, requests));
      parallelBatchMetrics.push({
        batchSize,
        serialSamples: repeats.map((row) => row.serialElapsed),
        parallelSamples: repeats.map((row) => row.elapsed),
        serialElapsed: mean(repeats.map((row) => row.serialElapsed)),
        parallelElapsed: mean(repeats.map((row) => row.elapsed)),
        speedup: mean(repeats.map((row) => row.serialElapsed)) / mean(repeats.map((row) => row.elapsed)),
        maxError: Math.max(...repeats.map((row) => row.maxError)),
        workerCount: Math.min(...repeats.map((row) => row.workerCount)),
      });
    }
  } catch (error) {
    await closeParallelPool(parallelPool);
    throw error;
  }
  const parallelTerminateElapsed = await closeParallelPool(parallelPool);
  const [smallBatch, largeBatch] = parallelBatchMetrics;
  const parallelSlopeSerial = (largeBatch.serialElapsed - smallBatch.serialElapsed) / (largeBatch.batchSize - smallBatch.batchSize);
  const parallelSlopeParallel = (largeBatch.parallelElapsed - smallBatch.parallelElapsed) / (largeBatch.batchSize - smallBatch.batchSize);
  const parallelFixedRaw = smallBatch.parallelElapsed - smallBatch.batchSize * parallelSlopeParallel;
  const parallelFixed = Math.max(0, parallelFixedRaw);
  const parallelDenominator = parallelSlopeSerial - 1.2 * parallelSlopeParallel;
  const parallelBreakEven = parallelFixed === 0 ? 0 : parallelDenominator > 0 ? Math.ceil(1.2 * parallelFixed / parallelDenominator) : Infinity;
  const parallelMetrics = {
    coldStartElapsed: parallelPool.coldElapsed,
    terminateElapsed: parallelTerminateElapsed,
    batches: parallelBatchMetrics,
    serialSlope: parallelSlopeSerial,
    parallelSlope: parallelSlopeParallel,
    fixedParallelRaw: parallelFixedRaw,
    fixedParallel: parallelFixed,
    breakEvenBatch: parallelBreakEven,
    finalSpeedup: largeBatch.speedup,
    maxError: Math.max(...parallelBatchMetrics.map((row) => row.maxError)),
    minWorkers: Math.min(...parallelBatchMetrics.map((row) => row.workerCount)),
    requestHash: parallelRequestHash,
  };

  const contentProbe = buildContentProbe(library);
  const { eventsA, eventsB, eventsC } = contentProbe;
  const contentEffect = contentProbe.contentEffect ?? 0;
  const sameContentEffect = contentProbe.sameContentEffect ?? 0;
  const fullContentEffect = contentProbe.fullContentEffect ?? 0;
  const resumeEnv = { machine: hidden.machine, config: { state: "q0", stack: ["S0"] }, world: createWorld(seed + 7000) };
  const resumeEvents = generateEvents(resumeEnv, 12, 1, "WORLD", rng, { dataTicks: 5 });
  const directResume = new UnifiedModel(library, { dynamic: true });
  scoreEvents(directResume, resumeEvents, true);
  const splitResume = new UnifiedModel(library, { dynamic: true });
  scoreEvents(splitResume, resumeEvents.slice(0, 37), true);
  const checkpointText = encodeSnapshot(splitResume.snapshot());
  const checkpointDir = `D:/研究/evidence/unified_gate_checkpoints${ARTIFACT_SUFFIX}`;
  fs.mkdirSync(checkpointDir, { recursive: true });
  const checkpointPath = `${checkpointDir}/seed-${seed}.json`;
  fs.writeFileSync(checkpointPath, checkpointText, { flag: "wx" });
  const checkpointHash = sha256(checkpointText);
  const restored = new UnifiedModel([], { dynamic: true });
  restored.restore(decodeSnapshot(fs.readFileSync(checkpointPath, "utf8")));
  scoreEvents(restored, resumeEvents.slice(37), true);
  const resumeEqual = encodeSnapshot(restored.snapshot()) === encodeSnapshot(directResume.snapshot());
  const directPrediction = directResume.predict("a", 1, { allowAdmission: false }).outcome;
  const restoredPrediction = restored.predict("a", 1, { allowAdmission: false }).outcome;
  const persistencePredictionError = Math.max(...directPrediction.map((value, index) => Math.abs(value - restoredPrediction[index])));

  const memoryModel = model.fork();
  scoreEvents(memoryModel, resumeEvents, true);
  const referenceMemory = buildReferenceRecords([...allTrainEvents, ...newEvents, ...replayEvents, ...resumeEvents]);
  const sealedProbes = referenceMemory.records.slice(-20).map((record) => ({ ordinal: record.ordinal, context: record.context }));
  const literal = literalProbe(memoryModel, sealedProbes);
  const literalHistoryStable = literal.historyHash === referenceMemory.hash;

  const idleEnv = { machine: hidden.machine, config: { state: "q0", stack: ["S0"] }, world: createWorld(seed + 6500) };
  const idleEvents = generateEvents(idleEnv, 1, 2, "WORLD", rng, { dataTicks: WAIT_PROBE_DATA_TICKS, forceDataAction: 1 });
  assert.equal(idleEvents.length, 7);
  const compositeScaffoldMass = model.active.reduce((sum, index, position) =>
    sum + (index >= 1 && index <= SCAFFOLD_VARIANTS ? model.weights[position] : 0), 0);
  let prefixConfig = { state: "q0", stack: ["S0"] };
  const configsByPrefix = new Map([[0, clone(prefixConfig)]]);
  for (let index = 0; index < idleEvents.length; index++) {
    const event = idleEvents[index];
    const result = transition(hidden.machine, prefixConfig, event.symbol, event.action);
    if (result.valid) prefixConfig = result.config;
    configsByPrefix.set(index + 1, clone(prefixConfig));
  }
  const observedPrefixConfigs = WAIT_PREFIX_LENGTHS.map((length) => {
    const config = configsByPrefix.get(length);
    return `${config.state}/${config.stack[config.stack.length - 1]}`;
  });
  const expectedPrefixConfigs = ["q0/S0", "q1/S1", "q1/S1", "q1/S1", "q1/S1", "q0/S0"];
  assert.deepEqual(observedPrefixConfigs, expectedPrefixConfigs, "WAIT prefix configurations changed");
  const idleTrials = [];
  for (const prefixLength of WAIT_PREFIX_LENGTHS) {
    const idleModel = model.fork();
    const prefix = idleEvents.slice(0, prefixLength);
    if (prefix.length > 0) scoreEvents(idleModel, prefix, true);
    else {
      idleModel.currentStreamId = idleEvents[0].streamId;
      idleModel.currentTaskId = 0;
      idleModel.configs = idleModel.configs.map(() => ({ state: "q0", stack: ["S0"] }));
    }
    const before = idleModel.predict("a", 1, { allowAdmission: false });
    const beforeWait = idleModel.predict("a", 0, { allowAdmission: false });
    const fullBefore = idleModel.predictFull("a", 0, { allowAdmission: false });
    const configsBefore = idleModel.configs.map((config) => clone(config));
    const expectedConfigs = fullBefore.rows.map((row, index) => row.result.valid ? row.result.config : configsBefore[index]);
    const expectedWeights = fullBefore.rows.map((row) => row.weight * row.rate * Math.exp(-row.rate * WAIT_PROBE_DELTA));
    const expectedTotal = expectedWeights.reduce((sum, value) => sum + value, 0);
    const normalizedExpected = expectedWeights.map((value) => value / expectedTotal);
    const recordsBefore = idleModel.records.length;
    const admissionsBefore = idleModel.admissionLog.length;
    const idleEvent = {
      streamId: idleEvents[0].streamId,
      taskId: 0,
      eventIndex: prefixLength,
      symbol: "a",
      action: 0,
      outcome: 0,
      wait: WAIT_PROBE_DELTA,
      source: "IDLE",
      goal: 0,
    };
    idleEvent.evidenceId = visibleEvidenceId(idleEvent);
    idleModel.observe(idleEvent, { update: true, allowAdmission: false });
    const after = idleModel.predict("a", 1, { allowAdmission: false });
    const afterWait = idleModel.predict("a", 0, { allowAdmission: false });
    const outcomeEffect = before.outcome.reduce((sum, value, index) => sum + Math.abs(value - after.outcome[index]), 0);
    const waitEffect = waitDensityKl(beforeWait.waitDensity, afterWait.waitDensity, WAIT_PROBE_DELTA);
    const weightError = Math.max(...idleModel.weights.map((weight, index) => Math.abs(weight - normalizedExpected[index])));
    const configError = Math.max(...idleModel.configs.map((config, index) => JSON.stringify(config) === JSON.stringify(expectedConfigs[index]) ? 0 : 1));
    const updateError = Math.max(weightError, configError);
    idleTrials.push({
      prefixLength,
      outcomeEffect,
      waitEffect,
      updateError,
      effect: outcomeEffect + waitEffect,
      admissionDelta: idleModel.admissionLog.length - admissionsBefore,
      recordDelta: idleModel.records.length - recordsBefore,
      before: before.outcome,
      after: after.outcome,
    });
  }
  const idleEffect = Math.max(...idleTrials.map((trial) => trial.effect));
  const idleAdmissionDelta = Math.max(...idleTrials.map((trial) => trial.admissionDelta));
  const idleRecordDelta = Math.max(...idleTrials.map((trial) => trial.recordDelta));
  const idleUpdateError = Math.max(...idleTrials.map((trial) => trial.updateError));
  const reference = buildReferenceRecords([...allTrainEvents, ...newEvents, ...replayEvents]);
  const modelHistoryHash = sha256(JSON.stringify(model.records));
  const manifestMatches = modelHistoryHash === reference.hash
    && JSON.stringify(model.sourceOffsets) === JSON.stringify(reference.sourceOffsets)
    && model.duplicateEvidenceSkipped === reference.duplicateCount
    && model.conflictCount === reference.conflictCount;
  const heldoutIds = new Set([...baselineSelectionEvents, ...validationEvents, ...compositionEvents, ...testEvents, ...oldEvents].map((event) => event.evidenceId));
  const heldoutLeakage = model.records.filter((record) => heldoutIds.has(record.evidenceId)).length;
  const sourceCounts = Object.fromEntries(SOURCES.map((source) => [source, model.sourceOffsets[source].length]));
  const duplicateCount = model.records.length - model.duplicateIndex.size;
  const duplicateMass = [...model.duplicateIndex.values()].reduce((sum, row) => sum + row.count, 0);
  const coveredOrdinals = SOURCES.flatMap((source) => model.sourceOffsets[source]).sort((a, b) => a - b);
  const sourceCoverage = coveredOrdinals.length === model.records.length
    && coveredOrdinals.every((ordinal, index) => ordinal === index);
  const leakageOffsets = model.records.filter((record) => record.ordinal >= model.records.length).length;
  const eventSignature = (event) => JSON.stringify({ symbol: event.symbol, action: event.action, outcome: event.outcome, wait: event.wait, source: event.source, goal: event.goal });
  const trainSignatures = new Set(allTrainEvents.map(eventSignature));
  const testLeakage = testEvents.filter((event) => trainSignatures.has(eventSignature(event))).length;
  const compositionOverlap = taskDataSequences(compositionEvents).filter((sequence) => seenCompositionSequences.has(sequence)).length;
  const posteriorValid = model.weights.length === model.active.length
    && model.configs.length === model.active.length
    && model.weights.every((weight) => Number.isFinite(weight) && weight >= 0)
    && Math.abs(model.weights.reduce((sum, weight) => sum + weight, 0) - 1) <= 1e-10;
  const canonicalValid = new Set(library.map(machineKey)).size === library.length;
  const truthValid = [...testEvents, ...compositionEvents].filter((event) => event.outcome !== null).every((event) =>
    Array.isArray(event.truthDistribution)
    && event.truthDistribution.every((value) => Number.isFinite(value) && value >= 0)
    && Math.abs(event.truthDistribution.reduce((sum, value) => sum + value, 0) - 1) <= 1e-10);
  const checkpointValid = sha256(fs.readFileSync(checkpointPath, "utf8")) === checkpointHash;
  const indexConflicts = model.records.filter((record, index) =>
    record.ordinal !== index
    || !SOURCES.includes(record.source)
    || !model.sourceOffsets[record.source].includes(record.ordinal)
    || !(model.contentIndex.get(record.context) || []).includes(record.ordinal)).length;
  const visibleIdValid = [...allTrainEvents, ...replayEvents, ...wrongTrain, ...actionValidationEvents,
    ...baselineSelectionEvents, ...validationEvents, ...compositionEvents, ...testEvents, ...oldEvents, ...newEvents, ...resumeEvents,
    ...eventsA, ...eventsB, ...eventsC].every((event) => event.evidenceId === visibleEvidenceId(event));
  const premises = [
    { id: "P1_FINITE_WVPT", valid: library.length > 0 && library.length <= MAX_CANDIDATES && hiddenCandidates.length === SCAFFOLD_VARIANTS && hiddenCandidates.every((row) => codeBits(row.machine) === 737) },
    { id: "P2_CANONICAL_BFS", valid: canonicalValid && machineKey(library[0]) === machineKey(seedMachine()) },
    { id: "P3_EXACT_POSTERIOR", valid: posteriorValid },
    { id: "P4_PREFIX_SEPARATION", valid: testLeakage === 0 && compositionOverlap === 0 && allTrainEvents.length > 0 && testEvents.length > 0 },
    { id: "P5_FIXED_OUTPUT_NOISE", valid: OUTPUT_NOISE === 0.1 && OUTPUT_NOISE > 0 && OUTPUT_NOISE < 1 },
    { id: "P6_TRUE_CONDITIONAL_DISTRIBUTION", valid: truthValid },
    { id: "P7_INDEPENDENT_TASKS", valid: taskDeltas.length >= identificationRequired && Number.isFinite(paired.radius) },
    { id: "P8_SELF_CONTAINED_CHECKPOINT", valid: checkpointValid && persistencePredictionError <= 1e-12 },
    { id: "P9_PROBE_IDENTIFIABILITY", valid: contentProbe.valid && visibleIdValid },
  ];
  const controlInvariantValid = testLeakage === 0 && heldoutLeakage === 0 && manifestMatches && indexConflicts === 0 && visibleIdValid;
  const premisesValid = premises.every((premise) => premise.valid) && controlInvariantValid;

  const gates = {
    G1LearningGeneralization: test.nll <= baselineTest.nll - 0.02 && paired.lower < 0,
    G2Composition: composition.accuracy >= 0.85 && composition.kl <= 0.05 && composition.accuracy - wrongComposition.accuracy >= 0.2,
    G3Intervention: actionValidation.count === 32 && actionValidation.accuracy === 1
      && intervention.modelNll <= intervention.observationNll - 0.05
      && intervention.successGain >= 0.285 && intervention.successLower >= 0.2,
    G4ContinualRetention: oldAfter.outcomeNll - oldBefore.outcomeNll <= 0.02,
    G5Memory: literal.recall === 1 && literal.precision === 1 && literalHistoryStable,
    G6ComputeMemory: Math.abs(test.outcomeNll - denseTest.outcomeNll) <= 0.01
      && candidateHotMemory <= candidateActiveMemory
      && 1 - test.readoutOperations / denseTest.readoutOperations >= 0.2,
    G7FullHistoryContinuous: contentProbe.valid && contentEffect > 1e-12 && sameContentEffect === 0
      && compositeScaffoldMass >= 0.99
      && idleTrials.every((trial) => trial.waitEffect > 1e-12 && trial.updateError <= 1e-12 && trial.admissionDelta === 0 && trial.recordDelta === 1)
      && idleTrials.length === WAIT_PREFIX_LENGTHS.length
      && resumeEqual && persistencePredictionError <= 1e-12,
    G8Growth: growthValidationNats < noGrowthValidationNats && !futureRegression,
    G9Evidence: sourceCoverage && model.duplicateEvidenceSkipped === duplicateCount
      && duplicateMass === model.records.length && leakageOffsets === 0 && indexConflicts === 0
      && manifestMatches && heldoutLeakage === 0 && model.conflictCount === 0 && conflictControl.detected && conflictControl.stateUnchanged
      && visibleIdValid,
    G10Parallel: parallelMetrics.batches.length === PARALLEL_BATCH_SIZES.length
      && parallelMetrics.minWorkers === PARALLEL_WORKERS && parallelMetrics.maxError <= 1e-12
      && parallelMetrics.serialSlope > 1.2 * parallelMetrics.parallelSlope
      && largeBatch.batchSize >= parallelBreakEven && parallelMetrics.finalSpeedup >= 1.2,
  };
  const decision = !premisesValid ? "INVALID" : Object.values(gates).every(Boolean) ? "ACCEPT" : "REJECT";
  const compositionSelection = { seenSequences: [...seenCompositionSequences], selectedSequences: taskDataSequences(compositionEvents) };
  const dataManifest = { trainEvents, compositionTrainEvents, actionPretrain, waitPretrain, actionValidationEvents, compositionSelection, baselineSelectionEvents, validationEvents, compositionEvents, testEvents, oldEvents, newEvents, replayEvents, wrongTrain, resumeEvents, idleTrials, interventionTrials: intervention.trials, contentHistories: { eventsA, eventsB, eventsC }, contentProbe: { valid: contentProbe.valid, pair: contentProbe.pair, contentEffect, sameContentEffect, fullContentEffect } };
  const dataPath = `D:/研究/evidence/unified_gate_data_seed-${seed}${ARTIFACT_SUFFIX}.json`;
  fs.writeFileSync(dataPath, JSON.stringify(dataManifest), { flag: "wx" });
  const dataHash = sha256(JSON.stringify(dataManifest));
  const sidecarDir = `D:/研究/evidence/unified_gate_sidecars${ARTIFACT_SUFFIX}/seed-${seed}`;
  fs.mkdirSync(sidecarDir, { recursive: true });
  const sidecars = {
    exact: model.records.filter((record) => record.source !== "REPLAY"),
    replay: model.records.filter((record) => record.source === "REPLAY"),
    sourceIndex: model.sourceOffsets,
    duplicateIndex: [...model.duplicateIndex],
    model: model.snapshot(),
  };
  const sidecarHashes = {};
  for (const [name, value] of Object.entries(sidecars)) {
    const text = name === "model" ? encodeSnapshot(value) : JSON.stringify(value);
    fs.writeFileSync(`${sidecarDir}/${name}.json`, text, { flag: "wx" });
    sidecarHashes[name] = sha256(text);
  }
  const modelHash = sidecarHashes.model;
  const priorHash = sha256(JSON.stringify(model.fullPrior));
  return {
    seed,
    decision,
    premises,
    gates,
    artifacts: { dataHash, dataPath, modelHash, priorHash, checkpointHash, checkpointPath, sidecarDir, sidecarHashes },
    metrics: {
      baselineName,
      empiricalSelection,
      observationSelection,
      validation,
      empiricalValidation,
      observationValidation,
      composition,
      empiricalComposition,
      wrongComposition,
      test,
      denseTest,
      baselineTest,
      taskDeltas,
      identificationRequired,
      paired,
      growthFutureTest,
      noGrowthFutureTest,
      futureRegression,
      oldBefore,
      oldAfter,
      intervention,
      noGrowthValidation,
      growthValidationNats,
      noGrowthValidationNats,
      growthComputeNats,
      noGrowthComputeNats,
      admittedCodeBits,
      mdlCost: model.mdlCost,
      operations: model.operations,
      testOperations: test.operations,
      testReadoutOperations: test.readoutOperations,
      baselineTestOperations: baselineTest.operations,
      baselineTestReadoutOperations: baselineTest.readoutOperations,
      baselineMemoryBytes: baseline.memoryBytes,
      candidateTrainMemory,
      candidateTrainHotMemory,
      candidateHotMemory,
      candidateActiveMemory,
      historyRecords: model.records.length,
      historyBytes: Buffer.byteLength(JSON.stringify(model.records)),
      uniqueEvidenceKeys: model.duplicateIndex.size,
      duplicateCount,
      duplicateEvidenceSkipped: model.duplicateEvidenceSkipped,
      duplicateMass,
      sourceCoverage,
      sourceCounts,
      indexConflicts,
      testLeakage,
      compositionOverlap,
      heldoutLeakage,
      manifestMatches,
      conflictControl,
      modelConflictCount: model.conflictCount,
      referenceHistoryHash: reference.hash,
      modelHistoryHash,
      literal,
      actionValidation,
      contentProbe: { valid: contentProbe.valid, pair: contentProbe.pair },
      contentEffect,
      sameContentEffect,
      fullContentEffect,
      compositeScaffoldMass,
      visibleIdValid,
      idleEffect,
      idleAdmissionDelta,
      idleRecordDelta,
      idleUpdateError,
      idleTrials,
      resumeEqual,
      persistencePredictionError,
      parallel: parallelMetrics,
    },
  };
}

async function main() {
  const preregPath = "D:/研究2/evidence/unified_conditional_gate_preregistration.json";
  const preregText = fs.readFileSync(preregPath, "utf8");
  assert.equal(sha256(preregText), FROZEN_PREREG_SHA256);
  const prereg = JSON.parse(preregText);
  assert.equal(prereg.id, "UNIFIED-CONDITIONAL-GATE-V1");
  assert.equal(prereg.frozenBeforeImplementation, true);
  assert.equal(prereg.revision, PREREG_REVISION);
  assert.equal(prereg.artifactNamespace, ARTIFACT_SUFFIX);
  assert.deepEqual(prereg.statistics.seeds, SEEDS);
  assert.equal(prereg.statistics.computeRepeats, 5);
  assert.equal(prereg.implementationContract.outputNoise, OUTPUT_NOISE);
  assert.equal(prereg.implementationContract.admissionBatch, ADMISSION_BATCH);
  assert.equal(prereg.implementationContract.readoutTopK, READOUT_TOP_K);
  assert.equal(prereg.implementationContract.scaffoldVariants, SCAFFOLD_VARIANTS);
  assert.deepEqual(prereg.implementationContract.parallelBatchSizes, PARALLEL_BATCH_SIZES);
  assert.deepEqual(prereg.statistics.parallelBatchSizes, PARALLEL_BATCH_SIZES);
  assert.equal(prereg.implementationContract.parallelWorkers, PARALLEL_WORKERS);
  assert.equal(prereg.implementationContract.compositeScaffoldCodeBits, 737);
  assert.deepEqual(prereg.implementationContract.waitPrefixConfigs, ["q0/S0", "q1/S1", "q1/S1", "q1/S1", "q1/S1", "q0/S0"]);
  assert.ok(prereg.implementationContract.waitPrefixAssertion.includes("after exactly prefix lengths"));
  assert.ok(prereg.gates.G7FullHistoryContinuous.includes("runtime-admitted active composite candidates"));
  assert.ok(prereg.gates.G10Parallel.includes("O_raw"));
  assert.equal(prereg.implementationContract.waitProbeDelta, WAIT_PROBE_DELTA);
  assert.equal(prereg.implementationContract.waitProbeDataTicks, WAIT_PROBE_DATA_TICKS);
  assert.deepEqual(prereg.implementationContract.waitPrefixLengths, WAIT_PREFIX_LENGTHS);
  assert.equal(stackScaffoldFamily().length, SCAFFOLD_VARIANTS);
  assert.ok(stackScaffoldFamily().every((machine) => codeBits(machine) === 737));
  assert.ok(prereg.implementationContract.payload.startsWith("FIXED_ZERO"));
  assert.ok(prereg.implementationContract.normalDataActions.includes("actions 1..8"));
  assert.ok(prereg.implementationContract.controlledActionLayouts.includes("d=[2,2,2,2]"));
  assert.equal(prereg.implementationContract.computePriceNatsPerRowEvaluation, COMPUTE_PRICE_NATS);
  const authorityPath = `D:/研究/evidence/unified_conditional_gate_authority${ARTIFACT_SUFFIX}.json`;
  if (fs.existsSync(authorityPath)) throw new Error("authority artifact already exists; refusing a second authority run");
  fs.mkdirSync("D:/研究/evidence", { recursive: true });

  const library = enumerateLibrary();
  const initial = new UnifiedModel(library, { dynamic: false });
  const sourceHash = sha256(fs.readFileSync(__filename));
  const binaryHash = sha256(fs.readFileSync(process.execPath));
  const preregHash = sha256(preregText);
  const libraryHash = sha256(JSON.stringify(library));
  const priorHash = sha256(JSON.stringify(initial.fullPrior));
  const libraryPath = `D:/研究/evidence/unified_gate_library${ARTIFACT_SUFFIX}.json`;
  const priorPath = `D:/研究/evidence/unified_gate_prior${ARTIFACT_SUFFIX}.json`;
  fs.writeFileSync(libraryPath, JSON.stringify(library), { flag: "wx" });
  fs.writeFileSync(priorPath, JSON.stringify(initial.fullPrior), { flag: "wx" });
  const hardware = {
    platform: os.platform(),
    arch: os.arch(),
    cpuModel: os.cpus()[0]?.model || null,
    logicalCpus: os.cpus().length,
    totalMemoryBytes: os.totalmem(),
    nodeVersion: process.version,
    nodeExecutable: process.execPath,
  };
  const hardwareHash = sha256(JSON.stringify(hardware));
  const results = [];
  for (const seed of SEEDS) {
    try {
      results.push(await runSeed(seed, library));
    } catch (error) {
      results.push({
        seed,
        decision: "INVALID",
        premises: [{ id: "RUNTIME_CONTROL", valid: false, error: error.message }],
        gates: Object.fromEntries(Object.keys(prereg.gates).map((gate) => [gate, false])),
        artifacts: { dataHash: null, dataPath: null, modelHash: null, priorHash: null, checkpointHash: null, checkpointPath: null, sidecarDir: null, sidecarHashes: null },
        metrics: { error: error.message },
      });
    }
  }
  const allPremisesValid = results.every((row) => row.decision !== "INVALID");
  const decision = !allPremisesValid ? "INVALID" : results.every((row) => row.decision === "ACCEPT") ? "ACCEPT" : "REJECT";
  const receiptCore = {
    protocol: prereg.id,
    preregHash,
    sourceHash,
    binaryHash,
    libraryHash,
    priorHash,
    hardwareHash,
    dataHashes: Object.fromEntries(results.map((row) => [row.seed, row.artifacts.dataHash])),
    dataPaths: Object.fromEntries(results.map((row) => [row.seed, row.artifacts.dataPath])),
    checkpointHashes: Object.fromEntries(results.map((row) => [row.seed, row.artifacts.checkpointHash])),
    checkpointPaths: Object.fromEntries(results.map((row) => [row.seed, row.artifacts.checkpointPath])),
    modelHashes: Object.fromEntries(results.map((row) => [row.seed, row.artifacts.modelHash])),
    sidecarHashes: Object.fromEntries(results.map((row) => [row.seed, row.artifacts.sidecarHashes])),
    metricsHash: sha256(JSON.stringify(results.map((row) => row.metrics))),
    gates: Object.fromEntries(results.map((row) => [row.seed, row.gates])),
    premises: Object.fromEntries(results.map((row) => [row.seed, row.premises])),
    decision,
  };
  const decisionReceiptHash = sha256(JSON.stringify(receiptCore));
  const output = {
    status: decision === "ACCEPT" ? "PASS" : decision === "INVALID" ? "INVALID" : "FAIL",
    protocol: prereg.id,
    preregRevision: prereg.revision,
    artifactNamespace: ARTIFACT_SUFFIX,
    decision,
    candidateCount: library.length,
    stackCandidateCount: library.slice(1, SCAFFOLD_VARIANTS + 1).filter((machine) => Object.keys(machine.calls).length > 0 && Object.keys(machine.returns).length > 0 && stackReady(machine)).length,
    libraryCodeBits: library.map(codeBits),
    artifacts: {
      preregPath,
      preregHash,
      sourcePath: __filename,
      sourceHash,
      runtimeBinaryPath: process.execPath,
      binaryHash,
      libraryPath,
      libraryHash,
      priorPath,
      priorHash,
      hardware,
      hardwareHash,
      dataHashes: receiptCore.dataHashes,
      dataPaths: receiptCore.dataPaths,
      checkpointHashes: receiptCore.checkpointHashes,
      checkpointPaths: receiptCore.checkpointPaths,
      modelHashes: receiptCore.modelHashes,
      sidecarHashes: receiptCore.sidecarHashes,
      metricsHash: receiptCore.metricsHash,
      decisionReceiptHash,
    },
    decisionReceipt: receiptCore,
    results,
    boundary: prereg.boundary,
  };
  fs.writeFileSync(authorityPath, JSON.stringify(output, null, 2), { flag: "wx" });
  console.log(JSON.stringify(output, null, 2));
  assert.equal(output.status, "PASS");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
