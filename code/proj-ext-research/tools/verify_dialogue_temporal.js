// Non-Python prequential audit of real dialogue/tool events; message text is never extracted, stored, or printed.
const fs = require("fs");
const { TemporalModel, median, variance, studentCdfNumeric, timeNll, timeCdf, timeSf, timeMixtureNll, timeMixtureCdf, timeMixtureSf } = require("./verify_temporal_git.js");
const path = process.argv[2];
if (!path) {
  console.error("usage: node tools/verify_dialogue_temporal.js <session.jsonl> [asOf-ISO]");
  process.exit(1);
}
const asOf = process.argv[3] ? Date.parse(process.argv[3]) : fs.statSync(path).mtimeMs;
if (!Number.isFinite(asOf)) throw new Error("invalid asOf timestamp");
const uses = new Map();
const results = new Map();
const humanTimes = [];
for (const line of fs.readFileSync(path, "utf8").split(/\r?\n/).filter(Boolean)) {
  const o = JSON.parse(line);
  const t = Date.parse(o.timestamp || "");
  if (!Number.isFinite(t) || t > asOf) continue;
  if (o.type === "user" && o.humanInput) humanTimes.push(t);
  const content = o.message && Array.isArray(o.message.content) ? o.message.content : [];
  for (const b of content) {
    if (b.type === "tool_use") uses.set(b.id, { id: b.id, name: b.name, start: t });
    if (b.type === "tool_result") {
      const r = o.toolUseResult || {};
      const explicit = typeof r.exitCode === "number" || typeof b.is_error === "boolean" || typeof r.interrupted === "boolean";
      const failed = b.is_error === true || r.interrupted === true || (typeof r.exitCode === "number" && r.exitCode !== 0);
      results.set(b.tool_use_id, { end: t, status: explicit ? (failed ? "failed" : "completed") : "unknown" });
    }
  }
}
const started = [...uses.values()].sort((a, b) => a.start - b.start);
if (started.length < 50) throw new Error("need at least 50 tool starts");
const warmup = 20;
const names = [...new Set(started.slice(0, warmup).map(e => e.name))].sort();
names.push("__UNK__");
const nameToBin = new Map(names.map((n, i) => [n, i]));
const events = [];
for (let i = 1; i < started.length; i++) {
  const e = started[i];
  const result = results.get(e.id);
  events.push({
    bin: nameToBin.has(e.name) ? nameToBin.get(e.name) : nameToBin.get("__UNK__"),
    dt: (e.start - started[i - 1].start) / 1000,
    at: e.start,
    name: e.name,
    status: result ? result.status : "unknown"
  });
}
const logs = events.slice(0, warmup).filter(e => e.dt > 0).map(e => Math.log(e.dt));
if (logs.length < 2) throw new Error("need at least two positive warmup intervals");
const prior = { k: names.length, mu: median(logs), kappa: 1, alpha: 2, beta: 2 * Math.max(variance(logs), 0.1) };
const model = new TemporalModel(prior);
for (let i = 0; i < warmup; i++) model.observe(events[i].bin, events[i].dt);
const frozen = model.clone();

function ks(values) {
  const s = values.slice().sort((a, b) => a - b);
  let d = 0;
  for (let i = 0; i < s.length; i++) d = Math.max(d, Math.abs(s[i] - (i + 0.5) / s.length));
  return d;
}
function prefix(ev) {
  const m = new TemporalModel(prior);
  for (let i = 0; i < warmup; i++) m.observe(ev[i].bin, ev[i].dt);
  const out = [];
  for (let i = warmup; i < 50; i++) {
    const p = m.predict(ev[i].bin);
    out.push([p.p, p.p0, p.df, p.loc, p.scale]);
    m.observe(ev[i].bin, ev[i].dt);
  }
  return out;
}
const changed = events.map(e => ({ ...e }));
for (let i = 50; i < changed.length; i++) changed[i].at += (i % 7 + 1) * 1000;
for (let i = 50; i < changed.length; i++) changed[i].dt = (changed[i].at - changed[i - 1].at) / 1000;
const before = prefix(events), after = prefix(changed);
const leak = Math.max(...before.map((p, i) => Math.max(...p.map((x, j) => Math.abs(x - after[i][j])))));

let joint = 0, frozenJoint = 0, eventNll = 0, timeNllSum = 0, silence = 0, correct = 0;
let preEvent = 0, frozenPreEvent = 0, mixtureNorm = 0, mixtureBound = Infinity;
let chain = 0, chainSum = 0, norm = 0, quad = 0, mixtureQuad = 0;
const cdf = [], mixtureCdf = [];
for (let i = warmup; i < events.length; i++) {
  const e = events[i];
  const p = model.predict(e.bin);
  const pf = frozen.predict(e.bin);
  const predictions = model.counts.map((_, b) => model.predict(b));
  const frozenPredictions = frozen.counts.map((_, b) => frozen.predict(b));
  const en = -Math.log(p.p);
  const tn = timeNll(e.dt, p);
  const tf = timeNll(e.dt, pf);
  const pre = timeMixtureNll(e.dt, predictions);
  const preFrozen = timeMixtureNll(e.dt, frozenPredictions);
  joint += en + tn;
  frozenJoint += -Math.log(pf.p) + tf;
  preEvent += pre;
  frozenPreEvent += preFrozen;
  mixtureBound = Math.min(mixtureBound, en + tn - pre, -Math.log(pf.p) + tf - preFrozen);
  eventNll += en;
  timeNllSum += tn;
  silence += -Math.log(Math.max(timeSf(e.dt, p), 1e-300));
  cdf.push(timeCdf(e.dt, p));
  mixtureCdf.push(timeMixtureCdf(e.dt, predictions));
  norm = Math.max(norm, Math.abs(timeCdf(e.dt, p) + timeSf(e.dt, p) - 1));
  mixtureNorm = Math.max(mixtureNorm, Math.abs(timeMixtureCdf(e.dt, predictions) + timeMixtureSf(e.dt, predictions) - 1));
  if (e.dt > 0 && i % 50 === 0) {
    const y = Math.log(e.dt);
    quad = Math.max(quad, Math.abs(studentCdfNumeric(y, p.df, p.loc, p.scale) - (cdf[cdf.length - 1] - p.p0) / (1 - p.p0)));
    const numericMixture = predictions.reduce((s, fb) => s + fb.p * (fb.p0 + (1 - fb.p0) * studentCdfNumeric(y, fb.df, fb.loc, fb.scale)), 0);
    mixtureQuad = Math.max(mixtureQuad, Math.abs(numericMixture - mixtureCdf[mixtureCdf.length - 1]));
  }
  const top = model.counts.map((_, b) => ({ b, p: model.predict(b).p })).sort((a, b) => b.p - a.p)[0].b;
  if (top === e.bin) correct++;
  chainSum += en + tn;
  chain = Math.max(chain, Math.abs(chainSum - joint));
  model.observe(e.bin, e.dt);
}
const n = events.length - warmup;
const censor = Math.max(asOf - started[started.length - 1].start, 0) / 1000;
let survival = 0;
for (let b = 0; b < names.length; b++) {
  const p = model.predict(b);
  survival += p.p * timeSf(censor, p);
}
const paired = started.filter(e => results.has(e.id)).length;
const knownResults = started.map(e => results.get(e.id)).filter(r => r && r.status !== "unknown");
const failed = knownResults.filter(r => r.status === "failed").length;
console.log(`=== dialogue temporal: starts=${started.length}, paired=${paired}, known outcomes=${knownResults.length}, classes=${names.length}, human inputs=${humanTimes.length}, failed=${failed}, scored=${n} ===`);
console.log(`range=${new Date(started[0].start).toISOString()}..${new Date(started[started.length - 1].start).toISOString()}; asOf=${new Date(asOf).toISOString()}`);
console.log(`joint NLL/event online=${(joint / n).toFixed(4)} frozen=${(frozenJoint / n).toFixed(4)} delta=${((frozenJoint - joint) / n).toFixed(4)}`);
console.log(`marginalized pre-event waiting NLL online=${(preEvent / n).toFixed(4)} frozen=${(frozenPreEvent / n).toFixed(4)} delta=${((frozenPreEvent - preEvent) / n).toFixed(4)}; mixture time KS=${ks(mixtureCdf).toFixed(3)}`);
console.log(`event NLL=${(eventNll / n).toFixed(4)}, conditional time NLL=${(timeNllSum / n).toFixed(4)}, top1=${(correct / n).toFixed(3)}, conditional time KS=${ks(cdf).toFixed(3)}, mean silence NLL=${(silence / n).toFixed(4)}`);
console.log(`right-censored ${censor.toFixed(1)}s NLL=${(-Math.log(Math.max(survival, 1e-300))).toFixed(3)}; chain_err=${chain.toExponential(3)}, CDF+SF_err=${norm.toExponential(3)}, mixture_CDF+SF_err=${mixtureNorm.toExponential(3)}, mixture_min_gap=${mixtureBound.toExponential(3)}, quadrature_err=${quad.toExponential(3)}, mixture_quadrature_err=${mixtureQuad.toExponential(3)}, future_leak=${leak.toExponential(3)}`);
if (![joint, frozenJoint, preEvent, frozenPreEvent, eventNll, timeNllSum, silence].every(Number.isFinite)) throw new Error("non-finite dialogue temporal score");
if (chain > 1e-9 || norm > 1e-12 || mixtureNorm > 1e-12 || quad > 1e-5 || mixtureQuad > 1e-5 || leak !== 0 || mixtureBound < -1e-12) throw new Error("dialogue temporal identity/normalization/causality audit failed");

class SgdOutcomeModel {
  constructor(categories, depth = 3, learningRate = 0.1, l2 = 1e-4, width = null) {
    this.categories = categories; this.depth = depth; this.learningRate = learningRate; this.l2 = l2;
    this.width = width ?? (depth + 1) * categories + depth * 3 + 1;
    this.weights = Array(this.width).fill(0);
  }
  predict(feature) {
    const logit = this.weights.reduce((sum, value, j) => sum + value * feature[j], 0);
    return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, logit))));
  }
  train(feature, target) {
    const error = this.predict(feature) - target;
    for (let j = 0; j < this.width; j++) this.weights[j] -= this.learningRate * (error * feature[j] + this.l2 * this.weights[j]);
  }
  clone() {
    const copy = new SgdOutcomeModel(this.categories, this.depth, this.learningRate, this.l2, this.width);
    copy.weights = this.weights.slice();
    return copy;
  }
}

const byEnd = started.map(e => ({ ...e, ...(results.get(e.id) || { end: Infinity, status: "unknown" }) }))
  .filter(e => e.status !== "unknown")
  .sort((a, b) => a.end - b.end);
const outcome = new Map(names.map(n => [n, { n: 0, failed: 0 }]));
const startIndex = new Map(started.map((e, index) => [e.id, index]));
const knownStatus = Array(started.length).fill(0), pendingFeatures = new Map(), labeledExamples = [];
const pendingMetaFeatures = new Map(), metaLabeledExamples = [];
const jointOutcome = new SgdOutcomeModel(names.length), consolidatedOutcome = jointOutcome.clone();
const metaOutcome = new SgdOutcomeModel(names.length, 0, 0.1, 1e-4, 7), metaConsolidated = metaOutcome.clone();
const ablationModels = {
  externalOnly: new SgdOutcomeModel(names.length, 0, 0.1, 1e-4, 2),
  probabilities: new SgdOutcomeModel(names.length, 0, 0.1, 1e-4, 4),
  disagreementOnly: new SgdOutcomeModel(names.length, 0, 0.1, 1e-4, 4)
};
const pendingAblationFeatures = new Map();
let ended = 0, globalN = 0, globalFailed = 0;
function assimilate(done) {
  const bin = nameToBin.has(done.name) ? nameToBin.get(done.name) : nameToBin.get("__UNK__");
  const rec = outcome.get(names[bin]);
  rec.n++;
  if (done.status === "failed") rec.failed++;
  globalN++;
  if (done.status === "failed") globalFailed++;
  const index = startIndex.get(done.id), target = done.status === "failed" ? 1 : 0;
  if (index !== undefined) knownStatus[index] = target + 1;
  const feature = pendingFeatures.get(done.id);
  if (feature) {
    jointOutcome.train(feature, target); consolidatedOutcome.train(feature, target);
    labeledExamples.push({ feature, target });
  }
  const metaFeature = pendingMetaFeatures.get(done.id);
  if (metaFeature) {
    metaOutcome.train(metaFeature, target); metaConsolidated.train(metaFeature, target);
    metaLabeledExamples.push({ feature: metaFeature, target });
  }
  const ablation = pendingAblationFeatures.get(done.id);
  if (ablation) for (const [name, model] of Object.entries(ablationModels)) model.train(ablation[name], target);
}
function outcomeFeature(index) {
  const depth = 3, feature = Array(jointOutcome.width).fill(0), statusOffset = (depth + 1) * names.length;
  for (let j = 0; j <= depth; j++) {
    const previous = index - j;
    if (previous < 0) continue;
    const bin = nameToBin.has(started[previous].name) ? nameToBin.get(started[previous].name) : nameToBin.get("__UNK__");
    feature[j * names.length + bin] = 1;
    if (j > 0) feature[statusOffset + (j - 1) * 3 + knownStatus[previous]] = 1;
  }
  feature[feature.length - 1] = 1;
  return feature;
}
function probabilityLogit(probability) {
  const bounded = Math.max(1e-6, Math.min(1 - 1e-6, probability));
  return Math.log(bounded / (1 - bounded));
}
function metaFeature(p, pj, pc) {
  const external = probabilityLogit(p), joint = probabilityLogit(pj), consolidated = probabilityLogit(pc);
  return [1, external, joint, consolidated, Math.abs(joint - external), Math.abs(consolidated - external), (pj - p) * (pc - p)];
}
function ablationFeatures(p, pj, pc) {
  const full = metaFeature(p, pj, pc);
  return { externalOnly: [full[0], full[1]], probabilities: full.slice(0, 4), disagreementOnly: [full[0], full[4], full[5], full[6]] };
}
while (ended < byEnd.length && byEnd[ended].end <= started[warmup].start) assimilate(byEnd[ended++]);
const frozenOutcome = new Map(names.map(n => [n, { n: outcome.get(n).n, failed: outcome.get(n).failed }]));
const evaluationCount = started.length - warmup, blockSize = Math.floor(evaluationCount / 4);
const blockOnlineBrier = Array(4).fill(0), blockFrozenBrier = Array(4).fill(0), blockJointBrier = Array(4).fill(0), blockConsolidatedBrier = Array(4).fill(0), blockMetaBrier = Array(4).fill(0), blockMetaConsolidatedBrier = Array(4).fill(0), blockCounts = Array(4).fill(0);
let knownScored = 0, brierTool = 0, brierFrozen = 0, brierGlobal = 0, loglossTool = 0, loglossFrozen = 0, loglossGlobal = 0;
let brierJoint = 0, brierConsolidated = 0, loglossJoint = 0, loglossConsolidated = 0;
let brierMeta = 0, brierMetaConsolidated = 0, loglossMeta = 0, loglossMetaConsolidated = 0;
const ablationBrier = Object.fromEntries(Object.keys(ablationModels).map(name => [name, 0]));
const ablationLogloss = Object.fromEntries(Object.keys(ablationModels).map(name => [name, 0]));
const ablationBlockBrier = Object.fromEntries(Object.keys(ablationModels).map(name => [name, Array(4).fill(0)]));
const outcomeSamples = [];
for (let index = warmup; index < started.length; index++) {
  const e = started[index];
  while (ended < byEnd.length && byEnd[ended].end <= e.start && byEnd[ended].id !== e.id) assimilate(byEnd[ended++]);
  if (index > warmup && (index - warmup) % blockSize === 0) {
    for (const example of labeledExamples) consolidatedOutcome.train(example.feature, example.target);
    for (const example of metaLabeledExamples) metaConsolidated.train(example.feature, example.target);
  }
  const feature = outcomeFeature(index);
  pendingFeatures.set(e.id, feature);
  const result = results.get(e.id);
  if (!result || result.status === "unknown") continue;
  const bin = nameToBin.has(e.name) ? nameToBin.get(e.name) : nameToBin.get("__UNK__");
  const rec = outcome.get(names[bin]), frozen = frozenOutcome.get(names[bin]);
  const p = (rec.failed + 1) / (rec.n + 2), pf = (frozen.failed + 1) / (frozen.n + 2), pg = (globalFailed + 1) / (globalN + 2);
  const pj = jointOutcome.predict(feature), pc = consolidatedOutcome.predict(feature);
  const mf = metaFeature(p, pj, pc);
  pendingMetaFeatures.set(e.id, mf);
  const af = ablationFeatures(p, pj, pc);
  pendingAblationFeatures.set(e.id, af);
  const pm = metaOutcome.predict(mf), pmc = metaConsolidated.predict(mf);
  const ablationPredictions = Object.fromEntries(Object.entries(ablationModels).map(([name, model]) => [name, model.predict(af[name])]));
  const y = result.status === "failed" ? 1 : 0;
  const block = Math.min(3, Math.floor((index - warmup) / blockSize));
  outcomeSamples.push({ block, p, pj, pc, pm, pmc, y });
  brierTool += (p - y) ** 2;
  brierFrozen += (pf - y) ** 2;
  brierGlobal += (pg - y) ** 2;
  brierJoint += (pj - y) ** 2;
  brierConsolidated += (pc - y) ** 2;
  brierMeta += (pm - y) ** 2;
  brierMetaConsolidated += (pmc - y) ** 2;
  for (const [name, probability] of Object.entries(ablationPredictions)) ablationBrier[name] += (probability - y) ** 2;
  loglossTool += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
  loglossFrozen += -(y * Math.log(pf) + (1 - y) * Math.log(1 - pf));
  loglossGlobal += -(y * Math.log(pg) + (1 - y) * Math.log(1 - pg));
  loglossJoint += -(y * Math.log(pj) + (1 - y) * Math.log(1 - pj));
  loglossConsolidated += -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc));
  loglossMeta += -(y * Math.log(pm) + (1 - y) * Math.log(1 - pm));
  loglossMetaConsolidated += -(y * Math.log(pmc) + (1 - y) * Math.log(1 - pmc));
  for (const [name, probability] of Object.entries(ablationPredictions)) ablationLogloss[name] += -(y * Math.log(probability) + (1 - y) * Math.log(1 - probability));
  blockOnlineBrier[block] += (p - y) ** 2;
  blockFrozenBrier[block] += (pf - y) ** 2;
  blockJointBrier[block] += (pj - y) ** 2;
  blockConsolidatedBrier[block] += (pc - y) ** 2;
  blockMetaBrier[block] += (pm - y) ** 2;
  blockMetaConsolidatedBrier[block] += (pmc - y) ** 2;
  for (const [name, probability] of Object.entries(ablationPredictions)) ablationBlockBrier[name][block] += (probability - y) ** 2;
  blockCounts[block]++;
  knownScored++;
}
if (knownScored === 0) throw new Error("no explicit outcome labels");
const blockDeltas = blockOnlineBrier.map((loss, b) => (loss - blockFrozenBrier[b]) / blockCounts[b]);
const blockJointDeltas = blockJointBrier.map((loss, b) => (loss - blockOnlineBrier[b]) / blockCounts[b]);
const blockConsolidatedDeltas = blockConsolidatedBrier.map((loss, b) => (loss - blockJointBrier[b]) / blockCounts[b]);
const blockMetaDeltas = blockMetaBrier.map((loss, b) => (loss - blockOnlineBrier[b]) / blockCounts[b]);
const blockMetaConsolidatedDeltas = blockMetaConsolidatedBrier.map((loss, b) => (loss - blockMetaBrier[b]) / blockCounts[b]);
const improvedBlocks = blockDeltas.filter(x => x < -1e-12).length;
console.log(`causal outcome prediction: scored=${knownScored}/${evaluationCount}; per-tool online/frozen/global Brier=${(brierTool / knownScored).toFixed(5)}/${(brierFrozen / knownScored).toFixed(5)}/${(brierGlobal / knownScored).toFixed(5)}; logloss=${(loglossTool / knownScored).toFixed(5)}/${(loglossFrozen / knownScored).toFixed(5)}/${(loglossGlobal / knownScored).toFixed(5)}`);
console.log(`external-evidence four-block online-minus-frozen Brier=${blockDeltas.map(x => x.toFixed(5)).join("/")}; improved blocks=${improvedBlocks}/4`);
console.log(`joint feedback/context model: Brier=${(brierJoint / knownScored).toFixed(5)} logloss=${(loglossJoint / knownScored).toFixed(5)}; four-block joint-minus-external Brier=${blockJointDeltas.map(x => x.toFixed(5)).join("/")}; improved blocks=${blockJointDeltas.filter(x => x < -1e-12).length}/4`);
console.log(`internal consolidation: Brier=${(brierConsolidated / knownScored).toFixed(5)} logloss=${(loglossConsolidated / knownScored).toFixed(5)}; four-block consolidated-minus-joint Brier=${blockConsolidatedDeltas.map(x => x.toFixed(5)).join("/")}; improved blocks=${blockConsolidatedDeltas.filter(x => x < -1e-12).length}/4; replayed-labeled-examples=${labeledExamples.length}`);
console.log(`disagreement-calibrated meta model: Brier=${(brierMeta / knownScored).toFixed(5)} logloss=${(loglossMeta / knownScored).toFixed(5)}; four-block meta-minus-external Brier=${blockMetaDeltas.map(x => x.toFixed(5)).join("/")}; improved blocks=${blockMetaDeltas.filter(x => x < -1e-12).length}/4`);
console.log(`meta consolidation: Brier=${(brierMetaConsolidated / knownScored).toFixed(5)} logloss=${(loglossMetaConsolidated / knownScored).toFixed(5)}; four-block consolidated-meta-minus-meta Brier=${blockMetaConsolidatedDeltas.map(x => x.toFixed(5)).join("/")}; improved blocks=${blockMetaConsolidatedDeltas.filter(x => x < -1e-12).length}/4; labeled-meta-examples=${metaLabeledExamples.length}`);
for (const name of Object.keys(ablationModels)) {
  const deltas = ablationBlockBrier[name].map((loss, b) => (loss - blockOnlineBrier[b]) / blockCounts[b]);
  console.log(`meta ablation ${name}: Brier=${(ablationBrier[name] / knownScored).toFixed(5)} logloss=${(ablationLogloss[name] / knownScored).toFixed(5)}; four-block minus-external=${deltas.map(x => x.toFixed(5)).join("/")}; improved blocks=${deltas.filter(x => x < -1e-12).length}/4`);
}
const outcomeCandidates = [
  { name: "external", predict: s => s.p },
  { name: "joint", predict: s => s.pj },
  { name: "consolidated", predict: s => s.pc },
  ...[0.25, 0.5, 0.75].flatMap(weight => [
    { name: `external-joint-${weight}`, predict: s => (1 - weight) * s.p + weight * s.pj },
    { name: `external-consolidated-${weight}`, predict: s => (1 - weight) * s.p + weight * s.pc }
  ])
];
const blockSelections = [];
let selectedBrier = 0, selectedLogloss = 0;
for (let block = 0; block < 4; block++) {
  let chosen = outcomeCandidates[0];
  if (block > 0) {
    const past = outcomeSamples.filter(sample => sample.block < block);
    let bestLoss = Infinity;
    for (const candidate of outcomeCandidates) {
      const loss = past.reduce((sum, sample) => sum + (candidate.predict(sample) - sample.y) ** 2, 0) / past.length;
      if (loss < bestLoss - 1e-12) { bestLoss = loss; chosen = candidate; }
    }
  }
  let blockLoss = 0;
  for (const sample of outcomeSamples.filter(sample => sample.block === block)) {
    const probability = chosen.predict(sample);
    blockLoss += (probability - sample.y) ** 2;
    selectedBrier += (probability - sample.y) ** 2;
    selectedLogloss += -(sample.y * Math.log(probability) + (1 - sample.y) * Math.log(1 - probability));
  }
  blockSelections.push({ block, name: chosen.name, brier: blockLoss / blockCounts[block] });
}
const selectionCode = 4 * Math.log(outcomeCandidates.length);
const rawGainTotal = (brierTool - selectedBrier) * knownScored;
console.log(`past-only hypothesis selection: candidates=${outcomeCandidates.length}; per-block=${blockSelections.map(x => `${x.block}:${x.name}/${x.brier.toFixed(5)}`).join(",")}; selected Brier/logloss=${(selectedBrier / knownScored).toFixed(5)}/${(selectedLogloss / knownScored).toFixed(5)}; test-block selected/external=${blockSelections[3].brier.toFixed(5)}/${(blockOnlineBrier[3] / blockCounts[3]).toFixed(5)}; raw total Brier gain=${rawGainTotal.toFixed(4)}, selection-code=${selectionCode.toFixed(4)}, net=${(rawGainTotal - selectionCode).toFixed(4)}`);
if (![selectedBrier, selectedLogloss, rawGainTotal, selectionCode].every(Number.isFinite)) throw new Error("non-finite hypothesis selection score");
if (![brierTool, brierFrozen, brierGlobal, loglossTool, loglossFrozen, loglossGlobal, brierJoint, brierConsolidated, loglossJoint, loglossConsolidated, brierMeta, brierMetaConsolidated, loglossMeta, loglossMetaConsolidated, ...Object.values(ablationBrier), ...Object.values(ablationLogloss)].every(Number.isFinite)) throw new Error("non-finite outcome score");
console.log(brierTool < brierGlobal ? "PASS: per-tool causal outcome prediction beats the global Brier baseline." : "NEGATIVE: per-tool causal outcome prediction does not beat the global Brier baseline.");
console.log(brierTool < brierFrozen && loglossTool < loglossFrozen ? "PASS: assimilating new external tool results improves future outcome prediction over the frozen-evidence model." : "NEGATIVE: external-result assimilation does not improve both Brier and logloss over frozen evidence.");
console.log("PASS: all tool starts enter the temporal stream; unseen future categories map to UNK; unknown outcomes abstain.");
