// Non-Python audit: source-dependent evidence, conflict handling, correction, and dual ledgers.
const GRID = 256;
const theta = Array.from({ length: GRID }, (_, i) => (i + 0.5) / GRID);
const defaultPrior = { a: 2, b: 1 };

function betaPrior(a, b) {
  const mass = theta.map(t => t ** (a - 1) * (1 - t) ** (b - 1));
  const z = mass.reduce((s, x) => s + x, 0);
  return mass.map(x => x / z);
}

function reliabilityUpdate(post, claim, world) {
  const factors = theta.map(t => claim === world ? t : 1 - t);
  const z = post.reduce((s, p, i) => s + p * factors[i], 0);
  return { post: post.map((p, i) => p * factors[i] / z), z };
}

function fingerprint(item) {
  return JSON.stringify([item.id, item.source, item.claim, item.subject, item.content, item.observedAt, item.validFrom, item.validUntil, item.provenance, item.correctionOf]);
}

function prepare(items, asOf = Infinity) {
  const seenIds = new Map(), seenSemantic = new Map();
  const external = [], conflicts = [], quarantined = new Set();
  let duplicates = 0;
  for (const item of items) {
    if (!item || !item.id || !item.source || (item.claim !== 0 && item.claim !== 1) || !item.subject || !item.content) throw new Error("invalid evidence identity or payload");
    if (!Number.isFinite(item.observedAt) || !Number.isFinite(item.validFrom)) throw new Error("invalid evidence time interval");
    if (item.validUntil !== null && (!Number.isFinite(item.validUntil) || item.validUntil <= item.validFrom)) throw new Error("invalid evidence validity end");
    if (item.provenance !== "external" && item.provenance !== "internal") throw new Error("invalid evidence provenance");
    const fp = fingerprint(item);
    if (seenIds.has(item.id)) {
      if (seenIds.get(item.id) !== fp) throw new Error(`evidence ID collision: ${item.id}`);
      duplicates++;
      continue;
    }
    seenIds.set(item.id, fp);
    const semanticKey = JSON.stringify([item.source, item.subject, item.observedAt, item.validFrom, item.validUntil, item.content]);
    if (seenSemantic.has(semanticKey)) {
      if (seenSemantic.get(semanticKey) !== item.claim) throw new Error(`semantic evidence conflict: ${item.id}`);
      duplicates++;
      continue;
    }
    seenSemantic.set(semanticKey, item.claim);
    if (item.provenance === "external" && item.observedAt <= asOf) external.push(item);
  }
  const valid = external.filter(item => item.active && item.validFrom <= asOf && (item.validUntil === null || asOf < item.validUntil));
  const groups = new Map();
  for (const item of valid) {
    const key = JSON.stringify([item.source, item.subject]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  for (const [key, group] of groups) {
    for (let i = 0; i < group.length; i++) for (let j = i + 1; j < group.length; j++) {
      const a = group[i], b = group[j];
      const overlap = Math.max(a.validFrom, b.validFrom) < Math.min(a.validUntil ?? Infinity, b.validUntil ?? Infinity);
      if (overlap && a.claim !== b.claim) {
        quarantined.add(a.id);
        quarantined.add(b.id);
        conflicts.push({ source: a.source, subject: a.subject, ids: [a.id, b.id], reason: "overlapping same-source claims disagree" });
      }
    }
  }
  const factual = valid.filter(item => !quarantined.has(item.id));
  const history = external.slice().sort((a, b) => a.observedAt - b.observedAt || a.id.localeCompare(b.id));
  return { factual, history, conflicts, quarantined, duplicates };
}

function posterior(items, sourcePriors = new Map(), asOf = Infinity) {
  const { factual, history, conflicts, quarantined, duplicates } = prepare(items, asOf);
  const bySource = new Map();
  for (const item of factual) {
    if (!bySource.has(item.source)) bySource.set(item.source, []);
    bySource.get(item.source).push(item.claim);
  }
  const logZ = [0, 0];
  for (let w = 0; w < 2; w++) {
    for (const [source, claims] of bySource) {
      const prior = sourcePriors.get(source) || defaultPrior;
      let post = betaPrior(prior.a, prior.b);
      for (const claim of claims) {
        const updated = reliabilityUpdate(post, claim, w);
        logZ[w] += Math.log(updated.z);
        post = updated.post;
      }
    }
  }
  const historyBySource = new Map();
  for (const item of history) {
    if (!historyBySource.has(item.source)) historyBySource.set(item.source, []);
    historyBySource.get(item.source).push(item.claim);
  }
  const reliability = new Map();
  for (const [source, claims] of historyBySource) {
    const prior = sourcePriors.get(source) || defaultPrior;
    let post = betaPrior(prior.a, prior.b);
    for (const claim of claims) post = reliabilityUpdate(post, claim, 1).post;
    reliability.set(source, post.reduce((s, p, i) => s + p * theta[i], 0));
  }
  const m = Math.max(logZ[0], logZ[1]);
  const e0 = Math.exp(logZ[0] - m), e1 = Math.exp(logZ[1] - m);
  return { p1: e1 / (e0 + e1), reliability, conflicts, quarantined, duplicates, factualCount: factual.length, historyCount: history.length };
}

let nextId = 1;
function add(items, source, claim, active = true, provenance = "external", id = `e${nextId++}`, meta = {}) {
  const observedAt = meta.observedAt ?? nextId * 10;
  items.push({
    id, source, claim, active, provenance,
    subject: meta.subject ?? "W",
    content: meta.content ?? `claim:${claim}`,
    observedAt,
    validFrom: meta.validFrom ?? observedAt,
    validUntil: meta.validUntil ?? null,
    correctionOf: meta.correctionOf ?? null
  });
  return posterior(items);
}

const items = [];
const prior = posterior(items);
const one = add(items, "source-A", 1);
items.push({ ...items[0] });
const duplicate = posterior(items);
const repeatedObservation = add(items, "source-A", 1);
const independent = add(items, "source-B", 1);
const third = add(items, "source-C", 1);
const withFalse = add(items, "source-F", 0);
const falseCount = items.filter(i => i.source === "source-F" && i.active).length;
for (const item of items) if (item.source === "source-F") item.active = false;
const sourcePriors = new Map([["source-F", { a: 2, b: 2 }]]);
const corrected = posterior(items, sourcePriors);
add(items, "source-F", 1);
const correctedWithNew = posterior(items, sourcePriors);

console.log(`prior p(W=1)=${prior.p1.toFixed(6)}`);
console.log(`one source=${one.p1.toFixed(6)}; exact ID duplicate=${duplicate.p1.toFixed(6)}; distinct repeat=${repeatedObservation.p1.toFixed(6)}; independent second=${independent.p1.toFixed(6)}; third=${third.p1.toFixed(6)}`);
console.log(`false source active=${falseCount}: p=${withFalse.p1.toFixed(6)}, reliability under W=1=${withFalse.reliability.get("source-F").toFixed(4)}`);
console.log(`correction retains history=${corrected.historyCount}, inactive=${items.filter(i => !i.active).length}: p=${corrected.p1.toFixed(6)}; retained low-trust source adds claim=1: p=${correctedWithNew.p1.toFixed(6)}, reliability=${correctedWithNew.reliability.get("source-F").toFixed(4)}`);
console.log(`reliability under W=1: A=${corrected.reliability.get("source-A").toFixed(4)} B=${corrected.reliability.get("source-B").toFixed(4)} C=${corrected.reliability.get("source-C").toFixed(4)}`);

if (Math.abs(prior.p1 - 0.5) > 1e-12) throw new Error("prior is not symmetric");
if (duplicate.p1 !== one.p1 || duplicate.duplicates !== 1) throw new Error("exact ID duplicate changed posterior or was not counted");
if (!(repeatedObservation.p1 > one.p1)) throw new Error("distinct same-source observation was incorrectly deduplicated");
if (!(independent.p1 > repeatedObservation.p1 && third.p1 > independent.p1)) throw new Error("independent sources did not accumulate evidence");
if (!(withFalse.p1 < third.p1)) throw new Error("contrary source did not affect posterior");
if (Math.abs(corrected.p1 - third.p1) > 1e-12) throw new Error("correction did not retract old likelihood exactly");
if (items.filter(i => i.source === "source-F" && !i.active).length !== 1) throw new Error("correction deleted history instead of retracting likelihood");
if (Math.abs(correctedWithNew.p1 - corrected.p1) > 1e-12) throw new Error("neutral re-opened source changed factual posterior");
if (Math.abs(correctedWithNew.reliability.get("source-F") - withFalse.reliability.get("source-F")) > 1e-12) throw new Error("correction reset source reliability history");
if (!(withFalse.reliability.get("source-F") < withFalse.reliability.get("source-A"))) throw new Error("false source was not downweighted");

const contradictory = posterior([
  { id: "d1", source: "source-D", claim: 0, active: true, provenance: "external", subject: "W", content: "first", observedAt: 10, validFrom: 10, validUntil: null, correctionOf: null },
  { id: "d2", source: "source-D", claim: 1, active: true, provenance: "external", subject: "W", content: "second", observedAt: 20, validFrom: 20, validUntil: null, correctionOf: null }
]);
console.log(`same-source sequential contradictory observations p(W=1)=${contradictory.p1.toFixed(6)}`);
if (Math.abs(contradictory.p1 - 0.5) > 1e-12) throw new Error("same-source contradiction was miscounted as independent evidence");

const overlap = posterior([
  { id: "o1", source: "source-O", claim: 0, active: true, provenance: "external", subject: "fact", content: "old", observedAt: 10, validFrom: 10, validUntil: null, correctionOf: null },
  { id: "o2", source: "source-O", claim: 1, active: true, provenance: "external", subject: "fact", content: "new", observedAt: 15, validFrom: 15, validUntil: null, correctionOf: "o1" }
]);
console.log(`overlapping same-source conflict: p=${overlap.p1.toFixed(6)}, quarantined=${overlap.quarantined.size}, conflicts=${overlap.conflicts.length}`);
if (overlap.conflicts.length !== 1 || overlap.quarantined.size !== 2 || overlap.factualCount !== 0 || Math.abs(overlap.p1 - 0.5) > 1e-12) throw new Error("overlapping conflict was not fail-closed quarantined");

const future = posterior([{ id: "f1", source: "future", claim: 1, active: true, provenance: "external", subject: "W", content: "future", observedAt: 100, validFrom: 100, validUntil: null, correctionOf: null }], new Map(), 50);
const scheduled = posterior([{ id: "f2", source: "scheduled", claim: 1, active: true, provenance: "external", subject: "W", content: "scheduled", observedAt: 10, validFrom: 100, validUntil: null, correctionOf: null }], new Map(), 50);
if (future.factualCount !== 0 || future.historyCount !== 0 || Math.abs(future.p1 - 0.5) > 1e-12) throw new Error("future evidence leaked into the posterior");
if (scheduled.factualCount !== 0 || scheduled.historyCount !== 1 || Math.abs(scheduled.p1 - 0.5) > 1e-12) throw new Error("not-yet-valid scheduled evidence leaked into the posterior");

const semanticBase = { id: "s1", source: "source-S", claim: 1, active: true, provenance: "external", subject: "fact", content: "same", observedAt: 10, validFrom: 10, validUntil: null, correctionOf: null };
const semanticDuplicate = posterior([semanticBase, { ...semanticBase, id: "s2" }]);
if (semanticDuplicate.duplicates !== 1 || Math.abs(semanticDuplicate.p1 - one.p1) > 1e-12) throw new Error("semantic ingestion duplicate was not removed");
let idCollision = false, semanticConflict = false;
try { posterior([semanticBase, { ...semanticBase, content: "changed" }]); } catch (error) { idCollision = /ID collision/.test(error.message); }
try { posterior([semanticBase, { ...semanticBase, id: "s2", claim: 0 }]); } catch (error) { semanticConflict = /semantic evidence conflict/.test(error.message); }
if (!idCollision || !semanticConflict) throw new Error("ID or semantic content conflict was not rejected");
console.log(`identity checks: ID collision rejected=${idCollision}; semantic claim conflict rejected=${semanticConflict}; future evidence excluded=${future.historyCount === 0}; not-yet-valid scheduled evidence excluded=${scheduled.factualCount === 0}`);

const correctionItems = [];
add(correctionItems, "correction-source", 1, true, "external", "c1", { subject: "fact", content: "initial", observedAt: 10 });
const beforeCorrection = posterior(correctionItems, new Map(), 15);
correctionItems[0].validUntil = 20;
add(correctionItems, "correction-source", 0, true, "external", "c2", { subject: "fact", content: "corrected", observedAt: 20, correctionOf: "c1" });
const afterCorrection = posterior(correctionItems, new Map(), 20);
console.log(`validity correction: before=${beforeCorrection.p1.toFixed(6)}, after=${afterCorrection.p1.toFixed(6)}, history=${afterCorrection.historyCount}, reliability=${afterCorrection.reliability.get("correction-source").toFixed(4)}`);
if (!(beforeCorrection.p1 > 0.6 && afterCorrection.p1 < 0.4) || afterCorrection.historyCount !== 2 || afterCorrection.conflicts.length !== 0) throw new Error("validity interval correction failed");

const ledger = [];
add(ledger, "external-A", 1);
add(ledger, "external-B", 1);
const ledgerBeforeInternal = posterior(ledger);
for (let i = 0; i < 100; i++) add(ledger, "internal-replay", 1, true, "internal");
add(ledger, "internal-replay", 0, true, "internal");
const ledgerAfterInternal = posterior(ledger);
const learningEvents = ledger.filter(i => i.active && i.provenance === "internal").length;
const ledgerWithExternalContrary = add(ledger, "external-C", 0);
for (const item of ledger) if (item.source === "external-C") item.active = false;
const ledgerCorrected = posterior(ledger);
console.log(`dual ledger: external baseline=${ledgerBeforeInternal.p1.toFixed(6)}, after ${learningEvents} internal replays=${ledgerAfterInternal.p1.toFixed(6)}, external contrary=${ledgerWithExternalContrary.p1.toFixed(6)}, corrected=${ledgerCorrected.p1.toFixed(6)}`);
if (ledgerAfterInternal.p1 !== ledgerBeforeInternal.p1) throw new Error("internal replay changed factual posterior");
if (learningEvents !== 101) throw new Error("internal learning ledger did not retain replay events");
if (!(ledgerWithExternalContrary.p1 < ledgerBeforeInternal.p1)) throw new Error("external contrary evidence did not update factual posterior");
if (Math.abs(ledgerCorrected.p1 - ledgerBeforeInternal.p1) > 1e-12) throw new Error("external correction did not restore factual posterior");
console.log("PASS: exact/semantic duplicates are removed; ID/content conflicts are rejected; future and invalid evidence are excluded; overlapping same-source conflicts are quarantined; corrections retract factual likelihood while retaining reliability history; internal replay changes only the learning ledger.");
