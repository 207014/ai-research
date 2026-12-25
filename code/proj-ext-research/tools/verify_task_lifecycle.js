// Non-Python audit of real task lifecycle, return survival and retention cost; no task text is stored or printed.
const fs = require("fs");
const { TemporalModel, median: medianValue, variance: varianceValue, timeNll } = require("./verify_temporal_git.js");
const path = process.argv[2];
if (!path) {
  console.error("usage: node tools/verify_task_lifecycle.js <session.jsonl> [asOf-ISO]");
  process.exit(1);
}
const requestedAsOf = process.argv[3] ? Date.parse(process.argv[3]) : null;
if (requestedAsOf !== null && !Number.isFinite(requestedAsOf)) throw new Error("invalid asOf timestamp");
const uses = new Map();
const results = new Map();
let observationEnd = 0;
for (const line of fs.readFileSync(path, "utf8").split(/\r?\n/).filter(Boolean)) {
  const o = JSON.parse(line);
  const t = Date.parse(o.timestamp || "");
  if (!Number.isFinite(t) || (requestedAsOf !== null && t > requestedAsOf)) continue;
  observationEnd = Math.max(observationEnd, t);
  for (const b of (o.message && Array.isArray(o.message.content) ? o.message.content : [])) {
    if (b.type === "tool_use" && (b.name === "TaskCreate" || b.name === "TaskUpdate")) {
      uses.set(b.id, { name: b.name, input: b.input || {}, start: t });
    }
    if (b.type === "tool_result") results.set(b.tool_use_id, { end: t, content: typeof b.content === "string" ? b.content : "" });
  }
}
const tasks = new Map();
const statusCounts = new Map();
for (const [id, use] of uses) {
  const result = results.get(id);
  if (use.name === "TaskCreate" && result) {
    const m = result.content.match(/^Task #(\d+) created successfully/);
    if (m) tasks.set(m[1], { createdAt: result.end, touches: [result.end], transitions: [{ status: "created", at: result.end }] });
  }
  if (use.name === "TaskUpdate" && use.input.taskId) {
    const id = String(use.input.taskId);
    if (!tasks.has(id)) tasks.set(id, { createdAt: use.start, touches: [use.start], transitions: [{ status: "created", at: use.start }] });
    tasks.get(id).touches.push(use.start);
    if (use.input.status) {
      tasks.get(id).transitions.push({ status: use.input.status, at: use.start });
      statusCounts.set(use.input.status, (statusCounts.get(use.input.status) || 0) + 1);
    }
  }
}
let completed = 0;
const durations = [];
for (const task of tasks.values()) {
  task.transitions.sort((a, b) => a.at - b.at);
  const done = task.transitions.filter(x => x.status === "completed").at(-1);
  if (done) {
    completed++;
    durations.push((done.at - task.createdAt) / 3600000);
  }
}
durations.sort((a, b) => a - b);
const median = durations.length ? (durations.length % 2 ? durations[durations.length >> 1] : (durations[(durations.length >> 1) - 1] + durations[durations.length >> 1]) / 2) : null;
const statuses = ["created", "pending", "in_progress", "completed", "deleted"], statusToBin = new Map(statuses.map((status, i) => [status, i]));
const lifecycle = [];
for (const [taskId, task] of tasks) for (const transition of task.transitions) lifecycle.push({ taskId, status: transition.status, at: transition.at });
lifecycle.sort((a, b) => a.at - b.at || Number(a.taskId) - Number(b.taskId));
for (let i = 0; i < lifecycle.length; i++) {
  lifecycle[i].dt = i === 0 ? 0 : (lifecycle[i].at - lifecycle[i - 1].at) / 1000;
  lifecycle[i].bin = statusToBin.get(lifecycle[i].status) ?? statusToBin.get("deleted");
  if (lifecycle[i].dt < 0) throw new Error("task lifecycle timestamps moved backwards");
}
const lifecycleWarmup = 12;
if (lifecycle.length < lifecycleWarmup + 10) throw new Error("need at least 16 task status transitions for prequential evaluation");
const lifecycleLogs = lifecycle.slice(0, lifecycleWarmup).filter(e => e.dt > 0).map(e => Math.log(e.dt));
if (lifecycleLogs.length < 2) throw new Error(`need at least two positive warmup task intervals: positive=${lifecycleLogs.length}, dt=${lifecycle.slice(0, lifecycleWarmup).map(e => e.dt).join(",")}`);
const lifecyclePrior = { k: statuses.length, mu: medianValue(lifecycleLogs), kappa: 1, alpha: 2, beta: 2 * Math.max(varianceValue(lifecycleLogs), 0.1) };
const lifecycleModel = new TemporalModel(lifecyclePrior);
for (let i = 0; i < lifecycleWarmup; i++) lifecycleModel.observe(lifecycle[i].bin, lifecycle[i].dt);
const frozenLifecycle = lifecycleModel.clone();
let lifecycleJoint = 0, frozenLifecycleJoint = 0, lifecycleCategory = 0, frozenLifecycleCategory = 0, lifecycleCorrect = 0, completionCount = 0, completionBrier = 0, completionFrozenBrier = 0, completionLogloss = 0, completionGlobalBrier = 0;
const warmupCompleted = lifecycle.slice(0, lifecycleWarmup).filter(e => e.status === "completed").length, globalCompletion = (warmupCompleted + 1) / (lifecycleWarmup + 2);
for (let i = lifecycleWarmup; i < lifecycle.length; i++) {
  const e = lifecycle[i], p = lifecycleModel.predictAt(e.bin, lifecycleModel.lastBin), pf = frozenLifecycle.predictAt(e.bin, frozenLifecycle.lastBin);
  lifecycleCategory -= Math.log(p.p); frozenLifecycleCategory -= Math.log(pf.p);
  lifecycleJoint += -Math.log(p.p) + timeNll(e.dt, p);
  frozenLifecycleJoint += -Math.log(pf.p) + timeNll(e.dt, pf);
  let top = 0;
  for (let b = 1; b < statuses.length; b++) if (lifecycleModel.predictAt(b, lifecycleModel.lastBin).p > lifecycleModel.predictAt(top, lifecycleModel.lastBin).p) top = b;
  lifecycleCorrect += top === e.bin;
  if (e.status === "completed") {
    completionCount++;
    completionBrier += (p.p - 1) ** 2;
    completionFrozenBrier += (pf.p - 1) ** 2;
    completionLogloss -= Math.log(p.p);
    completionGlobalBrier += (globalCompletion - 1) ** 2;
  }
  lifecycleModel.observe(e.bin, e.dt); frozenLifecycle.observe(e.bin, e.dt);
}
const lifecycleScored = lifecycle.length - lifecycleWarmup;

function kmCurve(records) {
  const times = [...new Set(records.map(r => r.t))].sort((a, b) => a - b);
  let survival = 1;
  const curve = [];
  for (const t of times) {
    const risk = records.filter(r => r.t >= t).length;
    const events = records.filter(r => r.t === t && r.event).length;
    if (risk > 0) survival *= 1 - events / risk;
    curve.push([t, survival]);
  }
  return curve;
}
function survivalAt(curve, h) {
  let survival = 1;
  for (const [t, value] of curve) {
    if (t > h) break;
    survival = value;
  }
  return survival;
}
const kmFixture = kmCurve([{ t: 1, event: true }, { t: 2, event: true }, { t: 2, event: false }, { t: 3, event: false }]);
if (Math.abs(survivalAt(kmFixture, 1) - 0.75) > 1e-12 || Math.abs(survivalAt(kmFixture, 2) - 0.5) > 1e-12 || Math.abs(survivalAt(kmFixture, 3) - 0.5) > 1e-12) throw new Error("Kaplan-Meier tied event/censor fixture failed");

const HOUR = 3600000;
const snapshotAt = requestedAsOf ?? observationEnd;
const taskTouchEvents = [];
const returnRecords = [];
let openTasks = 0;
for (const [taskId, task] of tasks) {
  const touches = [...new Set(task.touches)].sort((a, b) => a - b);
  if (!touches.length || touches.some(t => !Number.isFinite(t) || t < task.createdAt || t > snapshotAt)) throw new Error("invalid task touch timestamp");
  for (const at of touches) taskTouchEvents.push({ taskId, at });
  for (let i = 1; i < touches.length; i++) returnRecords.push({ t: (touches[i] - touches[i - 1]) / HOUR, event: true });
  const terminal = task.transitions.some(x => x.status === "completed" || x.status === "deleted");
  if (!terminal) {
    openTasks++;
    returnRecords.push({ t: (snapshotAt - touches[touches.length - 1]) / HOUR, event: false });
  }
}
taskTouchEvents.sort((a, b) => a.at - b.at || Number(a.taskId) - Number(b.taskId));
if (!taskTouchEvents.length || snapshotAt < taskTouchEvents[0].at || returnRecords.some(r => !Number.isFinite(r.t) || r.t < 0)) throw new Error("invalid task-return survival records");
const returnCurve = kmCurve(returnRecords);
const observedGaps = returnRecords.filter(r => r.event).map(r => r.t).sort((a, b) => a - b);
const kmMedian = returnCurve.find(([, s]) => s <= 0.5)?.[0] ?? null;
if (returnCurve.some(([, s], i) => s < 0 || s > 1 || (i > 0 && s > returnCurve[i - 1][1] + 1e-12))) throw new Error("invalid Kaplan-Meier survival curve");

function simulateRetention(policy, cRel, horizon) {
  const cache = new Map();
  let misses = 0, memoryTaskHours = 0, previousAt = taskTouchEvents[0].at;
  const evict = id => cache.delete(id);
  for (let index = 0; index < taskTouchEvents.length; index++) {
    const event = taskTouchEvents[index];
    memoryTaskHours += cache.size * (event.at - previousAt) / HOUR;
    previousAt = event.at;
    const record = cache.get(event.taskId);
    if (record) {
      if (event.at > record.last) record.intervals.push((event.at - record.last) / HOUR);
      record.last = event.at;
    } else {
      misses++;
      cache.set(event.taskId, { last: event.at, intervals: [] });
    }
    if (policy.kind === "lru") {
      while (cache.size > policy.capacity) {
        let oldest = null, oldestAt = Infinity;
        for (const [id, rec] of cache) if (rec.last < oldestAt) { oldest = id; oldestAt = rec.last; }
        evict(oldest);
      }
    } else if (policy.kind !== "keepAll" && index % 5 === 0) {
      for (const [id, rec] of [...cache]) {
        const age = (event.at - rec.last) / HOUR;
        const exposure = rec.intervals.reduce((sum, value) => sum + value, 0) + age;
        let returnProbability;
        if (policy.kind === "survival") {
          const survived = rec.intervals.filter(value => value > horizon).length;
          returnProbability = 1 - (survived + 1) / (rec.intervals.length + 2);
        } else {
          const rate = (2 + rec.intervals.length) / (2 * policy.mean + exposure);
          returnProbability = 1 - Math.exp(-rate * horizon);
        }
        if (cRel * returnProbability <= horizon) evict(id);
      }
    }
  }
  memoryTaskHours += cache.size * (snapshotAt - previousAt) / HOUR;
  const spanHours = (snapshotAt - taskTouchEvents[0].at) / HOUR;
  const result = { cost: (memoryTaskHours + cRel * misses) / spanHours, memory: memoryTaskHours / spanHours, misses };
  if (![result.cost, result.memory].every(value => Number.isFinite(value) && value >= 0)) throw new Error("non-finite retention cost");
  return result;
}
const retentionPolicies = [
  { name: "keepAll", kind: "keepAll" }, { name: "lru4", kind: "lru", capacity: 4 }, { name: "lru8", kind: "lru", capacity: 8 },
  { name: "survival", kind: "survival" }, { name: "gamma1", kind: "gamma", mean: 1 }, { name: "gamma24", kind: "gamma", mean: 24 }
];
const keepAllCheck = simulateRetention(retentionPolicies[0], 1, 1);
if (keepAllCheck.misses !== tasks.size) throw new Error("keep-all retention missed a first task touch");
const retentionWinners = [];
for (const horizon of [0.25, 1, 4, 24]) for (const cRel of [1, 5, 20, 100]) {
  const results = retentionPolicies.map(policy => ({ name: policy.name, ...simulateRetention(policy, cRel, horizon) }));
  results.sort((a, b) => a.cost - b.cost || a.name.localeCompare(b.name));
  retentionWinners.push({ horizon, cRel, winner: results[0] });
}

console.log(`prequential task lifecycle: scored=${lifecycleScored}, category-NLL online/frozen=${(lifecycleCategory / lifecycleScored).toFixed(4)}/${(frozenLifecycleCategory / lifecycleScored).toFixed(4)}, joint-NLL online/frozen=${(lifecycleJoint / lifecycleScored).toFixed(4)}/${(frozenLifecycleJoint / lifecycleScored).toFixed(4)}, top1=${(lifecycleCorrect / lifecycleScored).toFixed(3)}, completion-events=${completionCount}, completion Brier/logloss=${completionCount ? (completionBrier / completionCount).toFixed(4) : "n/a"}/${completionCount ? (completionLogloss / completionCount).toFixed(4) : "n/a"}, frozen-completion-Brier=${completionCount ? (completionFrozenBrier / completionCount).toFixed(4) : "n/a"}, global-completion-Brier=${completionCount ? (completionGlobalBrier / completionCount).toFixed(4) : "n/a"}`);
if (![lifecycleJoint, frozenLifecycleJoint, lifecycleCategory, frozenLifecycleCategory, completionBrier, completionFrozenBrier, completionLogloss, completionGlobalBrier].every(Number.isFinite)) throw new Error("non-finite task lifecycle prediction");
console.log(`=== real task lifecycle: tasks=${tasks.size}, completed=${completed}, open=${tasks.size - completed}, status transitions=${[...statusCounts.values()].reduce((a, b) => a + b, 0)} ===`);
console.log(`status counts=${JSON.stringify(Object.fromEntries(statusCounts))}`);
console.log(`completion duration hours: median=${median === null ? "n/a" : median.toFixed(3)}, min=${durations.length ? durations[0].toFixed(3) : "n/a"}, max=${durations.length ? durations.at(-1).toFixed(3) : "n/a"}`);
console.log(`=== personal task-touch return proxy: snapshot=${new Date(snapshotAt).toISOString()}, tasks=${tasks.size}, touches=${taskTouchEvents.length}, observed-returns=${observedGaps.length}, right-censored-open=${openTasks} ===`);
console.log(`observed return-gap hours: median=${observedGaps.length ? medianValue(observedGaps).toFixed(4) : "n/a"}, min=${observedGaps.length ? observedGaps[0].toFixed(4) : "n/a"}, max=${observedGaps.length ? observedGaps.at(-1).toFixed(4) : "n/a"}; KM median=${kmMedian === null ? "not reached" : kmMedian.toFixed(4)}`);
console.log(`KM S(hours) .01/.05/.1/.25/.5/1/4/24/72=${[0.01, 0.05, 0.1, 0.25, 0.5, 1, 4, 24, 72].map(h => survivalAt(returnCurve, h).toFixed(3)).join("/")}`);
console.log("retention cost/hour (memory price=1 task-hour, H=1h):");
console.log("cRel\tkeepAll\tlru4\tlru8\tsurvival\tgamma1\tgamma24");
for (const cRel of [1, 5, 20, 100]) console.log(`${cRel}\t${retentionPolicies.map(policy => simulateRetention(policy, cRel, 1).cost.toFixed(4)).join("\t")}`);
for (const row of retentionWinners) console.log(`winner H=${row.horizon}h cRel=${row.cRel}: ${row.winner.name} cost=${row.winner.cost.toFixed(4)} misses=${row.winner.misses}`);
if (completed > tasks.size || durations.some(x => !Number.isFinite(x) || x < 0)) throw new Error("invalid task lifecycle");
console.log("PASS: task creation, status transitions, completion durations, prequential status/completion-event prediction, tied/censored Kaplan-Meier survival and time-integrated retention cost use real tool metadata only; no task text, no small-sample ranking. Task touches are a personal tool-observed proxy, not a universal human task-return law.");
