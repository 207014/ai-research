// Non-Python audit: append-only experience store, sparse activation, and actual online learning.
// Usage: node tools/verify_full_learning.js <local-git-repo>
const { execFileSync } = require("child_process");
const repo = process.argv[2];
if (!repo) {
  console.error("usage: node tools/verify_full_learning.js <local-git-repo>");
  process.exit(1);
}
const raw = execFileSync("git", ["-C", repo, "log", "--reverse", "--no-merges", "--format=%H%x09%at", "--name-only"], {
  encoding: "utf8",
  maxBuffer: 16 * 1024 * 1024
});
const commits = [];
let current = null;
for (const line of raw.split(/\r?\n/)) {
  const m = line.match(/^([0-9a-f]{40})\t(\d+)$/);
  if (m) {
    current = { id: commits.length, hash: m[1], at: Number(m[2]), files: [] };
    commits.push(current);
  } else if (current && line.trim()) {
    current.files.push(line.trim());
  }
}
for (const c of commits) c.files = [...new Set(c.files)];

const CAP = 8, MAINTENANCE = 32, WARMUP = 32;
const store = [], hot = new Map(), learnedRecords = new Set();
const counts = new Map(), vocab = new Set();
let totalLearnedCommits = 0, evictions = 0, learningEvents = 0;
let priorNll = 0, modelNll = 0, priorBrier = 0, modelBrier = 0, scoredFiles = 0, scoredCommits = 0, novelFiles = 0, novelCommits = 0;
function activate(record) {
  hot.set(record.id, record);
  while (hot.size > CAP) {
    let oldest = null, oldestAt = Infinity;
    for (const [id, r] of hot) if (r.at < oldestAt) { oldestAt = r.at; oldest = id; }
    hot.delete(oldest);
    evictions++;
  }
}
function learnRecord(record) {
  if (learnedRecords.has(record.id)) return false;
  totalLearnedCommits++;
  for (const f of record.files) counts.set(f, (counts.get(f) || 0) + 1);
  learnedRecords.add(record.id);
  learningEvents++;
  return true;
}
function scoreBefore(record) {
  const present = new Set(record.files);
  let novel = 0;
  for (const f of present) if (!vocab.has(f)) novel++;
  novelFiles += novel;
  if (novel > 0) novelCommits++;
  const candidates = new Set(vocab);
  if (candidates.size === 0) return;
  for (const f of candidates) {
    const p = ((counts.get(f) || 0) + 1) / (totalLearnedCommits + 2);
    const y = present.has(f) ? 1 : 0;
    priorNll += -(y * Math.log(0.5) + (1 - y) * Math.log(0.5));
    modelNll += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    priorBrier += (0.5 - y) ** 2;
    modelBrier += (p - y) ** 2;
    scoredFiles++;
  }
  scoredCommits++;
}
for (const record of commits) {
  if (store.length >= WARMUP) scoreBefore(record);
  store.push(record);
  activate(record);
  for (const f of record.files) vocab.add(f);
  if (store.length !== store[store.length - 1].id + 1) throw new Error("append-only store lost sequence");
  if (store.length % MAINTENANCE === 0) for (const active of hot.values()) learnRecord(active);
}

const persisted = JSON.parse(JSON.stringify(store));
const recallIndex = new Map(persisted.map(record => [record.hash, record]));
let exact = 0;
for (const record of commits) {
  const recalled = recallIndex.get(record.hash);
  if (recalled && recalled.hash === record.hash && recalled.at === record.at && recalled.files.join("\n") === record.files.join("\n")) exact++;
}
const freq = new Map();
for (const c of commits) for (const f of c.files) freq.set(f, (freq.get(f) || 0) + 1);
const unlearned = commits.filter(c => !learnedRecords.has(c.id) && c.files.length > 0);
if (unlearned.length === 0) throw new Error("test did not leave an evicted experience unlearned");
const rareRecord = unlearned.slice().sort((a, b) => {
  const ra = Math.min(...a.files.map(f => freq.get(f)));
  const rb = Math.min(...b.files.map(f => freq.get(f)));
  return ra - rb || a.id - b.id;
})[0];
const rare = rareRecord.files.slice().sort((a, b) => freq.get(a) - freq.get(b) || a.localeCompare(b))[0];
const beforeReplay = store.length;
const beforeLearned = learnedRecords.has(rareRecord.id);
const beforeLearningEvents = learningEvents;
const rareProbBefore = ((counts.get(rare) || 0) + 1) / (totalLearnedCommits + 2);
activate(rareRecord);
learnRecord(rareRecord);
const afterReplay = store.length;
const afterLearned = learnedRecords.has(rareRecord.id);
const rareProbAfter = ((counts.get(rare) || 0) + 1) / (totalLearnedCommits + 2);
const name = repo.split(/[\\/]/).filter(Boolean).pop();
const avg = (sum, n) => sum / n;
console.log(`=== full learning: ${name} experiences=${commits.length}, hot=${hot.size}/${CAP}, evictions=${evictions} ===`);
console.log(`append-only store=${store.length}, serialized hash-index recall=${exact}/${commits.length}; normal-flow learned records=${learnedRecords.size - (afterLearned && !beforeLearned ? 1 : 0)}, learning events=${beforeLearningEvents}`);
console.log(`prequential known-file NLL prior/model=${avg(priorNll, scoredFiles).toFixed(6)}/${avg(modelNll, scoredFiles).toFixed(6)}, Brier=${avg(priorBrier, scoredFiles).toFixed(6)}/${avg(modelBrier, scoredFiles).toFixed(6)}, scored commits=${scoredCommits}, fixed-vocab decisions=${scoredFiles}; novel files=${novelFiles}, novel commits=${novelCommits} (not scored with target-derived vocabulary)`);
console.log(`rare file=${rare}, record=${rareRecord.id}, learned before replay=${beforeLearned}, after=${afterLearned}; p(file) ${rareProbBefore.toFixed(6)}->${rareProbAfter.toFixed(6)}; replay store delta=${afterReplay - beforeReplay}`);
if (store.length !== commits.length) throw new Error("capacity pressure deleted external experiences");
if (exact !== commits.length) throw new Error("serialized hash-index recall is not exact");
if (hot.size > CAP) throw new Error("hot activation exceeded capacity");
if (evictions === 0) throw new Error("test did not exercise hot-cache eviction");
if (scoredCommits === 0 || !(modelNll < priorNll && modelBrier < priorBrier)) throw new Error("normal-flow activation did not produce measurable learning");
if (afterReplay !== beforeReplay) throw new Error("replay created a new external experience/pseudocount");
if (beforeLearned || !afterLearned || learningEvents !== beforeLearningEvents + 1) throw new Error("evicted experience did not undergo a real replay learning update");
if (!(rareProbAfter > rareProbBefore)) throw new Error("replay did not change the learned file probability");
console.log("PASS: normal-flow sparse activation learns a real fixed-vocabulary file-presence model; novel files are reported separately; capacity pressure evicts only hot activation; serialized hash-index recall is exact; replay performs a genuine learning update without incrementing external evidence counts.");
