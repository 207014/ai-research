// Non-Python verification: real task-return survival from nanoGPT git history.
// Read-only git log; Node.js only. No external deps.

const { execFileSync } = require("child_process");
if (!process.argv[2]) {
  console.error("usage: node tools/verify_real_survival.js <local-git-repo>");
  process.exit(1);
}
const repo = process.argv[2];
const repoName = repo.split(/[\\/]/).filter(Boolean).pop();
const raw = execFileSync("git", ["-C", repo, "log", "--reverse", "--no-merges", "--format=%H%x09%at", "--name-only"], { encoding: "utf8", maxBuffer: 16 * 1024 * 1024 });
const commits = [];
let current = null;
for (const line of raw.split(/\r?\n/)) {
  const m = line.match(/^([0-9a-f]{40})\t(\d+)$/);
  if (m) {
    current = { hash: m[1], at: Number(m[2]), files: [] };
    commits.push(current);
  } else if (current && line.trim()) {
    current.files.push(line.trim());
  }
}
for (const c of commits) c.files = [...new Set(c.files)];
const byFile = new Map();
for (let c = 0; c < commits.length; c++) for (const f of commits[c].files) {
  if (!byFile.has(f)) byFile.set(f, []);
  byFile.get(f).push(c);
}
function km(records) {
  const times = [...new Set(records.map(r => r.t))].sort((a, b) => a - b);
  let s = 1;
  const curve = [];
  for (const t of times) {
    const risk = records.filter(r => r.t >= t).length;
    const events = records.filter(r => r.t === t && r.event).length;
    if (risk > 0) s *= 1 - events / risk;
    curve.push([t, s]);
  }
  return curve;
}
const commitRecords = [], dayRecords = [];
for (const arr of byFile.values()) {
  for (let i = 1; i < arr.length; i++) {
    commitRecords.push({ t: arr[i] - arr[i - 1], event: true });
    dayRecords.push({ t: (commits[arr[i]].at - commits[arr[i - 1]].at) / 86400, event: true });
  }
  commitRecords.push({ t: commits.length - 1 - arr[arr.length - 1], event: false });
  dayRecords.push({ t: (commits[commits.length - 1].at - commits[arr[arr.length - 1]].at) / 86400, event: false });
}
const commitCurve = km(commitRecords), dayCurve = km(dayRecords);
function at(curve, h) {
  let s = 1;
  for (const [t, v] of curve) { if (t > h) break; s = v; }
  return s;
}
console.log(`=== real S_z: ${repoName} commits=${commits.length}, files=${byFile.size}, range=${new Date(commits[0].at * 1000).toISOString().slice(0, 10)}..${new Date(commits[commits.length - 1].at * 1000).toISOString().slice(0, 10)} ===`);
console.log(`observed returns=${commitRecords.filter(r => r.event).length}, right-censored tasks=${byFile.size}`);
console.log(`KM S(commits) 5/10/20/50=${[5, 10, 20, 50].map(h => at(commitCurve, h).toFixed(3)).join("/")}`);
console.log(`KM S(days) 1/7/30/90=${[1, 7, 30, 90].map(h => at(dayCurve, h).toFixed(3)).join("/")}`);

function simulate(policy, cRel, H = 20, B = 8) {
  const cache = new Map();
  let misses = 0, memSum = 0;
  const touch = (f, t) => {
    const rec = cache.get(f);
    if (rec) {
      if (t > rec.last) rec.intervals.push(t - rec.last);
      rec.last = t;
    } else {
      misses++;
      cache.set(f, { last: t, intervals: [] });
    }
  };
  for (let t = 0; t < commits.length; t++) {
    for (const f of commits[t].files) touch(f, t);
    if (policy === "lru") {
      while (cache.size > B) {
        let oldest = null, ot = Infinity;
        for (const [f, r] of cache) if (r.last < ot) { oldest = f; ot = r.last; }
        cache.delete(oldest);
      }
    }
    if ((policy === "survival" || policy === "gamma20" || policy === "gamma50") && t % 5 === 0) {
      for (const [f, rec] of [...cache]) {
        const n = rec.intervals.length;
        let returnProb;
        if (policy === "survival") {
          const survived = rec.intervals.filter(x => x > H).length;
          returnProb = n === 0 ? 0.5 : 1 - (survived + 1) / (n + 2);
        } else {
          const mu0 = policy === "gamma20" ? 20 : 50;
          const exposure = rec.intervals.reduce((a, b) => a + b, 0) + Math.max(t - rec.last, 0);
          const lambda = (2 + n) / (2 * mu0 + exposure);
          returnProb = 1 - Math.exp(-lambda * H);
        }
        if (cRel * returnProb <= H) cache.delete(f);
      }
    }
    memSum += cache.size;
  }
  return { cost: (memSum + cRel * misses) / commits.length, mem: memSum / commits.length, misses };
}
console.log("cost/commit (memory price=1, H=20):");
console.log("cRel\tkeepAll\tlru4\tlru8\tsurvival\tgamma20\tgamma50");
for (const cRel of [1, 5, 20, 100]) {
  const vals = [simulate("keepAll", cRel), simulate("lru", cRel, 20, 4), simulate("lru", cRel, 20, 8), simulate("survival", cRel), simulate("gamma20", cRel), simulate("gamma50", cRel)];
  console.log(`${cRel}\t${vals.map(v => v.cost.toFixed(3)).join("\t")}`);
}
const detail = simulate("survival", 100);
console.log(`survival cRel=100 detail: mem=${detail.mem.toFixed(2)}, misses=${detail.misses}`);
console.log("conclusion: real file-return survival is measurable from public commit history; retention policy must be selected by cRel and prior, not by a universal keepAll/prune rule. This is real software-task evidence, not personal task S_z.");
