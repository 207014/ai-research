// Non-Python verification: retention policy under periodic vs one-shot tasks.
// Node.js only. No external deps.

function run(policy, B = 6, T = 6000, cMem = 1, cRel = 200, H = 250) {
  const mu0 = policy === "gamma50" ? 50 : policy === "gamma200" ? 200 : policy.startsWith("cure") ? 200 : null;
  const isCure = policy.startsWith("cure");
  const periods = [80, 100, 120, 140, 160, 180, 200, 220];
  const oneShotStarts = [3000, 3300, 3600, 3900, 4200, 4500];
  const activeAt = (t) => {
    for (let j = 0; j < oneShotStarts.length; j++) if (t >= oneShotStarts[j] && t < oneShotStarts[j] + 100) return "o" + j;
    for (let i = 0; i < periods.length; i++) if (t % periods[i] === 0) return "p" + i;
    return null;
  };
  const K = new Map(); // id -> {last, intervals, lastActive}
  let cost = 0, misses = 0, memSum = 0;
  function touch(id, t) {
    const rec = K.get(id);
    if (rec) {
      if (rec.lastActive >= 0 && t - rec.lastActive > 1) rec.intervals.push(t - rec.lastActive);
      rec.lastActive = t;
      rec.last = t;
      return;
    }
    misses++;
    cost += cRel;
    K.set(id, { last: t, intervals: [], lastActive: t });
  }
  function lruEvict() {
    if (K.size <= B) return;
    let lru = null, lruT = Infinity;
    for (const [id, rec] of K) if (rec.last < lruT) { lruT = rec.last; lru = id; }
    if (lru !== null) K.delete(lru);
  }
  function survivalReturnProb(intervals) {
    const n = intervals.length;
    if (n === 0) return 0.5; // symmetric prior for a return within H
    const survived = intervals.filter(x => x > H).length;
    return 1 - (survived + 1) / (n + 2);
  }
  for (let t = 0; t < T; t++) {
    const id = activeAt(t);
    if (id !== null) {
      touch(id, t);
      if (policy === "lru") lruEvict();
    }
    if ((policy === "survival" || policy === "gamma50" || policy === "gamma200" || isCure) && t % 10 === 0) {
      for (const [kid, rec] of [...K]) {
        if (policy === "survival") {
          if (kid[0] !== "o") continue; // prune one-shot only after long inactivity
          if (rec.intervals.length === 0 && t - rec.lastActive > 2 * H) K.delete(kid);
          else if (rec.intervals.length > 0) {
            const returnProb = survivalReturnProb(rec.intervals);
            if (cRel * returnProb <= cMem * H) K.delete(kid);
          }
        } else if (policy === "gamma50" || policy === "gamma200") {
          const n = rec.intervals.length;
          let sum = 0; for (const x of rec.intervals) sum += x;
          const exposure = sum + Math.max(t - rec.lastActive, 0);
          const lambda = (2 + n) / (2 * mu0 + exposure);
          const mu = 1 / lambda;
          const returnProb = 1 - Math.exp(-H / mu);
          if (cRel * returnProb <= cMem * H) K.delete(kid);
        } else {
          // mixture cure: return component ~ Exp(lambda), cure probability pi0 ~ Beta(1,1)
          const n = rec.intervals.length;
          let sum = 0; for (const x of rec.intervals) sum += x;
          const censor = Math.max(t - rec.lastActive, 0);
          const lambda = (2 + n) / (2 * mu0 + sum);
          const priorA = policy === "cure9" ? 9 : policy === "cure19" ? 19 : 1;
          let maxLog = -Infinity;
          const logL = new Array(200);
          for (let i = 0; i < 200; i++) {
            const p = 0.0025 + i * 0.005; // 0.0025 .. 0.9975
            let ll = n * Math.log(1 - p) + n * Math.log(lambda) - lambda * sum;
            ll += (priorA - 1) * Math.log(p);
            ll += Math.log(Math.max(p + (1 - p) * Math.exp(-lambda * censor), 1e-300));
            logL[i] = ll;
            if (ll > maxLog) maxLog = ll;
          }
          let Z = 0, meanPi = 0;
          for (let i = 0; i < 200; i++) { const w = Math.exp(logL[i] - maxLog); Z += w; meanPi += w * (0.0025 + i * 0.005); }
          const pi0 = meanPi / Z;
          const returnProb = (1 - pi0) * (1 - Math.exp(-lambda * H));
          if (cRel * returnProb <= cMem * H) K.delete(kid);
        }
      }
    }
    cost += cMem * K.size;
    memSum += K.size;
  }
  return { cost: cost / T, mem: memSum / T, misses, finalK: K.size };
}

console.log("=== Retention policy: periodic + one-shot tasks (T=6000) ===");
console.log("cRel\tkeepAll\tlru6\tlru4\tsurvival\tgamma50\tgamma200\tcure200\tcure9\tcure19");
for (const cRel of [50, 200, 1000, 5000]) {
  const vals = [];
  for (const [name, B] of [["keepAll", 0], ["lru6", 6], ["lru4", 4], ["survival", 0], ["gamma50", 0], ["gamma200", 0], ["cure200", 0], ["cure9", 0], ["cure19", 0]]) {
    const r = run(name === "keepAll" ? "keepAll" : name === "survival" ? "survival" : name.startsWith("lru") ? "lru" : name, B, 6000, 1, cRel, 250);
    vals.push(r.cost);
  }
  console.log(`${cRel}\t${vals.map(v => v.toFixed(2)).join("\t")}`);
}
const detail = run("survival", 0, 6000, 1, 5000, 250);
const gamma50 = run("gamma50", 0, 6000, 1, 5000, 250);
const gamma200 = run("gamma200", 0, 6000, 1, 5000, 250);
const cure200 = run("cure200", 0, 6000, 1, 5000, 250);
const cure9 = run("cure9", 0, 6000, 1, 5000, 250);
const cure19 = run("cure19", 0, 6000, 1, 5000, 250);
console.log(`cRel=5000: survival mem=${detail.mem.toFixed(2)} misses=${detail.misses} K=${detail.finalK}; cure200 mem=${cure200.mem.toFixed(2)} K=${cure200.finalK}; cure9 mem=${cure9.mem.toFixed(2)} K=${cure9.finalK}; cure19 mem=${cure19.mem.toFixed(2)} K=${cure19.finalK}`);
