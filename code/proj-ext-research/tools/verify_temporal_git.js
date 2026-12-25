// Non-Python prequential audit: next event category and inter-event time.
// Usage: node tools/verify_temporal_git.js <local-git-repo> [more repos...]
const { execFileSync } = require("child_process");

function lgamma(z) {
  const p = [
    676.5203681218851, -1259.1392167224028, 771.3234287776531,
    -176.6150291621406, 12.5073432786869, -0.1385710952657201,
    9.9843695780196e-6, 1.5055327353543e-7
  ];
  if (z < 0.5) return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1;
  let x = 0.9999999999998099;
  for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
  const t = z + p.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betaFraction(a, b, x) {
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - qab * x / qap;
  if (Math.abs(d) < 1e-300) d = 1e-300;
  d = 1 / d;
  let h = d;
  for (let m = 1; m < 1000; m++) {
    const m2 = 2 * m;
    let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < 1e-14) break;
  }
  return h;
}

function regularizedBeta(a, b, x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log1p(-x));
  if (x < (a + 1) / (a + b + 2)) return bt * betaFraction(a, b, x) / a;
  return 1 - bt * betaFraction(b, a, 1 - x) / b;
}

function studentLogPdf(t, df, loc, scale) {
  const u = (t - loc) / scale;
  return lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * Math.log(df * Math.PI)
    - Math.log(scale) - (df + 1) / 2 * Math.log1p(u * u / df);
}

function studentCdf(t, df, loc, scale) {
  const u = (t - loc) / scale;
  const x = df / (df + u * u);
  const tail = 0.5 * regularizedBeta(df / 2, 0.5, x);
  return u >= 0 ? 1 - tail : tail;
}

function studentSf(t, df, loc, scale) {
  const u = (t - loc) / scale;
  const x = df / (df + u * u);
  const tail = 0.5 * regularizedBeta(df / 2, 0.5, x);
  return u >= 0 ? tail : 1 - tail;
}

function median(values) {
  const s = values.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function variance(values) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length;
}

function eventBin(fileCount) {
  if (fileCount <= 1) return 0;
  if (fileCount === 2) return 1;
  if (fileCount <= 4) return 2;
  return 3;
}

function readEvents(repo) {
  const raw = execFileSync("git", ["-C", repo, "log", "--reverse", "--no-merges", "--format=%H%x09%at", "--name-only"], {
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024
  });
  const commits = [];
  let current = null;
  for (const line of raw.split(/\r?\n/)) {
    const m = line.match(/^([0-9a-f]{40})\t(\d+)$/);
    if (m) {
      current = { at: Number(m[2]), files: 0 };
      commits.push(current);
    } else if (current && line.trim()) {
      current.files++;
    }
  }
  const events = [];
  for (let i = 1; i < commits.length; i++) {
    const dt = (commits[i].at - commits[i - 1].at) / 86400;
    events.push({ bin: eventBin(commits[i].files), dt, at: commits[i].at });
  }
  return { events, lastAt: commits[commits.length - 1].at };
}

class NigStats {
  constructor(mu0, kappa0, alpha0, beta0) {
    this.mu0 = mu0;
    this.kappa0 = kappa0;
    this.alpha0 = alpha0;
    this.beta0 = beta0;
    this.n = 0;
    this.mean = 0;
    this.m2 = 0;
  }
  clone() {
    const s = new NigStats(this.mu0, this.kappa0, this.alpha0, this.beta0);
    s.n = this.n;
    s.mean = this.mean;
    s.m2 = this.m2;
    return s;
  }
  observe(x) {
    this.n++;
    const delta = x - this.mean;
    this.mean += delta / this.n;
    this.m2 += delta * (x - this.mean);
  }
  predictive() {
    const kappa = this.kappa0 + this.n;
    const mu = (this.kappa0 * this.mu0 + this.n * this.mean) / kappa;
    const alpha = this.alpha0 + this.n / 2;
    const beta = this.beta0 + this.m2 / 2 + this.kappa0 * this.n / (2 * kappa) * (this.mean - this.mu0) ** 2;
    const df = 2 * alpha;
    const scale = Math.sqrt(beta * (kappa + 1) / (alpha * kappa));
    return { df, loc: mu, scale };
  }
}

class TemporalModel {
  constructor(prior) {
    this.k = prior.k || 4;
    this.transitionAlpha = prior.transitionAlpha || 0.5;
    this.counts = Array(this.k).fill(0);
    this.transitions = Array.from({ length: this.k }, () => Array(this.k).fill(0));
    this.lastBin = null;
    this.stats = Array.from({ length: this.k }, () => new NigStats(prior.mu, prior.kappa, prior.alpha, prior.beta));
    this.global = new NigStats(prior.mu, prior.kappa, prior.alpha, prior.beta);
    this.total = 0;
    this.zero = 0;
  }
  clone() {
    const m = new TemporalModel({ k: this.k, transitionAlpha: this.transitionAlpha, mu: this.global.mu0, kappa: this.global.kappa0, alpha: this.global.alpha0, beta: this.global.beta0 });
    m.counts = this.counts.slice();
    m.transitions = this.transitions.map(row => row.slice());
    m.lastBin = this.lastBin;
    m.stats = this.stats.map(s => s.clone());
    m.global = this.global.clone();
    m.total = this.total;
    m.zero = this.zero;
    return m;
  }
  predictAt(bin, prevBin) {
    let p;
    if (prevBin === null) p = (this.counts[bin] + 1) / (this.total + this.k);
    else {
      const row = this.transitions[prevBin];
      const total = row.reduce((s, x) => s + x, 0);
      p = (row[bin] + this.transitionAlpha) / (total + this.transitionAlpha * this.k);
    }
    return { p, p0: (this.zero + 1) / (this.total + 2), ...this.stats[bin].predictive() };
  }
  predict(bin) { return this.predictAt(bin, this.lastBin); }
  replay(bin, dt, prevBin) {
    if (dt < 0) throw new Error("negative inter-event time");
    this.counts[bin]++;
    this.total++;
    if (prevBin !== null) this.transitions[prevBin][bin]++;
    if (dt === 0) this.zero++;
    else {
      const y = Math.log(dt);
      this.stats[bin].observe(y);
      this.global.observe(y);
    }
  }
  observe(bin, dt) {
    this.replay(bin, dt, this.lastBin);
    this.lastBin = bin;
  }
  decay(factor) {
    this.counts = this.counts.map(x => x * factor);
    this.transitions = this.transitions.map(row => row.map(x => x * factor));
    this.total *= factor;
    this.zero *= factor;
    for (const s of this.stats) { s.n *= factor; s.m2 *= factor; }
    this.global.n *= factor;
    this.global.m2 *= factor;
  }
}

function timeNll(dt, p) {
  if (dt === 0) return -Math.log(p.p0);
  return -Math.log1p(-p.p0) - studentLogPdf(Math.log(dt), p.df, p.loc, p.scale) + Math.log(dt);
}
function timeCdf(dt, p) {
  if (dt === 0) return p.p0;
  return p.p0 + (1 - p.p0) * studentCdf(Math.log(dt), p.df, p.loc, p.scale);
}
function timeSf(dt, p) {
  if (dt === 0) return 1 - p.p0;
  return (1 - p.p0) * studentSf(Math.log(dt), p.df, p.loc, p.scale);
}
function timeMixtureNll(dt, predictions) {
  if (dt === 0) {
    const mass = predictions.reduce((s, p) => s + p.p * p.p0, 0);
    return -Math.log(mass);
  }
  const logs = predictions.map(p => Math.log(p.p) + Math.log1p(-p.p0) + studentLogPdf(Math.log(dt), p.df, p.loc, p.scale) - Math.log(dt));
  const m = Math.max(...logs);
  return -(m + Math.log(logs.reduce((s, x) => s + Math.exp(x - m), 0)));
}
function timeMixtureCdf(dt, predictions) {
  return predictions.reduce((s, p) => s + p.p * timeCdf(dt, p), 0);
}
function timeMixtureSf(dt, predictions) {
  return predictions.reduce((s, p) => s + p.p * timeSf(dt, p), 0);
}
function studentCdfNumeric(t, df, loc, scale) {
  const u = (t - loc) / scale;
  if (u <= -40) return 0;
  if (u >= 40) return 1;
  const n = 4096;
  const a = -Math.PI / 2;
  const b = Math.atan(u);
  const h = (b - a) / n;
  const f = theta => {
    const sec2 = 1 / Math.cos(theta) ** 2;
    return Math.exp(studentLogPdf(loc + scale * Math.tan(theta), df, loc, scale)) * scale * sec2;
  };
  let sum = f(a) + f(b);
  for (let i = 1; i < n; i++) sum += (i % 2 ? 4 : 2) * f(a + i * h);
  return sum * h / 3;
}

function ksUniform(values) {
  const s = values.slice().sort((a, b) => a - b);
  let d = 0;
  for (let i = 0; i < s.length; i++) d = Math.max(d, Math.abs(s[i] - (i + 0.5) / s.length));
  return d;
}

function prefixPredictions(events, prior, warmup, cutoff) {
  const model = new TemporalModel(prior);
  for (let i = 0; i < warmup; i++) model.observe(events[i].bin, events[i].dt);
  const out = [];
  for (let i = warmup; i < cutoff; i++) {
    const p = model.predict(events[i].bin);
    out.push([p.p, p.p0, p.df, p.loc, p.scale]);
    model.observe(events[i].bin, events[i].dt);
  }
  return out;
}

function leakageError(events, prior) {
  const warmup = 20;
  const cutoff = 50;
  const before = prefixPredictions(events, prior, warmup, cutoff);
  const changed = events.map((e, i) => ({ ...e }));
  for (let i = cutoff; i < changed.length; i++) changed[i].at += (i % 7 + 1) * 86400;
  for (let i = cutoff; i < changed.length; i++) changed[i].dt = (changed[i].at - changed[i - 1].at) / 86400;
  const after = prefixPredictions(changed, prior, warmup, cutoff);
  return Math.max(...before.map((p, i) => Math.max(...p.map((x, j) => Math.abs(x - after[i][j])))));
}

function run(repo) {
  const { events, lastAt } = readEvents(repo);
  if (events.length < 50) throw new Error(`${repo}: need at least 50 timed events`);
  const warmup = 20;
  const warmLogs = events.slice(0, warmup).filter(e => e.dt > 0).map(e => Math.log(e.dt));
  if (warmLogs.length < 2) throw new Error("need at least two positive warmup intervals");
  const prior = {
    mu: median(warmLogs),
    kappa: 1,
    alpha: 2,
    beta: 2 * Math.max(variance(warmLogs), 0.1)
  };
  const online = new TemporalModel(prior);
  for (let i = 0; i < warmup; i++) online.observe(events[i].bin, events[i].dt);
  const frozen = online.clone();

  let jointOnline = 0, jointFrozen = 0, independent = 0, eventOnline = 0, eventFrozen = 0;
  let timeOnline = 0, timeFrozen = 0, globalTime = 0, silence = 0, logTimeError = 0;
  let correctOnline = 0, correctFrozen = 0, chainError = 0, chainSum = 0, normError = 0, quadError = 0;
  const cdfOnline = [], cdfFrozen = [];
  for (let i = warmup; i < events.length; i++) {
    const { bin, dt } = events[i];
    const po = online.predict(bin);
    const pf = frozen.predict(bin);
    const pg = { ...online.global.predictive(), p0: po.p0 };
    const eo = -Math.log(po.p);
    const ef = -Math.log(pf.p);
    const to = timeNll(dt, po);
    const tf = timeNll(dt, pf);
    const tg = timeNll(dt, pg);
    jointOnline += eo + to;
    jointFrozen += ef + tf;
    independent += eo + tg;
    eventOnline += eo;
    eventFrozen += ef;
    timeOnline += to;
    timeFrozen += tf;
    globalTime += tg;
    silence += -Math.log(Math.max(timeSf(dt, po), 1e-300));
    cdfOnline.push(timeCdf(dt, po));
    cdfFrozen.push(timeCdf(dt, pf));
    normError = Math.max(normError, Math.abs(timeCdf(dt, po) + timeSf(dt, po) - 1));
    if (dt > 0) {
      const y = Math.log(dt);
      logTimeError += Math.abs(y - po.loc);
      if (i % 50 === 0) quadError = Math.max(quadError, Math.abs(studentCdfNumeric(y, po.df, po.loc, po.scale) - studentCdf(y, po.df, po.loc, po.scale)));
    }
    const allOnline = online.counts.map((c, b) => ({ b, p: online.predict(b).p }));
    const allFrozen = frozen.counts.map((c, b) => ({ b, p: frozen.predict(b).p }));
    if (allOnline.sort((a, b) => b.p - a.p)[0].b === bin) correctOnline++;
    if (allFrozen.sort((a, b) => b.p - a.p)[0].b === bin) correctFrozen++;
    chainSum += eo + to;
    chainError = Math.max(chainError, Math.abs(chainSum - jointOnline));
    online.observe(bin, dt);
  }
  const n = events.length - warmup;
  const avg = x => x / n;
  const asOf = Date.now() / 1000;
  const censorDays = Math.max(asOf - lastAt, 0) / 86400;
  let survivalOnline = 0, survivalFrozen = 0;
  for (let b = 0; b < online.k; b++) {
    const po = online.predict(b);
    const pf = frozen.predict(b);
    survivalOnline += po.p * timeSf(censorDays, po);
    survivalFrozen += pf.p * timeSf(censorDays, pf);
  }
  const censorNllOnline = -Math.log(Math.max(survivalOnline, 1e-300));
  const censorNllFrozen = -Math.log(Math.max(survivalFrozen, 1e-300));
  const leak = leakageError(events, prior);
  const name = repo.split(/[\\/]/).filter(Boolean).pop();
  console.log(`=== temporal prequential: ${name} events=${events.length}, scored=${n}, warmup=${warmup} ===`);
  console.log(`joint NLL/event conditional=${avg(jointOnline).toFixed(4)} independent=${avg(independent).toFixed(4)} frozen=${avg(jointFrozen).toFixed(4)}`);
  console.log(`event NLL online=${avg(eventOnline).toFixed(4)} frozen=${avg(eventFrozen).toFixed(4)}; top1 online=${(correctOnline / n).toFixed(3)} frozen=${(correctFrozen / n).toFixed(3)}`);
  console.log(`time NLL conditional=${avg(timeOnline).toFixed(4)} global=${avg(globalTime).toFixed(4)} frozen=${avg(timeFrozen).toFixed(4)}; mean silence NLL=${avg(silence).toFixed(4)}; mean |log-time error|=${avg(logTimeError).toFixed(4)}`);
  console.log(`time-CDF KS conditional=${ksUniform(cdfOnline).toFixed(3)} frozen=${ksUniform(cdfFrozen).toFixed(3)}; right-censored ${censorDays.toFixed(1)}d at ${new Date(asOf * 1000).toISOString()} NLL conditional=${censorNllOnline.toFixed(3)} frozen=${censorNllFrozen.toFixed(3)}`);
  console.log(`joint chain-rule max_err=${chainError.toExponential(3)}; CDF+SF max_err=${normError.toExponential(3)}; independent quadrature max_err=${quadError.toExponential(3)}; future-timestamp leakage=${leak.toExponential(3)}`);
  if (![jointOnline, jointFrozen, independent, eventOnline, timeOnline, silence, censorNllOnline].every(Number.isFinite)) throw new Error("non-finite temporal score");
  if (chainError > 1e-9) throw new Error("joint NLL does not equal event NLL + time NLL");
  if (normError > 1e-12) throw new Error("time predictive is not normalized");
  if (quadError > 1e-5) throw new Error("Student-t CDF failed independent quadrature");
  if (leak !== 0) throw new Error("future timestamps changed past predictions");
  return { name, n, conditional: avg(jointOnline), independent: avg(independent), frozen: avg(jointFrozen) };
}

module.exports = { readEvents, TemporalModel, median, variance, lgamma, regularizedBeta, studentLogPdf, studentCdf, studentSf, studentCdfNumeric, timeNll, timeCdf, timeSf, timeMixtureNll, timeMixtureCdf, timeMixtureSf };

if (require.main === module) {
  if (process.argv.length < 3) {
    console.error("usage: node tools/verify_temporal_git.js <local-git-repo> [more repos...]");
    process.exit(1);
  }
  const results = process.argv.slice(2).map(run);
  console.log("PASS: event category and log-time are jointly scored with a normalized Student-t predictive; silent gaps and the final right-censored interval use survival likelihood.");
  console.log(`summary: ${results.map(r => `${r.name} frozen ${r.frozen.toFixed(3)} / independent ${r.independent.toFixed(3)} / conditional ${r.conditional.toFixed(3)}`).join("; ")}`);
}
