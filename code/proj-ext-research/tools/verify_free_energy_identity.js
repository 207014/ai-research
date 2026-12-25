// Non-Python verification of the unified free-energy / description-length identity.
// Finite Bernoulli model class. Node.js only. No external deps.

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function normalize(a) {
  let s = 0; for (const x of a) s += x;
  return a.map(x => x / s);
}
function logsumexp(a) {
  const m = Math.max(...a);
  return m + Math.log(a.reduce((s, x) => s + Math.exp(x - m), 0));
}
function kl(q, p) {
  let s = 0;
  for (let i = 0; i < q.length; i++) if (q[i] > 0) s += q[i] * Math.log(q[i] / p[i]);
  return s;
}
function mix(q, ps, y) {
  let s = 0; for (let i = 0; i < q.length; i++) s += q[i] * (y ? ps[i] : 1 - ps[i]);
  return s;
}
function expectedNLL(q, ps, y) {
  let s = 0;
  for (let i = 0; i < q.length; i++) s += q[i] * -Math.log(y ? ps[i] : 1 - ps[i]);
  return s;
}
function posterior(prior, ps, y, tau = 1, beta = 0, costs = [0, 0, 0, 0]) {
  return normalize(prior.map((w, i) => w * Math.pow(y ? ps[i] : 1 - ps[i], 1 / tau) * Math.exp(-beta * costs[i] / tau)));
}

const ps = [0.05, 0.3, 0.7, 0.95];
const costs = [0.0, 0.2, 0.6, 1.0];
const prior = [0.25, 0.25, 0.25, 0.25];
const T = 2000;
const rng = mulberry32(20261126);
const ys = [];
for (let t = 0; t < T; t++) {
  const p = t < 500 ? 0.1 : t < 1200 ? 0.5 : 0.9;
  ys.push(rng() < p ? 1 : 0);
}

let q = prior.slice(), cumulativeF = 0, cumulativeCode = 0, maxIdentityError = 0;
for (const y of ys) {
  const Z = mix(q, ps, y);
  const next = posterior(q, ps, y);
  const F = expectedNLL(next, ps, y) + kl(next, q);
  const code = -Math.log(Z);
  maxIdentityError = Math.max(maxIdentityError, Math.abs(F - code));
  cumulativeF += F;
  cumulativeCode += code;
  q = next;
}

let batch = prior.slice();
for (const y of ys) batch = posterior(batch, ps, y);
const lastY = ys[ys.length - 1];
const yPos = ys.reduce((a, y) => a + (y ? 1 : 0), 0);
const logEvidence = logsumexp(prior.map((w, i) => Math.log(w) + yPos * Math.log(ps[i]) + (T - yPos) * Math.log(1 - ps[i])));
const expectedJointNLL = -batch.reduce((s, w, i) => s + w * (yPos * Math.log(ps[i]) + (T - yPos) * Math.log(1 - ps[i])), 0);
const batchIdentity = expectedJointNLL + kl(batch, prior) + logEvidence;

const qPrev = [0.4, 0.3, 0.2, 0.1];
const y = 1;
for (const tau of [0.5, 1, 2]) {
  const beta = 0.3;
  const closed = posterior(qPrev, ps, y, tau, beta, costs);
  const objective = w => expectedNLL(w, ps, y) + tau * kl(w, qPrev) + beta * w.reduce((s, wi, i) => s + wi * costs[i], 0);
  let best = Infinity;
  for (let a = 0; a <= 20; a++) for (let b = 0; b <= 20 - a; b++) for (let c = 0; c <= 20 - a - b; c++) {
    const d = 20 - a - b - c;
    best = Math.min(best, objective([a / 20, b / 20, c / 20, d / 20]));
  }
  const gridMinusClosed = best - objective(closed);
  console.log(`tau=${tau} beta=${beta}: closed-form objective=${objective(closed).toFixed(9)} grid-best=${best.toFixed(9)} grid-minus-closed=${gridMinusClosed.toExponential(3)}`);
  if (gridMinusClosed < -1e-8) throw new Error("tempered/cost closed form is worse than grid");
}

const Zlast = mix(prior.slice(), ps, lastY);
const exactLast = posterior(prior.slice(), ps, lastY);
const approx = normalize(exactLast.map((w, i) => 0.5 * w + 0.5 * prior[i]));
const variationalGap = expectedNLL(approx, ps, lastY) + kl(approx, prior.slice()) + Math.log(Zlast);

const pi0 = [0.6, 0.4];
const cond0 = [[0.7, 0.3], [0.2, 0.8]];
const activationCosts = [0.1, 1.0];
const stateCosts = [0.05, 0.2, 0.4, 0.8];
const mixedTau = 0.8, mixedBetaM = 0.25, mixedBetaA = 0.4;
const action = [0.35, 0.65];
const B = cond0.map(qz => qz.reduce((s, w, i) => s + w * Math.pow(ps[i], 1 / mixedTau) * Math.exp(-mixedBetaM * stateCosts[i] / mixedTau), 0));
const Zaction = action.reduce((s, az, z) => s + Math.pow(az, 1 / mixedTau) * pi0[z] * B[z], 0);
const piAction = normalize(pi0.map((w, z) => Math.pow(action[z], 1 / mixedTau) * w * B[z]));
const condAction = cond0.map(qz => normalize(qz.map((w, i) => w * Math.pow(ps[i], 1 / mixedTau) * Math.exp(-mixedBetaM * stateCosts[i] / mixedTau))));
const direct = [];
for (let z = 0; z < 2; z++) for (let i = 0; i < 2; i++) direct.push(pi0[z] * cond0[z][i] * Math.pow(action[z], 1 / mixedTau) * Math.pow(ps[i], 1 / mixedTau) * Math.exp(-mixedBetaM * stateCosts[i] / mixedTau));
const directNorm = normalize(direct);
const mixed = [];
for (let z = 0; z < 2; z++) for (let i = 0; i < 2; i++) mixed.push(piAction[z] * condAction[z][i]);
const mixedError = Math.max(...mixed.map((w, i) => Math.abs(w - directNorm[i])));
const activationPrice = mixedBetaA * action.reduce((s, az, z) => s + az * activationCosts[z], 0);
let actionObjective = activationPrice + mixedTau * kl(piAction, pi0);
for (let z = 0; z < 2; z++) {
  const nll = -condAction[z].reduce((s, w, i) => s + w * Math.log(ps[i]), 0);
  const state = condAction[z].reduce((s, w, i) => s + w * stateCosts[i], 0);
  actionObjective += piAction[z] * (-Math.log(action[z]) + nll + mixedTau * kl(condAction[z], cond0[z]) + mixedBetaM * state);
}
const closedObjective = -mixedTau * Math.log(Zaction) + activationPrice;
const objectiveError = Math.abs(actionObjective - closedObjective);
console.log(`action-gated mixture posterior: max error=${mixedError.toExponential(3)}`);
console.log(`tempered action objective identity: error=${objectiveError.toExponential(3)}`);
if (mixedError > 1e-12 || objectiveError > 1e-12) throw new Error("action-conditioned mixture closed form failed");
const Zstandard = pi0.reduce((s, w, z) => s + w * B[z], 0);
const Zuniform = Zstandard * Math.pow(0.5, 1 / mixedTau);
const uniformProtocolError = Math.abs((-mixedTau * Math.log(Zuniform)) - (-mixedTau * Math.log(Zstandard) + Math.log(2)));
console.log(`fixed uniform-action protocol constant: error=${uniformProtocolError.toExponential(3)}`);
if (uniformProtocolError > 1e-12) throw new Error("uniform action protocol constant failed");
const shareAlpha = 0.1;
const rho = piAction.map(p => (1 - shareAlpha) * p + shareAlpha / piAction.length);
const rhoSumError = Math.abs(rho.reduce((s, x) => s + x, 0) - 1);
let reentryError = 0;
for (const support of [[0], [1], [0, 1]]) {
  const prior = normalize(support.map(z => rho[z]));
  reentryError = Math.max(reentryError, ...prior.map(x => x <= 0 ? 1 : 0));
}
console.log(`fixed-share reentry prior: sum error=${rhoSumError.toExponential(3)}, nonpositive-support-error=${reentryError.toExponential(3)}`);
if (rhoSumError > 1e-12 || reentryError !== 0) throw new Error("fixed-share reentry prior failed");
const targetMix = [0.75, 0.25];
let feasibleMixStates = 0, minActionSum = Infinity;
for (let i = 1; i < 1000; i++) {
  const pi = [i / 1000, 1 - i / 1000];
  const a = targetMix.map((w, z) => w / pi[z]);
  const actionSum = a.reduce((s, x) => s + x, 0);
  minActionSum = Math.min(minActionSum, actionSum);
  if (a.every(x => x <= 1 + 1e-12) && Math.abs(actionSum - 1) < 1e-12) feasibleMixStates++;
}
const cauchyLower = (Math.sqrt(targetMix[0]) + Math.sqrt(targetMix[1])) ** 2;
console.log(`fixed-3:1 action-gated feasibility states=${feasibleMixStates}/999; min required action sum=${minActionSum.toFixed(6)}, Cauchy lower=${cauchyLower.toFixed(6)} (>1)`);
if (feasibleMixStates !== 0 || minActionSum <= 1 || cauchyLower <= 1) throw new Error("fixed-3:1 impossibility proof failed");

const betaComponentState = 0.4;
const piStatePrice = normalize(pi0.map((w, z) => w * Math.exp(-betaComponentState * activationCosts[z] / mixedTau) * B[z]));
const directStatePrice = [];
for (let z = 0; z < 2; z++) for (let i = 0; i < 2; i++) directStatePrice.push(pi0[z] * cond0[z][i] * Math.pow(ps[i], 1 / mixedTau) * Math.exp(-(mixedBetaM * stateCosts[i] + betaComponentState * activationCosts[z]) / mixedTau));
const directStatePriceNorm = normalize(directStatePrice);
const statePricePosterior = [];
for (let z = 0; z < 2; z++) for (let i = 0; i < 2; i++) statePricePosterior.push(piStatePrice[z] * condAction[z][i]);
const statePriceError = Math.max(...statePricePosterior.map((w, i) => Math.abs(w - directStatePriceNorm[i])));
console.log(`fixed component state-price posterior: max error=${statePriceError.toExponential(3)}`);
if (statePriceError > 1e-12) throw new Error("fixed component state-price closed form failed");

console.log(`=== unified free-energy identity ===`);
console.log(`sequential max |F_t + log Z_t|=${maxIdentityError.toExponential(3)}`);
console.log(`cumulative F=${cumulativeF.toFixed(9)} cumulative code=${cumulativeCode.toFixed(9)} error=${Math.abs(cumulativeF - cumulativeCode).toExponential(3)}`);
console.log(`batch identity error=${batchIdentity.toExponential(3)}`);
console.log(`variational ELBO gap=${variationalGap.toExponential(3)}`);
if (maxIdentityError > 1e-10 || Math.abs(cumulativeF - cumulativeCode) > 1e-8 || Math.abs(batchIdentity) > 1e-8 || variationalGap < -1e-10) throw new Error("free-energy identity failed");
console.log("conclusion: standard prediction code length, recursive posterior, cumulative MDL, and batch ELBO coincide at tau=1,beta_m=beta_a=0; action-gated and tempered/state-cost identities are conditional extensions, not the same literal MDL unless their conditions are restored.");
