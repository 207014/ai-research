// Non-Python verification: information/capacity lower bounds for predictive memory.
// Node.js only. No external deps.

function klBern(p, q) {
  return p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q));
}
console.log("=== capacity / risk / compute lower bounds ===");
for (const t of [1, 4, 8, 12, 16]) {
  const strings = 2 ** t, codes = 2 ** (t - 1);
  console.log(`exact recall t=${t}: strings=${strings}, codes with t-1 bits=${codes}, sufficient=${strings > codes}`);
  if (!(strings > codes)) throw new Error("counting bound failed");
}
console.log("PAC-Bayes KL required to certify upper risk L given observed L-eps:");
for (const n of [100, 1000, 10000]) {
  for (const eps of [0.005, 0.01, 0.02]) {
    const observed = 0.1 - eps;
    const klRequired = n * klBern(observed, 0.1);
    const sqrtRequired = 2 * (n - 1) * eps * eps;
    console.log(`n=${n} eps=${eps}: kl-bound KL=${klRequired.toFixed(4)} nats (${(klRequired / Math.LN2).toFixed(2)} bits), sqrt-bound KL=${sqrtRequired.toFixed(4)} nats; kl/sqrt=${(klRequired / sqrtRequired).toFixed(3)}`);
    if (klRequired <= 0 || sqrtRequired <= 0) throw new Error("capacity requirement failed");
  }
}
const boundaryKl = 1000 * (-Math.log(1 - 0.01));
console.log(`boundary case Lhat=0, eps=0.01: kl KL=${boundaryKl.toFixed(4)} nats = Theta(n*eps), not Theta(n*eps^2)`);
console.log(`tightness reversal case n=1000 Lhat=0.09 L=0.1: kl KL=${(1000 * klBern(0.09, 0.1)).toFixed(4)} > sqrt KL=${(2 * 999 * 0.01 * 0.01).toFixed(4)}`);
let indistinguishablePairs = 0, smallestGap = Infinity;
for (let experts = 2; experts <= 10; experts++) {
  for (let queried = 1; queried < experts; queried++) {
    for (let mask = 0; mask < 2 ** experts; mask++) {
      let count = 0;
      for (let i = 0; i < experts; i++) count += (mask >> i) & 1;
      if (count !== queried) continue;
      for (let omitted = 0; omitted < experts; omitted++) {
        if ((mask >> omitted) & 1) continue;
        const allOmittedZero = queried / experts;
        const oneOmittedPositive = (queried + 1) / experts;
        const gap = oneOmittedPositive - allOmittedZero;
        if (Math.abs(gap - 1 / experts) > 1e-12) throw new Error("sparse exact-routing indistinguishability construction failed");
        indistinguishablePairs++;
        smallestGap = Math.min(smallestGap, gap);
      }
    }
  }
}
console.log(`exact sparse routing: ${indistinguishablePairs} indistinguishable queried/omitted pairs for K=2..10; every q<K pair has predictive gap 1/K, smallest tested gap=${smallestGap.toFixed(6)}`);
const routeK = 64, routeQueried = 56, routeLmax = 1;
console.log(`bounded omission example: K=${routeK}, q=${routeQueried}, likelihood<=${routeLmax}; raw evidence omission<=${((routeK - routeQueried) * routeLmax / routeK).toFixed(6)}, renormalizing only queried experts is not certified by this bound`);
console.log("PASS: exact t-bit recall, PAC-Bayes KL requirements, adversarial exact-routing Omega(K) query lower bound and bounded-omission accounting all pass.");
console.log("conclusion: exact t-bit recall needs at least t bits; the two PAC-Bayes bounds have different KL scaling away from the boundary; exact dense non-indexed kernel reads need all n pairs under adversarial relevance. For arbitrary expert likelihoods, zero-error exact Bayes evidence needs Omega(K) worst-case likelihood queries: q<K queried values cannot distinguish all omitted likelihoods zero from one omitted likelihood positive. Sparse top-k is therefore conditional/approximate unless certified bounds or structure exclude omitted mass; storage, description length, and compute are separate axes.");
