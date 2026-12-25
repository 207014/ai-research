// Non-Python verification: n=1 binary coin-betting PAC-Bayes interval.
// Theorem 5.1 (Jang et al. 2023): psi_1^* <= KL + log(sqrt(pi) Gamma(2)/Gamma(3/2)) + log(1/delta)
// = KL + log(2/delta). For loss 0: psi_1^* = -log(1-mu); loss 1: -log(mu).

const delta = 0.05;
console.log("=== n=1 binary coin-betting PAC-Bayes (delta=0.05) ===");
console.log("KL\tloss=0 upper\tloss=1 lower");
for (const KL of [0, 0.01, 0.1, 1]) {
  const C = KL + Math.log(2 / delta);
  const e = Math.exp(-C);
  console.log(`${KL}\t${(1 - e).toFixed(4)}\t${e.toFixed(4)}`);
}
console.log("Interval for one sample: loss=0 -> [0, upper]; loss=1 -> [lower, 1]; nonvacuous (width < 1).");
