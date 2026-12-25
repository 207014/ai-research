// Non-Python verification: union-bound online PAC-Bayes calibration.
// Bound: sqrt((KL_t + ln(2 sqrt(n)/delta_t)) / (2(n-1))), delta_t = 6 delta/(pi^2 t^2).

const delta = 0.05, KL = 0.01;
console.log("=== Union-bound online PAC-Bayes (delta=0.05, KL=0.01/batch) ===");
console.log("n\tT\tmax_bound");
for (const n of [10, 100, 1000]) {
  for (const T of [100, 1000]) {
    let maxB = 0;
    for (let t = 1; t <= T; t++) {
      const dt = 6 * delta / (Math.PI * Math.PI * t * t);
      const B = Math.sqrt((KL + Math.log(2 * Math.sqrt(n) / dt)) / (2 * (n - 1)));
      if (B > maxB) maxB = B;
    }
    console.log(`${n}\t${T}\t${maxB.toFixed(4)}`);
  }
}
console.log("n=1: denominator 0; per-token needs online PAC-Bayes/coin-betting, not this union bound.");
