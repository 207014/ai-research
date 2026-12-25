// Non-Python verification: PAC-Bayes-kl vs square-root bound calibration.
// kl(hatL || L) <= (KL + ln(2 sqrt(n)/delta_t)) / n, delta_t = 6 delta/(pi^2 t^2).

function kl(a, b) {
  if (a <= 0) return -Math.log(1 - b);
  if (a >= 1) return -Math.log(b);
  return a * Math.log(a / b) + (1 - a) * Math.log((1 - a) / (1 - b));
}
function solveL(a, rhs) {
  let lo = a, hi = 1 - 1e-12;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (kl(a, mid) > rhs) hi = mid; else lo = mid;
  }
  return (lo + hi) / 2;
}
const delta = 0.05, KL = 0.01, T = 1000;
const dt = 6 * delta / (Math.PI * Math.PI * T * T);
console.log(`=== PAC-Bayes-kl vs sqrt bound (delta=0.05, KL=0.01, T=${T}) ===`);
console.log(`delta_T=${dt.toExponential(2)}`);
console.log("n\thatL\tkl_bound\tsqrt_bound");
for (const n of [100, 1000]) {
  const rhs = (KL + Math.log(2 * Math.sqrt(n) / dt)) / n;
  const sq = (ahat) => ahat + Math.sqrt((KL + Math.log(2 * Math.sqrt(n) / dt)) / (2 * (n - 1)));
  for (const ahat of [0.01, 0.05]) {
    const Lkl = solveL(ahat, rhs);
    console.log(`${n}\t${ahat}\t${Lkl.toFixed(4)}\t${sq(ahat).toFixed(4)}`);
  }
}
console.log("n=1: kl bound denominator n=1 but prior q_{t-1} per-token still needs online/coin-betting for uniform guarantees.");
