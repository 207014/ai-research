// Non-Python verification: capacity growth with known task boundaries.
// Isolates the growth rule from online expert assignment.

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randnGen(rng) {
  return function () {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function mse(w, X, Y) {
  let s = 0;
  for (let i = 0; i < X.length; i++) { const e = dot(w, X[i]) - Y[i]; s += e * e; }
  return s / X.length;
}
function train(w, X, Y, lr = 0.02, epochs = 10) {
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = 0; i < X.length; i++) {
      const e = dot(w, X[i]) - Y[i];
      for (let j = 0; j < w.length; j++) w[j] -= lr * e * X[i][j];
    }
  }
}

function run(seed, mode, K = 4, nPerTask = 200, d = 6, noise = 0.05) {
  const rng = mulberry32(seed);
  const randn = randnGen(rng);
  const Wt = new Array(K);
  const Xs = new Array(K), Ys = new Array(K);
  for (let k = 0; k < K; k++) {
    Wt[k] = new Float64Array(d);
    for (let j = 0; j < d; j++) Wt[k][j] = randn();
    Xs[k] = new Array(nPerTask); Ys[k] = new Float64Array(nPerTask);
    for (let i = 0; i < nPerTask; i++) {
      const x = new Float64Array(d);
      for (let j = 0; j < d; j++) x[j] = randn();
      Xs[k][i] = x;
      Ys[k][i] = dot(Wt[k], x) + noise * randn();
    }
  }
  const theta = 0.05;
  const experts = [];
  function addExpert(init) {
    const w = new Float64Array(d);
    if (init) for (let j = 0; j < d; j++) w[j] = init[j] + 0.1 * randn();
    else for (let j = 0; j < d; j++) w[j] = randn();
    experts.push(w);
  }
  if (mode === "fixed1") {
    addExpert(null);
    for (let k = 0; k < K; k++) train(experts[0], Xs[k], Ys[k]);
  } else if (mode === "fixedK") {
    for (let k = 0; k < K; k++) addExpert(null);
    for (let k = 0; k < K; k++) train(experts[k], Xs[k], Ys[k]);
  } else { // growth
    addExpert(null);
    for (let k = 0; k < K; k++) {
      // evaluate existing experts on the new task
      let best = Infinity, bi = 0;
      for (let e = 0; e < experts.length; e++) {
        const m = mse(experts[e], Xs[k], Ys[k]);
        if (m < best) { best = m; bi = e; }
      }
      if (k > 0 && best > theta) {
        addExpert(experts[bi]);
        bi = experts.length - 1;
      }
      train(experts[bi], Xs[k], Ys[k]);
    }
  }
  // final retention: each task evaluated with its best expert
  let total = 0;
  for (let k = 0; k < K; k++) {
    let best = Infinity;
    for (let e = 0; e < experts.length; e++) best = Math.min(best, mse(experts[e], Xs[k], Ys[k]));
    total += best;
  }
  return { mse: total / K, B: experts.length };
}

console.log("=== Capacity growth with known task boundaries (K=4, 10 seeds) ===");
console.log("mode\tMSE mean\tMSE std\tB mean");
const seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
for (const mode of ["fixed1", "fixedK", "growth"]) {
  const vals = seeds.map(s => run(s, mode));
  const mses = vals.map(v => v.mse), Bs = vals.map(v => v.B);
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
  console.log(`${mode}\t${mean(mses).toFixed(4)}\t${std(mses).toFixed(4)}\t${mean(Bs).toFixed(2)}`);
}
