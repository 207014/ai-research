// Non-Python verification: CPU microbench of the unified operator primitives.
// Node.js only. Numbers are CPU/JS order-of-magnitude, NOT GPU.

function hr() { return process.hrtime.bigint(); }
function bench(fn, iters) {
  for (let i = 0; i < Math.min(iters, 1000); i++) fn(i);
  const t0 = hr();
  let acc = 0;
  for (let i = 0; i < iters; i++) acc += fn(i);
  const t1 = hr();
  return { ns: Number(t1 - t0) / iters, acc };
}
function fill(a) { for (let i = 0; i < a.length; i++) a[i] = Math.sin(i * 0.001) * 0.1; }

console.log("=== CPU primitive microbench (Node/JS; NOT GPU) ===");
console.log("primitive\tsize\tns/op\tGFLOP/s or note");

// block matmul d x d
for (const d of [16, 32, 64]) {
  const A = new Float64Array(d * d), B = new Float64Array(d * d), C = new Float64Array(d * d);
  fill(A); fill(B);
  const iters = d === 64 ? 2000 : 20000;
  const r = bench(() => {
    C.fill(0);
    for (let i = 0; i < d; i++) for (let k = 0; k < d; k++) {
      const a = A[i * d + k];
      for (let j = 0; j < d; j++) C[i * d + j] += a * B[k * d + j];
    }
    return C[0];
  }, iters);
  const gflops = (2 * d * d * d) / r.ns;
  console.log(`block_matmul\td=${d}\t${r.ns.toFixed(0)}\t${gflops.toFixed(2)} GFLOP/s`);
}

// paged gather
for (const n of [1000, 10000, 100000]) {
  const d = 16;
  const table = new Float64Array(n * d); fill(table);
  const idx = new Uint32Array(100000);
  let s = 1;
  for (let i = 0; i < idx.length; i++) { s = (s * 1103515245 + 12345) >>> 0; idx[i] = s % n; }
  const iters = 200000;
  const r = bench((i) => {
    const base = idx[i % idx.length] * d;
    let acc = 0;
    for (let q = 0; q < d; q++) acc += table[base + q];
    return acc;
  }, iters);
  console.log(`paged_gather\tn=${n}\t${r.ns.toFixed(1)}\t${(n * d * 8 / 1e6).toFixed(1)} MB table`);
}

// hash lookup (open addressing)
{
  const N = 1 << 20, MASK = N - 1;
  const keys = new Float64Array(N), table = new Int32Array(N).fill(-1);
  fill(keys);
  for (let i = 0; i < N; i++) {
    let pos = (Math.round(keys[i] * 1e7) * 2654435761 >>> 0) & MASK;
    while (table[pos] !== -1) pos = (pos + 1) & MASK;
    table[pos] = i;
  }
  const iters = 1_000_000;
  const r = bench((i) => {
    const k = keys[i % N];
    let pos = (Math.round(k * 1e7) * 2654435761 >>> 0) & MASK;
    while (table[pos] !== -1 && keys[table[pos]] !== k) pos = (pos + 1) & MASK;
    return table[pos] >= 0 ? 1 : 0;
  }, iters);
  console.log(`hash_lookup\tn=1M\t${r.ns.toFixed(1)}\topen addressing`);
}

// top-k softmax
for (const Z of [8, 64, 256]) {
  const logits = new Float64Array(Z); fill(logits);
  const iters = 100000;
  const r = bench(() => {
    let mx = -Infinity; for (let i = 0; i < Z; i++) if (logits[i] > mx) mx = logits[i];
    let s = 0; for (let i = 0; i < Z; i++) s += Math.exp(logits[i] - mx);
    // top-4 by repeated max (small k)
    let best = 0;
    for (let t = 0; t < 4; t++) {
      let m = -Infinity;
      for (let i = 0; i < Z; i++) if (logits[i] > m) m = logits[i];
      best += m;
    }
    return s + best;
  }, iters);
  console.log(`softmax_top4\tZ=${Z}\t${r.ns.toFixed(0)}\tsoftmax + 4x argmax`);
}

// Fisher block matvec
for (const d of [16, 64]) {
  const A = new Float64Array(d * d), x = new Float64Array(d), y = new Float64Array(d);
  fill(A); fill(x);
  const iters = 200000;
  const r = bench(() => {
    for (let i = 0; i < d; i++) { let s = 0; for (let j = 0; j < d; j++) s += A[i * d + j] * x[j]; y[i] = s; }
    return y[0];
  }, iters);
  const gflops = (2 * d * d) / r.ns;
  console.log(`fisher_matvec\td=${d}\t${r.ns.toFixed(1)}\t${gflops.toFixed(2)} GFLOP/s`);
}

// gating sigmoid
for (const Z of [8, 64, 256]) {
  const z = new Float64Array(Z); fill(z);
  const iters = 1_000_000;
  const r = bench(() => {
    let s = 0;
    for (let i = 0; i < Z; i++) s += 1 / (1 + Math.exp(-z[i]));
    return s;
  }, iters);
  console.log(`gating_sigmoid\tZ=${Z}\t${r.ns.toFixed(1)}\t${(r.ns / Z).toFixed(2)} ns/gate`);
}
