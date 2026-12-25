// Non-Python verification: worker_threads speedup on heavy block matmul.
// Node.js only. No external deps.

const { Worker, isMainThread, parentPort, workerData } = require("worker_threads");

function fill(a) { for (let i = 0; i < a.length; i++) a[i] = Math.sin(i * 0.001) * 0.1; }
function matmulBatch(d, iters) {
  const A = new Float64Array(d * d), B = new Float64Array(d * d), C = new Float64Array(d * d);
  fill(A); fill(B);
  const t0 = process.hrtime.bigint();
  let acc = 0;
  for (let it = 0; it < iters; it++) {
    C.fill(0);
    for (let i = 0; i < d; i++) for (let k = 0; k < d; k++) {
      const a = A[i * d + k];
      for (let j = 0; j < d; j++) C[i * d + j] += a * B[k * d + j];
    }
    acc += C[0];
  }
  const t1 = process.hrtime.bigint();
  return { ns: Number(t1 - t0), acc };
}

if (!isMainThread) {
  const { d, iters } = workerData;
  parentPort.postMessage(matmulBatch(d, iters));
} else {
  (async () => {
    const d = 64, per = 1000, W = 4;
    const single = matmulBatch(d, W * per);
    const t0 = process.hrtime.bigint();
    const ws = Array.from({ length: W }, () => new Worker(__filename, { workerData: { d, iters: per } }));
    const res = await Promise.all(ws.map(w => new Promise(r => w.once("message", r))));
    const t1 = process.hrtime.bigint();
    await Promise.all(ws.map(w => w.terminate()));
    const wall = Number(t1 - t0);
    const workerCompute = Math.max(...res.map(r => r.ns));
    const speedup = single.ns / wall;
    const ideal = single.ns / workerCompute;
    console.log("=== Heavy block matmul: single-thread vs 4 workers ===");
    console.log(`d=${d} matmuls=${W * per} (${per}/worker)`);
    console.log(`single: ${(single.ns / 1e6).toFixed(1)} ms`);
    console.log(`workers wall (incl. startup): ${(wall / 1e6).toFixed(1)} ms`);
    console.log(`workers max compute: ${(workerCompute / 1e6).toFixed(1)} ms`);
    console.log(`speedup wall: ${speedup.toFixed(2)}x; compute-only: ${ideal.toFixed(2)}x`);
    console.log(`checksum single=${single.acc.toFixed(3)} workers=${res.reduce((s, r) => s + r.acc, 0).toFixed(3)}`);
  })();
}
