// Non-Python verification: true concurrent sharded queries with worker_threads.
// Node.js only. No external deps.

const fs = require("fs");
const crypto = require("crypto");
const { Worker, isMainThread, parentPort, workerData } = require("worker_threads");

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
function normalize(v, off, d) {
  let s = 0; for (let i = 0; i < d; i++) s += v[off + i] * v[off + i];
  s = Math.sqrt(s) + 1e-12;
  for (let i = 0; i < d; i++) v[off + i] /= s;
}
const T = 1_000_000, d = 16, S = 8, W = 4;
const dir = "D:/研究/tmp/conc";

function verifyData(buf) {
  const cnt = buf.readUInt32LE(4), dd = buf.readUInt32LE(8);
  const pl = 2 * cnt * dd * 8;
  const stored = buf.subarray(16 + pl, 16 + pl + 32);
  const calc = crypto.createHash("sha256").update(buf.subarray(0, 16 + pl)).digest();
  return stored.equals(calc);
}
function parseV(buf) {
  const cnt = buf.readUInt32LE(4), dd = buf.readUInt32LE(8);
  const n = cnt;
  const v = new Float64Array(n * dd);
  Buffer.from(v.buffer).set(buf.subarray(16 + n * dd * 8, 16 + 2 * n * dd * 8));
  return v;
}

if (!isMainThread) {
  const { shards, S, d, dir } = workerData;
  const vs = new Map();
  for (const s of shards) {
    const buf = fs.readFileSync(`${dir}/shard_${s}.bin`);
    if (!verifyData(buf)) throw new Error("bad shard " + s);
    vs.set(s, parseV(buf));
  }
  parentPort.postMessage({ ready: true });
  parentPort.on("message", ({ id, indices }) => {
    const out = new Float64Array(indices.length * d);
    for (let i = 0; i < indices.length; i++) {
      const t = indices[i], s = t % S, local = Math.floor(t / S);
      const v = vs.get(s);
      for (let q = 0; q < d; q++) out[i * d + q] = v[local * d + q];
    }
    parentPort.postMessage({ id, out });
  });
} else {
  (async () => {
    fs.mkdirSync(dir, { recursive: true });
    const rng = randnGen(mulberry32(20261125));
    const keys = new Float64Array(T * d), vals = new Float64Array(T * d);
    for (let t = 0; t < T; t++) {
      const off = t * d;
      for (let i = 0; i < d; i++) { keys[off + i] = rng(); vals[off + i] = rng(); }
      normalize(keys, off, d); normalize(vals, off, d);
    }
    const n = T / S, payload = 2 * n * d * 8;
    for (let s = 0; s < S; s++) {
      const k = new Float64Array(n * d), v = new Float64Array(n * d);
      for (let i = 0; i < n; i++) {
        const t = i * S + s;
        k.set(keys.subarray(t * d, t * d + d), i * d);
        v.set(vals.subarray(t * d, t * d + d), i * d);
      }
      const buf = Buffer.allocUnsafe(16 + payload + 32);
      buf.write("UPC1", 0); buf.writeUInt32LE(n, 4); buf.writeUInt32LE(d, 8);
      Buffer.from(k.buffer, k.byteOffset, k.byteLength).copy(buf, 16);
      Buffer.from(v.buffer, v.byteOffset, v.byteLength).copy(buf, 16 + n * d * 8);
      crypto.createHash("sha256").update(buf.subarray(0, 16 + payload)).digest().copy(buf, 16 + payload);
      fs.writeFileSync(`${dir}/shard_${s}.bin`, buf);
    }
    const Q = 200000, BATCH = 1000;
    const qs = new Uint32Array(Q);
    const qr = mulberry32(7);
    for (let i = 0; i < Q; i++) qs[i] = Math.floor(qr() * T);
    // single-thread sharded query
    const vs0 = [];
    for (let s = 0; s < S; s++) vs0.push(parseV(fs.readFileSync(`${dir}/shard_${s}.bin`)));
    let correct = 0;
    const t0 = process.hrtime.bigint();
    for (let i = 0; i < Q; i++) {
      const t = qs[i], s = t % S, local = Math.floor(t / S);
      let ok = true;
      for (let q = 0; q < d; q++) if (vs0[s][local * d + q] !== vals[t * d + q]) { ok = false; break; }
      if (ok) correct++;
    }
    const t1 = process.hrtime.bigint();
    console.log(`single-thread: Q=${Q} correct=${correct} total=${(Number(t1 - t0) / 1e6).toFixed(1)} ms, ${(Number(t1 - t0) / Q).toFixed(0)} ns/query`);
    // workers
    const per = S / W;
    const groups = Array.from({ length: W }, (_, w) => Array.from({ length: per }, (_, i) => w * per + i));
    const ws = groups.map(shards => new Worker(__filename, { workerData: { shards, S, d, dir } }));
    await Promise.all(ws.map(w => new Promise(res => w.once("message", res))));
    const w0 = process.hrtime.bigint();
    let wid = 0;
    async function runWorker(w) {
      const myShards = new Set(groups[w]);
      const idx = [];
      for (let i = 0; i < Q; i++) { const t = qs[i]; if (myShards.has(t % S)) idx.push(t); }
      let localCorrect = 0;
      for (let off = 0; off < idx.length; off += BATCH) {
        const batch = idx.slice(off, off + BATCH);
        const id = wid++;
        const p = new Promise(res => ws[w].once("message", res));
        ws[w].postMessage({ id, indices: batch });
        const msg = await p;
        const out = msg.out;
        for (let i = 0; i < batch.length; i++) {
          const t = batch[i];
          let ok = true;
          for (let q = 0; q < d; q++) if (out[i * d + q] !== vals[t * d + q]) { ok = false; break; }
          if (ok) localCorrect++;
        }
      }
      return localCorrect;
    }
    const counts = await Promise.all(groups.map((_, w) => runWorker(w)));
    const wCorrect = counts.reduce((a, b) => a + b, 0);
    const w1 = process.hrtime.bigint();
    console.log(`workers: W=${W} correct=${wCorrect} total=${(Number(w1 - w0) / 1e6).toFixed(1)} ms, ${(Number(w1 - w0) / Q).toFixed(0)} ns/query (batched)`);
    for (const w of ws) await w.terminate();
    for (let s = 0; s < S; s++) fs.unlinkSync(`${dir}/shard_${s}.bin`);
    fs.rmdirSync(dir);
  })();
}
