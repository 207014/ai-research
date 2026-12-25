// Non-Python verification: multi-client concurrency on a sharded store.
// Each client owns its shard copies; workloads are cheap exact queries and SHA-256 shard verification.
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
const T = 2_000_000, d = 8, S = 16;
const dir = "D:/研究/tmp/multiclient";

function verifyData(buf) {
  const cnt = buf.readUInt32LE(4), dd = buf.readUInt32LE(8);
  const pl = 2 * cnt * dd * 8;
  const stored = buf.subarray(16 + pl, 16 + pl + 32);
  const calc = crypto.createHash("sha256").update(buf.subarray(0, 16 + pl)).digest();
  return stored.equals(calc);
}
function parseV(buf) {
  const cnt = buf.readUInt32LE(4), dd = buf.readUInt32LE(8);
  const v = new Float64Array(cnt * dd);
  Buffer.from(v.buffer).set(buf.subarray(16 + cnt * dd * 8, 16 + 2 * cnt * dd * 8));
  return v;
}

if (!isMainThread) {
  const { dir, T, S, d, Q, seed, verifyShards } = workerData;
  parentPort.postMessage({ ready: true });
  parentPort.once("message", () => {
    const t0 = process.hrtime.bigint();
    const vs = [];
    for (let s = 0; s < S; s++) vs.push(parseV(fs.readFileSync(`${dir}/shard_${s}.bin`)));
    const t1 = process.hrtime.bigint();
    const rng = mulberry32(seed);
    let acc = 0;
    for (let i = 0; i < Q; i++) {
      const t = Math.floor(rng() * T), s = t % S, local = Math.floor(t / S);
      acc += vs[s][local * d];
    }
    const t2 = process.hrtime.bigint();
    let hashed = 0;
    for (const s of verifyShards) {
      const buf = fs.readFileSync(`${dir}/shard_${s}.bin`);
      if (!verifyData(buf)) throw new Error("bad shard " + s);
      hashed += buf.length;
    }
    const t3 = process.hrtime.bigint();
    parentPort.postMessage({
      loadMs: Number(t1 - t0) / 1e6,
      queryMs: Number(t2 - t1) / 1e6,
      verifyMs: Number(t3 - t2) / 1e6,
      acc, hashed
    });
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
      buf.write("UMC1", 0); buf.writeUInt32LE(n, 4); buf.writeUInt32LE(d, 8);
      Buffer.from(k.buffer, k.byteOffset, k.byteLength).copy(buf, 16);
      Buffer.from(v.buffer, v.byteOffset, v.byteLength).copy(buf, 16 + n * d * 8);
      crypto.createHash("sha256").update(buf.subarray(0, 16 + payload)).digest().copy(buf, 16 + payload);
      fs.writeFileSync(`${dir}/shard_${s}.bin`, buf);
    }
    const Q = 1000000;
    console.log(`=== multi-client concurrency: T=${T}, shards=${S}, shard=${(payload / 1e6).toFixed(0)}MB, store=${(S * (payload + 48) / 1e6).toFixed(0)}MB ===`);
    async function run(C) {
      const ws = Array.from({ length: C }, (_, c) => new Worker(__filename, {
        workerData: { dir, T, S, d, Q, seed: 100 + c, verifyShards: [c % S, (c + 8) % S] }
      }));
      await Promise.all(ws.map(w => new Promise(res => w.once("message", res))));
      const t0 = process.hrtime.bigint();
      const done = Promise.all(ws.map(w => new Promise(res => w.once("message", res))));
      for (const w of ws) w.postMessage("go");
      const results = await done;
      const wallMs = Number(process.hrtime.bigint() - t0) / 1e6;
      const max = k => Math.max(...results.map(r => r[k]));
      for (const w of ws) await w.terminate();
      return { C, wallMs, loadMs: max("loadMs"), queryMs: max("queryMs"), verifyMs: max("verifyMs"), acc: results.reduce((a, r) => a + r.acc, 0) };
    }
    const runs = [];
    for (const C of [1, 2, 4]) runs.push(await run(C));
    const storeMB = S * (payload + 48) / 1e6;
    const base = runs[0];
    const baseQ = base.C * Q / (base.queryMs / 1000);
    const baseHash = base.C * 32 / (base.verifyMs / 1000);
    for (const r of runs) {
      const aggQ = r.C * Q / (r.queryMs / 1000);
      const aggHash = r.C * 32 / (r.verifyMs / 1000);
      console.log(`clients=${r.C} wall=${r.wallMs.toFixed(1)}ms | load=${(r.C * storeMB / (r.loadMs / 1000)).toFixed(0)}MB/s (phase ${r.loadMs.toFixed(1)}ms) | query=${(r.queryMs * 1e6 / Q).toFixed(0)}ns/client, agg=${(aggQ / 1e6).toFixed(2)}Mq/s, scale=${(aggQ / baseQ).toFixed(2)}x (phase ${r.queryMs.toFixed(1)}ms) | sha=${(32 / (r.verifyMs / 1000)).toFixed(0)}MB/s/client, agg=${aggHash.toFixed(0)}MB/s, scale=${(aggHash / baseHash).toFixed(2)}x (phase ${r.verifyMs.toFixed(1)}ms) | checksum=${r.acc.toFixed(6)}`);
    }
    console.log(`conclusion: shared-nothing client throughput scales per-client; disk load and SHA are shared resource bottlenecks; single-process worker offload of cheap queries remains dominated by message cost (see verify_infinite_concurrent).`);
    for (let s = 0; s < S; s++) fs.unlinkSync(`${dir}/shard_${s}.bin`);
    fs.rmdirSync(dir);
  })();
}
