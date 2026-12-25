// Non-Python verification: 5M sharded external memory with per-shard SHA-256 and replica recovery.
// Node.js only. No external deps.

const fs = require("fs");
const crypto = require("crypto");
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
const T = 10_000_000, d = 8, S = 32;
const rng = randnGen(mulberry32(20261125));
const keys = new Float64Array(T * d), vals = new Float64Array(T * d);
for (let t = 0; t < T; t++) {
  const off = t * d;
  for (let i = 0; i < d; i++) { keys[off + i] = rng(); vals[off + i] = rng(); }
  normalize(keys, off, d); normalize(vals, off, d);
}
function hashKey(keysArr, off) {
  let h = 2166136261;
  for (let i = 0; i < d; i++) { h ^= Math.round(keysArr[off + i] * 1e7); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function keyEq(keysArr, offA, offB) { for (let i = 0; i < d; i++) if (keysArr[offA + i] !== keysArr[offB + i]) return false; return true; }
const shardOf = t => hashKey(keys, t * d) & (S - 1);

const counts = new Int32Array(S);
for (let t = 0; t < T; t++) counts[shardOf(t)]++;
const shardKeys = new Array(S), shardVals = new Array(S), shardCount = new Array(S);
for (let s = 0; s < S; s++) { shardKeys[s] = new Float64Array(counts[s] * d); shardVals[s] = new Float64Array(counts[s] * d); shardCount[s] = 0; }
for (let t = 0; t < T; t++) {
  const s = shardOf(t), p = shardCount[s]++;
  shardKeys[s].set(keys.subarray(t * d, t * d + d), p * d);
  shardVals[s].set(vals.subarray(t * d, t * d + d), p * d);
}
const dir = "D:/研究/tmp/shards10";
fs.mkdirSync(dir, { recursive: true });
const primaryPath = s => `${dir}/shard_${s}.bin`;
const replicaPath = s => `${dir}/shard_${s}_rep.bin`;
function makeShardBuffer(s) {
  const n = counts[s], payload = 2 * n * d * 8;
  const buf = Buffer.allocUnsafe(16 + payload + 32);
  buf.write("UPS1", 0); buf.writeUInt32LE(n, 4); buf.writeUInt32LE(d, 8);
  Buffer.from(shardKeys[s].buffer, shardKeys[s].byteOffset, shardKeys[s].byteLength).copy(buf, 16);
  Buffer.from(shardVals[s].buffer, shardVals[s].byteOffset, shardVals[s].byteLength).copy(buf, 16 + n * d * 8);
  const h = crypto.createHash("sha256").update(buf.subarray(0, 16 + payload)).digest();
  h.copy(buf, 16 + payload);
  return buf;
}
const w0 = process.hrtime.bigint();
for (let s = 0; s < S; s++) {
  const buf = makeShardBuffer(s);
  fs.writeFileSync(primaryPath(s), buf);
  fs.writeFileSync(replicaPath(s), buf);
}
const w1 = process.hrtime.bigint();

async function readShards(kind) {
  const t0 = process.hrtime.bigint();
  const bufs = await Promise.all(Array.from({ length: S }, (_, s) =>
    fs.promises.readFile(kind === "primary" ? primaryPath(s) : replicaPath(s))
  ));
  const t1 = process.hrtime.bigint();
  return { bufs, ns: Number(t1 - t0) / 1e6 };
}
function parseShard(buf) {
  const n = buf.readUInt32LE(4), dd = buf.readUInt32LE(8), payload = 2 * n * dd * 8;
  const stored = buf.subarray(16 + payload, 16 + payload + 32);
  const calc = crypto.createHash("sha256").update(buf.subarray(0, 16 + payload)).digest();
  if (!stored.equals(calc)) return null;
  const k = new Float64Array(n * dd), v = new Float64Array(n * dd);
  Buffer.from(k.buffer).set(buf.subarray(16, 16 + n * dd * 8));
  Buffer.from(v.buffer).set(buf.subarray(16 + n * dd * 8, 16 + payload));
  return { k, v, n };
}
function buildIndex(k, n) {
  const size = 1 << Math.ceil(Math.log2(Math.max(n * 2, 2)));
  const table = new Int32Array(size).fill(-1);
  for (let i = 0; i < n; i++) {
    let pos = hashKey(k, i * d) & (size - 1);
    while (table[pos] !== -1 && !keyEq(k, i * d, table[pos] * d)) pos = (pos + 1) & (size - 1);
    table[pos] = i;
  }
  return table;
}
function keyEqGlobal(k, localOff, globalOff) {
  for (let i = 0; i < d; i++) if (k[localOff + i] !== keys[globalOff + i]) return false;
  return true;
}
function localQuery(k, table, keyGlobalOff) {
  const size = table.length;
  let pos = hashKey(keys, keyGlobalOff) & (size - 1);
  while (table[pos] !== -1) {
    if (keyEqGlobal(k, table[pos] * d, keyGlobalOff)) return table[pos];
    pos = (pos + 1) & (size - 1);
  }
  return -1;
}
function queryGlobal(t, parsed, tables) {
  const s = shardOf(t);
  const p = parsed[s]; if (!p) return 0;
  const local = localQuery(p.k, tables[s], t * d);
  if (local < 0) return 0;
  for (let i = 0; i < d; i++) if (p.v[local * d + i] !== vals[t * d + i]) return 0;
  return 1;
}
(async () => {
  console.log(`=== 10M sharded external memory (S=${S}, d=${d}, 2 replicas) ===`);
  console.log(`write=${(Number(w1 - w0) / 1e9).toFixed(2)} s; payload/copy=${(T * d * 8 * 2 / 1e6).toFixed(0)} MB`);
  const pr = await readShards("primary");
  const parsed = pr.bufs.map(parseShard);
  const okAll = parsed.every(x => x);
  console.log(`parallel read all primaries=${pr.ns.toFixed(0)} ms; checksums=${okAll ? "ALL OK" : "FAIL"}`);
  const tables = parsed.map((p, s) => buildIndex(p.k, p.n));
  const old = [], recent = [], random = [];
  for (let i = 0; i < 500; i++) old.push(i);
  for (let i = T - 500; i < T; i++) recent.push(i);
  const rr = mulberry32(7);
  for (let i = 0; i < 500; i++) random.push(Math.floor(rr() * T));
  function measure(arr) { const t0 = process.hrtime.bigint(); let r = 0; for (const t of arr) r += queryGlobal(t, parsed, tables); return { recall: r / arr.length, ns: Number(process.hrtime.bigint() - t0) / arr.length }; }
  const qo = measure(old), qr = measure(recent), qx = measure(random);
  console.log(`exact old/recent/random=${qo.recall.toFixed(3)}/${qr.recall.toFixed(3)}/${qx.recall.toFixed(3)}; query=${qo.ns.toFixed(0)}/${qr.ns.toFixed(0)}/${qx.ns.toFixed(0)} ns`);
  // corrupt primary shard 3, recover from replica
  const bad = Buffer.from(pr.bufs[3]); bad[16 + 100] ^= 0xff;
  const parsedBad = parseShard(bad);
  console.log(`corrupt primary shard 3 checksum=${parsedBad ? "NOT DETECTED" : "DETECTED"}`);
  const rep = await fs.promises.readFile(replicaPath(3));
  const parsedRep = parseShard(rep);
  console.log(`replica shard 3 checksum=${parsedRep ? "OK" : "FAIL"}; recovered=${parsedRep ? "YES" : "NO"}`);
  if (parsedRep) {
    parsed[3] = parsedRep; tables[3] = buildIndex(parsedRep.k, parsedRep.n);
    const rec = measure(old);
    console.log(`after replica recovery exact old=${rec.recall.toFixed(3)}`);
  }
  for (let s = 0; s < S; s++) { fs.unlinkSync(primaryPath(s)); fs.unlinkSync(replicaPath(s)); }
  fs.rmdirSync(dir);
  console.log(`hot compressed state ${d * d * 8} bytes; external 2 copies x ${(T * d * 8 * 2 / 1e6).toFixed(0)} MB; files cleaned`);
})();
