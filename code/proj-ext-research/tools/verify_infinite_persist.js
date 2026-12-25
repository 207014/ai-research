// Non-Python verification: 1M-item external memory, persistence + SHA-256 checksum.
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
const T = 1_000_000, d = 16, SIZE = 1 << 21;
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
function keyEq(keysArr, offA, offB) {
  for (let i = 0; i < d; i++) if (keysArr[offA + i] !== keysArr[offB + i]) return false;
  return true;
}
function buildIndex(keysArr) {
  const table = new Int32Array(SIZE).fill(-1);
  const t0 = process.hrtime.bigint();
  for (let t = 0; t < T; t++) {
    const off = t * d;
    let pos = hashKey(keysArr, off) & (SIZE - 1);
    while (table[pos] !== -1 && !keyEq(keysArr, off, table[pos] * d)) pos = (pos + 1) & (SIZE - 1);
    table[pos] = t;
  }
  const t1 = process.hrtime.bigint();
  return { table, insertNs: Number(t1 - t0) / T };
}
function exactQuery(keysArr, table, t) {
  const off = t * d;
  let pos = hashKey(keysArr, off) & (SIZE - 1);
  while (table[pos] !== -1) {
    if (keyEq(keysArr, off, table[pos] * d)) return table[pos] === t ? 1 : 0;
    pos = (pos + 1) & (SIZE - 1);
  }
  return 0;
}
function measure(fn, arr) {
  const q0 = process.hrtime.bigint();
  let rec = 0;
  for (const t of arr) rec += fn(t);
  const q1 = process.hrtime.bigint();
  return { recall: rec / arr.length, ns: Number(q1 - q0) / arr.length };
}

const idx = buildIndex(keys);
console.log("=== 1M external memory: exact + persistence + checksum ===");
console.log(`T=${T} d=${d} index=${SIZE} insert=${idx.insertNs.toFixed(0)} ns/item`);
const old = [], recent = [], random = [];
for (let i = 0; i < 500; i++) old.push(i);
for (let i = T - 500; i < T; i++) recent.push(i);
const rr = mulberry32(7);
for (let i = 0; i < 500; i++) random.push(Math.floor(rr() * T));
const qOld = measure(t => exactQuery(keys, idx.table, t), old);
const qRecent = measure(t => exactQuery(keys, idx.table, t), recent);
const qRandom = measure(t => exactQuery(keys, idx.table, t), random);
console.log(`exact old/recent/random recall=${qOld.recall.toFixed(3)}/${qRecent.recall.toFixed(3)}/${qRandom.recall.toFixed(3)}; query=${qOld.ns.toFixed(0)}/${qRecent.ns.toFixed(0)}/${qRandom.ns.toFixed(0)} ns`);

// persist: header + keys + vals + sha256
const payloadBytes = 2 * T * d * 8;
const header = Buffer.alloc(16);
header.write("UPM1", 0); header.writeUInt32LE(T, 4); header.writeUInt32LE(d, 8);
const buf = Buffer.allocUnsafe(16 + payloadBytes + 32);
header.copy(buf, 0);
Buffer.from(keys.buffer, keys.byteOffset, keys.byteLength).copy(buf, 16);
Buffer.from(vals.buffer, vals.byteOffset, vals.byteLength).copy(buf, 16 + T * d * 8);
const hash = crypto.createHash("sha256").update(buf.subarray(0, 16 + payloadBytes)).digest();
hash.copy(buf, 16 + payloadBytes);
const path = "D:/研究/tmp/infinite_1m.bin";
const w0 = process.hrtime.bigint();
fs.writeFileSync(path, buf);
const w1 = process.hrtime.bigint();
console.log(`wrote ${(buf.length / 1e6).toFixed(1)} MB in ${(Number(w1 - w0) / 1e9).toFixed(2)} s`);

// reload + verify
const r0 = process.hrtime.bigint();
const raw = fs.readFileSync(path);
const r1 = process.hrtime.bigint();
const magic = raw.toString("utf8", 0, 4);
const T2 = raw.readUInt32LE(4), d2 = raw.readUInt32LE(8);
const payloadEnd = 16 + 2 * T2 * d2 * 8;
const stored = raw.subarray(payloadEnd, payloadEnd + 32);
const calc = crypto.createHash("sha256").update(raw.subarray(0, payloadEnd)).digest();
const ok = magic === "UPM1" && T2 === T && d2 === d && stored.equals(calc);
console.log(`reload ${(raw.length / 1e6).toFixed(1)} MB in ${(Number(r1 - r0) / 1e9).toFixed(2)} s; checksum=${ok ? "OK" : "MISMATCH"}`);
const keys2 = new Float64Array(T * d), vals2 = new Float64Array(T * d);
Buffer.from(keys2.buffer).set(raw.subarray(16, 16 + T * d * 8));
Buffer.from(vals2.buffer).set(raw.subarray(16 + T * d * 8, payloadEnd));
const idx2 = buildIndex(keys2);
const q2 = measure(t => exactQuery(keys2, idx2.table, t), old);
console.log(`reloaded exact old recall=${q2.recall.toFixed(3)}; query=${q2.ns.toFixed(0)} ns`);

// corrupt one byte and verify detection
const bad = Buffer.from(raw);
bad[16 + 12345] ^= 0xff;
const badPath = "D:/研究/tmp/infinite_1m_bad.bin";
fs.writeFileSync(badPath, bad);
const badRaw = fs.readFileSync(badPath);
const badStored = badRaw.subarray(payloadEnd, payloadEnd + 32);
const badCalc = crypto.createHash("sha256").update(badRaw.subarray(0, payloadEnd)).digest();
console.log(`corrupted-byte checksum=${badStored.equals(badCalc) ? "NOT DETECTED" : "DETECTED"}`);

// cleanup
fs.unlinkSync(path); fs.unlinkSync(badPath);
console.log(`hot compressed state ${d * d * 8} bytes; external ${(buf.length / 1e6).toFixed(1)} MB; files cleaned`);
