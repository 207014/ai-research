// Non-Python verification: 5M sharded store with (4,1) XOR parity recovery (1.25x storage).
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
const T = 10_000_000, d = 8, S = 32, G = 4;
const n = T / S;
const rng = randnGen(mulberry32(20261125));
const keys = new Float64Array(T * d), vals = new Float64Array(T * d);
for (let t = 0; t < T; t++) {
  const off = t * d;
  for (let i = 0; i < d; i++) { keys[off + i] = rng(); vals[off + i] = rng(); }
  normalize(keys, off, d); normalize(vals, off, d);
}
const payload = 2 * n * d * 8;
const len = 16 + payload + 32;
function makeDataShard(s) {
  const k = new Float64Array(n * d), v = new Float64Array(n * d);
  for (let i = 0; i < n; i++) {
    const t = i * S + s;
    k.set(keys.subarray(t * d, t * d + d), i * d);
    v.set(vals.subarray(t * d, t * d + d), i * d);
  }
  const buf = Buffer.allocUnsafe(len);
  buf.write("UPE1", 0); buf.writeUInt32LE(n, 4); buf.writeUInt32LE(d, 8);
  Buffer.from(k.buffer, k.byteOffset, k.byteLength).copy(buf, 16);
  Buffer.from(v.buffer, v.byteOffset, v.byteLength).copy(buf, 16 + n * d * 8);
  const h = crypto.createHash("sha256").update(buf.subarray(0, 16 + payload)).digest();
  h.copy(buf, 16 + payload);
  return buf;
}
const dir = "D:/研究/tmp/ecc10";
fs.mkdirSync(dir, { recursive: true });
const dataBufs = [];
const w0 = process.hrtime.bigint();
for (let s = 0; s < S; s++) {
  const buf = makeDataShard(s);
  dataBufs.push(buf);
  fs.writeFileSync(`${dir}/data_${s}.bin`, buf);
}
const parities = [];
for (let g = 0; g < S / G; g++) {
  const p = Buffer.allocUnsafe(len);
  const base = g * G;
  for (let i = 0; i < len; i++) p[i] = dataBufs[base][i] ^ dataBufs[base + 1][i] ^ dataBufs[base + 2][i] ^ dataBufs[base + 3][i];
  parities.push(p);
  fs.writeFileSync(`${dir}/parity_${g}.bin`, p);
}
const w1 = process.hrtime.bigint();
console.log(`=== 10M sharded XOR ECC (4 data + 1 parity) ===`);
console.log(`shard=${(len / 1e6).toFixed(0)} MB x ${S} data + ${parities.length} parity = ${((S + parities.length) * len / 1e6).toFixed(0)} MB (1.25x); write=${(Number(w1 - w0) / 1e9).toFixed(2)} s`);
function verifyData(buf) {
  const cnt = buf.readUInt32LE(4), dd = buf.readUInt32LE(8);
  const pl = 2 * cnt * dd * 8;
  const stored = buf.subarray(16 + pl, 16 + pl + 32);
  const calc = crypto.createHash("sha256").update(buf.subarray(0, 16 + pl)).digest();
  return stored.equals(calc);
}
const parsed = [];
for (let s = 0; s < S; s++) {
  const b = fs.readFileSync(`${dir}/data_${s}.bin`);
  if (!verifyData(b)) throw new Error(`data shard ${s} bad`);
  const k = new Float64Array(n * d), v = new Float64Array(n * d);
  Buffer.from(k.buffer).set(b.subarray(16, 16 + n * d * 8));
  Buffer.from(v.buffer).set(b.subarray(16 + n * d * 8, 16 + payload));
  parsed.push({ v });
}
// verify parity
let parityOk = true;
for (let g = 0; g < S / G; g++) {
  const p = fs.readFileSync(`${dir}/parity_${g}.bin`); const base = g * G;
  for (let i = 0; i < len; i++) if (p[i] !== (dataBufs[base][i] ^ dataBufs[base + 1][i] ^ dataBufs[base + 2][i] ^ dataBufs[base + 3][i])) { parityOk = false; break; }
}
console.log(`data checksums ALL OK; parity checks=${parityOk ? "OK" : "FAIL"}`);
function query(t) {
  const s = t % S, i = Math.floor(t / S);
  for (let q = 0; q < d; q++) if (parsed[s].v[i * d + q] !== vals[t * d + q]) return 0;
  return 1;
}
function measure(arr) { const t0 = process.hrtime.bigint(); let r = 0; for (const t of arr) r += query(t); return { recall: r / arr.length, ns: Number(process.hrtime.bigint() - t0) / arr.length }; }
const old = [], recent = [], random = [];
for (let i = 0; i < 500; i++) old.push(i);
for (let i = T - 500; i < T; i++) recent.push(i);
const rr = mulberry32(7);
for (let i = 0; i < 500; i++) random.push(Math.floor(rr() * T));
const qo = measure(old), qr = measure(recent), qx = measure(random);
console.log(`exact old/recent/random=${qo.recall.toFixed(3)}/${qr.recall.toFixed(3)}/${qx.recall.toFixed(3)}; query=${qo.ns.toFixed(0)}/${qr.ns.toFixed(0)}/${qx.ns.toFixed(0)} ns`);
// simultaneous single-shard failures in 4 different parity groups
const badShards = [3, 11, 19, 27];
let recovered = 0;
for (const s of badShards) {
  const bad = Buffer.from(dataBufs[s]); bad[100] ^= 0xff;
  const detected = !verifyData(bad);
  const g = Math.floor(s / G);
  const rec = Buffer.allocUnsafe(len);
  rec.set(parities[g]);
  for (let j = 0; j < G; j++) {
    const ds = g * G + j;
    if (ds !== s) for (let i = 0; i < len; i++) rec[i] ^= dataBufs[ds][i];
  }
  const match = rec.equals(dataBufs[s]);
  const ok = verifyData(rec);
  const k = new Float64Array(n * d), v = new Float64Array(n * d);
  Buffer.from(k.buffer).set(rec.subarray(16, 16 + n * d * 8));
  Buffer.from(v.buffer).set(rec.subarray(16 + n * d * 8, 16 + payload));
  parsed[s] = { v };
  if (detected && match && ok) recovered++;
  console.log(`shard ${s}: detected=${detected}, match=${match}, checksum=${ok ? "OK" : "FAIL"}`);
}
console.log(`simultaneous failures=${badShards.length}, recovered=${recovered}`);
const recQ = measure(old);
console.log(`after multi-shard XOR recovery exact old=${recQ.recall.toFixed(3)}`);
for (let s = 0; s < S; s++) fs.unlinkSync(`${dir}/data_${s}.bin`);
for (let g = 0; g < S / G; g++) fs.unlinkSync(`${dir}/parity_${g}.bin`);
fs.rmdirSync(dir);
console.log(`hot compressed state ${d * d * 8} bytes; storage 1.25x; files cleaned`);
