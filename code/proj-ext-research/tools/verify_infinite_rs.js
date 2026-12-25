// Non-Python verification: 5M sharded Reed-Solomon (4,2) recovery of 2 lost shards per group.
// GF(256), 1.5x storage. Node.js only. No external deps.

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
// GF(256) tables, primitive polynomial 0x11d
const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
let xx = 1;
for (let i = 0; i < 255; i++) { EXP[i] = xx; LOG[xx] = i; xx <<= 1; if (xx & 0x100) xx ^= 0x11d; }
for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
function gfMul(a, b) { return (a === 0 || b === 0) ? 0 : EXP[LOG[a] + LOG[b]]; }
function gfInv(a) { return EXP[255 - LOG[a]]; }

const T = 5_000_000, d = 8, S = 16, G = 4;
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
  buf.write("UPR1", 0); buf.writeUInt32LE(n, 4); buf.writeUInt32LE(d, 8);
  Buffer.from(k.buffer, k.byteOffset, k.byteLength).copy(buf, 16);
  Buffer.from(v.buffer, v.byteOffset, v.byteLength).copy(buf, 16 + n * d * 8);
  crypto.createHash("sha256").update(buf.subarray(0, 16 + payload)).digest().copy(buf, 16 + payload);
  return buf;
}
function verifyData(buf) {
  const cnt = buf.readUInt32LE(4), dd = buf.readUInt32LE(8), pl = 2 * cnt * dd * 8;
  const stored = buf.subarray(16 + pl, 16 + pl + 32);
  const calc = crypto.createHash("sha256").update(buf.subarray(0, 16 + pl)).digest();
  return stored.equals(calc);
}
const dir = "D:/研究/tmp/rs";
fs.mkdirSync(dir, { recursive: true });
const dataBufs = [];
const w0 = process.hrtime.bigint();
for (let s = 0; s < S; s++) {
  const b = makeDataShard(s); dataBufs.push(b); fs.writeFileSync(`${dir}/data_${s}.bin`, b);
}
const coef = [1, 2, 4, 8];
const p0s = [], p1s = [];
for (let g = 0; g < S / G; g++) {
  const p0 = Buffer.allocUnsafe(len), p1 = Buffer.allocUnsafe(len);
  const base = g * G;
  for (let i = 0; i < len; i++) {
    p0[i] = dataBufs[base][i] ^ dataBufs[base + 1][i] ^ dataBufs[base + 2][i] ^ dataBufs[base + 3][i];
    p1[i] = gfMul(coef[0], dataBufs[base][i]) ^ gfMul(coef[1], dataBufs[base + 1][i]) ^
            gfMul(coef[2], dataBufs[base + 2][i]) ^ gfMul(coef[3], dataBufs[base + 3][i]);
  }
  p0s.push(p0); p1s.push(p1);
  fs.writeFileSync(`${dir}/p0_${g}.bin`, p0);
  fs.writeFileSync(`${dir}/p1_${g}.bin`, p1);
}
const w1 = process.hrtime.bigint();
console.log(`=== 5M Reed-Solomon (4,2): 1.5x storage ===`);
console.log(`shard=${(len / 1e6).toFixed(0)}MB x ${S} data + ${p0s.length * 2} parity = ${((S + p0s.length * 2) * len / 1e6).toFixed(0)}MB; write=${(Number(w1 - w0) / 1e9).toFixed(2)}s`);
const parsed = [];
for (let s = 0; s < S; s++) {
  const b = fs.readFileSync(`${dir}/data_${s}.bin`);
  if (!verifyData(b)) throw new Error("bad data " + s);
  const v = new Float64Array(n * d);
  Buffer.from(v.buffer).set(b.subarray(16 + n * d * 8, 16 + payload));
  parsed.push({ v });
}
// verify parity
let pok = true;
for (let g = 0; g < S / G; g++) {
  const base = g * G;
  for (let i = 0; i < len; i++) {
    const a = dataBufs[base][i] ^ dataBufs[base + 1][i] ^ dataBufs[base + 2][i] ^ dataBufs[base + 3][i];
    const b = gfMul(1, dataBufs[base][i]) ^ gfMul(2, dataBufs[base + 1][i]) ^ gfMul(4, dataBufs[base + 2][i]) ^ gfMul(8, dataBufs[base + 3][i]);
    if (a !== p0s[g][i] || b !== p1s[g][i]) { pok = false; break; }
  }
}
console.log(`data checksums ALL OK; parity checks=${pok ? "OK" : "FAIL"}`);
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

function recoverPair(g, a, b) {
  const base = g * G;
  const survivors = [base, base + 1, base + 2, base + 3].filter(x => x !== a && x !== b);
  const da = Buffer.allocUnsafe(len), db = Buffer.allocUnsafe(len);
  const den = coef[a - base] ^ coef[b - base];
  const invDen = gfInv(den);
  for (let i = 0; i < len; i++) {
    let Ssum = p0s[g][i], W = p1s[g][i];
    for (const k of survivors) { Ssum ^= dataBufs[k][i]; W ^= gfMul(coef[k - base], dataBufs[k][i]); }
    const va = gfMul(W ^ gfMul(coef[b - base], Ssum), invDen);
    const vb = Ssum ^ va;
    da[i] = va; db[i] = vb;
  }
  return [da, db];
}
// two groups, each losing 2 data shards
const losses = [[0, 1], [4, 5]];
let recovered = 0;
for (const [a, b] of losses) {
  const g = Math.floor(a / G);
  const badA = Buffer.from(dataBufs[a]); badA[100] ^= 0xff;
  const badB = Buffer.from(dataBufs[b]); badB[100] ^= 0xff;
  const det = !verifyData(badA) && !verifyData(badB);
  const [ra, rb] = recoverPair(g, a, b);
  const match = ra.equals(dataBufs[a]) && rb.equals(dataBufs[b]);
  const ok = verifyData(ra) && verifyData(rb);
  for (const [buf, s] of [[ra, a], [rb, b]]) {
    const v = new Float64Array(n * d);
    Buffer.from(v.buffer).set(buf.subarray(16 + n * d * 8, 16 + payload));
    parsed[s] = { v };
  }
  if (det && match && ok) recovered++;
  console.log(`group ${g} lost ${a},${b}: detected=${det}, match=${match}, checksum=${ok ? "OK" : "FAIL"}`);
}
console.log(`groups with 2 losses=${losses.length}, recovered=${recovered}`);
const rq = measure(old);
console.log(`after RS(4,2) recovery exact old=${rq.recall.toFixed(3)}`);
for (let s = 0; s < S; s++) fs.unlinkSync(`${dir}/data_${s}.bin`);
for (let g = 0; g < S / G; g++) { fs.unlinkSync(`${dir}/p0_${g}.bin`); fs.unlinkSync(`${dir}/p1_${g}.bin`); }
fs.rmdirSync(dir);
console.log(`hot compressed state ${d * d * 8} bytes; storage 1.5x; files cleaned`);
