// Non-Python verification: 10M sharded Reed-Solomon (4,4) recovery of all 4 lost shards per group.
// GF(256), 2x storage. Node.js only. No external deps.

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
const dir = "D:/研究/tmp/rs10";
fs.mkdirSync(dir, { recursive: true });
const dataBufs = [];
const w0 = process.hrtime.bigint();
for (let s = 0; s < S; s++) {
  const b = makeDataShard(s); dataBufs.push(b); fs.writeFileSync(`${dir}/data_${s}.bin`, b);
}
const c1 = [1, 2, 4, 8], c2 = [1, 4, 16, 64], c3 = [1, 8, 64, EXP[9]];
const p0s = [], p1s = [], p2s = [], p3s = [];
for (let g = 0; g < S / G; g++) {
  const p0 = Buffer.allocUnsafe(len), p1 = Buffer.allocUnsafe(len), p2 = Buffer.allocUnsafe(len), p3 = Buffer.allocUnsafe(len);
  const base = g * G;
  for (let i = 0; i < len; i++) {
    const d0 = dataBufs[base][i], d1 = dataBufs[base + 1][i], d2 = dataBufs[base + 2][i], d3 = dataBufs[base + 3][i];
    p0[i] = d0 ^ d1 ^ d2 ^ d3;
    p1[i] = gfMul(c1[0], d0) ^ gfMul(c1[1], d1) ^ gfMul(c1[2], d2) ^ gfMul(c1[3], d3);
    p2[i] = gfMul(c2[0], d0) ^ gfMul(c2[1], d1) ^ gfMul(c2[2], d2) ^ gfMul(c2[3], d3);
    p3[i] = gfMul(c3[0], d0) ^ gfMul(c3[1], d1) ^ gfMul(c3[2], d2) ^ gfMul(c3[3], d3);
  }
  p0s.push(p0); p1s.push(p1); p2s.push(p2); p3s.push(p3);
  fs.writeFileSync(`${dir}/p0_${g}.bin`, p0);
  fs.writeFileSync(`${dir}/p1_${g}.bin`, p1);
  fs.writeFileSync(`${dir}/p2_${g}.bin`, p2);
  fs.writeFileSync(`${dir}/p3_${g}.bin`, p3);
}
const w1 = process.hrtime.bigint();
console.log(`=== 10M Reed-Solomon (4,4): 2x storage ===`);
console.log(`shard=${(len / 1e6).toFixed(0)}MB x ${S} data + ${p0s.length * 4} parity = ${((S + p0s.length * 4) * len / 1e6).toFixed(0)}MB; write=${(Number(w1 - w0) / 1e9).toFixed(2)}s`);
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
    const d0 = dataBufs[base][i], d1 = dataBufs[base + 1][i], d2 = dataBufs[base + 2][i], d3 = dataBufs[base + 3][i];
    const a = d0 ^ d1 ^ d2 ^ d3;
    const b = gfMul(1, d0) ^ gfMul(2, d1) ^ gfMul(4, d2) ^ gfMul(8, d3);
    const c = gfMul(1, d0) ^ gfMul(4, d1) ^ gfMul(16, d2) ^ gfMul(64, d3);
    const e = gfMul(c3[0], d0) ^ gfMul(c3[1], d1) ^ gfMul(c3[2], d2) ^ gfMul(c3[3], d3);
    if (a !== p0s[g][i] || b !== p1s[g][i] || c !== p2s[g][i] || e !== p3s[g][i]) { pok = false; break; }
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

function gfInvMat4(A) {
  const M = [];
  for (let i = 0; i < 4; i++) M.push([A[i][0], A[i][1], A[i][2], A[i][3], i === 0 ? 1 : 0, i === 1 ? 1 : 0, i === 2 ? 1 : 0, i === 3 ? 1 : 0]);
  for (let col = 0; col < 4; col++) {
    let piv = col;
    while (piv < 4 && M[piv][col] === 0) piv++;
    if (piv === 4) throw new Error("singular");
    if (piv !== col) { const t = M[col]; M[col] = M[piv]; M[piv] = t; }
    const inv = gfInv(M[col][col]);
    for (let j = 0; j < 8; j++) M[col][j] = gfMul(M[col][j], inv);
    for (let r = 0; r < 4; r++) {
      if (r === col) continue;
      const f = M[r][col];
      if (f === 0) continue;
      for (let j = 0; j < 8; j++) M[r][j] ^= gfMul(f, M[col][j]);
    }
  }
  return [M[0].slice(4), M[1].slice(4), M[2].slice(4), M[3].slice(4)];
}
function recoverQuad(g, a, b, c, e) {
  const base = g * G;
  const survivors = [base, base + 1, base + 2, base + 3].filter(x => x !== a && x !== b && x !== c && x !== e);
  const A = [
    [1, 1, 1, 1],
    [c1[a - base], c1[b - base], c1[c - base], c1[e - base]],
    [c2[a - base], c2[b - base], c2[c - base], c2[e - base]],
    [c3[a - base], c3[b - base], c3[c - base], c3[e - base]]
  ];
  const inv = gfInvMat4(A);
  const bufs = [Buffer.allocUnsafe(len), Buffer.allocUnsafe(len), Buffer.allocUnsafe(len), Buffer.allocUnsafe(len)];
  for (let i = 0; i < len; i++) {
    let S0 = p0s[g][i], S1 = p1s[g][i], S2 = p2s[g][i], S3 = p3s[g][i];
    for (const s of survivors) {
      const x = dataBufs[s][i];
      S0 ^= x;
      S1 ^= gfMul(c1[s - base], x);
      S2 ^= gfMul(c2[s - base], x);
      S3 ^= gfMul(c3[s - base], x);
    }
    const S = [S0, S1, S2, S3];
    for (let r = 0; r < 4; r++) {
      let acc = 0;
      for (let q = 0; q < 4; q++) acc ^= gfMul(inv[r][q], S[q]);
      bufs[r][i] = acc;
    }
  }
  return bufs;
}
// two groups, each losing all 4 data shards
const losses = [[0, 1, 2, 3], [4, 5, 6, 7]];
let recovered = 0;
for (const [a, b, c, e] of losses) {
  const g = Math.floor(a / G);
  const det = [a, b, c, e].every(x => { const bad = Buffer.from(dataBufs[x]); bad[100] ^= 0xff; return !verifyData(bad); });
  const rec = recoverQuad(g, a, b, c, e);
  const match = rec.every((buf, idx) => buf.equals(dataBufs[[a, b, c, e][idx]]));
  const ok = rec.every(buf => verifyData(buf));
  [a, b, c, e].forEach((s, idx) => {
    const v = new Float64Array(n * d);
    Buffer.from(v.buffer).set(rec[idx].subarray(16 + n * d * 8, 16 + payload));
    parsed[s] = { v };
  });
  if (det && match && ok) recovered++;
  console.log(`group ${g} lost ${a},${b},${c},${e}: detected=${det}, match=${match}, checksum=${ok ? "OK" : "FAIL"}`);
}
console.log(`groups with 4 losses=${losses.length}, recovered=${recovered}`);
const rq = measure(old);
console.log(`after RS(4,4) recovery exact old=${rq.recall.toFixed(3)}`);
for (let s = 0; s < S; s++) fs.unlinkSync(`${dir}/data_${s}.bin`);
for (let g = 0; g < S / G; g++) { fs.unlinkSync(`${dir}/p0_${g}.bin`); fs.unlinkSync(`${dir}/p1_${g}.bin`); fs.unlinkSync(`${dir}/p2_${g}.bin`); fs.unlinkSync(`${dir}/p3_${g}.bin`); }
fs.rmdirSync(dir);
console.log(`hot compressed state ${d * d * 8} bytes; storage 2x; files cleaned`);
