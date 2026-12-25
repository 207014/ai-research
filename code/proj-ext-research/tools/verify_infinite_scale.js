// Non-Python verification: 500k-item external memory with open-addressing hash index.
// Exact recall, query latency, storage; vs window and compressed state.
// Node.js only. No external deps.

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
function dotv(a, ao, b, bo, d) { let s = 0; for (let i = 0; i < d; i++) s += a[ao + i] * b[bo + i]; return s; }
function cosineOff(a, ao, b, bo, d) { return dotv(a, ao, b, bo, d); }

const T = 500000, d = 32, W = 1000;
const rng = randnGen(mulberry32(20261125));
const keys = new Float64Array(T * d), vals = new Float64Array(T * d);
for (let t = 0; t < T; t++) {
  const off = t * d;
  for (let i = 0; i < d; i++) { keys[off + i] = rng(); vals[off + i] = rng(); }
  normalize(keys, off, d); normalize(vals, off, d);
}

// open-addressing hash index
const SIZE = 1 << 20;
const table = new Int32Array(SIZE).fill(-1);
function hashKey(off) {
  let h = 2166136261;
  for (let i = 0; i < d; i++) { h ^= Math.round(keys[off + i] * 1e7); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function keyEq(offA, offB) {
  for (let i = 0; i < d; i++) if (keys[offA + i] !== keys[offB + i]) return false;
  return true;
}
const t0 = process.hrtime.bigint();
for (let t = 0; t < T; t++) {
  const off = t * d;
  let pos = hashKey(off) & (SIZE - 1);
  while (table[pos] !== -1 && !keyEq(off, table[pos] * d)) pos = (pos + 1) & (SIZE - 1);
  table[pos] = t;
}
const t1 = process.hrtime.bigint();
const insertNs = Number(t1 - t0) / T;

function exactQuery(t) {
  const off = t * d;
  let pos = hashKey(off) & (SIZE - 1);
  while (table[pos] !== -1) {
    if (keyEq(off, table[pos] * d)) return table[pos] === t ? 1 : 0;
    pos = (pos + 1) & (SIZE - 1);
  }
  return 0;
}
// window: last W indices
const winSet = new Set();
for (let t = T - W; t < T; t++) winSet.add(t);

// compressed state S = sum v k^T
const S = new Float64Array(d * d);
for (let t = 0; t < T; t++) {
  const off = t * d;
  for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) S[a * d + b] += vals[off + a] * keys[off + b];
}
function compressedRecall(t) {
  const off = t * d, y = new Float64Array(d);
  for (let a = 0; a < d; a++) { let s = 0; for (let b = 0; b < d; b++) s += S[a * d + b] * keys[off + b]; y[a] = s; }
  let ny = 0; for (let a = 0; a < d; a++) ny += y[a] * y[a];
  ny = Math.sqrt(ny) + 1e-12;
  return dotv(y, 0, vals, off, d) / ny;
}

const old = [], recent = [], random = [];
for (let i = 0; i < 500; i++) old.push(i);
for (let i = T - 500; i < T; i++) recent.push(i);
const rr = mulberry32(7);
for (let i = 0; i < 500; i++) random.push(Math.floor(rr() * T));
function measure(fn, arr) {
  const q0 = process.hrtime.bigint();
  let rec = 0;
  for (const t of arr) rec += fn(t);
  const q1 = process.hrtime.bigint();
  return { recall: rec / arr.length, ns: Number(q1 - q0) / arr.length };
}
const exact = { old: measure(exactQuery, old), recent: measure(exactQuery, recent), random: measure(exactQuery, random) };
const win = {
  old: measure(t => winSet.has(t) ? 1 : 0, old),
  recent: measure(t => winSet.has(t) ? 1 : 0, recent),
  random: measure(t => winSet.has(t) ? 1 : 0, random),
};
const comp = { old: measure(compressedRecall, old), recent: measure(compressedRecall, recent), random: measure(compressedRecall, random) };
console.log("=== Infinite-context at 500k: external hash vs window vs compressed ===");
console.log(`T=${T} d=${d} window=${W}`);
console.log("query\texact_recall\texact_ns\twindow_recall\twindow_ns\tcompressed_recall\tcompressed_ns");
for (const name of ["old", "recent", "random"]) {
  console.log(`${name}\t${exact[name].recall.toFixed(3)}\t${exact[name].ns.toFixed(0)}\t${win[name].recall.toFixed(3)}\t${win[name].ns.toFixed(0)}\t${comp[name].recall.toFixed(3)}\t${comp[name].ns.toFixed(0)}`);
}
const bytes = 2 * T * d * 8 + table.byteLength + S.byteLength;
console.log(`external storage ~${(bytes / 1e6).toFixed(1)} MB (O(T)); hot compressed state ${S.byteLength} bytes; insert ${insertNs.toFixed(0)} ns/item (hash=${(insertNs/1000).toFixed(2)} us)`);
