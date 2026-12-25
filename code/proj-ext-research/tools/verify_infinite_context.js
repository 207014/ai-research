// Non-Python verification: infinite-context via external store + index vs window/compressed.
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
function normalize(v) {
  let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) + 1e-12;
  const o = new Float64Array(v.length); for (let i = 0; i < v.length; i++) o[i] = v[i] / s;
  return o;
}
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function cosine(a, b) { return dot(normalize(a), normalize(b)); }

const T = 50000, d = 32, W = 1000;
const rng = randnGen(mulberry32(20261125));
const K = new Array(T), Vv = new Array(T);
for (let t = 0; t < T; t++) {
  const k = new Float64Array(d), v = new Float64Array(d);
  for (let i = 0; i < d; i++) { k[i] = rng(); v[i] = rng(); }
  K[t] = normalize(k); Vv[t] = normalize(v);
}
// External store: exact key-indexed memory (unbounded).
const external = new Map();
for (let t = 0; t < T; t++) external.set(K[t].join(","), Vv[t]);
// Window: last W items.
const window = [];
// Compressed: S = sum v k^T (d x d).
const S = new Float64Array(d * d);
for (let t = 0; t < T; t++) {
  window.push(t); if (window.length > W) window.shift();
  const k = K[t], v = Vv[t];
  for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) S[a * d + b] += v[a] * k[b];
}
function recallExternal(t) { const v = external.get(K[t].join(",")); return v ? cosine(v, Vv[t]) : 0; }
function recallWindow(t) {
  for (let i = window.length - 1; i >= 0; i--) if (window[i] === t) return 1;
  return 0;
}
function recallCompressed(t) {
  const y = new Float64Array(d);
  for (let a = 0; a < d; a++) { let s = 0; for (let b = 0; b < d; b++) s += S[a * d + b] * K[t][b]; y[a] = s; }
  return cosine(y, Vv[t]);
}
const old = [], recent = [], random = [];
for (let i = 0; i < 100; i++) old.push(i);
for (let i = T - 100; i < T; i++) recent.push(i);
const rr = mulberry32(7);
for (let i = 0; i < 100; i++) random.push(Math.floor(rr() * T));
function mean(fn, arr) { let s = 0; for (const t of arr) s += fn(t); return s / arr.length; }
console.log("=== Infinite-context recall: external store vs window vs compressed ===");
console.log(`T=${T} d=${d} window=${W}`);
console.log("query\t external\twindow\tcompressed");
for (const [name, arr] of [["old", old], ["recent", recent], ["random", random]]) {
  console.log(`${name}\t${mean(recallExternal, arr).toFixed(3)}\t${mean(recallWindow, arr).toFixed(3)}\t${mean(recallCompressed, arr).toFixed(3)}`);
}
let bytes = 0;
for (let t = 0; t < T; t++) bytes += 2 * d * 8;
console.log(`external storage ~${(bytes / 1e6).toFixed(1)} MB (grows O(T)); hot compressed state ${d * d * 8} bytes (constant)`);
