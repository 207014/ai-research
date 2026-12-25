// Non-Python verification: two-part MDL growth with exact sparse lookup.
// Node.js only. No external deps.

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const V = 16, T = 4000, alpha = 0.5;
function unigram(seq) {
  const c = new Float64Array(V);
  for (const x of seq) c[x]++;
  return c;
}
function nllUnigram(seq, c) {
  const total = seq.length + alpha * V;
  let nll = 0;
  for (const x of seq) nll -= Math.log((c[x] + alpha) / total);
  return nll / Math.LN2;
}
function modelBitsUnigram(c) {
  return V * Math.ceil(Math.log2(c.reduce((a, b) => a + b, 0) + 1));
}
function evaluate(seq, maxM) {
  const uni = unigram(seq), fallbackBits = nllUnigram(seq, uni), uniModel = modelBitsUnigram(uni);
  const counts = Array.from({ length: V }, () => new Float64Array(V));
  const freq = new Float64Array(V);
  for (let t = 1; t < seq.length; t++) { counts[seq[t - 1]][seq[t]]++; freq[seq[t - 1]]++; }
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => freq[b] - freq[a]);
  const rows = [];
  for (let m = 0; m <= maxM; m++) {
    const selected = new Set(order.slice(0, m));
    let dataBits = 0;
    for (let t = 1; t < seq.length; t++) {
      const prev = seq[t - 1], x = seq[t];
      if (selected.has(prev) && freq[prev] > 0) {
        const denom = freq[prev] + alpha * V;
        dataBits -= Math.log((counts[prev][x] + alpha) / denom) / Math.LN2;
      } else {
        const denom = seq.length + alpha * V;
        dataBits -= Math.log((uni[x] + alpha) / denom) / Math.LN2;
      }
    }
    const tableBits = m * (Math.ceil(Math.log2(V)) + V * Math.ceil(Math.log2(T + 1)));
    const total = uniModel + tableBits + dataBits;
    rows.push({ m, total, dataBits, tableBits });
  }
  return { baseline: rows[0].total, rows };
}
function structured() {
  const rng = mulberry32(31), seq = [];
  const next = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0];
  let x = 0;
  for (let t = 0; t < T; t++) { seq.push(x); x = rng() < 0.85 ? next[(x + 1) % V] : Math.floor(rng() * V); }
  return seq;
}
function random() {
  const rng = mulberry32(32), seq = [];
  for (let t = 0; t < T; t++) seq.push(Math.floor(rng() * V));
  return seq;
}
console.log("=== two-part MDL growth ===");
for (const [name, seq] of [["structured", structured()], ["random", random()]]) {
  const { baseline, rows } = evaluate(seq, V);
  const best = rows.reduce((a, b) => b.total < a.total ? b : a);
  console.log(`${name}: baseline=${baseline.toFixed(1)} bits, best M=${best.m}, total=${best.total.toFixed(1)} bits, gain=${(baseline - best.total).toFixed(1)} bits`);
  console.log(rows.map(r => `M${r.m}:${r.total.toFixed(0)}`).join(" "));
  if (name === "structured" && !(best.m > 0 && best.total < baseline)) throw new Error("structured MDL growth rejected");
  if (name === "random" && best.total < baseline - 1e-8) throw new Error("random MDL overfit accepted");
}
console.log("conclusion: exact sparse memory grows only when marginal likelihood gain pays its explicit table/index description length; random data is rejected.");
