// Non-Python verification: exact Nested Learning Eq98/99/113 mapping and Eq116 sign audit.
// Node.js only. No external deps.

function matmul(A, B) {
  const n = A.length, m = B[0].length, k = B.length;
  const C = Array.from({ length: n }, () => Array(m).fill(0));
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    let s = 0; for (let q = 0; q < k; q++) s += A[i][q] * B[q][j];
    C[i][j] = s;
  }
  return C;
}
function outer(a, b) { return a.map(x => b.map(y => x * y)); }
function add(A, B, sign = 1) { return A.map((r, i) => r.map((x, j) => x + sign * B[i][j])); }
function scale(A, s) { return A.map(r => r.map(x => x * s)); }
function eye(n) { return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => i === j ? 1 : 0)); }
function inv(A) {
  const n = A.length, M = A.map((r, i) => [...r, ...eye(n)[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; while (p < n && Math.abs(M[p][c]) < 1e-12) p++;
    if (p === n) throw new Error("singular");
    [M[c], M[p]] = [M[p], M[c]];
    const z = M[c][c]; for (let j = 0; j < 2 * n; j++) M[c][j] /= z;
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = M[r][c]; for (let j = 0; j < 2 * n; j++) M[r][j] -= f * M[c][j];
    }
  }
  return M.map(r => r.slice(n));
}
function mv(A, x) { return A.map(r => r.reduce((s, v, j) => s + v * x[j], 0)); }
function norm(A) { return Math.sqrt(A.flat().reduce((s, x) => s + x * x, 0)); }
function objective(W, W0, x, u, eta) {
  const e = mv(W, x).map((v, i) => v - u[i]);
  return 0.5 * e.reduce((s, v) => s + v * v, 0) + 0.5 / eta * norm(add(W, W0, -1)) ** 2;
}

const W0 = [[0.2, -0.1, 0.3, 0.0], [0.1, 0.4, -0.2, 0.2], [-0.3, 0.0, 0.1, 0.5], [0.4, 0.2, 0.1, -0.1]];
const x = [0.5, -0.25, 0.75, 0.1];
const u = [0.3, -0.2, 0.4, 0.1];
const eta = 0.7;
const wx = mv(W0, x);
const gradY = wx.map((v, i) => v - u[i]);
const lam = x.reduce((s, v) => s + v * v, 0);
const correct = add(W0, scale(outer(u.map((v, i) => v - wx[i]), x), 1 / (lam + 1 / eta)));
const A = add(outer(x, x), scale(eye(4), eta));
const paper116 = matmul(add(outer(gradY, x), scale(W0, eta)), inv(A));
function kkt(W) {
  const e = mv(W, x).map((v, i) => v - u[i]);
  return norm(add(outer(e, x), scale(add(W, W0, -1), 1 / eta)));
}
console.log("=== Nested Learning exact mapping / source equation audit ===");
console.log(`Eq113 objective: W0=${objective(W0, W0, x, u, eta).toFixed(6)} correct=${objective(correct, W0, x, u, eta).toFixed(6)} paperEq116=${objective(paper116, W0, x, u, eta).toFixed(6)}`);
console.log(`KKT residual: correct=${kkt(correct).toExponential(3)} paperEq116=${kkt(paper116).toExponential(3)}`);
console.log(`W error correct vs paperEq116=${norm(add(correct, paper116, -1)).toExponential(3)}`);

const scalarW = 2, scalarX = 1, scalarU = 3, scalarEta = 0.5;
const scalarGrad = scalarW * scalarX - scalarU, scalarCorrect = scalarW + scalarEta * (scalarU - scalarW * scalarX) / (scalarX * scalarX + scalarEta);
const eq114Residual = (scalarCorrect * scalarX - scalarGrad) * scalarX + (scalarCorrect - scalarW) / scalarEta;
const correct114Residual = (scalarCorrect * scalarX - scalarU) * scalarX + (scalarCorrect - scalarW) / scalarEta;
const eq115Residual = scalarCorrect * (scalarX * scalarX + scalarEta) - (scalarGrad * scalarX + scalarEta * scalarW);
const correct113Residual = scalarCorrect * (scalarEta * scalarX * scalarX + 1) - (scalarEta * scalarU * scalarX + scalarW);
console.log(`source Eq114/115 scalar counterexample: correct-W=${scalarCorrect.toFixed(6)}, printed-residuals=${eq114Residual.toFixed(6)}/${eq115Residual.toFixed(6)}, correct-Eq113/114-residuals=${correct113Residual.toExponential(3)}/${correct114Residual.toExponential(3)}`);
if (Math.abs(eq114Residual) < 1e-9 || Math.abs(eq115Residual) < 1e-9 || Math.abs(correct114Residual) > 1e-9 || Math.abs(correct113Residual) > 1e-9) throw new Error("Eq114/115 source counterexample failed");

const xn = x.map(v => v / Math.sqrt(lam));
const correctUnit = add(W0, scale(outer(u.map((v, i) => v - mv(W0, xn)[i]), xn), 1 / (1 + 1 / eta)));
const etap = eta / (1 + eta);
const gradW = outer(mv(W0, xn).map((v, i) => v - u[i]), xn);
const paper57 = add(matmul(W0, add(eye(4), scale(outer(xn, xn), -etap))), scale(gradW, -etap));
console.log(`Eq57 audit (unit x): W error correct vs paper=${norm(add(correctUnit, paper57, -1)).toExponential(3)}; objective correct=${objective(correctUnit, W0, xn, u, eta).toFixed(6)} paper=${objective(paper57, W0, xn, u, eta).toFixed(6)}`);

const alpha = 0.8;
const correctHope = add(scale(matmul(W0, add(eye(4), scale(outer(xn, xn), -etap))), alpha), scale(outer(u, xn), etap));
const gradWHope = outer(mv(W0, xn).map((v, i) => v - u[i]), xn);
const paperHope = add(matmul(W0, add(scale(eye(4), alpha), scale(outer(xn, xn), -eta))), scale(gradWHope, -eta));
function hopeKKT(W) {
  const e = mv(W, xn).map((v, i) => v - u[i]);
  return norm(add(outer(e, xn), scale(add(W, scale(W0, alpha), -1), 1 / eta)));
}
function hopeObjective(W) {
  const e = mv(W, xn).map((v, i) => v - u[i]);
  return 0.5 * e.reduce((s, v) => s + v * v, 0) + 0.5 / eta * norm(add(W, scale(W0, alpha), -1)) ** 2;
}
console.log(`Hope corrected variant: objective W0=${hopeObjective(W0).toFixed(6)} correct=${hopeObjective(correctHope).toFixed(6)} paperEq88=${hopeObjective(paperHope).toFixed(6)}`);
console.log(`Hope KKT: correct=${hopeKKT(correctHope).toExponential(3)} paperEq88=${hopeKKT(paperHope).toExponential(3)}; W error=${norm(add(correctHope, paperHope, -1)).toExponential(3)}`);
const scalarHopeCorrect = alpha * scalarW * (1 - etap) + etap * scalarU, scalarHopePaper = scalarW * (alpha - eta) - eta * scalarGrad;
console.log(`Hope Eq88 scalar counterexample: correct=${scalarHopeCorrect.toFixed(6)}, printed=${scalarHopePaper.toFixed(6)}, difference=${Math.abs(scalarHopeCorrect - scalarHopePaper).toFixed(6)}`);
if (Math.abs(scalarHopeCorrect - scalarHopePaper) < 1e-9) throw new Error("Hope Eq88 source counterexample failed");
if (kkt(correct) > 1e-10) throw new Error("correct Eq113 solution failed KKT");
if (hopeKKT(correctHope) > 1e-10) throw new Error("correct Hope variant failed KKT");
if (!(objective(correct, W0, x, u, eta) < objective(W0, W0, x, u, eta))) throw new Error("correct solution did not decrease objective");
console.log("conclusion: Eq98/99 and Eq113 map exactly to Gaussian-proximal free-energy M-steps. The printed Eq114/115 and Hope Eq88 are algebraically inconsistent with their own stated objectives, so as-published Hope exact equivalence is falsified rather than merely unverified; the retention-correct variant has exact KKT. No official erratum was found.");
