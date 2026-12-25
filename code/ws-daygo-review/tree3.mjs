import fs from 'node:fs';
const [, , treeSpill, outDir] = process.argv;
const t = fs.readFileSync(treeSpill, 'utf8');
const parts = t.split('{"path":"').slice(1);
const entries = [];
for (const p of parts) {
  const q = p.indexOf('"');
  if (q < 0) continue;
  const path = p.slice(0, q);
  const seg = p.slice(q, q + 200);
  if (!seg.includes('}')) continue;
  const type = (seg.match(/"type":"(\w+)"/) || [])[1] || '';
  const mode = (seg.match(/"mode":"(\d+)"/) || [])[1] || '';
  const sha = (seg.match(/"sha":"([0-9a-f]{40})"/) || [])[1] || '';
  const size = Number((seg.match(/"size":(\d+)/) || [])[1] || 0);
  entries.push({ path, type, mode, sha, size });
}
const blobs = entries.filter(e => e.type === 'blob');
const go = blobs.filter(e => e.path.endsWith('.go'));
const goTest = go.filter(e => e.path.endsWith('_test.go'));
const goSrc = go.filter(e => !e.path.endsWith('_test.go'));
const out = [];
out.push(`entries=${entries.length} blobs=${blobs.length}`);
out.push(`go_src n=${goSrc.length} bytes=${goSrc.reduce((a, b) => a + b.size, 0)}`);
out.push(`go_test n=${goTest.length} bytes=${goTest.reduce((a, b) => a + b.size, 0)}`);
const pk = {};
for (const b of go) {
  const k = b.path.split('/')[0];
  pk[k] = pk[k] || { n: 0, t: 0, s: 0 };
  pk[k].n++; if (b.path.endsWith('_test.go')) pk[k].t++;
  pk[k].s += b.size;
}
for (const [k, v] of Object.entries(pk).sort((a, b) => b[1].s - a[1].s)) out.push(`${k}\tfiles=${v.n}\ttests=${v.t}\tbytes=${v.s}`);
out.push('--- largest go src ---');
for (const b of goSrc.sort((a, b) => b.size - a.size).slice(0, 15)) out.push(`${b.size}\t${b.path}`);
fs.writeFileSync(outDir + '/go_all.txt', entries.map(e => `${e.type}\t${e.size}\t${e.path}`).join('\n'));
fs.writeFileSync(outDir + '/go_src.txt', goSrc.sort((a, b) => a.path.localeCompare(b.path)).map(b => `${b.size}\t${b.path}`).join('\n'));
fs.writeFileSync(outDir + '/go_test.txt', goTest.sort((a, b) => a.path.localeCompare(b.path)).map(b => `${b.size}\t${b.path}`).join('\n'));
fs.writeFileSync(outDir + '/stats.txt', out.join('\n'));
console.log(out.join('\n'));
