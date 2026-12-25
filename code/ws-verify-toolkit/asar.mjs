// Read-only helper: parse an Electron .asar archive with plain Node.
// Usage:
//   node asar.mjs list <asar> [substring]
//   node asar.mjs read <asar> <inner/path>
//   node asar.mjs find <asar> <text> [contextChars]
// Writes nothing to disk.
import fs from 'node:fs'

const [mode, asarPath, arg, ctxArg] = process.argv.slice(2)
if (!mode || !asarPath) {
  console.error('usage: node asar.mjs <list|read|find> <asar> [arg]')
  process.exit(2)
}

const fd = fs.openSync(asarPath, 'r')
const sizeBuf = Buffer.alloc(8)
fs.readSync(fd, sizeBuf, 0, 8, 0)
// [uint32 headerPickleSize=4][uint32 pickleSize][pickle: uint32 payloadLen, uint32 jsonLen, json]
const pickleSize = sizeBuf.readUInt32LE(4)
const headerBuf = Buffer.alloc(pickleSize)
fs.readSync(fd, headerBuf, 0, pickleSize, 8)
const jsonLen = headerBuf.readUInt32LE(4)
const jsonStart = 8
const header = JSON.parse(headerBuf.subarray(jsonStart, jsonStart + jsonLen).toString('utf8'))
const dataOffset = 8 + pickleSize

function walk(node, prefix = '', out = []) {
  for (const [name, entry] of Object.entries(node.files ?? {})) {
    const p = prefix ? `${prefix}/${name}` : name
    if (entry.files) walk(entry, p, out)
    else out.push({ path: p, size: entry.size, offset: Number(entry.offset), unpacked: !!entry.unpacked })
  }
  return out
}
const files = walk(header)

if (mode === 'list') {
  const needle = (arg ?? '').toLowerCase()
  for (const f of files) if (!needle || f.path.toLowerCase().includes(needle)) console.log(f.size, f.path)
} else if (mode === 'read') {
  const f = files.find((x) => x.path === arg)
  if (!f) { console.error('not found: ' + arg); process.exit(1) }
  if (f.unpacked) { console.error('unpacked entry, read from app.asar.unpacked'); process.exit(1) }
  const buf = Buffer.alloc(f.size)
  fs.readSync(fd, buf, 0, f.size, dataOffset + f.offset)
  process.stdout.write(buf)
} else if (mode === 'extract') {
  const f = files.find((x) => x.path === arg)
  if (!f) { console.error('not found: ' + arg); process.exit(1) }
  const out = process.argv[5]
  if (!out) { console.error('extract needs an output path'); process.exit(2) }
  const buf = Buffer.alloc(f.size)
  fs.readSync(fd, buf, 0, f.size, dataOffset + f.offset)
  fs.writeFileSync(out, buf)
  console.log(`wrote ${f.size} bytes -> ${out}`)
} else if (mode === 'find') {
  const text = arg
  const context = Number(ctxArg ?? 600)
  let hits = 0
  for (const f of files) {
    if (f.unpacked || f.size > 20 * 1024 * 1024) continue
    const buf = Buffer.alloc(f.size)
    try { fs.readSync(fd, buf, 0, f.size, dataOffset + f.offset) } catch { continue }
    const s = buf.toString('utf8')
    let idx = s.indexOf(text)
    while (idx >= 0) {
      hits++
      console.log(`\n===== ${f.path} @${idx} =====`)
      console.log(s.slice(Math.max(0, idx - context), idx + text.length + context))
      idx = s.indexOf(text, idx + 1)
      if (hits > 40) { console.log('...hit limit...'); break }
    }
    if (hits > 40) break
  }
  console.log(`\n[total hits shown: ${hits}]`)
} else {
  console.error('unknown mode')
  process.exit(2)
}
fs.closeSync(fd)
