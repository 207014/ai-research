'use strict';
/**
 * life_run.js — CPC-1 最小主体单流运行器
 * 依据：fs.readSync 按偏移流式读取（主代理已实测）；语料 D:\试验\real_world.txt 1GB。
 * 封印：测试切片 SHA256，测试目标不回写历史/参数（FINAL_ARCHITECTURE.md:83）。
 * checkpoint：事件游标/RNG/封印（FINAL_ARCHITECTURE.md:120-121）。
 * 边界：不是生命，不声称因果理解。
 */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { LifeCore } = require('./life_core.js');

const CORPUS = 'D:/试验/real_world.txt';
const CKPT_DIR = path.join(__dirname, 'checkpoints');

function sha256(buf) { return crypto.createHash('sha256').update(buf).digest('hex'); }

/** 流式读取一段字节，不整载入文件 */
function readSlice(offset, length) {
  const fd = fs.openSync(CORPUS, 'r');
  const size = fs.fstatSync(fd).size;
  if (offset < 0 || offset + length > size) throw new RangeError('切片越界');
  const buf = Buffer.alloc(length);
  let got = 0;
  while (got < length) {
    const n = fs.readSync(fd, buf, got, length - got, offset + got);
    if (n <= 0) break;
    got += n;
  }
  fs.closeSync(fd);
  return buf.subarray(0, got);
}

/**
 * 跑一段生活。opts: {startByte, length, interval, seed, ckptEvery, label}
 * 返回 {stats, sha, events}
 */
function runLife(opts = {}) {
  const o = Object.assign({
    startByte: 0, length: 200000, interval: 4096, seed: 13,
    ckptEvery: 0, label: 'run'
  }, opts);
  const buf = readSlice(o.startByte, o.length);
  const sha = sha256(buf);
  if (!fs.existsSync(CKPT_DIR)) fs.mkdirSync(CKPT_DIR, { recursive: true });

  const core = new LifeCore({ seed: o.seed, interval: o.interval });
  let nllSum = 0;
  const eventsLog = [];
  for (let i = 0; i < buf.length; i++) {
    const r = core.step(buf[i]);
    nllSum += r.nll;
    if (r.commit && r.commit.accepted) {
      eventsLog.push({ event: i, k: r.commit.k, deltaBits: r.commit.deltaBits });
    }
    if (o.ckptEvery > 0 && (i + 1) % o.ckptEvery === 0) {
      const file = path.join(CKPT_DIR, `${o.label}-${i + 1}.json`);
      fs.writeFileSync(file, JSON.stringify({
        sha256: sha, startByte: o.startByte, consumed: i + 1,
        state: core.snapshot()
      }));
    }
  }
  return {
    stats: core.stats(),
    sha,
    startByte: o.startByte,
    consumed: buf.length,
    avgNLL: nllSum / buf.length,
    commits: eventsLog,
    core
  };
}

if (require.main === module) {
  const args = process.argv.slice(2);
  const start = Number(args[0] || 0);
  const length = Number(args[1] || 200000);
  const r = runLife({ startByte: start, length, label: 'cli' });
  console.log(JSON.stringify({
    startByte: r.startByte, consumed: r.consumed, sha256: r.sha,
    avgNLL: Number(r.avgNLL.toFixed(6)),
    stats: r.stats, commits: r.commits
  }, null, 2));
}

module.exports = { runLife, readSlice, sha256, CORPUS, CKPT_DIR };
