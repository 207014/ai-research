#!/usr/bin/env node
/**
 * zh-corpus 质量校验器 —— 按 SPEC.md 第 6 节 G1-G7 机械检查
 * 用法: node validate.mjs [文件或目录...]
 * 默认检查 zh-corpus/data 下所有 *.jsonl
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const HARD_BANNED = [
  '综上所述','总而言之','总得来说','总的来说','值得注意的是','需要指出的是',
  '显而易见','毋庸置疑','不可否认','为你提供','为您解答','帮助您更好地','更好地帮助',
  '您可以随时','以上就是','接下来我将','我将为你','我希望这','能为您',
  '在这个充满','在当今社会','建议收藏','码住','划重点','赋能','抓手','闭环',
  '颗粒度','生态位','底层逻辑','方法论','心智','语言模型','人工智能助手',
  '作为一个','我作为AI','我的训练','我无法提供','我是助手','请注意我的',
  '让我们一起','这不仅是','更关键的是','不仅仅是','干货',
];
const ENUM_MARKERS = ['首先','其次','再次','最后','其一','其二'];
const AI_BANNED = [
  '首先','其次','再次','最后','总而言之','综上所述','让我们一起','这不仅是','更是',
  '不仅仅是','而且','更关键的是','总得来说','总的来说','一般来说','通常来说',
  '值得注意的是','需要指出的是','显而易见','毋庸置疑','不可否认',
  '为你提供','为您解答','帮助您更好地','更好地帮助','您可以随时',
  '以上就是','接下来我将','我将为你','我希望这','能为您',
  '在这个充满','在当今社会','随着','的发展',
  '干货','建议收藏','码住','划重点',
  '赋能','抓手','闭环','颗粒度','对齐','打通',
  '痛点','生态位','底层逻辑','方法论','心智',
  '语言模型','人工智能助手','作为一个AI','作为一个','我作为AI','我的训练','我无法提供','我是助手','请注意我的'
];
const WRITTEN_LINK = ['此外','因此','然而','从而','诸如','以便'];
const FACT_PATTERN = /(\d{2,}|[一二三四五六七八九十百千万亿]{2,}|百分之|％|倍)/;
const FAKE_SOURCE = /(据.{0,6}统计|研究表明|报道称|数据显示)/;

// ── SimHash (64-bit) ──
function simhash(text) {
  const tokens = [];
  for (let n = 2; n <= 3; n++) {
    for (let i = 0; i + n <= text.length; i++) tokens.push(text.slice(i, i + n));
  }
  const v = new Array(64).fill(0);
  for (const t of tokens) {
    const h = crypto.createHash('md5').update(t).digest();
    for (let i = 0; i < 64; i++) {
      const bit = (h[i >> 3] >> (7 - (i & 7))) & 1;
      v[i] += bit ? 1 : -1;
    }
  }
  let bits = 0n;
  for (let i = 0; i < 64; i++) if (v[i] > 0) bits |= (1n << BigInt(63 - i));
  return bits;
}
function hamming(a, b) {
  let x = a ^ b, c = 0;
  while (x) { x &= x - 1n; c++; }
  return c;
}
function ngrams(text, n) {
  const out = new Set();
  for (let i = 0; i + n <= text.length; i++) out.add(text.slice(i, i + n));
  return out;
}
function overlapSets(A, B) {
  if (!A || !B || !A.size || !B.size) return 0;
  let inter = 0;
  for (const g of A) if (B.has(g)) inter++;
  return inter / Math.min(A.size, B.size);
}
function jaccardishOverlap(a, b) {
  const A = ngrams(a, 5), B = ngrams(b, 5);
  if (!A.size || !B.size) return 0;
  let inter = 0;
  for (const g of A) if (B.has(g)) inter++;
  return inter / Math.min(A.size, B.size);
}
const zhLen = s => (s.match(/[\u4e00-\u9fa5]/g) || []).length;

function validateFile(file, globalHashes) {
  const raw = fs.readFileSync(file, 'utf8');
  const lines = raw.split(/\r?\n/).filter(l => l.trim());
  const issues = [];
  const records = [];
  const seenIds = new Set();

  lines.forEach((line, idx) => {
    const lineno = idx + 1;
    let obj;
    try { obj = JSON.parse(line); }
    catch (e) { issues.push({ lineno, code: 'G0-JSON', msg: 'JSON 解析失败: ' + e.message }); return; }

    // G4 结构与字段
    const required = ['id','domain','turns','language','style','speakers','turn_count','char_count','features','notes'];
    for (const k of required) if (!(k in obj)) issues.push({ lineno, code: 'G4-FIELD', msg: '缺字段 ' + k });
    if (!/^zh-[a-z]+-\d{6}$/.test(obj.id ?? '')) issues.push({ lineno, code: 'G4-ID', msg: 'id 格式不合: ' + obj.id });
    if (seenIds.has(obj.id)) issues.push({ lineno, code: 'G1-DUPID', msg: 'id 重复: ' + obj.id });
    seenIds.add(obj.id);
    if (obj.language !== 'zh') issues.push({ lineno, code: 'G4-LANG', msg: 'language 应为 zh' });

    // turns 结构
    const turns = Array.isArray(obj.turns) ? obj.turns : [];
    if (turns.length < 2) issues.push({ lineno, code: 'G4-TURN', msg: 'turns 少于 2 轮' });
    if (turns.length > 8) issues.push({ lineno, code: 'G4-TURN', msg: 'turn_count > 8' });
    const speakers = new Set();
    let total = 0; const turnLens = [];
    turns.forEach((t, i) => {
      if (t.turn !== i + 1) issues.push({ lineno, code: 'G4-SEQ', msg: 'turn 序号不连续 @' + i });
      if (!['user','assistant','user2','user3','assistant2'].includes(t.role)) issues.push({ lineno, code: 'G4-SPK', msg: 'role 非法: ' + t.role });
      speakers.add(String(t.role).startsWith('user') ? 'U' : 'A');
      const text = t.text ?? '';
      const trimmed = text.trim();
      if (/\*\*|^#|说话人/.test(trimmed) || /^(A|B|C|D|用户|助手|user|assistant)\s*[:：]/.test(trimmed)) issues.push({ lineno, code: 'G4-TEXT', msg: 'text 含标记或说话人前缀 @turn' + (i+1) });
      if (/^([“”‘’「『"'])([\s\S]+)\1$/.test(trimmed)) issues.push({ lineno, code: 'G4-TEXT', msg: 'text 被引号整体包裹 @turn' + (i+1) });
      const l = text.replace(/\s/g, '').length;
      turnLens.push(l);
      if (l < 2) issues.push({ lineno, code: 'G4-LEN', msg: '单轮 <2 字 @turn' + (i+1) });
      if (l > 200) issues.push({ lineno, code: 'G4-LEN', msg: '单轮 >200 字 @turn' + (i+1) });
      total += l;
    });
    if (speakers.size !== 2) issues.push({ lineno, code: 'G4-SPK', msg: '角色组数量异常: ' + speakers.size });
    if (obj.speakers !== speakers.size) issues.push({ lineno, code: 'G4-SPKM', msg: 'speakers 字段与实际不符' });
    if (obj.turn_count !== turns.length) issues.push({ lineno, code: 'G4-TC', msg: 'turn_count 不一致' });
    if (obj.char_count !== total) issues.push({ lineno, code: 'G4-CC', msg: 'char_count 不一致(声明' + obj.char_count + ' 实际' + total + ')' });
    if (total < 30) issues.push({ lineno, code: 'G4-LEN', msg: 'char_count <30' });
    if (total > 900) issues.push({ lineno, code: 'G4-LEN', msg: 'char_count >900' });

    // 各轮不等长、不单调递减
    const eq = turnLens.every(l => l === turnLens[0]);
    if (eq) issues.push({ lineno, code: 'G4-EQLEN', msg: '各轮字数等长' });
    let mono = true;
    for (let i = 1; i < turnLens.length; i++) if (turnLens[i] >= turnLens[i-1]) { mono = false; break; }
    if (mono) issues.push({ lineno, code: 'G4-MONO', msg: '轮字数严格单调递减' });

    const full = turns.map(t => t.text ?? '').join('');
    records.push({ lineno, id: obj.id, domain: obj.domain, turns, full, zh: zhLen(full), styles: new Set(turns.map(t=>t.speaker)) });

    // G2 AI 腔黑名单（与 normalize.mjs 对齐）
    const hitBanned = HARD_BANNED.find(w => full.includes(w));
    if (hitBanned) issues.push({ lineno, code: 'G2-AI', msg: '命中AI腔黑名单: ' + hitBanned });
    if (ENUM_MARKERS.filter(m => full.includes(m)).length >= 2) issues.push({ lineno, code: 'G2-AI', msg: '枚举腔（≥2 个枚举标记）' });

    // G2 句长变异系数
    const sents = full.split(/[。！？!?，,、；;\n]+/).map(s => s.replace(/\s/g,'')).filter(s => s.length > 0);
    if (sents.length >= 3) {
      const mean = sents.reduce((a,b)=>a+b.length,0)/sents.length;
      const sd = Math.sqrt(sents.reduce((a,b)=>a+(b.length-mean)**2,0)/sents.length);
      const cv = mean ? sd/mean : 0;
      if (cv < 0.25) issues.push({ lineno, code: 'G2-CV', msg: '句长变异系数过低 cv=' + cv.toFixed(3) });
    }
    // G6 AI 自指
    if (/(作为一个|我作为AI|我的训练|我无法提供|语言模型|我是助手|请注意我的)/.test(full)) issues.push({ lineno, code: 'G6-SELF', msg: 'AI 自指' });

    // G5 事实污染
    if (FAKE_SOURCE.test(full)) issues.push({ lineno, code: 'G5-FAKE', msg: '疑似编造出处表述' });
    if (FACT_PATTERN.test(full) && !/source:/.test(obj.notes ?? '')) issues.push({ lineno, code: 'G5-NOTE', msg: '出现数字但 notes 未登记 source:' });

    // G7 书面语连接词密度
    const wl = WRITTEN_LINK.reduce((c,w)=>c+(full.split(w).length-1),0);
    if (total && (wl * 200 / total) > 2) issues.push({ lineno, code: 'G7-WRITTEN', msg: '书面语连接词超标' });

    // G3 特征
    if (!Array.isArray(obj.features) || obj.features.length < 2) issues.push({ lineno, code: 'G3-FEAT', msg: 'features 少于 2 个' });
  });

  // G1 去重（LSH 分桶：4 段 16 位，海明<=3 必有一段相同）
  const buckets = new Map();
  const bandOf = (bits, k) => ((bits >> BigInt(16 * k)) & 0xffffn).toString(16) + ':' + k;
  for (const rec of records) { rec._sh = simhash(rec.full); rec._grams = ngrams(rec.full, 5); }
  for (const rec of records) {
    const keys = [0, 1, 2, 3].map(k => bandOf(rec._sh, k));
    let dup = false;
    for (const key of keys) {
      for (const prev of (buckets.get(key) || [])) if (hamming(rec._sh, prev._sh) <= 3) { dup = true; break; }
      if (dup) break;
    }
    if (dup) { issues.push({ lineno: rec.lineno, code: 'G1-SIM', msg: 'SimHash 近重复命中（LSH）' }); }
    else {
      for (const key of keys) { const l = buckets.get(key) || []; l.push(rec); buckets.set(key, l); }
      for (const g of globalHashes) {
        if (g.domain === rec.domain && overlapSets(rec._grams, g.grams) > 0.6) {
          issues.push({ lineno: rec.lineno, code: 'G1-NGRAM', msg: '同域 5-gram 重叠>60% (与 ' + g.file + ')' });
          break;
        }
      }
      globalHashes.push({ domain: rec.domain, file: path.basename(file), grams: rec._grams });
    }
  }

  return { file: path.basename(file), lines: lines.length, issues, records };
}

// ── 主流程 ──
const args = process.argv.slice(2);
const dataDir = args.length ? args[0] : 'C:/Users/<user>/Documents/deepseek-harness/default-workspace/zh-corpus/data';
const files = fs.readdirSync(dataDir).filter(f => f.endsWith('.jsonl')).map(f => path.join(dataDir, f));

const globalHashes = [];
let grandRecords = 0, grandIssues = 0, grandZh = 0;
const byCode = {};
const perFile = [];
for (const f of files) {
  const res = validateFile(f, globalHashes);
  grandRecords += res.records.length;
  grandZh += res.records.reduce((a,r)=>a+r.zh, 0);
  for (const i of res.issues) { byCode[i.code] = (byCode[i.code]||0)+1; }
  grandIssues += res.issues.length;
  perFile.push({ file: res.file, samples: res.records.length, issues: res.issues.length, zh: res.records.reduce((a,r)=>a+r.zh,0) });
}

console.log('=== zh-corpus 质量报告 ===');
console.log('文件数:', files.length, '| 样本数:', grandRecords, '| 汉字总量:', grandZh, '| 问题总数:', grandIssues);
console.log('\n每文件:');
for (const p of perFile) console.log('  ' + p.file.padEnd(20), '样本', String(p.samples).padStart(4), '| 问题', String(p.issues).padStart(4), '| 汉字', p.zh);
console.log('\n按问题类型:');
for (const [k,v] of Object.entries(byCode).sort((a,b)=>b[1]-a[1])) console.log('  ' + k.padEnd(12), v);
process.exit(grandIssues > 0 ? 1 : 0);
