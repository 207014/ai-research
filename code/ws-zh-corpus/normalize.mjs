#!/usr/bin/env node
/**
 * zh-corpus 归一化 v2：多形态（dialogue/chatlog/monologue）+ 长度分级 + 字段细分类 + 全局去重
 * 用法: node normalize.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const ROOT = 'C:/Users/<user>/Documents/deepseek-harness/default-workspace/zh-corpus';
const DATA = path.join(ROOT, 'data');
const OUT = path.join(ROOT, 'out');
fs.mkdirSync(OUT, { recursive: true });

const HARD_BANNED = ['综上所述','总而言之','总得来说','总的来说','值得注意的是','需要指出的是','显而易见','毋庸置疑','不可否认','为你提供','为您解答','帮助您更好地','更好地帮助','您可以随时','以上就是','接下来我将','我将为你','我希望这','能为您','在这个充满','在当今社会','建议收藏','码住','划重点','赋能','抓手','闭环','颗粒度','生态位','底层逻辑','方法论','心智','语言模型','人工智能助手','作为一个','我作为AI','我的训练','我无法提供','我是助手','请注意我的','让我们一起','这不仅是','更关键的是','不仅仅是','干货'];
const ENUM_MARKERS = ['首先','其次','再次','最后','其一','其二'];
const BOOKISH = ['此外','因此','然而','从而','诸如','以便'];
const BAD_OPEN = /^(大家好|哈喽大家好|今天我们来|今天聊聊|各位好|话说回来，今天)/;
const BAD_CLOSE = /(谢谢观看|感谢观看|以上就是|今天就分享到这|谢谢大家)$/;
const FILLER = /[嗯呃啊呀吧呢嘛哦诶那个就是其实]/g;

const clean = s => {
  let t = String(s ?? '').replace(/\*\*/g, '');
  t = t.replace(/^\s*(A|B|C|D|user\d?|assistant\d?|用户|助手|旁白|叙述者)\s*[:：]\s*/i, '').trim();
  const paired = t.match(/^([“”‘’「『"'])([\s\S]+)\1$/);
  if (paired) t = paired[2];
  return t.trim();
};
const cc = s => s.replace(/\s/g, '').length;
const zhLen = s => (s.match(/[\u4e00-\u9fa5]/g) || []).length;

function normRole(x) {
  const r = String(x || '').toLowerCase();
  if (r === 'assistant' || r === 'assistant2') return r;
  if (r === 'narrator' || r === '旁白' || r === '叙述者') return 'narrator';
  if (r === 'user') return 'user';
  if (/^user\d+$/.test(r)) return r;
  if (/^[a-d]$/.test(r)) return { a: 'user', b: 'assistant', c: 'user2', d: 'assistant2' }[r];
  if (/^[a-d]\d*$/i.test(String(x || ''))) return 'user2';
  return null;
}
function normTurns(raw) {
  const out = [];
  for (const t of (Array.isArray(raw) ? raw : [])) {
    let role = normRole(t.role) || normRole(t.speaker);
    if (!role) continue;
    const text = clean(t.text);
    if (!text) continue;
    out.push({ turn: out.length + 1, role, text });
  }
  return out;
}
function inferForm(turns) {
  if (turns.length === 1 && turns[0].role === 'narrator') return 'monologue';
  if (turns.some(t => t.role === 'narrator')) return 'monologue';
  const users = new Set(turns.filter(t => t.role.startsWith('user')).map(t => t.role));
  const hasAsst = turns.some(t => t.role.startsWith('assistant'));
  if (!hasAsst || users.size >= 3) return 'chatlog';
  return 'dialogue';
}
const lengthClass = n => n <= 900 ? 'short' : n <= 3000 ? 'medium' : n <= 8000 ? 'long' : n <= 15000 ? 'xl' : 'over';
function cvOf(texts) {
  const s = texts.join('').split(/[。！？!?，,、；;\n]+/).map(x => x.replace(/\s/g, '')).filter(Boolean);
  if (s.length < 3) return -1;
  const m = s.reduce((a, b) => a + b.length, 0) / s.length;
  const sd = Math.sqrt(s.reduce((a, b) => a + (b.length - m) ** 2, 0) / s.length);
  return m ? sd / m : -1;
}
function inferFeatures(turns, cv) {
  const full = turns.map(t => t.text).join('');
  const a = turns.filter(t => t.role.startsWith('assistant')).map(t => t.text).join('');
  const f = [];
  if (((full.match(/[啊吧呢嘛哈嗯哦诶呀啦哟咯噢嘿]/g) || []).length) >= 2) f.push('F1');
  if (/(不对|我是说|或者说|呃|那什么|等下|重新说|不是，|不对，)/.test(full)) f.push('F2');
  if (/[？?]/.test(a) || /(吗|呢|怎么|什么|哪个|是不是|要不要|有没有)/.test(a)) f.push('F3');
  if (/(其实不是|不是这样|应该是|准确说|纠正|说反了|恰恰相反|你搞错)/.test(a)) f.push('F4');
  if (/(然后|不过|反正|其实|说白了|讲真|而且|所以)/.test(full)) f.push('F5');
  if (cv >= 0.25) f.push('F6');
  if (/(那个|这个|它|人家|那儿|这儿|咱们)/.test(full)) f.push('F7');
  if (/(不太清楚|说不好|可能|大概|估计|我也不确定|应该是吧)/.test(full)) f.push('F8');
  return [...new Set(f)];
}
function simhash(text) {
  const v = new Array(64).fill(0); const toks = [];
  for (let n = 2; n <= 3; n++) for (let i = 0; i + n <= text.length; i++) toks.push(text.slice(i, i + n));
  for (const t of toks) { const h = crypto.createHash('md5').update(t).digest(); for (let i = 0; i < 64; i++) v[i] += ((h[i >> 3] >> (7 - (i & 7))) & 1) ? 1 : -1; }
  let b = 0n; for (let i = 0; i < 64; i++) if (v[i] > 0) b |= (1n << BigInt(63 - i)); return b;
}
const ham = (x, y) => { let z = x ^ y, c = 0; while (z) { z &= z - 1n; c++; } return c; };
const grams = (s, n) => { const S = new Set(); for (let i = 0; i + n <= s.length; i++) S.add(s.slice(i, i + n)); return S; };
const ov = (A, B) => { if (!A.size || !B.size) return 0; let i = 0; for (const g of A) if (B.has(g)) i++; return i / Math.min(A.size, B.size); };
// LF2：滑动 200 字窗口自我重复
function selfRepeat(text, win = 200) {
  if (text.length < win * 2) return 0;
  let worst = 0;
  for (let i = 0; i + win <= text.length - win; i += win) {
    const A = grams(text.slice(i, i + win), 5), B = grams(text.slice(i + win, i + 2 * win), 5);
    worst = Math.max(worst, ov(A, B));
  }
  return worst;
}

const listJsonl = dir => { const o = []; for (const e of fs.readdirSync(dir, { withFileTypes: true })) { const p = path.join(dir, e.name); if (e.isDirectory()) o.push(...listJsonl(p)); else if (e.name.endsWith('.jsonl')) o.push(p); } return o; };

const stats = { files: 0, parsed: 0, dropped: {}, byForm: {}, byLen: {}, byDomain: {}, kept: 0, zhChars: 0, featureCount: {} };
const bump = (o, k) => { o[k] = (o[k] || 0) + 1; };
const kept = [], seenExact = new Set(), shB = new Map(), domGrams = new Map();
const bandOf = (b, k) => ((b >> BigInt(16 * k)) & 0xffffn).toString(16) + ':' + k;

for (const file of listJsonl(DATA)) {
  stats.files++;
  for (const line of fs.readFileSync(file, 'utf8').split(/\r?\n/)) {
    if (!line.trim()) continue;
    let obj; try { obj = JSON.parse(line); } catch { bump(stats.dropped, 'bad-json'); continue; }
    stats.parsed++;
    const turns = normTurns(obj.turns);
    if (!turns.length) { bump(stats.dropped, 'no-turns'); continue; }
    const form = ['dialogue','chatlog','monologue'].includes(obj.form) ? obj.form : inferForm(turns);
    const full = turns.map(t => t.text).join('');
    const n = cc(full);
    if (n < 30) { bump(stats.dropped, 'too-short'); continue; }
    if (n > 15000) { bump(stats.dropped, 'too-long'); continue; }
    const lc = lengthClass(n);
    stats.byLen[lc] = (stats.byLen[lc] || 0) + 1;

    // 结构门（按形态）
    if (form === 'monologue') {
      if (turns.length > 3) { bump(stats.dropped, 'mono-turns>3'); continue; }
      if (n < 300) { bump(stats.dropped, 'mono<300'); continue; }
    } else {
      const minT = form === 'chatlog' ? 4 : (lc === 'short' ? 3 : 6);
      if (turns.length < minT) { bump(stats.dropped, 'turns<' + minT); continue; }
      if (form === 'chatlog' && new Set(turns.map(t => t.role)).size < 2) { bump(stats.dropped, 'chatlog<2speaker'); continue; }
      if (form === 'dialogue') {
        const u = turns.filter(t => t.role.startsWith('user')).length, a = turns.filter(t => t.role.startsWith('assistant')).length;
        if (u < 2 || a < 2) { bump(stats.dropped, 'user/asst<2'); continue; }
      }
    }
    // 单轮长度：中文口语大量使用「嗯」「行」「对」「哦」这类单字应答，不得因此丢样本
    // 上限按形态与长度分级：monologue 单轮承载全文；对话单轮不该过长
    const perTurnMax = form === 'monologue' ? 15000 : lc === 'short' ? 200 : lc === 'medium' ? 700 : 800;
    if (turns.some(t => cc(t.text) < 1 || cc(t.text) > perTurnMax)) { bump(stats.dropped, 'turn-len'); continue; }

    // 内容门
    const b = HARD_BANNED.find(w => full.includes(w));
    if (b) { bump(stats.dropped, 'G2-banned:' + b); continue; }
    if (ENUM_MARKERS.filter(m => full.includes(m)).length >= 2) { bump(stats.dropped, 'G2-enum'); continue; }
    if (BAD_OPEN.test(full)) { bump(stats.dropped, 'LF5-bad-open'); continue; }
    if (BAD_CLOSE.test(full.replace(/[”"』」]/g, ''))) { bump(stats.dropped, 'LF5-bad-close'); continue; }
    const cv = cvOf(turns.map(t => t.text));
    if (cv >= 0 && cv < 0.25) { bump(stats.dropped, 'G2-cv<0.25'); continue; }
    const wl = BOOKISH.reduce((c, w) => c + (full.split(w).length - 1), 0);
    if (wl * 200 / n > 2) { bump(stats.dropped, 'G7-bookish'); continue; }
    if (/(\d{2,}|[一二三四五六七八九十百千万亿]{2,}|百分之|％)/.test(full) && !/source:/.test(String(obj.notes || ''))) { bump(stats.dropped, 'G5-number-no-source'); continue; }
    if (/(据.{0,6}统计|研究表明|报道称|数据显示)/.test(full)) { bump(stats.dropped, 'G5-fake-source'); continue; }
    const dq = (full.match(/“/g) || []).length, dq2 = (full.match(/”/g) || []).length;
    if (dq !== dq2) { bump(stats.dropped, 'G8-quote-unbalanced'); continue; }
    if (n >= 600 && selfRepeat(full) >= 0.6) { bump(stats.dropped, 'LF2-self-repeat'); continue; }

    // 去重
    const norm = full.replace(/\s/g, '');
    if (seenExact.has(norm)) { bump(stats.dropped, 'G1-exact-dup'); continue; }
    seenExact.add(norm);
    const sh = simhash(norm), keys = [0,1,2,3].map(k => bandOf(sh, k));
    let dup = false;
    for (const k of keys) { for (const p of (shB.get(k) || [])) if (ham(sh, p) <= 3) { dup = true; break; } if (dup) break; }
    if (dup) { bump(stats.dropped, 'G1-simhash-dup'); continue; }
    const g5 = grams(norm, 5), same = domGrams.get(obj.domain) || [];
    let near = false;
    for (const p of same) if (ov(g5, p) > 0.6) { near = true; break; }
    if (near) { bump(stats.dropped, 'G1-5gram-dup'); continue; }
    for (const k of keys) { const l = shB.get(k) || []; l.push(sh); shB.set(k, l); }
    same.push(g5); domGrams.set(obj.domain, same);

    const feats = (() => { const w = Array.isArray(obj.features) ? obj.features.filter(x => /^F[1-8]$/.test(String(x))) : []; return w.length >= 2 ? [...new Set(w)] : inferFeatures(turns, cv < 0 ? 0.3 : cv); })();
    const ts = Number.isInteger(obj.topic_shift) ? obj.topic_shift : Math.max(0, Math.round((full.match(/对了|说起来|哦对|话说|顺便/g) || []).length));
    const fill = ((full.match(FILLER) || []).length) / Math.max(n, 1);
    kept.push({
      id: '', form, domain: String(obj.domain || 'unknown'),
      subdomain: String(obj.subdomain || obj.scene || 'unspecified').slice(0, 40),
      register: String(obj.register || (obj.domain === 'dialect' ? 'dialect' : 'casual')).slice(0, 20),
      region: String(obj.region || 'none').slice(0, 20),
      generation: String(obj.generation || 'mixed').slice(0, 20),
      emotion_arc: String(obj.emotion_arc || 'flat').slice(0, 40),
      topic_shift: ts,
      turns, length_class: lc, turn_count: turns.length, char_count: n,
      speakers: new Set(turns.map(t => t.role.startsWith('assistant') ? 'A' : t.role === 'narrator' ? 'N' : 'U')).size,
      features: feats.length >= 2 ? feats : ['F5', 'F7'],
      filler_rate: Number(fill.toFixed(3)),
      notes: String(obj.notes || '').slice(0, 200),
      _source: path.basename(file), _cv: cv < 0 ? null : Number(cv.toFixed(3)),
    });
    bump(stats.byForm, form);
    bump(stats.byDomain, String(obj.domain || 'unknown'));
    for (const x of kept[kept.length - 1].features) bump(stats.featureCount, x);
  }
}

kept.sort((a, b) => a.form.localeCompare(b.form) || a.domain.localeCompare(b.domain));
const idx = {};
for (const r of kept) { const k = r.form + '|' + r.domain; idx[k] = (idx[k] || 0) + 1; r.id = 'zh-' + r.form + '-' + r.domain + '-' + String(idx[k]).padStart(5, '0'); }
stats.kept = kept.length;
stats.zhChars = kept.reduce((s, r) => s + r.char_count, 0);
stats.zhHan = kept.reduce((s, r) => s + zhLen(r.turns.map(t => t.text).join('')), 0);
const byLen = {}; for (const r of kept) byLen[r.length_class] = (byLen[r.length_class] || 0) + 1;
stats.finalByLen = byLen;
stats.longShare = Number((((byLen.long || 0) + (byLen.xl || 0)) / (kept.length || 1)).toFixed(3));
stats.avgChars = Math.round(stats.zhChars / (kept.length || 1));
fs.writeFileSync(path.join(OUT, 'corpus.jsonl'), kept.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8');
fs.writeFileSync(path.join(OUT, 'corpus.pretrain.txt'), kept.map(r => {
  if (r.form === 'monologue') return r.turns.map(t => t.text).join('\n');
  return r.turns.map(t => (t.role.startsWith('assistant') ? '助手：' : t.role === 'narrator' ? '' : '用户：') + t.text).join('\n');
}).join('\n\n') + '\n', 'utf8');
fs.writeFileSync(path.join(OUT, 'stats.json'), JSON.stringify(stats, null, 2), 'utf8');
console.log(JSON.stringify({ kept: stats.kept, parsed: stats.parsed, chars: stats.zhChars, han: stats.zhHan, avgChars: stats.avgChars, longShare: stats.longShare, finalByLen: stats.finalByLen, byForm: stats.byForm, byDomain: stats.byDomain, dropped: stats.dropped, featureCount: stats.featureCount }, null, 2));
