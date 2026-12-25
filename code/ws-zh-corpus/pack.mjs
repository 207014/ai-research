#!/usr/bin/env node
/** 打包最终训练集（纯写作产出，不含任何下载内容） */
import fs from 'node:fs';
const ROOT = 'C:/Users/<user>/Documents/deepseek-harness/default-workspace/zh-corpus';
const recs = fs.readFileSync(ROOT + '/out/corpus.jsonl', 'utf8').split(String.fromCharCode(10)).filter(Boolean).map(l => JSON.parse(l));
const long = recs.filter(r => r.length_class === 'long' || r.length_class === 'xl');
const med = recs.filter(r => r.length_class === 'medium');
const short = recs.filter(r => r.length_class === 'short');
const textOf = r => r.turns.map(t => (t.role.startsWith('assistant') ? '助手：' : t.role === 'narrator' ? '' : r.turns.length === 1 ? '' : '用户：') + t.text).join('\n');
const pack = list => list.map(r => ({
  id: r.id, domain: r.domain, subdomain: r.subdomain, form: r.form, length_class: r.length_class,
  register: r.register, region: r.region, generation: r.generation, emotion_arc: r.emotion_arc,
  topic_shift: r.topic_shift, turn_count: r.turn_count, char_count: r.char_count,
  features: r.features, text: textOf(r),
}));
const all = pack(recs);
fs.writeFileSync(ROOT + '/out/train-all.jsonl', all.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8');
const onlyLong = pack([...long, ...med]);
fs.writeFileSync(ROOT + '/out/train-longform.jsonl', onlyLong.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8');
fs.writeFileSync(ROOT + '/out/train.txt', all.map(r => r.text).join('\n\n') + '\n', 'utf8');
const stats = {
  total: recs.length,
  chars: recs.reduce((a, r) => a + r.char_count, 0),
  han: recs.reduce((a, r) => a + r.turns.reduce((x, t) => x + ((t.text.match(/[\u4e00-\u9fa5]/g) || []).length), 0), 0),
  longform: { samples: onlyLong.length, chars: onlyLong.reduce((a, r) => a + r.char_count, 0) },
  short: { samples: short.length, chars: short.reduce((a, r) => a + r.char_count, 0) },
  byForm: recs.reduce((a, r) => { a[r.form] = (a[r.form] || 0) + 1; return a; }, {}),
  byDomain: recs.reduce((a, r) => { a[r.domain] = (a[r.domain] || 0) + 1; return a; }, {}),
};
fs.writeFileSync(ROOT + '/out/train-stats.json', JSON.stringify(stats, null, 2), 'utf8');
console.log(JSON.stringify(stats, null, 1));
