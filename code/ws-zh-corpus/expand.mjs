#!/usr/bin/env node
/**
 * 组合扩写器 v1：生产任务发牌机
 * 把「域 × 场景 × 地域 × 代际 × 语域 × 情绪走向 × 形态」做笛卡尔积，
 * 按覆盖矩阵生成**互不重复**的任务卡，写手按卡生产，杜绝自由发挥导致的换皮与遗漏。
 *
 * 用法:
 *   node expand.mjs init            # 初始化覆盖矩阵（扫描已有语料）
 *   node expand.mjs deal 8         # 每个域发 8 张新卡（写入 cards/）
 *   node expand.mjs stats           # 覆盖率报告
 */
import fs from 'node:fs';
import path from 'node:path';

const ROOT = 'C:/Users/<user>/Documents/deepseek-harness/default-workspace/zh-corpus';
const CARDS = path.join(ROOT, 'cards');
const COVER = path.join(CARDS, 'coverage.json');
fs.mkdirSync(CARDS, { recursive: true });

// ── 轴定义 ──
const REGIONS = ['无', '东北', '粤语', '吴语', '川渝', '闽南', '客家', '西南官话', '陕西方言', '北方'];
const GENS = ['青年', '中年', '老年', '青少年', '混合'];
const REGISTERS = ['casual', 'semi', 'formal'];
const ARCS = ['平静→犹豫→拍板', '抱怨→对抗→缓和', '试探→坦白→尴尬', '急切→受挫→妥协', '轻松→跑题→回归正题', '低落→自嘲→释然', '客气→不耐烦→道歉', '热闹→冷场→救场'];
const FORMS = { dialogue: ['dialogue'], chatlog: ['chatlog'], monologue: ['monologue'] };

const SCENES = {
  clarify: ['体检报告看不懂','办手续材料不全','对方话里有话','老人不理解新规矩','退款条件没说清','两份合同条款冲突','孩子不肯说实话','同事甩来模糊需求','网购售后反复扯皮','报名流程走不通'],
  multiturn: ['策划一次聚餐','准备一次汇报','挑一台家电','处理退款纠纷','安排一次出行','装修一处房子','办一场婚礼','租一间房','修一次车','学一个新技能'],
  dialect: ['一次买卖讲价','一场婚宴流水席','走亲戚的一天','菜市场挑鱼','一场邻里纠纷','出门赶早班车','打工第一年','家里办白事','孩子开学第一天','夜里的一顿宵夜'],
  daily: ['医院排队看病','超市结账排队','快递柜取件','健身房办卡','理发被推销','宠物看病','亲戚来住','学校家长会','租房押���谈判','朋友借钱不还'],
  pro: ['线上故障排查','向老板汇报坏消息','客户催进度','跨部门推需求','代码评审争论','招人面试','离职交接','立项答辩','出差报销','版本发布前夜'],
  emotion: ['一次被当众否定','陪家人看病','失业后的第一个月','和一个朋友决裂','送别一个人','养宠物的十年','重新开始学东西','照顾失能的父母','原谅与放下','独自熬过的一个年'],
  persona: ['家族群里被催','单位里被排挤','对客户解释规则','给孩子讲道理','对老人说话','对下属布置任务','对陌生人问路','跟医生描述症状','跟老板讨价','对朋友说实话'],
  story: ['一次社死现场','一次被骗的经历','一次搬家丢东西','一次和父亲和解','一次辞职','一次旅行翻车','一次考试失利','一次误会的化解','一次坚持下来的小事','一次欠人情的滋味'],
  debate: ['该不该提前还房贷','孩子要不要上兴趣班','朋友借钱该不该给','要不要接受offer','父母该不该同住','要不要买第二个东西','该不该当面说真话','远亲要不要走动','工作要不要996','要不要为省事妥协'],
};

// ── 覆盖矩阵 ──
let cov = { cards: {}, produced: {}, meta: {} };
if (fs.existsSync(COVER)) cov = JSON.parse(fs.readFileSync(COVER, 'utf8'));
const save = () => fs.writeFileSync(COVER, JSON.stringify(cov, null, 1), 'utf8');

const cardId = c => `${c.domain}|${c.scene}|${c.region}|${c.generation}|${c.register}|${c.arc}|${c.form}`;

function init() {
  const f = path.join(ROOT, 'out', 'corpus.jsonl');
  if (!fs.existsSync(f)) { console.log('先跑 normalize.mjs 生成 out/corpus.jsonl'); return; }
  const lines = fs.readFileSync(f, 'utf8').split(String.fromCharCode(10)).filter(Boolean);
  let n = 0;
  for (const l of lines) {
    let o; try { o = JSON.parse(l); } catch { continue; }
    const key = [o.domain, o.subdomain, o.region, o.generation, o.register, o.emotion_arc, o.form].join('|');
    cov.produced[key] = (cov.produced[key] || 0) + 1;
    n++;
  }
  cov.meta.scannedAt = new Date().toISOString();
  cov.meta.scanned = n;
  save();
  console.log('扫描完成：' + n + ' 条已入库，覆盖组合 ' + Object.keys(cov.produced).length + ' 种');
}

function deal(perDomain) {
  const out = {};
  for (const [domain, scenes] of Object.entries(SCENES)) {
    const picks = [];
    // 轮转：场景 × 地域 × 代际 × 语域 × 情绪 × 形态 全组合，按序取未覆盖的
    outer:
    for (const scene of scenes) {
      for (const region of REGIONS) {
        for (const generation of GENS) {
          for (const register of REGISTERS) {
            for (const arc of ARCS) {
              for (const form of FORMS.dialogue) {
                const c = { domain, scene, region, generation, register, arc, form };
                const id = cardId(c);
                if (cov.cards[id]) continue;
                if (cov.produced[id]) continue;
                cov.cards[id] = { dealtAt: new Date().toISOString(), done: 0 };
                picks.push(c);
                if (picks.length >= perDomain) break outer;
              }
            }
          }
        }
      }
    }
    if (picks.length) {
      const file = path.join(CARDS, `card-${domain}.jsonl`);
      fs.writeFileSync(file, picks.map(c => JSON.stringify(c)).join(String.fromCharCode(10)) + String.fromCharCode(10), 'utf8');
      out[domain] = picks.length;
    }
  }
  save();
  const tot = Object.values(out).reduce((a, b) => a + b, 0);
  console.log('发牌完成：' + tot + ' 张卡');
  for (const [k, v] of Object.entries(out)) console.log('  ' + k.padEnd(12) + v + ' 张 → cards/card-' + k + '.jsonl');
}

function stats() {
  const scenes = Object.values(SCENES).flat().length;
  const totalCombos = Object.keys(SCENES).length * scenes * REGIONS.length * GENS.length * REGISTERS.length * ARCS.length;
  const produced = Object.values(cov.produced).reduce((a, b) => a + b, 0);
  const dealt = Object.values(cov.cards).filter(c => !c.done).length;
  console.log('场景模板总数: ' + scenes);
  console.log('理论组合空间: ' + totalCombos.toLocaleString() + ' 种');
  console.log('已生产样本: ' + produced);
  console.log('已发牌未完成: ' + dealt);
  console.log('场景覆盖: ' + Object.keys(cov.produced).length + ' 种已用组合');
  const perDomain = {};
  for (const k of Object.keys(cov.produced)) {
    const d = k.split('|')[0];
    perDomain[d] = (perDomain[d] || 0) + 1;
  }
  console.log('各域已用组合数: ' + JSON.stringify(perDomain));
}

const cmd = process.argv[2] || 'stats';
if (cmd === 'init') init();
else if (cmd === 'deal') deal(Number(process.argv[3] || 8));
else stats();
