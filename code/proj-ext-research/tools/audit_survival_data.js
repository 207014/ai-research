// Non-Python audit: can the local dialogue corpus estimate real task-return survival S_z?
// Node.js streaming only. No external deps.

const fs = require("fs");
const path = require("path");
const readline = require("readline");

async function main() {
  const dir = "D:/语料/dialogue_knowledge_v1";
  const files = fs.readdirSync(dir).filter(f => /^knowledge_\d+\.jsonl$/.test(f)).sort();
  const keyCount = new Map(), sources = new Set(), domains = new Set(), langs = new Set(), ids = new Set();
  const timeKeys = new Set(), taskKeys = new Set();
  let rows = 0, bad = 0, duplicateIds = 0;
  for (const file of files) {
    const rl = readline.createInterface({ input: fs.createReadStream(path.join(dir, file), { encoding: "utf8" }), crlfDelay: Infinity });
    for await (const line of rl) {
      if (!line.trim()) continue;
      let o;
      try { o = JSON.parse(line); } catch { bad++; continue; }
      rows++;
      for (const k of Object.keys(o)) {
        keyCount.set(k, (keyCount.get(k) || 0) + 1);
        if (/time|date|timestamp|created|updated|when/i.test(k)) timeKeys.add(k);
        if (/task|session|conversation|turn|message|dialog|episode/i.test(k)) taskKeys.add(k);
      }
      if (o.id) { if (ids.has(o.id)) duplicateIds++; else ids.add(o.id); }
      if (o.source !== undefined) sources.add(String(o.source));
      if (o.domain !== undefined) domains.add(String(o.domain));
      if (o.lang !== undefined) langs.add(String(o.lang));
    }
  }
  console.log(`=== real S_z data audit: ${files.length} files, rows=${rows}, bad=${bad}, duplicateIds=${duplicateIds} ===`);
  console.log(`keys=${[...keyCount.entries()].sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k}:${v}`).join(", ")}`);
  console.log(`source cardinality=${sources.size} [${[...sources].join(", ")}]`);
  console.log(`domain cardinality=${domains.size} [${[...domains].join(", ")}]`);
  console.log(`lang cardinality=${langs.size} [${[...langs].join(", ")}]`);
  console.log(`time-like keys=${timeKeys.size ? [...timeKeys].join(", ") : "NONE"}`);
  console.log(`task/session-like keys=${taskKeys.size ? [...taskKeys].join(", ") : "NONE"}`);
  const estimable = timeKeys.size > 0 && taskKeys.size > 0;
  console.log(`real task-return S_z estimable=${estimable ? "YES" : "NO"}; document order/source labels are not event time or task recurrence.`);
  const { DatabaseSync } = require("node:sqlite");
  const db = new DatabaseSync("D:/语料/memory_store_v2", { readOnly: true });
  const store = db.prepare("SELECT COUNT(*) AS rows, COUNT(source_event_time) AS source_times, COUNT(valid_at) AS valid_times, COUNT(DISTINCT document_id) AS documents FROM evidence_objects").get();
  const observed = db.prepare("SELECT COUNT(*) AS observations, COUNT(DISTINCT observed_at) AS clocks FROM observed_evidence").get();
  db.close();
  console.log(`memory_store_v2: rows=${store.rows}, documents=${store.documents}, source_event_time=${store.source_times}, valid_at=${store.valid_times}, observed_evidence=${observed.observations}, observed_clocks=${observed.clocks}`);
  const storeEstimable = store.source_times > 0 && observed.observations > 0;
  console.log(`memory store task-return S_z estimable=${storeEstimable ? "YES" : "NO"}; observed_at is an ingestion clock, not source task recurrence.`);
  if (!estimable && !storeEstimable) console.log("status: real S_z/cure remains DATA-BLOCKED across dialogue corpus and memory store; synthetic survival intervals are not a substitute.");
}
main().catch(e => { console.error(e); process.exit(1); });
