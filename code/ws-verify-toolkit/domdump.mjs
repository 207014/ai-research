import fs from "node:fs";
const src = fs.readFileSync("src-ui-conversation-client.js", "utf8");
const lines = src.split("\n");
const needles = ["RlGAzG_root", "RlGAzG_dock", "RlGAzG_card", "conversation.composer.bar", "conversation.input.dock"];
for (const n of needles) {
  console.log(`\n### ${n}`);
  let count = 0;
  lines.forEach((line, i) => {
    if (!line.includes(n)) return;
    count++;
    if (count <= 12) console.log(`${i + 1}: ${line.trim().slice(0, 320)}`);
  });
  console.log(`(total ${count})`);
}
