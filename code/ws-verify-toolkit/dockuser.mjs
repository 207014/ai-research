import fs from "node:fs";
const lines = fs.readFileSync("src-ui-conversation-client.js", "utf8").split("\n");
lines.forEach((l, i) => {
  if (i >= 16770 && i <= 17220 && /css_default\.(dock|panel)|_css_default\.dock|module_css_default\.dock/.test(l)) {
    console.log(`${i + 1}: ${l.trim().slice(0, 220)}`);
  }
});
