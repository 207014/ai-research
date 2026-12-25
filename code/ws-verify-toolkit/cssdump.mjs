import fs from "node:fs";
const f = "src-ui-conversation-client.js";
const src = fs.readFileSync(f, "utf8");
function cssBlocks(prefix, needles) {
  const out = [];
  const re = new RegExp(`\\.${prefix}_(?:${needles.join("|")})\\{[^}]*\\}`, "g");
  for (const m of src.match(re) ?? []) out.push(m);
  return out;
}
console.log("=== Dc7zOa (ConversationRoot) ===");
for (const b of cssBlocks("Dc7zOa", ["body","composerSeat","composerStack","composerHero","embeddedBody"])) console.log(b + "\n");
console.log("=== Hqq-bq (HeroShell) relevant ===");
for (const b of cssBlocks("Hqq-bq", ["root","stack","body"])) console.log(b + "\n");
console.log("=== find var definitions ===");
for (const name of ["dsh-composer-card-max-width","dsh-composer-side-clearance","dsh-composer-dock-inset","dsh-composer-stack-gap"]) {
  const i = src.indexOf("--" + name);
  console.log(name, "first-at", i);
}
