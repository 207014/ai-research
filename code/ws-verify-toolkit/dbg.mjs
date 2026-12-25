import fs from "node:fs";
import os from "node:os";
import path from "node:path";
const home = fs.mkdtempSync(path.join(os.tmpdir(), "dbg-"));
process.env.DSH_HOME = home;
const plugin = await import("../session-prefix/index.js");
let cmd;
const ctx = { commands: { register(d){cmd=d; return ()=>{}} }, tools:{register(){return ()=>{}}}, on(){return ()=>{}}, effect(f){return f()} };
plugin.apply(ctx);
const agent = { session: { id: "session-adv-1" } };
console.log("store before:", fs.existsSync(path.join(home,"session-prefix")));
console.log(cmd.handler({ agent, rawInput: "\r\n  第一行\r\n第二行 \r\n" }));
console.log("home tree:", JSON.stringify(fs.readdirSync(home)));
const sp = path.join(home,"session-prefix");
console.log("store tree:", fs.existsSync(sp) ? JSON.stringify(fs.readdirSync(sp)) : "missing");

