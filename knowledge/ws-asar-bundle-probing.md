---
id: know-ws-asar-bundle-probing
title: 不开 Electron：用纯 Node 解析 .asar 头部定位内部实现，再用 needle 扫 bundle
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 一套只读探针方法：①`asar.mjs` 用 `fs.readSync` 直接解析 Electron `.asar` 头部（`[uint32 4][uint32 pickleSize][pickle: uint32 payloadLen, uint32 jsonLen, json]`，数据区从 `8 + pickleSize` 开始），支持 list/read/find/extract 四种模式，**声明 Writes nothing to disk**；②`domdump.mjs` 把 bundle 转储成文本后按 needle（如 UI 槽位 id）逐行扫描并统计命中数。用它能验证「已安装的 DSH 里实际跑的是什么」，而不必重新打包 app.asar。
tags: [asar, electron, 逆向, 只读探针, dsh, nodejs]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/verify/asar.mjs
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/verify/domdump.mjs
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "asar.mjs(80 行) 与 domdump.mjs(14 行) 全文读完；verify/ 其余 25 个文件（bundle 转储与其它 mjs）未读"
deletion_readiness: partial
what_would_be_lost: "两个脚本已逐字保留（`code/ws-verify-toolkit/`，共 6 文件 / 9.2 KB，含 asar.mjs、domdump.mjs、cssdump.mjs、dbg.mjs、dockuser.mjs 与验收报告）；**verify/ 里的 25 个文件（含 773 KB 的 `src-ui-conversation-client.js` 转储、663 KB 的 api-catalog.js）未保留**——它们是「已安装版本到底长什么样」的快照，重建需重跑探针。"
salvaged_code:
  - path: code/ws-verify-toolkit/asar.mjs
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/verify/asar.mjs
    source_sha256: 53cc08ab70db52262d9967b4a137269db00d94043f295437e18558cf34faefbd
    copied_at: 2026-11-02
  - path: code/ws-verify-toolkit/domdump.mjs
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/verify/domdump.mjs
    source_sha256: 9548d1d5402bb69572db1f4f29deb9a57e64896410dcdbad3c70ffe0972f8d76
    copied_at: 2026-11-02
  - path: code/ws-verify-toolkit/cssdump.mjs
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/verify/cssdump.mjs
    source_sha256: 8230c6ce6059d8c39e3d7c7006a94d16ffe94778f3ed3e2d80e6e8f9ff585a63
    copied_at: 2026-11-02
  - path: code/ws-verify-toolkit/dbg.mjs
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/verify/dbg.mjs
    source_sha256: e4c89ce596dea21778036eb4582b32aa1375ee1e1f665d8f744e4ba51ae0054c
    copied_at: 2026-11-02
  - path: code/ws-verify-toolkit/dockuser.mjs
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/verify/dockuser.mjs
    source_sha256: f88a1d386ebeb72a1148e76c444ca7df3355f0252bfaa8c37d5bd08d3cd85f96
    copied_at: 2026-11-02
reproduce: |
  【命令（照抄即用，只读）】
  ```powershell
  node code/ws-verify-toolkit/asar.mjs list "<...>\resources\app.asar" index.html      # 列条目
  node code/ws-verify-toolkit/asar.mjs read "<...>\app.asar" "<inner/path>"             # 取单文件到 stdout
  node code/ws-verify-toolkit/asar.mjs find "<...>\app.asar" "<搜索串>" 600              # 全档搜索+上下文
  node code/ws-verify-toolkit/asar.mjs extract "<...>\app.asar" "<inner/path>" out.bin  # 显式落盘才写
  ```
  【中间格式（照抄）】头部 = `[uint32(4)][uint32 pickleSize][pickle: uint32 payloadLen, uint32 jsonLen, JSON]`；`dataOffset = 8 + pickleSize`；文件项含 `size/offset/unpacked`；读内容 = `readSync(fd, buf, 0, size, dataOffset + offset)`。
  【bundle needle 扫描】先 `extract` 出 bundle 成单文件（如 `src-ui-conversation-client.js`），再跑 `node code/ws-verify-toolkit/domdump.mjs`（内含 needle 表；每 needle 打印前 12 行 + 总命中数）。
  【判据】`find` 输出末尾 `[total hits shown: N]`；`unpacked` 项会被跳过并提示从 `app.asar.unpacked` 取；`>20 MB` 文件被 `find` 跳过。
  【失败表现与排查】①`not found` ⇒ 路径大小写或前缀错（`walk()` 输出的是 `/` 分隔的内部路径）；②读到乱码 ⇒ 该条目是 `unpacked`；③改了文件却没生效 ⇒ **这不是工具问题**：DSH 插件/配置在启动装配期解析一次，须重启或换包身份。

relations:
  - type: reused_in
    target: proj-ws-dsh-plugins
    evidence: "verify/ 与 acceptance/ 同属 DSH 改造的验证设施：`DSH-取长补短-交付说明:5` 明确「H/J 没有重打包 app.asar，而是用 DSH 官方插件 API 实现同等效果，已用真实 headless 会话验证」"
  - type: evidence_for
    target: exp-ws-doc-done-vs-runtime-verified
    evidence: "该方法是「静态检查不能替代行为验收」的工具面补充：它能在不重启的情况下确认已安装 bundle 的内容，但**仍不能**证明行为已生效"
---

## 结论

**① asar 头部格式与读法（`asar.mjs:15-25` 原文，可直接照抄）**：

```js
const fd = fs.openSync(asarPath, 'r')
const sizeBuf = Buffer.alloc(8)
fs.readSync(fd, sizeBuf, 0, 8, 0)
// [uint32 headerPickleSize=4][uint32 pickleSize][pickle: uint32 payloadLen, uint32 jsonLen, json]
const pickleSize = sizeBuf.readUInt32LE(4)
const headerBuf = Buffer.alloc(pickleSize)
fs.readSync(fd, headerBuf, 0, pickleSize, 8)
const jsonLen = headerBuf.readUInt32LE(4)
const jsonStart = 8
const header = JSON.parse(headerBuf.subarray(jsonStart, jsonStart + jsonLen).toString('utf8'))
const dataOffset = 8 + pickleSize
```

文件树是 `header.files` 的**嵌套对象**（目录项带 `files`，文件项带 `size` / `offset` / `unpacked`）：

```js
function walk(node, prefix = '', out = []) {
  for (const [name, entry] of Object.entries(node.files ?? {})) {
    const p = prefix ? `${prefix}/${name}` : name
    if (entry.files) walk(entry, p, out)
    else out.push({ path: p, size: entry.size, offset: Number(entry.offset), unpacked: !!entry.unpacked })
  }
  return out
}
```

单文件内容读取 = `fs.readSync(fd, buf, 0, f.size, dataOffset + f.offset)`（**偏移是相对数据区的**，不是绝对文件偏移）。

**② 四种模式（脚本自述用法）**：`list <asar> [substring]`、`read <asar> <inner/path>`、`find <asar> <text> [contextChars]`、`extract <asar> <inner/path> <out>`；脚本抬头明确写着 **"Writes nothing to disk"**（只有 `extract` 显式给输出路径时才落盘）。

**③ find 的工程细节**：跳过 `unpacked` 项与 **>20 MB** 的文件（避免整块读入）、每个命中打印前后各 `context`（默认 600）字符、**命中上限 40** 后停止并打印 `[total hits shown: N]`。

**④ bundle needle 扫描（`domdump.mjs` 全部 14 行）**：

```js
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
```

即：**先把 bundle 转储成单文件**，再用 needle 表（UI 槽位 id 与命名空间）定位实现位置，每个 needle 打印前 12 行 + 总命中数。这是"确认某个 UI 槽位/模块在已安装版本里叫什么、在哪里"的最短路径。

## 成立条件与边界

- 成立：Electron 的 `.asar` 是**未压缩归档**，只需按头部索引读偏移——因此**不需要 Electron 运行时、不需要任何依赖**，纯 `node:fs` 即可。
- 边界：`unpacked` 项的内容在 `app.asar.unpacked/` 目录，脚本对此直接报错退出（`asar.mjs:43`），不做拼接。
- 边界：`find` 对大文件设了 20 MB 上限——若要搜超大 bundle，需要提高上限或先 `extract`。
- 边界（最重要）：**它只证明"文件里有什么"，不证明"运行时用什么"**。DSH 的插件/配置在启动装配期解析一次，运行期不重载；改文件后必须重启或换包身份才生效（见 `exp-ws-plugin-needs-restart-not-hot-reload`）。

## 证据

- `asar.mjs:1-6` 抬头原文：`// Read-only helper: parse an Electron .asar archive with plain Node.` / `// Writes nothing to disk.`
- `asar.mjs:47-55` 的 `extract` 分支是唯一写盘路径，且必须有显式输出参数，否则 `process.exit(2)`。
- `domdump.mjs` 的 needle 表里出现 `RlGAzG_root` / `RlGAzG_dock` / `RlGAzG_card` 与 `conversation.composer.bar` / `conversation.input.dock` —— 前者是构建期生成的混淆前缀，后者是语义槽位名；**两者并列搜索**正是"在混淆产物里找语义位置"的做法。

## 反例 / 已被证伪的相关说法

- **「要验证 DSH 内部行为必须重新打包 app.asar」**：不需要。本轮同批工作的做法是**插件 API + headless 真实会话**（`DSH-取长补短-交付说明:5`），asar 探针只用于**读**已安装版本。
- **「日志/转储里没有 Error 就是成功」**：与 `exp-ws-unity-build-log-triage`（见 kb-framework 仓） 同源的反例——判据要用标志行与退出码，而不是错误计数。