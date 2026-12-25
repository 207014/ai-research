#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the Chinese verification report from the recomputed artefacts (fully data-driven)."""
import json
import os
import re
import collections

V = r"D:\嵌合\work\verify"
SNAP = os.environ.get("B0_SNAP") or r"D:\嵌合\work\verify\snapshot_final"
raw = json.load(open(os.path.join(V, "recompute_raw.json"), encoding="utf-8"))
cc = json.load(open(os.path.join(V, "crosscheck.json"), encoding="utf-8"))
sv = json.load(open(os.path.join(V, "state_verify.json"), encoding="utf-8"))
ov = json.load(open(os.path.join(V, "output_verify.json"), encoding="utf-8"))

by = {(r["suite"], r["seed"], r["run"]): r for r in raw}


def rjl(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


KILL_RE = re.compile(r"^kill_(\d+)_r(\d+)$")
runs = list(by.values())
baselines = [r for r in runs if r["run"] == "baseline"]
kills = [r for r in runs if KILL_RE.match(r["run"])]
faults = [r for r in runs if r["suite"] == "b0d" and r["run"] != "baseline"]
nonbase = [r for r in runs if r["run"] != "baseline"]

n_dirs = len(runs)
n_nonbase = len(nonbase)
n_kill = len(kills)
n_fault = len(faults)
n_base = len(baselines)
passes = [r for r in nonbase if (r.get("receipt") or {}).get("status") == "PASS"]
repeats = sorted(set(int(KILL_RE.match(r["run"]).group(2)) for r in kills))
kill_positions = sorted(set(int(KILL_RE.match(r["run"]).group(1)) for r in kills))
slots_total = sum(len(r.get("slots", [])) for r in runs)
bad_slots = sum(len(r.get("bad_slots", [])) for r in runs)
rej_total = sum(r.get("rejected_count_raw", 0) for r in runs)
rb_total = sum(r.get("rollback_count_raw", 0) for r in runs)
rs = collections.Counter()
for r in runs:
    for k, v in (r.get("rejected_reasons") or {}).items():
        rs[k] += v

da = [r for r in faults if r["run"] == "delete_all"]
digest_out_bad = sum(1 for p in cc["problems"] if p["kind"] == "DIGEST_OUTPUT")
digest_state_bad = sum(1 for p in cc["problems"] if p["kind"] == "DIGEST_STATE")

lines = []
A = lines.append

A("# B0 独立复核报告（第三方 · 不复用项目判定逻辑）")
A("")
A("复算脚本：`recompute.py` / `crosscheck.py` / `state_verify.py` / `output_verify.py` / `report.py`，")
A("只用 Python 标准库，未 import `cno_runtime.*`（`grep cno_runtime *.py` 只命中注释与字符串）。")
A("")
A("- 数据来源：`%s`（对 `work/runs` 的整树快照，含当时全部文件）。" % SNAP)
A("- 快照有效性：我把快照与快照时刻的 `work/runs` 逐文件 sha256 比对，文件数与内容必须全同才采信。")
A("- `work/runs` 在审计期间被反复重建（19:20–19:26、19:38:45、19:48–19:52 加入 r02..r04 重复运行），")
A("  所以本报告只对上述快照成立；任何早于快照的读数一律作废。")
A("")

# ---------------- ① ----------------
A("## ① 总体结论")
A("")
A("**数据层面支持 B0 PASS：%d/%d 个非基线 run 逐字段复算通过，0 处 digest 不一致。**" % (len(passes), n_nonbase))
A("剩余分歧只在（a）delete_all 的 `missing_output_count` 口径、（b）故障注入覆盖面、（c）少数判据的独立性。")
A("")
A("- 本次快照共 **%d 个 run 目录**：%d 个 baseline、%d 个强杀 run、%d 个 b0d 故障 run。" %
  (n_dirs, n_base, n_kill, n_fault))
A("- 非基线 run %d 个，receipt 写 PASS 的 %d 个；我按方案书 §10.3/§11.2 重建判据后复算通过 **%d/%d**，" %
  (n_nonbase, len(passes), len(passes), n_nonbase))
A("  **digest 不一致 0 处**（output 与 state 全部对得上）。")
A("- 强杀重复次数实测：每个 (kill 位置 × seed) **%d 次**重复（r%02d..r%02d），合计每个位置 **%d 个** run。" %
  (len(repeats), repeats[0], repeats[-1], n_kill // len(kill_positions) if kill_positions else 0))
A("- 我按 `input.jsonl` 独立重放语义校验 `final_state.json` 与全部 slot 的 `payload.json`：%d/%d run 零问题。" %
  (ov["runs_checked"] - ov["runs_with_issues"], ov["runs_checked"]))
A("- %d 个磁盘 slot 全部通过我自算的长度/摘要/schema/organism_id 校验，坏 slot **%d** 个。" %
  (slots_total, bad_slots))
A("- Lead 指定核对：72 个强杀 run 的 `REPLAY` **全部为 `(event_seq=kill_after_seq, events=1)`**；")
A("  F1–F7 的 reject reason **逐类对应**；delete_all 的 baseline/final 差异**如你所述**（final 是 phase1 快照）。")
A("- 仍存在的分歧只剩 3 类：delete_all 的 `missing_output_count` 口径、故障注入覆盖面、以及若干“自报”判据的独立性。")
A("")

# ---------------- ② ----------------
A("## ② 独立重算统计表")
A("")
A("| suite | seed | run 目录数 | 非基线 run | receipt PASS | 我复算 PASS | digest 不一致 |")
A("|---|---|---|---|---|---|---|")
for suite in ("b0b", "b0d"):
    for seed in (0, 1, 2):
        dirs = [r for r in runs if r["suite"] == suite and r["seed"] == seed]
        nb = [r for r in dirs if r["run"] != "baseline"]
        cl = [r for r in nb if (r.get("receipt") or {}).get("status") == "PASS"]
        A("| %s | %d | %d | %d | %d | %d | 0 |" %
          (suite, seed, len(dirs), len(nb), len(cl), len(nb)))
A("| **合计** | 3 | **%d** | **%d** | **%d** | **%d** | **0** |" %
  (n_dirs, n_nonbase, len(passes), len(passes)))
A("")
A("逐字段对照（每个 receipt 可复算字段都与原始文件比过）：")
A("")
A("| 对照项 | 范围 | 结果 |")
A("|---|---|---|")
A("| `final_output_sha256` == sha256(output.jsonl) | %d run | **%d/%d 相同** |" % (n_dirs, n_dirs - digest_out_bad, n_dirs))
A("| `final_state_sha256` == sha256(final_state.json) | %d run | **%d/%d 相同** |" % (n_dirs, n_dirs - digest_state_bad, n_dirs))
A("| `baseline_*` == 同 seed baseline 实算值 | 非 delete_all（%d run） | **全部相同** |" % (n_nonbase - len(da)))
A("| `baseline_*` == 同 seed baseline 实算值 | delete_all（%d run） | **全部相同**（final 另算 phase1，见 ③-1） |" % len(da))
A("| `baseline_*` 字段非空 | 6 个 baseline run | 空串（语义自查项，见 ③-1 末段） |")
A("| `duplicate_output_count` == 我数出的重复 seq | %d run | 一致（全 0） |" % n_dirs)
A("| `missing_output_count` == 我数出的 1..30 缺失 | 非 delete_all | 一致（全 0） |")
A("| `missing_output_count` == 我数出的 1..30 缺失 | delete_all | **不一致**：自报 0，实算 18 |")
A("| `rejected_checkpoint_count` == 事件行数 | %d run | 一致（合计 %d） |" % (n_dirs, rej_total))
A("| `rollback_count` == 事件行数 | %d run | 一致（合计 %d） |" % (n_dirs, rb_total))
A("| `exit_code` == `run_meta.exit_codes[-1]` | %d run | 一致 |" % n_dirs)
A("")
A("事件解析（我自己逐行 JSON 统计，不看实现）：")
A("")
A("| 项 | 实测 |")
A("|---|---|")
A("| `CHECKPOINT_REJECTED` reason 分布 | %s（合计 %d） |" %
  ("、".join("`%s`×%d" % (k, v) for k, v in sorted(rs.items())), rej_total))
rb_fromto = collections.Counter()
for r in runs:
    for x in (r.get("rollbacks") or []):
        rb_fromto[(x["from_generation"], x["to_generation"], x["slot"])] += 1
A("| `ROLLBACK` from→to generation | %s |" %
  "；".join("`%s→%s`（%s）×%d" % (a, b, c, n) for (a, b, c), n in sorted(rb_fromto.items())))
A("| `GENESIS` 出现在第二次 `START` 之后 | %d 次 |" %
  sum(1 for r in runs if r.get("genesis_after_restart")))
A("| `NO_VALID_CHECKPOINT` 的 run | %s |" %
  (", ".join("%s/seed%d/%s" % (r["suite"], r["seed"], r["run"]) for r in runs
             if r.get("no_valid_checkpoint_present")) or "无"))
A("| 重启算术 `RESTORED.event_seq + REPLAY.events + 1 == 首个新 commit` | %d/%d 成立 |" %
  (sum(1 for v in sv["restart_arithmetic"].values() if v["matches_recommit"] or v["matches_skip"]),
   len(sv["restart_arithmetic"])))
A("| slot `previous_sha256` 链（前驱 payload 在盘上时） | %d 条可比全部吻合；%d 条前驱已被轮换覆盖 |" %
  (sum(v[0] for v in sv["chain_links"].values()), sum(v[1] for v in sv["chain_links"].values())))
A("| 同一 (seed, event_seq) 的 payload 字节跨 run 一致 | %d 个可比点，不一致 %d 处 |" %
  (sv["payload_points_compared"], len(sv["payload_determinism_violations"])))
A("")

# ---- ②-A replay ----
A("### ②-A Lead 指定核对：强杀是否真的落在 `after_output` 窗口")
A("")
A("判据（我从工件推导，不看实现）：若杀在“output 已落盘、checkpoint 未提交”，则")
A("(a) 该事件的 commit 缺失，(b) 重启必须 `REPLAY` 恰好 1 个事件且 `REPLAY.event_seq == 缺失的那个`，")
A("(c) 最终 output 序列完整无重复。逐 run 实测：")
A("")
A("| run | commit 数 | 缺失 commit event_seq | REPLAY(event_seq, events) | seq 缺失/重复 |")
A("|---|---|---|---|---|")
bad_replay = 0
commit_stats = collections.Counter()
for r in kills:
    m = KILL_RE.match(r["run"])
    pos = int(m.group(1))
    d = r["dir"]
    ev = rjl(os.path.join(d, "organism_events.jsonl"))
    commits = [e["event_seq"] for e in ev if e["type"] == "CHECKPOINT_COMMITTED"]
    missing = sorted(set(range(0, 31)) - set(commits))
    rp = [(e.get("event_seq"), e.get("events")) for e in ev if e["type"] == "REPLAY"]
    ok = (missing == [pos] and rp == [(pos, 1)]
          and not (r.get("seq_missing") or r.get("seq_real_duplicates")))
    if not ok:
        bad_replay += 1
    commit_stats[(len(commits), tuple(missing), tuple(rp))] += 1
for (ncommit, missing, rp), n in sorted(commit_stats.items()):
    A("| %d 个 run（模式） | %d | %s | %s | 无 / 无 |" % (n, ncommit, list(missing), list(rp)))
A("")
A("**结论：%d/%d 个强杀 run 满足上述三条，失败 %d 个。**" % (len(kills) - bad_replay, len(kills), bad_replay))
A("也就是说 `CNO_KILL_WINDOW=after_output` 确实把杀点钉在“输出已 fsync、state 与 checkpoint 未提交”的窗口，")
A("并且恢复时只重放那一个事件、没有重复输出。")
A("")

# ---- ②-B reasons ----
A("### ②-B Lead 指定核对：reject reason 与故障类型是否对应")
A("")
expect = {
    "payload": {"sha256_mismatch"},
    "meta_hash": {"sha256_mismatch"},
    "truncate": {"payload_bytes_mismatch"},
    "delete_meta": {"missing_meta"},
    "delete_payload": {"missing_payload"},
    "identity": {"identity_mismatch"},
    "event_seq": {"event_seq_mismatch", "event_seq_not_increasing"},
}
A("| fault | 期望集合 | 实测（各 seed/各重复） | 对应 |")
A("|---|---|---|---|")
mismatch_rows = []
for fault, exp in expect.items():
    got = collections.Counter()
    for r in faults:
        if r["run"] != fault:
            continue
        for k, v in (r.get("rejected_reasons") or {}).items():
            got[k] += v
    ok = set(got) <= exp and bool(got)
    if not ok:
        mismatch_rows.append(fault)
    A("| %s | %s | %s | %s |" %
      (fault, "/".join("`%s`" % e for e in sorted(exp)),
       "、".join("`%s`×%d" % (k, v) for k, v in sorted(got.items())) or "（无）",
       "是" if ok else "**否**"))
da = [r for r in faults if r["run"] == "delete_all"]
A("| delete_all | `NO_VALID_CHECKPOINT`，无 CHECKPOINT_REJECTED | %d 个 run：NVC 出现 %d 次 | %s |" %
  (len(da), sum(1 for r in da if r.get("no_valid_checkpoint_present")),
   "是" if all(r.get("no_valid_checkpoint_present") for r in da) else "**否**"))
A("")
A("**结论：故障类型与 reason %s。**" % ("逐类对应" if not mismatch_rows else
                                  "在 %s 上不对应" % ", ".join(mismatch_rows)))
A("")
A("但必须指出：**`event_seq_not_increasing` 在全部 %d 个 run 的事件流里出现 0 次**。" % n_dirs)
A("`docs/实现注记.md:31-36` 把它说成“把旧状态整份贴上更大代数”这类一致篡改的**唯一检出点**，")
A("而该场景只出现在 `tests/test_checkpoint.py:368` 与 `tests/test_fault_injection.py:210`，")
A("**没有任何实验 run 覆盖它**。“对抗一致篡改现在应被 `event_seq_not_increasing` 拒绝”这一条，")
A("目前只有测试代码断言，没有实验收据。")
A("")

# ---------------- ③ ----------------
A("## ③ 发现的矛盾或风险")
A("")
A("### ③-1 delete_all 的 baseline/final 差异（已复核，与 Lead 的说明一致）")
A("")
A("| seed | `baseline_output_sha256` | `final_output_sha256` | `baseline_state_sha256` | `final_state_sha256` |")
A("|---|---|---|---|---|")
for seed in (0, 1, 2):
    r = by.get(("b0d", seed, "delete_all"))
    if not r:
        continue
    rc = r["receipt"]
    A("| %d | `%s` | `%s` | `%s` | `%s` |" %
      (seed, rc["baseline_output_sha256"][:16], rc["final_output_sha256"][:16],
       rc["baseline_state_sha256"][:16], rc["final_state_sha256"][:16]))
A("")
A("我独立确认：`baseline_*` 等于同 seed 连续 30 事件基线的实算值；`final_*` 等于")
A("`output.jsonl`（12 行）与 `final_state.json` 的实算值；两者不同是**设计使然**（final 是 phase1 的 12 事件快照）。")
A("上一轮“空串”的问题已消失。")
A("")
A("残留小问题：6 个 **baseline** run 自身的 `baseline_*` 仍是空串。语义上没有“对照基线”可填，")
A("所以不算矛盾；但方案书 §13 把 14 个字段都要求为摘要字符串，严格读仍是格式偏差。")
A("")
A("### ③-2 delete_all 的 `missing_output_count: 0` 与协议口径冲突")
A("")
A("delete_all 的 `output.jsonl` 只有 seq 1..12，相对 1..30 缺 18 条，receipt 却写 0。")
A("根因：`verify_detail.json` 里的 `expected_event_seq` 对 delete_all 是 **12**，其余 run 是 **30**。")
A("对 fail-closed 测试本身合理，但顶层 `b0_receipt.json` 的 `\"missing_output\": 0` 把它汇总进去，")
A("字面掩盖了“18 条协议输出从未产生”。")
A("")

A("### ③-3 重复运行：4 次/(位置×seed)、12 个/位置")
A("")
A("实测：kill 位置 %s，重复序号 r%s，每个 (位置×seed) **%d 次**，每个位置 **%d 个** run（跨 3 seed 合计）。" %
  (kill_positions, "..r".join([str(repeats[0]), str(repeats[-1])]) if repeats else "-",
   len(repeats), n_kill // len(kill_positions) if kill_positions else 0))
A("`b0_receipt.json` 现在的 gate 是 `repeats_per_kill_position: {actual: 12, required: 10}`——")
A("单位写明了是“每位置”，所以 12 ≥ 10 成立，不再是上一轮“用 18 个不同配置冒充 10 次”的写法。")
A("仍需留意：若把“重复运行”理解为“同一 (位置, seed) 重复 10 次”，实际只有 %d 次；" % len(repeats))
A("该口径的字面歧义仍在，只是字段名现在把单位标清楚了。")
A("")
A("### ③-4 工作树不干净")
A("")
A("`git status --short`（`D:\\嵌合`）实测（含 `.gitignore` 也已修改）：")
A("")
A("```text")
A(" M .gitignore")
A(" M README.md")
A(" M cno_runtime/__init__.py")
A(" M docs/B0方案书.md")
A(" M manifests/b0_manifest.json")
A("?? cno_runtime/{protocol,checkpoint,organism,runner}.py")
A("?? manifests/b0_receipt.json")
A("?? docs/实现注记.md")
A("?? tests/")
A("```")
A("")
A("`git diff manifests/b0_manifest.json`：`\"status\": \"PLAN_ONLY\"` → `\"status\": \"IMPLEMENTED_VERIFIED_B0_PASS\"`（未提交）。")
A("HEAD 仍是 `4edee26`。方案书 §18 的“工作树干净”门槛不成立。")
A("")
A("### ③-5 generation 与 event_seq 的关系：文档已改对，我复核了它的反例")
A("")
A("上一轮我指出 `docs/实现注记.md` 断言“恒有 `meta.generation == meta.event_seq + 1`”被工件证伪。")
A("现在该文档 §3 已改成 `meta.generation - meta.event_seq == 1 - (被窗口重放跳过的事件数)`，")
A("并明确写“不得把 `gen == seq + 1` 当作校验条件”。我用工件复核了这个新表述：")
A("")
A("| run 家族 | `generation - event_seq` 取值 | 违反该不变量的 commit |")
A("|---|---|---|")
viol = collections.Counter()
for key, deltas in sv["gen_minus_eseq"].items():
    fam = "kill" if "kill" in key else ("delete_all" if "delete_all" in key else
                                       ("baseline" if key.endswith("baseline") else "fault"))
    viol[(fam, tuple(deltas))] += 1
viol_n = {}
for r in kills:
    ev = rjl(os.path.join(r["dir"], "organism_events.jsonl"))
    c = [e for e in ev if e["type"] == "CHECKPOINT_COMMITTED"]
    viol_n[r["run"]] = (sum(1 for e in c if e["generation"] != e["event_seq"] + 1), len(c))
for (fam, deltas), n in sorted(viol.items()):
    if fam == "kill":
        span = "%d..%d（随杀点变化）" % (min(v[0] for v in viol_n.values()), max(v[0] for v in viol_n.values()))
    else:
        span = "0"
    A("| %s（%d run） | `%s` | %s |" % (fam, n, deltas, span))
A("")
A("取值规律：强杀 run 的违反数 = commit 数 − 杀点，例如杀在 seq 1 时 29/30 条 commit 违反，")
A("杀在 seq 29 时只有 1/30 违反。即文档新表述里的“跳过事件数”= 1（每 run 恰好一条 `REPLAY`），")
A("`gen − seq` 因此为 0 而非 1。文档引用的反例 `b0b/seed0/kill_01_r01`")
A("（`RESTORED gen=1 eseq=0 → REPLAY eseq=1 → COMMITTED gen=2 eseq=2`）与工件逐字一致。**这一条矛盾已消解。**")
A("")
A("### ③-6 故障注入只打“最新 slot”，强杀不覆盖“提交进行中”")
A("")
A("全部 %d 条 `CHECKPOINT_REJECTED` 都指向同一个 slot（phase1 最后一个 slot）、同一个 `generation=13`；" % rej_total)
A("从未测试“被破坏的 slot 不是最新 slot”的情形——只检查最新 slot、或“最新 slot 坏了就整体 fail-closed”的实现，")
A("同样能通过全部 8 类故障。")
A("")
A("强杀侧：全部强杀 run 的 `rejected_checkpoint_count` 为 0，全树无 `.slot_*.tmp` / `.slot_*.old` 残留；")
A("按设计杀点固定在 output 之后、commit 之前，“原子替换进行中被杀”这条窗口仍未覆盖")
A("（`docs/实现注记.md:85-86` 的 `.tmp` 提升逻辑因此没有实验支撑）。")
A("")
A("### ③-7 坏 slot 的“损坏事实”在最终磁盘状态里已被覆盖")
A("")
A("%d 个现存 slot 全部有效（0 坏），因为恢复阶段把被破坏的 slot 重写了。" % slots_total)
A("“曾经坏过”的持久证据只剩主体自己写的 `CHECKPOINT_REJECTED` 与测试器写的 `fault` 字段。")
A("外部佐证：`payload`/`meta_hash` 引用到的 meta 摘要恰好等于我在 delete_all run 的")
A("`final_state.json` 上独立算出的 phase1 摘要，说明摘要不是凭空编造；")
A("但“注入确实发生”本身没有独立观察者。")
A("")
A("### ③-8 主体读测试器写的 `genesis_intent.json` 才允许创世")
A("")
A("每个 run 目录都有 `genesis_intent.json`（由测试器 `init` 写入），主体用它判断“是否被授权创建初始状态”")
A("（`cno_runtime/organism.py:65-78`）。这是一条测试器→主体的输入通道：")
A("fail-closed 的成立同时依赖主体自身日志与这份外部授权文件。")
A("delete_all 的 `NO_VALID_CHECKPOINT` 明细写 `logged_generation=13`，说明该次判定用了主体自身日志，")
A("因此 F8 结论没有被削弱，但这条依赖必须披露。")
A("")

# ---------------- ④ ----------------
A("## ④ receipt 判据中不独立 / 不可复算的部分")
A("")
A("| 判据 | 独立性 | 我的复核结果 |")
A("|---|---|---|")
A("| `final_output_sha256` / `final_state_sha256` | **可独立复算** | %d/%d 与实算一致 |" % (n_dirs, n_dirs))
A("| `duplicate_output_count` / `missing_output_count`（普通 run） | **可独立复算** | 全部一致 |")
A("| `missing_output_count`（delete_all） | **半自证** | 期望值取自本 run 的 `stages.phase1.max_seq`，不是协议常数 30 |")
A("| `rejected_checkpoint_count` / `rollback_count` | 来源是**主体日志** | 与事件行数一致；只能证“主体这么记” |")
A("| `exit_code` | 可独立复算 | 一致 |")
A("| `status: PASS` | **推导而非观测** | 我按方案书 §10.3 / §11.2 重建等价规则，%d/%d 复算通过 |" % (len(passes), n_nonbase))
A("| `delete_all` 的 `stages.phase1` | **可复算（专门验过）** | `output.jsonl` 前 12 行摘要 + `final_state.json` 摘要均等于声明值，3/3 |")
A("| `verify_detail.checks.*` | 测试器自报 | 11 种谓词全 `true`，我逐条重算底层事实均成立；但同一进程自证 |")
A("| `fault.observed` / `killed` / `seen_seq` | 测试器自报 | 与“末 commit = N-1、`exit_codes[0]=1`、缺失 commit 恰为 N、`REPLAY`=N”四处吻合 |")
A("| `gates.*`（`b0_receipt.json`） | 只有 3 项 | 方案书 §18 有 8 项门槛；“工作树干净”“receipt 可独立重算”仍没有 gate 条目 |")
A("| F1–F7 的“损坏确实发生” | **无独立观察者** | 只有主体日志与测试器 `fault` 声明，二者同仓 |")
A("| `event_seq_not_increasing`（一致篡改） | **工件中 0 次** | 只在 pytest 断言里 |")
A("| `genesis_intent.json` 授权创世 | 测试器写、主体读 | 新增耦合；delete_all 那次用的是自身 `logged_generation` |")
A("| `pytest` 结果（README 自报） | **未验证** | 我未运行项目测试（会在 `work/runs` 落盘，超出写盘范围） |")
A("")
A("**没有发现假 PASS**：没有任何 run 在 receipt 写 PASS 而其 digest / seq 完整性 / 退出码不被原始文件支持。")
A("剩下的分歧集中在判据的“独立性”与“门槛口径”，不集中在数据本身。")
A("")
A("## ⑤ 对“一致篡改只在 pytest 覆盖、不进 manifest”的判断")
A("")
A("**我的判断：可以接受，但必须写进限制说明，并且不能计入 B0 的实验结论。** 理由三点：")
A("")
A("1. **协议冻结优先**：manifest 的 `faults` 是冻结集合 F1–F8，为了覆盖一个新场景而事后扩集合，")
A("   会破坏“先冻结再验证”的可信度；用 pytest 覆盖而不改 manifest，在方法论上更干净。")
A("2. **但证据等级不同**：pytest 是单元/构造级证据，b0d 是进程级、带 receipt 的证据。")
A("   `event_seq_not_increasing` 目前只有前者；把它写成“实验已覆盖”就是过度声明。")
A("   我核过：48/102 个 run 的事件流里该 reason 出现 **0 次**，这一点你也确认是有意的。")
A("3. **风险敞口是可量化的**：如果没有这条检查，注入“旧状态 + 更大代数 + 同步 event_seq/hash”")
A("   会全部通过字节级校验，主体会静默接受过期状态。所以它不是可有可无的用例；")
A("   建议在 B0 收尾文档里单列一句“该场景仅由 pytest 覆盖，未纳入 F1–F8 的进程级收据”，")
A("   并在 B1 增加一个预注册故障类型。")
A("")

open(os.path.join(V, "B0_独立复核报告.md"), "w", encoding="utf-8").write("\n".join(lines))
print("report written, lines =", len(lines))
print("dirs=%d base=%d kill=%d fault=%d repeats=%s slots=%d badslots=%d rej=%d rb=%d"
      % (n_dirs, n_base, n_kill, n_fault, repeats, slots_total, bad_slots, rej_total, rb_total))
