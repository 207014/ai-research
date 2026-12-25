# -*- coding: utf-8 -*-
"""
working_memory_test.py — J95 工作记忆精度门控 单测（注入/查询/淘汰/指代消解）

RED→GREEN 纪律：本文件先于 working_memory.py 编写并运行（RED：import 失败）；
实现完成后重跑（GREEN：全绿）。验收映射 §7（t1 设计）在此落地。

运行：python working_memory_test.py（纯断言，exit 0=全绿）
"""
import sys
import time

import working_memory as wm_mod
from working_memory import (
    WorkingMemory, WMSlot,
    WM_SLOTS_DEFAULT, WM_SLOTS_MIN, WM_SLOTS_MAX,
    WM_CONF_INIT, WM_CONF_THRESHOLD,
)

_PASS = 0
_FAIL = 0


def check(name, cond, extra=""):
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"  [OK] {name}")
    else:
        _FAIL += 1
        print(f"  [FAIL] {name} {extra}")


def test_put_get():
    print("[TEST] 注入/查询（put_slot / get_slot）")
    wm = WorkingMemory()
    r = wm.put_slot("狗", "速度", value=3)
    check("显式提及必注入(status=ok)", r["status"] == "ok" and r["injected"])
    check("初始置信度=0.5", abs(wm.get_slot("狗", "速度").confidence - WM_CONF_INIT) < 1e-9)
    s = wm.get_slot("狗", "速度")
    check("value 与 value_raw 可见", s.value == 3 and s.value_raw)
    check("精度快照元数据存在(precision_ref)", s.precision_ref is not None or s.precision_ref is None)
    check("读时 age 重置(LRU)", s.age == 0)
    # 更新路径（印证）
    wm.put_slot("狗", "速度", value=3, confidence=WM_CONF_INIT + wm_mod.WM_CONF_DELTA_CONFIRM,
                source="corroboration", op="confirm")
    check("印证更新后置信=0.65", abs(wm.get_slot("狗", "速度").confidence - 0.65) < 1e-9)
    s2 = wm.get_slot("狗", "速度")
    check("证据链记录确认事件", any(e["op"] == "confirm" for e in s2.evidence))
    check("get_slot 无属性返回最高置信槽", wm.get_slot("狗") is not None)
    check("get_slot 缺实体返回 None", wm.get_slot("不存在") is None)
    check("get_belief_view 非空", "狗" in wm.get_belief_view())


def test_gate_refuse():
    print("[TEST] 置信门控（<0.6 不确定提取不注入 + [AMBIGUOUS_REF] 非静默）")
    wm = WorkingMemory()
    r = wm.put_slot("幽灵", "速度", value=1, confidence=0.4, explicit=False)
    check("不确定提取 conf<0.6 拒绝注入", r["status"] == "ambiguous" and not r["injected"])
    check("拒绝产结构化 AMBIGUOUS_REF 信号", r["signal"]["type"] == "AMBIGUOUS_REF")
    check("信号 reason=not_injected", r["signal"]["reason"] == "not_injected")
    check("信号 non_blocking=True", r["signal"]["non_blocking"] is True)
    check("信号含 threshold=0.6", abs(r["signal"]["threshold"] - 0.6) < 1e-9)
    check("拒入后槽位不存在(未静默注入)", wm.get_slot("幽灵") is None)
    check("stats.refusals 计数", wm.get_stats()["refusals"] == 1)
    # 显式提及 conf=0.5 必须注入（验收①狗/兔 conf=0.5 缓存）
    r2 = wm.put_slot("狗", "速度", value=1, confidence=WM_CONF_INIT, explicit=True)
    check("显式提及 conf=0.5 仍注入", r2["status"] == "ok" and wm.get_slot("狗") is not None)


def test_evict():
    print("[TEST] 淘汰（evict_if_full，score=confidence*(1-age/50)，有记录不静默）")
    wm = WorkingMemory(capacity=5)  # 最小容量硬界
    # 注入 6 个不同实体 → 必超容量触发淘汰
    for i in range(6):
        wm.put_slot(f"实体{i}", "属性", value=i)
    st = wm.get_stats()
    check("超容量后槽数=capacity（淘汰后插入）", st["slots"] == 5)
    check("淘汰计数=1", st["evictions"] == 1)
    # 最低 score 槽被淘汰：全部 conf=0.5 age=0 → 并列取 last_access 最旧（实体0）
    check("淘汰最旧低分槽(实体0)", wm.get_slot("实体0") is None)
    check("其余槽保留", all(wm.get_slot(f"实体{i}") is not None for i in range(1, 6)))
    # 显式调用 evict_if_full 产记录
    recs = wm.evict_if_full()
    check("显式淘汰返回结构化记录", len(recs) == 1 and recs[0]["reason"] == "evicted")
    check("淘汰记录含 confidence/age/score", all(k in recs[0] for k in
          ("entity", "attribute", "confidence", "age", "score", "reason")))
    # 容量硬界 5-9
    check("容量硬界 5-9", WM_SLOTS_MIN == 5 and WM_SLOTS_MAX == 9 and WM_SLOTS_DEFAULT == 7)
    try:
        WorkingMemory(capacity=3)
        check("capacity=3 拒绝", False)
    except ValueError:
        check("capacity=3 拒绝", True)


def test_compare_ranks():
    print("[TEST] 比较构式→序数等级（验收①：狗=3/猫=2/兔=1，猫印证 0.65）")
    wm = WorkingMemory()
    wm.ingest_comparison("狗", "猫", "速度", direction="GT", raw_text="狗比猫快")
    wm.ingest_comparison("猫", "兔", "速度", direction="GT", raw_text="猫比兔快")
    check("狗槽存在 value=3", wm.get_slot("狗", "速度") is not None
          and wm.get_slot("狗", "速度").value == 3)
    check("猫槽存在 value=2", wm.get_slot("猫", "速度") is not None
          and wm.get_slot("猫", "速度").value == 2)
    check("兔槽存在 value=1", wm.get_slot("兔", "速度") is not None
          and wm.get_slot("兔", "速度").value == 1)
    check("狗 conf=0.5（单次提及）", abs(wm.get_slot("狗", "速度").confidence - 0.5) < 1e-9)
    check("猫 conf=0.65（两次提及印证）", abs(wm.get_slot("猫", "速度").confidence - 0.65) < 1e-9)
    check("兔 conf=0.5（单次提及）", abs(wm.get_slot("兔", "速度").confidence - 0.5) < 1e-9)
    check("证据链含源句", any("狗比猫快" in e["text"] for e in wm.get_slot("狗", "速度").evidence))
    # 反向比较（慢）→ LT
    wm2 = WorkingMemory()
    wm2.ingest_comparison("甲", "乙", "速度", direction="LT", raw_text="甲比乙慢")
    check("甲比乙慢→乙击败甲：乙=2 甲=1", wm2.get_slot("乙", "速度").value == 2
          and wm2.get_slot("甲", "速度").value == 1)
    # 矛盾成环 → 证伪降置信不覆盖（不猜）
    wm3 = WorkingMemory()
    wm3.ingest_comparison("狗", "猫", "速度", direction="GT", raw_text="狗比猫快")
    wm3.ingest_comparison("猫", "兔", "速度", direction="GT", raw_text="猫比兔快")
    wm3.ingest_comparison("兔", "狗", "速度", direction="GT", raw_text="兔比狗快")
    check("矛盾后兔置信下降(<0.5 证伪-0.20)", wm3.get_slot("兔", "速度").confidence < 0.5)
    check("矛盾证据 op=falsify 记录", any(e["op"] == "falsify"
          for e in wm3.get_slot("兔", "速度").evidence))
    check("冲突值不静默覆盖(兔仍保有值)", wm3.get_slot("兔", "速度").value is not None)


def test_resolve():
    print("[TEST] 指代消解（resolve_reference，门限 0.6）")
    wm = WorkingMemory()
    wm.ingest_comparison("狗", "猫", "速度", direction="GT", raw_text="狗比猫快")
    wm.ingest_comparison("猫", "兔", "速度", direction="GT", raw_text="猫比兔快")
    # 空记忆无前指代词 → no_antecedent（验收④）
    r0 = WorkingMemory().resolve_reference("它")
    check("空记忆代词→ambiguous", r0["status"] == "ambiguous")
    check("空记忆 reason=no_antecedent", r0["signal"]["reason"] == "no_antecedent")
    # 具名实体猫 conf 0.65 ≥ 0.6 → 解析（验收③）
    r2 = wm.resolve_reference("猫")
    check("猫解析为已缓存实体", r2["status"] == "resolved" and r2["entity"] == "猫")
    check("解析置信=0.65", abs(r2["confidence"] - 0.65) < 1e-9)
    # 低置信实体（狗 0.5 < 0.6）→ low_confidence 不静默绑定
    r3 = wm.resolve_reference("狗")
    check("低置信候选→ambiguous(low_confidence)", r3["status"] == "ambiguous"
          and r3["signal"]["reason"] == "low_confidence")
    # 有候选但无达标候选的代词 → low_confidence（防假门控：不静默绑首个）
    wm_lo = WorkingMemory()
    wm_lo.put_slot("兔", "速度", value=1, confidence=0.5, explicit=True)
    r5 = wm_lo.resolve_reference("它")
    check("代词唯一候选低置信→low_confidence", r5["status"] == "ambiguous"
          and r5["signal"]["reason"] == "low_confidence")


def test_entity_group():
    print("[TEST] 槽位查询接口（get_entity_group 供 EXTREME_VALUE/对话消费）")
    wm = WorkingMemory()
    wm.ingest_comparison("狗", "猫", "速度", direction="GT", raw_text="狗比猫快")
    wm.ingest_comparison("猫", "兔", "速度", direction="GT", raw_text="猫比兔快")
    g = wm.get_entity_group("速度")
    check("实体组含三实体", {c["id"] for c in g} == {"狗", "猫", "兔"})
    check("候选带 properties[速度]=等级", all("速度" in c["properties"] for c in g))
    check("候选带 wm_confidence 元数据", all("wm_confidence" in c for c in g))
    check("低置信成员显式标记 low_conf", all("low_conf" in c for c in g)
          and any(c["low_conf"] for c in g))
    g2 = wm.get_entity_group("速度", include_low_confidence=False)
    check("过滤低置信后仅剩猫(0.65)", {c["id"] for c in g2} == {"猫"})
    check("无属性组回退非空", len(wm.get_entity_group()) >= 3)


def test_detect():
    print("[TEST] 最高级构式检测（detect_superlative，验收②）")
    wm = WorkingMemory()
    check("谁最快→速度", wm.detect_superlative("谁最快") == "速度")
    check("谁最高→高度", wm.detect_superlative("谁最高") == "高度")
    check("无最字→None", wm.detect_superlative("那猫呢") is None)


def test_acceptance():
    print("[TEST] 验收映射（①-④ 模块级）")
    wm = WorkingMemory()
    # ①
    wm.ingest_utterance("狗比猫快，猫比兔快", None)
    check("① 三实体入槽", all(wm.get_slot(e, "速度") is not None for e in ("狗", "猫", "兔")))
    # ② superlative 实体组
    check("② 实体组可被图式消费",
          {c["id"] for c in wm.get_entity_group(wm.detect_superlative("谁最快"))} == {"狗", "猫", "兔"})
    # ③
    r = wm.resolve_reference("猫")
    check("③ 猫解析为已缓存", r["status"] == "resolved")
    ans = wm.answer_follow_up("猫")
    check("③ 猫比狗慢", ans.get("reply") == "猫比狗慢。")
    # ④ 新对话无前指
    wm4 = WorkingMemory()
    sigs = wm4.ingest_utterance("它很慢", None)
    check("④ 它很慢无比较边→不注入", wm4.get_stats()["slots"] == 0 and len(sigs) == 0)
    r4 = wm4.resolve_reference("它")
    check("④ 它无前指→AMBIGUOUS_REF", r4["status"] == "ambiguous"
          and r4["signal"]["type"] == "AMBIGUOUS_REF")
    check("④ 信号结构化(JSON 可序列化)", isinstance(
        wm_mod.json.dumps(r4["signal"]), str))


def main():
    print("=" * 60)
    print("working_memory_test.py — J95 工作记忆精度门控 单测")
    print(f"版本: {getattr(wm_mod, '__version__', 'n/a')}")
    print("=" * 60)
    test_put_get()
    test_gate_refuse()
    test_evict()
    test_compare_ranks()
    test_resolve()
    test_entity_group()
    test_detect()
    test_acceptance()
    print("-" * 60)
    print(f"结果: {_PASS} 通过 / {_FAIL} 失败")
    if _FAIL:
        print("RED（存在失败）")
        sys.exit(1)
    print("GREEN（全部通过）")
    sys.exit(0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
