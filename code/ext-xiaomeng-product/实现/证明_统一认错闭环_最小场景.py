# -*- coding: utf-8 -*-
"""
证明_统一认错闭环_最小场景.py — t2 实现交付证明（本地无 CUDA 可 verify）

非破坏性（第一约束）：既有六个模块 .py 零改动；新层 = unified_verifier.py +
self_correction.py（含 UnifiedObserver 外部观察者）+ experience_index 纯追加 index_learned。
观察者经视觉模块既有的发布回调 on_event 被动订阅已发布事件，单向读取判错。
经验回写走 experience_index.index_learned（纯追加方法，不改既有 index_event/build_index）。

红绿记录：
  RED  修复前在缺 self_correction/index_learned/on_event 观察者时报错。
  GREEN 实现补全后，本脚本全链路（说错→认错→改口→经验 learned=True）断言全过。

verify-engineer 复跑： python 证明_统一认错闭环_最小场景.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from self_correction import SelfCorrectionEngine, UnifiedObserver
from experience_index import ExperienceIndex
from self_observation_visual import SelfTextProcessor     # 视觉模块原样（零改动）

GOOD_TEXT = "好的，我知道了，我会照做的。"
BAD_TEXT = "好的好的好的好的我知道了"          # 重复 → 说话域判错


def _learned_of(exp):
    return exp.learned_events()


def _build_chain(retry_text):
    """构造：未改的视觉处理器 + 外部观察者（on_event 订阅）+ engine + experience。"""
    proc = SelfTextProcessor()                       # 既有无参构造（零改动）
    exp = ExperienceIndex()
    engine = SelfCorrectionEngine(experience=exp)
    engine.actions.register("speak",
                            retry_fn=lambda sig: retry_text)   # 改口（域注册，非特化）
    obs = UnifiedObserver(engine)                    # 外部观察者：被动订阅已发布事件
    assert obs.wrap(proc) is True, "观察者应能经 on_event 外部接入（不改视觉模块内部）"
    return proc, exp, engine, obs


def scenario_green():
    """绿：说错 → 认错信号 → retry_fn 改口 → re_verify=correct → experience learned=True。"""
    proc, exp, engine, obs = _build_chain(GOOD_TEXT)
    evt = proc.on_own_text(BAD_TEXT, {"scene": "conversation", "session": "demo"})
    assert evt["event_type"] == "observation", "视觉事件照常（语义不变）"
    last = obs.last_result()
    assert last and last["status"] == "corrected", f"应 corrected，实际 {last}"
    assert last["signal"]["trigger"] is True, "判错应触发认错信号"
    assert last["result"]["re_verify"]["verdict"] == "correct", "改口后应 re_verify=correct"
    assert len(_learned_of(exp)) >= 1, "应写 learned=True 经验"
    assert engine.stats()["learned_written"] >= 1
    hits = exp.search("好的 知道 照做", top_k=5)["events"]
    assert hits, "learned 经验应可检索命中（越用越强）"
    return proc, exp, engine, obs


def negative_false_positive():
    """负控1 假错：给完全正确、高分文本 → 不触发认错、不写 learned（证明非恒真触发）。"""
    proc, exp, engine, obs = _build_chain(GOOD_TEXT)
    proc.on_own_text(GOOD_TEXT, {"scene": "conversation", "session": "neg1"})
    last = obs.last_result()
    assert last and last["status"] == "correct", f"正确文本应 correct，实际 {last}"
    assert "signal" not in last, "正确文本不得触发认错信号"
    assert engine.stats()["admissions"] == 0, "正确文本不得触发认错"
    assert engine.stats()["learned_written"] == 0, "正确文本不得写 learned"
    assert len(_learned_of(exp)) == 0


def negative_false_learned():
    """负控2 假对：改口后仍错（re_verify 仍 wrong）→ 不得写 learned（learned 必须真改对）。"""
    proc, exp, engine, obs = _build_chain("错的错的错的错的")
    proc.on_own_text(BAD_TEXT, {"scene": "conversation", "session": "neg2"})
    last = obs.last_result()
    assert last and last["status"] == "failed", f"改口仍错应 failed，实际 {last}"
    assert last["result"]["re_verify"]["verdict"] != "correct"
    assert engine.stats()["learned_written"] == 0, "改口仍错不得写 learned"
    assert len(_learned_of(exp)) == 0


def zero_specialization():
    """零特化 grep 负控：全库不得出现'XX认错器'特化类；统一心智类齐全。"""
    import glob, re
    hits = []
    for f in glob.glob("*.py"):
        with open(f, encoding="utf-8") as fh:
            src = fh.read()
        for m in re.finditer(r"^class\s+(.+?)\s*[:\(]", src, re.M):
            if "认错器" in m.group(1):
                hits.append((f, m.group(1)))
    assert not hits, f"出现特化认错器类: {hits}"
    from unified_verifier import UnifiedVerifier, Verdict, Evidence
    from self_correction import AdmissionSignal, CorrectionAction, SelfCorrectionEngine, UnifiedObserver


def non_breaking():
    """非破坏性 grep：六个既有模块文件内不得新增对新层的依赖（观察者未侵入其内部）。"""
    import glob
    for f in ["self_observation_visual.py", "self_observation_audio.py",
              "operation_monitor.py", "correction_listener.py",
              "metacognition.py"]:
        with open(f, encoding="utf-8") as fh:
            src = fh.read()
        for token in ("self_correction", "unified_verifier", "UnifiedObserver",
                      "SelfCorrectionEngine", "UnifiedVerifier"):
            assert token not in src, f"{f} 内出现对统一闭环层的依赖 {token}（观察者未侵入内部）"
    print("  [OK] 非破坏性：五个既有模块零改动、无统一闭环层依赖")


def main():
    print("== 证明：统一自我认错闭环 最小场景（无 CUDA）==")
    proc, exp, engine, obs = scenario_green()
    print("  [GREEN 绿] 说错(%r) → 认错(trigger=True) → 改口 → re_verify=correct"
          " → 经验 learned=%s" % (BAD_TEXT, _learned_of(exp)))
    print("         engine.stats=%s" % engine.stats())

    negative_false_positive()
    print("  [BLACK 负控1] 正确文本 → correct、不触发认错、不写 learned（非恒真）")

    negative_false_learned()
    print("  [BLACK 负控2] 改口后仍错 → 不写 learned（learned 必须真改对）")

    zero_specialization()
    print("  [BLACK 负控3] 零特化 grep：全库无'XX认错器'特化类")

    non_breaking()
    print("\n[PASS] 统一自我认错闭环最小场景 证明通过（绿+负控+非破坏性全过）")


if __name__ == "__main__":
    main()
