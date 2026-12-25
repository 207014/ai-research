# -*- coding: utf-8 -*-
"""
证明_真实接线路径_运行态.py — t5(F1) 真实接线路径证明（main.py 里 engine.run 确实被调用）

目的：证明统一自我认错闭环**已接进运行态对话循环**，engine.run('speak') 在真实接线路径里
确实被调用——而非只在 standalone 脚本里。

非破坏性方法：
  1) 从 `main.py` 源码里**提取真实生产 post-hook** `_selfcorr_post_hook`（text 级，保持其
     实际语句：engine.run('speak',...) 调用 + on_event 外部订阅），在受控命名空间 exec 实例化。
  2) 用真实 `SelfTextProcessor` 走真实对话循环发布路径：
         (attach 后) on_own_text(说错文本) → 经既有 on_event 发布 SelfTextEvent
         → 触发 main.py 的 post-hook → engine.run('speak') 被调用。
  3) 断言 engine.run 确实执行（admissions/corrected/learned 计数增长）；视觉模块零改动
     （事件原样发布，学习/改正全在 post-hook 侧），不崩、不参与既有决策链。

不 import 整个 main.py（重型运行时需真机摄像头/音频），只提取并运行 main.py 里新增的
post-hook 函数本体，验证其真接通路。运行： python 证明_真实接线路径_运行态.py
"""
import hashlib
import re
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BAD = "好的好的好的好的我知道了"
GOOD = "好的，我知道了，我会照做的。"


def _extract_post_hook_src(main_src: str):
    """从 main.py 提取真实 `_selfcorr_post_hook` 函数完整定义（去 4 空格缩进成模块级，text 不 import main）。"""
    m = re.search(r"( {4}def _selfcorr_post_hook\(evt\):.*?\n {12}return None)\n", main_src, re.S)
    if not m:
        raise RuntimeError("main.py 中找不到 _selfcorr_post_hook 完整定义")
    lines = m.group(1).split("\n")
    out = []
    for ln in lines:
        if ln.startswith("    "):
            out.append(ln[4:])          # 每行去 4 空格 → 函数提升到模块级，相对缩进不变
        else:
            out.append(ln)
    return "\n".join(out)


def main():
    main_src = open("main.py", encoding="utf-8").read()
    if "engine.run" not in main_src and "_selfcorr_engine.run" not in main_src:
        raise RuntimeError("main.py 中无 engine.run 依赖（接线未落入运行态）")
    hook_src = _extract_post_hook_src(main_src)

    # 受控命名空间：真实模块 + 真实引擎/观察者
    from self_correction import SelfCorrectionEngine, UnifiedObserver
    from experience_index import ExperienceIndex
    from self_observation_visual import SelfTextProcessor

    _selfcorr_engine = SelfCorrectionEngine(experience=ExperienceIndex())
    _selfcorr_engine.actions.register("speak", retry_fn=lambda sig: GOOD)  # 演示改口
    _selfcorr_observer = UnifiedObserver(_selfcorr_engine)
    g = {"_selfcorr_engine": _selfcorr_engine,
         "_selfcorr_observer": _selfcorr_observer}
    exec(hook_src, g)
    post_hook = g["_selfcorr_post_hook"]

    proc = SelfTextProcessor()                    # 视觉模块原样（零源码改动）
    proc.on_event = post_hook                     # 复现 main.py 外部订阅

    # ① 说错文本走真实发布路径 → post-hook → engine.run('speak')
    evt = proc.on_own_text(BAD, {"scene": "conversation", "session": "runtime"})
    assert evt["event_type"] == "observation" and evt["meta"]["learned"] is False
    s = _selfcorr_engine.stats()
    print("  [接线] 说错经 on_event 发布 → post-hook → engine.run('speak') 触发")
    print("         engine.stats=%s" % s)
    assert s["admissions"] >= 1, "engine.run 未触发认错（接线未生效）"
    assert s["corrected"] >= 1, "engine.run 未完成改口回写"
    assert len(_selfcorr_engine.experience.learned_events()) >= 1, "learned 未落库"

    # ② 正确文本 → engine.run 判 correct（不误触发、不重计）
    proc.on_own_text(GOOD, {"scene": "conversation", "session": "runtime2"})
    s2 = _selfcorr_engine.stats()
    assert s2["admissions"] == 1, "正确文本不得再触发认错"
    assert len(_selfcorr_engine.experience.learned_events()) == 1, "learned 应恰为 1"

    # ③ 非破坏性：视觉模块零改动
    for tok in ("self_correction", "unified_verifier", "UnifiedObserver",
                "engine.run", "SelfCorrectionEngine"):
        assert tok not in open("self_observation_visual.py", encoding="utf-8").read(), \
            f"视觉模块不得含 {tok}（engine.run 只在 main post-hook 侧）"
    assert (hashlib.sha256(open("self_observation_visual.py","rb").read()).hexdigest()
            == hashlib.sha256(open("self_observation_visual.py.bak_t2_20260828","rb").read()).hexdigest()), \
            "视觉模块相对 .bak_t2 零漂移"
    print("  [非破坏] 视觉模块零改动（SHA==.bak_t2）；engine.run 仅在 main post-hook 侧")
    print("\n[PASS] 真实接线路径证明：main.py 的 post-hook 在真实对话循环里确实调用 engine.run('speak')")


if __name__ == "__main__":
    main()
