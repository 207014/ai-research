# -*- coding: utf-8 -*-
"""
self_correction.py — 统一自我认错闭环（统一心智编排 · 通用心智接口层）

依据：设计图纸 _统一自我认错闭环_通用心智接口_2026-08-28 §4-§7（requirements t1 交付）。
红线：
  - **零特化（统一心智）**：本文件只有统一的"认错信号 + 纠正动作 + 闭环编排"三件套，
    不分域、不新增任何"XX认错器"特化类。域通过 register(retry_fn/redo_claim_fn) 只注册
    自己的"重做/改口"实现；判断（对错、改没改对）全由 UnifiedVerifier 统一判。
  - **判断权架构、表达权训练**：对/错由验证器判（evidence 驱动，不听模型嘴硬）；
    认错的话术/改口的语言是模型从训练内化的，架构只给"该认错了"的门控信号（trigger），
    **绝不硬塞认错台词**、不 assert 特定台词（否则假绿/背表）。
  - 本文件不 import torch / 不依赖任何 LLM API（vendor 无关，本机无 CUDA 可验证）。
  - 铁律：**只有 re_verify 判 correct 才写 learned=True**；没改对/没走纠正的不许标 learned。

数据流契约：
  Engine.run(domain, claim, ctx)
    → verifier.verify() 判对错
    → verdict != correct → AdmissionSignal(trigger 由门控)
    → actions.on_verdict_bad(signal)（认错 + retry_fn 重做/改口 + re_verify）
    → re_verify == correct → experience.index_learned(learned=True, source_event_id, lesson)
"""

from typing import Any, Callable, Optional

from unified_verifier import UnifiedVerifier, Verdict


class AdmissionSignal:
    """统一认错信号——架构产出，交表达层。

    - domain:     哪个域（"speak"/"operate"/"see"/"math"）
    - verdict:    partial | wrong
    - confidence: 验证器置信（架构判，非模型自报）
    - trigger:    是否触发认错通道（置信门控）
    - hint:       改进提示（供表达参考）
    - behavior_kind: 行为类别
    - claim:      出错时的 claim（供表达"我错在哪里"）
    - correct_claim: 若已知正确版（可选，供"正确的是……"）
    """
    __slots__ = ("domain", "verdict", "confidence", "trigger", "hint",
                 "behavior_kind", "claim", "correct_claim")

    def __init__(self, domain: str = "", verdict: str = "",
                 confidence: float = 0.0, trigger: bool = False,
                 hint: str = "", behavior_kind: str = "",
                 claim: Any = None, correct_claim: Any = None):
        self.domain = domain
        self.verdict = verdict
        self.confidence = float(confidence)
        self.trigger = bool(trigger)
        self.hint = hint
        self.behavior_kind = behavior_kind
        self.claim = claim
        self.correct_claim = correct_claim

    def to_dict(self) -> dict:
        return {
            "domain": self.domain,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "trigger": self.trigger,
            "hint": self.hint,
            "behavior_kind": self.behavior_kind,
            "claim": _safe_serialize(self.claim),
            "correct_claim": _safe_serialize(self.correct_claim),
        }


def _safe_serialize(x: Any):
    if x is None:
        return None
    try:
        import json
        json.dumps(x)
        return x
    except Exception:
        return repr(x)


class CorrectionAction:
    """统一纠正动作——把"认错"接回"重做/改口"的执行钩子。

    零特化：本类不实现任何域的重做逻辑，只做"把 signal 分发给已注册的 retry_fn"。
    """

    def __init__(self, verifier: Optional[UnifiedVerifier] = None):
        self.verifier = verifier                    # 供 re_verify 使用（可由 engine 注入）
        self._retry_fns: dict[str, Callable] = {}
        self._redo_claim_fns: dict[str, Callable] = {}

    def set_verifier(self, verifier: UnifiedVerifier) -> None:
        self.verifier = verifier

    def register(self, domain: str,
                 retry_fn: Optional[Callable] = None,
                 redo_claim_fn: Optional[Callable] = None) -> None:
        """注册某域的重做/改口函数。

        - retry_fn(signal) -> 重做后的 claim（操作→重试、说→改口重说、算→重算）
        - redo_claim_fn(signal) -> 可选：给出"正确版 claim"（供表达层 & correct_claim）
        （零特化：不实现任何域的重做逻辑，只登记后按域分发。）
        """
        if retry_fn is not None:
            self._retry_fns[domain] = retry_fn
        if redo_claim_fn is not None:
            self._redo_claim_fns[domain] = redo_claim_fn

    def unregister(self, domain: str) -> None:
        self._retry_fns.pop(domain, None)
        self._redo_claim_fns.pop(domain, None)

    # ------------------------------------------------------------------
    # 统一调用点
    # ------------------------------------------------------------------

    def on_verdict_bad(self, signal: AdmissionSignal,
                       verifier: Optional[UnifiedVerifier] = None) -> dict:
        """统一调用点：verdict 非 correct 时触发纠正。

        Returns {admitted, redone_claim, correct_claim, re_verify}
        - admitted: 是否走了认错+重做（由触发门控决定）
        - re_verify: 重做后过 verify() 的结果（判断改没改对）
        - 若没有注册该域 retry_fn：不冒造"正确版"，admitted=False，re_verify=None。
        """
        v = verifier or self.verifier
        if not signal.trigger or v is None:
            return {"admitted": bool(signal.trigger),
                    "redone_claim": None, "correct_claim": None,
                    "re_verify": None}
        retry_fn = self._retry_fns.get(signal.domain)
        redone = signal.claim
        if retry_fn is not None:
            redone = retry_fn(signal)                 # 重做/改口（域注册的实现）
        redo_claim_fn = self._redo_claim_fns.get(signal.domain)
        correct_claim = redo_claim_fn(signal) if redo_claim_fn else None
        adme = (retry_fn is not None)
        re = None
        if adme and v is not None:
            re = v.re_verify(signal.domain, redone,
                             {"hint": signal.hint,
                              "from_claim": signal.claim})
        return {"admitted": adme,
                "redone_claim": redone,
                "correct_claim": correct_claim,
                "re_verify": re}


class SelfCorrectionEngine:
    """统一认错闭环编排：任何域走同一条心智通道。

    run(domain, claim, ctx):
      一次行为 → 验证 → 如有错 → 认错 → 重做 → 再验证 → 经验回写（learned=True 仅改对才写）
    """

    def __init__(self, verifier: Optional[UnifiedVerifier] = None,
                 actions: Optional[CorrectionAction] = None,
                 experience: Any = None):
        self.verifier = verifier or UnifiedVerifier()
        self.actions = actions or CorrectionAction()
        self.actions.set_verifier(self.verifier)
        self.experience = experience                  # 经验回写目标（experience_index）
        self._admission_count = 0
        self._corrected_count = 0
        self._learned_written = 0

    # ------------------------------------------------------------------
    # 认错信号生成（判断权架构：verdict 由 verifier 判，架构只做门控）
    # ------------------------------------------------------------------

    def _make_signal(self, domain: str, first: dict) -> AdmissionSignal:
        """由 verify 结果生成认错信号。

        门控：verdict != correct 才生成；trigger 由 policy.admit_max_conf 决定
        （confidence 超过 admit_max_conf 的偏置信 borderline 不误报；缺省=不误报，
         即 verdict 非 correct 即触发认错通道）。hint 来自 evidence.detail（域提供）。
        """
        verdict = first["verdict"]
        conf = first.get("confidence", 0.0)
        ev = first.get("evidence") or {}
        detail = ev.get("detail") or {}
        hint = detail.get("hint") or detail.get("reason") or \
               "verdict=%s（%s 域）" % (verdict, domain)
        admit_max_conf = float(detail.get("admit_max_conf", 1.0))
        trigger = (verdict != Verdict.CORRECT) and (conf <= admit_max_conf)
        if verdict != Verdict.CORRECT:
            self._admission_count += 1
        return AdmissionSignal(
            domain=domain,
            verdict=verdict,
            confidence=conf,
            trigger=trigger,
            hint=hint,
            behavior_kind=(ev.get("behavior_kind") or domain),
            claim=ev.get("claim"),
        )

    # ------------------------------------------------------------------
    # 经验回写（铁律：仅 re_verify=correct 才写 learned=True）
    # ------------------------------------------------------------------

    def _regret_event(self, domain: str, first: dict, result: dict) -> dict:
        """把"认错+改对"拼成一个 Event v1 补给 experience_index.index_learned。"""
        ev = first.get("evidence") or {}
        return {
            "event_id": "learned_%s_%d" % (domain, self._corrected_count + 1),
            "modality": "self",
            "event_type": "reflection",       # 复用既有事件类型（零 schema 改动红线）：
            "source": "self",                 #   content.kind="admission" 显式标记认错
            "sub_source": "self_correction",
            "domain": domain,
            "content": {
                "kind": "admission",
                "domain": domain,
                "claim": ev.get("claim"),
                "redone_claim": result.get("redone_claim"),
                "correct_claim": result.get("correct_claim"),
                "hint": result.get("re_verify") and result["re_verify"].get("domain"),
            },
            "context": {"hint": ev.get("detail") and ev["detail"].get("hint")},
        }

    @staticmethod
    def _lesson(first: dict, result: dict) -> str:
        """结构化教训：domain + error_pattern + correct_pattern（供检索/审计）。"""
        ev = first.get("evidence") or {}
        detail = ev.get("detail") or {}
        redone = result.get("redone_claim")
        claim = ev.get("claim")
        return "domain=%s; error_pattern=%s; correct_pattern=%s" % (
            first.get("domain"), claim, redone)

    # ------------------------------------------------------------------
    # 统一编排入口
    # ------------------------------------------------------------------

    def run(self, domain: str, claim: Any,
            ctx: Optional[dict] = None) -> dict:
        """统一入口：一次行为 → 验证 → 如有错 → 认错 → 重做 → 再验证 → 经验回写。

        返回 {"status", "verdict", "result"?}
        - status: correct（本来就对）| no_admit（有错但未触发认错）| corrected（已改对回写）
                  | failed（有错、触发了认错但 re_verify 仍未改对，不写 learned）
        """
        first = self.verifier.verify(domain, claim, ctx or {})
        if first["verdict"] == Verdict.CORRECT:
            return {"status": "correct", "verdict": first}
        signal = self._make_signal(domain, first)
        if not signal.trigger:
            return {"status": "no_admit", "verdict": first, "signal": signal.to_dict()}
        result = self.actions.on_verdict_bad(signal, verifier=self.verifier)
        re = result.get("re_verify")
        if re is not None and re.get("verdict") == Verdict.CORRECT:
            self._corrected_count += 1
            if self.experience is not None:
                self.experience.index_learned(
                    self._regret_event(domain, first, result),
                    learned=True,
                    source_event_id=first.get("evidence_id", ""),
                    lesson=self._lesson(first, result))
                self._learned_written += 1
            return {"status": "corrected", "verdict": first, "result": result,
                    "signal": signal.to_dict()}
        return {"status": "failed", "verdict": first, "result": result,
                "signal": signal.to_dict()}

    def stats(self) -> dict:
        return {"admissions": self._admission_count,
                "corrected": self._corrected_count,
                "learned_written": self._learned_written}


# =====================================================================
# 统一外部观察者（非破坏性红线核心：只读既有模块已发布事件，不回写其内部）
# =====================================================================


class UnifiedObserver:
    """统一外部观察者：被动订阅既有模块**已发布**的事件当作证据，单向读取。

    非破坏性铁律（§9）：
      - 不进入任何既有模块内部 / 不改其方法 / 不改其事件结构。
      - 经既有模块自身的发布回调（如 SelfTextProcessor.**on_event**）被动拿到事件 dict，
        只读其 content/features 作为 speak 域证据，交给统一验证器。
      - 认知/纠正/回写全在本模块内完成，绝不向既有模块回写内部状态。

    on_event(evt) 签名与视觉处理器既有发布回调 on_event(SelfTextEvent dict) 兼容，
    因此可把它直接赋给 `SelfTextProcessor.on_event`（外部订阅），零改动视觉模块。
    """

    def __init__(self, engine: "SelfCorrectionEngine", domain: str = "speak",
                 *, timeout_note: str = ""):
        self.engine = engine
        self.domain = domain
        self.timeout_note = timeout_note
        self._last_result = None
        self._handled = 0
        # 注册本域的 speak 证据源（evidence 怎么来：读事件 content/features，判定由验证器统一做）
        speak_evidence_fn = self._make_speak_evidence_fn()
        engine.verifier.register_domain("speak", speak_evidence_fn,
                                        correct_ge=0.8, wrong_lt=0.6)

    # ---- speak 证据源：从视觉模块已发布的 SelfTextEvent 读取对齐量 ----
    @staticmethod
    def _make_speak_evidence_fn():
        import re as _re
        from unified_verifier import Evidence

        def speak_evidence(claim, ctx):
            sck = (ctx or {}).get("self_check") or {}      # 观察者从事件提取的自检字段
            text = (claim or "").strip()
            # 直接从 claim 文本判重复（供 verify/re_verify 一体使用；与视觉 _repeat_flag 同思路）
            repeated = bool(_re.search(r"(.{2,}?)\1", text))
            if sck.get("repeated_flag"):
                repeated = True                             # 事件显式标记优先（若观察者提供）
            if text == "" or sck.get("is_empty", len(text) == 0):
                return Evidence("speak", "speech", claim, metric=0.0,
                                truth_ref=sck.get("read_text", ""),
                                detail={"reason": "empty",
                                        "hint": "没有说内容"})
            grammar = float(sck.get("grammar_score", 1.0))
            if repeated:
                metric = 0.2                             # 重复=说错
                reason = "重复/卡顿，请重新说清楚"
            else:
                metric = max(0.0, min(1.0, grammar))     # 语法分=对齐度
                reason = "低分/未达清晰" if metric < 0.6 else "语法可接受"
            return Evidence(
                domain="speak", behavior_kind="speech", claim=claim,
                truth_ref=sck.get("read_text", ""), metric=metric,
                detail={"grammar_score": sck.get("grammar_score"),
                        "repeated_flag": repeated,
                        "render_verdict": sck.get("render_verdict"),
                        "reason": reason, "hint": reason,
                        "admit_max_conf": float(sck.get("admit_max_conf", 1.0))})

        return speak_evidence

    def _extract_self_check(self, evt: dict) -> dict:
        """从视觉 SelfTextEvent 只读提取 speak 证据字段（不改事件本身）。"""
        c = evt.get("content") or {}
        f = evt.get("features") or {}
        return {
            "is_empty": bool(not (c.get("expected_text") or "")),
            "repeated_flag": bool(f.get("repeated_flag")),
            "grammar_score": float(c.get("grammar_score", 1.0)),
            "render_verdict": c.get("render_verdict", "v1_truth"),
            "read_text": c.get("read_text", "") or "",
        }

    def extract_self_check(self, evt: dict) -> dict:
        """公开版：从已发布事件只读提取证据字段（供 main.py post-hook 调用）。"""
        return self._extract_self_check(evt)

    def on_event(self, evt: dict) -> Optional[dict]:
        """被动订阅回调：视觉处理器发布 SelfTextEvent 时被调用。

        单向读取：从事件 dict 取 claim + self_check 字段 → engine.run("speak", ...)。
        返回 engine.run 结果（不参与既有决策链，仅记录；供接管会话 post-hook 可引用）。
        """
        if not isinstance(evt, dict) or evt.get("event_type") != "observation":
            return None
        claim = ((evt.get("content") or {}).get("expected_text")) or ""
        self_check = self._extract_self_check(evt)
        try:
            self._last_result = self.engine.run(
                "speak", claim, {"self_check": self_check,
                                 "source_event_id": evt.get("event_id"),
                                 "scene": (evt.get("context") or {}).get("scene", "")})
            self._handled += 1
            return self._last_result
        except Exception as e:                           # 观察者绝不因自身异常破坏主链
            self._last_result = {"status": "hook_error", "error": str(e)}
            return self._last_result

    def wrap(self, proc: object) -> bool:
        """把本观察者接到既有处理器 extern 发布回调（on_event）。

        仅做**外部订阅赋值**（proc.on_event = 本观察者.on_event），不改视觉模块任何方法内部。
        若 proc 无 on_event 属性则返回 False。
        """
        if proc is None or not hasattr(proc, "on_event"):
            return False
        proc.on_event = self.on_event
        return True

    def last_result(self) -> Optional[dict]:
        return self._last_result

    def stats(self) -> dict:
        return {"handled": self._handled,
                "last_status": (self._last_result or {}).get("status")}


# =====================================================================
# 自测（python self_correction.py）
# =====================================================================

def _test():
    print("[TEST] self_correction.py — 统一自我认错闭环编排 自测（无 CUDA）")
    from experience_index import ExperienceIndex
    from unified_verifier import Evidence
    GOOD = "好的，我知道了，我会照做的。"
    BAD = "好的好的好的好的我知道了"

    def speak_evidence(claim, ctx):
        text = (claim or "").strip()
        if not text:
            return Evidence("speak", "speech", claim, metric=0.0,
                            detail={"reason": "empty", "hint": "没有说内容"})
        import re
        rep = re.search(r"(.{2,}?)\1", text)          # 重复 → 低分（对齐度）
        metric = 0.2 if rep else 0.9 * (1.0 / (1.0 + max(0, len(text) // 40)))
        return Evidence("speak", "speech", claim, metric=max(0.1, min(1.0, metric)),
                        detail={"hint": "重复或过长，请重新说清楚" if rep else "语法可接受"})

    exp = ExperienceIndex()
    engine = SelfCorrectionEngine()
    engine.verifier.register_domain("speak", speak_evidence,
                                    correct_ge=0.8, wrong_lt=0.6)
    engine.actions.register("speak", retry_fn=lambda sig: "好的，我知道了，我会照做的。")

    # 绿：说错 → 认错 → 改口 → 经验 learned=True
    r = engine.run("speak", "好的好的好的好的我知道了")
    assert r["status"] == "corrected", r
    assert r["signal"]["trigger"] is True
    # 铁律：仅改对才写 learned —— 需 engine 挂 experience 才回写
    exp2 = ExperienceIndex()
    engine2 = SelfCorrectionEngine(experience=exp2)
    engine2.verifier.register_domain("speak", speak_evidence, correct_ge=0.8, wrong_lt=0.6)
    engine2.actions.register("speak", retry_fn=lambda sig: "好的，我知道了，我会照做的。")
    r2 = engine2.run("speak", "好的好的好的好的我知道了")
    assert r2["status"] == "corrected", r2
    learned = [e for e in exp2.events.values() if e.get("meta", {}).get("learned") is True]
    assert learned and engine2.stats()["learned_written"] == 1

    # 负控 1：正确文本 → correct → 无认错 / 不写 learned
    r3 = engine2.run("speak", "好的，我知道了，我会照做的。")
    assert r3["status"] == "correct"
    assert engine2.stats()["learned_written"] == 1   # 不变

    # 负控 2：改口仍错 → failed → 不写 learned
    exp4 = ExperienceIndex()
    engine4 = SelfCorrectionEngine(experience=exp4)
    engine4.verifier.register_domain("speak", speak_evidence, correct_ge=0.8, wrong_lt=0.6)
    engine4.actions.register("speak", retry_fn=lambda sig: "错的错的错的错的")
    r4 = engine4.run("speak", "好的好的好的好的我知道了")
    assert r4["status"] == "failed", r4
    assert exp4.stats()["n_events"] == 0 and engine4.stats()["learned_written"] == 0

    # 负控 3：无 retry_fn 注册（不冒造正确版）→ 不 admitted / 不写 learned
    exp5 = ExperienceIndex()
    engine5 = SelfCorrectionEngine(experience=exp5)
    engine5.verifier.register_domain("speak", speak_evidence, correct_ge=0.8, wrong_lt=0.6)
    r5 = engine5.run("speak", "好的好的好的好的我知道了")
    assert r5["status"] == "failed" and not r5["result"]["admitted"]
    assert exp5.stats()["n_events"] == 0

    # ---- 非破坏性：外部观察者（UnifiedObserver）读取既有模块已发布事件，不改模块内部 ----
    from self_observation_visual import SelfTextProcessor
    proc = SelfTextProcessor()                       # 视觉模块原样（零改动）
    exp6 = ExperienceIndex()
    engine6 = SelfCorrectionEngine(experience=exp6)
    engine6.actions.register("speak", retry_fn=lambda sig: GOOD)
    obs = UnifiedObserver(engine6)                    # 外部观察者（经 on_event 被动订阅）
    assert obs.wrap(proc) is True, "观察者应能经既有无参处理器发布回调 on_event 接入"

    # 绿（经观察者）：说错 → 认错 → 改口 → re_verify=correct → learned=True
    evt = proc.on_own_text(BAD, {"scene": "conversation", "session": "obs"})
    assert evt["event_type"] == "observation"         # 视觉事件照常（语义不变）
    res = obs.last_result()
    assert res and res["status"] == "corrected", res
    assert len(exp6.learned_events()) == 1 and engine6.stats()["learned_written"] == 1

    # 负控（经观察者）：正确文本 → correct、不触发认错、不写 learned
    proc.on_own_text(GOOD, {"scene": "conversation", "session": "obs2"})
    res2 = obs.last_result()
    assert res2 and res2["status"] == "correct", res2
    assert engine6.stats()["learned_written"] == 1    # 不变

    print("  [OK] 非破坏性观察者：视觉模块零改动、经 on_event 被动订阅 → 全链同绿")
    print("  [OK] 绿=说错→认错→改口→learned=True；负控1/2/3（恒真/假对/跳步）均红")
    print("  [PASS] self_correction 自测通过 (stats=%s)" % engine2.stats())
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()
