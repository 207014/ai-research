# -*- coding: utf-8 -*-
"""
unified_verifier.py — 统一验证器（统一自我认错闭环 · 通用心智接口层）

依据：设计图纸 _统一自我认错闭环_通用心智接口_2026-08-28 §3（requirements t1 交付）。
红线：**零特化（统一心智）**——本文件只有"验证器"这一个心智，不分域；每个域只通过
      `register_domain(domain, evidence_fn, ...)` 注册自己的"证据来源函数"，判定规则
      （metric 归一到 [0,1] 后与 correct_ge / wrong_lt 比较）对一切域统一。
      绝不新增"数学认错器/说话认错器/操作认错器"等特化类。
      本文件不 import torch / 不依赖任何 LLM API（vendor 无关，本机无 CUDA 可验证）。

接口契约（对齐 §3.2）：
  - Verdict: correct | partial | wrong（统一判定枚举）
  - Evidence: 一次可验证行为的最小证据（域证据源产出的统一结构）
  - UnifiedVerifier.register_domain(domain, evidence_fn, *, correct_ge, wrong_lt, policy)
  - UnifiedVerifier.register_evidence_claim(domain, evidence_fn) —— 只注册"证据怎么来"
  - UnifiedVerifier.verify(domain, claim, ctx=None) -> dict
  - UnifiedVerifier.re_verify(domain, claim, ctx=None) -> dict（与 verify 同一套判定）

判定规则（统一、域无关）：
  metric = evidence_fn(claim, ctx).metric，钳制到 [0,1]（对齐度，越高越对）
  metric >= correct_ge → correct；metric <  wrong_lt → wrong；其余 → partial
"""

from typing import Any, Callable, Optional


class Verdict:
    """统一判定结果（枚举对象，可 JSON 序列化）。"""
    CORRECT = "correct"
    PARTIAL = "partial"
    WRONG = "wrong"

    _ALL = frozenset((CORRECT, PARTIAL, WRONG))

    @classmethod
    def is_valid(cls, v: str) -> bool:
        return v in cls._ALL


class Evidence:
    """一次可验证行为的最小证据（域证据源产出的统一结构）。

    - domain:        str，证据所属域注册名（"speak"/"math"/"operate"/"see"/"user_correction"）
    - behavior_kind: str，行为类别（"speech"/"calculation"/"operation"/"perception"/...）
    - claim:         模型声称/自认为的对（如一句话、一个答案、一次操作描述）
    - truth_ref:     可核对的真值参考（验算结果/回读文本/帧差/OCR/用户纠正原文）
    - metric:        对齐度量 raw 值（相似度/误差/帧差/匹配分；verify 会钳制到 [0,1]）
    - detail:        dict，域特有细节（供表达层用，不参与判定）
    """
    __slots__ = ("domain", "behavior_kind", "claim", "truth_ref",
                 "metric", "detail")

    def __init__(self, domain: str = "", behavior_kind: str = "",
                 claim: Any = None, truth_ref: Any = None,
                 metric: float = 1.0, detail: Optional[dict] = None):
        self.domain = domain
        self.behavior_kind = behavior_kind
        self.claim = claim
        self.truth_ref = truth_ref
        self.metric = float(metric)
        self.detail = dict(detail) if detail else {}

    def to_dict(self) -> dict:
        """可 JSON 序列化视图（metric raw 保留，normalized 由 verify 标的）。"""
        return {
            "domain": self.domain,
            "behavior_kind": self.behavior_kind,
            "claim": self.claim,
            "truth_ref": self.truth_ref,
            "metric": self.metric,
            "detail": self.detail,
        }


def _clamp_unit(x: float) -> float:
    """钳制到 [0,1]（对齐度语义，越高越对）。"""
    if x != x:            # NaN → 视为没对齐
        return 0.0
    return max(0.0, min(1.0, float(x)))


class UnifiedVerifier:
    """统一验证器：对一切域的"行为 vs 真值"判 correct/partial/wrong。

    零特化：本类不含任何域的判定逻辑；判定规则由"域证据源"注册进来。
    域差异只体现在"证据怎么来"（evidence_fn），不体现在"判定怎么下"（统一 judge）。
    """

    def __init__(self):
        self._evidence_sources: dict[str, Callable] = {}
        self._verdict_policies: dict[str, dict] = {}   # domain -> {correct_ge, wrong_lt, ...}
        self._verify_count = 0

    # ------------------------------------------------------------------
    # 域证据源注册（零特化核心：域只注册"怎么取真值/怎么算对齐量"）
    # ------------------------------------------------------------------

    def register_domain(self, domain: str,
                        evidence_fn: Optional[Callable] = None,
                        *, correct_ge: float = 1.0,
                        wrong_lt: float = 0.6,
                        policy: Optional[dict] = None) -> None:
        """注册一个域的证据源。

        - evidence_fn(claim, ctx) -> Evidence：该域如何产出可核对证据
          （speak=回读/语法、math=验算、operate=帧差/状态、see=OCR/比对、
            user_correction=用户纠正原文）。
        - correct_ge / wrong_lt：把 Evidence.metric 归一到 [0,1] 后判 correct/partial/wrong
          的阈值参考（域可覆写，=证据源的一部分，不算特化）。
        - policy：域额外门控（如 admit_max_conf），一律视为证据源可选项，不算特化。
        """
        if not domain:
            raise ValueError("domain 必填")
        pol = dict(policy) if policy else {}
        pol["correct_ge"] = float(correct_ge)
        pol["wrong_lt"] = float(wrong_lt)
        if evidence_fn is not None:
            self._evidence_sources[domain] = evidence_fn
        self._verdict_policies[domain] = pol

    def register_evidence_claim(self, domain: str,
                                evidence_fn: Callable) -> None:
        """只注册"证据怎么来"，不覆写已有阈值门控（域证据源的增量登记）。"""
        if evidence_fn is None:
            raise ValueError("evidence_fn 必填")
        self._evidence_sources[domain] = evidence_fn
        if domain not in self._verdict_policies:
            self._verdict_policies[domain] = {"correct_ge": 1.0,
                                              "wrong_lt": 0.6}

    def unregister_domain(self, domain: str) -> None:
        """撤销某域注册（不改心智，只改注册表）。"""
        self._evidence_sources.pop(domain, None)
        self._verdict_policies.pop(domain, None)

    def _policy(self, domain: str) -> dict:
        return self._verdict_policies.get(
            domain, {"correct_ge": 1.0, "wrong_lt": 0.6})

    # ------------------------------------------------------------------
    # 统一判定（所有域走同一个 judge）
    # ------------------------------------------------------------------

    def _judge(self, domain: str, claim: Any,
               ctx: Optional[dict]) -> dict:
        """对某域"一次行为"做唯一权威判定：取证据 → 归一 → 对比阈值 → 判 verdict。

        Returns {domain, verdict, confidence, evidence, metric_normalized}
        - verdict ∈ correct|partial|wrong（本函数做权威判定，模型不自报）。
        - confidence: 架构判的置信度（metric 与边界的距离紧凑化，供认错门控参考）。
        """
        fn = self._evidence_sources.get(domain)
        if fn is None:
            raise KeyError(
                f"域 '{domain}' 未注册证据源；请先 UnifiedVerifier.register_domain(...)")
        ev = fn(claim, ctx)
        if not isinstance(ev, Evidence):
            raise TypeError("证据源须返回 Evidence 实例")
        metric = _clamp_unit(ev.metric)
        pol = self._policy(domain)
        correct_ge = pol["correct_ge"]
        wrong_lt = pol["wrong_lt"]

        if metric >= correct_ge:
            verdict = Verdict.CORRECT
        elif metric < wrong_lt:
            verdict = Verdict.WRONG
        else:
            verdict = Verdict.PARTIAL
        # 置信度：metric 离判定边界越清晰越大；钳制 [0,1]
        boundary = correct_ge if metric >= correct_ge else wrong_lt
        confidence = _clamp_unit(1.0 - abs(metric - boundary))
        self._verify_count += 1
        return {
            "domain": domain,
            "verdict": verdict,
            "confidence": round(confidence, 4),
            "evidence": ev.to_dict(),
            "metric_normalized": round(metric, 4),
        }

    # ---------- 统一判定入口（所有域走同一个） ----------
    def verify(self, domain: str, claim: Any,
               ctx: Optional[dict] = None) -> dict:
        """对某域的"一次行为"统一判对错。"""
        res = self._judge(domain, claim, ctx or {})
        res["evidence_id"] = "ev_{}_{}".format(domain, self._verify_count)
        return res

    # ---------- 统一再验证（纠正动作后回环） ----------
    def re_verify(self, domain: str, claim: Any,
                  ctx: Optional[dict] = None) -> dict:
        """纠正后的再次验证——与 verify 同一套判定，供"重做改对"后回环确认。"""
        return self._judge(domain, claim, ctx or {})

    def domains(self) -> list[str]:
        return list(self._evidence_sources.keys())

    def stats(self) -> dict:
        return {"verify_count": self._verify_count,
                "registered_domains": self.domains()}


# =====================================================================
# 自测（python unified_verifier.py）
# =====================================================================

def _judge_text_metric(claim, ctx):
    """speak 证据源样例：把句子对齐度压进 metric。
    仅用于本文件自测；正式 speak 证据源由 self_observation_visual 依 _self_check 产出。"""
    text = (claim or "").strip()
    if not text:
        return Evidence("speak", "speech", claim, metric=0.0,
                        detail={"reason": "empty"})
    low = float(ctx.get("metric_override", 1.0))
    return Evidence("speak", "speech", claim,
                    truth_ref="/".join(set(text)),
                    metric=low,
                    detail={"grammar_score": low})


def _test():
    print("[TEST] unified_verifier.py — 统一验证器 自测（vendor 无关，无 CUDA）")
    v = UnifiedVerifier()
    # 注册一个域（只注册证据源），阈值域无关
    v.register_domain("speak", _judge_text_metric,
                      correct_ge=0.8, wrong_lt=0.6)
    assert v.verify("speak", "你好", {"metric_override": 1.0})["verdict"] == "correct"
    assert v.verify("speak", "你好", {"metric_override": 0.9})["verdict"] == "correct"
    assert v.verify("speak", "你好", {"metric_override": 0.7})["verdict"] == "partial"
    assert v.verify("speak", "你好", {"metric_override": 0.3})["verdict"] == "wrong"
    assert v.verify("speak", "", {})["verdict"] == "wrong"      # 空=错
    assert v.verify("speak", "", {})["metric_normalized"] == 0.0
    # 未注册域要明确报错（不是静默恒真恒假）
    try:
        v.verify("nope", "x", {})
        raise AssertionError("未注册域不应静默通过")
    except KeyError:
        pass
    # re_verify 与 verify 同一套判定
    assert v.re_verify("speak", "你好", {"metric_override": 1.0})["verdict"] == "correct"
    assert v.re_verify("speak", "你好", {"metric_override": 0.2})["verdict"] == "wrong"
    # 域注册表 = 心智零改动
    assert v.domains() == ["speak"]
    print("  [OK] correct≥0.8 / wrong<0.6 / 空=wrong / 未注册域报错 / re_verify 同判定")
    print("  [PASS] unified_verifier 自测通过 (stats=%s)" % v.stats())
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()
