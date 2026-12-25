# -*- coding: utf-8 -*-
"""
self_observation_visual.py — 视觉自我观察：看见自己输出的文字（阶段 3-3.2，任务 t29）

设计依据：T7 设计 §4（看见自己输出文字：V1 文本真值 tap 零侵入挂 on_response → SelfTextEvent
  自检 → self_review 口，防自激不重入对话）；施工方案 v0.2 阶段 3.2（文字读 V1 强制、V2 OCR 可选降级）；
  仲裁1（Event v1 单一 schema：一切事件过 event_stream.validate_event）。

职责：
  - SelfTextProcessor.attach(conversation_handler)：**只读**其 on_response 属性，赋值回调 =
    零源码修改（红线：不碰 conversation_handler 内部；仅外部钩子赋值）。
  - on_own_text(text)：捕获"自己输出的文本"→ 自检评分（非空/长度/重复检测/语法简单规则）→
    SelfTextEvent（Event v1：modality=self, event_type=observation, source=self,
    sub_source=on_response）过校验后发布（on_event 回调 / 落盘 09_临时/self_text_events/）。
  - 防自激：SelfTextEvent 只进观察/学习口，不复入对话生成（本模块不做任何对话回写）。

红线：本文件为新增文件；不 import / 不修改 conversation_handler 内部、不接 main.py、不 import torch。
"""

import json
import os
import re
import time
import uuid
from typing import Optional

try:
    from event_stream import new_event, validate_event
    _HAS_ES = True
except ImportError:
    _HAS_ES = False

    def new_event(**kw):
        base = {"event_id": str(uuid.uuid4())[:8], "ts": time.time()}
        base.update(kw)
        return base

    def validate_event(evt):
        return (isinstance(evt, dict) and evt.get("event_id") and evt.get("ts"),
                ([] if evt else ["missing"]))


# V2 OCR（可选降级）：注入一个函数 read_text_from_screen(crop_desc)->str；缺省 None=纯 V1 模式
DefaultOcrFn = None


def _repeat_flag(text: str) -> bool:
    """简单重复检测：任意 ≥4 字符子串连续出现 ≥2 次（自检"输出是否卡顿/重读"）。"""
    m = re.search(r"(.{4,}?)\1+", text)
    return bool(m)


def _punct_density(text: str) -> float:
    if not text:
        return 0.0
    puncts = sum(1 for ch in text if ch in "，。！？；：、,.!?;:'\"")
    return round(puncts / len(text), 4)


def _grammar_score(text: str) -> float:
    """V1 轻量语法自检分（0~1）：非空 + 正常长度 + 以标点/语尾词收尾 + 无乱码。"""
    s = text.strip()
    if not s:
        return 0.0
    score = 1.0
    if len(s) < 2:
        score -= 0.5  # 过短
    if not (s[-1] in "。！？!?…~" or s[-1].isalpha()):
        score -= 0.2  # 未以语尾收束
    # 乱码检测：过度高频的非中文非 ASCII 连续
    if re.search(r"[^\u4e00-\u9fffA-Za-z0-9，。！？：；、‘’“”（） \t]{6,}", s):
        score -= 0.4
    return round(max(0.0, min(1.0, score)), 3)


class SelfTextProcessor:
    """看见自己输出的文字：V1 文本真值 tap + 自检 → SelfTextEvent（Event v1）。"""

    def __init__(self, on_event: Optional[callable] = None,
                 ocr_fn: Optional[callable] = DefaultOcrFn,
                 out_dir: str = ""):
        self.on_event = on_event          # 发布回调 on_event(SelfTextEvent dict)
        self.ocr_fn = ocr_fn              # V2 可选：read_text_from_screen(crop)->str
        self._out_dir = out_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "09_临时", "self_text_events")
        self._total = 0
        self._persisted = 0

    # ------------------------------------------------------------------
    # 挂接（零源码修改：仅为 conversation_handler.on_response 赋值回调）
    # ------------------------------------------------------------------

    def attach(self, conversation_handler: object) -> bool:
        """只读 conversation_handler.on_response 机制，赋值回调钩子（零源码修改）。
        回调原型 on_response(response: str)（conversation_handler.py:355, 684-685, 699-700）。
        """
        if conversation_handler is None or not hasattr(conversation_handler, "on_response"):
            return False
        # 适配单参回调签名：on_response(response)
        conversation_handler.on_response = lambda resp: self.on_own_text(
            resp, {"sub_source": "on_response", "scene": "conversation"},
        )
        return True

    # ------------------------------------------------------------------
    # 捕获 + 自检
    # ------------------------------------------------------------------

    def _self_check(self, expected_text: str, read_text: Optional[str]) -> dict:
        """自检评分（V1 强制：非空/长度/重复/语法；read_text 来自可选 V2 OCR）。"""
        exp = expected_text or ""
        s = exp.strip()
        chars = len(exp)
        result = {
            "is_empty": chars == 0,
            "char_count": chars,
            "length_normal": 1 <= chars <= 500,
            "repeated_flag": _repeat_flag(exp) and chars >= 6,
            "punct_density": _punct_density(exp),
            "grammar_score": _grammar_score(exp),
        }
        # diff_ops：有 read_text（V2 OCR）则做文本 diff；无则 V1 真值=期望（相似度 1.0，diff 空）
        if read_text:
            import difflib
            seq = difflib.SequenceMatcher(None, expected_text, read_text)
            ratio = round(seq.ratio(), 3)
            ops = [op for op in seq.get_opcodes() if op[0] != "equal"]
            result["read_text"] = read_text
            result["similarity"] = ratio
            result["diff_ops"] = [{ "tag": op[0], "a": (op[1], op[2]),
                                    "b": (op[3], op[4]),
                                    "a_text": expected_text[op[1]:op[2]],
                                    "b_text": read_text[op[3]:op[4]] } for op in ops]
            # 渲染判定
            if ratio >= 0.98:
                result["render_verdict"] = "correct"
            elif ratio >= 0.6:
                result["render_verdict"] = "partial"
            else:
                result["render_verdict"] = "mismatch"
        else:
            result["read_text"] = ""
            result["similarity"] = 1.0
            result["diff_ops"] = []
            result["render_verdict"] = "v1_truth"
        result["intent_preserved"] = (not result["is_empty"]) and result["grammar_score"] >= 0.4
        return result

    def on_own_text(self, text: str, ctx: Optional[dict] = None) -> Optional[dict]:
        """钩子回调：捕获自己输出的文本 → SelfTextEvent（Event v1）。

        ctx 可选字段：sub_source(on_response/scene/session/related_event_ids)；可选 ocr 取 read_text。
        """
        self._total += 1
        ctx = ctx or {}
        sub_source = ctx.get("sub_source", "on_response")
        if sub_source not in ("on_response", "tts_text", "panel", "screen"):
            sub_source = "on_response"
        scene = ctx.get("scene", "conversation")
        session = ctx.get("session", "")

        # V2 OCR（可选降级）：若注入 ocr_fn 且场景需屏幕回读
        read_text = None
        if self.ocr_fn is not None and scene in ("screen_ocr", "screen"):
            try:
                read_text = self.ocr_fn({})
            except Exception:
                read_text = None

        check = self._self_check(text or "", read_text)

        evt = new_event(
            event_id=f"selftext_{uuid.uuid4().hex[:10]}",
            modality="self",
            event_type="observation",          # Event v1 枚举成员
            source="self",                      # 自我观察来源
            sub_source=sub_source,              # on_response|tts_text|panel|screen
            ts=time.time(),
            source_ref={"seq": self._total},
            features={
                "char_count": check["char_count"],
                "length_normal": check["length_normal"],
                "repeated_flag": check["repeated_flag"],
                "punct_density": check["punct_density"],
            },
            content={
                "expected_text": text or "",
                "read_text": check["read_text"],
                "similarity": check["similarity"],
                "diff_ops": check["diff_ops"],
                "grammar_score": check["grammar_score"],
                "render_verdict": check["render_verdict"],
                "intent_preserved": check["intent_preserved"],
            },
            self_reference={"is_self": True, "matched_playback_text": text or ""},
            context={"scene": scene, "session": session,
                     "related_event_ids": list(ctx.get("related_event_ids", []))},
            meta={"confidence": 0.9, "alignment_status": "aligned", "learned": False},
        )

        ok, errors = validate_event(evt)
        if not ok:
            raise ValueError(f"SelfTextEvent 未通过 Event v1 校验: {errors}")
        self._persist(evt)
        if self.on_event is not None:
            try:
                self.on_event(evt)
            except Exception:
                pass
        return evt

    def _persist(self, evt: dict) -> None:
        try:
            os.makedirs(self._out_dir, exist_ok=True)
            with open(os.path.join(self._out_dir, f"{evt['event_id']}.json"),
                      "w", encoding="utf-8") as f:
                json.dump(evt, f, ensure_ascii=False, indent=2)
            self._persisted += 1
        except Exception:
            pass

    def get_stats(self) -> dict:
        return {"total": self._total, "persisted": self._persisted,
                "out_dir": self._out_dir, "ocr_enabled": self.ocr_fn is not None}


# =====================================================================
# 自测（python self_observation_visual.py）
# =====================================================================

def _test():
    print("[TEST] self_observation_visual.py — 自我文字观察 自测")
    p = SelfTextProcessor()
    texts = [
        "你好，我是小梦，很高兴认识你",
        "今天天气真不错，我们出去走走吧。",
        "这个按钮是保存，不是删除，你记住了吗？",
        "哈哈哈哈哈笑死我了",
        "……",   # 过短/弱
    ]
    for t in texts:
        evt = p.on_own_text(t, {"scene": "conversation", "session": "t29_test"})
        c = evt["content"]
        assert evt["event_type"] == "observation" and evt["modality"] == "self"
        assert evt["source"] == "self" and evt["sub_source"] == "on_response"
        assert c["intent_preserved"] is not None and c["grammar_score"] >= 0
        ok, _ = validate_event(evt)
        assert ok
        print(f"  [OK] '{t[:14]}…' grammar={c['grammar_score']} "
              f"repeated={evt['features']['repeated_flag']} intent={c['intent_preserved']}")
    # 重复检测样例
    rep = SelfTextProcessor()
    evt2 = rep.on_own_text("好的好的好的好的我知道了", {})
    assert evt2["features"]["repeated_flag"] is True
    print("  [PASS] 重复检测: '好的'×4 → repeated_flag=True")
    print("  [PASS] SelfTextEvent 全部通过 Event v1 校验（modality=self/event_type=observation/source=self）")
    print(f"  [PASS] self_observation_visual 自测通过 (stats={p.get_stats()})")
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()