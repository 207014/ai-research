# -*- coding: utf-8 -*-
"""
correction_listener.py — 真实用户纠正监听（阶段 1-1.4，任务 t21）

设计依据：
  - T5 设计 §7 改造点⑥（main.py:1418-1429 伪造纠正删除后，改接真实纠正监听；
    conversation_handler 之外挂包装层，不改其源码——红线）
  - 施工方案 v0.2 阶段 1.4（P10：删除伪造纠正，correction_listener 上线）
  - 施工方案仲裁1（Event v1 单一 schema：本模块产出的事件必须过 event_stream.validate_event）

职责：
  1. 对外接口 on_user_input(text, ctx) —— 由外部包装器（主链 lab 在 main.py 调用处接入）提供用户真实输入
  2. 真实纠正判定：
       a) 意图关键词命中（不对/错了/不是/改一下/记住/以后别…）
       b) 同一主题在滑动窗口内重复纠正 ≥2 次（重复纠正强化）
       c) 防误报启发（引用/转述否定降级）
  3. 判定为纠正 → 组装 Event v1（event_type=correction, source=user,
     sub_source 由 ctx 提供：panel（打字输入）/ mic_asr（语音转写））
     → 过 event_stream.validate_event → 入 experience 事件流
  4. learning_store_client 接口预留（阶段 2 落地；缺省写内存日志 + 09_临时/correction_events/ 落盘备份）

红线：本文件为新增文件；不 import / 不修改 conversation_handler.py / main.py / 任何现有模块；
      不 import torch。

验收口径（D10）：5 个真实文本样本（3 纠正 + 2 普通）判定 3/3 识别 + 2/2 不误报；
      产生的事件全部通过 Event v1 校验；判定与事件证据落盘。
"""

import hashlib
import json
import os
import re
import time
import uuid
from collections import deque
from typing import Optional

try:
    from event_stream import EVENT_TYPES, SUB_SOURCES, new_event, validate_event
    _HAS_EVENT_STREAM = True
except ImportError:  # 独立环境（如未部署 event_stream 时）降级本模块自含最小校验
    _HAS_EVENT_STREAM = False

    def validate_event(evt):  # 极简兜底校验（仅保证本模块可独立自测）
        ok = (isinstance(evt, dict) and evt.get("event_id")
              and evt.get("ts") and evt.get("event_type") == "correction"
              and evt.get("source") == "user")
        return ok, ([] if ok else ["missing required correction fields"])

    def new_event(**kw):  # 兜底构造（独立运行时使用）
        base = {"event_id": str(uuid.uuid4())[:8], "ts": time.time()}
        base.update(kw)
        return base

# =====================================================================
# 纠正意图关键词（可扩展；设计为常量表便于配置/审计）
# =====================================================================

CORRECTION_KEYWORDS = [
    "不对", "错了", "搞错", "不是", "改一下", "改成", "应该是", "应当", "正确的说法",
    "记住", "以后别", "不要再", "我说的是", "你听错了", "弄错了", "重来", "重新",
    "忘了我说", "误会了", "理解错了", "更正", "纠正", "道歉前补", "不是这样",
    "别这样", "换一个", "换种", "按我说的",
]

# 反例前缀（引用/转述：不算本机被纠正，防止误报）
_NEGATION_QUOTE_PREFIX = ("他说", "她说", "用户说", "别人说", "刚才说", "“", "「", "他说的是")

# 默认主题窗口（秒）：同一主题重复纠正计数窗口
DEFAULT_TOPIC_WINDOW_S = 600.0
REPEAT_THRESHOLD = 2


# =====================================================================
# 主题提取（字符 bigram 包：鲁棒聚合同话题不同措辞）
# =====================================================================

_STOPWORD_CHARS = set("了的是我你他那 个就也都在有和去不要把被给让用从到对吗呢吧啊呀哦嗯这样一是说还但没会能可很太最更也各只 之 于 与".replace(" ", ""))
_TOPIC_NOISE_WORDS = set(
    "不对 错了 搞错 不是 改一下 改成 应该是 应当 正确的说法 记住 以后别 不要再 我说的是 你听错了 "
    "弄错 重来 重新 忘了我说 误会 理解错 更正 纠正 别这样 换一个 换种 按我说的 还是 那个 这个 这样 一样 "
    "那里 这里 你说 你说的 的话 就 要 是 也 都 得 吧 啊 呢 嘛 哦 嗯 呀".split()
)
# 虚词性 bigram（语气/衔接/指代），不参与主题签名——防"一下/这个"类弱语义 bigram
# 把无关话题误聚合成"重复纠正"
_TOPIC_NOISE_BIGRAMS = {
    "一下", "这个", "那个", "这样", "那里", "这里", "一样", "的话", "什么", "怎么",
    "就是", "但是", "所以", "因为", "如果", "可以", "现在", "然后", "不是", "没有",
    "不要", "已经", "应该", "咱们", "咱们", "什么", "时候", "这么", "那么", "怎么",
    "什么", "一个", "一种", "一些", "有点", "有些",
}


def _char_bigrams(token: str) -> set:
    """token 的字符 bigram 集合；单/双字 token 原样保留。"""
    if len(token) <= 2:
        return {token} if token.strip() else set()
    return {token[i:i + 2] for i in range(len(token) - 1)}


def extract_topic(text: str) -> str:
    """提取主题签名（实义字符 bigram 包，排序拼接）。

    原理：连续中英数字无标点会整句粘连成一个正则 token，词级停用过滤失效；
    改为字符 bigram 后，同话题的相邻表达（如"路径是D盘那个文件夹" vs
    "还是D盘那个文件夹"）share 大量实义 bigram（D盘/文件/夹…），可稳定聚合。
    """
    tokens = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", text)
    bag: set = set()
    for t in tokens:
        if t in _TOPIC_NOISE_WORDS:
            continue  # 纠正语气词/指代词不参与签名（防"不对|路径"式签名漂移）
        for b in _char_bigrams(t):
            if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", b):
                continue
            if b in _TOPIC_NOISE_BIGRAMS:
                continue  # 虚词性 bigram 不参与签名（防弱语义误聚合）
            chars = set(b)
            # 保留含字母数字（如 D盘）或含至少一个非停用字的 bigram；全停用字剔除
            if any(c.isalnum() and not re.match(r"[\u4e00-\u9fff]", c) for c in chars):
                bag.add(b)
            elif any(c not in _STOPWORD_CHARS for c in chars):
                bag.add(b)
    return "|".join(sorted(bag)) or "(none)"


# =====================================================================
# CorrectionListener
# =====================================================================

class CorrectionListener:
    """
    真实用户纠正监听器。

    使用方式（主链 lab 接入，示例）：
        listener = CorrectionListener()
        # 在 main.py 调用 conv_handler.handle_user_input 的位置包一层（不改 conversation_handler）：
        #   resp = conv_handler.handle_user_input(text, speaker_id)   # 原调用
        #   listener.on_user_input(text, {"source": "panel", "session": session_id})   # 新增包装
        #   res = listener.feed(msg, ctx)  # 同义接口
    """

    def __init__(self, topic_window_s: float = DEFAULT_TOPIC_WINDOW_S,
                 repeat_threshold: int = REPEAT_THRESHOLD,
                 on_correction: Optional[callable] = None,
                 store_client: Optional[object] = None,
                 out_dir: str = ""):
        """
        Args:
            on_correction: 可选回调 on_correction(evt_dict)——发布成功的事件回调
            store_client:  可选的 learning_store_client（阶段 2 实现；预留接口）
            out_dir:       事件落盘目录（缺省 <CORE>/09_临时/correction_events）
        """
        self.topic_window_s = topic_window_s
        self.repeat_threshold = repeat_threshold
        self.on_correction = on_correction
        self._store = store_client  # 预留：阶段2 由 set_store_client() 注入
        self._out_dir = out_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "09_临时", "correction_events")

        # 主题纠正计数：topic -> deque[ts, text, matched]
        self._topic_history: dict = {}
        self._total_inputs = 0
        self._corrections = 0
        self._rejected = 0

    # ------------------------------------------------------------------
    # 预留存储接口（阶段 2 由 learning_store_client 注入）
    # ------------------------------------------------------------------

    def set_store_client(self, store_client: object) -> None:
        """注入 learning_store_client（阶段 2 落地后调用；接口预留）。"""
        self._store = store_client

    def _persist(self, evt: dict) -> None:
        """事件持久化：优先走 experience 存储客户端；缺省落盘 09_临时/correction_events/。"""
        try:
            if self._store is not None and hasattr(self._store, "record_event"):
                self._store.record_event(evt)
                return
        except Exception:
            pass
        try:
            os.makedirs(self._out_dir, exist_ok=True)
            path = os.path.join(self._out_dir, f"{evt.get('event_id', 'corr')}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(evt, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # 落盘失败不影响判定流程

    # ------------------------------------------------------------------
    # 判定核心
    # ------------------------------------------------------------------

    def _match_keyword(self, text: str) -> Optional[str]:
        """关键词命中检测（含引述降级）。返回命中的关键词或 None。"""
        # 引述/转述降级：若文本以引述前缀开头，说明是引用他人的话，不算本机被纠正
        for p in _NEGATION_QUOTE_PREFIX:
            if text.strip().startswith(p):
                return None
        for kw in CORRECTION_KEYWORDS:
            if kw in text:
                return kw
        return None

    def _update_topic_count(self, topic_key: str, ts: float, text: str,
                            kw_hit: bool) -> tuple:
        """按实义词包交集聚合主题窗口计数。返回 (累计次数, 组内关键词命中数)。

        同主题表达（如"路径是D盘那个文件夹" vs "还是D盘那个文件夹"）经
        extract_topic 得到不同排序串，但 token 包有交集（D盘/文件/夹）→ 归入同一组。
        （none 组不聚合：无实义词的纯语气文本各自计数。）
        """
        bag = set(topic_key.split("|")) - {""}
        # 清理过期窗口
        for k in list(self._topic_history.keys()):
            q = self._topic_history[k]
            while q and ts - q[0][0] > self.topic_window_s:
                q.popleft()
            if not q:
                del self._topic_history[k]
        # 找现有交集组（无实义词 → 不聚合，独立计数）
        target = None
        if bag:
            for k in self._topic_history:
                kset = set(k.split("|")) - {""}
                if kset and bag & kset:
                    target = k
                    break
        if target is None:
            target = topic_key
            self._topic_history.setdefault(target, deque())
        self._topic_history[target].append((ts, text, kw_hit))
        cnt = len(self._topic_history[target])
        kw_hits = sum(1 for item in self._topic_history[target] if item[2])
        return cnt, kw_hits

    def detect(self, text: str, ts: Optional[float] = None) -> dict:
        """
        对单条用户文本做纠正检测（判定核心，独立可测）。

        Returns:
            dict {is_correction, keyword, topic, repeat_count, reason, confidence}
        """
        if not text or not text.strip():
            return {"is_correction": False, "reason": "empty", "confidence": 0.0}
        ts = time.time() if ts is None else ts
        topic = extract_topic(text)
        kw = self._match_keyword(text)
        group_count, group_kw_hits = self._update_topic_count(topic, ts, text, kw is not None)

        if kw is not None:
            return {
                "is_correction": True, "keyword": kw, "topic": topic,
                "repeat_count": group_count, "reason": f"keyword:{kw}",
                "confidence": 0.9 if group_count < 2 else 0.97,
            }
        # 重复纠正：同主题组内已有 ≥1 次显式关键词纠正且组累计 ≥ 阈值 →
        # 当前无关键词文本也判为纠正（防普通对话主题词巧合误报：无显式纠正证据不判）
        if group_count >= self.repeat_threshold and group_kw_hits >= 1:
            return {
                "is_correction": True, "keyword": None, "topic": topic,
                "repeat_count": group_count,
                "reason": f"repeat_topic:{group_count}(kw_hits={group_kw_hits})",
                "confidence": 0.8 + 0.05 * min(group_kw_hits, 4),
            }
        return {
            "is_correction": False, "keyword": None, "topic": topic,
            "repeat_count": group_count, "reason": "no_signal", "confidence": 0.1,
        }

    # ------------------------------------------------------------------
    # 对外接口（主链包装器调用）
    # ------------------------------------------------------------------

    def on_user_input(self, text: str, ctx: Optional[dict] = None) -> Optional[dict]:
        """
        对外接口：接收用户真实输入文本 + 上下文，返回事件（判定为纠正时）或 None。

        Args:
            text: 用户输入文本（真实对话输入；panel 打字或 mic_asr 语音转写）
            ctx: 上下文 dict，支持字段：
                 sub_source: "panel" | "mic_asr"（缺省 panel）
                 session: 会话标识（可选）
                 task: 任务标识（可选）
                 scene: 场景（可选，缺省 "conversation"）

        Returns:
            Event v1 dict（correction）——若判定为纠正；否则 None。
            事件已过 validate_event 校验；发布回调 on_correction 触发。
        """
        self._total_inputs += 1
        ctx = ctx or {}
        sub_source = ctx.get("sub_source", "panel")
        if sub_source not in ("panel", "mic_asr"):
            sub_source = "panel"  # 枚举安全兜底
        ts = time.time()

        det = self.detect(text, ts=ts)
        if not det["is_correction"]:
            return None

        self._corrections += 1

        evt = new_event(
            event_id=f"corr_{uuid.uuid4().hex[:10]}",
            modality="text",                 # panel 打字输入（文字模态）
            event_type="correction",          # EVENT_TYPES 枚举成员
            source="user",                    # 用户来源（信任权重 user=1.0）
            sub_source=sub_source,            # panel | mic_asr（枚举成员）
            ts=ts,
            source_ref={"seq": self._corrections, "input_hash": self._md5(text)},
            features={"keyword": det.get("keyword"), "repeat_count": det.get("repeat_count", 0)},
            content={
                "user_text": text,
                "normalized": text.strip(),
                "reason": det.get("reason", ""),
                "topic": det.get("topic", ""),
            },
            context={"scene": ctx.get("scene", "conversation"),
                     "session": ctx.get("session", ""),
                     "task": ctx.get("task", ""), "intent": ""},
            meta={"confidence": det.get("confidence", 0.9),
                  "alignment_status": "aligned", "learned": False},
        )

        # Event v1 校验（仲裁1：一切事件先过校验器）
        ok, errors = validate_event(evt)
        if not ok:
            self._rejected += 1
            print(f"  [CorrectionListener] 事件校验失败（不应发生，属于缺陷）: {errors}")
            return None

        self._persist(evt)
        if self.on_correction is not None:
            try:
                self.on_correction(evt)
            except Exception:
                pass
        return evt

    # 兼容别名（供外部包装器按习惯命名调用）
    feed = on_user_input

    @staticmethod
    def _md5(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        return {
            "total_inputs": self._total_inputs,
            "corrections": self._corrections,
            "rejected": self._rejected,
            "topics_tracked": len(self._topic_history),
            "keywords_total": len(CORRECTION_KEYWORDS),
            "out_dir": self._out_dir,
        }


# =====================================================================
# 自测（python correction_listener.py）
# =====================================================================

def _test():
    """独立自测：3 纠正 + 2 普通 + 重复纠正降级/强化。"""
    print("[TEST] correction_listener.py — 真实纠正监听 自测")
    listener = CorrectionListener()

    samples = [
        ("不对，我说的是红色那个，不是蓝色的", True, "keyword"),
        ("你错了，这个按钮是保存，不是删除，改一下", True, "keyword"),
        ("以后别用这个称呼了，叫我小梦就好，记住", True, "keyword"),
        ("今天天气真好，我们出去玩吧", False, None),
        ("帮我查一下明天的天气预报", False, None),
    ]
    ok_cnt = 0
    for text, expect, kind in samples:
        det = listener.detect(text)
        assert det["is_correction"] == expect, f"判定错误: {text} -> {det}"
        ok_cnt += 1
        print(f"  [OK] {'纠正' if expect else '普通'}（{kind}）: {text[:24]} → {det['reason']}")
    print(f"  [PASS] 判定 3/3 识别 + 2/2 不误报（{ok_cnt}/5）")

    # 重复纠正强化：同一主题两次
    t0 = time.time()
    r1 = listener.detect("不对，路径是D盘那个文件夹", ts=t0)
    assert r1["is_correction"] and r1["repeat_count"] == 1
    r2 = listener.detect("错了，还是D盘那个文件夹", ts=t0 + 30)
    assert r2["is_correction"] and r2["repeat_count"] == 2 and r2["confidence"] > 0.9
    print(f"  [PASS] 重复纠正聚合: 同主题第2次 repeat_count=2, confidence={r2['confidence']:.2f}")

    # 引述降级（不算被纠正）
    rq = listener.detect("他说不对，那是他的观点", ts=t0 + 60)
    assert not rq["is_correction"], f"引述不应判为纠正: {rq}"
    print("  [PASS] 引述降级: '他说不对…' 不误报")

    # 事件组装 + 校验
    evt = listener.on_user_input("不对，记住了，以后用这个", {"sub_source": "panel", "session": "t18_test"})
    assert evt is not None and evt["event_type"] == "correction" and evt["source"] == "user"
    assert evt["sub_source"] == "panel" and "hash" in evt
    ok, errors = validate_event(evt)
    assert ok, f"事件未过 Event v1 校验: {errors}"
    print(f"  [PASS] 事件组装: event_id={evt['event_id']} modality={evt['modality']} "
          f"sub_source={evt['sub_source']} confidence={evt['meta']['confidence']}")

    print(f"  [PASS] correction_listener 自测通过 (stats={listener.get_stats()})")
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()