"""内部语言皮层适配器的边界测试。"""
from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent
MODULE = "internal_language_cortex"
FORBIDDEN = {
    "conversation_handler", "knowledge_retriever", "language_engine", "tts",
    "audio", "visual", "vision", "template", "templates", "keyword",
    "keywords",
}


def test_import_has_no_side_effect_and_does_not_load_forbidden_modules(monkeypatch):
    before = set(sys.modules)
    for name in list(sys.modules):
        if name == MODULE:
            del sys.modules[name]
    mod = importlib.import_module(MODULE)
    assert set(sys.modules) - before <= {MODULE}
    newly_loaded = set(sys.modules) - before
    assert not any(any(part in name.lower() for part in FORBIDDEN)
                   for name in newly_loaded)
    tree = ast.parse((ROOT / "internal_language_cortex.py").read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0].lower()
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert not imported & FORBIDDEN
    assert "lm_model" not in imported
    assert hasattr(mod, "InternalLanguageCortex")


def test_continuous_text_events_count_and_change_json_state():
    from internal_language_cortex import InternalLanguageCortex

    cortex = InternalLanguageCortex()
    first = cortex.perceive({"source": "user", "role": "perception",
                             "revision": 3, "event_id": "e1", "stream_id": "user-1",
                             "sequence": 1, "content": "一"})
    second = cortex.perceive({"source": "book", "role": "perception",
                              "revision": 4, "event_id": "e2", "stream_id": "book-1",
                              "sequence": 1, "content": {"text": "二"}})
    assert first["event_count"] == 1
    assert second["event_count"] == 2
    assert second["text_updates"] == 2
    assert second["candidate_text"] == "二"
    assert second["candidates"] == ["一", "二"]
    assert second["streams"]["book-1"] == {"last_sequence": 1, "text": "二"}
    assert second["streams"]["user-1"] == {"last_sequence": 1, "text": "一"}
    json.dumps(second, ensure_ascii=False, allow_nan=False)
    assert cortex.express({"kind": "observe"}) == {"source": "abstain", "content": None}


def test_no_model_abstains_and_train_is_not_defaulted():
    from internal_language_cortex import InternalLanguageCortex

    cortex = InternalLanguageCortex()
    assert cortex.express("intent") == {"source": "abstain", "content": None}
    with pytest.raises(RuntimeError):
        cortex.train_candidate(["文本语料"])


def test_timeline_preserves_global_user_self_user_order_and_all_provenance():
    from internal_language_cortex import InternalLanguageCortex, render_timeline_context

    cortex = InternalLanguageCortex()
    cortex.perceive({"source": "user", "role": "perception", "stream_id": "chat",
                     "sequence": 1, "revision": 1, "event_id": "u1", "text": "用户"})
    cortex.perceive({"source": "self", "role": "expression_feedback", "stream_id": "self",
                     "sequence": 1, "revision": 2, "event_id": "s1", "text": "自答"})
    cortex.perceive({"source": "user", "role": "correction", "stream_id": "chat",
                     "sequence": 2, "revision": 3, "event_id": "u2", "text": "修正"})
    state = cortex.get_state()
    assert [(item["source"], item["role"], item["text"])
            for item in state["timeline"]] == [
                ("user", "perception", "用户"),
                ("self", "expression_feedback", "自答"),
                ("user", "correction", "修正"),
            ]
    assert render_timeline_context(state) == "用户<EOS>自答<EOS>修正"
    assert state["streams"]["chat"]["text"] == "用户修正"
    assert state["streams"]["self"]["text"] == "自答"
    assert state["total_chars"] == 6
    assert state["first_sequence"] == 1 and state["last_sequence"] == 3


def test_book_and_dialogue_interleave_and_expression_receives_ordered_context():
    from internal_language_cortex import InternalLanguageCortex

    seen = []
    def express(intent, state):
        seen.append(state["timeline_context"])
        return "回答"

    cortex = InternalLanguageCortex(expression=express)
    for event in (
        {"source": "book", "stream_id": "book", "sequence": 1, "text": "书一"},
        {"source": "user", "stream_id": "chat", "sequence": 1, "text": "问"},
        {"source": "book", "stream_id": "book", "sequence": 2, "text": "书二"},
    ):
        cortex.perceive(event)
    assert cortex.express({"kind": "reply"})["content"] == "回答"
    assert seen == ["书一<EOS>问<EOS>书二"]


def test_budget_keeps_active_context_bounded_but_counters_and_hash_continuous():
    from internal_language_cortex import InternalLanguageCortex

    cortex = InternalLanguageCortex(timeline_char_budget=5, stream_char_budget=4)
    cortex.perceive({"source": "user", "stream_id": "chat", "sequence": 1, "text": "甲乙"})
    first_hash = cortex.get_state()["rolling_hash"]
    cortex.perceive({"source": "book", "stream_id": "book", "sequence": 1, "text": "丙丁戊"})
    state = cortex.get_state()
    assert len(state["timeline_context"]) <= 5
    assert len(state["streams"]["book"]["text"]) <= 4
    assert state["event_count"] == 2 and state["total_chars"] == 5
    assert state["rolling_hash"] != first_hash
    assert state["first_sequence"] == 1 and state["last_sequence"] == 2
    assert len(state["timeline"]) <= 2


def test_restore_strictly_checks_budget_and_hash():
    from internal_language_cortex import InternalLanguageCortex

    cortex = InternalLanguageCortex(timeline_char_budget=20)
    cortex.perceive({"source": "user", "stream_id": "chat", "sequence": 1, "text": "甲"})
    snapshot = cortex.snapshot()
    restored = InternalLanguageCortex(timeline_char_budget=20)
    assert restored.restore(snapshot) == snapshot
    bad_hash = dict(snapshot)
    bad_hash["rolling_hash"] = "f" * 64
    with pytest.raises(ValueError, match="hash"):
        restored.restore(bad_hash)
    with pytest.raises(ValueError, match="budget"):
        InternalLanguageCortex(timeline_char_budget=21).restore(snapshot)


def test_invalid_event_source_and_expression_source_are_rejected():
    from internal_language_cortex import InternalLanguageCortex

    cortex = InternalLanguageCortex()
    with pytest.raises(ValueError):
        cortex.perceive({"source": "retriever", "content": "不要接受"})
    with pytest.raises(ValueError):
        cortex.perceive({"source": "user", "role": "bad", "content": "不要接受"})

    def bad_expression(intent, state):
        return {"source": "template", "content": "伪回答"}

    with pytest.raises(ValueError):
        cortex.__class__(expression=bad_expression).express("intent")


def test_model_raw_output_is_preserved_when_model_self_gates_to_none():
    from internal_language_cortex import InternalLanguageCortex

    class GatingModel:
        last_raw_output = "模型乱码"

        def express(self, intent, state):
            return None

    cortex = InternalLanguageCortex(model=GatingModel())
    assert cortex.express({"content": "显式输入"}) == {
        "source": "abstain", "content": None,
    }
    trace = cortex.last_output_trace
    assert trace["raw_model_output"] == "模型乱码"
    assert trace["output_status"] == "ABSTAINED"
    assert trace["structural_integrity"] is False


@pytest.mark.parametrize("bad_output", [
    "", "   ", "生成<UNK>失败", "生成<EOS>失败", "正常\x00坏", "啊啊", "啊啊啊啊", "！！！！！！", "。。。。。。",
    "我们在我们在我们在我们在我们在我们在", "这个人这个人这个人这个人这个人",
])
def test_invalid_or_degenerate_string_output_strictly_abstains(bad_output):
    from internal_language_cortex import InternalLanguageCortex

    cortex = InternalLanguageCortex(expression=lambda intent, state: bad_output)
    assert cortex.express({"content": "显式输入"}) == {
        "source": "abstain", "content": None,
    }
    assert cortex.get_state()["expression_records"] == []


def test_explicit_expression_receives_continuous_stream_context_and_intent_content():
    from internal_language_cortex import InternalLanguageCortex

    seen = []

    def express(intent, state):
        seen.append((intent, state["streams"]))
        return {"source": "internal_expression", "content": "显式表达"}

    cortex = InternalLanguageCortex(expression=express)
    cortex.perceive({"source": "book", "revision": 8, "stream_id": "book",
                     "sequence": 1, "content": "甲"})
    cortex.perceive({"source": "book", "revision": 9, "stream_id": "book",
                     "sequence": 2, "content": "乙"})
    cortex.perceive({"source": "user", "revision": 10, "stream_id": "user",
                     "sequence": 1, "content": "你"})
    intent = {"content": "甲乙你", "context": {"stream": "book/user"}}
    output = cortex.express(intent)
    assert output == {"source": "internal_expression", "content": "显式表达", "revision": 11}
    assert seen == [(intent, {
        "book": {"last_sequence": 2, "text": "甲乙"},
        "user": {"last_sequence": 1, "text": "你"},
    })]
    record = cortex.get_state()["expression_records"][0]
    assert record["source"] == "internal_expression"
    assert record["revision"] == 11
    assert record["content_source"] == "intent.content"
    assert record["stream_context"] == seen[0][1]


def test_snapshot_restore_round_trip_and_isolation():
    from internal_language_cortex import InternalLanguageCortex

    cortex = InternalLanguageCortex()
    cortex.perceive({"source": "self", "role": "expression_feedback",
                     "revision": 2, "content": "反馈"})
    snap = cortex.snapshot()
    cortex.perceive({"source": "user", "revision": 3, "content": "新输入"})
    restored = cortex.restore(snap)
    assert restored == snap
    assert cortex.get_state() == snap
    snap["candidates"].append("外部修改")
    assert "外部修改" not in cortex.get_state()["candidates"]
    with pytest.raises((TypeError, ValueError)):
        cortex.set_state({"schema": "wrong"})


def test_train_candidate_is_thin_wrapper_and_returns_real_result():
    from internal_language_cortex import InternalLanguageCortex

    class Model:
        def __init__(self):
            self.calls = []

        def train_on_corpus(self, texts):
            self.calls.append(texts)
            return {"loss_dropped": False, "final_loss": 7.0}

    model = Model()
    cortex = InternalLanguageCortex(model=model)
    texts = ["真实语料"]
    result = cortex.train_candidate(texts)
    assert result == {"loss_dropped": False, "final_loss": 7.0}
    assert model.calls == [texts]
