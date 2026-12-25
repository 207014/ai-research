import json

import pytest

from integrated_subject import (
    ActionIntent,
    DecisionPlan,
    ExpressionIntent,
    IntegratedSubject,
    PersistenceError,
)


class Organ:
    def __init__(self, name, calls, fail=False):
        self.name, self.calls, self.fail = name, calls, fail
        self.count = 0

    def process(self, event, state):
        self.calls.append((self.name, event.source, event.sequence))
        self.count += 1
        if self.fail:
            raise RuntimeError("organ failure")
        return {"content": event.content, "seen": self.count}

    def snapshot(self):
        return {"count": self.count}

    def restore(self, state):
        self.count = state["count"]


class Cortex(Organ):
    def perceive(self, event, state):
        self.calls.append(("language_cortex.perceive", event.source, event.sequence))
        self.count += 1
        if self.fail:
            raise RuntimeError("perception failure")
        return {"content": event.content, "seen": self.count}

    def express(self, intent, state):
        self.calls.append(("language_cortex.express", intent.revision, intent.content))
        return {"source": "internal_expression", "content": "answer"}


def make_subject(fail=None):
    calls = []
    names = ["attention", "belief", "affect", "memory", "goals", "metacognition"]
    organs = {name: Organ(name, calls, fail == name) for name in names}
    organs["language_cortex"] = Cortex("language_cortex", calls, fail == "language_cortex")
    return IntegratedSubject("subject-1", organs), calls, organs


def test_input_expression_self_readback_is_one_transaction():
    subject, calls, _ = make_subject()
    receipt = subject.tick(book="chapter", user="question", expression=True)
    assert receipt.status == "COMMITTED"
    assert receipt.revision == 1
    assert [e.source for e in receipt.events] == ["book", "user", "self"]
    assert receipt.expression.source == "internal_expression"
    assert [x[0] for x in calls] == [
        "attention", "language_cortex.perceive", "belief", "affect", "memory", "goals", "metacognition",
        "attention", "language_cortex.perceive", "belief", "affect", "memory", "goals", "metacognition",
        "language_cortex.express",
        "attention", "language_cortex.perceive", "belief", "affect", "memory", "goals", "metacognition",
    ]
    assert dict(subject.cursors) == {"book": 1, "user": 1, "self": 1}


def test_correction_uses_user_stream_and_updates():
    subject, _, _ = make_subject()
    assert subject.tick(user="wrong").status == "COMMITTED"
    correction = subject.tick(correction="correct")
    assert correction.status == "COMMITTED"
    assert correction.events[0].role == "correction"
    assert subject.cursors["user"] == 2


def test_failure_rolls_back_revision_cursor_snapshot_and_organs():
    subject, _, organs = make_subject(fail="memory")
    before = subject.snapshot()
    receipt = subject.tick(user="x", expression=True)
    assert receipt.status == "INCONCLUSIVE"
    assert subject.snapshot() == before
    assert subject.revision == 0 and dict(subject.cursors) == {}
    assert organs["attention"].count == 0


def test_idempotent_duplicate_and_reject_wrong_order():
    subject, _, _ = make_subject()
    first = subject.tick(user="same")
    duplicate = subject.tick(event=first.events[0])
    assert duplicate == first
    assert subject.revision == 1
    gap = subject.tick(event=subject.make_event("user", "gap", sequence=3))
    assert gap.status == "INCONCLUSIVE"
    assert subject.cursors["user"] == 1
    backwards = subject.tick(event=subject.make_event("user", "back", sequence=1))
    assert backwards.status == "INCONCLUSIVE"


def test_multiple_streams_have_independent_contiguous_cursors():
    subject, _, _ = make_subject()
    receipt = subject.tick(book="b", user="u")
    assert receipt.status == "COMMITTED"
    assert dict(subject.cursors) == {"book": 1, "user": 1}


def test_save_restore_and_json_safe_state(tmp_path):
    subject, _, _ = make_subject()
    subject.tick(book="b", user="u", expression=True)
    path = tmp_path / "subject.json"
    subject.save(path)
    restored = IntegratedSubject.restore(path, make_subject()[0].organs)
    assert restored.subject_id == subject.subject_id
    assert restored.revision == subject.revision
    assert dict(restored.cursors) == dict(subject.cursors)
    json.dumps(restored.snapshot().to_dict(), ensure_ascii=False)
    assert restored.tick(event=subject.journal[0]).status == "COMMITTED"


def test_corrupted_snapshot_is_rejected(tmp_path):
    subject, _, _ = make_subject()
    subject.tick(user="x")
    path = tmp_path / "subject.json"
    subject.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["journal"][0]["content"] = "tampered"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(PersistenceError):
        IntegratedSubject.restore(path, make_subject()[0].organs)


def test_expression_source_is_fail_closed():
    subject, _, organs = make_subject()

    def bad_express(intent, state):
        return {"source": "tts", "content": "forbidden"}

    organs["language_cortex"].express = bad_express
    receipt = subject.tick(user="x", expression=True)
    assert receipt.status == "INCONCLUSIVE"
    assert subject.revision == 0


def test_immutable_contracts_and_forbidden_adapter():
    subject, _, _ = make_subject()
    event = subject.make_event("user", "x")
    with pytest.raises((AttributeError, TypeError)):
        event.source = "book"

    class KnowledgeRetriever:
        pass

    with pytest.raises(TypeError):
        IntegratedSubject("bad", {"memory": KnowledgeRetriever()})


def test_decision_plan_hash_is_stable_and_action_expression_share_plan():
    subject, _, _ = make_subject()
    action = ActionIntent("subject-1", 1, action={"kind": "observe"})
    first = subject.make_decision_plan("内容", goal_ref="g", action_intent=action,
                                      expected_outcome="done")
    second = subject.make_decision_plan("内容", goal_ref="g", action_intent=action,
                                       expected_outcome="done")
    assert first.plan_id == second.plan_id
    assert len(first.plan_id) == 64
    assert first.plan_id == DecisionPlan.from_dict(first.to_dict()).plan_id


def test_organs_receive_staged_revision_and_self_is_bound_to_plan():
    subject, calls, _ = make_subject()
    receipt = subject.tick(user="内容", expression=True)
    assert receipt.status == "COMMITTED"
    assert all(event.revision == 1 for event in receipt.events)
    assert all(event.metadata["subject_revision"] == 1 for event in receipt.events)
    assert len({event.metadata["plan_id"] for event in receipt.events}) == 1
    assert subject.plan is not None
    assert subject.plan.plan_id == receipt.events[0].metadata["plan_id"]
    assert subject.snapshot().plan["plan_id"] == subject.plan.plan_id
    assert subject.snapshot().plan["expression_intent"]["plan_id"] == subject.plan.plan_id
    assert subject.snapshot().plan["expression_intent"]["subject_revision"] == receipt.revision


def test_forged_stale_or_other_expression_intent_is_rejected():
    subject, _, organs = make_subject()
    stale = ExpressionIntent("subject-1", 0, "内容")
    organs["goals"].form_expression_intent = lambda state, event: stale
    receipt = subject.tick(user="内容", expression=True)
    assert receipt.status == "INCONCLUSIVE"
    assert subject.revision == 0

    other = ExpressionIntent("other", 1, "内容")
    organs["goals"].form_expression_intent = lambda state, event: other
    receipt = subject.tick(user="内容", expression=True)
    assert receipt.status == "INCONCLUSIVE"
    assert subject.revision == 0


def test_empty_content_expression_strictly_abstains_without_calling_cortex():
    subject, _, organs = make_subject()
    called = []
    organs["language_cortex"].express = lambda *args: called.append(True)
    receipt = subject.tick(user={"not_text": True}, expression=True)
    assert receipt.status == "COMMITTED"
    assert receipt.expression.source == "abstain"
    assert receipt.expression.status == "ABSTAINED"
    assert called == []
