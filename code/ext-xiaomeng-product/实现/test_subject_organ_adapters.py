import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from language_growth_ablation import AblationEpisode, ComposeAblationEvaluator
from integrated_subject import IntegratedSubject, SubjectEvent
from subject_organ_adapters import (
    AffectAdapter,
    AttentionAdapter,
    BeliefAdapter,
    LanguageGrowthAdapter,
    MemoryAdapter,
    MetaCognitionAdapter,
    _ExplicitMiniLM,
    build_language_subject,
    train_language_checkpoint,
)


ROOT = Path(__file__).resolve().parent


def test_build_isolated_existing_organs_and_real_state_updates():
    subject = build_language_subject("adapter-test")
    assert isinstance(subject, IntegratedSubject)
    assert set(subject.organs) == {
        "attention", "language_cortex", "belief", "affect", "memory", "goals", "metacognition"
    }
    before = subject.snapshot().to_dict()
    receipt = subject.tick(book="甲")
    assert receipt.status == "COMMITTED"
    after = subject.snapshot().to_dict()
    for name in ("language_cortex", "belief", "affect", "memory", "metacognition"):
        assert before["organ_states"].get(name) != after["organ_states"].get(name)
    assert after["organ_states"]["memory"]["state"]["last_store"]["status"] in {"rejected", "written", "skipped"}
    json.dumps(after, ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize("generated", [
    "", "<UNK>", "文本<EOS>", "正文\x01", "字字字字", "！！！！！！",
])
def test_explicit_minilm_abstains_on_invalid_generated_output(generated):
    adapter = object.__new__(_ExplicitMiniLM)
    adapter._special_tokens = ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<ZH>")
    adapter.model = types.SimpleNamespace(generate=lambda *args, **kwargs: generated)

    assert adapter.express({"content": "干净输入"}, {}) is None


def test_explicit_minilm_accepts_clean_generated_output():
    adapter = object.__new__(_ExplicitMiniLM)
    adapter._special_tokens = ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<ZH>")
    adapter.model = types.SimpleNamespace(generate=lambda *args, **kwargs: "这是干净的显式生成。")

    assert adapter.express({"content": "干净输入"}, {}) == "这是干净的显式生成。"


def test_explicit_minilm_passes_plan_bound_subject_state_to_model():
    adapter = object.__new__(_ExplicitMiniLM)
    adapter._special_tokens = ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<ZH>")
    calls = {}

    class SubjectModel:
        def generate_subject(self, prefix, *, subject_state, **kwargs):
            calls.update({"prefix": prefix, "subject_state": subject_state, "kwargs": kwargs})
            return "这是主体状态表达。"

    adapter.model = SubjectModel()
    intent = {
        "subject_id": "s1", "revision": 3, "subject_revision": 3,
        "plan_id": "a" * 64, "content": "内容",
        "intuition_state_ref": {"count": 3, "last": {"state": [0.1, 0.2]}},
    }
    state = {"subject_id": "s1", "subject_revision": 3,
             "plan": {"plan_id": "a" * 64}}
    assert adapter.express(intent, state) == "这是主体状态表达。"
    assert calls["prefix"] == "内容"
    assert calls["subject_state"]["plan_id"] == "a" * 64
    assert calls["subject_state"]["intuition_state_ref"]["last"]["state"] == [0.1, 0.2]


def test_checkpoint_training_reuses_vocab_cfg_and_writes_new_candidate(monkeypatch, tmp_path):
    init_checkpoint = tmp_path / "existing.pt"
    init_checkpoint.write_bytes(b"self-built-minilm")
    output_dir = tmp_path / "new-candidate"
    source_vocab = {
        "itos": ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "甲", "乙", "丙", "丁"],
        "vocab_size": 8,
    }
    source_cfg = {"block_size": 8, "n_layer": 1}
    calls = {}

    class FakeTokenizer:
        def __init__(self, vocab):
            self.vocab = {"itos": list(vocab["itos"]), "vocab_size": vocab["vocab_size"]}
            self.stoi = {token: index for index, token in enumerate(self.vocab["itos"])}

        @classmethod
        def from_dict(cls, vocab):
            calls["loaded_vocab"] = vocab
            return cls(vocab)

        def to_dict(self):
            return {"itos": list(self.vocab["itos"]), "vocab_size": self.vocab["vocab_size"]}

        def encode(self, text):
            return [self.stoi.get(char, self.stoi["<UNK>"]) for char in text]

    class FakeMiniLM:
        def __init__(self, tokenizer, cfg, device):
            self.tokenizer = tokenizer
            self.cfg = dict(cfg)
            calls["constructed"] = {"cfg": dict(cfg), "device": device}

        def load(self, path):
            calls["loaded_checkpoint"] = path

        def train_on_corpus(self, texts, **kwargs):
            calls["trained"] = {"texts": list(texts), **kwargs}
            return {"saved_path": str(Path(kwargs["save_dir"]) / "lm_ckpt_best.pt")}

    fake_torch = types.ModuleType("torch")
    fake_torch.load = lambda *args, **kwargs: {
        "state": {"weight": "fake"}, "cfg": source_cfg, "vocab": source_vocab,
    }
    fake_lm = types.ModuleType("lm_model")
    fake_lm.CharTokenizer = FakeTokenizer
    fake_lm.MiniLM = FakeMiniLM
    fake_lm.create_lm = lambda **kwargs: pytest.fail("continued training rebuilt the model")
    fake_text_sense = types.ModuleType("text_sense")
    fake_text_sense.read_document = lambda *args, **kwargs: types.SimpleNamespace(
        text="甲乙丙丁新",
        paragraph_boundaries=[types.SimpleNamespace(start=0, end=5)],
        document_id="doc-1",
        content_sha256="document-hash",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "lm_model", fake_lm)
    monkeypatch.setitem(sys.modules, "text_sense", fake_text_sense)

    result = train_language_checkpoint(
        "explicit.txt", str(output_dir), max_epochs=1, batch_size=2,
        device="cpu", init_checkpoint=str(init_checkpoint),
    )

    assert calls["loaded_vocab"] == source_vocab
    assert calls["constructed"] == {"cfg": source_cfg, "device": "cpu"}
    assert calls["loaded_checkpoint"] == str(init_checkpoint.resolve())
    assert calls["trained"]["tokenizer"].to_dict() == source_vocab
    assert calls["trained"]["save_dir"] == str(output_dir.resolve())
    assert result["init_checkpoint"] == str(init_checkpoint.resolve())
    assert result["init_checkpoint_sha256"] == hashlib.sha256(
        init_checkpoint.read_bytes()).hexdigest()
    assert result["candidate_kind"] == "continued_candidate"
    assert result["fresh_candidate"] is False
    assert result["unknown_token_count"] == 1
    assert isinstance(result["model_identity"], str) and len(result["model_identity"]) == 64
    assert result["semantic_understanding"] is False
    assert result["subject_learned"] is False


def test_language_cortex_without_checkpoint_abstains_and_does_not_generate():
    subject = build_language_subject("abstain-test")
    receipt = subject.tick(user="用户输入", expression=True)
    assert receipt.status == "COMMITTED"
    assert receipt.expression is not None
    assert receipt.expression.source == "abstain"
    assert receipt.expression.status == "ABSTAINED"
    assert not any(event.source == "self" for event in receipt.events)


def test_explicit_expression_sees_book_user_streams_and_self_readback_transaction():
    subject = build_language_subject("continuous-expression-test")
    seen = []

    def express(intent, state):
        seen.append((intent.content, state["streams"]))
        return {"source": "internal_expression", "content": "表达"}

    subject.organs["language_cortex"]._expression = express
    assert subject.tick(book="甲").status == "COMMITTED"
    assert subject.tick(book="乙").status == "COMMITTED"
    assert subject.tick(user="你").status == "COMMITTED"
    assert subject.tick(user="好", expression=True).status == "COMMITTED"
    receipt = subject.tick(user="吗", expression=True)

    assert receipt.status == "COMMITTED"
    assert receipt.expression.source == "internal_expression"
    assert [event.source for event in receipt.events] == ["user", "self"]
    assert {event.transaction_id for event in receipt.events} == {receipt.transaction_id}
    assert seen[-1] == ("甲乙表达你好吗", {
        "book": {"last_sequence": 2, "text": "甲乙"},
        "self": {"last_sequence": 1, "text": "表达"},
        "user": {"last_sequence": 3, "text": "你好吗"},
    })
    record = subject.organs["language_cortex"].get_state()["expression_records"][-1]
    assert record["content_source"] == "intent.content"
    assert record["stream_context"] == seen[-1][1]


def test_snapshot_restore_preserves_all_adapter_organ_state(tmp_path):
    subject = build_language_subject("restore-test")
    assert subject.tick(book="甲乙").status == "COMMITTED"
    path = tmp_path / "subject.json"
    subject.save(path)
    restored = build_language_subject(checkpoint_paths={"subject": str(path)})
    assert restored.snapshot().to_dict() == subject.snapshot().to_dict()
    assert restored.tick(book="丙").status == "COMMITTED"
    assert restored.revision == 2


def test_organ_failure_rolls_back_all_real_objects():
    subject = build_language_subject("rollback-test")
    before = subject.snapshot().to_dict()
    original = subject.organs["memory"].process

    def fail(event, state=None):
        original(event, state)
        raise RuntimeError("injected organ failure")

    subject.organs["memory"].process = fail
    receipt = subject.tick(book="失败")
    assert receipt.status == "INCONCLUSIVE"
    assert subject.snapshot().to_dict() == before
    assert subject.revision == 0


def test_adapters_are_not_forbidden_legacy_modules():
    subject = build_language_subject()
    for adapter in subject.organs.values():
        assert adapter.__class__.__name__.lower() not in {
            "conversationhandler", "languageengine", "knowledgeretriever"
        }


def test_growth_organs_are_subject_owned_and_passive():
    subject = build_language_subject("growth-test", include_growth_organs=True)
    assert {"intuition", "neural_graph", "language_growth"} <= set(subject.organs)
    assert subject.organs["language_growth"].graph is subject.organs["neural_graph"].graph
    before_plan = subject.plan_snapshot()
    receipt = subject.tick(book="甲乙")
    assert receipt.status == "COMMITTED"
    assert subject.plan_snapshot()["subject_revision"] == receipt.revision
    intuition = subject.snapshot().to_dict()["organ_states"]["intuition"]
    graph = subject.snapshot().to_dict()["organ_states"]["neural_graph"]
    assert intuition["state"]["count"] == 1
    assert graph["state"]["count"] == 1
    assert subject.plan_snapshot()["action_intent"] is None
    assert before_plan is None


def test_growth_organs_restore_with_subject(tmp_path):
    subject = build_language_subject("growth-restore", include_growth_organs=True)
    assert subject.tick(book="甲").status == "COMMITTED"
    path = tmp_path / "growth-subject.json"
    subject.save(path)
    restored = build_language_subject(
        checkpoint_paths={"subject": str(path)}, include_growth_organs=True
    )
    assert restored.snapshot().to_dict() == subject.snapshot().to_dict()
    assert restored.organs["intuition"].ssm.subject_id == "growth-restore"
    assert restored.organs["neural_graph"].graph.subject_id == "growth-restore"


def _growth_event(subject_id, stream, sequence, content, *, transaction, paragraph=None,
                  source="book", role="perception", revision=1,
                  transaction_index=0, transaction_size=1, char_end=None):
    metadata = {
        "transaction_id": transaction,
        "transaction_index": transaction_index,
        "transaction_size": transaction_size,
        "document_id": "doc-1" if source == "book" else None,
    }
    if paragraph is not None:
        metadata["paragraph_boundary"] = paragraph
        metadata["char_end"] = paragraph[1] if char_end is None else char_end
    elif char_end is not None:
        metadata["char_end"] = char_end
    return SubjectEvent(subject_id, stream, sequence, source, role, content,
                        {key: value for key, value in metadata.items() if value is not None},
                        revision=revision)


def test_language_growth_keeps_continuous_book_characters_in_one_episode():
    adapter = LanguageGrowthAdapter("growth-adapter")
    adapter.process(_growth_event("growth-adapter", "book", 1, "甲", transaction="t1",
                                  paragraph=(0, 2), transaction_index=0,
                                  transaction_size=2, char_end=1))
    result = adapter.process(_growth_event("growth-adapter", "book", 2, "乙", transaction="t1",
                                          paragraph=(0, 2), transaction_index=1,
                                          transaction_size=2, char_end=2))
    assert result["state"]["closed_episodes"] == 1
    episode = result["state"]["last_episode"]
    assert episode["ordered_units"] == ["甲", "乙"]
    assert adapter.engine.counts["accepted_episodes"] == 1
    assert adapter.engine.counts["candidate_observations"] == 1


def test_language_growth_separates_paragraphs_streams_and_excludes_self():
    adapter = LanguageGrowthAdapter("growth-boundaries")
    adapter.process(_growth_event("growth-boundaries", "book", 1, "甲", transaction="p1",
                                  paragraph=(0, 1)))
    adapter.process(_growth_event("growth-boundaries", "book", 2, "甲", transaction="p2",
                                  paragraph=(1, 2)))
    adapter.process(_growth_event("growth-boundaries", "user", 1, "甲", transaction="u1",
                                  source="user", paragraph=(0, 1)))
    before = adapter.engine.counts["accepted_episodes"]
    adapter.process(_growth_event("growth-boundaries", "self", 1, "甲", transaction="s1",
                                  source="self", role="expression_feedback"))
    assert adapter.engine.counts["accepted_episodes"] == before
    assert before == 3
    assert adapter.engine.counts["duplicate_episodes"] == 0


def test_language_growth_chunk_size_one_keeps_continuous_episode():
    adapter = LanguageGrowthAdapter("growth-single-step")
    for number, char in enumerate("甲乙甲乙甲乙", 1):
        result = adapter.process(_growth_event(
            "growth-single-step", "book", number, char,
            transaction=f"single-{number}", transaction_size=1,
        ))
    assert result["state"]["closed_episodes"] == 0
    assert adapter.engine.counts["accepted_episodes"] == 0
    adapter.reset_episode(subject_revision=1)
    assert adapter.engine.counts["accepted_episodes"] == 1
    pair = [candidate for candidate in adapter.engine.candidates
            if candidate.opaque_payload == ("甲", "乙")]
    assert pair and pair[0].independent_episodes == 1


def test_language_growth_materializes_repeated_units_into_shared_graph():
    adapter = LanguageGrowthAdapter("growth-materialize")
    for number in range(1, 4):
        adapter.process(_growth_event(
            "growth-materialize", "book", number, "甲", transaction=f"t{number}",
            paragraph=(number, number + 1),
        ))
    unit_id = adapter._unit_id(adapter.subject_id, "甲")
    assert unit_id in adapter._graph_unit_ids
    node = adapter.graph.node(adapter._graph_unit_ids[unit_id])
    assert node is not None
    assert node.node_kind == "opaque_language_unit:" + unit_id
    assert node.lifecycle == "VERIFIED"
    assert len(node.evidence_refs) == 2
    assert adapter.graph.revision == 1


def test_language_growth_proposal_is_graph_passive_and_verified_submit_changes_revision():
    adapter = LanguageGrowthAdapter("growth-submit")
    graph = adapter.graph
    evidence = {
        "evidence_refs": ("r1", "r2"), "support": ("s1",),
        "counterexamples": ("c1",), "holdout_markers": ("h1",),
    }
    for kind, value in (("a", (0.0,) * 8), ("b", (1.0,) * 8)):
        mutation = graph.propose_create(node_kind=kind, latent_state=value,
                                        scope=graph.subject_id, lifecycle="VERIFIED", **evidence)
        graph.commit_mutation(mutation)
    first, second = graph.nodes
    from emergent_language_growth import ActivityEpisode
    for number, units in ((1, (first.node_id, second.node_id)),
                          (2, (first.node_id, second.node_id)),
                          (3, (first.node_id, second.node_id)),
                          (4, (second.node_id, first.node_id))):
        adapter.engine.add_episode(ActivityEpisode(
            subject_id=adapter.subject_id, episode_id=f"e{number}", stream_id=f"s{number}",
            ordered_units=units, context_id=f"c{number}", prediction_error_before=2,
            prediction_error_after=1, encoding_cost_before=2, encoding_cost_after=1,
            evidence_ref=f"r{number}"))
    candidate = next(item for item in adapter.engine.candidates
                     if item.source_unit_ids == (first.node_id, second.node_id))
    evaluator = ComposeAblationEvaluator()
    candidate_digest = __import__("language_growth_ablation")._digest({
        "candidate_id": candidate.candidate_id,
        "source_unit_ids": list(candidate.source_unit_ids),
    })
    direction = evaluator._direction(candidate_digest, 1)
    token = lambda value: hashlib.sha256(value.encode()).hexdigest()
    report = evaluator.evaluate(
        candidate_id=candidate.candidate_id, source_unit_ids=candidate.source_unit_ids,
        train=(AblationEpisode(token("train-e"), token("train-c"), token("train-t"), (0.0,), direction),),
        holdout=(AblationEpisode(token("holdout-e"), token("holdout-c"), token("holdout-t"), (0.0,), direction),),
        model_digest=token("model"), graph_digest=token("graph"),
        evidence_refs=("ablation-evidence-1", "ablation-evidence-2"),
    )
    adapter.record_compose_ablation(report)
    graph_before = graph.snapshot()
    proposal = adapter.propose(candidate.candidate_id)
    assert graph.snapshot() == graph_before
    digest = adapter.submit_verified(proposal)
    assert digest and graph.revision == graph_before.revision + 1


def test_language_growth_snapshot_restores_buffer_engine_graph_and_rolls_back_subject_failure(tmp_path):
    adapter = LanguageGrowthAdapter("growth-snapshot")
    adapter.process(_growth_event("growth-snapshot", "book", 1, "甲", transaction="open",
                                  transaction_index=0, transaction_size=2))
    saved = adapter.snapshot()
    restored = LanguageGrowthAdapter("growth-snapshot")
    restored.restore(saved)
    assert restored.snapshot() == saved
    assert restored.snapshot()["buffer"]["ordered_units"] == ["甲"]

    subject = build_language_subject("growth-rollback", include_growth_organs=True)
    before = subject.snapshot().to_dict()
    original = subject.organs["language_growth"].process
    def fail(event, state=None):
        original(event, state)
        raise RuntimeError("growth failure")
    subject.organs["language_growth"].process = fail
    assert subject.tick(book="甲").status == "INCONCLUSIVE"
    assert subject.snapshot().to_dict() == before


def test_runtime_short_read_save_restart_continue(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("甲乙丙丁", encoding="utf-8")
    state = tmp_path / "subject.json"
    reading = tmp_path / "reading.json"
    cmd = [sys.executable, "main.py", "--mode", "language-learning", "--read-file", str(book),
           "--max-characters", "2", "--state", str(state), "--reading-state", str(reading)]
    first = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert first.returncode == 0, first.stderr
    first_result = json.loads(first.stdout)
    assert first_result["status"] == "PAUSED"
    assert first_result["cursor"]["next_sequence"] == 2
    assert first_result["subject_revision"] == 1
    second = subprocess.run([
        sys.executable, "main.py", "--mode", "language-learning", "--read-file", str(book),
        "--chunk-size", "2", "--state", str(state), "--reading-state", str(reading)],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert second.returncode == 0, second.stderr
    second_result = json.loads(second.stdout)
    assert second_result["status"] == "COMPLETED"
    assert second_result["cursor"]["next_sequence"] == 4
    assert second_result["events_committed"] == 2
    assert second_result["subject_revision"] == 2


def test_interactive_observation_output_records_real_turn(tmp_path):
    observation = tmp_path / "observations.json"
    proc = subprocess.run([
        sys.executable, "main.py", "--mode", "language-learning", "--interactive",
        "--observation-output", str(observation),
    ], cwd=ROOT, input="自然交流\n", capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["kind"] == "observation"
    assert result["input_text"] == "自然交流"
    assert result["output_status"] == "ABSTAINED"
    saved = json.loads(observation.read_text(encoding="utf-8"))
    assert saved["observations"][0]["raw_model_output"] is None
    assert saved["semantic_understanding"] is False


def test_interactive_input_and_expression_share_one_transaction(tmp_path):
    state = tmp_path / "subject.json"
    proc = subprocess.run([
        sys.executable, "main.py", "--mode", "language-learning", "--interactive",
        "--state", str(state)], cwd=ROOT, input="你好\n", capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["status"] == "COMMITTED"
    assert result["expression"]["source"] == "abstain"
    assert [event["source"] for event in result["events"]] == ["user"]


def test_isolation_flag_keeps_disabled_modules_unloaded():
    proc = subprocess.run([
        sys.executable, "main.py", "--mode", "language-learning", "--verify-isolation"
    ], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["isolation_ok"] is True
    assert report["loaded_disabled_modules"] == []
