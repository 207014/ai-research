"""Explicit copy credit selects source occurrences, not equal-token guesses."""
from __future__ import annotations

import math
import subprocess
import sys
import textwrap

import pytest
import torch

from brain3.persistent_memory import (
    EvidenceRecord, ObservedEvidence, PersistentMemoryStore,
)
from tests.test_runtime_loop import make_runtime


@pytest.fixture
def source_runtime(tmp_path):
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    store = PersistentMemoryStore(tmp_path / "copy_sources.db", create=True)
    specs = (("fact_a", "你好"), ("fact_b", "再好"), ("wrong_token", "你呀"))
    records = [
        EvidenceRecord(
            evidence_id=eid, source_type="user_assertion", text=text,
            token_ids=tuple(tokenizer.encode(text).ids),
            tokenizer_sha256=runtime.tokenizer_sha256, partition="live")
        for eid, text in specs
    ]
    assert all(len(record.token_ids) == 2 for record in records)
    store.ingest_evidence(records, stage=runtime.learning_stage)
    transaction = store.begin_transaction(stage=runtime.learning_stage)
    store.stage_observed(
        transaction,
        [ObservedEvidence(record.evidence_id, index + 1)
         for index, record in enumerate(records)],
        stage=runtime.learning_stage, teacher_forced=True)
    store.commit_transaction(transaction)
    runtime.bind_memory(store)
    runtime.observe_message("好呀", session_id="s1")
    try:
        yield runtime, model
    finally:
        store.close()


def source(evidence_id="fact_a", **changes):
    return {"target_index": 0, "evidence_id": evidence_id,
            "source_position": 1, **changes}


@pytest.mark.parametrize(
    ("sources", "expected_mass"),
    [([source("fact_a")], 0.2), ([source("fact_b")], 0.7),
     ([source("fact_a"), source("fact_b")], 0.9)],
)
def test_copy_nll_uses_only_declared_source_mass(
        source_runtime, sources, expected_mass, monkeypatch):
    runtime, model = source_runtime
    original = model.token_step
    probabilities = {"fact_a": 0.2, "fact_b": 0.7, "wrong_token": 0.1}

    def controlled_attention(state, history_mean, query, token_ids, **kwargs):
        readout = original(state, history_mean, query, token_ids, **kwargs)
        if readout["copy_attention"] is not None:
            ids = kwargs["memory"].recalled_evidence_ids
            assert set(ids) == set(probabilities)
            readout = {
                **readout,
                "copy_attention": torch.tensor(
                    [[[probabilities[eid] for eid in ids]]],
                    device=token_ids.device, requires_grad=True),
                "copy_gate_logits": torch.zeros(
                    1, 1, 1, device=token_ids.device, requires_grad=True),
            }
        return readout

    monkeypatch.setattr(model, "token_step", controlled_attention)
    result = runtime.learn_response("好", session_id="s1", copy_sources=sources)
    assert result.terms["copy"]["count"] == 1
    assert result.terms["copy_gate"]["count"] == 1
    assert float(result.terms["copy"]["sum"]) == pytest.approx(-math.log(expected_mass))
    assert float(result.terms["copy_gate"]["sum"]) == pytest.approx(math.log(2.0))


@pytest.mark.parametrize("labels", [
    [source("not_recalled")],
    [source("wrong_token")],
    [source(), source()],
    [source(source_position=0)],
    [source(target_index=1)],
    [source(target_index=True)],
])
def test_invalid_copy_identity_cannot_fall_back_to_token_equality(
        source_runtime, labels):
    runtime, _ = source_runtime
    before_tokens = list(runtime._timeline_ids)
    before_tick = runtime.event_tick
    with pytest.raises(ValueError):
        runtime.learn_response("好", session_id="s1", copy_sources=labels)
    assert runtime._timeline_ids == before_tokens
    assert runtime.event_tick == before_tick


def test_unlabelled_response_does_not_claim_source_supervision(source_runtime):
    runtime, _ = source_runtime
    result = runtime.learn_response("好", session_id="s1")
    assert "copy" not in result.terms
    assert "copy_gate" not in result.terms
    assert set(result.recalled) == {"fact_a", "fact_b", "wrong_token"}


def test_source_credit_reaches_the_shared_f(source_runtime):
    runtime, model = source_runtime
    model.train()
    result = runtime.learn_response(
        "好", session_id="s1", copy_sources=[source("fact_a")])
    loss = result.terms["copy"]["sum"] + result.terms["copy_gate"]["sum"]
    assert loss.requires_grad
    loss.backward()
    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and float(parameter.grad.abs().sum()) > 0.0
        for parameter in model.liquid.parameters())


def test_copy_mixture_mask_backward_on_directml():
    program = textwrap.dedent("""
        import torch
        import torch_directml
        from brain3.block_lm import Brain3BlockLM

        if torch_directml.device_count() == 0:
            raise SystemExit(77)
        model = Brain3BlockLM.__new__(Brain3BlockLM)
        torch.nn.Module.__init__(model)
        device = torch_directml.device(0)
        logits = torch.randn(1, 1, 128000, device=device, requires_grad=True)
        query = torch.randn(1, 1, 4096, device=device, requires_grad=True)
        evidence = torch.randn(1, 8, 4096, device=device, requires_grad=True)
        self_logits = torch.randn(1, 1, 4, device=device, requires_grad=True)
        mixture = model._copy_mixture(
            logits, query, evidence, evidence,
            [3, -1, 3, 4, 5, 6, 7, 8], self_logits)
        loss = mixture["logits"][..., 3].sum()
        loss.backward()
        assert torch.isfinite(loss).all().cpu().item()
        assert mixture["attention"][..., 1].abs().max().cpu().item() == 0.0
        assert mixture["attention"][..., 0].cpu().item() > 0.0
        assert mixture["attention"][..., 2].cpu().item() > 0.0
        expected_duplicate_mass = (
            mixture["attention"][..., 0] + mixture["attention"][..., 2]
        ).to("cpu")
        actual_duplicate_mass = mixture["copy_probs"][..., 3].to("cpu")
        assert torch.allclose(actual_duplicate_mass, expected_duplicate_mass,
                              atol=1e-6, rtol=1e-5)
        for value in (logits.grad, query.grad, evidence.grad, self_logits.grad):
            assert value is not None
            assert torch.isfinite(value).all().cpu().item()
    """)
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True,
        check=False)
    if result.returncode == 77:
        pytest.skip("DirectML has no available graphics device")
    assert result.returncode == 0, result.stdout + result.stderr


def test_copy_mixture_aggregates_duplicate_ids_without_vocab_expansion(monkeypatch):
    """Invalid ids are inert and duplicate ids retain source mass."""
    model = type("CopyOnly", (), {})()
    from brain3.block_lm import Brain3BlockLM
    model._copy_mixture = Brain3BlockLM._copy_mixture.__get__(model)

    logits = torch.tensor(
        [[[0.2, -0.1, 0.7, 0.4, -0.3, 0.1, 0.5]]], requires_grad=True)
    query = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    evidence = torch.tensor([[[1.0, 0.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0, 0.0],
                              [1.0, 0.0, 0.0, 0.0],
                              [0.0, 0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0]]])
    self_logits = torch.tensor([[[0.0, 0.0, 2.0]]])

    original_eq = torch.Tensor.__eq__

    def fail_vocab_comparison(self, other):
        raise AssertionError("copy aggregation must not compare every evidence id to the vocabulary")

    monkeypatch.setattr(torch.Tensor, "__eq__", fail_vocab_comparison)
    try:
        result = model._copy_mixture(
            logits, query, evidence, evidence,
            [-1, 2, 2, 5, 1], self_logits)
    finally:
        monkeypatch.setattr(torch.Tensor, "__eq__", original_eq)

    evidence_n = torch.nn.functional.normalize(evidence.float(), dim=-1, eps=1e-6)
    query_n = torch.nn.functional.normalize(query.float(), dim=-1, eps=1e-6)
    alpha = torch.softmax(
        torch.einsum("bad,bnd->ban", query_n, evidence_n) / 0.07, dim=-1)
    valid = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0]).view(1, 1, -1)
    alpha = alpha * valid
    alpha = alpha / alpha.sum(-1, keepdim=True).clamp_min(1e-6)
    expected_copy = torch.zeros_like(logits, dtype=torch.float32)
    safe_ids = torch.tensor([0, 2, 2, 5, 1]).view(1, 1, -1)
    expected_copy.scatter_add_(2, safe_ids, alpha)
    assert torch.allclose(result["attention"], alpha)
    assert expected_copy[..., 0].item() == 0.0
    assert expected_copy[..., 2].item() == pytest.approx(
        float(alpha[..., 1] + alpha[..., 2]))

    vocab_probs = torch.softmax(logits.float(), dim=-1)
    gate = torch.sigmoid(self_logits[..., 2]).unsqueeze(-1)
    expected = torch.log(
        ((1.0 - gate) * vocab_probs + gate * expected_copy).clamp_min(1e-9))
    assert torch.allclose(result["logits"], expected, atol=1e-6, rtol=1e-6)
    assert torch.allclose(result["vocab_probs"], vocab_probs)
    assert torch.allclose(result["copy_probs"], expected_copy)
    assert torch.allclose(
        result["mixed_probs"], (1.0 - gate) * vocab_probs + gate * expected_copy)

    empty = model._copy_mixture(
        logits.detach(), query, evidence, evidence,
        [-1, -1, -1, -1, -1], self_logits)
    assert torch.allclose(empty["logits"], torch.log(vocab_probs), atol=1e-6)
    assert torch.allclose(empty["vocab_probs"], vocab_probs)
    assert torch.allclose(empty["copy_probs"], torch.zeros_like(vocab_probs))
    assert torch.allclose(empty["mixed_probs"], vocab_probs)
