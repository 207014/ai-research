import json
import math
from pathlib import Path

import torch

from brain3.dialogue_preference import dpo_loss, load_pairs, pair_sequences


class CharTokenizer:
    class _Encoding:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text):
        return self._Encoding([(ord(char) % 200) + 10 for char in text])


def test_pair_sequences_supervise_only_the_reply_and_eos():
    ids, labels = pair_sequences(CharTokenizer(), "你好", "在的")
    supervised = [index for index, label in enumerate(labels) if label != -100]
    assert supervised, "reply tokens are supervised"
    prefix_len = len(ids) - len(supervised) - 1  # reply tokens + eos
    assert prefix_len > 0
    for position in supervised:
        assert labels[position] == ids[position + 1]
    assert labels[-2] == ids[-1]  # the final eos is predicted


def test_dpo_loss_is_ln2_at_parity_and_prefers_larger_margins():
    loss, preferred = dpo_loss(1.0, 2.0, 1.0, 2.0)
    assert abs(float(loss) - math.log(2.0)) < 1e-5
    assert preferred is False
    better, preferred = dpo_loss(3.0, 2.0, 1.0, 2.0)
    assert float(better) < math.log(2.0)
    assert preferred is True
    worse, preferred = dpo_loss(1.0, 2.0, 3.0, 2.0)
    assert float(worse) > math.log(2.0)
    assert preferred is False


def test_load_pairs_reads_jsonl(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps({"pair_id": "P1", "prompt": "q", "chosen": "a",
                                "rejected": "b", "reason": "list_format"}) + "\n",
                    encoding="utf-8")
    pairs = load_pairs(path)
    assert pairs[0]["pair_id"] == "P1"


def _row():
    return {
        "user_id": "u1",
        "sessions": [{"session_id": "s1", "started_at": "2027-03-01T19:40:00+08:00"}],
        "events": [
            {"event_id": "e1", "session_id": "s1",
             "observed_time": "2027-03-01T19:40:00+08:00", "role": "user",
             "content": "今天又被当众说了一顿", "train_target": False},
        ],
    }


def test_row_pair_prefix_is_the_sft_serialization():
    """DPO 的 prompt 必须和 SFT/评测同源，不能是旧的手写格式。"""
    from brain3.dialogue_training import encode_dialogue_prompt

    tokenizer = CharTokenizer()
    pair = {"row": _row(), "chosen": "当着谁的面说的？", "rejected": "那先别急着说。"}
    ids, labels = pair_sequences(tokenizer, pair, reply_key="chosen")
    prefix = list(encode_dialogue_prompt(tokenizer, pair["row"]))
    assert ids[: len(prefix)] == prefix
    supervised = [label for label in labels if label != -100]
    assert supervised, "reply tokens are supervised"
    assert labels[-2] == ids[-1]  # eos predicted


def test_pair_sequences_picks_the_requested_side():
    tokenizer = CharTokenizer()
    pair = {"row": _row(), "chosen": "当着谁的面说的？", "rejected": "那先别急着说。"}
    chosen_ids, _ = pair_sequences(tokenizer, pair, reply_key="chosen")
    rejected_ids, _ = pair_sequences(tokenizer, pair, reply_key="rejected")
    assert chosen_ids != rejected_ids


class _UniformModel:
    """language_logits returns zeros, so every token has uniform probability."""

    def __init__(self, vocab: int = 20):
        self.vocab = vocab

    def language_logits(self, tokens):
        return torch.zeros(tokens.shape[0], tokens.shape[1], self.vocab)


def test_sequence_logprob_is_length_normalised():
    from brain3.dialogue_preference import sequence_logprob

    model = _UniformModel()
    short_ids, short_labels = [1, 2, 3], [-100, 2, 3]
    long_ids, long_labels = [1, 2, 3, 4, 5], [-100, 2, 3, 4, 5]
    short = float(sequence_logprob(model, short_ids, short_labels, "cpu"))
    long = float(sequence_logprob(model, long_ids, long_labels, "cpu"))
    assert abs(short - long) < 1e-6, "normalised NLL must not depend on reply length"
    raw_short = float(sequence_logprob(model, short_ids, short_labels, "cpu",
                                      normalize=False))
    raw_long = float(sequence_logprob(model, long_ids, long_labels, "cpu",
                                      normalize=False))
    assert raw_long > raw_short, "raw sums grow with length"


def test_preference_loop_collapse_sentinel_aborts(tmp_path, monkeypatch):
    """行为探针发现塌缩时必须中止偏好课（和 SFT 课同一套哨兵）。"""
    import pytest
    from brain3.dialogue_preference import train_preference_loop
    from brain3 import dialogue_training
    from brain3.learning_stages import LearningStage

    checkpoint = tmp_path / "dialogue.pt"
    tokenizer_path = tmp_path / "tok.json"
    pairs_path = tmp_path / "pairs.jsonl"
    probe_path = tmp_path / "probe.jsonl"

    # 复用测试里的 tiny checkpoint / tokenizer 构造器
    from tests.test_dialogue_training import tiny_checkpoint, write_tokenizer
    import json as _json

    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_tokenizer(tokenizer_path)
    pairs_path.write_text(_json.dumps({"prompt": "你好", "chosen": "在的", "rejected": "哦"})
                          + "\n", encoding="utf-8")
    probe_path.write_text(_json.dumps({"user_id": "u", "sessions": [
        {"session_id": "s1", "started_at": "2027-03-01T19:40:00+08:00"}],
        "events": [{"event_id": "e1", "session_id": "s1",
                    "observed_time": "2027-03-01T19:40:00+08:00", "role": "user",
                    "content": "在吗", "train_target": False}]}) + "\n", encoding="utf-8")
    # 模型本身是否塌缩不是本测试要验证的；直接让探针报告塌缩指标，测哨兵接线。
    monkeypatch.setattr(
        dialogue_training, "run_behavior_probe",
        lambda *args, **kwargs: {"count": 1, "question_rate": 0.0,
                                 "opener_diversity": 0.1,
                                 "repeated_8gram_share": 0.9,
                                 "mean_reply_chars": 3.0,
                                 "top_opener": [["那先", 1]]})
    with pytest.raises(RuntimeError, match="collapsed behaviour|preference"):
        train_preference_loop(
            {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
            pairs_path=pairs_path, tokenizer_path=tokenizer_path, updates=2,
            save_every=0, log_path=tmp_path / "log.jsonl", dry_run=False,
            lr=1e-7, beta=0.5, behavior_probe_file=probe_path,
            behavior_probe_every=1, behavior_probe_count=1)
