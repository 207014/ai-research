import gzip
import json
import sys
import types
from pathlib import Path

import pytest

import language_learning_runtime
from subject_organ_adapters import train_language_manifest_checkpoint


class _FakeTokenizer:
    def __init__(self, vocab):
        self.vocab = {"itos": list(vocab["itos"]), "vocab_size": vocab["vocab_size"]}
        self.stoi = {token: index for index, token in enumerate(self.vocab["itos"])}

    @classmethod
    def from_dict(cls, vocab):
        return cls(vocab)

    def to_dict(self):
        return {"itos": list(self.vocab["itos"]), "vocab_size": len(self.vocab["itos"])}

    def vocab_size(self):
        return len(self.vocab["itos"])

    def extend_vocab(self, tokens):
        for token in tokens:
            if token not in self.stoi:
                self.stoi[token] = len(self.vocab["itos"])
                self.vocab["itos"].append(token)
        self.vocab["vocab_size"] = len(self.vocab["itos"])
        return len(self.vocab["itos"])

    @property
    def _stoi(self):
        return self.stoi

    @property
    def _max_vocab(self):
        return 128

    def encode(self, text):
        ids = []
        index = 0
        while index < len(text):
            if text.startswith("<EOS>", index):
                ids.append(self.stoi["<EOS>"])
                index += len("<EOS>")
            else:
                ids.append(self.stoi.get(text[index], self.stoi["<UNK>"]))
                index += 1
        return ids

    def decode(self, ids):
        return "".join(self.vocab["itos"][index] for index in ids)


class _FakeMiniLM:
    calls = {}

    def __init__(self, tokenizer, cfg, device):
        self.tokenizer = tokenizer
        self.cfg = dict(cfg)
        self.cfg["vocab_size"] = tokenizer.vocab_size()
        self.device = device
        self.generated_prefixes = []

    def load(self, path):
        self.calls["loaded"] = str(path)

    def train_on_corpus(self, texts, **kwargs):
        self.calls["train"] = {"texts": list(texts), **kwargs}
        return {"saved_path": str(Path(kwargs["save_dir"]) / "lm_ckpt_best.pt"), "texts_used": len(texts)}

    def generate(self, prefix, **kwargs):
        self.generated_prefixes.append((prefix, dict(kwargs)))
        return f"生成回复{len(self.generated_prefixes)}"


def _write_lccc(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _install_fake_model(monkeypatch, source_cfg):
    vocab_chars = set("训练用户训练回复验证用户验证回复测试用户测试回复自然第一轮第二轮文章第一段第二段生成回复")
    vocab = {"itos": ["<PAD>", "<UNK>", "<BOS>", "<EOS>"] + sorted(vocab_chars), "vocab_size": 4 + len(vocab_chars)}
    fake_lm = types.ModuleType("lm_model")
    fake_lm.CharTokenizer = _FakeTokenizer
    fake_lm.MiniLM = _FakeMiniLM
    monkeypatch.setitem(sys.modules, "lm_model", fake_lm)
    import torch
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {
        "state": {"weight": "fake"}, "cfg": source_cfg, "vocab": vocab,
    })
    return vocab


def test_manifest_training_is_split_safe_and_returns_structural_candidate(monkeypatch, tmp_path):
    train = tmp_path / "train.jsonl.gz"
    validation = tmp_path / "validation.jsonl.gz"
    test = tmp_path / "test.jsonl.gz"
    natural = tmp_path / "natural.json"
    article = tmp_path / "article.txt"
    _write_lccc(train, [["训练用户", "训练回复"]])
    _write_lccc(validation, [["验证用户", "验证回复"]])
    _write_lccc(test, [["测试用户", "测试回复"], ["测试用户二", "测试回复二"]])
    natural.write_text(json.dumps([{"dialog_id": "n1", "content": ["自然第一轮", "自然第二轮"]}], ensure_ascii=False), encoding="utf-8")
    article.write_text("文章第一段\n文章第二段", encoding="utf-8")
    config = tmp_path / "manifest.json"
    config.write_text(json.dumps({
        "lccc_train": str(train),
        "lccc_validation": str(validation),
        "lccc_test": str(test),
        "naturalconv": str(natural),
        "articles": [str(article)],
        "limits": {
            "block_size": 20,
            "sample_count": 1,
            "max_new_tokens": 3,
            "temperature": 0,
            "top_p": 1,
            "conditional_probes": [{"prefix": "训练用户", "target": "训练回复"}],
        },
    }, ensure_ascii=False), encoding="utf-8")
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    source_cfg = {"block_size": 20, "n_layer": 1}
    vocab = _install_fake_model(monkeypatch, source_cfg)
    import subject_organ_adapters as adapters
    monkeypatch.setattr(
        adapters, "_migrate_minilm_state",
        lambda model, state: {"copied": len(state), "partial": 0},
    )

    result = train_language_manifest_checkpoint(
        str(config), str(tmp_path / "candidate"), str(init), 2, 3, "cpu"
    )

    train_call = _FakeMiniLM.calls["train"]
    train_texts = train_call["texts"]
    validation_texts = train_call["train_cfg"]["validation_texts"]
    assert any("训练用户<EOS>训练回复" in text for text in train_texts)
    assert any("自然第一轮<EOS>自然第二轮" in text for text in train_texts)
    article_windows = [text for text in train_texts if "文章第一段" in text or "文章第二段" in text]
    assert article_windows
    assert "文章第一段" in "".join(article_windows)
    assert "文章第二段" in "".join(article_windows)
    assert "".join(article_windows).index("文章第一段") < "".join(article_windows).index("文章第二段")
    assert all("验证用户" not in text and "测试用户" not in text for text in train_texts)
    assert any("验证用户<EOS>验证回复" in text for text in validation_texts)
    assert all("测试用户" not in text for text in validation_texts)
    assert train_call["train_cfg"]["conditional_probes"] == [{"prefix": "训练用户", "target": "训练回复"}]
    assert train_call["train_cfg"]["max_epochs"] == 2
    assert train_call["train_cfg"]["batch_size"] == 3
    assert train_call["save_dir"] == str((tmp_path / "candidate").resolve())
    assert result["status"] == "TRAINED_CANDIDATE"
    assert result["candidate_kind"] == "continued_candidate"
    assert result["requires_human_semantic_review"] is True
    assert result["structurally_eligible_for_review"] is True
    assert result["deployment_eligible"] is False
    assert len(result["raw_samples"]) == 1
    assert result["evaluated_test_count"] == 2
    assert result["structure_complete_rate"] == 1.0
    assert result["special_token_leakage_rate"] == 0.0
    assert result["degenerate_repetition_rate"] == 0.0
    assert result["migration"] == {"copied": 1, "partial": 0}
    assert result["expanded_vocab_size"] >= result["original_vocab_size"]
    assert result["new_tokens_added"] == (
        result["expanded_vocab_size"] - result["original_vocab_size"]
    )
    assert result["unknown_tokens_by_source"]["lccc_test"] >= 0
    assert vocab["itos"] == _FakeTokenizer.from_dict(vocab).to_dict()["itos"]


def test_manifest_config_rejects_unknown_top_level_field(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"lccc_test": "test.gz", "unexpected": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported fields"):
        from subject_organ_adapters import _manifest_config
        _manifest_config(str(path))


def test_manifest_cli_requires_output_and_init(monkeypatch):
    args = language_learning_runtime._parse_args(["--train-manifest", "manifest.json"])
    with pytest.raises(SystemExit, match="--train-output-dir"):
        language_learning_runtime._train_selected(args)

    args = language_learning_runtime._parse_args([
        "--train-manifest", "manifest.json", "--train-output-dir", "candidate"
    ])
    with pytest.raises(SystemExit, match="--train-init-checkpoint"):
        language_learning_runtime._train_selected(args)
