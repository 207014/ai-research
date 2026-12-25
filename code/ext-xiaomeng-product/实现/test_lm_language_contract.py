from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from lm_model import CharTokenizer, MiniLM


def _tiny_model(texts):
    tokenizer = CharTokenizer(vocab_size=128)
    tokenizer.build(texts)
    model = MiniLM(
        tokenizer,
        cfg={
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 32,
            "ffn_hidden": 64,
            "block_size": 32,
            "dropout": 0.0,
        },
        device="cpu",
    )
    return model, tokenizer


def test_training_builds_conditional_sequence_and_visible_generation(tmp_path):
    texts = ["今天晴朗。", "今天温暖。", "明天晴朗。"] * 24
    model, tokenizer = _tiny_model(texts)
    before = model.next_token_probability("今", "天")

    result = model.train_on_corpus(
        texts,
        train_cfg={
            "max_epochs": 10,
            "batch_size": 8,
            "lr": 3e-3,
            "warmup_steps": 1,
            "early_stop_patience": 10,
            "seed": 7,
            "conditional_probes": [("今", "天")],
        },
        save_dir=str(tmp_path / "candidate"),
        verbose=False,
    )

    after = model.next_token_probability("今", "天")
    wrong = model.next_token_probability("今", "明")
    generated = model.generate("今", max_new_tokens=8, temperature=0.0)

    assert after > before
    assert after > wrong
    assert result["conditional_metrics"][0]["improved"] is True
    assert result["best_epoch"] >= 1
    assert result["best_val_loss"] < result["baseline_val_loss"]
    assert result["validation_improved"] is True
    assert Path(result["saved_path"]).is_file()
    assert all(token not in generated for token in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<ZH>", "<EN>"))
    assert len(generated) <= 8


def test_single_training_text_keeps_a_nonempty_train_split(tmp_path):
    model, _ = _tiny_model(["今天。"])
    result = model.train_on_corpus(
        ["今天。"],
        train_cfg={
            "max_epochs": 2,
            "batch_size": 1,
            "lr": 1e-3,
            "warmup_steps": 1,
            "early_stop_patience": 2,
            "seed": 11,
        },
        save_dir=str(tmp_path / "single"),
        verbose=False,
    )
    assert result["epochs"] >= 1
    assert result["best_epoch"] >= 0
    assert result["best_val_loss"] <= result["baseline_val_loss"]


def test_explicit_validation_texts_are_accepted_without_training_leakage(tmp_path):
    train = ["今天晴朗。", "明天温暖。"] * 8
    validation = ["今天温暖。", "明天晴朗。"]
    model, _ = _tiny_model(train + validation)
    result = model.train_on_corpus(
        train,
        train_cfg={
            "max_epochs": 2,
            "batch_size": 4,
            "lr": 2e-3,
            "warmup_steps": 1,
            "early_stop_patience": 2,
            "seed": 17,
            "validation_texts": validation,
        },
        save_dir=str(tmp_path / "explicit-validation"),
        verbose=False,
    )
    assert result["texts_used"] == len(train)
    assert result["best_epoch"] >= 0
    assert result["best_val_loss"] <= result["baseline_val_loss"]
