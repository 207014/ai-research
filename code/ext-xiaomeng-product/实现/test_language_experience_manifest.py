import gzip
import json

import pytest

from language_experience_manifest import (
    ArticleExperience,
    DialogueExperience,
    ExperienceManifestError,
    LanguageExperienceManifest,
    render_for_language_cortex,
)


def _write_gzip(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", errors="strict") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_lccc_split_isolation_turns_and_rendering(tmp_path):
    train = tmp_path / "train.jsonl.gz"
    valid = tmp_path / "valid.jsonl.gz"
    test = tmp_path / "test.jsonl.gz"
    _write_gzip(train, [["你 好", "我 很 好"], ["今 天", "天 气 好"]])
    _write_gzip(valid, [["验 证", "只 在 验 证"]])
    _write_gzip(test, [["测 试", "只 在 测 试"]])

    manifest = LanguageExperienceManifest.from_explicit_paths(
        lccc_train=train, lccc_validation=valid, lccc_test=test,
    )

    train_items = manifest.items("train")
    assert len(train_items) == 2
    assert isinstance(train_items[0], DialogueExperience)
    assert train_items[0].turns == ("你好", "我很好")
    assert len(manifest.items("validation")) == 1
    assert len(manifest.items("test")) == 1
    rendered = render_for_language_cortex(train_items[0])
    assert rendered == "你好<EOS>我很好"
    assert not rendered.startswith("<BOS>")
    assert not rendered.endswith("<EOS>")


def test_validation_duplicate_is_never_admitted_to_training(tmp_path):
    train = tmp_path / "train.jsonl.gz"
    valid = tmp_path / "valid.jsonl.gz"
    repeated = ["相同输入", "相同回复"]
    _write_gzip(train, [repeated])
    _write_gzip(valid, [repeated])
    manifest = LanguageExperienceManifest.from_explicit_paths(
        lccc_train=train, lccc_validation=valid,
    )
    assert len(manifest.items("validation")) == 1
    assert len(manifest.items("train")) == 0
    assert manifest.statistics()["duplicates"] == 1


def test_naturalconv_preserves_identity_and_turn_order(tmp_path):
    path = tmp_path / "natural.json"
    path.write_text(json.dumps([
        {"dialog_id": "d-1", "document_id": 7,
         "content": ["第一轮", "第二轮", "第三轮"]},
    ], ensure_ascii=False), encoding="utf-8")
    manifest = LanguageExperienceManifest.from_explicit_paths(naturalconv=path)
    item = manifest.items("train")[0]
    assert item.dialog_id == "naturalconv:d-1"
    assert item.turns == ("第一轮", "第二轮", "第三轮")
    assert render_for_language_cortex(item) == "第一轮<EOS>第二轮<EOS>第三轮"


def test_article_preserves_document_and_paragraph_boundaries(tmp_path):
    path = tmp_path / "book.txt"
    path.write_text("第一段。\n第二段。", encoding="utf-8")
    manifest = LanguageExperienceManifest.from_explicit_paths(articles=[path])
    item = manifest.items("train")[0]
    assert isinstance(item, ArticleExperience)
    assert item.text.replace("\r\n", "\n") == "第一段。\n第二段。"
    rendered = tuple(part.replace("\r\n", "\n") for part in render_for_language_cortex(item))
    assert rendered == ("第一段。\n", "第二段。")
    assert item.paragraph_boundaries[0].start == 0
    assert item.content_sha256


def test_invalid_dialogue_and_article_fail_closed(tmp_path):
    bad_lccc = tmp_path / "bad.jsonl.gz"
    _write_gzip(bad_lccc, [["只有一轮"], ["好", "坏\x00"]])
    manifest = LanguageExperienceManifest()
    manifest.add_lccc(bad_lccc, "train")
    assert manifest.items("train") == ()
    assert len(manifest.rejected) == 2

    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    with pytest.raises(ExperienceManifestError):
        manifest.add_article(empty)


def test_lccc_detokenization_preserves_ascii_word_boundaries_and_stride(tmp_path):
    path = tmp_path / "train.jsonl.gz"
    _write_gzip(path, [
        ["中 文 第 一", "回 复 一"],
        ["跳 过 这 条", "回 复 二"],
        ["我用 SEED 24 小时", "可以 用 4 小时"],
    ])
    manifest = LanguageExperienceManifest()
    manifest.add_lccc(path, "train", limit=2, sample_stride=2)
    items = manifest.items("train")
    assert [item.dialog_id for item in items] == ["lccc:1", "lccc:3"]
    assert items[0].turns == ("中文第一", "回复一")
    assert items[1].turns == ("我用SEED 24小时", "可以用4小时")


def test_content_hash_is_stable_and_duplicates_are_not_counted(tmp_path):
    first = tmp_path / "first.jsonl.gz"
    second = tmp_path / "second.jsonl.gz"
    rows = [["你好", "你好啊"]]
    _write_gzip(first, rows)
    _write_gzip(second, rows)
    manifest = LanguageExperienceManifest()
    manifest.add_lccc(first, "train")
    digest = manifest.items("train")[0].content_sha256
    manifest.add_lccc(second, "train")
    assert len(manifest.items("train")) == 1
    assert manifest.items("train")[0].content_sha256 == digest
    assert manifest.statistics()["duplicates"] == 1
