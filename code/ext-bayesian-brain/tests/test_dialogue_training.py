import json
from pathlib import Path

import numpy as np
import pytest
import torch

from brain3.checkpoint import build_ckpt, save_ckpt
from brain3.dialogue_training import (
    ASSISTANT_PREFIX,
    EOS_ID,
    IGNORE,
    build_windows,
    encode_dialogue_prompt,
    pack_windows,
    stream_tokens_and_labels,
    train_dialogue_loop,
)
from brain3.learning_stages import LearningStage, stamp_stage
from brain3.train_block import dense_lm_streamed_backward


class CharTokenizer:
    """One token per character: deterministic and vocabulary-free for tests."""

    class _Encoding:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text):
        return self._Encoding([(ord(char) % 200) + 10 for char in text])


def make_row():
    return {
        "sample_id": "T1",
        "user_id": "u1",
        "sessions": [{"session_id": "s1", "started_at": "2026-10-20T09:00:00+08:00"}],
        "events": [
            {"event_id": "e01", "session_id": "s1", "observed_time": "2026-10-20T09:00:00+08:00",
             "role": "user", "source": "question", "content": "你好", "train_target": False},
            {"event_id": "e02", "session_id": "s1", "observed_time": "2026-10-20T09:00:01+08:00",
             "role": "assistant", "source": "endogenous", "content": "在的", "train_target": True},
            {"event_id": "e03", "session_id": "s1", "observed_time": "2026-10-20T09:00:02+08:00",
             "role": "assistant", "source": "endogenous", "content": "说错", "train_target": False},
        ],
    }


def test_mask_only_supervises_train_target_assistant_content_and_eos():
    ids, labels = stream_tokens_and_labels(CharTokenizer(), make_row())
    assert len(ids) == len(labels)
    assert labels.count(EOS_ID) == 1          # only the train_target reply owns an eos
    supervised = [label for label in labels if label != IGNORE]
    assert len(supervised) > 0
    assert all(label in ids for label in supervised)
    assert labels[0] == IGNORE                 # header is never supervised
    assert IGNORE in labels                     # user/prefix/masked assistant exist


class TextTokenizer:
    """One token per character, losslessly reversible for golden-string asserts."""

    class _Encoding:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text):
        return self._Encoding([ord(char) for char in text])


def _decode(ids):
    """Inverse of `TextTokenizer.encode`, with the raw <eos> id spelled out."""
    return "".join("<eos>" if item == EOS_ID else chr(item) for item in ids)


def test_serialisation_is_exactly_the_course_text():
    row = make_row()
    row["events"].append({"event_id": "e04", "session_id": "s1",
                          "observed_time": "2026-10-20T09:00:03+08:00",
                          "role": "user", "content": "继续", "train_target": False})
    ids, _labels = stream_tokens_and_labels(TextTokenizer(), row)
    assert _decode(ids) == (
        "当前时间=2026-10-20T09:00:00+08:00；用户=u1\n"
        "用户：你好\n"
        "小梦：在的<eos>"
        "小梦：说错<eos>"
        "用户：继续\n"
    )


def test_dialogue_prompt_is_a_prefix_of_the_training_stream():
    tokenizer = TextTokenizer()
    row = make_row()
    row["events"] = row["events"][:1]                      # user probe only
    prompt_ids = encode_dialogue_prompt(tokenizer, row)
    assert _decode(prompt_ids) == (
        "当前时间=2026-10-20T09:00:00+08:00；用户=u1\n用户：你好\n" + ASSISTANT_PREFIX)
    training_ids, _labels = stream_tokens_and_labels(tokenizer, make_row())
    assert training_ids[:len(prompt_ids)] == prompt_ids      # same bytes, same order


def test_dialogue_prompt_rejects_rows_that_end_with_an_assistant_turn():
    with pytest.raises(ValueError):
        encode_dialogue_prompt(TextTokenizer(), make_row())


def test_windows_are_disjoint_and_cover_every_predictable_supervised_token():
    ids = list(range(10, 10 + 10_000))
    labels = [IGNORE] * len(ids)
    for position in range(0, len(ids) - 1, 7):
        labels[position] = ids[position]
    windows = build_windows(ids, labels, window=1000, overlap=100)
    covered = []
    for window in windows:
        for offset, label in enumerate(window["labels"]):
            if label != IGNORE:
                covered.append(window["start"] + offset)
    assert len(covered) == len(set(covered)), "a supervised position was counted twice"
    expected = {t for t in range(len(ids) - 1) if labels[t] != IGNORE}
    assert set(covered) == expected
    assert all(len(window["ids"]) <= 1000 for window in windows)


def test_packing_respects_cap_users_and_window_length():
    windows = [{"ids": [1] * 300, "labels": [IGNORE] * 300,
                "sample_id": f"s{index}", "user_id": f"u{index % 4}", "start": 0}
               for index in range(12)]
    packed = pack_windows(windows, pack_cap=2, window=4096)
    for item in packed:
        assert len(item["ids"]) == 4096
        assert len(item["users"]) <= 2
        assert len(set(item["users"])) == len(item["users"])


def tiny_checkpoint(path: Path, stage: LearningStage, store_uuid: str | None) -> None:
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.optim import DMLFriendlyAdamW

    config = dict(vocab_size=32, dim=16, conv_channels=4, ticks=2, n_anchors=2,
                  context_residual_dilations=(), cognitive_expansion_blocks=1,
                  cognitive_expansion_hidden=8, plastic_newborn_max=8)
    model = Brain3BlockLM(BlockLMConfig(**config))
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=2.8e-7)
    extra = stamp_stage({}, stage, persistent_memory=(
        {"schema": "brain3-persistent-memory/v4", "store_uuid": store_uuid,
         "latest_version": 0, "transaction_id": None} if store_uuid else None))
    state = build_ckpt(model, optimizer, config=config, global_step=5, seen_tokens=100,
                       epoch=0, shard=0, block_offset=0, extra=extra)
    save_ckpt(state, str(path))


def write_data(path: Path) -> None:
    row = {"sample_id": "D1", "user_id": "u1", "training_purpose": "local_dialogue_sft",
           "sessions": [{"session_id": "s1", "started_at": "2026-10-20T09:00:00+08:00"}],
           "events": [
               {"event_id": "e01", "session_id": "s1", "observed_time": "x",
                "role": "user", "content": "hi", "train_target": False},
               {"event_id": "e02", "session_id": "s1", "observed_time": "y",
                "role": "assistant", "content": "hello", "train_target": True},
           ]}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def write_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"<pad>": 0, "<unk>": 1, "<s>": 2,
                                            "</s>": 3, "<eos>": 4}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.save(str(path))


def test_dry_run_reports_stage_and_masked_token_budget(tmp_path):
    checkpoint = tmp_path / "dialogue.pt"
    data = tmp_path / "train.jsonl"
    tokenizer_path = tmp_path / "tok.json"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_data(data)
    write_tokenizer(tokenizer_path)
    result = train_dialogue_loop({"tokenizer": "unused"}, checkpoint_path=checkpoint,
                                 data_path=data, tokenizer_path=tokenizer_path,
                                 updates=1, save_every=0, log_path=None, dry_run=True)
    assert result["stage"] == LearningStage.DIALOGUE_POSTTRAINING.value
    assert result["window_tokens"] == 4096
    assert result["overlap_tokens"] == 384
    assert result["supervised_tokens"] > 0


def test_dry_run_reports_dev_windows_and_validation_interval(tmp_path):
    checkpoint = tmp_path / "dialogue.pt"
    data = tmp_path / "train.jsonl"
    dev = tmp_path / "development.jsonl"
    tokenizer_path = tmp_path / "tok.json"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_data(data)
    write_data(dev)
    write_tokenizer(tokenizer_path)
    result = train_dialogue_loop({"tokenizer": "unused"}, checkpoint_path=checkpoint,
                                 data_path=data, tokenizer_path=tokenizer_path,
                                 updates=1, save_every=0, log_path=None, dry_run=True,
                                 dev_data_path=dev, validate_every=25)
    assert result["dev_windows"] > 0
    assert result["validate_every"] == 25


def test_masked_ce_differs_from_unmasked_and_is_finite():
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig

    torch.manual_seed(0)
    model = Brain3BlockLM(BlockLMConfig(vocab_size=32, dim=16, conv_channels=4,
                                        ticks=2, n_anchors=2,
                                        context_residual_dilations=(),
                                        cognitive_expansion_blocks=0,
                                        plastic_newborn_max=8))
    tokens = torch.randint(1, 30, (1, 64))
    labels = tokens.clone()
    labels[:, :32] = IGNORE
    masked = dense_lm_streamed_backward(model, tokens, labels=labels)
    assert torch.isfinite(masked)
    unmasked = dense_lm_streamed_backward(model, tokens)
    assert torch.isfinite(unmasked)
    assert float(masked) != float(unmasked)


def test_planned_source_counts_respect_supply_and_policy_caps():
    from brain3.dialogue_training import planned_source_counts

    groups = {"handwritten": [{}] * 100, "cleaned": [{}] * 200,
              "mined": [{}] * 300, "distilled": [{}] * 400}
    counts = planned_source_counts({"groups": groups, "long": {}})
    assert sum(counts.values()) == 100
    assert counts["distilled"] <= 25          # policy cap
    assert counts["handwritten"] <= 30        # 3 repeats * 100/1000 * 100
    assert counts["cleaned"] >= 15            # deficit redistributed
    assert counts["mined"] >= 20
    assert all(value > 0 for value in counts.values())


def test_source_schedule_interleaves_the_requested_counts():
    from brain3.dialogue_training import build_source_schedule

    schedule = build_source_schedule({"handwritten": 10, "cleaned": 26,
                                      "mined": 39, "distilled": 25})
    assert len(schedule) == 100
    assert schedule.count("handwritten") == 10
    assert schedule.count("mined") == 39
    assert "__unknown__" not in schedule


def test_source_group_classification():
    from brain3.dialogue_training import source_group

    assert source_group({"source_batch": "batch_P_long"}) == "handwritten"
    assert source_group({"source_batch": "train"}) == "cleaned"
    assert source_group({"source_batch": "pool"}) == "mined"
    assert source_group({"source_batch": "distilled_pool"}) == "mined"
    assert source_group({"source_batch": "distilled_pool_v2"}) == "distilled"


def test_dry_run_reports_language_schedule(tmp_path):
    checkpoint = tmp_path / "dialogue.pt"
    data = tmp_path / "train.jsonl"
    tokenizer_path = tmp_path / "tok.json"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_data(data)
    write_tokenizer(tokenizer_path)
    result = train_dialogue_loop({"tokenizer": "unused"}, checkpoint_path=checkpoint,
                                 data_path=data, tokenizer_path=tokenizer_path,
                                 updates=1, save_every=0, log_path=None, dry_run=True,
                                 lr=5e-7, language_per_dialogue=4,
                                 validate_language_every=500,
                                 language_val_blocks=tmp_path / "val.npy",
                                 language_lr=2e-6, replay_shuffle=True,
                                 distilled_share=0.45)
    assert result["language_per_dialogue"] == 4
    assert result["validate_language_every"] == 500
    assert result["lr"] == 5e-7
    assert result["language_lr"] == 2e-6
    assert result["distilled_share"] == 0.45
    assert result["window_tokens"] == 4096 and result["pack_cap"] == 2
    assert result["batch_size"] == 1
    assert result["replay_shuffle"] is True
    assert result["language_val_blocks"].endswith("val.npy")


def write_blocks(path: Path, rows: int, *, vocab: int = 32, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    data = rng.integers(10, vocab, size=(rows, 4096), dtype=np.int64).astype("uint32")
    np.save(path, data)


def test_language_burst_runs_and_records_held_out_ce(tmp_path):
    checkpoint = tmp_path / "dialogue.pt"
    data = tmp_path / "train.jsonl"
    tokenizer_path = tmp_path / "tok.json"
    log = tmp_path / "run.jsonl"
    replay = tmp_path / "blocks.npy"
    val_blocks = tmp_path / "val.npy"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_data(data)
    write_tokenizer(tokenizer_path)
    write_blocks(replay, 2)
    write_blocks(val_blocks, 2)
    result = train_dialogue_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        data_path=data, tokenizer_path=tokenizer_path, updates=2, save_every=0,
        log_path=log, dry_run=False, replay_blocks=replay, replay_every=0,
        language_per_dialogue=2, language_val_blocks=val_blocks,
        validate_language_every=1)
    events = [json.loads(line)["event"]
              for line in log.read_text(encoding="utf-8").splitlines()]
    assert events.count("language") == 4          # 2 dialogue updates x 2 burst steps
    assert events.count("lang_dev") == 2          # measured after every update
    assert result["last_lang_ce"] is not None
    assert result["last_lang_ce"] > 0


def test_replay_shuffle_draws_across_the_whole_block_pool(tmp_path):
    checkpoint = tmp_path / "dialogue.pt"
    data = tmp_path / "train.jsonl"
    tokenizer_path = tmp_path / "tok.json"
    replay = tmp_path / "blocks.npy"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_data(data)
    write_tokenizer(tokenizer_path)
    write_blocks(replay, 8)
    ordered_log = tmp_path / "ordered.jsonl"
    train_dialogue_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        data_path=data, tokenizer_path=tokenizer_path, updates=2, save_every=0,
        log_path=ordered_log, dry_run=False, replay_blocks=replay, replay_every=0,
        language_per_dialogue=2)
    ordered = [json.loads(line)["block"]
               for line in ordered_log.read_text(encoding="utf-8").splitlines()
               if json.loads(line)["event"] == "language"]
    assert ordered == [0, 1, 2, 3]                 # corpus order when not shuffling

    shuffled_log = tmp_path / "shuffled.jsonl"
    train_dialogue_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        data_path=data, tokenizer_path=tokenizer_path, updates=2, save_every=0,
        log_path=shuffled_log, dry_run=False, replay_blocks=replay, replay_every=0,
        language_per_dialogue=2, replay_shuffle=True)
    shuffled = [json.loads(line)["block"]
                for line in shuffled_log.read_text(encoding="utf-8").splitlines()
                if json.loads(line)["event"] == "language"]
    assert shuffled != [0, 1, 2, 3]
    assert max(shuffled) < 8


def test_build_dataset_groups_rows_by_source(tmp_path):
    from brain3.dialogue_training import build_dataset

    tokenizer_path = tmp_path / "tok.json"
    write_tokenizer(tokenizer_path)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = []
    for index, source in enumerate(("batch_A_tech", "train", "pool", "distilled_pool_v2")):
        rows.append({
            "sample_id": f"S{index}", "user_id": f"u{index}",
            "training_purpose": "local_dialogue_sft",
            "source_batch": source,
            "sessions": [{"session_id": "s1", "started_at": "2026-10-20T09:00:00+08:00"}],
            "events": [
                {"event_id": "e01", "session_id": "s1", "observed_time": "x",
                 "role": "user", "content": "你好", "train_target": False},
                {"event_id": "e02", "session_id": "s1", "observed_time": "y",
                 "role": "assistant", "content": "在的", "train_target": True},
            ],
        })
    data = tmp_path / "train.jsonl"
    data.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8")
    dataset = build_dataset(tokenizer, data)
    assert set(dataset["groups"]) == {"handwritten", "cleaned", "mined", "distilled"}
    assert all(dataset["groups"][name] for name in dataset["groups"])


def test_shorter_windows_raise_the_supervised_density(tmp_path):
    from brain3.dialogue_training import build_dataset

    tokenizer_path = tmp_path / "tok.json"
    write_tokenizer(tokenizer_path)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = []
    for index in range(40):
        rows.append({
            "sample_id": f"S{index}", "user_id": f"u{index}",
            "training_purpose": "local_dialogue_sft",
            "source_batch": "batch_A_test",
            "sessions": [{"session_id": "s1", "started_at": "2026-10-20T09:00:00+08:00"}],
            "events": [
                {"event_id": "e01", "session_id": "s1", "observed_time": "x",
                 "role": "user", "content": "你好", "train_target": False},
                {"event_id": "e02", "session_id": "s1", "observed_time": "y",
                 "role": "assistant", "content": "在的", "train_target": True},
            ],
        })
    data = tmp_path / "train.jsonl"
    data.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8")

    def density(dataset):
        windows = [window for items in dataset["groups"].values() for window in items]
        supervised = [sum(1 for label in window["labels"] if label != IGNORE)
                      for window in windows]
        return sum(supervised) / (len(windows) * len(windows[0]["ids"]))

    long = build_dataset(tokenizer, data, window_tokens=4096, pack_cap=2)
    short = build_dataset(tokenizer, data, window_tokens=512, pack_cap=2)
    first_group = next(iter(short["groups"].values()))
    assert len(first_group[0]["ids"]) == 512
    assert density(short) > 4 * density(long)


def test_batched_updates_run_and_log_the_batch_size(tmp_path):
    checkpoint = tmp_path / "dialogue.pt"
    data = tmp_path / "train.jsonl"
    tokenizer_path = tmp_path / "tok.json"
    log = tmp_path / "run.jsonl"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_data(data)
    write_tokenizer(tokenizer_path)
    result = train_dialogue_loop(
        {"tokenizer": str(tokenizer_path)}, checkpoint_path=checkpoint,
        data_path=data, tokenizer_path=tokenizer_path, updates=2, save_every=0,
        log_path=log, dry_run=False, window_tokens=64, overlap_tokens=16,
        batch_size=2)
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    steps = [event for event in events if event["event"] == "step"]
    assert len(steps) == 2
    assert all(event["batch"] == 2 for event in steps)
    assert result["seen_tokens"] > 0


def test_behavior_probe_reports_collapse_metrics(tmp_path):
    """探针必须真的生成回复并给出四项塌缩指标（不是空壳）。"""
    from brain3.dialogue_training import run_behavior_probe

    checkpoint = tmp_path / "dialogue.pt"
    tokenizer_path = tmp_path / "tok.json"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_tokenizer(tokenizer_path)

    from tokenizers import Tokenizer
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.dialogue_training import _load_checkpoint

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint_data, _stage = _load_checkpoint(checkpoint)
    model = Brain3BlockLM(BlockLMConfig(**checkpoint_data["config"]))
    model.load_state_dict(checkpoint_data["model"])
    rows = [{"user_id": "u1",
             "sessions": [{"session_id": "s1", "started_at": "2027-03-01T19:40:00+08:00"}],
             "events": [{"event_id": "e1", "session_id": "s1",
                         "observed_time": "2027-03-01T19:40:00+08:00",
                         "role": "user", "content": "今天又被当众说了一顿",
                         "train_target": False}]}]
    metrics = run_behavior_probe(model, tokenizer, rows, device="cpu", max_new_tokens=3)
    assert metrics["count"] == 1
    for key in ("question_rate", "opener_diversity", "repeated_8gram_share",
                "mean_reply_chars", "top_opener"):
        assert key in metrics
    assert 0.0 <= metrics["question_rate"] <= 1.0


def test_dry_run_reports_behavior_probe_interval(tmp_path):
    checkpoint = tmp_path / "dialogue.pt"
    data = tmp_path / "train.jsonl"
    tokenizer_path = tmp_path / "tok.json"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_data(data)
    write_tokenizer(tokenizer_path)
    result = train_dialogue_loop({"tokenizer": "unused"}, checkpoint_path=checkpoint,
                                 data_path=data, tokenizer_path=tokenizer_path,
                                 updates=1, save_every=0, log_path=None, dry_run=True,
                                 behavior_probe_every=50)
    assert result["behavior_probe_every"] == 50


def test_repeated_token_positions_flags_ngram_loops():
    from brain3.dialogue_training import repeated_token_positions

    assert repeated_token_positions([1, 2, 3, 4, 5], n=3) == []
    loop = [9, 8, 7, 9, 8, 7, 9, 8, 7]
    positions = repeated_token_positions(loop, n=3)
    assert positions, "repeated n-grams must be flagged"
    for position in positions:
        gram = loop[position - 2:position + 1]
        assert gram in [loop[i:i + 3] for i in range(0, position - 2)], gram
    separated = [9, 8, 7, 1, 9, 8, 7]
    assert repeated_token_positions(separated, n=3), \
        "a repeat separated by junk must also be flagged"


def test_unlikelihood_option_runs_without_changing_batch_path(tmp_path):
    from brain3.dialogue_training import train_dialogue_loop

    checkpoint = tmp_path / "dialogue.pt"
    data = tmp_path / "train.jsonl"
    tokenizer_path = tmp_path / "tok.json"
    tiny_checkpoint(checkpoint, LearningStage.DIALOGUE_POSTTRAINING, "store-uuid")
    write_data(data)
    write_tokenizer(tokenizer_path)
    log_path = tmp_path / "log.jsonl"
    result = train_dialogue_loop(
        {"tokenizer": "unused"}, checkpoint_path=checkpoint, data_path=data,
        tokenizer_path=tokenizer_path, updates=2, save_every=0,
        log_path=log_path, dry_run=False, batch_size=1,
        unlikelihood_every=1, unlikelihood_weight=0.2)
    assert result["updates"] == 2
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["event"] == "step" for event in events)


def test_unlikelihood_penalty_returns_none_or_finite():
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.dialogue_training import unlikelihood_penalty

    config = dict(vocab_size=32, dim=16, conv_channels=4, ticks=2, n_anchors=2,
                  context_residual_dilations=(), cognitive_expansion_blocks=1,
                  cognitive_expansion_hidden=8, plastic_newborn_max=8)
    model = Brain3BlockLM(BlockLMConfig(**config))
    penalty = unlikelihood_penalty(model, [1, 2, 3], [0] * 5, device="cpu",
                                   temperature=0.9, seed=7)
    if penalty is not None:
        value = float(penalty.detach())
        assert value >= 0.0 and value < 1e6
