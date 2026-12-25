"""C16: selection provenance and honest, matched prediction-only measurements.

Small temporary lives only; these are engineering gates, not capability scores.
"""
import copy
import json
from types import SimpleNamespace

import pytest

from scripts import world_measurements as live
from seed.core import CoreConfig, SeedCore
from seed.organ import CharacterOrgan
from seed.persist import load_state, save_state


@pytest.fixture(autouse=True)
def stable_machine(monkeypatch):
    import seed.core as core
    monkeypatch.setattr(core, "_available_memory_bytes", lambda: 1024 ** 3)


def config():
    return CoreConfig(seed=42, initial_nodes=3, initial_edges=3)


def world(tmp_path, *, selection=True, test=True):
    directory = tmp_path / "world"
    directory.mkdir()
    (directory / "train.txt").write_bytes(b"ab\ncd\nef\ngh\n" * 5)
    if selection:
        (directory / "selection_lang.txt").write_bytes(b"unseen purple nebula\nunique crystal asteroid\n")
        (directory / "selection.txt").write_bytes((directory / "selection_lang.txt").read_bytes())
    if test:
        (directory / "test_lang.txt").write_bytes(b"historic contaminated test\n")
    return directory


def run(directory, steps=2, every=1, **kwargs):
    return live.run_legacy_measurement(steps, every, world_dir=directory, config=config(), **kwargs)


def telemetry(path):
    return [json.loads(line.split(" ", 1)[1]) for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("TELEMETRY ")]


def state():
    spec = CharacterOrgan().describe()
    return SeedCore(config(), prediction_channels=spec.observation_channels,
                    action_channels=tuple(spec.action_limits)).state_dict()


def test_explicit_selection_never_uses_historical_test_as_judge(tmp_path):
    directory = world(tmp_path)
    log = directory / "metrics.jsonl"
    result = run(directory, birth=True, log_path=log)
    saved = load_state(directory / "subject.json")
    plan = saved["progress"]["life"]["evaluation"]
    assert plan["source"]["path"] == str((directory / "selection_lang.txt").resolve())
    assert any("legacy test" in item["usage"] and item["sha256"] == live.digest(
        (directory / "test_lang.txt").read_bytes()) for item in plan["historical_sources"])
    allowed = [live.item_sequence(it) for it in live.load_items(directory / "selection_lang.txt")]
    assert all(item in allowed for item in saved["core"]["growth_state"]["val_buffer"])
    row = telemetry(log)[-1]
    assert row["selection_subject"]["questions"] == 2
    assert row["independent_acceptance"]["status"] == "refused"
    assert row["held_item_subject"]["exact"] is None
    assert row["held_item_subject"]["measured"] == 0
    assert result["capability_claim_allowed"] is False


def test_legacy_test_only_is_selection_and_never_a_new_exam(tmp_path):
    directory = world(tmp_path, selection=False)
    result = run(directory, birth=True)
    plan = load_state(directory / "subject.json")["progress"]["life"]["evaluation"]
    assert plan["source"]["path"].endswith("test_lang.txt")
    assert "selection" in plan["role"]
    assert result["independent_acceptance"]["questions"] == 0
    assert not result["capability_claim_allowed"]


def test_no_clean_pool_still_allows_ordinary_autonomous_life(tmp_path):
    directory = world(tmp_path, selection=False, test=False)
    log = directory / "metrics.jsonl"
    result = run(directory, birth=True, log_path=log)
    assert result["success"] and result["processed"] == 2
    row = telemetry(log)[-1]
    assert row["selection_subject"]["whole_answer_exact"] is None
    assert row["selection_subject"]["questions"] == 0
    assert "ordinary life" in row["selection_mode"]
    assert load_state(directory / "subject.json")["core"]["growth_state"]["val_buffer"] == []
    assert result["independent_acceptance"]["status"] == "refused"


def test_training_and_near_copy_windows_are_excluded_from_selection(tmp_path):
    directory = world(tmp_path)
    text = "the identical historical content occurs inside this source"
    (directory / "train.txt").write_text(text + "\n", encoding="utf-8")
    (directory / "selection_lang.txt").write_text(text + "!!!\n" + "unrelated asteroid\n", encoding="utf-8")
    items, plan, _ = live.selection_plan(directory, {}, (directory / "train.txt").read_bytes())
    assert items == [b"unrelated asteroid"]
    assert plan["dropped_items"] == 1


def test_padding_cannot_hide_contaminated_scored_window(tmp_path):
    directory = world(tmp_path)
    old = b"abcdefghij" * 7
    (directory / "train.txt").write_bytes(old + b"\n")
    padded = old[:live.JUDGE_WINDOW] + b" completely different suffix" * 40
    (directory / "selection_lang.txt").write_bytes(padded + b"\n")
    items, plan, _ = live.selection_plan(directory, {}, (directory / "train.txt").read_bytes())
    assert items == [] and plan["dropped_items"] == 1


def test_missing_prior_training_evidence_refuses_novel_selection(tmp_path):
    directory = world(tmp_path)
    history = {"world": {"file": {"path": str(tmp_path / "missing.txt"), "sha256": "missing"}}}
    items, plan, _ = live.selection_plan(directory, history, b"ab\n")
    assert items == [] and not plan["history_sources_complete"]
    assert "missing historical training" in plan["historical_sources"][0]["usage"]


def test_short_retention_has_real_answers_and_single_byte_is_unmeasured():
    s = state()
    short = "你好".encode("utf-8")
    row = live.item_exact(s, short)
    assert row["measured"] > 0
    assert len(bytes.fromhex(row["predicted_hex"])) == row["measured"]
    seq = live.item_sequence(short)["sequence"]
    assert sum(bool(step["targets"]) for step in seq) == row["measured"]
    empty = live.item_exact(s, b"x")
    assert empty["status"] == "unmeasured" and empty["whole_correct"] is None
    assert live.aggregate([empty])["questions"] == 0


def test_ngram_and_frozen_and_subject_score_identical_windows():
    s = state()
    items = [b"abcd", b"xy" * 100, "甲：你好呀".encode("utf-8")]
    subject = [live.item_exact(s, item) for item in items]
    frozen = [live.item_exact(s, item) for item in items]
    blind = live.ngram_items(b"abcdefgh" * 4, items)
    for a, b, c in zip(subject, frozen, blind):
        assert a == b
        for key in ("window_hex", "item_sha256", "prefix_bytes", "expected_hex", "measured"):
            assert a[key] == c[key]


def test_ngram_is_frozen_across_answers_and_question_boundaries():
    # With no z contexts in training, every unseen context must keep falling
    # back to a. Updating from exam answers would start predicting z instead.
    items = [b"azzzzz", b"zzzzz"]
    rows = live.ngram_items(b"ab" * 4, items, order=1, prefix_len=1)
    assert bytes.fromhex(rows[0]["predicted_hex"]) == b"b" + b"a" * 4
    assert bytes.fromhex(rows[1]["predicted_hex"]) == b"a" * 4


def test_whole_question_rate_is_not_byte_rate_or_binomial_byte_trials():
    rows = [live.answer_metrics(b"abc", 1, b"bX"), live.answer_metrics(b"abcde", 1, b"bcde")]
    score = live.aggregate(rows)
    assert score["whole_correct"] == 1 and score["questions"] == 2
    assert score["whole_answer_exact"] == .5
    assert score["byte_exact_diagnostic"] == 5 / 6
    assert "bytes are not independent" in score["statistical_unit"]


def test_prediction_only_measurement_keeps_memory_and_growth_inputs_without_mutation():
    s = state()
    s["memory"]["learned-memory"] = {"value": 7}
    s["growth_state"]["attempts"] = 2
    s["prediction_bias"]["read.bit.0"] = -.5
    s["rules"]["prediction"] = [["input", 0, "resource.memory_entries"],
                                  ["input", 1, "growth.attempts"],
                                  ["add", 0, 0, 1], ["emit", "read.bit.0", 0], ["halt"]]
    before = copy.deepcopy(s)
    row = live.item_exact(s, b"ab", prefix_len=1)
    reference = SeedCore.from_state_dict(s)
    predictions, _ = reference.tick(live.byte_obs(ord("a")), forced_actions=live.NEUTRAL_ACT,
                                    adapt=False, traces=False)
    expected = sum(1 << b for b in range(8) if predictions[f"read.bit.{b}"] > 0)
    assert bytes.fromhex(row["predicted_hex"]) == bytes([expected])
    assert expected & 1
    assert s == before


def test_seen_budget_uses_current_file_not_lifetime_consumed_or_unread_feed():
    progress = {"read_offset": 31500, "consumed": 122086, "fed": 31500}
    assert live.seen_prefix(progress, SimpleNamespace(unread_count=914)) == 30587
    assert live.seen_prefix({"read_offset": 0}, SimpleNamespace(unread_count=1500)) == 0


def test_retention_has_actual_same_question_historical_frozen_baseline(tmp_path):
    directory = world(tmp_path)
    log = directory / "metrics.jsonl"
    run(directory, 4, 4, birth=True, log_path=log)
    first = telemetry(log)[-1]
    assert first["retention_subject"] and first["retention_frozen"]
    for current, old in zip(first["retention_subject"], first["retention_frozen"]):
        assert current["measured"] == old["measured"] > 0
        assert current["item_sha256"] == old["item_sha256"]
        assert len(bytes.fromhex(old["predicted_hex"])) == old["measured"]
    run(directory, 1, 1, log_path=log)
    assert telemetry(log)[-1]["retention_frozen"] == first["retention_frozen"]


def test_telemetry_does_not_change_life_or_selection_rng(tmp_path):
    directory = world(tmp_path)
    a, b = directory / "a.json", directory / "b.json"
    run(directory, 4, 0, save_path=a, birth=True)
    run(directory, 4, 1, save_path=b, birth=True)
    sa, sb = load_state(a), load_state(b)
    assert sa["core"] == sb["core"]
    assert sa["organ"] == sb["organ"]
    assert sa["progress"]["life"]["judge_rng"] == sb["progress"]["life"]["judge_rng"]


def test_resume_matches_uninterrupted_and_does_not_exclude_own_selection(tmp_path):
    directory = world(tmp_path)
    a, b = directory / "split.json", directory / "whole.json"
    run(directory, 2, 1, save_path=a, birth=True)
    run(directory, 2, 1, save_path=a)
    run(directory, 4, 1, save_path=b, birth=True)
    sa, sb = load_state(a), load_state(b)
    assert sa["core"] == sb["core"] and sa["organ"] == sb["organ"]
    assert sa["progress"]["life"]["evaluation"]["accepted_items"] == 2


def test_legacy_130k_source_is_readonly_and_continues_only_in_new_path(tmp_path):
    directory = world(tmp_path)
    source = directory / "subject.json"
    run(directory, birth=True)
    old = load_state(source)
    old["step"] = old["core"]["step_index"] = 130000
    p = old["progress"]["life"]
    p["start"]["step"] = 130000 - p["processed"]
    p["version"] = 1
    p.pop("evaluation")
    p["retention_items"] = ["x"]
    save_state(source, old)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="read-only"):
        run(directory)
    dest = tmp_path / "isolated" / "subject.json"
    result = run(directory, 1, 1, source_snapshot=source, save_path=dest)
    assert source.read_bytes() == before
    after = load_state(dest)
    assert result["total_step"] == 130001
    assert after["progress"]["life"]["frozen"] == p["frozen"]
    assert after["progress"]["life"]["legacy_retention_items"] == ["x"]
    plan = after["progress"]["life"]["evaluation"]
    assert any("v1 growth" in entry["usage"] for entry in plan["historical_sources"])
    assert not result["capability_claim_allowed"]
    run(directory, 1, 0, save_path=dest)


@pytest.mark.parametrize("target", ["source", "existing", "dataset", "log-source"])
def test_snapshot_import_refuses_overwriting_or_aliases_before_writing(tmp_path, target):
    directory = world(tmp_path)
    source = directory / "subject.json"
    run(directory, birth=True)
    before = source.read_bytes()
    dest = tmp_path / "isolated.json"
    kwargs = {"source_snapshot": source, "save_path": dest}
    if target == "source":
        kwargs["save_path"] = source
    elif target == "existing":
        dest.write_bytes(b"keep existing")
    elif target == "dataset":
        kwargs["log_path"] = directory / "train.txt"
    else:
        kwargs["log_path"] = source
    with pytest.raises(ValueError):
        run(directory, **kwargs)
    assert source.read_bytes() == before
    if target == "existing":
        assert dest.read_bytes() == b"keep existing"


def test_changed_selection_refuses_resume_and_keeps_previous_save(tmp_path):
    directory = world(tmp_path)
    run(directory, birth=True)
    source = directory / "subject.json"
    before = source.read_bytes()
    (directory / "selection_lang.txt").write_bytes(b"changed selection\n")
    with pytest.raises(ValueError, match="selection source"):
        run(directory)
    assert source.read_bytes() == before


def test_saved_queue_mismatch_is_rejected_before_resume_write(tmp_path):
    directory = world(tmp_path)
    run(directory, birth=True)
    source = directory / "subject.json"
    saved = load_state(source)
    saved["organ"]["inner"]["queue"][-1] ^= 1
    save_state(source, saved)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="queue disagrees"):
        run(directory)
    assert source.read_bytes() == before


def test_continuation_source_stays_protected_on_later_resume(tmp_path):
    directory = world(tmp_path)
    source = directory / "subject.json"
    run(directory, birth=True)
    before = source.read_bytes()
    dest = tmp_path / "isolated.json"
    run(directory, source_snapshot=source, save_path=dest)
    with pytest.raises(ValueError, match="continuation source"):
        run(directory, save_path=dest, log_path=source)
    assert source.read_bytes() == before


def test_renamed_historical_test_cannot_become_independent_acceptance(tmp_path):
    directory = world(tmp_path, selection=False)
    raw = (directory / "test_lang.txt").read_bytes()
    (directory / "test_lang.txt").rename(directory / "selection_lang.txt")
    result = run(directory, birth=True)
    plan = load_state(directory / "subject.json")["progress"]["life"]["evaluation"]
    assert plan["source"]["sha256"] == live.digest(raw)
    assert result["independent_acceptance"]["status"] == "refused"
    assert result["independent_acceptance"]["questions"] == 0
    assert not result["capability_claim_allowed"]


def fresh_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "ROOT", tmp_path)
    directory = world(tmp_path)
    run(directory, 2, 0, birth=True)
    paper = tmp_path / "new_paper.txt"
    paper.write_bytes(b"cobalt observatory quietly charts distant quasar light\n")
    sources = [{**live.file_identity(path), "role": "training" if path.name.startswith("train") else "selection"}
               for path in directory.glob("*.txt")]
    provenance = {"source": "owner wrote this isolated paper this round", "untouched": True,
                  "history_complete": True, "sha256": live.file_identity(paper)["sha256"]}
    return directory / "subject.json", paper, sources, provenance, tmp_path / "answer.json"


def fresh_call(setup, **overrides):
    subject, paper, sources, provenance, output = setup
    kwargs = {"history_sources": sources, "provenance": provenance,
              "output_path": output, "expected_questions": 1}
    kwargs.update(overrides)
    return live.acceptance_once(subject, paper, **kwargs)


def test_fresh_entry_measures_once_without_writing_back_to_life(tmp_path, monkeypatch):
    setup = fresh_setup(tmp_path, monkeypatch)
    subject, paper, _, _, _ = setup
    subject_before, paper_before = subject.read_bytes(), paper.read_bytes()
    result = fresh_call(setup)
    assert result["status"] == "measured" and result["role"] == "independent_once"
    assert result["questions"] == 1 and result["paper_status"] == "public_after_use"
    rows = [result["rows"]["subject"], result["rows"]["frozen"], *result["rows"]["ngram"].values()]
    assert all(row["questions"] == 1 for row in rows)
    assert len({row["rows"][0]["window_hex"] for row in rows}) == 1
    assert len({row["rows"][0]["expected_hex"] for row in rows}) == 1
    assert subject.read_bytes() == subject_before and paper.read_bytes() == paper_before
    with pytest.raises(ValueError, match="already consumed"):
        fresh_call(setup, output_path=tmp_path / "second.json")


@pytest.mark.parametrize("kind", ["origin", "digest", "incomplete", "missing_pool", "empty", "count"])
def test_fresh_entry_rejects_missing_or_empty_provenance_before_any_score(tmp_path, monkeypatch, kind):
    setup = fresh_setup(tmp_path, monkeypatch)
    _, paper, sources, provenance, output = setup
    kwargs = {}
    if kind == "origin":
        provenance["source"] = ""
    elif kind == "digest":
        provenance["sha256"] = "wrong"
    elif kind == "incomplete":
        provenance["history_complete"] = False
    elif kind == "missing_pool":
        kwargs["history_sources"] = sources[:1]
    elif kind == "empty":
        paper.write_bytes(b"")
        provenance["sha256"] = live.file_identity(paper)["sha256"]
    else:
        kwargs["expected_questions"] = 24
    monkeypatch.setattr(live, "item_exact", lambda *args: pytest.fail("invalid paper must not be answered"))
    with pytest.raises(ValueError):
        fresh_call(setup, **kwargs)
    assert not output.exists()
    assert not list((tmp_path / "evidence/c16/used_language_papers").glob("*.json"))


@pytest.mark.parametrize("kind", ["train", "selection", "old_test", "window"])
def test_fresh_entry_checks_all_historical_roles_and_scored_windows(tmp_path, monkeypatch, kind):
    setup = fresh_setup(tmp_path, monkeypatch)
    subject, paper, sources, provenance, _ = setup
    if kind == "window":
        prefix = b"abcdefghij" * 7
        raw = prefix + b" old ending" * 80
        path = tmp_path / "world/train.txt"
        path.write_bytes(raw + b"\n")
        saved = load_state(subject)
        saved["progress"]["life"]["file"] = live.file_identity(path)
        save_state(subject, saved)
        for entry in sources:
            if entry["path"] == str(path.resolve()):
                entry.update(live.file_identity(path))
        paper.write_bytes(prefix[:live.JUDGE_WINDOW] + b" new ending" * 80 + b"\n")
    else:
        name = {"train": "train.txt", "selection": "selection_lang.txt", "old_test": "test_lang.txt"}[kind]
        paper.write_bytes((tmp_path / "world" / name).read_bytes().splitlines()[0] + b"!!!\n")
    provenance["sha256"] = live.file_identity(paper)["sha256"]
    monkeypatch.setattr(live, "item_exact", lambda *args: pytest.fail("contaminated paper must not be answered"))
    with pytest.raises(ValueError, match="duplicates full item/scored window"):
        fresh_call(setup)


def test_used_paper_near_copy_is_rejected_after_rename_and_whitespace_change(tmp_path, monkeypatch):
    setup = fresh_setup(tmp_path, monkeypatch)
    fresh_call(setup)
    subject, paper, sources, provenance, _ = setup
    renamed = tmp_path / "renamed.txt"
    renamed.write_bytes(paper.read_bytes().replace(b" ", b"  "))
    provenance = {**provenance, "sha256": live.file_identity(renamed)["sha256"]}
    with pytest.raises(ValueError, match="duplicates full item/scored window"):
        fresh_call((subject, renamed, sources, provenance, tmp_path / "renamed_result.json"))


def test_failed_fresh_score_still_consumes_exposed_paper(tmp_path, monkeypatch):
    setup = fresh_setup(tmp_path, monkeypatch)

    def fail(*args):
        raise RuntimeError("prediction interrupted")

    monkeypatch.setattr(live, "item_exact", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        fresh_call(setup)
    with pytest.raises(ValueError, match="already consumed"):
        fresh_call(setup)


def test_fresh_entry_refuses_overwriting_a_historical_input(tmp_path, monkeypatch):
    setup = fresh_setup(tmp_path, monkeypatch)
    subject = setup[0]
    before = subject.read_bytes()
    with pytest.raises(FileExistsError):
        fresh_call(setup, output_path=subject)
    assert subject.read_bytes() == before


def test_fresh_entry_default_accepts_exactly_24_new_questions(tmp_path, monkeypatch):
    import random
    import string
    setup = fresh_setup(tmp_path, monkeypatch)
    subject, paper, sources, provenance, output = setup
    rng = random.Random(216)
    paper.write_text("\n".join("".join(rng.choices(string.ascii_lowercase, k=40))
                               for _ in range(24)) + "\n", encoding="utf-8")
    provenance["sha256"] = live.file_identity(paper)["sha256"]
    # No expected_questions override: exercise the actual 24-question contract.
    result = live.acceptance_once(subject, paper, history_sources=sources,
                                  provenance=provenance, output_path=output)
    assert result["questions"] == 24
    assert result["rows"]["subject"]["questions"] == 24
    assert result["rows"]["frozen"]["questions"] == 24


def test_fresh_entry_rejects_encoded_reports_as_historical_material(tmp_path, monkeypatch):
    setup = fresh_setup(tmp_path, monkeypatch)
    encoded = tmp_path / "old_score.json"
    encoded.write_text('{"window_hex":"616263"}', encoding="utf-8")
    sources = setup[2] + [{**live.file_identity(encoded), "role": "evaluation"}]
    with pytest.raises(ValueError, match="original UTF-8 text materials"):
        fresh_call(setup, history_sources=sources)
