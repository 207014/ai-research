"""Regressions for the clean seed's read, observation and forgetting boundaries.

These are finite implementation checks, not evidence of learned capability.
"""

import copy
import json
import math

import pytest

from seed import experience


NO_BIRTH = {"seed": 0.0}


def _sub(state, mode="byte", features=None):
    return state["modes"][mode]["submodels"][experience._signature(features or {"x": 0})]


def _program(value=0, *, weight=0.01):
    expr = ["const", value]
    return {"expr": expr, "code": experience._compile(expr, 256),
            "complexity": 1, "weight": weight, "born_at": 0,
            "prequential_count": 0, "prequential_log_score": 0.0}


def _model(count=3):
    state = experience.new_state()
    experience.observe(state, "byte", 0, {"x": 0}, policy=NO_BIRTH)
    sub = _sub(state)
    sub["programs"] = [_program(i) for i in range(count)]
    experience._weights_normalize(sub)
    return state


class _NoReplayBuffer(list):
    def __iter__(self):
        raise AssertionError("observation/refresh must not replay the buffer")

    def __getitem__(self, key):
        if isinstance(key, slice):
            raise AssertionError("unbounded observation must not copy the buffer")
        return super().__getitem__(key)

    def __deepcopy__(self, memo):
        raise AssertionError("buffer must not be deep-copied")


def test_predict_and_surprise_do_not_create_modes_alphabets_or_submodels():
    state = experience.new_state(max_modes=1, max_submodels=1, max_alphabet=1)
    before = copy.deepcopy(state)
    assert experience.predict(state, "unseen", {"x": 1}) == [1 / 256] * 256
    assert experience.predict(state, "action.channel", {"channel": 9}) == []
    assert experience.prediction_bits(state, "unseen", 7, {"x": 1}) == 8.0
    assert experience.prediction_bits(state, "action.channel", "1/3", {}) == "inf"
    assert state == before
    experience.observe(state, "action.channel", "1/3", {"x": 1}, policy=NO_BIRTH)
    before = copy.deepcopy(state)
    assert experience.predict(state, "action.channel", {"other": 2}) == [1.0]
    assert experience.prediction_bits(state, "action.channel", "2/3", {"x": 1}) == "inf"
    assert state == before


@pytest.mark.parametrize("history_length", [0, 3000])
def test_real_observation_scores_each_resident_once_without_history(monkeypatch, history_length):
    monkeypatch.setattr(experience, "_consolidate_programs", lambda *a, **k: 0)
    state = _model()
    sub = _sub(state)
    buffer = _NoReplayBuffer([None] * history_length)
    sub["buffer"] = buffer
    state["refresh"] = 1
    count = len(sub["programs"])
    calls = []

    def predict_program(program, features, size, alphabet_values=None):
        calls.append(program["expr"])
        return 0

    monkeypatch.setattr(experience, "_program_pred", predict_program)
    expected = experience.predict(state, "byte", {"x": 1})
    calls.clear()
    p_unknown = experience._p_unknown(sub, 256)[0]
    probability = 1 - state["epsilon"] + state["epsilon"] * p_unknown
    result = experience.observe(state, "byte", 0, {"x": 1})
    after = _sub(state)
    assert result["distribution"] == expected
    assert len(calls) == count
    assert after["buffer"] is buffer and len(buffer) == history_length + 1
    for program in after["programs"][:count]:
        assert program["prequential_count"] == 1
        assert program["prequential_log_score"] == pytest.approx(math.log(probability))
    for program in after["programs"][count:]:
        assert program["prequential_count"] == 0
        assert program["prequential_log_score"] == 0
        assert program["born_at"] == after["updates"]
    calls.clear()
    next_count = len(after["programs"])
    experience.observe(state, "byte", 1, {"x": 2})
    assert len(calls) == next_count
    assert all(program["prequential_count"] == 2 for program in _sub(state)["programs"][:count])


def _scored_program(value, count, prob, baseline_prob, *, invalid=0):
    program = _program(value)
    program.update(prequential_count=count,
                   prequential_log_score=count * math.log(prob),
                   prequential_baseline=count * math.log(baseline_prob),
                   prequential_invalid=invalid)
    return program


def test_burdensome_programs_forgotten_after_young_window_with_approval():
    state = experience.new_state(refresh=8)
    experience.observe(state, "byte", 0, {"x": 0}, policy=NO_BIRTH)
    sub = _sub(state)
    bad = _scored_program(0, 10, 0.001, 0.5)
    dead = _scored_program(1, 10, 0.5, 0.5, invalid=10)
    good = _scored_program(2, 10, 0.9, 0.5)
    young = _scored_program(3, 3, 0.001, 0.5)
    sub["programs"] = [bad, dead, good, young]
    experience._weights_normalize(sub)
    mass_before = experience._sub_mass(sub)
    experience._refresh_programs(state, sub, ["x"], 256, None, policy={"seed": 0.0})
    residents = sub["programs"]
    assert good in residents and young in residents
    assert bad not in residents and dead not in residents
    assert state["forgetting"] == 2
    assert experience._sub_mass(sub) == pytest.approx(mass_before)


def test_memory_rule_veto_keeps_burdensome_programs():
    state = experience.new_state(refresh=8)
    experience.observe(state, "byte", 0, {"x": 0}, policy=NO_BIRTH)
    sub = _sub(state)
    bad = _scored_program(0, 10, 0.001, 0.5)
    sub["programs"] = [bad]
    experience._weights_normalize(sub)
    experience._refresh_programs(state, sub, ["x"], 256, None,
                                 policy={"seed": 0.0, "_memory": lambda entries: [False] * len(entries)})
    assert sub["programs"] == [bad]
    assert state["forgetting"] == 0


def test_refresh_retains_many_homogeneous_low_share_programs(monkeypatch):
    state = _model(0)
    sub = _sub(state)
    # Behaviourally DISTINCT hypotheses with tiny normalized shares must all
    # survive (no share-based cap); identical duplicates may be merged instead.
    sub["programs"] = [_program(i) for i in range(160)]
    for program in sub["programs"]:
        program.update(prequential_count=20, prequential_log_score=-10.0,
                       prequential_baseline=20 * math.log(1 / 256))
    experience._weights_normalize(sub)
    residents = list(sub["programs"])
    assert all(program["weight"] < 0.02 for program in residents)
    sub["buffer"] = _NoReplayBuffer([None] * 5000)

    def no_prediction(*args, **kwargs):
        raise AssertionError("refresh must consume scores, not execute programs")

    monkeypatch.setattr(experience, "_program_pred", no_prediction)
    monkeypatch.setattr(experience, "_consolidate_programs", lambda *a, **k: 0)  # probe compression is not buffer replay
    experience._refresh_programs(state, sub, ["x"], 256, None)
    assert all(any(program is resident for program in sub["programs"]) for resident in residents)
    assert state["forgetting"] == 0
    assert experience._sub_mass(sub) == pytest.approx(1.0)


def test_birth_cursor_covers_late_features_and_both_operand_positions(monkeypatch):
    state = _model(0)
    sub = _sub(state)
    names = sorted([f"f{i:02}" for i in range(40)] + ["ordinary.s"])
    offered = []

    def offer(state, sub, expr, size, **kwargs):
        offered.append(expr)
        return False

    def no_cartesian_materialization(*args, **kwargs):
        raise AssertionError("program birth must use its cursor")

    monkeypatch.setattr(experience, "_add_program", offer)
    monkeypatch.setattr(experience.itertools, "combinations", no_cartesian_materialization)
    for _ in names:
        before = len(offered)
        experience._seed_programs(state, sub, names, 256)
        assert len(offered) - before <= 4
    assert {expr[1] for expr in offered if expr[0] == "in"} == set(names)
    assert all(experience._complexity(expr) <= 5 for expr in offered)
    assert sub["grammar_cursor"] == 4 * len(names)
    pair = (len(names) - 1) * len(names)
    sub["grammar_cursor"] = 4 * (pair * len(experience.OPS) + 1) + 2
    experience._seed_programs(state, sub, names, 256)
    assert ["op", "-", ["in", names[-1]], ["in", names[0]]] in offered
    sub["grammar_cursor"] = 4 * pair + 3
    experience._seed_programs(state, sub, names, 256)
    assert ["if", ["lt", ["in", names[-1]], ["in", names[0]]],
            ["in", names[-1]], ["in", names[0]]] in offered


def test_seen_targets_survive_buffer_trimming_without_truncation():
    state = experience.new_state(buffer_size=1, refresh=1)
    for target in range(40):
        experience.observe(state, "byte", target, {"x": target}, policy=NO_BIRTH)
    sub = _sub(state)
    assert len(sub["buffer"]) == 1
    assert set(sub["targets"]) == {str(target) for target in range(40)}
    assert set(range(40)) <= set(experience._program_constants(sub, 256))


def _rich_model():
    state = experience.new_state()
    for value in range(3):
        experience.observe(state, "a", value, {"x": value, "y": value}, policy=NO_BIRTH)
    experience.observe(state, "a", 1, {"z": 1}, policy=NO_BIRTH)
    experience.observe(state, "b", 1, {"x": 1}, policy=NO_BIRTH)
    sub = _sub(state, "a", {"x": 0, "y": 0})
    sub["programs"] = [_program(i) for i in range(3)]
    experience._weights_normalize(sub)
    return state


def _accounted_mass(state):
    return (float(state.get("unknown", {}).get("weight", 0))
            + math.fsum(float(item.get("unknown", {}).get("weight", 0))
                        + math.fsum(experience._sub_mass(sub) for sub in item["submodels"].values())
                        for item in state["modes"].values()))


BOUND_KINDS = [("max_modes", "modes"), ("max_submodels", "submodels"),
               ("max_views", "views"), ("max_programs", "programs"),
               ("buffer_size", "buffer"), ("max_keys", "view_keys")]


@pytest.mark.parametrize("bound,kind", BOUND_KINDS)
@pytest.mark.parametrize("failure", ["deny", "invalid"])
def test_all_compact_deletions_respect_deny_and_failed_rules(bound, kind, failure):
    state = _rich_model()
    before = copy.deepcopy(state)
    calls = []

    def decide(entries):
        calls.append(entries)
        return [False] * len(entries) if failure == "deny" else None

    summary = experience.compact_state(state, bounds={bound: 1}, policy={"_memory": decide})
    assert calls and not summary["met"]
    assert summary[kind] == 0
    assert state == before


@pytest.mark.parametrize("bound,kind", BOUND_KINDS)
def test_approved_compaction_accounts_for_unknown_and_loss(bound, kind):
    state = _rich_model()
    before_mass = _accounted_mass(state)
    summary = experience.compact_state(state, bounds={bound: 1},
                                       policy={"_memory": lambda entries: [True] * len(entries)})
    assert summary["met"] and summary[kind] > 0
    assert _accounted_mass(state) == pytest.approx(before_mass)
    assert state["forgetting"] == state["lossy_forgetting"] == summary[kind]
    if kind not in ("buffer",):
        assert summary["forgotten_mass"] > 0
    assert experience.compact_state(state, bounds={bound: 1})[kind] == 0


def test_compact_later_batch_failure_discards_earlier_approvals():
    state = _model(20)
    before = copy.deepcopy(state)
    batches = []

    def decide(entries):
        batches.append(len(entries))
        return [True] * len(entries) if len(batches) == 1 else None

    summary = experience.compact_state(state, bounds={"max_programs": 1}, policy={"_memory": decide})
    assert batches == [16, 4]
    assert not summary["met"] and summary["programs"] == 0
    assert state == before


def test_compact_reviews_later_candidates_after_vetoes():
    state = _model(20)
    last = _sub(state)["programs"][-1]
    batches = []

    def decide(entries):
        batches.append(len(entries))
        return [False] * len(entries) if len(batches) == 1 else [False, False, False, True]

    summary = experience.compact_state(state, bounds={"max_programs": 19}, policy={"_memory": decide})
    assert batches == [16, 4] and summary["met"]
    assert all(program is not last for program in _sub(state)["programs"])


def test_compact_unbounded_does_not_merge_or_normalize(monkeypatch):
    state = _rich_model()
    before = copy.deepcopy(state)

    def forbidden(*args, **kwargs):
        raise AssertionError("unbounded compact must be a no-op")

    monkeypatch.setattr(experience, "merge_equivalent", forbidden)
    monkeypatch.setattr(experience, "_weights_normalize", forbidden)
    assert experience.compact_state(state)["met"]
    assert state == before


def test_forget_program_moves_mass_once_without_renormalization():
    state = _model()
    sub = _sub(state)
    program = sub["programs"][1]
    unknown = sub["unknown"]["weight"]
    mass = program["weight"]
    before = experience._sub_mass(sub)
    assert experience._forget_program(state, sub, program) == mass
    assert sub["unknown"]["weight"] == pytest.approx(unknown + mass)
    assert experience._sub_mass(sub) == pytest.approx(before)
    assert experience._forget_program(state, sub, program) == 0
    assert state["forgetting"] == 1
    zero = _program(weight=0)
    sub["programs"].append(zero)
    experience._forget_program(state, sub, zero)
    assert state["lossy_forgetting"] == 2


@pytest.mark.parametrize("bound", ["max_keys", "buffer_size"])
def test_observation_denial_keeps_alphabet_counts_buffer_and_recent_bits(bound):
    state = experience.new_state(**{bound: 1})
    experience.observe(state, "action.channel", "1/3", {"x": 1}, policy=NO_BIRTH)
    before = copy.deepcopy(state)
    with pytest.raises(MemoryError):
        experience.observe(state, "action.channel", "2/3", {"x": 2},
                           policy={"seed": 0, "_memory": lambda entries: [False] * len(entries)})
    assert state == before


def test_bounded_program_birth_requires_approval_and_can_continue():
    state = _model(1)
    state.update(max_programs=1, refresh=1)
    before = copy.deepcopy(state)
    with pytest.raises(MemoryError):
        experience.observe(state, "byte", 1, {"x": 1},
                           policy={"_memory": lambda entries: [False] * len(entries)})
    assert state == before
    result = experience.observe(state, "byte", 1, {"x": 1},
                                policy={"_memory": lambda entries: [True] * len(entries)})
    assert result["status"] == "OBSERVED"
    assert len(_sub(state)["programs"]) == 1
    assert state["forgetting"] > 0
    assert experience._sub_mass(_sub(state)) == pytest.approx(1.0)


@pytest.mark.parametrize("stage", ["_program_pred", "_add_view", "_refresh_programs",
                                  "_prepare_buffer", "_record_bits"])
def test_preparation_memoryerror_propagates_without_compacting_half_state(monkeypatch, stage):
    state = _model()
    state["refresh"] = 1
    before = copy.deepcopy(state)
    original = getattr(experience, stage)

    def exhaust(*args, **kwargs):
        original(*args, **kwargs)
        raise MemoryError("injected preparation failure")

    def no_compact(*args, **kwargs):
        raise AssertionError("OOM is not authorization to compact")

    monkeypatch.setattr(experience, stage, exhaust)
    monkeypatch.setattr(experience, "compact_state", no_compact)
    with pytest.raises(MemoryError, match="injected"):
        experience.observe(state, "byte", 2, {"x": 2})
    assert state == before


def test_memory_rule_oom_is_not_downgraded_to_a_failed_approval():
    def exhaust(entries):
        raise MemoryError("memory rule exhausted")

    with pytest.raises(MemoryError, match="memory rule exhausted"):
        experience._plan_forgetting([(0, "identity")], 1, {"_memory": exhaust})


def test_observation_copies_only_touched_containers_and_rows():
    state = _model(1)
    experience.observe(state, "byte", 1, {"x": 1}, policy=NO_BIRTH)
    experience.observe(state, "byte", 1, {"other": 1}, policy=NO_BIRTH)
    experience.observe(state, "untouched", 1, {"x": 1}, policy=NO_BIRTH)
    old = _sub(state)
    other_sub = _sub(state, features={"other": 1})
    other_mode = state["modes"]["untouched"]
    old_row = copy.deepcopy(old["views"]["x"]["keys"]["1"])
    buffer = old["buffer"]
    length = len(buffer)
    experience.observe(state, "byte", 2, {"x": 1}, policy=NO_BIRTH)
    new = _sub(state)
    assert new is not old and new["views"] is not old["views"]
    assert new["views"]["x"]["keys"]["0"] is old["views"]["x"]["keys"]["0"]
    assert old["views"]["x"]["keys"]["1"] == old_row
    assert new["views"]["x"]["keys"]["1"] is not old["views"]["x"]["keys"]["1"]
    assert new["programs"][0]["code"] is old["programs"][0]["code"]
    assert new["programs"][0]["expr"] is old["programs"][0]["expr"]
    assert new["buffer"] is buffer and len(buffer) == length + 1
    assert _sub(state, features={"other": 1}) is other_sub
    assert state["modes"]["untouched"] is other_mode


def _install(state, code):
    state.update(program=code, program_fuel=128, program_capacity=64,
                 program_memory={"kept": "7"})


def test_custom_predict_discards_vm_stores_and_accepts_generic_refs():
    state = experience.new_state()
    _install(state, [["ref_load", 0, "memory", ["value"]], ["store", "read", 0],
                     ["emit", "p.0", 0], ["halt"]])
    before = copy.deepcopy(state)
    refs = {"memory": {"value": "3/2"}}
    assert experience.predict(state, "byte", {}, refs=refs)[0] == 1.0
    assert state == before
    result = experience.observe(state, "byte", 0, {}, refs=refs)
    assert result["status"] == "OBSERVED"
    assert state["program_memory"] == {"kept": "7", "read": "3/2"}
    assert not state["modes"]["byte"]["submodels"]


@pytest.mark.parametrize("code", [
    [["bogus"]],
    [["const", 0, -1], ["emit", "p.0", 0], ["halt"]],
    [["const", 0, 1], ["emit", "p.999", 0], ["halt"]],
    [["const", 0, 0], ["emit", "p.0", 0], ["halt"]],
    [["const", 0, "NaN"], ["emit", "p.0", 0], ["halt"]],
])
def test_custom_program_errors_are_not_hidden_by_the_default_learner(code):
    state = experience.new_state()
    _install(state, code)
    before = copy.deepcopy(state)
    with pytest.raises(experience.ExperienceProgramError):
        experience.predict(state, "byte", {"x": 1})
    assert state == before
    result = experience.observe(state, "byte", 1, {"x": 1})
    assert result["status"] == "EXPERIENCE_PROGRAM_FAILED"
    assert result["bits"] is None and state == before


@pytest.mark.parametrize("ending", ["halt", "bogus"])
def test_custom_observation_can_write_memory_without_probabilities_but_cannot_hide_failure(ending):
    state = experience.new_state()
    _install(state, [["input", 0, "phase"], ["jz", 0, 5], ["const", 1, 1],
                     ["store", "learned", 1], [ending],
                     ["const", 1, 1], ["emit", "p.0", 1], ["halt"]])
    before = copy.deepcopy(state)
    result = experience.observe(state, "byte", 0, {})
    if ending == "halt":
        assert result["status"] == "OBSERVED"
        assert state["program_memory"]["learned"] == "1"
    else:
        assert result["status"] == "EXPERIENCE_PROGRAM_FAILED"
        assert state == before


def test_zero_target_probability_keeps_honest_infinite_loss_serializable():
    state = experience.new_state()
    _install(state, [["const", 0, 1], ["emit", "p.0", 0], ["halt"]])
    result = experience.observe(state, "byte", 1, {})
    assert result["status"] == "OBSERVED" and result["bits"] == "inf"
    assert state["recent_bits"] == ["inf"]
    json.dumps(state, allow_nan=False)


def test_invalid_generated_program_contributes_unknown_not_missing_mass():
    state = _model(1)
    sub = _sub(state)
    sub["programs"][0]["code"] = [["bogus"]]
    distribution = experience.predict(state, "byte", {"x": 1})
    assert math.fsum(distribution) == pytest.approx(1.0)
    p = experience._p_unknown(sub, 256)[1]
    experience.observe(state, "byte", 1, {"x": 1}, policy=NO_BIRTH)
    assert _sub(state)["programs"][0]["prequential_log_score"] == pytest.approx(math.log(p))


def test_sorted_json_save_and_resume_preserves_scores_birth_cursor_and_future():
    state = experience.new_state(refresh=2)
    for value in (20, 3, 12, 1):
        experience.observe(state, "byte", value, {"x": value, "y": -value})
    resumed = json.loads(json.dumps(state, sort_keys=True, allow_nan=False))
    for value in (11, 4, 25, 0, 9):
        features = {"x": value, "y": -value}
        expected = experience.observe(state, "byte", value, features)
        actual = experience.observe(resumed, "byte", value, features)
        assert actual == expected
        assert resumed == state


def test_numeric_channels_share_one_mode_and_keep_fractional_feature_identity():
    state = experience.new_state()
    for channel, target in ((1, "1/3"), (2, "2/3")):
        experience.observe(state, "action.channel", target,
                           {"channel": channel, "value": "1/2"}, policy=NO_BIRTH)
    assert set(state["modes"]) == {"action.channel"}
    item = state["modes"]["action.channel"]
    assert len(item["submodels"]) == 1
    sub = _sub(state, "action.channel", {"channel": 0, "value": 0})
    assert set(sub["views"]["channel"]["keys"]) == {"1", "2"}
    assert set(sub["views"]["value"]["keys"]) == {"1/2"}
    assert item["alphabet_values"] == ["1/3", "2/3"]
