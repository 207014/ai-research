"""General experience learner: cross-format prediction, persistence, shared likelihood."""

import copy
import itertools
import math

from mind_seed import (ChoiceOrgan, CoreConfig, EventOrgan, GoalSpec, SeedCore,
                      SeedRuntime)
from mind_seed import experience
from mind_seed.future import PriorSpec
from mind_seed.machine import ProofError
from mind_seed.schema import sha256_json
from scripts.teach import information_model


def frozen_bits(state, data, width):
    frozen = copy.deepcopy(state)
    bits = []
    for symbol in data:
        features = experience.data_features(frozen, {"width": width, "source_code": 0})
        probability = experience.predict(frozen, "data", features)[symbol]
        bits.append(-math.log2(probability) if probability > 0 else 60.0)
        frozen["stream"].append({"symbol": symbol, "width": width})
        if len(frozen["stream"]) > frozen["max_stream"]:
            frozen["stream"] = frozen["stream"][-frozen["max_stream"]:]
        frozen["pos"] += 1
    return sum(bits) / max(1, len(bits))


def order0_bits(train, test):
    counts = {}
    for symbol in train:
        counts[symbol] = counts.get(symbol, 0) + 1
    total = len(train)
    return sum(-math.log2((counts.get(symbol, 0) + 1) / (total + 256))
               for symbol in test) / max(1, len(test))


def train_eval(data, width, *, split=0.75):
    state = experience.new_state(max_order=4, max_programs=32, max_views=40)
    cut = int(len(data) * split)
    train, test = data[:cut], data[cut:]
    losses = experience.observe_data(state, train,
                                     shape=[1, width] if width else [len(train)],
                                     source="stream")
    return (sum(item["bits"] for item in losses) / max(1, len(losses)),
            frozen_bits(state, test, width), order0_bits(train, test), state)


def test_general_experience_learns_rule_text_image_and_audio():
    rule = []
    a, b = 1, 2
    for _ in range(1200):
        c = (a + b) % 256
        rule.append(c)
        a, b = b, c
    train_rule, held_rule, zero_rule, _ = train_eval(rule, 0)
    assert held_rule < 3.0 and held_rule < zero_rule

    text = (b"the quick brown fox jumps over the lazy dog. "
            b"the lazy dog sleeps under the old brown tree. "
            b"a quick fox sees the old dog and jumps. "
            b"the dog sleeps and the fox jumps over the tree. ") * 10
    train_text, held_text, zero_text, _ = train_eval(list(text), 0)
    assert held_text < zero_text

    width, rows = 16, 96
    image = [(x * 7 + y * 3) % 256 for y in range(rows) for x in range(width)]
    train_image, held_image, zero_image, _ = train_eval(image, width)
    assert held_image < 6.0 and held_image < zero_image

    audio = [int(127 + 100 * math.sin(i * 0.17)) for i in range(2400)]
    train_audio, held_audio, zero_audio, _ = train_eval(audio, 0)
    assert held_audio < 4.0 and held_audio < zero_audio

    # Real measured values: rule, text, image and audio all beat order-0 with
    # the same learner and no format-specific branch.
    assert train_audio < zero_audio


def test_runtime_experience_persists_and_continues(tmp_path):
    core = SeedCore(CoreConfig(initial_nodes=4, initial_edges=8, exploration=0.0))
    organ = EventOrgan(channels=1)
    runtime = SeedRuntime.local(core, organ, checkpoint_dir=tmp_path,
                                checkpoint_every=1, budget=10000)
    for chunk in (b"hello world ", b"hello again ", b"world hello "):
        runtime.receive(payload={"bytes": list(chunk), "shape": [len(chunk)]},
                        lesson_id="stream", authority="owner")
    model = runtime.core.memory["experience_model"]
    assert model["modes"]["data"]["size"] == 256
    assert model["updates"] > 0 and model["pos"] == 36
    runtime.save_checkpoint()
    restored = SeedRuntime.local(SeedCore(), EventOrgan(channels=1),
                                 checkpoint_dir=tmp_path, checkpoint_every=1,
                                 budget=10000)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    assert restored.core.memory["experience_model"] == model
    restored.receive(payload={"bytes": list(b"abc"), "shape": [3]},
                     lesson_id="stream", authority="owner")
    assert restored.core.memory["experience_model"]["pos"] == 39


def train_evaluation_runtime():
    core = SeedCore(CoreConfig(initial_nodes=4, initial_edges=8, exploration=0.0))
    organ = ChoiceOrgan()
    runtime = SeedRuntime.local(core, organ, budget=60000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")

    def act(action, stimulus, m):
        lesson = f"info.{runtime.core.step_index}"
        runtime.receive(payload=stimulus, lesson_id=lesson, authority="owner")
        runtime._pending_forced = {"choice": action}
        record = runtime.tick()
        score = m * stimulus * action
        runtime.feedback(evaluation_id=f"evaluation.{record['step']}", lesson_id=lesson,
                         value=float(score), authority="owner", search=False)
        return score

    actions = (-1.0, 0.0, 1.0)
    for m, stimulus, action in itertools.product((-1, 1), (-1, 1), actions):
        runtime.begin_experience_episode()
        act(action, stimulus, m)
    for m, stimulus, action, later, following in itertools.product(
            (-1, 1), (-1, 1), (-1.0, 1.0), (-1, 1), actions):
        runtime.begin_experience_episode()
        act(action, stimulus, m)
        act(following, later, m)
    return runtime


def test_experience_compaction_is_loss_accounted_and_deterministic():
    from mind_seed.schema import canonical_bytes
    # Distinct old contexts may be forgotten to admit new experience. The
    # compressed state must fit, record that loss, and replay deterministically.
    data = list(bytes(range(256)) * 4)
    first = experience.new_state()
    experience.observe_data(first, data, shape=[len(data)], source="compact")
    budget = len(canonical_bytes(first)) // 2
    left, right = copy.deepcopy(first), copy.deepcopy(first)
    a = experience.compact_state(left, budget_bytes=budget)
    b = experience.compact_state(right, budget_bytes=budget)
    assert a == b
    assert canonical_bytes(left) == canonical_bytes(right)
    assert a["met"] and len(canonical_bytes(left)) <= budget

    removed = []
    for mode, item in first["modes"].items():
        for signature, sub in item["submodels"].items():
            after = left["modes"][mode]["submodels"][signature]
            for name, view in sub["views"].items():
                kept = set(after["views"][name]["keys"]) if name in after["views"] else set()
                aliased = set((after["views"][name].get("aliases", {})
                               if name in after["views"] else {}))
                aggregate = experience._view_aggregate(view)
                for key in set(view["keys"]) - kept - aliased:
                    removed.append(experience.context_deviation(view["keys"][key], aggregate))
    assert removed
    assert left["lossy_forgetting"] >= len(removed)


def test_experience_compaction_can_drop_informative_context_when_space_requires():
    state = experience.new_state()
    _, sub = experience._submodel(state, "data", {"prev.0": 0})
    sub["views"]["v"] = {"features": ["prev.0"], "weight": 1.0, "total": 20,
                         "keys": {"x": {"1": 5}, "y": {"2": 5},
                                  "z": {"1": 5, "2": 5}}}
    experience._weights_normalize(sub)
    result = experience.compact_state(state, budget_bytes=100)
    assert not sub["views"]["v"]["keys"]
    assert result["view_keys"] == 3
    assert state["lossy_forgetting"] == 3
    # The remaining alphabet/counter/encoding residue still cannot fit 100 B.
    assert result["met"] is False


def test_experience_bounded_observe_rolls_back_when_budget_unmet():
    data = list(bytes(range(256)) * 2)
    state = experience.new_state()
    experience.observe_data(state, data, shape=[len(data)], source="rollback")
    before = copy.deepcopy(state)
    features = experience.data_features(state, {"width": 0, "source_code": 0})
    # An absurdly small budget cannot be met: alphabet, counts and code
    # residue alone exceed it. The observation must roll back exactly.
    result = experience.observe_bounded(state, "data", 0, features,
                                        budget_bytes=64)
    assert result["status"] == "MEMORY_BUDGET_EXCEEDED"
    assert result["evicted"]["met"] is False
    assert state == before


def test_experience_observe_rolls_back_on_memory_error():
    """A failed ordinary observe leaves no partial learner mutation.

    Verifies full state equality after MemoryError rollback.
    """
    state = experience.new_state(max_keys=2, buffer_size=8)
    for rep in range(20):
        experience._observe(state, "byte", 0, {"x": rep % 3}, None)
    before = copy.deepcopy(state)

    def veto_all(candidates):
        return [False] * len(candidates)

    try:
        experience.observe(state, "byte", 0, {"x": 99},
                           policy={"_memory": veto_all})
    except MemoryError:
        pass
    else:
        raise AssertionError("observe should fail when Core veto leaves max_keys unmet")

    assert state == before


def test_experience_observe_rolls_back_after_mode_creation():
    """observe() with ValueError after _ensure_mode() creates new mode rolls back fully.

    New state → observe("data", None, ...) → _ensure_mode() creates "data" mode →
    number(None) raises ValueError → entire state including new mode rolls back.
    """
    state = experience.new_state(max_keys=2048, buffer_size=8)
    before = copy.deepcopy(state)

    # target=None triggers ValueError after _ensure_mode() creates "data" mode
    try:
        experience.observe(state, "data", None, {"width": 0, "source_code": 0})
    except ValueError:
        pass
    else:
        raise AssertionError("observe should raise ValueError on target=None")

    # Complete state must roll back, including the newly created mode
    assert state == before, "state must roll back fully, including new mode"
    assert "data" not in state["modes"], "newly created mode must be rolled back"


def test_experience_observe_rolls_back_after_alphabet_extension():
    """observe() with TypeError after alphabet extension in evaluation mode rolls back.

    New evaluation mode → observe(0.5, None) → creates mode, adds 0.5 to alphabet →
    sorted(None) raises TypeError → mode, alphabet, all changes roll back.
    """
    state = experience.new_state(max_keys=2048, buffer_size=8)
    before = copy.deepcopy(state)

    # features=None triggers TypeError after _ensure_mode() and alphabet extension
    try:
        experience.observe(state, "evaluation", 0.5, None)
    except TypeError:
        pass
    else:
        raise AssertionError("observe should raise TypeError on features=None")

    # Complete state including mode and alphabet must roll back
    assert state == before, "state must roll back fully after TypeError"
    assert "evaluation" not in state["modes"], "newly created evaluation mode must be rolled back"


def test_experience_observe_bounded_rolls_back_after_state_change():
    """observe_bounded() with TypeError after state modification returns failure and rolls back.

    Same as observe() TypeError path but using observe_bounded() API.
    """
    state = experience.new_state(max_keys=2048, buffer_size=8)
    before = copy.deepcopy(state)
    features = experience.data_features(state, {"width": 0, "source_code": 0})

    # Sufficient budget, but features=None triggers TypeError after mode creation
    result = experience.observe_bounded(state, "evaluation", 0.5, None, budget_bytes=100000)

    assert result["status"] == "MEMORY_BUDGET_EXCEEDED", (
        "observe_bounded should return failure status on TypeError"
    )
    assert state == before, "state must roll back fully after observe_bounded TypeError"
    assert "evaluation" not in state["modes"], "newly created mode must be rolled back"


def test_experience_observe_new_mode_succeeds():
    """Positive case: observe() successfully creates new mode and completes observation.

    Ensures mode creation is not incorrectly blocked by rollback mechanism.
    """
    state = experience.new_state(max_keys=2048, buffer_size=8)
    pos_before = state["pos"]

    # Valid observation on previously unseen mode
    experience.observe(state, "data", 42, {"width": 0, "source_code": 0})

    assert "data" in state["modes"], "new mode should be created"
    assert state["modes"]["data"]["kind"] == "bytes"
    # observe() does not advance pos — that is observe_data()'s job
    assert state["pos"] == pos_before, "observe alone does not advance pos"


def test_experience_read_contract_survives_non_belief_rewrites():
    core = SeedCore(CoreConfig(initial_nodes=4, initial_edges=8, exploration=0.0))
    core.experience_observe_data(bytes(range(200)), source="probe")
    model = core.memory["experience_model"]
    features = experience.data_features(model, {"width": 0, "source_code": 0})
    before = experience.predict(model, "data", features)
    channel = sorted(core.prediction_bias)[0]

    rewrites = [
        [{"op": "add_node"}],
        [{"op": "delete_node", "node": 3}],
        [{"op": "parameter", "field": "prediction_bias", "key": channel, "value": 0.5}],
        [{"op": "rule", "name": "selection", "code": [["halt"]]}],
        [{"op": "experience", "field": "max_keys", "value": 64}],
    ]
    for operations in rewrites:
        candidate = core.rewrite_candidate(core.propose_rewrite(operations))
        after = experience.predict(candidate.memory["experience_model"], "data", features)
        assert after == before, operations

    # The belief is not free-form memory: it cannot be swapped or deleted
    # behind the experience operation, which is the only path that validates
    # and accounts for forgetting.
    for operation in ({"op": "memory", "key": "experience_model", "value": {}},
                      {"op": "memory", "key": "experience_model", "delete": True}):
        try:
            core.rewrite_candidate(core.propose_rewrite([operation]))
        except ValueError:
            pass
        else:
            raise AssertionError("the belief model must not be replaceable via the memory op")


def test_prior_members_are_world_models_not_the_learners_prediction():
    runtime = train_evaluation_runtime()
    snapshot = experience.future_snapshot(runtime.core.memory["experience_model"],
                                          "evaluation")
    base = information_model(runtime, 0)
    model = {**base, "experience": snapshot, "experience_mode": "evaluation"}
    # Substituting the learner's predictive distribution for a prior member
    # erases what distinguishes the members, so it is rejected outright.
    try:
        PriorSpec(sha256_json(runtime.spec.state_dict()), model,
                  models=[model], weights=["1"])
    except ProofError:
        return
    raise AssertionError("a prior member must be a world model, not the learner's prediction")
