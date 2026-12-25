"""Small synthetic text-judge fixtures; never read a subject or an exam file."""

import copy

import pytest

from scripts import world_measurements as live
from seed.core import CoreConfig, SeedCore
from seed.persist import load_state, save_state
from seed.world import C16WorldOrgan, ClosedWorldOrgan, WorldTrial


def _core(organ, step):
    spec = organ.describe()
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0),
                    prediction_channels=spec.observation_channels,
                    action_channels=spec.action_limits)
    core.step_index = step
    return core


def test_mixed_item_preserves_state_and_only_supplies_neutral_world_wires(monkeypatch):
    mixed = C16WorldOrgan()
    core = _core(mixed, 130005)
    core.nodes[0].program = [["input", 0, "previous"], ["emit", "state", 0], ["halt"]]
    core.nodes[0].state = 0.625
    core.memory["learned"] = {"x": 2}
    core.growth_state["attempts"] = 3
    state = core.state_dict()
    before = copy.deepcopy(state)
    neutral = {ch: spec["neutral"] for ch, spec in mixed.input_semantics().items()
               if ch.startswith("world.")}
    tick = SeedCore.tick
    learn = SeedCore.learn
    inputs, targets = [], []

    def traced_tick(self, obs, **kwargs):
        assert self.nodes[0].state == 0.625
        assert self.memory == before["memory"] and self.growth_state == before["growth_state"]
        assert kwargs["forced_actions"] == live.NEUTRAL_ACT | {"world.act": 0.0}
        assert not kwargs["adapt"] and not kwargs["traces"]
        inputs.append(obs)
        result = tick(self, obs, **kwargs)
        assert self.nodes[0].machine_inputs["sample.world.act"] == 0.0
        return result

    def traced_learn(self, obs, **kwargs):
        assert kwargs["update"] is False
        targets.append(obs)
        return learn(self, obs, **kwargs)

    monkeypatch.setattr(SeedCore, "tick", traced_tick)
    monkeypatch.setattr(SeedCore, "learn", traced_learn)
    row = live.item_exact(state, b"abcd", prefix_len=2)
    assert len(neutral) == 17 and len(state["action_channels"]) == 10
    assert inputs == [live.byte_obs(byte) | neutral for byte in b"abc"]
    assert targets == [live.byte_obs(byte) | neutral for byte in b"bcd"]
    assert row["expected_hex"] == b"cd".hex() and row["measured"] == 2
    assert state == before


@pytest.fixture
def tiny_exam(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "ROOT", tmp_path)
    train, historical_test = tmp_path / "train.txt", tmp_path / "test_lang.txt"
    training = b"the ancient harbor hummed softly\n"
    train.write_bytes(training)
    historical_test.write_bytes(b"dandelions sprout amid rain\n")
    paper = tmp_path / "synthetic.txt"
    paper.write_bytes(b"quartz robots orbit distant exoplanets\n")
    sources = [{**live.file_identity(train), "role": "training"},
               {**live.file_identity(historical_test), "role": "evaluation"}]
    # Test-only API inputs, not a user attestation or a real paper.
    provenance = {"source": "synthetic test fixture", "sha256": live.file_identity(paper)["sha256"],
                  "untouched": True, "history_complete": True}
    world = C16WorldOrgan(trials=[WorldTrial("fixture", 1, -1, (9,))], phase_index=2)
    world.feed(training[-3:])
    historical = _core(ClosedWorldOrgan(), 91).state_dict()
    state = {"complete": True, "step": 130005,
             "organ": world.state_dict(), "core": _core(world, 130005).state_dict(),
             "progress": {"life": {"file": live.file_identity(train), "read_offset": len(training),
                                   "start": {"step": 91, "source": "test fixture"},
                                   "frozen": {"core": historical, "step": 91}}}}
    subject, output = tmp_path / "subject.json", tmp_path / "score.json"
    save_state(subject, state)
    return subject, paper, output, sources, provenance


def _accept(setup, **kwargs):
    subject, paper, output, sources, provenance = setup
    return live.acceptance_once(subject, paper, output_path=output, history_sources=sources,
                                provenance=provenance, expected_questions=1, **kwargs)


@pytest.mark.parametrize("with_matched", [False, True])
def test_mixed_and_legacy_frozen_share_the_exam(tiny_exam, with_matched):
    subject, paper, _, _, _ = tiny_exam
    before, paper_bytes = subject.read_bytes(), paper.read_bytes()
    kwargs = {}
    if with_matched:
        matched = load_state(subject)
        matched["core"]["prediction_bias"]["read.bit.0"] = 1.0
        path = subject.with_name("compare.json")
        save_state(path, matched)
        kwargs["matched_frozen_path"] = path
    result = _accept(tiny_exam, **kwargs)
    comparison, rows = result["comparison"], result["rows"]
    assert comparison["historical_frozen"] == {"role": "historical_frozen", "step": 91,
                                               "steps_before_subject": 129914}
    assert comparison["matched_frozen"]["status"] == ("supplied" if with_matched else "not_supplied")
    assert ("matched_frozen" in rows) == with_matched
    measured = [row for key, row in rows.items() if key != "ngram"] + list(rows["ngram"].values())
    for row in measured:
        assert row["questions"] == 1
        assert row["rows"][0]["expected_hex"] == paper_bytes.strip()[live.JUDGE_PREFIX:].hex()
    assert not result["general_capability_claim_allowed"]
    assert subject.read_bytes() == before and paper.read_bytes() == paper_bytes
    assert load_state(result["usage_record"])["status"] == "consumed_before_scoring"


@pytest.mark.parametrize("failure", ["missing_pool", "digest", "capability", "matched_step"])
def test_bad_preflight_does_not_open_paper_or_consume_it(tiny_exam, monkeypatch, failure):
    subject, paper, output, sources, _ = tiny_exam
    kwargs = {}
    if failure == "missing_pool":
        sources.pop()
    elif failure == "digest":
        sources[0]["sha256"] = "invalid digest"
    elif failure == "capability":
        state = load_state(subject)
        state["core"]["action_channels"].remove("world.act")
        save_state(subject, state)
    else:
        matched = load_state(subject)
        matched["core"]["step_index"] -= 1
        path = subject.with_name("compare.json")
        save_state(path, matched)
        kwargs["matched_frozen_path"] = path
    file_identity = live.file_identity

    def guard(path):
        assert path != paper, "preflight must happen before opening the paper"
        return file_identity(path)

    monkeypatch.setattr(live, "file_identity", guard)
    monkeypatch.setattr(live, "item_exact", lambda *args: pytest.fail("scored despite failed preflight"))
    with pytest.raises(ValueError, match="manifest omits|material digest mismatch|incompatible text judge|same step"):
        _accept(tiny_exam, **kwargs)
    assert not output.exists()
    assert not list((live.ROOT / "evidence/c16/used_language_papers").glob("*.json"))
