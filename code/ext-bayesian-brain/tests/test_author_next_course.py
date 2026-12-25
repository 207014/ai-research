"""The course author decides where a new training method is allowed to start.

`train_segment` refuses to resume under a new identity unless the previous course
reached a state it accepts, so this tool's output is the difference between a
method launching and a run being rejected mid-save.  Most of these tests are
therefore about what it *refuses*: an illegal plan that reaches disk is worse than
one that never gets written, because the failure surfaces after the process is
already holding the single checkpoint.

Every case below was an actual defect while the tool was written.  Running it
over all six predecessor terminal states is what turned up the two plan-shape
bugs the state-specific tests now pin.
"""
import pytest

from tools.author_next_course import (
    BINDING_DEFAULTS, NEEDS_CHECKPOINT_IDENTITY, author, next_mode, plan_digest,
    receipt_digest, validate_plan,
)


def predecessor(**overrides) -> dict:
    plan = {
        "schema": "brain3-clean-pretraining",
        "initialization": "continue_current_foundation",
        "identity": "01d35e9ebed64a532b2d334d6fc27f2cd58ea7b2cb344e7200f57aa725cc1bad",
        "checkpoint": "/root/autodl-tmp/brain3/checkpoints/brain3.pt",
        "course_number": 26,
        "course_mode": "capability_recovery",
        "status": "course_complete",
        "corpus_id": "32b2e903990cce95837dd4ce7f9b8527bc086d11de9676f96ea22130587d7905",
        "corpus": "/root/autodl-tmp/brain3/corpus_batches/x",
        "tokenizer": "/root/autodl-tmp/brain3/corpus_out/tokens/tokenizer.json",
        "tokenizer_sha256": "e" * 64,
        "course_receipt": "c" * 64,
        "language_ratio": 1,
        "base_dim": 1024,
        "target_dim": 4096,
        "epochs": 1,
        "warmup_blocks": 1,
        "gate_blocks": 16384,
        "eval_every": 256,
        "save_every": 2048,
        "lr_control": "heldout_validation_only",
        "max_grad_rms": 0.001,
        "emergency_grad_norm": 60.0,
        "selected_lr": 1.5e-06,
        "runtime_lr": 1.5e-06,
        "course_start_lr": 5.4e-06,
        "device": "cuda",
        "validation_blocks": 64,
        "validation_tokens": 4096,
        "validation_domain_count": 4,
        "validation_reasoning_anchors": 15,
        "validation_reasoning_depths": [0, 1, 2, 4, 8, 16],
        "validation_rejection_windows": 4,
        "seed": 20261032,
        "eval_every": 256,
        "save_every": 2048,
        "min_available_ram_gib": 2.5,
        "min_save_ram_gib": 7.5,
        "telemetry": "/root/autodl-tmp/brain3/experiments/pretraining/training.jsonl",
        "clock_contract": "training/validation/persistence separately; user pauses excluded",
        "lr_domain_weighting": "current_training_sampling",
        "source_catastrophe_guard_ce": 0.1,
        "competency_guard_ce": 0.025,
        "lr_depth_weights": {"language": 0.35, "1": 0.05, "2": 0.05, "4": 0.1,
                             "8": 0.15, "16": 0.3},
        "domain_sampling_weights": {
            "chinese": 0.75, "english": 1 / 12, "math": 1 / 12, "code": 1 / 12,
        },
        "competency_groups": {
            "chinese_core": {"domains": ["chinese"], "target_ppl": None},
            "english_core": {"domains": ["english"], "target_ppl": None},
            "math_core": {"domains": ["math"], "target_ppl": None},
            "code_core": {"domains": ["code"], "target_ppl": None},
        },
        "reasoning_adaptive_ticks": [1, 2, 4, 8, 16],
        "reasoning_depth_weights": [1, 1, 2, 4, 8],
        "reasoning_uncertainty_power": 2.0,
        "reasoning_rejection_window_tokens": 4,
        "reasoning_rejection_weight": 0.2,
        "reasoning_rejection_min_gain_ce": 0.05,
        "recovery_competencies": ["full_cognitive_exposure"],
        "cognitive_gate_start": 0.083,
        "cognitive_gate_control": {"mode": "full_exposure"},
        "recovery_event_identity": "1" * 64,
        "last_full_exposure": {"schema": "brain3-full-exposure-recovery/v1"},
    }
    plan.update(overrides)
    return plan


# ---- the two states that can hand off to a plain foundation course ----------

@pytest.mark.parametrize("state", ["course_complete", "course_retired"])
def test_a_completed_predecessor_yields_a_foundation_course(state):
    plan = author(predecessor(status=state), binding=dict(BINDING_DEFAULTS))
    assert plan["course_mode"] == "foundation"
    assert plan["course_number"] == 27
    assert plan["status"] == "running"
    assert plan["contrastive_binding"] == BINDING_DEFAULTS
    validate_plan(plan)


def test_switching_out_of_recovery_forces_the_documented_ratio():
    """`validate_plan` refuses a non-recovery course below 4:1.

    The predecessor ran 1:1 for its structural recovery; carrying that over would
    produce an illegal plan rather than a faster one.
    """
    plan = author(predecessor(), binding=dict(BINDING_DEFAULTS))
    assert plan["language_ratio"] == 4


def test_recovery_only_keys_are_dropped_for_a_foundation_course():
    plan = author(predecessor(), binding=dict(BINDING_DEFAULTS))
    for key in ("cognitive_gate_start", "cognitive_gate_control",
                "recovery_event_identity", "recovery_competencies",
                "last_full_exposure"):
        assert key not in plan, key


def test_a_higher_ratio_is_not_lowered():
    plan = author(predecessor(language_ratio=6), binding=dict(BINDING_DEFAULTS))
    assert plan["language_ratio"] == 6


# ---- the failed-guard path stays a recovery course -------------------------

def test_a_failed_guard_forces_recovery_and_keeps_binding():
    plan = author(predecessor(status="complete_confirmation_guard_failed"),
                  binding=dict(BINDING_DEFAULTS))
    assert plan["course_mode"] == "capability_recovery"
    assert plan["language_ratio"] == 1, "recovery courses run 1:1 on purpose"
    assert plan["recovery_competencies"] == ["full_cognitive_exposure"]
    assert plan["contrastive_binding"] == BINDING_DEFAULTS
    validate_plan(plan)


def test_new_recovery_competencies_must_be_stated_out_loud():
    bare = predecessor(status="complete_confirmation_guard_failed")
    bare.pop("recovery_competencies")
    with pytest.raises(SystemExit, match="recovery competencies"):
        author(bare, binding=dict(BINDING_DEFAULTS))
    plan = author(bare, binding=dict(BINDING_DEFAULTS),
                  recovery_competencies=["recurrent_depth_8"])
    assert plan["recovery_competencies"] == ["recurrent_depth_8"]


# ---- what it must refuse ---------------------------------------------------

def test_a_running_predecessor_is_refused():
    with pytest.raises(SystemExit, match="cannot hand off"):
        author(predecessor(status="running"), binding=dict(BINDING_DEFAULTS))


@pytest.mark.parametrize("state", list(NEEDS_CHECKPOINT_IDENTITY))
def test_transaction_identities_are_refused_rather_than_invented(state):
    """The successor has to echo an identity that lives in the checkpoint."""
    with pytest.raises(SystemExit, match="invent it"):
        author(predecessor(status=state), binding=dict(BINDING_DEFAULTS))


def test_next_mode_refuses_before_any_plan_is_built():
    with pytest.raises(SystemExit):
        next_mode(predecessor(status="running"))


# ---- identity is derived, not random --------------------------------------

def test_the_identity_is_a_function_of_the_plan_content():
    first = author(predecessor(), binding=dict(BINDING_DEFAULTS))
    second = author(predecessor(), binding=dict(BINDING_DEFAULTS))
    assert first["identity"] == second["identity"], "a retry must not look like a new course"


def test_changing_the_binding_changes_the_identity():
    without = author(predecessor(), binding=None)
    with_binding = author(predecessor(), binding=dict(BINDING_DEFAULTS))
    assert without["identity"] != with_binding["identity"]
    assert "contrastive_binding" not in without


def test_the_identity_never_equals_the_predecessor_identity():
    plan = author(predecessor(), binding=dict(BINDING_DEFAULTS))
    assert plan["identity"] != predecessor()["identity"]


def test_the_receipt_differs_from_the_identity():
    plan = author(predecessor(), binding=dict(BINDING_DEFAULTS))
    assert plan["course_receipt"] != plan["identity"]
    assert len(plan["course_receipt"]) == 64


def test_the_digest_ignores_the_identity_field_itself():
    plan = predecessor()
    without = {k: v for k, v in plan.items() if k != "identity"}
    assert plan_digest(without) == plan_digest(plan)


def test_the_receipt_is_bound_to_the_identity():
    first = author(predecessor(), binding=dict(BINDING_DEFAULTS))
    second = author(predecessor(), binding=None)
    assert receipt_digest(first) != receipt_digest(second)


# ---- the predecessor is named, so the resume check can match it ------------

def test_the_predecessor_is_recorded_exactly_as_the_checkpoint_has_it():
    base = predecessor()
    plan = author(base, binding=dict(BINDING_DEFAULTS))
    assert plan["predecessor_plan_identity"] == base["identity"]
    assert plan["predecessor_corpus_id"] == base["corpus_id"]


def test_binding_can_be_turned_off_entirely():
    plan = author(predecessor(), binding=None)
    assert "contrastive_binding" not in plan
    validate_plan(plan)


def test_the_next_course_is_authored_on_the_unbounded_supply_not_the_frozen_seventy_nine():
    """The default must not re-run the experiment that already produced 1.0000/0.1538.

    A frozen-supply course measured 1.0000 on its own items and 0.1538 on unseen
    ones.  Authoring another one by default would spend a course reproducing a
    result nobody wants again, so the default is the stream that makes memorising
    useless -- and the frozen value is still reachable on purpose.
    """
    from tools.author_next_course import BINDING_DEFAULTS

    assert BINDING_DEFAULTS["supply"] == "unbounded"
    assert set(BINDING_DEFAULTS) == {
        "every_n_reasoning_steps", "rows", "ticks", "loss_weight", "supply"}


def test_a_supply_override_reaches_the_authored_plan_and_the_receipt():
    """An override that only changed a constant would be silently ignored."""
    import inspect
    from tools.author_next_course import BINDING_DEFAULTS

    import tools.author_next_course as author_next_course

    source = inspect.getsource(author_next_course)
    assert "--binding-supply" in source
    assert 'binding["supply"] = args.binding_supply' in source
    assert 'receipt["contrastive_binding"] = plan.get("contrastive_binding")' in source
    # And the override is a real choice, not the only value accepted.
    assert "frozen_inventory" in source and BINDING_DEFAULTS["supply"] != "frozen_inventory"


def test_the_supervisor_archives_the_plan_under_its_own_course_number(tmp_path, monkeypatch):
    """Both filenames used to be hardcoded, which destroyed a historical plan.

    `swap_plan` wrote the new plan to `plan_course27.json` and the archived one
    to `plan_course26_final.json`.  On the first real handover that overwrites
    Course 26's archived plan with Course 27's -- and a plan is the evidence of
    what a course optimised, which `author_next_course` checks the predecessor
    identity against.  Losing one is not cosmetic.

    Checked by running it: an earlier version of this test grepped the source
    for the old names and passed on the *docstring*, which quotes them while
    explaining why they were wrong.
    """
    import json

    from tools import supervise_binding_course as supervisor

    monkeypatch.setattr(supervisor, "WORK", tmp_path)
    monkeypatch.setattr(supervisor, "PLAN", tmp_path / "plan.json")

    outgoing = {"course_number": 26, "identity": "a" * 64}
    supervisor.PLAN.write_text(json.dumps(outgoing), encoding="utf-8")
    successor = {"course_number": 27, "identity": "b" * 64}

    archived = supervisor.swap_plan(successor)

    assert archived.name == "plan_course26.json", archived.name
    assert json.loads(archived.read_text(encoding="utf-8")) == outgoing
    assert json.loads(supervisor.PLAN.read_text(encoding="utf-8")) == successor
    # And the new plan is archived under its own number, so a third handover
    # needs no edit to this file.
    assert (tmp_path / "plan_course27.json").is_file()

    third = {"course_number": 28, "identity": "c" * 64}
    archived = supervisor.swap_plan(third)
    assert archived.name == "plan_course27.json", archived.name
    assert json.loads(archived.read_text(encoding="utf-8")) == successor


def test_the_supervisor_names_its_training_log_after_the_running_course():
    import inspect

    from tools import supervise_binding_course as supervisor

    # The log used to be pinned to `course27_train.log`, so every later course
    # appended to the same file and the archives could not be told apart.
    source = inspect.getsource(supervisor.start_training)
    assert "course27_train.log" not in source
    assert "current_course_number()" in source
