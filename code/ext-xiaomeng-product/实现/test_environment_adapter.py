"""Tests for the environment-neutral adapter protocol and validator."""

import pytest

from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Observation,
    Outcome,
    VerificationStatus,
)
from environment_adapter import (
    AdapterState,
    EnvironmentAdapter,
    validate_adapter,
)


class MemoryAdapter:
    """A test-only, local in-memory implementation of EnvironmentAdapter."""

    def __init__(
        self,
        environment_id="memory-environment",
        environment_version="v1",
        action_space=(0, 1, 2),
    ):
        self.environment_id = environment_id
        self.environment_version = environment_version
        self.action_space = action_space
        self._counter = 0.0
        self._interrupted = False

    def reset(self):
        self._counter = 0.0
        self._interrupted = False
        return self.observe()

    def observe(self):
        return Observation(
            observation_id=f"observation-{self._counter}",
            environment_id=self.environment_id,
            environment_version=self.environment_version,
            values=(self._counter,),
            metadata={"counter": self._counter},
            evidence_status=EvidenceStatus.OBSERVED,
        )

    def execute(self, action):
        if self._interrupted:
            return Outcome(
                outcome_id="interrupted",
                environment_id=self.environment_id,
                action_id=action.action_id,
                observation_after=None,
                verification_status=VerificationStatus.FAILED,
                evidence_status=EvidenceStatus.INCONCLUSIVE,
                terminal=False,
                reason="interrupted",
                evidence_refs=(),
            )
        if action.action_code not in self.action_space:
            return Outcome(
                outcome_id="invalid-action",
                environment_id=self.environment_id,
                action_id=action.action_id,
                observation_after=None,
                verification_status=VerificationStatus.FAILED,
                evidence_status=EvidenceStatus.OBSERVED,
                terminal=False,
                reason="action code unavailable",
                evidence_refs=(),
            )
        self._counter += action.action_code
        return Outcome(
            outcome_id=f"outcome-{self._counter}",
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=self.observe(),
            verification_status=VerificationStatus.VERIFIED,
            evidence_status=EvidenceStatus.ACTION_VERIFIED,
            terminal=False,
            reason="executed",
            evidence_refs=(f"counter-{self._counter}",),
        )

    def verify(self, action, outcome):
        return outcome

    def interrupt(self):
        self._interrupted = True

    def resume(self):
        self._interrupted = False


def make_action(adapter, action_code=1):
    return Action(
        action_id="action-1",
        action_code=action_code,
        parameters={},
        environment_id=adapter.environment_id,
        reversible=True,
        permission_level="test",
        action_space_ref="memory-actions",
    )


@pytest.mark.parametrize("state", tuple(AdapterState))
def test_adapter_state_is_string_enum(state):
    assert isinstance(state, str)
    assert AdapterState.validate(state.value) is state


def test_adapter_state_rejects_invalid_value():
    with pytest.raises(ValueError, match="Unknown AdapterState"):
        AdapterState.validate("missing")


def test_adapter_state_rejects_non_string_value():
    with pytest.raises(TypeError, match="state must be"):
        AdapterState.validate(None)


def test_memory_adapter_conforms_to_runtime_protocol():
    assert isinstance(MemoryAdapter(), EnvironmentAdapter)


def test_validate_adapter_accepts_minimal_memory_adapter():
    validate_adapter(MemoryAdapter())


def test_minimal_memory_adapter_reset_and_observe():
    adapter = MemoryAdapter()
    reset_observation = adapter.reset()
    observed = adapter.observe()
    assert reset_observation.values == (0.0,)
    assert observed.values == (0.0,)
    assert observed.environment_id == "memory-environment"


def test_minimal_memory_adapter_executes_known_action():
    adapter = MemoryAdapter()
    outcome = adapter.execute(make_action(adapter, 2))
    assert outcome.verification_status is VerificationStatus.VERIFIED
    assert outcome.observation_after is not None
    assert outcome.observation_after.values == (2.0,)


def test_minimal_memory_adapter_rejects_unknown_action_without_claiming_verification():
    adapter = MemoryAdapter()
    outcome = adapter.execute(make_action(adapter, 99))
    assert outcome.verification_status is VerificationStatus.FAILED
    assert outcome.observation_after is None


def test_minimal_memory_adapter_interrupt_and_resume():
    adapter = MemoryAdapter()
    adapter.interrupt()
    interrupted = adapter.execute(make_action(adapter))
    adapter.resume()
    resumed = adapter.execute(make_action(adapter))
    assert interrupted.verification_status is VerificationStatus.FAILED
    assert resumed.verification_status is VerificationStatus.VERIFIED


def test_minimal_memory_adapter_verify_returns_an_outcome():
    adapter = MemoryAdapter()
    action = make_action(adapter)
    outcome = adapter.execute(action)
    assert adapter.verify(action, outcome) is outcome


@pytest.mark.parametrize(
    "attribute,value,error,message",
    (
        ("environment_id", "", ValueError, "environment_id must be a non-empty string"),
        ("environment_id", 1, ValueError, "environment_id must be a non-empty string"),
        ("environment_version", " ", ValueError, "environment_version must be a non-empty string"),
        ("environment_version", 1, ValueError, "environment_version must be a non-empty string"),
        ("action_space", (), ValueError, "action_space cannot be empty"),
        ("action_space", [0], TypeError, "action_space must be a tuple"),
        ("action_space", (0, -1), ValueError, "must be non-negative"),
        ("action_space", (0, "bad"), TypeError, "must be int"),
        ("action_space", (True,), TypeError, "must be int"),
    ),
)
def test_validate_adapter_rejects_invalid_required_values(attribute, value, error, message):
    adapter = MemoryAdapter()
    setattr(adapter, attribute, value)
    with pytest.raises(error, match=message):
        validate_adapter(adapter)


def test_validate_adapter_rejects_none():
    with pytest.raises(TypeError, match="adapter cannot be None"):
        validate_adapter(None)


def test_validate_adapter_rejects_missing_attribute():
    class MissingIdentity:
        environment_version = "v1"
        action_space = (0,)

        def reset(self): pass
        def observe(self): pass
        def execute(self, action): pass
        def verify(self, action, outcome): pass
        def interrupt(self): pass
        def resume(self): pass

    with pytest.raises(TypeError, match="missing required attribute: environment_id"):
        validate_adapter(MissingIdentity())


@pytest.mark.parametrize("method_name", ("reset", "observe", "execute", "verify", "interrupt", "resume"))
def test_validate_adapter_rejects_missing_method(method_name):
    adapter = MemoryAdapter()
    setattr(adapter, method_name, None)
    with pytest.raises(TypeError, match=rf"Adapter\.{method_name} must be callable"):
        validate_adapter(adapter)


def test_validate_adapter_does_not_call_operational_methods():
    calls = []

    class RecordingAdapter:
        environment_id = "recording"
        environment_version = "v1"
        action_space = (0,)

        def reset(self): calls.append("reset")
        def observe(self): calls.append("observe")
        def execute(self, action): calls.append("execute")
        def verify(self, action, outcome): calls.append("verify")
        def interrupt(self): calls.append("interrupt")
        def resume(self): calls.append("resume")

    validate_adapter(RecordingAdapter())
    assert calls == []
