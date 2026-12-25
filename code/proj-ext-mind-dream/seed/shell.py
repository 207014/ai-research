"""One living seed, passive I/O and atomic persistence; no learning outside core.

A failed heartbeat is not a checkpoint. Without per-step copies or a journal we
cannot undo half a heartbeat: pause explicitly and reload the last complete save.
Teaching scripts own the opaque ``progress`` dict and save after updating it.
"""
from __future__ import annotations

import copy

from seed.core import CoreConfig, SeedCore
from seed.organ import CharacterOrgan
from seed.persist import load_state, save_state


class ShellPaused(RuntimeError):
    """Life stopped; the caller must not report a completed run."""


class LiveShell:
    def __init__(self, organ=None, *, save_path=None, save_every=64, config=None, seed=0):
        if type(save_every) is not int or save_every < 0:
            raise ValueError("save_every must be nonnegative; zero means caller-managed saves")
        self.organ = organ if organ is not None else CharacterOrgan()
        self.save_path = save_path
        self.save_every = save_every
        self.config = config if config is not None else CoreConfig(seed=seed)
        self.core = None
        self.step = 0
        self.progress = {}
        self.paused = False
        self.pause_reason = None
        self._snapshot_safe = True

    @property
    def memory(self):
        """Compatibility view, never a second experience model."""
        return self.core.ensure_experience()

    def load_or_birth(self) -> bool:
        state = load_state(self.save_path) if self.save_path else None
        if state is None:
            self._birth()
            return False
        self.load_state_dict(state)
        return True

    def load_state_dict(self, state):
        """Restore a life and retire stale short samples only if body wires change.

        Check before core deserialization (which may initialize its own model).
        Conflicting old/new beliefs need an explicit decision, never last-wins.
        """
        core_state = state["core"]
        if state.get("complete", True) is not True or core_state.get("pending", False):
            raise ValueError("refusing an incomplete heartbeat snapshot")
        if "memory" in state:
            legacy = state["memory"]
            if not isinstance(legacy, dict):
                raise ValueError("legacy experience memory must be a dict")
            current = core_state.get("memory", {}).get("experience_model")
            if current is not None and current != legacy:
                raise ValueError("conflicting core and legacy experience models; no overwrite")
            if current is None:
                core_state = copy.deepcopy(core_state)
                core_state.setdefault("memory", {})["experience_model"] = copy.deepcopy(legacy)
        progress = state.get("progress", {})
        step = state["step"]
        if not isinstance(progress, dict) or type(step) is not int or step < 0:
            raise ValueError("invalid shell progress or step")
        core = SeedCore.from_state_dict(core_state)
        self.organ.load_state_dict(state["organ"])
        # New unified channels (e.g. time wires) join an old life with birth
        # weights (gate zero); existing learned weights preserved (continuity).
        spec = self.organ.describe()
        self._bind_organ_channels(core, spec)
        self.core = core
        self.step = step
        self.progress = copy.deepcopy(progress)
        self.paused = False
        self.pause_reason = None
        self._snapshot_safe = True

    def _birth(self):
        spec = self.organ.describe()
        self.core = SeedCore(self.config,
                             prediction_channels=spec.observation_channels,
                             action_channels=tuple(spec.action_limits))
        self.core.bind_result_presence(spec.result_presence)
        self.core.action_returns = spec.action_returns
        self.core.ensure_experience()
        self.step = 0
        self.progress = {}
        self.paused = False
        self.pause_reason = None
        self._snapshot_safe = True

    def attach_organ(self, organ):
        """Replace a body at a complete heartbeat, retaining the same living core.

        The caller supplies the organ's actual continuing state. For example,
        attach_organ(world.detach()) removes C16 while retaining C14 text physics;
        attach_organ(world.inner) attaches its raw byte/time I/O instead.
        """
        if not self._snapshot_safe or (self.core is not None and self.core.pending):
            raise ShellPaused("cannot replace an organ during an incomplete heartbeat")
        spec = organ.describe()
        if self.core is not None:
            self._bind_organ_channels(self.core, spec)
            if organ is not self.organ:
                self.core.reset_choice_evidence()
        self.organ = organ

    @staticmethod
    def _bind_organ_channels(core, spec):
        """Drop only obsolete short evaluation samples at an actual wire change.

        Pending rewrites/undo/credit remain alive. Their consequence is computed
        afresh by core from compatible observations, never from an old-world
        sample which would turn a schema mismatch into a harmful-revert score.
        Life progress, frozen snapshots and the experience model are untouched.
        """
        observations, actions = set(spec.observation_channels), set(spec.action_limits)
        changed = (set(core.prediction_channels) != observations
                   or set(core.action_channels) != actions)
        core.bind_channels(spec.observation_channels, tuple(spec.action_limits))
        core.bind_result_presence(spec.result_presence)
        core.action_returns = spec.action_returns
        if not changed:
            return

        def compatible(exp):
            return all(set(sample["inputs"]) == observations
                       and set(sample.get("actions", exp.get("actions", {}))) == actions
                       and set(sample["targets"]) <= set(core.output_channels)
                       for sample in exp.get("sequence") or (exp,))

        for key in ("val_buffer", "exp_buffer"):
            if key in core.growth_state:
                core.growth_state[key] = [exp for exp in core.growth_state[key] if compatible(exp)]

    def state_dict(self):
        if not self._snapshot_safe or self.core is None or self.core.pending:
            raise ShellPaused("incomplete heartbeat cannot be saved; reload last complete save")
        return {"schema": 2, "complete": True, "core": self.core.state_dict(),
                "organ": self.organ.state_dict(), "step": self.step,
                "progress": self.progress}

    def pause(self, reason, *, incomplete=False):
        self.paused = True
        self.pause_reason = str(reason)
        if incomplete:
            self._snapshot_safe = False

    def save(self):
        """Return True only on persistence; all save failures are visible to callers."""
        if not self._snapshot_safe:
            raise ShellPaused("incomplete heartbeat cannot be saved; reload last complete save")
        if not self.save_path:
            return False
        try:
            save_state(self.save_path, self.state_dict())
        except (Exception, KeyboardInterrupt) as exc:
            self.pause(f"save failed: {exc}")
            raise ShellPaused(self.pause_reason) from exc
        return True

    def step_once(self, *, adapt=True):
        """One complete heartbeat. ``adapt=False`` is for isolated controls only.

        Core.learn owns experience observation. The shell offers core.develop one
        heartbeat without deciding growth. execute's returned observation is the
        actual consequence, not a second sensor read.
        """
        if self.paused:
            raise ShellPaused(self.pause_reason or "shell is paused")
        self._snapshot_safe = False
        try:
            spec = self.organ.describe()
            obs = self.organ.observe()
            no_choice_protocol = ...
            choice_axis = getattr(self.organ, "choice_axis", no_choice_protocol)
            choice_enabled = choice_axis is not no_choice_protocol
            choice_result = getattr(self.organ, "choice_result", None)
            predictions, actions = self.core.tick(
                obs, action_limits=spec.action_limits, action_values=spec.action_values,
                targets=dict(spec.targets), result_channels=tuple(spec.targets),
                adapt=adapt, traces=adapt, choice_enabled=choice_enabled,
                choice_axis=choice_axis if choice_enabled else None,
                choice_result=choice_result if choice_enabled else None)
            next_obs = self.organ.execute(actions)
            if hasattr(self.organ, "drain_outputs"):
                self.organ.drain_outputs()
            # Both learners see the same post-action observation. The core
            # applies the organ's bound result-presence declaration at settlement.
            if adapt:
                if choice_enabled or spec.action_returns:
                    self.core.observe_choice_feedback(actions, next_obs)
                self.core.learn(next_obs)
                self.core.develop()  # growth decisions stay inside core
            else:
                self.core.learn(next_obs, update=False)
            self.step += 1
        except (Exception, KeyboardInterrupt) as exc:
            self.pause(f"heartbeat failed: {exc}; reload last complete save", incomplete=True)
            raise ShellPaused(self.pause_reason) from exc
        self._snapshot_safe = True
        if self.save_path and self.save_every and self.step % self.save_every == 0:
            self.save()
        return predictions, actions

    def run(self, steps: int):
        if type(steps) is not int or steps < 0:
            raise ValueError("steps must be nonnegative")
        if self.paused:
            raise ShellPaused(self.pause_reason or "shell is paused")
        for _ in range(steps):
            self.step_once()
        self.save()
        return self.step
