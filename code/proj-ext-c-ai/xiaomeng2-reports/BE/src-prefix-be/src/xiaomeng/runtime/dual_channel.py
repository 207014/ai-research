# -*- coding: utf-8 -*-
"""B3: dual-channel dispatcher -- the brain decides when to leave intuition.

Why this exists
---------------
The user's core requirement is explicit: the 1B language model is a *mouth*,
not the brain. It should handle routine, well-learned work as "intuition", and
the brain must be able to intervene when something unexpected appears. Until
now there was no place in the cycle where that decision lived -- novelty was
measured (B2) but nothing consumed it to choose a path.

This module is that decision point. It takes the novelty signal from B2 and the
availability of the mouth organ from B1, and returns an explicit channel choice
with an auditable reason. The decision is separated from execution so it can be
tested, logged and overridden without touching the cycle itself.

What this module deliberately is NOT
------------------------------------
* It does not call the mouth. It decides whether the mouth *should* be called.
  Execution belongs to the cycle; mixing decision and action would make the
  decision untestable in isolation.
* It does not claim the mouth is working when it is not. If the mouth organ is
  UNAVAILABLE or DISABLED, the fast channel is refused regardless of novelty.
  Fabricating a "fast" response from an absent organ would be the exact class
  of dishonesty B1 prevents at registration time.
* It does not use absolute thresholds. The elevated/surprising boundary comes
  from the NoveltySignal's own level, which is already standardised against a
  per-dimension rolling baseline (B2). Adding another magnitude check here
  would re-introduce the hand-tuned constants B2 was designed to avoid.
* It never forces intervention. Even SURPRISING novelty only *recommends* slow;
  the caller may still choose fast if, for example, the action is safety-
  critical and must execute on the known-safe path. The signal is advisory;
  authority stays with the caller.

Channel semantics
-----------------
FAST: delegate to the mouth organ. Appropriate when the situation is within
      the subject's learned baseline AND the mouth is available. The brain
      trusts its trained intuition.
SLOW: keep full brain control. Appropriate when novelty is elevated/surprising/
      persistent, OR when the mouth is unavailable, OR when the caller
      explicitly overrides. The brain pays attention and reasons explicitly.

Both channels produce real evidence through the same learning loop. A FAST
cycle that later proves wrong feeds back into the baseline just like a SLOW
one -- intuition is corrigible.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Mapping, Optional

from xiaomeng.events.models import OrganStatus
from xiaomeng.learning.novelty import NoveltyLevel, NoveltySignal
from xiaomeng.runtime.organs import OrganDescriptor, OrganKind, OrganRegistry

__all__ = [
    "DispatchChannel",
    "DispatchDecision",
    "DualChannelDispatcher",
]


class DispatchChannel(str, Enum):
    """Which path handles this cycle. Comparison by identity, not string."""

    FAST = "FAST"   # delegate to the mouth organ (intuition)
    SLOW = "SLOW"   # brain retains full control (attention)


@dataclass(frozen=True)
class DispatchDecision:
    """One auditable routing decision. Immutable and fully serializable.

    ``reason`` is a human-readable explanation suitable for logs and for the
    CycleResult string. It names the decisive factor so an audit can see
    *why* a channel was chosen, not only *which*.
    """

    channel: DispatchChannel
    reason: str
    novelty_level: NoveltyLevel
    mouth_available: bool
    override: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.channel, DispatchChannel):
            raise ValueError("channel must be a DispatchChannel")
        if not isinstance(self.novelty_level, NoveltyLevel):
            raise ValueError("novelty_level must be a NoveltyLevel")
        if not str(self.reason).strip():
            raise ValueError("reason must be a non-empty string")
        if self.override and self.channel is DispatchChannel.FAST:
            # An override always means "do NOT trust intuition"; allowing a
            # forced-fast override would let a caller bypass the brain's
            # attention exactly when it is most needed.
            raise ValueError("override can only force SLOW, never FAST")

    @property
    def is_attention_worthy(self) -> bool:
        """True when the brain should pay attention rather than run on autopilot.

        Equivalent to ``channel is SLOW`` but named for readability at call
        sites that care about the cognitive state rather than the routing label.
        """
        return self.channel is DispatchChannel.SLOW

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel.value,
            "reason": self.reason,
            "novelty_level": self.novelty_level.value,
            "mouth_available": self.mouth_available,
            "override": self.override,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DispatchDecision":
        keys = {"channel", "reason", "novelty_level", "mouth_available", "override"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise ValueError("dispatch decision fields are invalid")
        return cls(
            channel=DispatchChannel(str(value["channel"])),
            reason=str(value["reason"]),
            novelty_level=NoveltyLevel(str(value["novelty_level"])),
            mouth_available=bool(value["mouth_available"]),
            override=bool(value["override"]),
        )


class DualChannelDispatcher:
    """Decides FAST vs SLOW from novelty and mouth availability.

    Stateless apart from the organ registry reference it reads. The decision
    is a pure function of (novelty, mouth_status, override), so identical
    inputs always produce identical outputs -- crucial for replay and audit.
    """

    MOUTH_ORGAN_ID = "language_model"

    def __init__(self, organ_registry: OrganRegistry) -> None:
        if not isinstance(organ_registry, OrganRegistry):
            raise TypeError("dispatcher requires an OrganRegistry")
        self._organs = organ_registry

    def decide(
        self,
        novelty: NoveltySignal,
        *,
        force_slow: bool = False,
    ) -> DispatchDecision:
        """Choose a channel for one cycle.

        Args:
            novelty: the B2 assessment for this cycle's error field.
            force_slow: explicit caller override (e.g. safety-critical action,
                user-initiated deliberation). Can only force SLOW; forcing FAST
                would let a caller bypass the brain's attention when it is most
                needed and is rejected by ``DispatchDecision``.

        Returns:
            A :class:`DispatchDecision` carrying the channel, the reason, and
            the inputs that produced it. Never raises for valid inputs; an
            unavailable mouth is a normal state, not an error.
        """
        if not isinstance(novelty, NoveltySignal):
            raise TypeError("decide requires a NoveltySignal")

        mouth_available = self._mouth_is_available()

        if force_slow:
            return DispatchDecision(
                channel=DispatchChannel.SLOW,
                reason="caller forced slow channel",
                novelty_level=novelty.level,
                mouth_available=mouth_available,
                override=True,
            )

        if not mouth_available:
            # No mouth -> no intuition to delegate to. This is the honest
            # state during B3's current phase (mouth registered but no
            # provider attached); the dispatcher must not pretend otherwise.
            descriptor = self._mouth_descriptor()
            status = descriptor.status if descriptor is not None else "unregistered"
            return DispatchDecision(
                channel=DispatchChannel.SLOW,
                reason=f"mouth organ not available ({status}); brain retains control",
                novelty_level=novelty.level,
                mouth_available=False,
            )

        if novelty.level in (NoveltyLevel.ELEVATED,
                             NoveltyLevel.SURPRISING,
                             NoveltyLevel.PERSISTENT):
            return DispatchDecision(
                channel=DispatchChannel.SLOW,
                reason=(f"novelty {novelty.level.value} "
                        f"(z={novelty.z_score}, driver={novelty.driver}); "
                        f"brain intervenes"),
                novelty_level=novelty.level,
                mouth_available=True,
            )

        # NORMAL or BASELINE with an available mouth -> trust intuition.
        return DispatchDecision(
            channel=DispatchChannel.FAST,
            reason=(f"novelty {novelty.level.value}; delegating to mouth"),
            novelty_level=novelty.level,
            mouth_available=True,
        )

    def _mouth_is_available(self) -> bool:
        descriptor = self._mouth_descriptor()
        if descriptor is None:
            return False
        return (descriptor.status is OrganStatus.AVAILABLE
                and descriptor.attached)

    def _mouth_descriptor(self) -> Optional[OrganDescriptor]:
        try:
            return self._organs.descriptor(self.MOUTH_ORGAN_ID)
        except KeyError:
            return None
