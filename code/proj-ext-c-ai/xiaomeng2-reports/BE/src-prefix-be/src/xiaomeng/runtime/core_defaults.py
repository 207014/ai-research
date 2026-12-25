"""Domain-neutral defaults shared by every real subject environment."""
from __future__ import annotations

import hashlib
from typing import Optional, Sequence

from xiaomeng.learning.adaptive_core import (
    HypothesisModel,
    HypothesisSet,
    HypothesisStatus,
)
from xiaomeng.modalities.vision.observation_encoding import OBSERVATION_DIMENSIONS


def generic_observation_hypotheses(
    actions: Optional[Sequence[int]] = None,
    beliefs: Optional[dict[str, float]] = None,
    dimensions: Optional[Sequence[str]] = None,
    action_keys: Optional[Sequence[str]] = None,
) -> HypothesisSet:
    """Return the shared competing transition priors for observed streams.

    ``action_keys`` (optional) is the **declared parameter-level action identity**
    set (``p:<64 lowercase hex>``, the canonical form the core validates).  Give it
    when the environment's actions differ by **parameters** rather than by type
    (the text channel emits one of 11 code points): then the set is built with
    exactly those keys, and the integer-ordinal keys are **not** created — having
    both would put one prediction on two different action identities.  Omitting it
    keeps the historical integer-ordinal construction bit-for-bit.

    ``actions`` is the action index domain the caller will actually use.  It must
    be given when the caller's domain is smaller than the historical default
    (``range(16)``), otherwise a probe can never be settled with a real action:
    ``propose_probe(action=...)`` rejects an action outside the set's domain, and
    the DN member's action codes are indexed by the same domain.  Omitting it
    keeps the previous default exactly (16 actions).

    ``beliefs`` (optional) carries the member beliefs of the set being replaced,
    so widening the domain does not silently reset the competition.  The two
    carried beliefs are **renormalized over this set's own members**: the set's
    canonical normalization requires ``belief`` to sum to 1
    (``adaptive_core._beliefs``), while the replaced set may carry a third
    member's mass (e.g. the DN member, which is re-registered per run with an
    equal share and has to earn it from evidence again).  Their ratio is kept
    bit-for-bit; when both carried beliefs are zero the declared equal prior is
    used instead of inventing a ratio.  Omitting ``beliefs`` keeps the previous
    behaviour exactly (0.5 / 0.5).

    ``dimensions`` (optional) is the observed stream's own dimension order (a
    body that declares its observation encoding carries its own dimensions, see
    ``runtime/observation_encoding.py``).  Omitting it keeps the historical
    visual dimension set exactly, so every existing environment is unchanged.
    """
    if action_keys is not None:
        keys = tuple(str(item) for item in action_keys)
        if not keys:
            raise ValueError("action_keys must contain at least one identity")
        for item in keys:
            if not (item.startswith("p:") and len(item) == 66
                    and all(char in "0123456789abcdef" for char in item[2:])):
                raise ValueError(
                    "action_keys must be canonical declared parameter "
                    "identities 'p:<64 lowercase hex>'")
        if len(set(keys)) != len(keys):
            raise ValueError("action_keys cannot contain duplicates")
    else:
        domain = tuple(range(16)) if actions is None else tuple(sorted(
            {int(action) for action in actions}))
        if not domain:
            raise ValueError("actions must contain at least one action index")
        if any(action < 0 for action in domain):
            raise ValueError("action indices must be non-negative")
        # 旧路径逐位不变：`str(action)` 与原先 f-string 渲染整数完全相同，
        # 因此先验摘要逐位相同。
        keys = tuple(str(action) for action in domain)
    observed = tuple(OBSERVATION_DIMENSIONS) if dimensions is None else tuple(
        str(name) for name in dimensions)
    if not observed or any(not name.strip() for name in observed):
        raise ValueError("observed dimensions must contain non-empty names")
    if len(set(observed)) != len(observed):
        raise ValueError("observed dimensions cannot contain duplicates")

    def prior_effect(key: str, dim: str) -> float:
        digest = hashlib.sha256(
            f"generic-transition-prior:{key}:{dim}".encode("utf-8")
        ).digest()
        return (int.from_bytes(digest[:8], "big") / float(2 ** 64) - 0.5) * 0.1

    effects_a = {
        key: {dim: 0.0 for dim in observed}
        for key in keys
    }
    effects_b = {
        key: {dim: prior_effect(key, dim) for dim in observed}
        for key in keys
    }
    if beliefs is None:
        carried = {"generic-transition-a": 0.5, "generic-transition-b": 0.5}
    else:
        first = float(beliefs.get("generic-transition-a", 0.5))
        second = float(beliefs.get("generic-transition-b", 0.5))
        total = first + second
        if total > 0.0:
            carried = {"generic-transition-a": first / total,
                       "generic-transition-b": second / total}
        else:
            # 被保留的两个成员在旧集合里没有任何质量（例如质量都在 DN 成员上）：
            # 回到声明的等权先验，而不是编造一个比例。
            carried = {"generic-transition-a": 0.5, "generic-transition-b": 0.5}
    return HypothesisSet(
        set_id="generic-observation-transition-set",
        members=(
            HypothesisModel(
                hypothesis_id="generic-transition-a",
                lineage_id="generic-transition",
                environment_scope="shared-observation",
                relation_kind="generic_observation_transition",
                parameters={"action_effect": effects_a},
                status=HypothesisStatus.CANDIDATE,
                version=1,
            ),
            HypothesisModel(
                hypothesis_id="generic-transition-b",
                lineage_id="generic-transition",
                environment_scope="shared-observation",
                relation_kind="generic_observation_transition",
                parameters={"action_effect": effects_b},
                status=HypothesisStatus.CANDIDATE,
                version=1,
            ),
        ),
        beliefs=carried,
        competition_revision=0,
    )


__all__ = ["generic_observation_hypotheses"]
