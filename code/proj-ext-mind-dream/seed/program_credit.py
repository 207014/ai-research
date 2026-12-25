"""Bounded VM bias trials: one shadow emission, fixed-action prediction credit.

The caller owns timing and identity. A trial is plain snapshot data, not a
second live VM frame or a derivative through the VM. Only the tested bias can
win selection; the core may carry its emission through later default states.
"""

from __future__ import annotations

import math

from seed.machine import execute, number


# One origin pulse and at most seven later steps. No open-ended replay.
WINDOW = 8


def probe_bias(program, *, inputs, activation_terms, refs, memory, state, u,
               learning_rate, credit_clip, weight_limit, fuel, capacity):
    """Perturb the existing bias of a successful, fresh VM invocation.

    Use its pre-call memory and bound inputs/refs. Rebuild `activation` in
    the birth law's addition order: changing the float expression can change
    a VM comparison. Discard the alternate frame and all side effects.
    """
    before = inputs["bias"]
    radius = min(1.0 / 16.0, learning_rate * credit_clip)
    after = max(-weight_limit, min(weight_limit, before + radius * (2.0 * u - 1.0)))
    if radius <= 0.0 or after == before or (refs and "parameters" in refs):
        return None
    activation = after
    for term in activation_terms:
        activation += term
    alternate = dict(inputs, bias=after, activation=activation)
    result = execute(program, alternate, memory=memory, refs=refs,
                     fuel=fuel, capacity=capacity, context=b"")
    if result.status != "Done" or "state" not in result.state["outputs"]:
        return None
    emitted = float(max(-1, min(1, number(result.state["outputs"]["state"]))))
    if emitted == state:
        return None
    return {"before": before, "after": after, "u": u, "state": emitted}


def probe_emission(raw, before, u, learning_rate, credit_clip, weight_limit):
    radius = min(1.0 / 16.0, learning_rate * credit_clip)
    after = max(-weight_limit, min(weight_limit, before + radius * (2.0 * u - 1.0)))
    if after != before:
        return {"before": before, "after": after, "u": u, "port": "emission_bias",
                "state": max(-1.0, min(1.0, raw + after))}


def bind_readout(probe, logits, alternate_logits):
    """Bind to same-action logits from the same frozen prediction law."""
    pairs = {channel: [logit, alternate_logits[channel]]
             for channel, logit in logits.items() if alternate_logits[channel] != logit}
    return {**probe, "logits": pairs} if pairs else None


def _loss(logit, target):
    # log(2*cosh(z)) - target*z, without overflow or subtracting large terms.
    return (1.0 - math.copysign(1.0, logit) * target) * abs(logit) + math.log1p(
        math.exp(-2.0 * abs(logit)))


def signed_credit(probe, targets):
    """P9 sample for the matched target, or None when no arm can be scored.

    R is actual-target loss reduction, not parameter motion. The loss is
    dimensionless; one nat is the scale in psi. No inverse probe amplitude.
    """
    differences = [_loss(base, targets[channel]) - _loss(alt, targets[channel])
                   for channel, (base, alt) in probe["logits"].items()
                   if channel in targets]
    if not differences:
        return None
    # Unchanged channels contribute zero to the same multi-target objective.
    consequence = math.fsum(differences) / len(targets)
    return 12.0 * (probe["u"] - 0.5) * (consequence / (1.0 + abs(consequence)))


def settle_bias(probe, targets, *, bias):
    """Return an actually tested better bias, or leave the live bias alone.

    Do not extrapolate opposite a harmful probe: the VM can be discontinuous.
    The anchor check prevents replacing an intervening update to this bias.
    """
    credit = signed_credit(probe, targets)
    if credit and bias == probe["before"] and (
            (credit > 0.0) == (probe["after"] > probe["before"])):
        return probe["after"]
    return bias
