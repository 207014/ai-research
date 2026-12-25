"""Prequential, single-axis consequence evidence from actual organ feedback."""

from __future__ import annotations

import copy
import math


def sampling_support(channel, values):
    """Declared finite codes used by birth exploration. No codes means continuous."""
    return (values or {}).get(channel) or ()


def _choice_contract(axis, result, goals):
    """Return the evidence contract, or None when the organ left it ambiguous."""
    if not goals:
        return None
    if result is None:
        if len(goals) != 1:
            return None
        result = next(iter(goals))
    if result not in goals:
        return None
    return axis, result, tuple(sorted(goals.items()))


def compare(rows, trial_id, start, stop):
    """Signed current-minus-undo IPS; neither prediction loss nor a holdout score."""
    detail = {"opportunities": 0, "disagreements": 0, "current_hits": 0, "base_hits": 0}

    def unknown(reason):
        return {"status": "UNKNOWN", "reason": reason, "advantage": None, **detail}

    terms = []
    positive = negative = peak_positive = peak_negative = 1.0
    signature = None
    previous = -1
    for row in rows:
        if not start <= row["step"] < stop:
            continue
        pair = next((pair for key, *pair in row["pairs"] if key == list(trial_id)), None)
        if pair is None:
            continue
        current, base = pair
        support = row["support"]
        goals = dict(row.get("goals") or {row["goal"][0]: row["goal"][1]})
        result = row.get("result_channel", row.get("goal", (None,))[0])
        desired = goals.get(result)
        action, outcome, p = row["action"], row["outcome"], row["propensity"]
        denominator = row.get("propensity_denominator", len(support))
        if (row["source"] != "birth_sample" or row["step"] <= previous
                or len(support) < 2 or len(set(support)) != len(support)
                or type(denominator) is not int or denominator != len(support)
                or p != 1 / denominator or not all(a in support for a in (action, current, base))
                or desired is None or not (-1 <= outcome <= 1 and -1 <= desired <= 1)):
            return unknown("invalid_randomized_log")
        previous = row["step"]
        contract = _choice_contract(row["axis"], result, goals)
        if contract is None:
            return unknown("ambiguous_goal_or_result")
        schema = (contract, tuple(support), denominator)
        if signature is not None and signature != schema:
            return unknown("incomparable_goal_or_axis")
        signature = schema
        detail["opportunities"] += 1
        if current == base:
            continue
        detail["disagreements"] += 1
        detail["current_hits"] += action == current
        detail["base_hits"] += action == base
        # Bounded centered utility; for bipolar outcomes and goals, this is
        # the observed result in the desired direction, including its sign.
        desired = goals[result]
        utility = 1 - (outcome - desired) ** 2 / 2
        z = ((action == current) - (action == base)) * utility
        terms.append(z / p)
        # z = p * IPS, in [-1, 1]. Fixed predictable bets; under the
        # corresponding conditional no-advantage null each is an e-process.
        positive *= 1 + 0.9 * z
        negative *= 1 - 0.9 * z
        peak_positive = max(peak_positive, positive)
        peak_negative = max(peak_negative, negative)

    n, d = detail["opportunities"], detail["disagreements"]
    if not n:
        return unknown("no_comparable_randomized_opportunity")
    if not d:
        return {"status": "UNCHANGED", "advantage": 0.0, **detail}
    if not detail["current_hits"] or not detail["base_hits"]:
        return unknown("no_realized_overlap")
    estimate = math.fsum(terms) / n
    detail.update(estimate=estimate, e_positive=peak_positive, e_negative=peak_negative)
    # Ville at 1/40 per direction; no family-wide guarantee across rewrites.
    # If both directions crossed, do not collapse changing effects into a sign.
    if not ((estimate > 0 and peak_positive >= 40 > peak_negative)
            or (estimate < 0 and peak_negative >= 40 > peak_positive)):
        return unknown("inconclusive_sign")
    return {"status": "APPLIED", "advantage": estimate, **detail}


class ChoiceProbe:
    """Frozen current and undo shadows share an observed pre-choice prefix.

    A previous choice marks the prefix boundary. The transient prefix/snapshot
    are dropped on restore; completed evidence is plain JSON at the core.
    """

    def __init__(self, prefix_limit):
        self.limit = prefix_limit
        self._reset(False)

    def _reset(self, boundary):
        self.boundary = boundary
        self.snapshot = None
        self.prefix = []
        self.schema = None
        self.trials = []

    @staticmethod
    def _trial_id(entry):
        return tuple(entry.get("draw", {}).get("draw_id") or entry.get("trial_id") or ())

    @staticmethod
    def _replay(core, prefix, observations, limits, values, goals, axis):
        following = [*(frame[0] for frame in prefix[1:]), observations]
        for (inputs, actions), next_inputs in zip(prefix, following):
            core.tick(inputs, action_limits=limits, action_values=values,
                      forced_actions=actions, traces=False, adapt=False)
            core.learn(next_inputs, update=False)
        return core._choice_free_action(observations, limits, values, goals)[axis]

    def before_tick(self, core, axis, observations, limits, values, goals, birth_sample, result=None):
        """Prepare both choices before the organ executes the terminal action."""
        schema = (limits, values)
        entries = [*core.growth_state.get("probation", ()),
                   *core.growth_state.get("delayed_credit", ())]
        active = {trial: e for e in entries
                  if not (e.get("invalidated") or e.get("force_revert"))
                  and not e.get('write_evidence')
                  and (trial := self._trial_id(e))}
        if self.boundary and self.snapshot is None and active:
            self.snapshot = core._choice_snapshot()
            self.schema = copy.deepcopy(schema)
            self.trials = list(active)
        complete = (self.snapshot is not None and self.schema == schema
                    and self.snapshot.step_index + len(self.prefix) == core.step_index)
        if axis is None:
            if not complete or len(self.prefix) >= self.limit:
                self._reset(False)
            return None

        snapshot, prefix, trials = self.snapshot, self.prefix, self.trials
        self._reset(True)
        support = sampling_support(axis, values)
        contract = _choice_contract(axis, result, goals)
        if not complete or not birth_sample or len(support) < 2 or contract is None:
            return None
        args = prefix, observations, limits, values, goals, axis
        errors = (ValueError, KeyError, TypeError, IndexError, OverflowError, StopIteration)
        try:
            current = self._replay(snapshot._choice_snapshot(), *args)
        except errors:
            return None
        pairs = []
        for trial in trials:
            if trial not in active:
                continue
            entry = active[trial]
            if "identity" in entry and core._delayed_piece_identity(entry["undo"]) != entry["identity"]:
                continue
            try:
                base = snapshot._choice_snapshot()
                for undo in reversed(entry["undo"]):
                    if base._apply_undo(undo) is False:
                        raise ValueError("birth no longer isolatable")
                baseline = self._replay(base, *args)
            except errors:
                continue
            if current in support and baseline in support:
                pairs.append([list(trial), current, baseline])
        if not pairs:
            return None
        result_channel = contract[1]
        goals_record = dict(contract[2])
        return {"step": core.step_index, "sequence": [*prefix, (dict(observations),)],
                "axis": axis, "result_channel": result_channel, "support": list(support),
                "goal": [result_channel, goals_record[result_channel]], "goals": goals_record,
                "propensity_denominator": len(support), "propensity": 1 / len(support),
                "pairs": pairs}

    def after_tick(self, axis, observations, actions):
        if axis is None and self.snapshot is not None:
            self.prefix.append((dict(observations), dict(actions)))


def settled_row(prepared, selection, actions, next_observations):
    """Only the executed birth draw and its observable result close a record."""
    if prepared is None:
        return None
    axis = prepared["axis"]
    source = selection.get("channel_origins", {}).get(axis)
    action = actions.get(axis)
    result_channel = prepared.get("result_channel", prepared["goal"][0])
    outcome = next_observations.get(result_channel)
    if (source != "birth_sample" or action not in prepared["support"]
            or outcome is None or not -1 <= outcome <= 1):
        return None
    return {**prepared, "source": source, "action": action, "outcome": outcome,
            "result": outcome}
