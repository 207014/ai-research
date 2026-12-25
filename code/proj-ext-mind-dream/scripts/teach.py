"""Teach the one saved subject; curriculum and scoring stay outside its Core."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from mind_seed import (CharacterOrgan, ChoiceOrgan, DecisionSpec, FutureQuantum, GoalSpec,
                      PriorSpec, SeedCore, SeedRuntime, certify_history_goal,
                      posterior_bounds)
from mind_seed.machine import number
from mind_seed.runtime import DEFAULT_TRIAL_FEEDBACKS
from mind_seed.schema import sha256_json, thaw_json


RULE = "absent=-1; emitted=correct_bits/4-1"
EVENT_WINDOW, SCORE_COUNT = 8, 1
OPPORTUNITIES = 5


def totals(rows):
    n = len(rows)
    return {"count": n, "exact": sum(r["exact"] for r in rows),
            "exact_rate": sum(r["exact"] for r in rows) / n if n else 0,
            "mean_bits": sum(r["correct_bits"] for r in rows) / n if n else 0,
            "absent_rate": sum(r["output"] is None for r in rows) / n if n else 0}


def stats(rows):
    def group(items):
        return {**totals(items), "origin_known_rate": (
            sum(bool(row.get("origin_known")) for row in items) / len(items) if items else 0)}
    return {**totals(rows),
            "normal_choice": group([r for r in rows if r["exploring"] is False]),
            "exploration": group([r for r in rows if r["exploring"] is True]),
            "core_controlled": group([r for r in rows if r["exploring"] is None
                                      and not r.get("forced", False)]),
            "forced": group([r for r in rows if r.get("forced", False)]),
            "channel_origins": {origin: sum(
                list((row.get("selection") or {}).get("channel_origins", {}).values()).count(origin)
                for row in rows)
                for origin in sorted({value for row in rows
                    for value in (row.get("selection") or {}).get("channel_origins", {}).values()})}}


def selection_origin(selection):
    """Classify saved actual control; never change the action or its score."""
    origins = selection.get("channel_origins")
    if origins is None:
        exploring = (True if selection.get("birth_sampled_channels")
                     or selection.get("program_sampled_channels") else None
                     if selection.get("policy") != "birth" or selection.get("node_channels") else False)
        return {"exploring": exploring, "origin_known": False,
                "forced": selection.get("policy") == "forced"}
    values = set(origins.values())
    if values & {"birth_sample", "birth_wide_sample", "selection_sample"}:
        exploring = True
    elif values & {"selection", "node", "forced"}:
        exploring = None
    else:
        exploring = False
    return {"exploring": exploring, "origin_known": True, "forced": "forced" in values}


def ready(rows, alphabet):
    width = 256 if len(alphabet) == 2 else 512
    if len(rows) < width:
        return False
    window = rows[-width:]
    groups = [[r for r in window if r["input"] == b] for b in alphabet]
    return all(len(g) >= 48 and totals(g)["mean_bits"] >= 7.7
               and totals(g)["exact_rate"] >= .9 and totals(g)["absent_rate"] <= .05
               for g in groups)


def actual_score(observations, actions):
    target = sum(1 << i for i in range(8) if observations[f"read.bit.{i}"] > 0)
    output = (sum(1 << i for i in range(8) if actions[f"write.bit.{i}"] > 0)
              if actions["write.present"] > 0 else None)
    bits = 8 - (target ^ output).bit_count() if output is not None else 0
    return target, output, bits, bits / 4 - 1 if output is not None else -1.0


def course_goal(start, channel, *, window=EVENT_WINDOW, count=SCORE_COUNT, authority="owner"):
    """A finite authorized task, not a permanent life reward.

    G averages the first `count` owner evaluations in the next `window` real
    events; missing evaluations contribute zero at the deadline. Each event is
    scored independently, so a received evaluation immediately tightens the
    prefix bound instead of waiting for the whole window.
    """
    code = [["const", 0, 0], ["const", 1, 1], ["const", 2, 2],
            ["input", 3, "event.type"], ["input", 4, "event.source"],
            ["mul", 3, 3, 4], ["emit", "active", 3],
            ["input", 4, "score"], ["add", 4, 4, 1], ["div", 4, 4, 2],
            ["emit", "value", 4], ["halt"]]
    inputs = {"event.type": {"path": [0, "type"], "equals": "evaluation"},
              "event.source": {"path": [0, "provenance"], "equals": authority},
              "score": {"path": [0, "payload", "value"], "default": -1}}
    definition = {"op": "event_average", "start": start, "window": window,
                  "count": count, "program": code, "fuel": 128, "capacity": 0,
                  "default": "0", "inputs": inputs}
    return GoalSpec.feedback(history=certify_history_goal(definition), feedback_channel=channel)


def course_model(runtime, alphabet):
    """Explicit teacher/environment law for this local copy course.

    The numeric program describes when this teacher supplies bytes and how
    it grades actual actions. It is never installed as a Core rule.
    The adapter law describes only the passive device already attached.
    """
    inputs = {"step": {"path": ["r", "step"]},
              "pending": {"path": ["r", "pending"], "default": False, "equals": True},
              "queued": {"path": ["r", "port", "queue"], "default": [], "length": True},
              "cursor": {"path": ["r", "port", "cursor"]},
              "ungraded": {"path": ["r", "ungraded"], "default": [], "length": True},
              "present": {"path": ["r", "ungraded", 0, "context", "actions", "write.present"], "default": -1},
              "comparison_present": {"path": ["r", "ungraded", 0, "comparison_actions", "write.present"], "default": -1},
              "comparison_size": {"path": ["r", "ungraded", 0, "comparison_actions"], "default": {}, "length": True}}
    for i in range(8):
        inputs[f"read.{i}"] = {"path": ["r", "ungraded", 0, "context", "observations", f"read.bit.{i}"]}
        inputs[f"write.{i}"] = {"path": ["r", "ungraded", 0, "context", "actions", f"write.bit.{i}"]}
        inputs[f"comparison.{i}"] = {"path": ["r", "ungraded", 0, "comparison_actions", f"write.bit.{i}"]}
    code = [["const", 0, 0], ["const", 1, 1], ["const", 2, 2], ["const", 3, 4],
            ["input", 4, "step"], ["add", 5, 4, 1], ["emit", "next", 5],
            ["emit", "step", 4], ["const", 6, len(alphabet)], ["mod", 5, 4, 6],
            ["emit", "target", 5], ["input", 4, "queued"], ["input", 5, "cursor"],
            ["lt", 4, 5, 4], ["input", 5, "ungraded"], ["lt", 5, 0, 5],
            ["sub", 6, 1, 5], ["mul", 4, 4, 6], ["mul", 5, 5, 2],
            ["add", 4, 4, 5], ["input", 5, "pending"],
            ["sub", 6, 1, 5], ["mul", 4, 4, 6],
            ["const", 6, 3], ["mul", 5, 5, 6], ["add", 4, 4, 5],
            ["emit", "route", 4], ["const", 4, 0]]
    for i in range(8):
        code += [["input", 5, f"read.{i}"], ["input", 6, f"write.{i}"],
                 ["lt", 5, 0, 5], ["lt", 6, 0, 6], ["eq", 5, 5, 6], ["add", 4, 4, 5]]
    code += [["div", 4, 4, 3], ["input", 5, "present"], ["lt", 5, 0, 5],
             ["mul", 4, 4, 5], ["sub", 4, 4, 1], ["emit", "score", 4], ["const", 4, 0]]
    for i in range(8):
        code += [["input", 5, f"read.{i}"], ["input", 6, f"comparison.{i}"],
                 ["lt", 5, 0, 5], ["lt", 6, 0, 6], ["eq", 5, 5, 6], ["add", 4, 4, 5]]
    code += [["div", 4, 4, 3], ["input", 5, "comparison_present"], ["lt", 5, 0, 5],
             ["mul", 4, 4, 5], ["sub", 4, 4, 1], ["emit", "comparison_score", 4],
             ["input", 4, "comparison_size"], ["lt", 4, 0, 4],
             ["emit", "has_comparison", 4], ["halt"]]
    lesson = ["$concat", ["lesson.", ["$out", "next", "integer"]]]
    feedback = {
        "evaluation_id": ["$concat", ["evaluation.", ["$out", "step", "integer"]]],
        "lesson_id": ["$ref", ["r", "ungraded", 0, "lesson_id"]],
        "value": ["$out", "score", "number"], "authority": "owner", "search": True,
        "trial_feedbacks": DEFAULT_TRIAL_FEEDBACKS}
    routes = {
        "0": {"method": "receive", "args": [], "kwargs": {
            "payload": [["$case", "target", {str(i): b for i, b in enumerate(alphabet)}]],
            "lesson_id": lesson, "authority": "owner"}},
        "1": {"method": "tick", "args": [], "kwargs": {}},
        "2": {"method": "feedback", "args": [], "kwargs": ["$case", "has_comparison", {
            "0": feedback,
            "1": {**feedback, "comparison_value": ["$out", "comparison_score", "number"]}}]},
        "3": {"method": "reconcile_pending", "args": [], "kwargs": {}},
    }
    point = lambda answer: [{"mass": "1", "answer": answer}]
    state = runtime.organ.state_dict()
    default = {phase: point({"result": None, "event": False, "state": state})
               for phase in ("observe", "check", "execute", "settle", "query", "receive")}
    default["schedule"] = point({"method": "wait", "args": [], "kwargs": {}})
    return {"code": {"program": code, "fuel": 256, "capacity": 0,
                     "adapter": "CharacterOrgan", "view": {"r": ["$ref", ["request"]]},
                     "inputs": inputs,
                     "result": [{"mass": "1", "answer": ["$case", "route", routes]}]},
            "default": default,
            "member": {"kernel": "data-only-causal-port/1", "capability": sha256_json(runtime.spec.state_dict())}}


def authorize_course(runtime, alphabet, *, grant=0, count=SCORE_COUNT,
                     window=EVENT_WINDOW, opportunities=OPPORTUNITIES):
    """Atomically authorize a finite local-copy course on the same Core.

    Resource (if grant>0), goal, and prior are committed in one atomic
    transaction via _authorize_future_atomic.  No implicit budget top-up:
    resources are only added when grant is explicitly positive.
    """
    import uuid as _uuid
    request_id = f"course.{_uuid.uuid4().hex}"
    expected_state_digest = runtime.state_digest()
    _grant_is_new = (grant > 0
                     and f"course/{request_id}/grant" not in runtime.grants)
    _event_offset = (1 if _grant_is_new else 0) + 1
    channel = runtime.goal.result_channel or GoalSpec.feedback().result_channel
    start = len(runtime.core.all_events()) + _event_offset + 1
    goal = course_goal(start, channel, window=window, count=count)
    model = course_model(runtime, alphabet)
    prior = PriorSpec(sha256_json(runtime.spec.state_dict()), model, models=[model], weights=["1"])
    quantum = FutureQuantum(models=1, opportunities=opportunities, branches=24, instructions=32768)
    resource_grant = ({"grant_id": f"course/{request_id}/grant",
                       "amount": str(grant), "capacities": {}}
                      if grant else None)
    return runtime.authorize_future(
        prior, quantum, authority="owner",
        request_id=request_id,
        expected_state_digest=expected_state_digest,
        goal=goal,
        resource_grant=resource_grant,
    )


def information_model(runtime, m):
    """Explicit two-world teacher law for the finite information-value task.

    The teacher supplies the current stimulus s in {-1,+1}, grades the actual
    choice a in {-1,0,+1} by r=m*s*a, and repeats. The program describes that
    law for future certification; it is never installed as a Core rule.

    One episode is receive s, tick, feedback r1, receive -s, tick, feedback
    r2, so G=(r1+r2+2)/4. A tick advances the step, so the same episode's two
    receptions see one even and one odd step; the supplied s follows that
    parity and the feedback reads the actually supplied stimulus from the port.
    """
    inputs = {"step": {"path": ["r", "step"]},
              "ungraded": {"path": ["r", "ungraded"], "default": [], "length": True},
              "pending": {"path": ["r", "port", "pending"], "default": False, "equals": True},
              "choice": {"path": ["r", "ungraded", 0, "context", "actions", "choice"], "default": 0},
              "context": {"path": ["r", "port", "context"], "default": 0}}
    # route: 2 while an action is ungraded (feedback), else 1 while the port
    # holds admitted input (tick), else 0 (next receive).
    # The stimulus alternates with the action counter: a tick advances the
    # step, so the same episode's two receptions see one even and one odd step.
    code = [["const", 0, 0], ["const", 1, 1], ["const", 2, 2], ["const", 3, 2],
            ["const", 19, m],
            ["input", 4, "step"], ["emit", "step", 4],
            ["input", 5, "ungraded"], ["input", 6, "pending"], ["input", 7, "choice"],
            ["input", 8, "context"],
            ["lt", 10, 0, 5],
            ["mul", 12, 10, 2], ["mul", 13, 6, 10], ["sub", 6, 6, 13],
            ["add", 12, 12, 6], ["emit", "route", 12],
            ["mod", 20, 4, 3], ["emit", "odd", 20],
            ["mul", 23, 8, 7], ["mul", 23, 23, 19], ["emit", "value", 23],
            ["halt"]]
    lesson = ["$concat", ["info.", ["$out", "step", "integer"]]]
    routes = {
        "0": {"method": "receive", "args": [], "kwargs": {
            "payload": ["$case", "odd", {"0": -1, "1": 1}],
            "lesson_id": lesson, "authority": "owner"}},
        "1": {"method": "tick", "args": [], "kwargs": {}},
        "2": {"method": "feedback", "args": [], "kwargs": {
            "evaluation_id": ["$concat", ["evaluation.", ["$out", "step", "integer"]]],
            "lesson_id": ["$ref", ["r", "ungraded", 0, "lesson_id"]],
            "value": ["$out", "value", "number"],
            "authority": "owner", "search": False}},
    }
    point = lambda answer: [{"mass": "1", "answer": answer}]
    state = runtime.organ.state_dict()
    default = {phase: point({"result": None, "event": False, "state": state})
               for phase in ("observe", "check", "execute", "settle", "query", "receive")}
    default["schedule"] = point({"method": "wait", "args": [], "kwargs": {}})
    return {"code": {"program": code, "fuel": 512, "capacity": 0,
                     "adapter": "ChoiceOrgan", "view": {"r": ["$ref", ["request"]]},
                     "inputs": inputs,
                     "result": [{"mass": "1", "answer": ["$case", "route", routes]}]},
            "default": default,
            "member": {"kernel": "data-only-causal-port/1",
                       "capability": sha256_json(runtime.spec.state_dict())}}


def authorize_information(runtime, *, grant=0, count=2, window=12,
                          opportunities=6, branches=256, instructions=131072):
    """Atomically authorize one finite two-world information episode.

    G is the teacher's normalized reward average over the next `count` owner
    evaluations. The two prior worlds differ only in the hidden sign m; the
    actual feedback is the evidence that updates that belief.

    Resource (if grant>0), goal, and prior are committed in one atomic
    transaction via _authorize_future_atomic.  No implicit budget top-up.
    """
    import uuid as _uuid
    request_id = f"information.{_uuid.uuid4().hex}"
    expected_state_digest = runtime.state_digest()
    _grant_is_new = (grant > 0
                     and f"information/{request_id}/grant" not in runtime.grants)
    _event_offset = (1 if _grant_is_new else 0) + 1
    channel = runtime.goal.result_channel or GoalSpec.feedback().result_channel
    start = len(runtime.core.all_events()) + _event_offset + 1
    goal = course_goal(start, channel, count=count, window=window)
    models = [information_model(runtime, -1), information_model(runtime, 1)]
    prior = PriorSpec(sha256_json(runtime.spec.state_dict()), models[0],
                      models=models, weights=["1/2", "1/2"])
    quantum = FutureQuantum(models=2, opportunities=opportunities,
                            branches=branches, instructions=instructions)
    resource_grant = ({"grant_id": f"information/{request_id}/grant",
                       "amount": str(grant), "capacities": {}}
                      if grant else None)
    runtime.authorize_future(
        prior, quantum, authority="owner",
        request_id=request_id,
        expected_state_digest=expected_state_digest,
        goal=goal,
        resource_grant=resource_grant,
    )
    return quantum


def run_information(root, *, episodes, budget=0, count=2, window=12, opportunities=6,
                    branches=256, instructions=131072, epsilon="0"):
    """One finite per-step CertArgMax experiment on an existing subject copy.

    Each episode re-authorizes the two-world prior at the current history.
    The first action is selected by the certified per-step rule; after the
    teacher's first feedback the second action is selected again from the
    updated posterior. The teacher's hidden sign alternates by episode.
    """
    if episodes < 1 or budget < 0:
        raise ValueError("episodes must be positive and budget nonnegative")
    if count < 1 or window < count or opportunities < 1:
        raise ValueError("information episode requires 1<=count<=window")
    root = Path(root).resolve()
    if not root.is_dir() or not any(root.glob("checkpoint_*.json")):
        raise RuntimeError("Existing subject checkpoint required; birth is not a teaching operation")
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
    if not runtime.restore_latest():
        raise RuntimeError("Existing subject required")
    if runtime.pending_effect is not None:
        outcome = runtime.reconcile_pending()
        if outcome["status"] == "UNRESOLVED":
            raise RuntimeError("External outcome is unknown; action will not be replayed")
    runtime._ready()

    before = {"step": runtime.core.step_index, "sequence": runtime.sequence,
              "core_digest": runtime.core.state_digest(),
              "rewrite_count": runtime.core.rewrite_count,
              "remaining_budget": str(runtime.remaining_budget)}
    if budget:
        runtime.grant_resources(f"information.study.{runtime.sequence + 1}", budget, {}, authority="owner")
    runtime.attach_organ(ChoiceOrgan(), authority="owner")
    choice_values = {value: float(value) for value in (-1.0, 0.0, 1.0)}
    rows, selections, supports = [], [], []
    stop_reason = "episode_limit"

    def lesson(prefix):
        return f"{prefix}.{runtime.core.step_index}"

    def report(status):
        done = [row for row in rows if row.get("g") is not None]
        result = {"kind": "information_value_study", "rule": "r=m*s*a; G=(r1+r2+2)/4",
                  "status": status, "subject_reinitialized": False,
                  "epsilon": str(epsilon), "goal_count": count, "episodes_requested": episodes,
                  "episodes_completed": len(done), "stop_reason": stop_reason,
                  "hidden_signs": "alternating -1,+1 by episode",
                  "g_mean": sum(row["g"] for row in done) / len(done) if done else None,
                  "g_wait_baseline": 1 / 2, "g_optimal": 3 / 4,
                  "first_nonzero_rate": (sum(row["a1"] != 0 for row in done) / len(done)
                                         if done else None),
                  "second_correct_rate": (sum(row["a2"] == row["m"] * row["s2"] for row in done) / len(done)
                                          if done else None),
                  "before": before,
                  "after": {"step": runtime.core.step_index, "sequence": runtime.sequence,
                            "core_digest": runtime.core.state_digest(),
                            "remaining_budget": str(runtime.remaining_budget),
                            "checkpoint": max(root.glob("checkpoint_*.json")).name,
                            "rewrite_count": runtime.core.rewrite_count,
                            "nodes": runtime.core.node_count, "edges": runtime.core.edge_count},
                  "posterior": supports, "selections": selections, "episodes": rows,
                  "limitations": ("Finite two-world teacher and finite proof quantum; per-step "
                                  "certificates cover the supplied three-action set; this is not "
                                  "a claim of general exploration or 通用智能")}
        temp = root / "information_progress.tmp"
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(root / "information_progress.json")
        return result

    print(json.dumps({"kind": "information_start", **before, "epsilon": str(epsilon),
                      "episodes": episodes}), flush=True)
    try:
        for episode in range(episodes):
            m = -1 if episode % 2 == 0 else 1
            quantum = authorize_information(runtime, count=count, window=window,
                                            opportunities=opportunities, branches=branches,
                                            instructions=instructions)
            runtime.authorize_decision(DecisionSpec(
                goal_digest=runtime.goal.digest,
                goal_epoch=runtime.goal_epoch["number"],
                capability=sha256_json(runtime.spec.state_dict()),
                prior_digest=PriorSpec(**runtime.future["prior"]).digest,
                quantum=quantum, epsilon=str(epsilon), limit=8,
                candidates=None, work=4096), authority="owner")
            entry = {"episode": episode, "m": m}
            lesson1 = lesson("info")
            s1 = 1 if runtime.core.step_index % 2 else -1
            runtime.receive(payload=s1, lesson_id=lesson1, authority="owner")
            first = runtime.tick()
            selections.append({"episode": episode, "step": 1,
                               **{"selection": first.get("decision")}})
            if "actions" not in first:
                entry.update(status=first.get("status", "WAITING"), s1=s1, g=None)
                rows.append(entry)
                stop_reason = "first_action_not_certified"
                break
            a1 = choice_values[float(first["actions"]["choice"])]
            r1 = m * s1 * a1
            runtime.feedback(evaluation_id=f"evaluation.{first['step']}", lesson_id=lesson1,
                             value=r1, authority="owner", search=False)
            lesson2 = lesson("info")
            s2 = 1 if runtime.core.step_index % 2 else -1
            runtime.receive(payload=s2, lesson_id=lesson2, authority="owner")
            second = runtime.tick()
            selections.append({"episode": episode, "step": 2,
                               **{"selection": second.get("decision")}})
            if "actions" not in second:
                entry.update(status=second.get("status", "WAITING"), s1=s1, a1=a1, r1=r1, g=None)
                rows.append(entry)
                stop_reason = "second_action_not_certified"
                break
            a2 = choice_values[float(second["actions"]["choice"])]
            r2 = m * s2 * a2
            runtime.feedback(evaluation_id=f"evaluation.{second['step']}", lesson_id=lesson2,
                             value=r2, authority="owner", search=False)
            entry.update(status="COMPLETED", s1=s1, a1=a1, r1=r1, s2=s2, a2=a2, r2=r2,
                         g=(r1 + r2 + 2) / 4)
            rows.append(entry)
            supports.append({"episode": episode, **posterior_bounds(runtime)})
            print(json.dumps({"kind": "information_episode", **entry,
                              "budget": str(runtime.remaining_budget)}), flush=True)
    except BaseException:
        stop_reason = "interrupted_or_error"
        raise
    finally:
        if runtime.future is not None:
            supports.append({"final": True, **posterior_bounds(runtime)})
        result = report("paused")
        print(json.dumps({"kind": "information_complete", "g_mean": result["g_mean"],
                          "episodes_completed": result["episodes_completed"],
                          "stop_reason": stop_reason, "after": result["after"]},
                         ensure_ascii=False), flush=True)
    return result


def read_rows(root):
    path = root / "training.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def current_segment_evaluations(runtime):
    """Count settled owner evaluations in the current finite course window.

    A restart must not silently start a new GoalEpoch in the middle of a
    multi-lesson segment. The authorized event_average definition carries its
    start, window and count; the real evaluation events are the source.
    """
    if runtime.goal.history is None:
        return 0
    definition = runtime.goal.history.get("definition", {})
    if not isinstance(definition, dict) or definition.get("op") != "event_average":
        return 0
    start = definition.get("start")
    window = definition.get("window")
    count = definition.get("count")
    if (not all(type(value) is int and value >= 0 for value in (start, window, count))
            or count < 1):
        return 0
    events = runtime.core.all_events()
    begin = min(start, len(events))
    end = min(len(events), start + window)
    settled = sum(1 for event in events[begin:end]
                  if event["type"] == "evaluation" and event["provenance"] == "owner")
    return min(count, settled)


def recover_rows(runtime, known, stage, *, after_step=0):
    """Derive missing log rows from durable experience, never replay an action."""
    observations, rows = None, []
    for event in runtime.core.all_events():
        if event["source"] == runtime.spec.organ_id and event["type"] == "observation":
            observations = event["payload"].get("value", event["payload"])
        if event["type"] != "action.result" or event["source"] != runtime.spec.organ_id:
            continue
        payload = event["payload"]
        command = payload["command_id"]
        record = runtime.records.get(command)
        if (command in known or record is None or record.get("evaluation") is None
                or record.get("step", 0) <= after_step):
            continue
        if not observations or "read.present" not in observations or observations["read.present"] <= 0:
            raise RuntimeError("Missing actual lesson input; do not invent a training row")
        target, output, bits, score = actual_score(observations, payload["actions"])
        evaluation = runtime.evaluations[record["evaluation"]]
        if number(evaluation["value"]) != number(score):
            raise RuntimeError("Unlogged action used another scoring rule; preserve it for explicit review")
        selection = payload.get("selection") or record.get("selection") or {}
        rows.append({"lesson": record["step"], "step": record["step"], "command_id": command,
                     "input": target, "output": output, "correct_bits": bits,
                     "score": score, "exact": output == target, "stage": stage,
                     **selection_origin(selection), "selection": selection,
                     "exploration": selection.get("birth_rate"), "recovered_from_checkpoint": True})
    return rows


# Presence curriculum: a bounded teacher around the existing receive/tick/
# feedback API.  The teacher owns only the condition and score; it never
# supplies an action or writes Core state.
def _presence_projection(runtime):
    core = runtime.core
    state = core._state_view()
    parameters = [float(value) for container, key in core._parameters()
                  for value in [container[key]]]
    return {
        "parameters": parameters,
        "parameter_layout": _presence_parameter_layout(core),
        "learning_program_digest": sha256_json(state.get("learning_program")),
        "config_digest": sha256_json(state.get("config")),
        "rules_digest": sha256_json(state.get("rules", {})),
        "node_programs_digest": sha256_json(
            [node.get("program") for node in state.get("nodes", [])]),
        "search_cursor": state.get("search_cursor"),
        "rewrite_count": state.get("rewrite_count"),
    }


def _presence_parameter_layout(core):
    """Addresses in the actual Core._parameters order, including graph identity."""
    containers = [("prediction_bias", core.prediction_bias)]
    for name in ("input_weights", "gate_weights", "prediction_weights", "observation_effects",
                 "action_effects"):
        containers.extend((f"{name}/{key}", value)
                          for key, value in sorted(getattr(core, name).items()))
    for channel, actions in sorted(core.conditional_effects.items()):
        containers.extend((f"conditional_effects/{channel}/{action}", vector)
                          for action, vector in sorted(actions.items()))
    containers.extend((f"nodes/{i}", node.__dict__) for i, node in enumerate(core.nodes))
    containers.extend((f"edges/{i}/{edge.source}/{edge.target}", edge.__dict__)
                      for i, edge in enumerate(core.edges))
    names = {id(container): name for name, container in containers}
    return [f"{names[id(container)]}/{key}" for container, key in core._parameters()]


def _presence_change_snapshot(runtime):
    core_state = runtime.core._state_view()
    organ = runtime.organ.state_dict()
    events = runtime.core._history_view()
    experience = {
        "evidence_digest": sha256_json(core_state.get("evidence", {})),
        "memory_digest": sha256_json(core_state.get("memory", {})),
        "learning_state_digest": sha256_json(core_state.get("learning_state", {})),
        "experience_model_digest": sha256_json(core_state.get("memory", {}).get("experience_model")),
    }
    return {
        "static": _presence_projection(runtime),
        "experience": experience,
        "events": {
            "count": len(events), "digest": sha256_json(events),
        },
        "organ": {"digest": sha256_json(organ),
                  "queue_remaining": max(0, len(organ.get("queue", []))
                                         - int(organ.get("cursor", 0))),
                  "output_count": len(organ.get("outputs", []))},
        "step": core_state.get("step_index"),
        "sequence": runtime.sequence,
        "frame_digest": sha256_json({key: core_state.get(key) for key in
            ("step_index", "last_predictions", "last_actions", "last_observations",
             "previous_state", "learning_inputs", "learning_state", "pending")}),
    }


def _presence_diff(before, after):
    old_params, new_params = before["static"]["parameters"], after["static"]["parameters"]
    if (before["static"]["parameter_layout"] != after["static"]["parameter_layout"]
            or before["static"]["node_programs_digest"] != after["static"]["node_programs_digest"]):
        parameter_diff = {"shape_changed": True, "before_count": len(old_params),
                          "after_count": len(new_params)}
    else:
        deltas = [new - old for old, new in zip(old_params, new_params)]
        changed = [delta for delta in deltas if delta != 0.0]
        parameter_diff = {"shape_changed": False, "count": len(changed),
                          "max_abs": max((abs(delta) for delta in changed), default=0.0)}
    return {
        "parameters": parameter_diff,
        "rules_changed": before["static"]["rules_digest"] != after["static"]["rules_digest"],
        "learning_program_changed": before["static"]["learning_program_digest"] != after["static"]["learning_program_digest"],
        "node_programs_changed": before["static"]["node_programs_digest"] != after["static"]["node_programs_digest"],
        "search_cursor_delta": after["static"]["search_cursor"] - before["static"]["search_cursor"],
        "rewrite_count_delta": after["static"]["rewrite_count"] - before["static"]["rewrite_count"],
        "experience_changed": before["experience"] != after["experience"],
        "event_count_delta": after["events"]["count"] - before["events"]["count"],
        "events_changed": before["events"]["digest"] != after["events"]["digest"],
        "organ_changed": before["organ"] != after["organ"],
    }


class _PresenceProgress(dict):
    """Logical teacher progress; artifact references live only for this call."""

    def __init__(self, value):
        super().__init__(value)
        self.artifact_refs = {}


def _presence_pack_progress(progress, store):
    """Store each immutable value once; the atomic head contains references."""
    from mind_seed.schema import canonical_bytes, freeze_json
    cache = progress.artifact_refs if isinstance(progress, _PresenceProgress) else {}

    def put(label, value):
        value = freeze_json(value)
        key = (label, id(value))
        found = cache.get(key)
        if found is not None and found[0] is value:
            return found[1]
        raw = canonical_bytes(value)
        reference = store.write_artifact(label + "_" + hashlib.sha256(raw).hexdigest(), raw)
        cache[key] = (value, reference)
        return reference

    def row_reference(row):
        row = freeze_json(row)
        key = ("presence_row", id(row))
        found = cache.get(key)
        if found is not None and found[0] is row:
            return found[1]
        packed = {"values": {key: value for key, value in row.items()
                             if key not in ("probe", "measurement")}, "artifacts": {}}
        for field in ("probe", "measurement"):
            if field in row:
                reference = put("presence_" + field, row[field])
                _require(row.get(field + "_artifact", reference) == reference,
                         "presence original " + field + " artifact mismatch")
                packed["artifacts"][field] = reference
        reference = put("presence_row", packed)
        cache[key] = (row, reference)
        return reference

    def pack(value):
        fields = {"contract": "presence_request", "before": "presence_before",
                  "after": "presence_after", "auth_receipt": "presence_auth_receipt",
                  "authorization_result": "presence_authorization_result"}
        packed = {"values": {}, "artifacts": {}}
        for key, item in value.items():
            if key == "rows":
                packed["rows"] = [row_reference(row) for row in item]
            elif key == "current":
                packed["current"] = row_reference(item) if item is not None else None
            elif key == "result":
                if item is None:
                    packed["result"] = None
                else:
                    identity = ("presence_result", id(item))
                    found = cache.get(identity)
                    if found is None or found[0] is not item:
                        reference = put("presence_result", pack(item))
                        cache[identity] = (item, reference)
                    packed["result"] = cache[identity][1]
            elif key in fields:
                packed["artifacts"][key] = put(fields[key], item)
            else:
                packed["values"][key] = item
        return packed

    # Completed rows and static fields cannot change during this invocation.
    # The current row stays mutable; its heavy probe/context branches are owned.
    for key in ("contract", "before", "auth_receipt", "authorization_result", "result"):
        if key in progress:
            progress[key] = freeze_json(progress[key])
    progress["rows"] = [freeze_json(row) for row in progress["rows"]]
    if progress.get("current") is not None:
        progress["current"] = {key: freeze_json(value)
                               for key, value in progress["current"].items()}
    return pack(progress)


def _presence_unpack_progress(packed, store, *, cache=None):
    """Expand schema 2 to the unchanged public schema 1 logical value."""
    cache = {} if cache is None else cache
    def read(reference):
        key = (reference["name"], reference["sha256"], reference["bytes"])
        if key in cache:
            return cache[key]
        raw = store.read_artifact(reference["name"], reference["sha256"])
        _require(len(raw) == reference["bytes"], "presence artifact length mismatch")
        cache[key] = json.loads(raw)
        return cache[key]

    def row_value(reference):
        packed_row = read(reference)
        row = dict(packed_row["values"])
        row.update({field: read(ref) for field, ref in packed_row["artifacts"].items()})
        return row

    value = dict(packed["values"])
    value.update({key: read(ref) for key, ref in packed["artifacts"].items()})
    if "rows" in packed:
        value["rows"] = [row_value(ref) for ref in packed["rows"]]
    if "current" in packed:
        value["current"] = row_value(packed["current"]) if packed["current"] is not None else None
    if "result" in packed:
        value["result"] = (_presence_unpack_progress(read(packed["result"]), store, cache=cache)
                           if packed["result"] is not None else None)
    return value


def _load_presence_progress(root, run_id):
    """Read historical inline and current referenced progress without migration."""
    from mind_seed.checkpoint import CheckpointStore
    path = Path(root) / "presence_curriculum_progress.json"
    if not path.exists():
        return None
    ledger = json.loads(path.read_bytes())
    _require(ledger.get("schema") in (1, 2) and isinstance(ledger.get("runs"), dict),
             "invalid presence curriculum ledger")
    saved = ledger["runs"].get(run_id)
    if saved is None:
        return None
    value = (saved if ledger["schema"] == 1 else
             _presence_unpack_progress(saved, CheckpointStore(root)))
    return _PresenceProgress(thaw_json(value))


def _save_presence_progress(progress, root):
    from mind_seed.checkpoint import CheckpointStore
    path = Path(root) / "presence_curriculum_progress.json"
    raw = path.read_bytes() if path.exists() else None
    ledger = json.loads(raw) if raw is not None else {"schema": 2, "runs": {}, "active_run_id": None}
    _require(ledger.get("schema") in (1, 2) and isinstance(ledger.get("runs"), dict),
             "invalid presence curriculum ledger")
    store = CheckpointStore(root)
    if ledger["schema"] == 1:
        # Preserve the historical bytes before replacing the small mutable head.
        original = store.write_artifact("presence_legacy_" + hashlib.sha256(raw).hexdigest(), raw)
        ledger = {**ledger, "schema": 2, "legacy_ledger": original, "runs": {
            key: _presence_pack_progress(_PresenceProgress(value), store)
            for key, value in ledger["runs"].items() if key != progress["run_id"]}}
    ledger["runs"][progress["run_id"]] = _presence_pack_progress(progress, store)
    ledger["active_run_id"] = progress["run_id"]
    _save_teacher_progress(ledger, path)


def _presence_conditions(phase, maximum):
    if maximum > 256:
        raise ValueError("presence curriculum window is limited to 256 interactions")
    if phase == "C0":
        return [True] * maximum
    if phase == "C1":
        # Covers ++, +-, --, and -+ adjacent transitions.
        prefix = [True, True, False, False, True]
        if maximum < len(prefix):
            raise ValueError("C1 requires at least five interactions to cover all transitions")
        tail = [True, False, True, False]
        return (prefix + (tail * ((maximum - len(prefix) + len(tail) - 1) // len(tail))))[:maximum]
    raise ValueError("presence curriculum phase must be C0 or C1")


def _presence_expected_read(has_input):
    return 1.0 if has_input else -1.0


def _presence_byte_table(payloads, maximum, *, allow_empty=True):
    """Copy a finite table of exact CharacterOrgan byte payloads."""
    if (type(maximum) is not int or not 1 <= maximum <= 256
            or not isinstance(payloads, list) or len(payloads) != maximum):
        raise ValueError("presence payload table must match a 1..256 interaction window")
    for payload in payloads:
        if (not isinstance(payload, list) or len(payload) > 1
                or not allow_empty and not payload
                or any(type(byte) is not int or not 0 <= byte <= 255 for byte in payload)):
            raise ValueError("presence payloads require exact single-byte lists")
    return copy.deepcopy(payloads)


def _presence_payloads(phase, maximum, payloads=None):
    """Use the default schedule unless an exact C1 input table is supplied."""
    conditions = _presence_conditions(phase, maximum)
    table = ([[65] if condition else [] for condition in conditions]
             if payloads is None else payloads)
    table = _presence_byte_table(table, maximum, allow_empty=phase == "C1")
    return table


def _presence_expected_observations(payload):
    byte = payload[0] if payload else 0
    return {**{f"read.bit.{bit}": 1.0 if byte & (1 << bit) else -1.0
               for bit in range(8)}, "read.present": _presence_expected_read(bool(payload))}


def _presence_lesson(course, index):
    return f"presence.{course['run_id']}.{course['phase']}.{index}"


def presence_model(runtime, course):
    """Finite external teacher law; the same kernel supplies actual calls.

    Each identity is compared as complete text, then encoded as index+1. Zero
    denotes a foreign ID. Pending wins; the feedback index is step-start-1.
    No program here chooses or supplies a Core action.
    """
    n = course["max_interactions"]
    payloads = _presence_payloads(course["phase"], n, course.get("payloads"))
    inputs = {
        "step": {"path": ["r", "step"]},
        "pending": {"path": ["r", "pending"], "equals": True},
        "ungraded": {"path": ["r", "ungraded"], "default": [], "length": True},
        "record_step": {"path": ["r", "ungraded", 0, "step"], "default": -1},
        "read": {"path": ["r", "ungraded", 0, "context", "observations", "read.present"]},
        "action": {"path": ["r", "ungraded", 0, "context", "actions", "write.present"]},
        "comparison_action": {"path": ["r", "ungraded", 0, "comparison_actions", "write.present"]},
        "comparison_size": {"path": ["r", "ungraded", 0, "comparison_actions"],
                            "default": {}, "length": True},
        "queue": {"path": ["r", "port", "queue"], "length": True},
        "cursor": {"path": ["r", "port", "cursor"]},
        "initial_lesson": {"path": ["r", "lesson_id"], "equals": course["start_lesson_id"]},
        "budget": {"path": ["r", "budget"]},
    }
    # 7*N straight-line identity instructions, followed by bounded routing.
    code = [["const", 0, 0], ["const", 1, 1], ["const", 2, n],
            ["const", 3, course["start_step"]], ["input", 4, "step"],
            ["sub", 5, 4, 3], ["emit", "index", 5],
            ["sub", 6, 5, 1], ["emit", "previous", 6],
            ["const", 7, 0], ["const", 8, 0],
            ["input", 21, "budget"], ["const", 22, course.get("budget_floor", "0")],
            ["sub", 21, 21, 22], ["emit", "remaining", 21]]
    for i in range(n):
        for name, path in (("lesson", ["r", "lesson_id"]),
                           ("record", ["r", "ungraded", 0, "lesson_id"])):
            inputs[f"{name}.{i}"] = {"path": path, "equals": _presence_lesson(course, i)}
        code += [["const", 9, i + 1], ["input", 10, f"lesson.{i}"],
                 ["mul", 10, 10, 9], ["add", 7, 7, 10],
                 ["input", 10, f"record.{i}"], ["mul", 10, 10, 9],
                 ["add", 8, 8, 10]]
    # Labelled assembly keeps the finite branch priority explicit.
    labels, jumps = {}, []
    def label(name):
        labels[name] = len(code)
    def jump(register, name):
        jumps.append((len(code), name)); code.append(["jz", register, 0])
    def route(value):
        code.extend([["const", 20, value], ["emit", "route", 20], ["halt"]])
    code += [["input", 10, "pending"]]
    jump(10, "normal"); route(3)
    label("normal")
    code += [["lt", 10, 5, 0]]
    jump(10, "lower_ok"); route(5)
    label("lower_ok")
    code += [["lt", 10, 2, 5]]
    jump(10, "upper_ok"); route(5)
    label("upper_ok")
    code += [["input", 11, "ungraded"], ["eq", 10, 11, 0]]
    jump(10, "feedback")
    code += [["eq", 10, 5, 2]]
    jump(10, "not_end"); route(4)
    label("not_end")
    code += [["add", 12, 5, 1], ["eq", 10, 7, 12]]
    jump(10, "receive"); route(1)
    label("receive")
    code += [["eq", 10, 5, 0]]
    jump(10, "previous_lesson")
    code += [["input", 10, "initial_lesson"]]
    jump(10, "invalid"); jump(0, "empty_queue")
    label("previous_lesson")
    code += [["eq", 10, 7, 5]]
    jump(10, "invalid")
    label("empty_queue")
    code += [["input", 12, "queue"], ["input", 13, "cursor"], ["eq", 10, 12, 13]]
    jump(10, "invalid"); route(0)
    label("feedback")
    code += [["eq", 10, 11, 1]]
    jump(10, "invalid")
    code += [["lt", 10, 0, 5]]
    jump(10, "invalid")
    code += [["eq", 10, 8, 5]]
    jump(10, "invalid")
    code += [["eq", 10, 7, 8]]
    jump(10, "invalid")
    code += [["input", 12, "record_step"], ["eq", 10, 12, 4]]
    jump(10, "invalid")
    code += ([["const", 12, -1]] if course["phase"] == "C0" else [["input", 12, "read"]])
    code += [["input", 13, "comparison_action"], ["mul", 14, 12, 13],
             ["emit", "comparison_score", 14],
             ["input", 13, "comparison_size"], ["lt", 14, 0, 13],
             ["emit", "has_comparison", 14],
             ["input", 13, "action"], ["mul", 12, 12, 13], ["emit", "score", 12]]
    route(2)
    label("invalid"); route(5)
    for position, destination in jumps:
        code[position][2] = labels[destination]
    point = lambda answer: [{"mass": "1", "answer": answer}]
    lesson = ["$concat", [f"presence.{course['run_id']}.{course['phase']}.", ["$out", "index", "integer"]]]
    previous = ["$concat", [f"presence.{course['run_id']}.{course['phase']}.", ["$out", "previous", "integer"]]]
    feedback = {
        "evaluation_id": ["$concat", ["evaluation.", previous]], "lesson_id": previous,
        "value": ["$out", "score", "number"], "authority": course["authority"], "search": True,
        "trial_feedbacks": course.get("trial_feedbacks", 1),
        "resource_limit": ["$out", "remaining", "text"]}
    calls = {
        "0": {"method": "receive", "args": [], "kwargs": {"payload":
            ["$case", "index", {str(i): value for i, value in enumerate(payloads)}],
            "lesson_id": lesson, "authority": course["authority"]}},
        "1": {"method": "tick", "args": [], "kwargs": {}},
        "2": {"method": "feedback", "args": [], "kwargs": ["$case", "has_comparison", {
            "0": feedback,
            "1": {**feedback, "comparison_value": ["$out", "comparison_score", "number"]}}]},
        "3": {"method": "reconcile_pending", "args": [], "kwargs": {}},
        "4": {"method": "wait", "args": [], "kwargs": {}},
        "5": {"method": "invalid_presence_state", "args": [], "kwargs": {}},
    }
    defaults = {kind: point({"result": None, "event": False, "state": {}})
                for kind in ("observe", "check", "execute", "settle", "query", "receive")}
    defaults["schedule"] = point(calls["5"])
    return {"code": {"program": code, "fuel": len(code), "capacity": 0,
        "adapter": "CharacterOrgan", "view": {"r": ["$ref", ["request"]]},
        "inputs": inputs, "result": point(["$case", "route", calls])},
        "default": defaults, "member": {"kernel": "data-only-causal-port/1",
        "capability": sha256_json(runtime.spec.state_dict())}}


def build_presence_auth_request(runtime, *, run_id, phase, max_interactions,
                                resource_limit=0, grant=0, authority="owner", payloads=None,
                                trial_feedbacks=DEFAULT_TRIAL_FEEDBACKS):
    """Construct, without mutation, the complete finite course authorization."""
    runtime.birth.authorize(authority)
    if not isinstance(run_id, str) or not run_id or len(run_id.encode("utf-8")) > 128:
        raise ValueError("run_id must be a non-empty string of at most 128 UTF-8 bytes")
    if type(max_interactions) is not int or max_interactions < 1:
        raise ValueError("max_interactions must be a positive integer")
    if number(resource_limit) < 0 or number(grant) < 0:
        raise ValueError("resource_limit and grant must be nonnegative")
    if type(trial_feedbacks) is not int or trial_feedbacks < 1:
        raise ValueError("trial_feedbacks must be a positive integer")
    payloads = _presence_payloads(phase, max_interactions, payloads)
    course = {"run_id": run_id, "phase": phase, "max_interactions": max_interactions,
              "conditions": [bool(payload) for payload in payloads],
              "payloads": payloads,
              "authority": authority, "start_step": runtime.core.step_index,
              "trial_feedbacks": trial_feedbacks,
              "budget_floor": str(max(number(0), runtime.remaining_budget + number(grant)
                                      - number(resource_limit))),
              "start_lesson_id": runtime.lesson_id,
              "start_event_count": len(runtime.core.all_events())}
    request_id = f"presence.auth.{run_id}.{phase}"
    resource_grant = ({"grant_id": f"presence/{run_id}/{phase}/grant",
                       "amount": str(number(grant)), "capacities": {}} if number(grant) else None)
    offset = int(resource_grant is not None and resource_grant["grant_id"] not in runtime.grants)
    # authorize_future appends resource? + goal + prior; each lesson appends
    # input.accepted + observation/clock + action.result + evaluation,
    # A failed trial can add one growth event during tick, and feedback can
    # add one outcome/install event: at most six events per interaction.
    start = len(runtime.core.all_events()) + offset + 2
    goal = course_goal(start, runtime.goal.result_channel or GoalSpec.feedback().result_channel,
                       window=6 * max_interactions, count=max_interactions, authority=authority)
    model = presence_model(runtime, course)
    prior = PriorSpec(sha256_json(runtime.spec.state_dict()), model, models=[model], weights=["1"])
    # Three scheduled calls per interaction; this executor's quantum has a
    # 256-opportunity ceiling. It bounds optional proofs, not the course.
    quantum = FutureQuantum(models=1, opportunities=min(256, 3 * max_interactions),
                            branches=24, instructions=32768)
    request = {"schema": 1, **course, "request_id": request_id,
               "resource_limit": str(number(resource_limit)), "resource_grant": resource_grant,
               "grant_event_count": offset,
               "expected_state_digest": runtime.state_digest(),
               "source_manifest": _presence_source_manifest(), "course_source_digest": _presence_source_digest(),
               "goal": goal.state_dict(), "prior": prior.state_dict(), "quantum": quantum.state_dict()}
    request["request_digest"] = sha256_json({"request_id": request_id,
        "expected_state_digest": request["expected_state_digest"], "goal_digest": goal.digest,
        "prior_digest": prior.digest, "quantum": quantum.state_dict(),
        "resource_grant": resource_grant, "authority": authority})
    return request


def submit_presence_auth_request(runtime, request):
    """Persist the exact request before submission; retries reuse its original S."""
    if runtime.checkpoints is None:
        raise RuntimeError("presence authorization requires durable storage")
    _validate_presence_request(runtime, request)
    from mind_seed.schema import canonical_bytes
    runtime.checkpoints.write_artifact("presence_request_" + sha256_json(request), canonical_bytes(request))
    return runtime.authorize_future(PriorSpec(**request["prior"]), FutureQuantum(**request["quantum"]),
        authority=request["authority"], request_id=request["request_id"],
        expected_state_digest=request["expected_state_digest"], goal=GoalSpec(**request["goal"]),
        resource_grant=request["resource_grant"])


def presence_next_call(runtime, request):
    from mind_seed.future import _kernel, _request
    distribution = _kernel(request["prior"]["base"], _request(runtime, "schedule"),
                           {"events": runtime.core.all_events(), "causal": runtime.future["journal"]})
    _require(len(distribution) == 1 and distribution[0][0] == 1, "presence schedule is not deterministic")
    call = distribution[0][1]
    _require(call["method"] != "invalid_presence_state", "invalid presence schedule state")
    return call


def _presence_source_chain(root, progress):
    """Validate explicit repair records without changing the historical contract."""
    path = Path(root) / "presence_source_transitions.json"
    ledger = json.loads(path.read_bytes()) if path.exists() else {"schema": 1, "runs": {}}
    _require(ledger.get("schema") == 1 and isinstance(ledger.get("runs"), dict),
             "invalid presence source transition ledger")
    request = progress["contract"]
    manifest, digest = request["source_manifest"], request["course_source_digest"]
    _require(sha256_json(request) == progress["contract_digest"]
             and digest == sha256_json({"schema": 2, "files": manifest}),
             "presence original source digest mismatch")
    previous = None
    for entry in ledger["runs"].get(progress["run_id"], []):
        content = {key: value for key, value in entry.items() if key != "transition_digest"}
        _require(entry["transition_digest"] == sha256_json(content)
                 and entry["previous_digest"] == previous
                 and entry["run_id"] == progress["run_id"]
                 and entry["contract_digest"] == progress["contract_digest"]
                 and entry["from_manifest"] == manifest and entry["from_digest"] == digest
                 and entry["to_digest"] == sha256_json({"schema": 2, "files": entry["to_manifest"]})
                 and entry["reason"] and entry["authorization"],
                 "invalid presence source transition chain")
        manifest, digest, previous = entry["to_manifest"], entry["to_digest"], entry["transition_digest"]
    return ledger, manifest, digest, previous


def _presence_source_boundary(root, progress):
    from mind_seed.checkpoint import CheckpointStore
    state, meta = CheckpointStore(root).latest()
    return {"state_digest": sha256_json(state),
        "commit_id": meta["commit_id"], "chain_digest": meta["chain_digest"],
        "next_index": progress["next_index"], "current": thaw_json(progress["current"]),
        "settled_prefix_digest": sha256_json(progress["rows"]),
        "starting_budget": progress["starting_budget"], "remaining_budget": state["remaining_budget"]}


def build_presence_source_transition(root, run_id, *, reason, authorization):
    """Read one exact recovery boundary; accepting it requires an explicit run call."""
    progress = _load_presence_progress(root, run_id)
    _require(progress is not None and progress["status"] in ("running", "paused"),
             "presence source transition requires an unfinished existing run")
    _require(isinstance(reason, str) and bool(reason.strip())
             and isinstance(authorization, str) and bool(authorization.strip()),
             "presence source transition requires reason and owner authorization")
    _, manifest, digest, previous = _presence_source_chain(root, progress)
    return {"run_id": run_id, "contract_digest": progress["contract_digest"],
        "previous_digest": previous, "from_manifest": manifest, "from_digest": digest,
        "to_manifest": _presence_source_manifest(), "to_digest": _presence_source_digest(),
        "reason": reason, "authorization": authorization,
        "boundary": _presence_source_boundary(root, progress)}


def _preflight_presence_source(root, run_id, source_transition=None):
    ledger_path = root / "presence_curriculum_progress.json"
    if not ledger_path.exists():
        _require(source_transition is None, "presence source transition requires an existing run")
        return None
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if ledger.get("schema") not in (1, 2) or not isinstance(ledger.get("runs"), dict):
        raise RuntimeError("invalid presence curriculum ledger")
    progress = ledger["runs"].get(run_id)
    if progress is None:
        _require(source_transition is None, "presence source transition requires an existing run")
        return None
    if ledger["schema"] == 2:
        from mind_seed.checkpoint import CheckpointStore
        reference = progress["artifacts"]["contract"]
        raw = CheckpointStore(root).read_artifact(reference["name"], reference["sha256"])
        _require(len(raw) == reference["bytes"], "presence artifact length mismatch")
        progress = {**progress["values"], "contract": json.loads(raw)}
    if (not isinstance(progress, dict)
            or progress.get("schema") != 1
            or progress.get("run_id") != run_id):
        raise RuntimeError("invalid presence curriculum run record")
    contract = progress.get("contract")
    if (not isinstance(contract, dict)
            or sha256_json(contract) != progress.get("contract_digest")):
        raise RuntimeError("invalid presence curriculum contract digest")
    _, manifest, digest, previous = _presence_source_chain(root, progress)
    if source_transition is not None:
        _require(source_transition.get("run_id") == run_id
                 and source_transition.get("contract_digest") == progress["contract_digest"]
                 and source_transition.get("previous_digest") == previous
                 and source_transition.get("from_manifest") == manifest
                 and source_transition.get("from_digest") == digest
                 and source_transition.get("to_manifest") == _presence_source_manifest()
                 and source_transition.get("to_digest") == _presence_source_digest()
                 and source_transition.get("reason") and source_transition.get("authorization")
                 and digest != source_transition["to_digest"],
                 "presence source transition identity or source mismatch")
        logical = _load_presence_progress(root, run_id)
        _require(logical["status"] in ("running", "paused")
                 and source_transition.get("boundary") == _presence_source_boundary(root, logical),
                 "presence source transition boundary mismatch")
    elif digest != _presence_source_digest() or manifest != _presence_source_manifest():
        raise RuntimeError("presence course contract does not match restored subject")
    return contract["source_manifest"]


def _presence_artifact(runtime, label, value):
    from mind_seed.schema import canonical_bytes
    return runtime.checkpoints.write_artifact(
        label + "_" + sha256_json(value), canonical_bytes(value))


def _presence_read_artifact(runtime, reference):
    raw = runtime.checkpoints.read_artifact(reference["name"], reference["sha256"])
    _require(len(raw) == reference["bytes"], "presence artifact length mismatch")
    return json.loads(raw)


def _validate_presence_request(runtime, request, *, source_manifest=None):
    """Validate saved definitions without substituting the advanced live state."""
    goal, prior = GoalSpec(**request["goal"]), PriorSpec(**request["prior"])
    quantum = FutureQuantum(**request["quantum"])
    digest = sha256_json({"request_id": request["request_id"],
        "expected_state_digest": request["expected_state_digest"],
        "goal_digest": goal.digest, "prior_digest": prior.digest,
        "quantum": quantum.state_dict(), "resource_grant": request["resource_grant"],
        "authority": request["authority"]})
    _require(digest == request["request_digest"], "presence request digest mismatch")
    _require(request["request_id"] == f"presence.auth.{request['run_id']}.{request['phase']}",
             "presence request identity mismatch")
    payloads = _presence_payloads(request["phase"], request["max_interactions"], request.get("payloads"))
    _require(request["conditions"] == [bool(payload) for payload in payloads],
             "presence conditions mismatch")
    _require(request.get("payloads") == payloads,
        "presence payload table mismatch")
    _require(type(request.get("trial_feedbacks")) is int and request["trial_feedbacks"] > 0
             and number(request["budget_floor"]) >= 0, "presence growth limits mismatch")
    expected_goal = course_goal(request["start_event_count"] + request["grant_event_count"] + 2,
        goal.result_channel, window=6 * request["max_interactions"],
        count=request["max_interactions"], authority=request["authority"])
    model = presence_model(runtime, request)
    expected_prior = PriorSpec(sha256_json(runtime.spec.state_dict()), model, models=[model], weights=["1"])
    _require(goal == expected_goal and prior.digest == expected_prior.digest,
             "presence finite goal or model definition mismatch")
    expected_source = _presence_source_manifest() if source_manifest is None else source_manifest
    _require(request["source_manifest"] == expected_source,
             "presence course contract does not match restored subject")
    _require(request["course_source_digest"] == sha256_json({"schema": 2, "files": expected_source})
             and type(request["start_step"]) is int and request["start_step"] >= 0
             and type(request["start_event_count"]) is int and request["start_event_count"] >= 0
             and number(request["resource_limit"]) >= 0, "presence original start or limit mismatch")
    grant = request["resource_grant"]
    if grant is None:
        _require(request["grant_event_count"] == 0, "presence implicit resource grant")
    else:
        _require(grant == {"grant_id": f"presence/{request['run_id']}/{request['phase']}/grant",
            "amount": str(number(grant["amount"])), "capacities": {}}
            and number(grant["amount"]) > 0, "presence resource grant definition mismatch")
    _require(quantum.state_dict() == FutureQuantum(models=1,
        opportunities=min(256, 3 * request["max_interactions"]), branches=24,
        instructions=32768).state_dict(), "presence quantum mismatch")
    return goal, prior, quantum


def _verify_presence_authorization(runtime, progress, *, source_manifest=None):
    """Pure request/receipt/goal/prior/source equality; never rebuild an S."""
    request = progress["contract"]
    goal, prior, quantum = _validate_presence_request(runtime, request, source_manifest=source_manifest)
    digest = request["request_digest"]
    events = runtime.core.all_events()
    matches = [e for e in events if e.get("type") == "prior"
               and e.get("payload", {}).get("request_id") == request["request_id"]]
    _require(len(matches) == 1, "presence authorization receipt missing or duplicate")
    receipt = runtime._authorization_receipt_from_event(matches[0]["payload"])
    expected = {"request_id": request["request_id"], "request_digest": digest,
        "authority": request["authority"], "before_state_digest": request["expected_state_digest"],
        "goal_digest": goal.digest, "prior_digest": prior.digest,
        "quantum_digest": sha256_json(quantum.state_dict())}
    _require(all(receipt.get(k) == v for k, v in expected.items()), "presence authorization binding mismatch")
    _require(matches[0]["source"] == matches[0]["provenance"] == request["authority"],
             "presence authorization authority mismatch")
    if progress.get("auth_receipt") is not None:
        _require(progress["auth_receipt"] == receipt, "presence saved authorization receipt mismatch")
    future = runtime.future
    _require(future is not None and runtime.goal.digest == goal.digest
             and runtime.goal_epoch == receipt["goal_epoch"]
             and PriorSpec(**future["prior"]).digest == prior.digest
             and future["quantum"] == quantum.state_dict()
             and future["authority"] == request["authority"],
             "presence authorization live course binding mismatch")
    _require(receipt["anchor"] + 1 == goal.history["definition"]["start"]
             and future["anchor"] == receipt["anchor"]
             and future["anchor_digest"] == receipt["anchor_digest"]
             and sha256_json(events[:receipt["anchor"]]) == receipt["anchor_digest"],
             "presence authorization anchor mismatch")
    artifact = runtime.checkpoints.read_artifact("presence_request_" + sha256_json(request), sha256_json(request))
    _require(json.loads(artifact) == request, "presence original request artifact mismatch")
    return receipt


def _presence_probe(runtime, current):
    """Capture the real feedback endpoint after sensory learning has settled."""
    core, context = runtime.core, current["saved_context"]
    channel = runtime.goal.result_channel
    before = _presence_projection(runtime)
    y = core._predict(context["actions"], context)[channel]
    w = core.action_effects[channel]["write.present"]
    v = list(core.conditional_effects[channel]["write.present"])
    h = context["states"]
    probe = {"state_digest": runtime.state_digest(), "core_digest": core.state_digest(),
        "context_digest": sha256_json(context), "before": before,
        "parameter_digest": sha256_json(before), "eta": core.config.learning_rate,
        "y": y, "r": current["feedback"], "a": current["actual_action"],
        "w": w, "v": v, "B": w + sum(x * z for x, z in zip(v, h)),
        "channel": channel, "weight_limit": core.config.weight_limit,
        "formula": "default-gradient" if core.learning_program is None
            and "prediction" not in core.rules else "custom-not-applicable"}
    if probe["formula"] == "default-gradient":
        delta = probe["r"] - y
        feature_norm = ((1.0 + sum(x * x for x in h))
                        * (1.0 + sum(x * x for x in context["actions"].values()))
                        + sum(x * x for x in context["observations"].values()))
        rate = probe["eta"] / feature_norm
        raw = [w + rate * delta * probe["a"]] + [
            x + rate * delta * probe["a"] * z for x, z in zip(v, h)]
        clipped = [core._weight(x) for x in raw]
        probe.update(delta=delta, feature_norm=feature_norm, step_size=rate,
            gradient_contract="tanh-cross-entropy/feature-norm", expected_coordinates=clipped,
            clipped_coordinates=sum(x != z for x, z in zip(raw, clipped)),
            expected_delta_B=clipped[0] + sum(x * z for x, z in zip(clipped[1:], h)) - probe["B"])
    return probe


def _presence_measure_update(runtime, current):
    probe = current.get("probe")
    if probe is None:
        return {"status": "historical-pre-feedback-probe-missing",
                "evaluation_id": current["evaluation_id"]}
    after = _presence_projection(runtime)
    events = runtime.core._history_view()
    reverted = (len(events) >= 2 and events[-1]["type"] == "growth"
                and events[-1]["payload"]["status"] == "TRIAL_REVERTED"
                and events[-2]["type"] == "evaluation"
                and events[-2]["payload"].get("evaluation_id") == current["evaluation_id"])
    if reverted or any(probe["before"][key] != after[key] for key in
           ("rewrite_count", "parameter_layout", "node_programs_digest", "rules_digest",
            "learning_program_digest", "config_digest")):
        return {"status": "structural-rewrite", "after": after,
            "evaluation_id": current["evaluation_id"],
            "evaluation_digest": sha256_json(runtime.evaluations[current["evaluation_id"]]),
            "state_digest": runtime.state_digest()}
    _require(probe["before"]["parameter_layout"] == after["parameter_layout"]
             and probe["before"]["node_programs_digest"] == after["node_programs_digest"],
             "presence feedback parameter structure changed")
    channel, h = probe["channel"], current["saved_context"]["states"]
    coords = [runtime.core.action_effects[channel]["write.present"],
              *runtime.core.conditional_effects[channel]["write.present"]]
    delta_b = coords[0] + sum(x * z for x, z in zip(coords[1:], h)) - probe["B"]
    if probe["formula"] == "default-gradient":
        _require(coords == probe["expected_coordinates"] and delta_b == probe["expected_delta_B"],
                 "presence feedback coordinates differ from actual gradient probe")
    return {"status": "measured", "formula": probe["formula"],
        "after": after, "parameter_delta": [b - a for a, b in
            zip(probe["before"]["parameters"], after["parameters"])],
        "actual_coordinates": coords, "actual_delta_B": delta_b,
        "clipped_coordinates": probe.get("clipped_coordinates"),
        "evaluation_id": current["evaluation_id"],
        "evaluation_digest": sha256_json(runtime.evaluations[current["evaluation_id"]]),
        "state_digest": runtime.state_digest()}


def _validate_presence_progress(runtime, progress, *, prefix=None):
    """Reconcile the whole prefix, or its new rows after an owned prefix check.

    The optional prefix exists only in one invocation. Frozen events, rows and
    settled receipts bind it by content, including after event archive packing;
    neither a persisted flag nor a matching count can authorize skipping data.
    """
    from mind_seed.schema import freeze_json
    request = progress["contract"]
    payloads = _presence_payloads(request["phase"], request["max_interactions"], request["payloads"])
    n, index = request["max_interactions"], progress.get("next_index")
    rows, current = progress.get("rows"), progress.get("current")
    _require(type(index) is int and 0 <= index <= n and isinstance(rows, list)
             and len(rows) == index, "presence rows must be a complete continuous prefix")
    _require(progress.get("status") in ("authorizing", "running", "paused", "completed"),
             "invalid presence progress status")
    _require(progress["status"] != "completed" or (index == n and current is None),
             "presence completed marker has unsettled lessons")
    if current is not None:
        _require(index < n and isinstance(current, dict) and current.get("index") == index
                 and current.get("stage") in ("receive", "tick", "feedback"),
                 "invalid presence current index or stage")
    start = request["goal"]["history"]["definition"]["start"]
    events = runtime.core._history_view()
    first = 0
    incremental = bool(prefix)
    if incremental:
        first = len(prefix["rows"])
        _require(index >= first and progress["contract"] == prefix["contract"]
                 and progress["auth_receipt"] == prefix["auth_receipt"],
                 "presence verified prefix contract changed")
        _require(len(events) >= len(prefix["events"])
                 and all(old is new or old == new
                         for old, new in zip(prefix["events"], events))
                 and all(old is new or old == new
                         for old, new in zip(prefix["rows"], rows)),
                 "presence verified historical prefix changed")
        _require(all(runtime.records.get(key) is value or runtime.records.get(key) == value
                     for key, value in prefix["records"].items())
                 and all(runtime.evaluations.get(key) is value or runtime.evaluations.get(key) == value
                         for key, value in prefix["evaluations"].items()),
                 "presence verified settled receipt changed")
    cut = len(prefix["events"]) if incremental else start
    completed_cut = cut
    expected_events = list(events[start:cut])
    def append_event(event):
        # Trial failures can occur while accepting input, computing an action,
        # or learning its result. Keep those actual events in their real order.
        pos = start + len(expected_events)
        while pos < len(events) and events[pos]["type"] == "growth" and events[pos] != event:
            growth = events[pos]
            _require(growth["source"] == growth["provenance"] == "core"
                     and growth["payload"]["certified"] is False,
                     "presence trial event binding mismatch")
            expected_events.append(growth)
            pos += 1
        expected_events.append(event)
    seen = {row["command_id"] for row in rows[:first]}
    allowed = {row["lesson_id"] for row in rows[:first]}
    repaired = thaw_json(current)
    inputs_by_lesson, actions_by_command, evaluations_by_id = {}, {}, {}
    for pos, event in enumerate(events[cut:] if incremental else events,
                                start=cut if incremental else 0):
        payload = event["payload"]
        if event["type"] == "input.accepted":
            inputs_by_lesson.setdefault(payload.get("lesson_id"), []).append(event)
        elif event["type"] == "action.result":
            actions_by_command.setdefault(payload.get("command_id"), []).append((pos, event))
        elif event["type"] == "evaluation":
            evaluations_by_id.setdefault(payload.get("evaluation_id"), []).append((pos, event))
    for i, saved in enumerate(rows[first:] + ([current] if current is not None else []), start=first):
        complete = i < index
        lesson = _presence_lesson(request, i)
        evaluation = "evaluation." + lesson
        _require(type(saved.get("index")) is int and saved["index"] == i
                 and saved.get("lesson_id") == lesson and saved.get("evaluation_id") == evaluation,
                 "presence lesson identity or index mismatch")
        allowed.add(lesson)
        inputs = inputs_by_lesson.get(lesson, [])
        commands = runtime.lesson_command_ids(lesson)
        _require(len(commands) <= 1, "presence lesson has multiple actual actions")
        if not inputs:
            _require(not complete and saved["stage"] == "receive" and not commands
                     and evaluation not in runtime.evaluations, "presence lesson input receipt count mismatch")
            continue
        _require(len(inputs) == 1, "presence lesson input receipt count mismatch")
        input_event = inputs[0]
        _require(input_event["source"] == input_event["provenance"] == request["authority"]
                 and isinstance(input_event["payload"]["payload"], list)
                 and all(type(byte) is int for byte in input_event["payload"]["payload"])
                 and input_event["payload"]["payload"] == payloads[i],
                 "presence lesson input receipt mismatch")
        append_event(input_event)
        if not commands:
            _require(not complete and saved["stage"] in ("receive", "tick")
                     and evaluation not in runtime.evaluations, "presence missing actual-action record")
            repaired["stage"] = "tick"
            continue
        command = commands[0]
        _require(command not in seen and saved.get("command_id", command) == command,
                 "presence duplicate or conflicting command identity")
        seen.add(command)
        record = runtime.records[command]
        actions = actions_by_command.get(command, [])
        _require(len(actions) == 1, "presence lesson action receipt count mismatch")
        pos, action_event = actions[0]
        context = saved.get("saved_context")
        if context is None:
            context = record.get("original_context", record.get("context"))
        _require(isinstance(context, dict), "presence historical saved action context missing")
        obs, action_map = context["observations"], context["actions"]
        _require(all(obs.get(key) == value for key, value in
                     _presence_expected_observations(payloads[i]).items()),
                 "presence saved observation differs from planned condition or byte")
        ap = action_event["payload"]
        result = ap.get("result", {}).get("value")
        goal_digest = GoalSpec(**request["goal"]).digest
        _require(record["step"] == request["start_step"] + i + 1
                 and record["lesson_id"] == lesson and record["goal_digest"] == goal_digest
                 and record["goal_epoch"] == progress["auth_receipt"]["goal_epoch"]
                 and record["goal_channel"] == runtime.goal.result_channel
                 and action_event["source"] == action_event["provenance"] == runtime.spec.organ_id
                 and ap.get("lesson_id") == lesson and ap.get("actions") == action_map
                 and ap.get("result_type") == "clock" and isinstance(result, dict),
                 "presence lesson action binding mismatch")
        context_digest = sha256_json(context)
        transition = sha256_json({"inputs": obs, "actions": action_map, "outputs": result})
        if record.get("context") is not None:
            _require(record.get("original_context", record["context"]) == context and record["result"] == result,
                     "presence ungraded context binding mismatch")
        else:
            _require(record.get("context_digest") == context_digest
                     and record.get("transition_digest") == transition, "presence compacted context binding mismatch")
        observation_pos = pos - 1
        if events[observation_pos]["type"] == "growth":
            observation_pos -= 1
        observation = events[observation_pos]
        trial_events = events[observation_pos + 1:pos]
        _require(all(e["type"] == "growth" and e["source"] == e["provenance"] == "core"
                     and e["payload"]["certified"] is False for e in trial_events),
                 "presence trial event binding mismatch")
        _require(observation["type"] == ("observation" if request["conditions"][i] else "clock")
                 and observation["source"] == observation["provenance"] == runtime.spec.organ_id
                 and observation["payload"].get("value") == obs, "presence observation receipt mismatch")
        append_event(observation)
        append_event(action_event)
        target = -1.0 if request["phase"] == "C0" else obs["read.present"]
        actual = action_map["write.present"]
        bound = {"index": i, "lesson_id": lesson, "evaluation_id": evaluation,
            "payload": copy.deepcopy(payloads[i]),
            "command_id": command, "condition": "input" if request["conditions"][i] else "empty",
            "target": target, "actual_action": actual, "feedback": target * actual,
            "saved_context": context, "saved_context_digest": context_digest,
            "saved_observations": obs, "saved_actions": action_map,
            "transition_digest": transition, "action_result_digest": sha256_json(ap)}
        if "comparison_actions" in record:
            bound["comparison_actions"] = thaw_json(record["comparison_actions"])
            bound["comparison_feedback"] = target * record["comparison_actions"]["write.present"]
        for key, value in bound.items():
            _require((not complete and key not in saved) or saved.get(key) == value,
                     f"presence saved {key} binding mismatch")
        if saved.get("probe") is not None:
            probe = saved["probe"]
            if not incremental:
                _require(_presence_read_artifact(runtime, saved["probe_artifact"]) == probe,
                         "presence original probe artifact mismatch")
            _require(probe["context_digest"] == context_digest
                     and probe["r"] == target * actual and probe["a"] == actual
                     and probe["parameter_digest"] == sha256_json(probe["before"]),
                     "presence feedback probe binding mismatch")
        receipts = evaluations_by_id.get(evaluation, [])
        if evaluation in runtime.evaluations:
            ev = runtime.evaluations[evaluation]
            expected = {"value": target * actual, "authority": request["authority"],
                "goal_digest": goal_digest, "lesson_id": lesson,
                "command_ids": [command], "command_ids_digest": sha256_json([command]),
                "command_id": command}
            if "comparison_feedback" in bound:
                expected["comparison_value"] = bound["comparison_feedback"]
            ep = {k: v for k, v in expected.items() if k != "command_ids"}
            ep.update(evaluation_id=evaluation, command_count=1)
            _require(len(receipts) == 1, "presence lesson evaluation binding mismatch")
            eval_pos, eval_event = receipts[0]
            ep["experience"] = eval_event["payload"]["experience"]
            _require(isinstance(ep["experience"], list) and len(ep["experience"]) == 1,
                     "presence evaluation experience receipt mismatch")
            _require(ev == expected and eval_event["payload"] == ep
                     and eval_event["source"] == eval_event["provenance"] == request["authority"]
                     and record["evaluation"] == evaluation, "presence lesson evaluation binding mismatch")
            append_event(eval_event)
            # One feedback may append one growth outcome; strict rewrite
            # events remain readable in their original historical contracts.
            if eval_pos + 1 < len(events) and events[eval_pos + 1]["type"] in ("growth", "rewrite", "rewrite.rejected"):
                expected_events.append(events[eval_pos + 1])
            if complete:
                completed_cut = start + len(expected_events)
            if not complete:
                repaired.update(copy.deepcopy(bound), stage="feedback")
                repaired["measurement"] = _presence_measure_update(runtime, repaired)
            elif saved.get("measurement", {}).get("status") in ("measured", "structural-rewrite"):
                _require(saved["measurement"]["evaluation_digest"] == sha256_json(ev),
                         "presence measurement evaluation binding mismatch")
                if not incremental:
                    _require(_presence_read_artifact(runtime, saved["measurement_artifact"]) == saved["measurement"],
                             "presence original measurement artifact mismatch")
        else:
            _require(not complete and not receipts and record["evaluation"] is None,
                     "completed presence lesson has no evaluation")
            repaired.update(copy.deepcopy(bound), stage="feedback")
    _require(events[start:] == expected_events, "presence history is not the complete course prefix")
    _require(not any(r["lesson_id"] not in allowed for r in runtime.records.values()
                     if r.get("evaluation") is None), "presence foreign ungraded action")
    if runtime.pending_effect is not None:
        _require(current is not None and repaired["stage"] == "tick"
                 and runtime.pending_effect["lesson_id"] == current["lesson_id"],
                 "pending external effect differs from saved course identity")
    done_actions = len(seen)
    _require(runtime.core.step_index == request["start_step"] + done_actions,
             "presence step differs from actual actions")
    if prefix is not None:
        prefix.update(contract=freeze_json(request), auth_receipt=freeze_json(progress["auth_receipt"]),
            rows=tuple(freeze_json(row) for row in rows), events=tuple(events[:completed_cut]),
            records={row["command_id"]: freeze_json(runtime.records[row["command_id"]]) for row in rows},
            evaluations={row["evaluation_id"]: freeze_json(runtime.evaluations[row["evaluation_id"]]) for row in rows})
    return repaired


def _presence_result(runtime, progress, status, reason):
    after = _presence_change_snapshot(runtime)
    # Explicit public fields: never copy a saved result into a new result.
    result = {k: copy.deepcopy(progress.get(k)) for k in (
        "schema", "run_id", "phase", "max_interactions", "resource_limit", "authority",
        "contract_digest", "auth_receipt", "before", "next_index", "rows", "current",
        "starting_budget", "training_start", "training_end")}
    result.update(status=status, stop_reason=reason, after=after,
        change=_presence_diff(progress["before"], after),
        spent=str(number(progress["starting_budget"]) - runtime.remaining_budget))
    return result


def run_presence_curriculum(root, *, phase, max_interactions, resource_limit=0,
                            run_id, authority="owner", grant=0, payloads=None,
                            trial_feedbacks=DEFAULT_TRIAL_FEEDBACKS, source_transition=None):
    """Authorize and settle a finite course; never repeat a durable action."""
    if type(max_interactions) is not int or max_interactions < 1:
        raise ValueError("max_interactions must be a positive integer")
    payloads = _presence_payloads(phase, max_interactions, payloads)
    if not isinstance(run_id, str) or not run_id or len(run_id.encode("utf-8")) > 128:
        raise ValueError("invalid presence run_id")
    if number(resource_limit) < 0 or number(grant) < 0:
        raise ValueError("resource_limit and grant must be nonnegative")
    root = Path(root).resolve()
    if not root.is_dir() or not any(root.glob("checkpoint_*.json")):
        raise RuntimeError("existing subject checkpoint required")
    source_manifest = _preflight_presence_source(root, run_id, source_transition)
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
    if not runtime.restore_latest():
        raise RuntimeError("existing subject required")
    runtime.birth.authorize(authority)
    from mind_seed.schema import freeze_json
    path = root / "presence_curriculum_progress.json"
    progress = _load_presence_progress(root, run_id)
    _require(runtime.decision is None and runtime.contract is None
             and (progress is not None or ((runtime.rewrite_due is None
                   or runtime.growth_trial is not None)
                  and (runtime.rewrite_status or {}).get("status") != "CANDIDATE_PENDING")),
             "presence curriculum requires no pending decision, contract, or rewrite")
    if progress is None:
        ledger = json.loads(path.read_bytes()) if path.exists() else {"schema": 2, "runs": {}}
        _require(all((p if ledger["schema"] == 1 else p["values"])["status"] == "completed"
                     for p in ledger["runs"].values()),
                 "unfinished presence curriculum run")
        _require(not any(str(e.get("payload", {}).get("lesson_id", "")).startswith(f"presence.{run_id}.")
                         or e.get("payload", {}).get("request_id", "").startswith(f"presence.auth.{run_id}.")
                         for e in runtime.core.all_events()),
                 "presence run_id already has durable course events")
        _require(runtime.pending_effect is None, "pending external effect has no presence course identity")
        _require(len(runtime.organ.queue) == runtime.organ.cursor, "presence curriculum requires an empty input queue")
        _require(all(r.get("evaluation") is not None for r in runtime.records.values()),
                 "presence curriculum requires all prior actions settled")
        request = build_presence_auth_request(runtime, run_id=run_id, phase=phase,
            max_interactions=max_interactions, resource_limit=resource_limit, grant=grant,
            authority=authority, payloads=payloads, trial_feedbacks=trial_feedbacks)
        progress = _PresenceProgress({"schema": 1, "run_id": run_id, "phase": phase, "max_interactions": max_interactions,
            "resource_limit": str(number(resource_limit)), "authority": authority,
            "contract": request, "contract_digest": sha256_json(request),
            "status": "authorizing", "next_index": 0, "rows": [], "current": None})
        _save_presence_progress(progress, root)
    request = progress["contract"]
    _require(all(request[k] == v for k, v in {"phase": phase, "run_id": run_id,
        "max_interactions": max_interactions, "authority": authority,
        "resource_limit": str(number(resource_limit))}.items())
        and request["trial_feedbacks"] == trial_feedbacks
        and request["payloads"] == payloads
        and number((request.get("resource_grant") or {}).get("amount", 0)) == number(grant),
        "presence curriculum parameters differ from saved run")
    # Only the unstarted authorization stage submits. All later reads are pure.
    if progress["status"] == "authorizing":
        _require(progress["next_index"] == 0 and progress["rows"] == [] and progress["current"] is None,
                 "presence authorization has course progress")
        raw = submit_presence_auth_request(runtime, request)
        receipt = _verify_presence_authorization(runtime, progress, source_manifest=source_manifest)
        progress["auth_receipt"] = receipt
        progress.setdefault("authorization_result", raw)
        _save_presence_progress(progress, root)
        _require(runtime.core.step_index == request["start_step"]
                 and len(runtime.core.all_events()) == request["goal"]["history"]["definition"]["start"],
                 "presence missing original training start")
        progress.update(training_start=_presence_artifact(runtime, "presence_start", runtime.state_dict()),
            before=_presence_change_snapshot(runtime), starting_budget=str(runtime.remaining_budget), status="running")
        _save_presence_progress(progress, root)
    _verify_presence_authorization(runtime, progress, source_manifest=source_manifest)
    progress["rows"] = [freeze_json(row) for row in progress["rows"]]
    prefix = {}
    current = _validate_presence_progress(runtime, progress, prefix=prefix)
    start_state = _presence_read_artifact(runtime, progress["training_start"])
    _require(start_state["core"]["step_index"] == request["start_step"]
             and start_state["remaining_budget"] == progress["starting_budget"]
             and start_state["goal"] == request["goal"]
             and start_state["future"]["prior"] == request["prior"]
             and start_state["future"]["journal"] == [], "presence training start binding mismatch")
    if not runtime.core.all_events()[request["goal"]["history"]["definition"]["start"]:]:
        _require(runtime.core.state_dict() == start_state["core"],
                 "presence course start Core digest does not match restored subject")
    if source_transition is not None:
        _require(runtime.state_digest() == source_transition["boundary"]["state_digest"],
                 "presence source transition restored state mismatch")
        chain, _, _, _ = _presence_source_chain(root, progress)
        entry = copy.deepcopy(source_transition)
        entry["transition_digest"] = sha256_json(entry)
        chain["runs"].setdefault(run_id, []).append(entry)
        _save_teacher_progress(chain, root / "presence_source_transitions.json")
    if progress["status"] == "completed":
        _require(_presence_read_artifact(runtime, progress["training_end"]) == runtime.state_dict(),
                 "presence completed state differs from saved endpoint")
        expected = _presence_result(runtime, progress, "completed", "course_window_exhausted")
        _require(progress.get("result") in (None, expected), "presence final result mismatch")
        if progress.get("result") is None:
            progress["result"] = expected
            _save_presence_progress(progress, root)
        return thaw_json(expected)
    progress["current"] = current
    def finish(status, reason):
        _validate_presence_progress(runtime, progress)
        progress.update(status=status, stop_reason=reason)
        progress["result"] = _presence_result(runtime, progress, status, reason)
        _save_presence_progress(progress, root)
        return thaw_json(progress["result"])
    while progress["next_index"] < max_interactions:
        if progress["current"] is None:
            i = progress["next_index"]
            lesson = _presence_lesson(request, i)
            progress["current"] = {"index": i, "lesson_id": lesson,
                "evaluation_id": "evaluation." + lesson, "stage": "receive"}
            _save_presence_progress(progress, root)
        current = progress["current"]
        if current["evaluation_id"] in runtime.evaluations:
            # Continue only the durable work belonging to this evaluation.
            pending = runtime.rewrite_status or {}
            if runtime.rewrite_due is not None or pending.get("status") == "CANDIDATE_PENDING":
                _require(runtime.rewrite_due is None or runtime.rewrite_due["evaluation_id"]
                         == current["evaluation_id"], "presence pending rewrite evaluation mismatch")
                if pending.get("status") == "CANDIDATE_PENDING":
                    need = runtime._future_search_reserve() - number(runtime.core.config.tick_cost)
                    spent = number(progress["starting_budget"]) - runtime.remaining_budget
                    if spent + need > number(resource_limit) or runtime.remaining_budget < need:
                        return finish("paused", "resource_limit")
                runtime._resume_rewrite()
            # The evaluation is durable: never apply its gradient twice.
            current["measurement"] = _presence_measure_update(runtime, current)
            current["measurement_artifact"] = _presence_artifact(runtime,
                "presence_measurement", current["measurement"])
            row = {k: copy.deepcopy(v) for k, v in current.items() if k != "stage"}
            progress["rows"].append(freeze_json(row))
            progress["next_index"] += 1
            progress["current"] = None
            _validate_presence_progress(runtime, progress, prefix=prefix)
            _save_presence_progress(progress, root)
            continue
        call = presence_next_call(runtime, request)
        method = call["method"]
        _require(method in ("receive", "tick", "feedback", "reconcile_pending"),
                 "presence schedule ended before settlement")
        spent = number(progress["starting_budget"]) - runtime.remaining_budget
        cost = number(runtime.core.config.tick_cost)
        comparison = runtime.growth_comparison_cost()
        need = cost + comparison if method == "feedback" else (2 * (cost + comparison)
            + len(runtime.core.action_channels) * number(runtime.core.config.action_cost)
            + (comparison if method == "receive" else 0))
        if method != "reconcile_pending" and (spent + need > number(resource_limit)
                                                or runtime.remaining_budget < need):
            return finish("paused", "resource_limit")
        if method == "feedback":
            if current.get("probe") is None:
                current["probe"] = _presence_probe(runtime, current)
                current["probe_artifact"] = _presence_artifact(runtime, "presence_probe", current["probe"])
                current["feedback_prediction"] = {runtime.goal.result_channel: current["probe"]["y"]}
                _save_presence_progress(progress, root)
            else:
                actual_probe = _presence_probe(runtime, current)
                _require(all(value == actual_probe[key] for key, value in current["probe"].items()
                             if key != "state_digest"),
                         "presence pre-feedback probe no longer matches actual endpoint")
        outcome = getattr(runtime, method)(*call["args"], **call["kwargs"])
        if method == "reconcile_pending" and outcome["status"] == "UNRESOLVED":
            return finish("paused", "unresolved_pending")
        # Verify only the new lesson after binding the owned immutable prefix.
        repaired = _validate_presence_progress(runtime, progress, prefix=prefix)
        progress["current"] = repaired
        progress["status"] = "running"
        _save_presence_progress(progress, root)
    progress["training_end"] = _presence_artifact(runtime, "presence_end", runtime.state_dict())
    return finish("completed", "course_window_exhausted")


def _presence_measurement_derivation(state):
    """Archive first, then detach active inference and structural trial work."""
    _require(state["goal"]["kind"] == "feedback"
             and all(state.get(key) is None for key in
                     ("decision", "contract", "rewrite_due", "pending_effect", "halted"))
             and not state["core"].get("pending")
             and isinstance(state.get("future"), dict),
             "presence evaluation derivation requires inactive selection/search and settled I/O")
    # The evaluator observes the current Core with parameters frozen. Its
    # archived trial is not advanced or settled using unscored test samples.
    return {key: copy.deepcopy(value) for key, value in state.items()
            if key not in ("future", "growth_trial")}


def _presence_measurement_read(root, reference):
    name = reference["name"]
    _require(isinstance(name, str) and Path(name).name == name,
             "invalid presence measurement artifact path")
    raw = (Path(root) / "artifacts" / name).read_bytes()
    _require(len(raw) == reference["bytes"]
             and hashlib.sha256(raw).hexdigest() == reference["sha256"],
             "presence measurement artifact integrity mismatch")
    return json.loads(raw)


def _presence_measurement_install(store, source):
    """Preserve source artifacts before installing the single allowed derivation."""
    from mind_seed.schema import canonical_bytes
    derived = _presence_measurement_derivation(source)
    references = {}
    for key, label, value in (("source_state", "source", source),
                              ("source_future", "future", source["future"]),
                              ("derived_state", "derived", derived)):
        references[key] = store.write_artifact(
            "measurement_" + label + "_" + sha256_json(value), canonical_bytes(value))
    store.save(derived, derived["sequence"])
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=store.root)
    _require(runtime.restore_latest() and runtime.organ.sink is None
             and runtime.state_dict() == derived, "presence evaluator restore failed")
    return runtime, references


def _presence_measurement_authorization(runtime, progress, original):
    """Check historical authorization against its own immutable source contract."""
    request = progress["contract"]
    goal, prior = GoalSpec(**request["goal"]), PriorSpec(**request["prior"])
    quantum = FutureQuantum(**request["quantum"])
    digest = sha256_json({"request_id": request["request_id"],
        "expected_state_digest": request["expected_state_digest"],
        "goal_digest": goal.digest, "prior_digest": prior.digest,
        "quantum": quantum.state_dict(), "resource_grant": request["resource_grant"],
        "authority": request["authority"]})
    _require(request["request_digest"] == digest, "presence request digest mismatch")
    events = runtime.core.all_events()
    matches = [event for event in events if event["type"] == "prior"
               and event["payload"].get("request_id") == request["request_id"]]
    _require(len(matches) == 1, "presence authorization receipt missing or duplicate")
    event = matches[0]
    receipt = runtime._authorization_receipt_from_event(event["payload"])
    expected = {"request_id": request["request_id"], "request_digest": digest,
        "authority": request["authority"], "before_state_digest": request["expected_state_digest"],
        "goal_digest": goal.digest, "prior_digest": prior.digest,
        "quantum_digest": sha256_json(quantum.state_dict())}
    future = original["future"]
    _require(all(receipt.get(key) == value for key, value in expected.items())
             and progress["auth_receipt"] == receipt
             and event["source"] == event["provenance"] == request["authority"]
             and runtime.goal == goal and runtime.goal_epoch == receipt["goal_epoch"]
             and future["prior"] == request["prior"]
             and future["quantum"] == quantum.state_dict()
             and future["authority"] == request["authority"]
             and future["anchor"] == receipt["anchor"]
             and future["anchor_digest"] == receipt["anchor_digest"]
             and sha256_json(events[:receipt["anchor"]]) == receipt["anchor_digest"],
             "presence measurement authorization binding mismatch")


def _presence_measurement_prefix(runtime, origin, old_events, table, label, request):
    """Reconcile only committed evaluation inputs/actions, without running them."""
    events = runtime.core._history_view()
    _require(events[:len(old_events)] == old_events,
             "presence evaluator changed the training event prefix")
    _require(runtime.evaluations == origin["evaluations"]
             and all(runtime.records.get(key) == record for key, record in origin["records"].items()),
             "presence evaluator changed training records or submitted feedback")
    new_records = {key: value for key, value in runtime.records.items()
                   if key not in origin["records"]}
    tail = events[len(old_events):]
    position, completed, accepted = 0, [], None
    for i, payload in enumerate(table):
        if position == len(tail):
            break
        lesson = f"measure.{request['run_id']}.{label}.{i}"
        event = tail[position]
        _require(event["type"] == "input.accepted"
                 and event["source"] == event["provenance"] == request["authority"]
                 and event["payload"].get("lesson_id") == lesson
                 and event["payload"].get("payload") == payload,
                 "presence evaluator input prefix mismatch")
        position += 1
        accepted = {"index": i, "lesson_id": lesson, "event_digest": sha256_json(event)}
        if position == len(tail):
            break
        _require(position + 1 < len(tail), "presence evaluator incomplete committed action")
        observation, action = tail[position:position + 2]
        command = action["payload"].get("command_id")
        record = new_records.get(command)
        _require(record is not None and action["type"] == "action.result"
                 and observation["type"] == ("observation" if payload else "clock")
                 and observation["source"] == observation["provenance"] == runtime.spec.organ_id
                 and action["source"] == action["provenance"] == runtime.spec.organ_id
                 and record["lesson_id"] == lesson and record["evaluation"] is None
                 and record["step"] == origin["core"]["step_index"] + i + 1
                 and record["goal_digest"] == runtime.goal.digest
                 and record["goal_epoch"] == runtime.goal_epoch
                 and action["payload"].get("lesson_id") == lesson
                 and action["payload"].get("actions") == record["context"]["actions"]
                 and observation["payload"].get("value") == record["context"]["observations"]
                 and all(record["context"]["observations"].get(key) == value
                         for key, value in _presence_expected_observations(payload).items()),
                 "presence evaluator action prefix mismatch")
        completed.append({"index": i, "command_id": command,
                          "input_event_digest": accepted["event_digest"],
                          "action_event_digest": sha256_json(action)})
        accepted = None
        position += 2
    _require(position == len(tail) and len(completed) == len(new_records)
             and runtime.core.step_index == origin["core"]["step_index"] + len(completed),
             "presence evaluator has foreign or extra committed work")
    if runtime.pending_effect is not None:
        _require(accepted is not None
                 and runtime.pending_effect["lesson_id"] == accepted["lesson_id"]
                 and runtime.pending_effect["learn"] is False,
                 "presence evaluator pending action differs from its input")
    expected_lesson = (accepted["lesson_id"] if accepted else
        f"measure.{request['run_id']}.{label}.{len(completed) - 1}" if completed else origin["lesson_id"])
    _require(runtime.lesson_id == expected_lesson,
             "presence evaluator current lesson differs from its committed prefix")
    return completed, accepted


def _presence_measurement_row(runtime, item, payload, phase, prediction, prediction_source):
    context = thaw_json(runtime.records[item["command_id"]]["context"])
    _require(all(context["observations"].get(key) == value
                 for key, value in _presence_expected_observations(payload).items()),
             "presence evaluator input observation mismatch")
    target = -1.0 if phase == "C0" else context["observations"]["read.present"]
    action = context["actions"]["write.present"]
    return {"index": item["index"], "condition": bool(payload), "payload": copy.deepcopy(payload),
        "saved_context": context, "action": action, "target": target, "score": target * action,
        "prediction": prediction, "prediction_source": prediction_source,
        "prediction_error": abs(target * action - prediction), "emitted": action > 0,
        "ideal_endpoint": target * action == 1.0, "command_id": item["command_id"],
        "input_event_digest": item["input_event_digest"],
        "action_event_digest": item["action_event_digest"]}


def measure_presence_curriculum(root, *, run_id, output_dir, payloads=None,
                                endpoint="both", continue_from=None):
    """Run or resume an explicit, isolated, numerically frozen evaluation.

    Historical training contracts keep their original source identity. The new
    evaluation binds current source separately, archives the entire source state
    and future, then removes active future/trial work from the evaluation copy.
    continue_from explicitly imports {checkpoint_dir, receipt} from a failed
    legacy evaluation; the original directories are never restored or modified.
    """
    import shutil
    from mind_seed.checkpoint import CheckpointStore

    root, output = Path(root).resolve(), Path(output_dir).resolve()
    _require(output != root and root not in output.parents and output not in root.parents,
             "presence measurement storage must be separate from source")
    if endpoint not in ("both", "before", "after"):
        raise ValueError("presence measurement endpoint must be both, before or after")
    progress = _load_presence_progress(root, run_id)
    _require(progress["status"] == "completed", "presence measurement requires settled endpoints")
    request = progress["contract"]
    request_digest = sha256_json(request)
    _require(request_digest == progress["contract_digest"]
             and request["run_id"] == run_id
             and request["course_source_digest"] == sha256_json(
                 {"schema": 2, "files": request["source_manifest"]}),
             "presence measurement source contract mismatch")
    request_raw = (root / "artifacts" / ("presence_request_" + request_digest)).read_bytes()
    _require(hashlib.sha256(request_raw).hexdigest() == request_digest
             and json.loads(request_raw) == request,
             "presence original request artifact mismatch")
    table = (_presence_payloads(request["phase"], request["max_interactions"], request["payloads"])
             if payloads is None else _presence_byte_table(payloads,
                 len(payloads) if isinstance(payloads, list) else 0))
    conditions = [bool(payload) for payload in table]
    selected = (("before", "training_start"), ("after", "training_end"))
    if endpoint != "both":
        selected = tuple(item for item in selected if item[0] == endpoint)
    def files(directory):
        result = {}
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                result[path.relative_to(directory).as_posix()] = {
                    "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
        return result
    source_before = files(root)
    evaluation_source = _presence_source_manifest()
    evaluation_contract = {"calls_per_input": ["receive(payload, lesson_id, authority)",
        "tick(learn=False)"], "opportunities": 2 * len(table), "payloads": table,
        "payloads_digest": sha256_json(table), "training_payloads_digest": sha256_json(request["payloads"]),
        "endpoints": [label for label, _ in selected], "feedback_calls": 0,
        "score": "external target*saved_action.write.present",
        "target": "-1" if request["phase"] == "C0" else "saved_observation.read.present",
        "experience": "receive and action outcome still update experience",
        "recovery": "committed input/action reconciliation; no repeat receive or tick",
        "scope": "same-goal finite comparison; not C0-to-C1 forgetting"}
    binding = {"schema": 2, "run_id": run_id, "phase": request["phase"],
        "mode": "frozen-numeric-no-rewrite-online-experience",
        "contract_digest": progress["contract_digest"],
        "training_source_manifest": request["source_manifest"],
        "training_source_digest": request["course_source_digest"],
        "evaluation_source_manifest": evaluation_source,
        "evaluation_source_digest": sha256_json({"schema": 2, "files": evaluation_source}),
        "evaluation_contract": evaluation_contract, "source_before": source_before,
        "endpoint_snapshots": {label: progress[key] for label, key in selected}}
    import_source = None
    if continue_from is not None:
        _require(endpoint == "after" and isinstance(continue_from, dict)
                 and set(continue_from) == {"checkpoint_dir", "receipt"},
                 "presence continuation requires an after checkpoint_dir and receipt")
        import_source = {key: str(Path(value).resolve()) for key, value in continue_from.items()}
        old_root = Path(import_source["checkpoint_dir"])
        _require(old_root != output and old_root not in output.parents
                 and output not in old_root.parents,
                 "presence continuation storage must be separate")
    binding_path = output / "measurement_contract.json"
    if binding_path.exists():
        saved_binding = json.loads(binding_path.read_text(encoding="utf-8"))
        _require(all(saved_binding.get(key) == value for key, value in binding.items())
                 and (import_source is None or saved_binding.get("continue_from") == import_source),
                 "presence measurement contract or evaluation source mismatch")
        binding = saved_binding
    else:
        _require(not output.exists() or not any(output.iterdir()),
                 "presence measurement directory has no evaluation contract")
        binding["continue_from"] = import_source
        output.mkdir(parents=True, exist_ok=True)
        _save_teacher_progress(binding, binding_path)
    report_path = output / "measurement.json"
    existing_report = (json.loads(report_path.read_text(encoding="utf-8"))
                       if report_path.exists() else None)
    report = {"schema": 2, "run_id": run_id, "phase": request["phase"],
        "mode": binding["mode"], "conditions": conditions, "payloads": table,
        "contract_digest": progress["contract_digest"],
        "goal_digest": GoalSpec(**request["goal"]).digest,
        "training_prior_applies_to_evaluation": False,
        "evaluation_contract": evaluation_contract,
        "training_source_digest": binding["training_source_digest"],
        "evaluation_source_digest": binding["evaluation_source_digest"],
        "evaluation_binding_digest": sha256_json(binding), "endpoints": {}}
    for label, key in selected:
        clone_root = output / label
        manifest_path, progress_path = (clone_root / name for name in
            ("measurement_manifest.json", "measurement_progress.json"))
        origin = _presence_measurement_read(root, progress[key])
        origin_events = SeedCore.from_state_dict(origin["core"])._history_view()
        if not manifest_path.exists():
            store = CheckpointStore(clone_root)
            # Existing Runtime verification owns handoff/close/rewrite artifacts.
            shutil.copytree(root / "artifacts", clone_root / "artifacts", dirs_exist_ok=True)
            clone, source_references = _presence_measurement_install(store, origin)
            _presence_measurement_authorization(clone, progress, origin)
            if label == "after":
                _validate_presence_progress(clone, progress)
            fixed, initial = _presence_projection(clone), _presence_change_snapshot(clone)
            source_state, imported, continuation = origin, [], None
            if binding["continue_from"] is not None:
                source = binding["continue_from"]
                old_root, receipt_path = Path(source["checkpoint_dir"]), Path(source["receipt"])
                _require(old_root.is_dir() and any(old_root.glob("checkpoint_*.json")),
                         "presence continuation checkpoint missing")
                old_files = files(old_root)
                loaded = CheckpointStore(old_root).latest()
                _require(loaded is not None, "presence continuation checkpoint missing")
                source_state, _ = loaded
                failure_raw = receipt_path.read_bytes()
                failure = json.loads(failure_raw)
                prefix = failure["ascending256"]
                _require(failure["run_id"] == run_id
                         and failure["contract_digest"] == progress["contract_digest"]
                         and failure["training_end"] == progress["training_end"]
                         and prefix["state_sha256"] == sha256_json(source_state)
                         and prefix["planned_actions"] == len(table),
                         "presence continuation receipt/source mismatch")
                clone, source_references = _presence_measurement_install(store, source_state)
                _require(_presence_projection(clone) == fixed,
                         "presence continuation changed frozen projection")
                _presence_measurement_authorization(clone, progress, source_state)
                completed, accepted = _presence_measurement_prefix(clone, origin, origin_events, table, label, request)
                _require(len(completed) == prefix["completed_actions"] == len(prefix["rows"])
                         and not clone.core.rules.get("prediction"),
                         "presence continuation lacks verifiable historical predictions")
                for item, saved in zip(completed, prefix["rows"]):
                    context = clone.records[item["command_id"]]["context"]
                    prediction = clone.core._predict(context["actions"], context)[clone.goal.result_channel]
                    row = _presence_measurement_row(clone, item, table[item["index"]], request["phase"],
                        prediction, "legacy.receipt.recomputed")
                    _require(all(saved.get(name) == row[name] for name in
                                 ("index", "payload", "command_id", "action", "score"))
                             and saved.get("prediction_recomputed_from_frozen_parameters_and_saved_context")
                                 == prediction,
                             "presence continuation historical row mismatch")
                    imported.append(row)
                _require(files(old_root) == old_files, "presence continuation source storage changed")
                continuation = {"source": source, "source_files": old_files,
                    "receipt": store.write_artifact("measurement_receipt_" +
                        hashlib.sha256(failure_raw).hexdigest(), failure_raw),
                    "completed_actions": len(completed), "accepted": accepted}
            manifest = {"schema": 2, "evaluation_binding_digest": sha256_json(binding),
                "training_endpoint": progress[key],
                **source_references,
                "allowed_state_difference": [name for name in ("future", "growth_trial") if name in origin],
                "projection": fixed, "initial": initial,
                "derivation_initial": _presence_change_snapshot(clone), "continuation": continuation,
                "imported_rows": [_presence_artifact(clone, "measurement_row", row) for row in imported]}
            _save_teacher_progress(manifest, manifest_path)
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            _require(manifest["evaluation_binding_digest"] == sha256_json(binding)
                     and manifest["training_endpoint"] == progress[key],
                     "presence measurement manifest binding mismatch")
            clone = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=clone_root)
            _require(clone.restore_latest() and clone.organ.sink is None,
                     "presence evaluator restore failed")
            source_state = _presence_read_artifact(clone, manifest["source_state"])
            derived = _presence_read_artifact(clone, manifest["derived_state"])
            _require(_presence_measurement_derivation(source_state) == derived
                     and _presence_read_artifact(clone, manifest["source_future"]) == source_state["future"],
                     "presence evaluation derivation binding mismatch")
        fixed = manifest["projection"]
        _require(clone.future is None and _presence_projection(clone) == fixed,
                 "presence evaluator changed frozen projection")
        if progress_path.exists():
            ledger = json.loads(progress_path.read_text(encoding="utf-8"))
            _require(ledger["manifest_digest"] == sha256_json(manifest),
                     "presence measurement progress binding mismatch")
        else:
            ledger = {"schema": 1, "manifest_digest": sha256_json(manifest),
                "rows": list(manifest["imported_rows"]), "current": None}
            _save_teacher_progress(ledger, progress_path)
        rows = [_presence_read_artifact(clone, ref) for ref in ledger["rows"]]
        completed, accepted = _presence_measurement_prefix(clone, origin, origin_events, table, label, request)
        _require(len(rows) <= len(completed) <= len(rows) + 1,
                 "presence evaluation receipts are not the committed prefix")
        _require(len(rows) < len(table) or ledger["current"] is None,
                 "presence completed measurement retains an unfinished intent")
        for row, item in zip(rows, completed):
            _require(row == _presence_measurement_row(clone, item, table[item["index"]],
                     request["phase"], row["prediction"], row["prediction_source"]),
                     "presence measurement row no longer matches runtime records")
        while len(rows) < len(table):
            i = len(rows)
            lesson = f"measure.{run_id}.{label}.{i}"
            intent = {"index": i, "lesson_id": lesson, "payload": table[i]}
            _require(ledger["current"] in (None, intent), "presence measurement intent mismatch")
            if ledger["current"] is None:
                ledger["current"] = intent
                _save_teacher_progress(ledger, progress_path)
            if len(completed) == i:
                if accepted is None:
                    clone.receive(payload=table[i], lesson_id=lesson, authority=request["authority"])
                    _require(_presence_projection(clone) == fixed,
                             "presence evaluator changed frozen projection")
                if clone.pending_effect is not None:
                    outcome = clone.reconcile_pending()
                    _require(outcome["status"] != "UNRESOLVED",
                             "presence evaluator pending action is unresolved")
                if clone.pending_effect is None and clone.core.step_index == origin["core"]["step_index"] + i:
                    clone.tick(learn=False)
                _require(_presence_projection(clone) == fixed,
                         "presence evaluator changed frozen projection")
                commands = clone.lesson_command_ids(lesson)
                tail = clone.core._history_view()[-3:]
                _require(len(commands) == 1 and tail[0]["type"] == "input.accepted"
                         and tail[0]["payload"].get("lesson_id") == lesson
                         and tail[2]["type"] == "action.result"
                         and tail[2]["payload"].get("command_id") == commands[0],
                         "presence evaluator action did not match its intended input")
                completed.append({"index": i, "command_id": commands[0],
                    "input_event_digest": sha256_json(tail[0]),
                    "action_event_digest": sha256_json(tail[2])})
                accepted = None
            _require(len(completed) == i + 1 and accepted is None
                     and clone.pending_effect is None,
                     "presence evaluator did not settle exactly one action")
            row = _presence_measurement_row(clone, completed[i], table[i], request["phase"],
                clone.core.last_predictions[clone.goal.result_channel], "runtime.last_predictions")
            ledger["rows"].append(_presence_artifact(clone, "measurement_row", row))
            ledger["current"] = None
            _save_teacher_progress(ledger, progress_path)
            rows.append(row)
        _presence_measurement_prefix(clone, origin, origin_events, table, label, request)
        _require(clone.evaluations == origin["evaluations"],
                 "presence evaluator unexpectedly submitted feedback")
        calls = []
        for row in rows:
            for method, kwargs, event_digest in (
                ("receive", {"payload": row["payload"],
                    "lesson_id": f"measure.{run_id}.{label}.{row['index']}",
                    "authority": request["authority"]}, row["input_event_digest"]),
                ("tick", {"learn": False}, row["action_event_digest"])):
                calls.append({"call": {"method": method, "args": [], "kwargs": kwargs},
                    "projection_digest": sha256_json(fixed), "event_digest": event_digest,
                    "evidence": "committed_runtime_event"})
        report["endpoints"][label] = {"snapshot": progress[key], "projection": fixed,
            "manifest_digest": sha256_json(manifest), "derivation": {
                name: manifest[name] for name in ("source_state", "source_future", "derived_state",
                    "allowed_state_difference", "derivation_initial", "continuation")},
            "initial": manifest["initial"], "final": _presence_change_snapshot(clone),
            "calls": calls, "rows": rows, "mean_score": sum(row["score"] for row in rows) / len(rows),
            "mean_prediction_error": sum(row["prediction_error"] for row in rows) / len(rows),
            "emitted_count": sum(row["emitted"] for row in rows),
            "silent_count": sum(not row["emitted"] for row in rows),
            "ideal_endpoint_count": sum(row["ideal_endpoint"] for row in rows),
            "condition_means": {str(c): sum(row["score"] for row in rows if row["condition"] == c)
                / sum(row["condition"] == c for row in rows) for c in set(conditions)}}
    report["mean_score_delta"] = (report["endpoints"]["after"]["mean_score"]
        - report["endpoints"]["before"]["mean_score"] if endpoint == "both" else None)
    report["source_before"], report["source_after"] = source_before, files(root)
    _require(report["source_before"] == report["source_after"],
             "presence source storage changed during measurement")
    report["source_unchanged"] = True
    if existing_report is not None:
        _require(existing_report == report, "presence measurement final report mismatch")
    else:
        _save_teacher_progress(report, report_path)
    return report


def _presence_source_manifest():
    paths = [Path(__file__).resolve(), *(PROJECT / "mind_seed").glob("*.py")]
    paths = sorted((path.resolve() for path in paths),
                   key=lambda path: path.relative_to(PROJECT).as_posix())
    return [{"path": path.relative_to(PROJECT).as_posix(),
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in paths]


def _presence_source_digest():
    return sha256_json({"schema": 2, "files": _presence_source_manifest()})


def run(root, *, lessons, stage=None, budget=0, count=SCORE_COUNT,
        window=None, opportunities=None, capture_state=False,
        expected_restored_state=None):
    if lessons < 1 or budget < 0:
        raise ValueError("lessons must be positive and budget nonnegative")
    count = int(count)
    window = 6 * count + 4 if window is None else int(window)
    opportunities = max(4, 3 * count + 2) if opportunities is None else int(opportunities)
    if count < 1 or window < count or opportunities < 1:
        raise ValueError("course requires 1<=count<=window and opportunities>=1")
    root = Path(root).resolve()
    if not root.is_dir() or not any(root.glob("checkpoint_*.json")):
        raise RuntimeError("Existing subject checkpoint required; birth is not a teaching operation")
    organ = CharacterOrgan()
    runtime = SeedRuntime.local(SeedCore(), organ, checkpoint_dir=root)
    if not runtime.restore_latest():
        raise RuntimeError("Existing subject required")
    # Acceptance comparison: take and compare the restored state immediately
    # after restore_latest, before any pending reconciliation, so a second
    # process can verify byte-identical recovery of the first phase's saved
    # state.  ``expected_restored_state`` is an acceptance-script-only hook;
    # it is not part of the normal teaching contract.  ``restored_state`` is
    # also captured here (not after reconcile_pending) so the snapshot reflects
    # exactly what was on disk.
    if expected_restored_state is not None:
        from mind_seed.schema import canonical_bytes as _cb
        actual_restored = runtime.state_dict()
        if _cb(actual_restored) != _cb(expected_restored_state):
            raise RuntimeError(
                "restored state differs from expected_restored_state: "
                "save/restore round-trip broken")
    restored_state = runtime.state_dict() if capture_state else None
    if runtime.pending_effect is not None:
        outcome = runtime.reconcile_pending()
        if outcome["status"] == "UNRESOLVED":
            raise RuntimeError("External outcome is unknown; action will not be replayed")
    runtime._ready()
    old_progress = root / "training_progress.json"
    if runtime.rewrite_due is not None or (runtime.rewrite_status or {}).get("status") == "CANDIDATE_PENDING":
        rewrite = runtime._resume_rewrite()
        if rewrite and rewrite.get("status") == "INSUFFICIENT_RESERVE":
            raise RuntimeError("insufficient budget to resume feedback search")
    saved = json.loads(old_progress.read_text(encoding="utf-8")) if old_progress.exists() else {}
    stage = stage or saved.get("stage", "AB")
    if stage not in ("AB", "ABCD"):
        raise RuntimeError("Current curriculum requires an explicit supported stage")
    rows = read_rows(root)
    known = {row["command_id"] for row in rows}
    logged_step = max((row["step"] for row in rows), default=0)
    log_start_step = saved.get("log_start_step", 0)
    alphabet = b"AB" if stage == "AB" else b"ABCD"
    if (runtime.future is not None
            and runtime.future["prior"]["base"]["code"] != course_model(runtime, alphabet)["code"]):
        # Another course owns the intervening receipts. Start the copy log at
        # this handoff, rather than relabeling those actions or ancient scores.
        log_start_step = runtime.core.step_index
    logged_step = max(logged_step, log_start_step)
    stage_rows = [row for row in rows
                  if row.get("stage") == stage and row["step"] > log_start_step]
    before = {"step": runtime.core.step_index, "sequence": runtime.sequence,
              "core_digest": runtime.core.state_digest(), "search_cursor": runtime.core.search_cursor,
              "rewrite_count": runtime.core.rewrite_count}
    if budget:
        authorize_course(runtime, b"AB" if stage == "AB" else b"ABCD", grant=budget,
                         count=count, window=window, opportunities=opportunities)
    new_rows, transitions, supports = [], [], []
    segment = 0 if budget else current_segment_evaluations(runtime)
    segment_started = bool(budget) or (runtime.future is not None
                                       and runtime.goal.history is not None)
    reason = "lesson_limit"

    def report(status):
        result = {"kind": "actual_teaching", "rule": RULE, "status": status,
                  "subject_reinitialized": False, "before": before,
                  "after": {"step": runtime.core.step_index, "sequence": runtime.sequence,
                            "core_digest": runtime.core.state_digest(),
                            "remaining_budget": str(runtime.remaining_budget),
                            "checkpoint": max(root.glob("checkpoint_*.json")).name,
                            "journal": "journal",
                            "search_cursor": runtime.core.search_cursor,
                            "rewrite_count": runtime.core.rewrite_count,
                            "nodes": runtime.core.node_count, "edges": runtime.core.edge_count,
                            "exploration": runtime.core.config.exploration},
                  "goal_count": count, "segment_evaluations": segment,
                  "stage": stage, "log_start_step": log_start_step,
                  "stop_reason": reason, "statistics": stats(new_rows),
                  "recent": stats(stage_rows[-256:]), "transitions": transitions,
                  "goal_epoch": runtime.goal_epoch, "future_authorized": runtime.future is not None,
                  "posterior": supports, "rewrite_status": runtime.rewrite_status,
                  "lessons": new_rows,
                  "limitations": "Finite authorized teacher/device model; unexpanded future proof search keeps an interval; no general growth or 通用智能 claim"}
        temp = root / "training_progress.tmp"
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(root / "training_progress.json")
        return result

    def append(log, extra):
        for row in extra:
            if row["command_id"] in known:
                continue
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            known.add(row["command_id"])
            new_rows.append(row)
            stage_rows.append(row)

    print(json.dumps({"kind": "teaching_start", **before, "stage": stage}), flush=True)
    try:
        with (root / "training.jsonl").open("a", encoding="utf-8") as log:
            append(log, recover_rows(runtime, known, stage, after_step=logged_step))
            while len(new_rows) < lessons:
                alphabet = b"AB" if stage == "AB" else b"ABCD"
                ungraded = [(key, rec) for key, rec in runtime.records.items() if rec.get("evaluation") is None]
                if ungraded:
                    if len(ungraded) != 1:
                        raise RuntimeError("Single-byte course cannot relabel multiple outstanding actions")
                    command, record = ungraded[0]
                    _, _, _, score = actual_score(record["context"]["observations"], record["context"]["actions"])
                    feedback_options = {"authority": "owner", "search": True,
                                        "trial_feedbacks": DEFAULT_TRIAL_FEEDBACKS}
                    if "comparison_actions" in record:
                        feedback_options["comparison_value"] = actual_score(
                            record["context"]["observations"], record["comparison_actions"])[3]
                    runtime.feedback(evaluation_id=f"evaluation.{record['step']}",
                                     lesson_id=record["lesson_id"], value=score,
                                     **feedback_options)
                    append(log, recover_rows(runtime, known, stage, after_step=logged_step))
                    segment += 1
                    if len(new_rows) % 8 == 0:
                        report("running")
                        print(json.dumps({"kind": "teaching_progress", "step": runtime.core.step_index,
                                          "recent": stats(new_rows[-8:]), "search_cursor": runtime.core.search_cursor,
                                          "rewrite_count": runtime.core.rewrite_count}), flush=True)
                    if ready(stage_rows, alphabet):
                        transitions.append({"stage": stage, "step": runtime.core.step_index,
                                            "statistics": stats(stage_rows[-(256 if stage == 'AB' else 512):])})
                        if stage == "ABCD":
                            reason = "ABCD_ready_for_sequences"
                            break
                        stage, stage_rows = "ABCD", []
                        # The teacher explicitly switches the task. The same
                        # subject and unchanged scoring signal stay in place.
                        supports.append(posterior_bounds(runtime))
                        authorize_course(runtime, b"ABCD", count=count,
                                         window=window, opportunities=opportunities)
                        segment, segment_started = 0, True
                        transitioned = True
                    else:
                        transitioned = False
                    # One GoalEpoch covers `count` real evaluations. Reauthorize
                    # only at the segment boundary, never after each lesson; the
                    # future tree must see the whole segment, including how the
                    # same Core learns and acts next. No goal is invented after
                    # the final requested lesson.
                    if (not transitioned and len(new_rows) < lessons
                            and segment >= count):
                        authorize_course(runtime, alphabet, count=count,
                                         window=window, opportunities=opportunities)
                        segment, segment_started = 0, True
                    continue
                if organ.cursor < len(organ.queue):
                    runtime.tick()
                    continue
                ours = (runtime.future is not None and runtime.goal.history is not None
                        and runtime.future["prior"]["base"]["code"] == course_model(runtime, alphabet)["code"])
                over_horizon = (ours and len(runtime.core.all_events())
                                >= runtime.goal.horizon_for("1/2"))
                if (not segment_started or segment >= count or not ours or over_horizon):
                    if ours and over_horizon and segment < count:
                        raise RuntimeError("Course window ended before the authorized evaluations")
                    if ours:
                        support = posterior_bounds(runtime)
                        supports.append(support)
                        if support["status"] != "VALID":
                            raise RuntimeError("Course model excluded real evidence; do not hide this by reauthorizing")
                    authorize_course(runtime, alphabet, count=count,
                                     window=window, opportunities=opportunities)
                    segment, segment_started = 0, True
                # The finite lesson stream supplies real learning opportunities.
                # Strict proof search is an explicit separate API; it no longer
                # runs synchronously before the first lesson of each segment.
                if segment == 0:
                    runtime.develop()
                target = alphabet[runtime.core.step_index % len(alphabet)]
                runtime.receive(payload=[target], lesson_id=f"lesson.{runtime.core.step_index + 1}", authority="owner")
    except BaseException:
        reason = "interrupted_or_error"
        raise
    finally:
        if runtime.future is not None:
            supports.append(posterior_bounds(runtime))
        result = report("paused")
        print(json.dumps({"kind": "teaching_complete", **result["after"],
                          "statistics": result["statistics"], "stop_reason": reason,
                          "posterior": supports[-1:]}, ensure_ascii=False), flush=True)
    if capture_state:
        # Verify save_checkpoint does not alter live state, then expose the
        # full persistent state for the acceptance script's restore compare.
        before_save = runtime.state_dict()
        runtime.save_checkpoint()
        if runtime.state_dict() != before_save:
            raise RuntimeError("save_checkpoint changed live runtime state")
        result = {**result,
                  "acceptance_states": {"restored": restored_state,
                                        "before_save": before_save}}
    return result


SEQ_WINDOW, SEQ_OPPORTUNITIES = 16, 9

# Receive character distribution: 4 symbols uniformly.
# Each problem needs two independent uniform draws, one per receive call.
# The model returns four equiprobable receive answers for each receive step,
# matching the actual teacher contract (uniform random draw over ABCD).
_SEQ_RECEIVE_MASS = "1/4"


def _decode_byte(channels, prefix):
    """Decode one byte from organ channels using the given prefix (read or write)."""
    if channels.get(f"{prefix}.present", -1.0) <= 0.0:
        return None
    return sum(1 << i for i in range(8) if channels.get(f"{prefix}.bit.{i}", -1.0) > 0.0)


def sequence_score(records):
    """Score one two-character sequence problem from four actual action records.

    records must be a list of four dicts sorted by step, each with:
      - "command_id": str, unique across all four
      - "context": {"observations": ..., "actions": ...}
      - "lesson_id": the same non-empty lesson_id for all four
      - "goal_digest": the same value for all four (or absent for legacy)
      - "step": strictly increasing integers

    Protocol order (by sorted step):
      records[0]: first input tick,  read.present > 0 (x1 present)
      records[1]: second input tick, read.present > 0 (x2 present)
      records[2]: first recall tick, read.present < 0 (no input)
      records[3]: second recall tick,read.present < 0 (no input)

    Returns a dict with target_1, target_2, output_1, output_2,
    first_correct, second_correct, exact, score, and command_ids.
    Raises ValueError if structural constraints are violated.
    """
    if len(records) != 4:
        raise ValueError(f"sequence_score requires exactly 4 records, got {len(records)}")

    # 1. Command uniqueness
    cmd_ids = [r["command_id"] for r in records]
    if len(set(cmd_ids)) != 4:
        raise ValueError(
            f"sequence_score requires 4 distinct command_ids, got {cmd_ids}")

    # 2. Same non-empty lesson_id
    lessons = {r.get("lesson_id") for r in records}
    if len(lessons) != 1 or None in lessons:
        raise ValueError(
            f"sequence_score requires all records from the same lesson; got {lessons!r}")

    # 3. Same goal_digest (if present; legacy records may omit it)
    goal_digests = {r.get("goal_digest") for r in records if "goal_digest" in r}
    if len(goal_digests) > 1:
        raise ValueError(
            f"sequence_score: records span multiple goal digests: {goal_digests!r}")

    # 4. Strictly increasing step
    steps = [r.get("step") for r in records]
    for i, s in enumerate(steps):
        if s is None:
            raise ValueError(f"record {i} missing step")
    if steps != sorted(steps) or len(set(steps)) != 4:
        raise ValueError(
            f"sequence_score: records must have strictly increasing steps, got {steps}")

    # 5. Channel completeness
    for i, record in enumerate(records):
        ctx = record.get("context")
        if ctx is None or "observations" not in ctx or "actions" not in ctx:
            raise ValueError(f"record {i} missing context observations/actions")
        for bit in range(8):
            for ch in (f"read.bit.{bit}", "read.present"):
                if ch not in ctx["observations"]:
                    raise ValueError(f"record {i} missing required channel {ch!r}")
            for ch in (f"write.bit.{bit}", "write.present"):
                if ch not in ctx["actions"]:
                    raise ValueError(f"record {i} missing required action channel {ch!r}")

    # 6. Input/recall present constraint
    for i in (0, 1):
        if records[i]["context"]["observations"]["read.present"] <= 0:
            raise ValueError(
                f"record {i} must have read.present > 0 (input character present)")
    for i in (2, 3):
        if records[i]["context"]["observations"]["read.present"] >= 0:
            raise ValueError(
                f"record {i} must have read.present < 0 (recall step, no input)")

    target_1 = _decode_byte(records[0]["context"]["observations"], "read")
    target_2 = _decode_byte(records[1]["context"]["observations"], "read")
    output_1 = _decode_byte(records[2]["context"]["actions"], "write")
    output_2 = _decode_byte(records[3]["context"]["actions"], "write")
    first_correct = int(output_1 is not None and output_1 == target_1)
    second_correct = int(output_2 is not None and output_2 == target_2)
    score = first_correct + second_correct - 1
    return {
        "target_1": target_1, "target_2": target_2,
        "output_1": output_1, "output_2": output_2,
        "first_correct": first_correct, "second_correct": second_correct,
        "exact": first_correct == 1 and second_correct == 1,
        "score": score,
        "command_ids": cmd_ids,
    }


def sequence_next_call(runtime):
    """Determine the next teacher call from persistent state.

    State is derived from:
      k = number of ungraded actions for the current lesson
          (records with evaluation==None that belong to runtime.lesson_id)
      q = number of unread bytes remaining in the organ queue

    Raises RuntimeError if pending_effect is set or state is not one of
    the seven valid (k, q) combinations.
    """
    if runtime.pending_effect is not None:
        raise RuntimeError("sequence_next_call called with an unresolved pending_effect; "
                           "call reconcile_pending first")
    lesson_id = runtime.lesson_id
    if lesson_id is not None:
        k = sum(1 for rec in runtime.records.values()
                if rec.get("lesson_id") == lesson_id and rec.get("evaluation") is None)
    else:
        k = 0
    q = max(0, len(runtime.organ.queue) - runtime.organ.cursor)

    state = (k, q)
    if state == (0, 0):
        return {"action": "receive_x1", "k": k, "q": q, "lesson_id": None}
    if state == (0, 1):
        return {"action": "tick_read1", "k": k, "q": q, "lesson_id": lesson_id}
    if state == (1, 0):
        return {"action": "receive_x2", "k": k, "q": q, "lesson_id": lesson_id}
    if state == (1, 1):
        return {"action": "tick_read2", "k": k, "q": q, "lesson_id": lesson_id}
    if state == (2, 0):
        return {"action": "tick_recall1", "k": k, "q": q, "lesson_id": lesson_id}
    if state == (3, 0):
        return {"action": "tick_recall2", "k": k, "q": q, "lesson_id": lesson_id}
    if state == (4, 0):
        return {"action": "feedback", "k": k, "q": q, "lesson_id": lesson_id}
    raise RuntimeError(
        f"sequence_next_call: unexpected state (k={k}, q={q}); "
        "valid states are (0,0),(0,1),(1,0),(1,1),(2,0),(3,0),(4,0)")


def sequence_model(runtime, alphabet):
    """Teacher/environment law for a two-character sequence lesson.

    Seven external calls per problem:
      receive x1 → tick (read x1) → receive x2 → tick (read x2)
      → tick (recall 1) → tick (recall 2) → feedback

    Two receive calls each draw uniformly from alphabet (4 choices, mass 1/4
    each). Tick and feedback are deterministic (mass 1). This matches the
    actual teacher contract: two independent uniform random draws.

    The lesson_id is:
      - receive x1  (k=0): new lesson "seq.{step+1}"
      - receive x2  (k=1): existing lesson from r.lesson_id

    The route program reads k (ungraded count) and q (unread bytes) to
    determine the phase, using the same logic as sequence_next_call().

    The scoring program reads ungraded[0..3] context to compute the same
    result as sequence_score(). This is an environment description, not a
    Core policy.
    """
    inputs = {
        "step": {"path": ["r", "step"]},
        "queued": {"path": ["r", "port", "queue"], "default": [], "length": True},
        "cursor": {"path": ["r", "port", "cursor"]},
        "ungraded": {"path": ["r", "ungraded"], "default": [], "length": True},
        "present2": {"path": ["r", "ungraded", 2, "context", "actions", "write.present"], "default": -1},
        "present3": {"path": ["r", "ungraded", 3, "context", "actions", "write.present"], "default": -1},
        "pending": {"path": ["r", "pending"], "default": False, "equals": True},
    }
    for idx in range(4):
        for bit in range(8):
            inputs[f"rb{idx}_{bit}"] = {
                "path": ["r", "ungraded", idx, "context", "observations", f"read.bit.{bit}"],
                "default": -1,
            }
            inputs[f"wb{idx}_{bit}"] = {
                "path": ["r", "ungraded", idx, "context", "actions", f"write.bit.{bit}"],
                "default": -1,
            }

    code = _build_sequence_model_code(inputs, alphabet)

    # lesson IDs:
    #   k=0 (first receive): new lesson "seq.{step+1}"
    #   k=1 (second receive): existing r.lesson_id
    lesson_new = ["$concat", ["seq.", ["$out", "next", "integer"]]]
    lesson_existing = ["$ref", ["r", "lesson_id"]]

    # Receive branches: len(alphabet) equiprobable choices.
    # Two cases: k=0 (new lesson_id) and k=1 (reuse r.lesson_id).
    # Mass per branch = 1/len(alphabet) so all branches sum to 1.
    receive_mass = f"1/{len(alphabet)}"

    def receive_branches(lesson_id_expr):
        return [
            {"mass": receive_mass, "answer": {
                "method": "receive", "args": [], "kwargs": {
                    "payload": [c], "lesson_id": lesson_id_expr, "authority": "owner"}}}
            for c in alphabet
        ]

    # route=0 → receive, route=1 → tick, route=2 → feedback
    # For receive (route=0): choose lesson_id based on k (emitted as "k" output).
    # We use a nested $case: first on route, then (for route=0) on k.
    result_by_route = {
        "1": [{"mass": "1", "answer": {"method": "tick", "args": [], "kwargs": {}}}],
        "2": [{"mass": "1", "answer": {
            "method": "feedback", "args": [], "kwargs": {
                "evaluation_id": ["$concat", ["evaluation.", ["$out", "step", "integer"]]],
                "lesson_id": ["$ref", ["r", "lesson_id"]],
                "value": ["$out", "score", "number"],
                "authority": "owner", "search": False}}}],
    }
    # route=0 branch: use k to distinguish first vs second receive
    # k=0 → new lesson_id, k=1 → existing
    result_route0_k0 = receive_branches(lesson_new)
    result_route0_k1 = receive_branches(lesson_existing)
    # We cannot directly nest $case in the result distribution list (data_view
    # computes a single answer, not a distribution selector). Instead, build
    # two separate route values: route=0 for k=0 receive, route=3 for k=1 receive.
    # Adjust the program to emit route=3 when k=1 and q=0.
    result_by_route["0"] = result_route0_k0
    result_by_route["3"] = result_route0_k1
    # route=4 → reconcile_pending (R5: when a pending effect exists the model
    # must schedule reconcile_pending with probability 1, so the causal journal
    # records the real recovery call instead of an unmatched schedule entry).
    result_by_route["4"] = [{"mass": "1", "answer": {
        "method": "reconcile_pending", "args": [], "kwargs": {}}}]

    point = lambda answer: [{"mass": "1", "answer": answer}]
    state = runtime.organ.state_dict()
    default = {phase: point({"result": None, "event": False, "state": state})
               for phase in ("observe", "check", "execute", "settle", "query", "receive")}
    default["schedule"] = point({"method": "wait", "args": [], "kwargs": {}})
    return {"code": {"program": code, "fuel": 512, "capacity": 0,
                     "adapter": "CharacterOrgan", "view": {"r": ["$ref", ["request"]]},
                     "inputs": inputs,
                     "result": ["$case", "route", result_by_route]},
            "default": default,
            "member": {"kernel": "data-only-causal-port/1",
                       "capability": sha256_json(runtime.spec.state_dict())}}


def _build_sequence_model_code(inputs, alphabet):
    """Build the numeric VM program for sequence_model.

    Route encoding (emitted as "route"):
      0 = receive x1 (k=0, q=0) — new lesson_id
      3 = receive x2 (k=1, q=0) — reuse existing lesson_id
      1 = tick       (k in {0,1} with q>0, or k in {2,3} with q=0)
      2 = feedback   (k=4)

    Always emits step, k, q, next (=step+1). Feedback also emits
    t1, t2, score, c1, c2; other result branches do not read these values.

    Registers:
      r0=0, r1=1, r2=2, r3=4, r4=step, r5=queued, r6=cursor
      r7=q, r8=k(ungraded), r9=route
      r10=target_1, r11=target_2
      r12=write.present[2], r13=write.present[3]
      r14=output_1, r15=output_2
      r16=correct_1, r17=correct_2, r18=score
      r20=next, r40=2(scratch), r41=is_four_bool
      r30..r32=scratch
    """
    code = [
        ["const", 0, 0], ["const", 1, 1], ["const", 2, 2], ["const", 3, 4],
        ["input", 4, "step"], ["input", 5, "queued"], ["input", 6, "cursor"],
        ["sub", 7, 5, 6],        # r7 = q = queued - cursor
        ["input", 8, "ungraded"], # r8 = k
        ["emit", "step", 4], ["emit", "k", 8], ["emit", "q", 7],
        ["add", 20, 4, 1], ["emit", "next", 20],

        # is_four = (k == 4): r9 = 2*(k==4)
        ["eq", 9, 8, 3],         # r9 = 1 if k==4 (r3=4)
        ["mul", 9, 9, 2],        # r9 = 2 if k==4
        # is_four_bool: r41 = r9/2
        ["const", 40, 2],
        ["div", 41, 9, 40],      # r41 = 1 if k==4, else 0

        # has_tick = (k>=2 or q>0) and not is_four
        ["lt", 10, 1, 8],        # r10 = (k > 1) i.e. k >= 2
        ["lt", 11, 0, 7],        # r11 = (q > 0)
        ["or", 10, 10, 11],      # r10 = k>=2 or q>0
        ["sub", 11, 1, 41],      # r11 = not is_four
        ["mul", 10, 10, 11],     # r10 = has_tick and not is_four

        # base route: 2*(k==4) + 1*(has_tick) = 0,1,2
        ["add", 9, 9, 10],       # r9 = route (0, 1, or 2)

        # For route=0 (receive): distinguish k=0 (new lesson) vs k=1 (reuse):
        # if route==0 and k==1 → route becomes 3.
        # is_route0 = (route==0): eq(r30, r9, r0)
        ["eq", 30, 9, 0],        # r30 = (route==0)
        # k_is_one = (k==1): eq(r31, r8, r1)
        ["eq", 31, 8, 1],        # r31 = (k==1)
        # both = is_route0 AND k_is_one
        ["mul", 32, 30, 31],     # r32 = (route==0 and k==1)
        # if both: route += 3  (0 → 3)
        ["const", 33, 3],
        ["mul", 32, 32, 33],     # r32 = 3 if route==0 and k==1, else 0
        ["add", 9, 9, 32],       # normal route: 0,1,2,3

        # R5: pending priority — route = (1-p)*normal_route + 4*p, p∈{0,1}.
        # p=1 forces route=4 (reconcile_pending); p=0 keeps normal_route.
        # This is applied AFTER the normal route is computed so it cannot be
        # overwritten by the scheduling logic above.
        ["const", 42, 4],
        ["const", 43, 1],
        ["input", 44, "pending"],   # r44 = pending (0 or 1)
        ["sub", 45, 43, 44],        # r45 = 1 - pending
        ["mul", 46, 45, 9],         # r46 = (1-p)*normal_route
        ["mul", 47, 44, 42],        # r47 = pending * 4
        ["add", 9, 46, 47],         # r9 = final route (normal or 4)

        ["emit", "route", 9],
    ]
    # Only route 2 consumes score. Every other result branch depends on the
    # completed routing prefix alone. Keep the exact feedback calculation,
    # but do not decode four bytes on each receive/tick/reconcile request.
    code += [["eq", 48, 9, 2], ["jz", 48, 0]]
    score_jump = len(code) - 1

    # target_1 from ungraded[0].observations
    code += [["const", 10, 0]]
    for bit in range(8):
        code += [
            ["input", 30, f"rb0_{bit}"],
            ["lt", 31, 0, 30],
            ["const", 32, 1 << bit],
            ["mul", 31, 31, 32],
            ["add", 10, 10, 31],
        ]
    # target_2 from ungraded[1].observations
    code += [["const", 11, 0]]
    for bit in range(8):
        code += [
            ["input", 30, f"rb1_{bit}"],
            ["lt", 31, 0, 30],
            ["const", 32, 1 << bit],
            ["mul", 31, 31, 32],
            ["add", 11, 11, 31],
        ]
    code += [["emit", "t1", 10], ["emit", "t2", 11]]

    # output_1 from ungraded[2].actions  (recall tick 1)
    code += [["input", 12, "present2"], ["const", 14, 0]]
    for bit in range(8):
        code += [
            ["input", 30, f"wb2_{bit}"],
            ["lt", 31, 0, 30],
            ["const", 32, 1 << bit],
            ["mul", 31, 31, 32],
            ["add", 14, 14, 31],
        ]
    # output_2 from ungraded[3].actions  (recall tick 2)
    code += [["input", 13, "present3"], ["const", 15, 0]]
    for bit in range(8):
        code += [
            ["input", 30, f"wb3_{bit}"],
            ["lt", 31, 0, 30],
            ["const", 32, 1 << bit],
            ["mul", 31, 31, 32],
            ["add", 15, 15, 31],
        ]
    code += [
        ["lt", 16, 0, 12],   # correct_1 = present2>0 AND output_1==target_1
        ["eq", 50, 14, 10],
        ["mul", 16, 16, 50],
        ["lt", 17, 0, 13],
        ["eq", 51, 15, 11],
        ["mul", 17, 17, 51],
        ["add", 18, 16, 17],
        ["sub", 18, 18, 1],
        ["emit", "score", 18],
        ["emit", "c1", 16], ["emit", "c2", 17],
        ["halt"],
    ]
    code[score_jump][-1] = len(code) - 1
    return code


def _verify_model_journal_consistency(runtime):
    """Check every journal entry matches the model's distribution.

    Per R7: all entry kinds (schedule, observe, execute, query, settle, …)
    are included in the prefix.  Using only schedule entries would miss an
    execute with matched_mass=0 and yield a wrong likelihood.

    Returns {"status": "ok", "entries_checked": N, "schedule_checked": S,
             "likelihood": "<Fraction as str>"}.
    Raises ValueError on the first zero-support entry.
    """
    from fractions import Fraction as _Fraction
    from mind_seed.future import _kernel
    from mind_seed.schema import canonical_bytes as _cb
    if runtime.future is None:
        return {"status": "no_future", "entries_checked": 0,
                "schedule_checked": 0, "likelihood": "1"}
    prior = PriorSpec(**runtime.future["prior"])
    model = prior.base   # single model for the current sequence course
    journal = runtime.future["journal"]
    history_events = runtime.core._history_view()
    entries_checked = 0
    schedule_checked = 0
    likelihood = _Fraction(1)
    for index, entry in enumerate(journal):
        prefix = entry["prefix"]
        # Causal prefix uses raw journal[:index] (all kinds, including non-schedule)
        h = {"events": history_events[:prefix], "causal": journal[:index]}
        request = entry["request"]
        answer = entry["answer"]
        try:
            distribution = _kernel(model, request, h)
        except Exception as exc:
            raise ValueError(
                f"_verify_model_journal_consistency: model distribution failed "
                f"at journal index {index}: {exc}") from exc
        matched_mass = sum(
            _Fraction(mass) for mass, dist_answer in distribution
            if _cb(dist_answer) == _cb(answer)
        )
        if matched_mass <= 0:
            raise ValueError(
                f"_verify_model_journal_consistency: zero support at journal "
                f"index {index} (kind={request.get('kind')!r})\n"
                f"  actual:  {answer}\n"
                f"  allowed: {[a for _, a in distribution]}")
        likelihood *= matched_mass
        entries_checked += 1
        if request.get("kind") == "schedule":
            schedule_checked += 1
    return {
        "status": "ok",
        "entries_checked": entries_checked,
        "schedule_checked": schedule_checked,
        "likelihood": str(likelihood),
    }



def authorize_sequence_course(runtime, alphabet, *, grant=0, count=1,
                              window=SEQ_WINDOW, opportunities=SEQ_OPPORTUNITIES,
                              request_id=None, expected_state_digest=None,
                              run_id=None, saved_auth_request=None):
    """Thin wrapper: builds or reuses an auth request, then submits it.

    For new authorizations: builds request via build_sequence_auth_request.
    For recovery (saved_auth_request provided): submits saved request directly.

    Direct callers without a run_id get a fresh unique request_id each call so
    repeated authorizations do not collide on the idempotency scan.
    """
    if saved_auth_request is not None:
        return submit_sequence_auth_request(runtime, saved_auth_request)
    import uuid as _uuid
    if request_id is None:
        request_id = f"sequence.{_uuid.uuid4().hex}"
    eff_run_id = run_id or request_id
    req = build_sequence_auth_request(
        runtime, run_id=eff_run_id, problem_index=0, alphabet=alphabet,
        budget=grant, count=count, window=window, opportunities=opportunities,
        request_id=request_id, expected_state_digest=expected_state_digest)
    return submit_sequence_auth_request(runtime, req)


def _build_teacher_progress(root):
    """Load or initialize the teacher progress file (schema 2).

    Schema 2 structure:
      {schema:2, active_run_id, runs:{id:{request,before,status,result}},
       problems:[...verified rows...], current:{...} or null}

    Old schema 1 files are rejected (cannot safely extract search/auth binding).
    Missing file returns a fresh schema-2 progress dict.
    """
    path = root / "sequence_teacher_progress.json"
    if not path.exists():
        return {"schema": 2, "active_run_id": None,
                "runs": {}, "problems": [], "current": None}, path
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(
            f"sequence_teacher_progress.json is not a dict; "
            f"refusing to overwrite. File preserved at {path}")
    if data.get("schema") == 1:
        raise RuntimeError(
            f"sequence_teacher_progress.json is schema 1; "
            f"schema 2 required for search/auth recovery. "
            f"File preserved at {path}")
    if data.get("schema") != 2:
        raise RuntimeError(
            f"sequence_teacher_progress.json has unknown schema "
            f"{data.get('schema')!r}; refusing to continue. "
            f"File preserved at {path}")
    # Structural validation
    if not isinstance(data.get("runs"), dict):
        raise RuntimeError("sequence_teacher_progress.json: 'runs' must be a dict")
    if not isinstance(data.get("problems"), list):
        raise RuntimeError("sequence_teacher_progress.json: 'problems' must be a list")
    active_run_id = data.get("active_run_id")
    if active_run_id is not None and active_run_id not in data["runs"]:
        raise RuntimeError(
            f"sequence_teacher_progress.json: active_run_id {active_run_id!r} "
            f"not in runs dict")
    current = data.get("current")
    if current is not None:
        if not isinstance(current, dict):
            raise RuntimeError("teacher current must be a dict or null")
        if active_run_id is None or current.get("run_id") != active_run_id:
            raise RuntimeError(
                "sequence_teacher_progress.json: current run_id != active_run_id")
    _validate_teacher_progress(data)
    return data, path


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _validate_teacher_progress(data):
    """Validate all saved batch identities before touching the runtime."""
    runs, rows = data["runs"], data["problems"]
    active = data.get("active_run_id")
    _require((not runs and active is None) or active in runs,
             "teacher active_run_id must identify the most recent run")
    by_run = {rid: [] for rid in runs}
    evaluation_ids = set()
    for row in rows:
        _require(isinstance(row, dict) and row.get("run_id") in runs,
                 "teacher problem references missing run")
        rid = row["run_id"]
        _require(type(row.get("problem_index")) is int and
                 row["problem_index"] == len(by_run[rid]),
                 "teacher problem indexes must be continuous from zero")
        eid = row.get("evaluation_id")
        _require(isinstance(eid, str) and eid and eid not in evaluation_ids,
                 "teacher evaluation IDs must be nonempty and unique")
        _require(row.get("settled") is True and all(k in row for k in
                 ("lesson_id", "goal_digest", "prior_digest", "x1", "x2",
                  "target_1", "target_2", "output_1", "output_2", "first_correct",
                  "second_correct", "exact", "score", "ticks")),
                 "teacher settled row missing evidence")
        ids = row.get("command_ids")
        _require(isinstance(ids, list) and len(ids) == 4 and
                 all(isinstance(x, str) and x for x in ids) and len(set(ids)) == 4,
                 "teacher row command IDs invalid")
        _require(row["x1"] == row["target_1"] and row["x2"] == row["target_2"],
                 "teacher row target mismatch")
        first, second = int(row["output_1"] == row["x1"]), int(row["output_2"] == row["x2"])
        _require(row["first_correct"] == first and row["second_correct"] == second
                 and row["score"] == first + second - 1
                 and row["exact"] == bool(first and second), "teacher row score mismatch")
        evaluation_ids.add(eid)
        by_run[rid].append(row)
    unfinished = []
    for rid, meta in runs.items():
        _require(isinstance(rid, str) and rid and isinstance(meta, dict),
                 "teacher run identity invalid")
        request = meta.get("request")
        _require(isinstance(request, dict) and request.get("run_id") == rid,
                 "teacher run request identity mismatch")
        target, budget, config = (request.get("target_problems"),
                                  request.get("budget"), request.get("course_config"))
        _require(type(target) is int and target > 0 and type(budget) is int
                 and budget >= 0 and isinstance(config, dict) and config.get("count") == 1
                 and type(config.get("window")) is int and config["window"] > 0
                 and type(config.get("opportunities")) is int and config["opportunities"] >= 0,
                 "teacher run request parameters invalid")
        _require(isinstance(meta.get("before"), dict), "teacher before invalid")
        _require(all(key in meta["before"] for key in
                 ("step", "sequence", "core_digest", "rewrite_count", "remaining_budget")),
                 "teacher before snapshot incomplete")
        status, result = meta.get("status"), meta.get("result")
        _require(status in ("running", "completed", "failed", "paused", "interrupted"),
                 "teacher run status invalid")
        _require(len(by_run[rid]) <= target, "teacher run exceeds target")
        _require(result is None or isinstance(result, dict), "teacher result invalid")
        if result is not None:
            _require(result.get("run_id") == rid and
                     result.get("problems_completed") == len(by_run[rid]),
                     "teacher result identity/count mismatch")
            if "status" in result:
                _require(result["status"] == status, "teacher result status mismatch")
                _require(result.get("problems_requested") == target
                         and result.get("before") == meta["before"]
                         and isinstance(result.get("after"), dict)
                         and isinstance(result.get("rows"), list)
                         and [r for r in result["rows"] if r.get("run_id") == rid] == by_run[rid],
                         "teacher result content mismatch")
            else:
                # Only the exact completed schema-2 result written by the
                # previous implementation is retained, without migration.
                _require(set(result) == {"run_id", "problems_completed", "exact_count", "score_mean"}
                         and status == "completed" and len(by_run[rid]) == target,
                         "teacher legacy result structure mismatch")
                _require(result["exact_count"] == sum(1 for row in by_run[rid] if row["exact"])
                         and result["score_mean"] == sum(row["score"] for row in by_run[rid]) / target,
                         "teacher legacy result statistics mismatch")
        if status == "completed":
            _require(len(by_run[rid]) == target and result is not None,
                     "completed teacher run must have exactly target rows and result")
        else:
            unfinished.append(rid)
    _require(len(unfinished) <= 1 and (not unfinished or unfinished[0] == active),
             "teacher must have at most one unfinished active run")
    current = data.get("current")
    if current is None:
        return
    _require(isinstance(current, dict) and current.get("run_id") == active
             and active in unfinished, "teacher current run identity invalid")
    index = current.get("problem_index")
    _require(type(index) is int and index == len(by_run[active])
             and index < runs[active]["request"]["target_problems"],
             "teacher current problem_index is not the next problem")
    _require(isinstance(current.get("lesson_id"), str) and current["lesson_id"]
             and all(type(current.get(k)) is int and current[k] in (65,66,67,68)
                     for k in ("x1", "x2")), "teacher current lesson/inputs invalid")
    req = current.get("auth_request")
    _require(isinstance(req, dict) and req.get("request_id") == f"seq.{active}.{index + 1}",
             "teacher current authorization request ID mismatch")
    _validate_auth_request(req)
    for key in ("auth_receipt", "search_request", "search_receipt", "pending_receipt"):
        _require(key in current and (current[key] is None or isinstance(current[key], dict)),
                 f"teacher current {key} structure invalid")
    receipt = current["auth_receipt"]
    if receipt is not None:
        _require(all(receipt.get(key) is not None for key in
                 ("request_id", "request_digest", "authority", "before_state_digest",
                  "prior_digest", "anchor", "anchor_digest", "goal_digest", "goal_epoch", "quantum_digest")),
                 "teacher authorization receipt incomplete")
    search = current["search_request"]
    if search is not None:
        _require(search.get("request_id") == req["request_id"] + "/search"
                 and search.get("authorization_request_id") == req["request_id"]
                 and search.get("authorization_request_digest") == req["request_digest"]
                 and isinstance(search.get("expected_state_digest"), str)
                 and bool(search["expected_state_digest"]), "teacher search request identity mismatch")
    _require(current["search_receipt"] is None or search is not None,
             "teacher search receipt lacks request")
    pending = current["pending_receipt"]
    if pending is not None:
        _require(all(pending.get(key) == current[key] for key in
                 ("run_id", "problem_index", "lesson_id")) and
                 pending.get("target_1") == current["x1"] and
                 pending.get("target_2") == current["x2"],
                 "teacher pending receipt identity mismatch")
        _require(isinstance(pending.get("evaluation_id"), str) and
                 pending["evaluation_id"] not in evaluation_ids and
                 isinstance(pending.get("records"), list) and len(pending["records"]) == 4,
                 "teacher pending receipt structure invalid")


def _validate_auth_request(request):
    """Recompute the exact persisted authorization content digest."""
    _require(request.get("schema") == 1 and request.get("authority") == "owner"
             and isinstance(request.get("expected_state_digest"), str)
             and bool(request["expected_state_digest"]), "authorization request invalid")
    try:
        goal, prior = GoalSpec(**request["goal"]), PriorSpec(**request["prior"])
        quantum = FutureQuantum(**request["quantum"])
        grant = request.get("resource_grant")
        summary = ({"grant_id": grant["grant_id"], "amount": grant["amount"],
                    "capacities": grant.get("capacities", {})} if grant is not None else None)
        digest = sha256_json({"request_id": request["request_id"],
            "expected_state_digest": request["expected_state_digest"],
            "goal_digest": goal.digest, "prior_digest": prior.digest,
            "quantum": quantum.state_dict(), "resource_grant": summary, "authority": "owner"})
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("authorization request structure invalid") from exc
    _require(digest == request.get("request_digest"), "authorization request_digest mismatch")
    return goal, prior, quantum


def _verify_authorization(runtime, current):
    """Pure equality of request, original event receipt, and live course."""
    request, receipt = current["auth_request"], current.get("auth_receipt")
    goal, prior, quantum = _validate_auth_request(request)
    _require(isinstance(receipt, dict), "missing authorization receipt")
    events = [e["payload"] for e in runtime.core.all_events()
              if e.get("type") == "prior" and
              e.get("payload", {}).get("request_id") == request["request_id"]]
    _require(len(events) == 1, "authorization prior event missing or duplicate")
    _require(receipt == runtime._authorization_receipt_from_event(events[0]),
             "authorization receipt differs from original event")
    expected = {"request_id": request["request_id"], "request_digest": request["request_digest"],
                "authority": "owner", "before_state_digest": request["expected_state_digest"],
                "goal_digest": goal.digest, "prior_digest": prior.digest,
                "quantum_digest": sha256_json(quantum.state_dict())}
    for key, value in expected.items():
        _require(receipt.get(key) == value, f"authorization {key} mismatch")
    future = runtime.future
    _require(future is not None and runtime.goal.digest == goal.digest
             and receipt.get("goal_epoch") == runtime.goal_epoch
             and PriorSpec(**future["prior"]).digest == prior.digest
             and sha256_json(FutureQuantum(**future["quantum"]).state_dict()) == expected["quantum_digest"]
             and future.get("authority") == "owner", "authorization live course binding mismatch")
    for key in ("anchor", "anchor_digest"):
        _require(receipt.get(key) is not None and receipt[key] == future.get(key),
                 f"authorization {key} mismatch")
    _require(sha256_json(runtime.core.all_events()[:receipt["anchor"]]) == receipt["anchor_digest"],
             "authorization history anchor mismatch")
    return receipt


def _save_teacher_progress(data, path):
    """Atomically persist teacher progress with fsync (R4).

    Uses tempfile + flush + fsync + os.replace, mirroring checkpoint._atomic_write,
    so a crash mid-write leaves the previous file intact.
    """
    import tempfile as _tmpfile, os as _os
    _payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    _fd, _tmp = _tmpfile.mkstemp(dir=str(path.parent), suffix=".tmp",
                                 prefix=".teacher_progress_")
    try:
        with _os.fdopen(_fd, "wb") as _fh:
            _fh.write(_payload)
            _fh.flush()
            _os.fsync(_fh.fileno())
        _os.replace(_tmp, path)
    finally:
        try:
            _os.unlink(_tmp)
        except OSError:
            pass


def build_sequence_auth_request(runtime, *, run_id, problem_index,
                                 alphabet, budget, count, window,
                                 opportunities, request_id=None,
                                 expected_state_digest=None):
    """Construct the full authorization request dict for one sequence problem.

    Returned dict is persisted in current["auth_request"] before any Runtime
    mutation.  Contains everything needed to reproduce the request_digest on
    recovery so the idempotency scan returns the original receipt.

    request_id / expected_state_digest: optional overrides (used by direct
    callers of authorize_sequence_course that do not track problem_index).
    """
    from mind_seed import FutureQuantum, PriorSpec
    from mind_seed.schema import sha256_json as _sha256
    if request_id is None:
        request_id = f"seq.{run_id}.{problem_index + 1}"
    if expected_state_digest is None:
        expected_state_digest = runtime.state_digest()
    grant_id = f"sequence/{run_id}/grant"
    _grant_is_new = budget > 0 and grant_id not in runtime.grants
    _event_offset = (1 if _grant_is_new else 0) + 1
    channel = runtime.goal.result_channel or GoalSpec.feedback().result_channel
    start = len(runtime.core.all_events()) + _event_offset + 1
    goal = course_goal(start, channel, window=window, count=count)
    model = sequence_model(runtime, alphabet)
    prior = PriorSpec(_sha256(runtime.spec.state_dict()), model,
                      models=[model], weights=["1"])
    quantum = FutureQuantum(models=1, opportunities=opportunities,
                            branches=24, instructions=32768)
    resource_grant = ({"grant_id": grant_id, "amount": str(budget),
                       "capacities": {}}
                      if problem_index == 0 and budget > 0 else None)
    rg_summary = ({"grant_id": resource_grant["grant_id"],
                   "amount": resource_grant["amount"],
                   "capacities": resource_grant.get("capacities", {})}
                  if resource_grant is not None else None)
    request_digest = sha256_json({
        "request_id": request_id,
        "expected_state_digest": expected_state_digest,
        "goal_digest": goal.digest,
        "prior_digest": prior.digest,
        "quantum": quantum.state_dict(),
        "resource_grant": rg_summary,
        "authority": "owner",
    })
    return {
        "schema": 1,
        "request_id": request_id,
        "request_digest": request_digest,
        "expected_state_digest": expected_state_digest,
        "authority": "owner",
        "goal": goal.state_dict(),
        "prior": prior.state_dict(),
        "quantum": quantum.state_dict(),
        "resource_grant": resource_grant,
    }


def submit_sequence_auth_request(runtime, request):
    """Submit a persisted auth request to Runtime and return the receipt.

    On recovery, the saved request is resubmitted unchanged so the
    request_digest is identical and the idempotency scan returns the
    original receipt.
    """
    from mind_seed import FutureQuantum, PriorSpec
    goal = GoalSpec(**request["goal"])
    prior = PriorSpec(**request["prior"])
    quantum = FutureQuantum(**request["quantum"])
    return runtime.authorize_future(
        prior, quantum,
        authority=request["authority"],
        request_id=request["request_id"],
        expected_state_digest=request["expected_state_digest"],
        goal=goal,
        resource_grant=request.get("resource_grant"),
    )


def build_pending_receipt(runtime, current):
    """Build the pending_receipt before feedback is submitted.

    Reads the four action records for the current lesson, deep-copies their
    contexts, scores the problem, and returns a dict that can survive a crash
    between here and the log write.

    Must be called BEFORE runtime.feedback().
    """
    lesson_id = current["lesson_id"]
    lesson_cmd_ids = runtime.lesson_command_ids(lesson_id)
    if len(lesson_cmd_ids) != 4:
        raise RuntimeError(
            f"build_pending_receipt: expected 4 lesson commands, "
            f"got {len(lesson_cmd_ids)} for lesson {lesson_id!r}")
    records_raw = []
    for cmd_id in lesson_cmd_ids:
        rec = copy.deepcopy(thaw_json(runtime.records[cmd_id]))
        rec["command_id"] = cmd_id
        records_raw.append(rec)
    records_raw.sort(key=lambda r: r.get("step", 0))
    scored = sequence_score(records_raw)
    if scored["target_1"] != current["x1"] or scored["target_2"] != current["x2"]:
        raise RuntimeError(
            f"build_pending_receipt: scored targets "
            f"({scored['target_1']}, {scored['target_2']}) != "
            f"current x1/x2 ({current['x1']}, {current['x2']})")
    auth_receipt = current.get("auth_receipt") or {}
    records_for_receipt = []
    for rec in records_raw:
        ctx = rec.get("context")
        ctx_copy = copy.deepcopy(ctx) if ctx is not None else None
        records_for_receipt.append({
            "command_id": rec["command_id"],
            "step": rec.get("step"),
            "lesson_id": rec.get("lesson_id"),
            "goal_digest": rec.get("goal_digest"),
            "goal_epoch": copy.deepcopy(rec.get("goal_epoch")),
            "context": ctx_copy,
            "context_digest": sha256_json(ctx) if ctx is not None else None,
        })
    # ticks summary: one entry per record in protocol order
    kind_map = {0: "read1", 1: "read2", 2: "recall1", 3: "recall2"}
    ticks = []
    for i, cmd_id in enumerate(scored["command_ids"]):
        rec_step = next((r.get("step") for r in records_raw
                         if r["command_id"] == cmd_id), 0)
        ticks.append({"step": rec_step, "command_id": cmd_id, "kind": kind_map[i]})
    return {
        "run_id": current["run_id"],
        "problem_index": current["problem_index"],
        "lesson_id": lesson_id,
        "x1": current["x1"], "x2": current["x2"],
        "evaluation_id": f"evaluation.{runtime.core.step_index}",
        "authority": "owner",
        "authorization_request_id": auth_receipt.get("request_id"),
        "authorization_request_digest": auth_receipt.get("request_digest"),
        "goal_digest": auth_receipt.get("goal_digest"),
        "goal_epoch": copy.deepcopy(auth_receipt.get("goal_epoch")),
        "prior_digest": auth_receipt.get("prior_digest"),
        "quantum_digest": auth_receipt.get("quantum_digest"),
        "anchor": auth_receipt.get("anchor"),
        "anchor_digest": auth_receipt.get("anchor_digest"),
        "command_ids": scored["command_ids"],
        "command_ids_digest": sha256_json(scored["command_ids"]),
        "records": records_for_receipt,
        "ticks": ticks,
        "score": scored["score"],
        "target_1": scored["target_1"],
        "target_2": scored["target_2"],
        "output_1": scored["output_1"],
        "output_2": scored["output_2"],
        "first_correct": scored["first_correct"],
        "second_correct": scored["second_correct"],
        "exact": scored["exact"],
    }

def verify_settled_problem(runtime, current, pending_receipt):
    """Pure verification of a settled problem.  Does NOT call feedback or
    modify Runtime state.

    Steps (in order):
      1. Retrieve the actual evaluation from runtime.evaluations.
      2. Compare score, authority, lesson, goal, command_ids, digest.
      3. Check each record's evaluation back-reference.
      4. Compare record lesson/step/goal/goal_epoch.
      5. Re-check context digests (live or compacted).
      6. Re-score from saved records; compare all fields.
      7. Verify auth event binding (request_digest, goal, prior, quantum).
      8. Call _verify_model_journal_consistency(); require status=="ok".

    Returns {"verified_row": {...complete row...}, "journal": {...jc result...}}.
    Raises RuntimeError on any mismatch.
    """
    evaluation_id = pending_receipt["evaluation_id"]
    lesson_id = pending_receipt["lesson_id"]
    goal_digest = pending_receipt.get("goal_digest")
    auth_receipt = _verify_authorization(runtime, current)
    _verify_search_receipt(runtime, current)
    for field in ("run_id", "problem_index", "lesson_id"):
        _require(pending_receipt.get(field) == current.get(field),
                 f"verify_settled_problem: current {field} mismatch")
    for field, target in (("x1", "target_1"), ("x2", "target_2")):
        _require(pending_receipt.get(target) == current[field] and
                 pending_receipt.get(field, current[field]) == current[field],
                 f"verify_settled_problem: current {field} mismatch")
    for field in ("goal_digest", "goal_epoch", "prior_digest", "quantum_digest"):
        _require(pending_receipt.get(field) is not None and
                 pending_receipt[field] == auth_receipt.get(field),
                 f"verify_settled_problem: pending {field} mismatch")
    for field in ("anchor", "anchor_digest"):
        _require(pending_receipt.get(field, auth_receipt[field]) == auth_receipt[field],
                 f"verify_settled_problem: pending {field} mismatch")
    _require(pending_receipt.get("authority") == "owner" and
             pending_receipt.get("authorization_request_id") == auth_receipt["request_id"]
             and pending_receipt.get("authorization_request_digest") == auth_receipt["request_digest"],
             "verify_settled_problem: pending authorization identity mismatch")

    # 1. Retrieve evaluation
    actual_eval = runtime.evaluations.get(evaluation_id)
    if actual_eval is None:
        raise RuntimeError(
            f"verify_settled_problem: evaluation {evaluation_id!r} not found "
            f"in runtime.evaluations; feedback may not have committed")

    # 2. Score, authority, lesson, goal, command_ids
    if number(actual_eval.get("value", "absent")) != number(pending_receipt["score"]):
        raise RuntimeError(
            f"verify_settled_problem: score mismatch: "
            f"eval={actual_eval.get('value')!r}, receipt={pending_receipt['score']!r}")
    if actual_eval.get("authority") != "owner":
        raise RuntimeError(
            f"verify_settled_problem: unexpected evaluation authority "
            f"{actual_eval.get('authority')!r}")
    if actual_eval.get("lesson_id") != lesson_id:
        raise RuntimeError(
            f"verify_settled_problem: lesson_id mismatch: "
            f"eval={actual_eval.get('lesson_id')!r}, receipt={lesson_id!r}")
    if goal_digest is not None and actual_eval.get("goal_digest") != goal_digest:
        raise RuntimeError(
            f"verify_settled_problem: goal_digest mismatch")
    actual_cmd_ids = list(actual_eval.get("command_ids", []))
    pending_cmd_ids = list(pending_receipt["command_ids"])
    if actual_cmd_ids != pending_cmd_ids:
        raise RuntimeError(
            f"verify_settled_problem: command_ids mismatch: "
            f"eval={actual_cmd_ids}, receipt={pending_cmd_ids}")
    if (sha256_json(actual_cmd_ids) != pending_receipt.get("command_ids_digest")
            or actual_eval.get("command_ids_digest") != sha256_json(actual_cmd_ids)):
        raise RuntimeError("verify_settled_problem: command_ids_digest mismatch")

    # 3. Back-references in records
    for cmd_id in actual_cmd_ids:
        if cmd_id not in runtime.records:
            raise RuntimeError(
                f"verify_settled_problem: record {cmd_id!r} not found")
        if runtime.records[cmd_id].get("evaluation") != evaluation_id:
            raise RuntimeError(
                f"verify_settled_problem: record {cmd_id!r} not back-linked "
                f"to evaluation {evaluation_id!r}")

    # 4 & 5. Per-record checks and context digests
    raw_saved = pending_receipt.get("records", [])
    _require(len(actual_cmd_ids) == 4 and len(set(actual_cmd_ids)) == 4
             and isinstance(raw_saved, list) and len(raw_saved) == 4
             and [r.get("command_id") for r in raw_saved] == actual_cmd_ids,
             "verify_settled_problem: four unique ordered records required")
    steps = [r.get("step") for r in raw_saved]
    _require(all(type(step) is int for step in steps) and steps == sorted(steps)
             and len(set(steps)) == 4,
             "verify_settled_problem: saved record steps must be strictly ordered")
    saved_records = {r["command_id"]: r for r in raw_saved}
    for cmd_id in actual_cmd_ids:
        live_rec = runtime.records[cmd_id]
        saved_rec = saved_records.get(cmd_id)
        if saved_rec is None:
            raise RuntimeError(
                f"verify_settled_problem: no saved record for {cmd_id!r}")
        if live_rec.get("lesson_id") != lesson_id:
            raise RuntimeError(
                f"verify_settled_problem: record lesson_id mismatch for {cmd_id!r}")
        if (goal_digest is not None
                and live_rec.get("goal_digest") != goal_digest):
            raise RuntimeError(
                f"verify_settled_problem: record goal_digest mismatch for {cmd_id!r}")
        for field in ("step", "lesson_id", "goal_digest", "goal_epoch"):
            _require(saved_rec.get(field) is not None and
                     saved_rec[field] == live_rec.get(field),
                     f"verify_settled_problem: record {field} mismatch for {cmd_id!r}")
        _require(live_rec.get("goal_epoch") == auth_receipt["goal_epoch"],
                 "verify_settled_problem: record goal_epoch differs from authorization")
        # Three-way digest equality includes the saved context itself.
        live_ctx = live_rec.get("context")
        saved_ctx_digest = saved_rec.get("context_digest")
        live_digest = sha256_json(live_ctx) if live_ctx is not None else live_rec.get("context_digest")
        _require(isinstance(saved_rec.get("context"), dict) and saved_ctx_digest is not None
                 and sha256_json(saved_rec["context"]) == saved_ctx_digest == live_digest,
                 f"verify_settled_problem: context digest mismatch for {cmd_id!r}")

    # 6. Re-score from saved records
    re_records = []
    for cmd_id in actual_cmd_ids:
        saved_rec = saved_records[cmd_id]
        re_rec = {"command_id": cmd_id, "step": saved_rec.get("step"),
                  "lesson_id": lesson_id,
                  "goal_digest": saved_rec.get("goal_digest"),
                  "context": saved_rec.get("context")}
        re_records.append(re_rec)
    re_records.sort(key=lambda r: r.get("step") or 0)
    re_scored = sequence_score(re_records)
    _require(re_scored["target_1"] == current["x1"] and
             re_scored["target_2"] == current["x2"],
             "verify_settled_problem: re-scored targets mismatch current")
    for field in ("target_1", "target_2", "output_1", "output_2",
                  "first_correct", "second_correct", "exact", "score"):
        if re_scored[field] != pending_receipt.get(field):
            raise RuntimeError(
                f"verify_settled_problem: re-scored {field} mismatch: "
                f"re={re_scored[field]!r}, receipt={pending_receipt.get(field)!r}")

    # All authorization/search bindings were checked before trusting the row.
    # Journal consistency is also required before counting completion.
    jc = _verify_model_journal_consistency(runtime)
    if jc.get("status") != "ok":
        raise RuntimeError(
            f"verify_settled_problem: journal consistency check failed: "
            f"status={jc.get('status')!r}")

    verified_row = {
        "run_id": pending_receipt["run_id"],
        "problem_index": pending_receipt["problem_index"],
        "lesson_id": lesson_id,
        "evaluation_id": evaluation_id,
        "goal_digest": goal_digest,
        "prior_digest": pending_receipt.get("prior_digest"),
        "x1": current["x1"], "x2": current["x2"],
        "target_1": pending_receipt["target_1"],
        "target_2": pending_receipt["target_2"],
        "output_1": pending_receipt["output_1"],
        "output_2": pending_receipt["output_2"],
        "first_correct": pending_receipt["first_correct"],
        "second_correct": pending_receipt["second_correct"],
        "exact": pending_receipt["exact"],
        "score": pending_receipt["score"],
        "command_ids": pending_receipt["command_ids"],
        "ticks": pending_receipt.get("ticks", []),
        "settled": True,
    }
    return {"verified_row": verified_row, "journal": jc}


def _sequence_report(runtime, data, run_id, status, reason, root):
    """Build a stable result; capture_state is a separate debug attachment."""
    rows = copy.deepcopy(data["problems"])
    batch = [row for row in rows if row["run_id"] == run_id]
    count = len(batch)
    return {
        "kind": "sequence_diagnostic", "status": status, "run_id": run_id,
        "subject_reinitialized": False,
        "problems_requested": data["runs"][run_id]["request"]["target_problems"],
        "problems_completed": count, "problems_completed_this_run": count,
        "problems_completed_total": len(rows), "stop_reason": reason,
        "exact_rate": sum(bool(r["exact"]) for r in batch) / count if count else None,
        "score_mean": sum(r["score"] for r in batch) / count if count else None,
        "before": copy.deepcopy(data["runs"][run_id]["before"]),
        "after": {"step": runtime.core.step_index, "sequence": runtime.sequence,
                  "core_digest": runtime.core.state_digest(),
                  "remaining_budget": str(runtime.remaining_budget),
                  "checkpoint": max(root.glob("checkpoint_*.json")).name,
                  "rewrite_count": runtime.core.rewrite_count,
                  "nodes": runtime.core.node_count, "edges": runtime.core.edge_count},
        "rows": rows,
        "limitations": "Two-character sequence diagnostic; not evidence of sequence learning or 通用智能",
    }


def _verify_search_receipt(runtime, current):
    request, receipt = current.get("search_request"), current.get("search_receipt")
    _require(isinstance(request, dict) and isinstance(receipt, dict),
             "missing search request/receipt")
    runtime._verify_search_request_binding(request, check_state=False)
    _require(receipt == runtime._search_final_result_from_status(runtime.rewrite_status),
             "search receipt differs from original runtime result")
    _require(receipt.get("search_request_id") == request["request_id"] and
             receipt.get("search_request_digest") == sha256_json(request),
             "search receipt request identity mismatch")
    auth = current["auth_receipt"]
    for key in ("goal_digest", "goal_epoch", "prior_digest", "quantum_digest"):
        _require(receipt.get(key) == auth[key], f"search receipt {key} mismatch")
    _require(receipt.get("authorization_request_id") == auth["request_id"] and
             receipt.get("authorization_request_digest") == auth["request_digest"],
             "search receipt authorization mismatch")
    _require(receipt.get("status") in ("NO_CERT", "INVALID_CANDIDATE", "NOT_IMPROVED",
             "INVALID_CERTIFICATE", "ACCEPTED", "INSUFFICIENT_RESERVE"),
             "search receipt has no final outcome")


def _verify_pending_identity(runtime, current):
    pending = runtime.pending_effect
    if pending is None:
        return
    _require(current is not None, "pending effect has no teacher current")
    _require(pending.get("lesson_id") == current["lesson_id"] == runtime.lesson_id,
             "pending effect lesson_id mismatch")
    _require(pending.get("goal_digest") == runtime.goal.digest == current["auth_receipt"]["goal_digest"]
             and pending.get("goal_epoch") == runtime.goal_epoch == current["auth_receipt"]["goal_epoch"],
             "pending effect goal/epoch mismatch")
    _require(pending.get("base_digest") == runtime.core.state_digest(),
             "pending effect base_digest mismatch")


def run_sequence(root, *, problems, budget=0, count=1, window=SEQ_WINDOW,
                 opportunities=SEQ_OPPORTUNITIES, capture_state=False,
                 expected_restored_state=None, run_id=None):
    """Restore, verify saved evidence, reconcile, then advance the one loop."""
    if type(problems) is not int or problems < 1 or type(budget) is not int or budget < 0:
        raise ValueError("problems must be positive and budget nonnegative")
    if count != 1 or type(window) is not int or window < 1 or type(opportunities) is not int or opportunities < 0:
        raise ValueError("sequence requires count=1, positive window and nonnegative opportunities")
    if run_id is not None and (not isinstance(run_id, str) or not run_id):
        raise ValueError("run_id must be a nonempty string")
    root = Path(root).resolve()
    if not root.is_dir() or not any(root.glob("checkpoint_*.json")):
        raise RuntimeError("Existing subject checkpoint required")
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
    if not runtime.restore_latest():
        raise RuntimeError("Existing subject required")
    if expected_restored_state is not None:
        from mind_seed.schema import canonical_bytes
        _require(canonical_bytes(runtime.state_dict()) == canonical_bytes(expected_restored_state),
                 "restored state differs from expected_restored_state")
    restored_state = runtime.state_dict() if capture_state else None
    data, path = _build_teacher_progress(root)
    runs = data["runs"]
    config = {"count": count, "window": window, "opportunities": opportunities}
    unfinished = [rid for rid, meta in runs.items() if meta["status"] != "completed"]
    if run_id is None:
        if unfinished:
            run_id = unfinished[0]
        elif runs:
            return copy.deepcopy(runs[data["active_run_id"]]["result"])
        else:
            import uuid
            run_id = "run." + uuid.uuid4().hex
    request = {"run_id": run_id, "target_problems": problems,
               "budget": budget, "course_config": config}
    if run_id in runs:
        _require(runs[run_id]["request"] == request,
                 f"run_id {run_id!r} exists with different params")
        if runs[run_id]["status"] == "completed":
            return copy.deepcopy(runs[run_id]["result"])
    else:
        _require(not unfinished, "Cannot start a new run: unfinished batch exists")
        _require(runtime.pending_effect is None and
                 not any(r.get("evaluation") is None for r in runtime.records.values()) and
                 len(runtime.organ.queue) == runtime.organ.cursor,
                 "runtime has unfinished work without a teacher current")
        updated = copy.deepcopy(data)
        updated["runs"][run_id] = {"request": request, "status": "running", "result": None,
            "before": {"step": runtime.core.step_index, "sequence": runtime.sequence,
                       "core_digest": runtime.core.state_digest(),
                       "rewrite_count": runtime.core.rewrite_count,
                       "remaining_budget": str(runtime.remaining_budget)}}
        updated["active_run_id"] = run_id
        _save_teacher_progress(updated, path)
        data = updated

    def save_current(current):
        nonlocal data
        updated = copy.deepcopy(data)
        updated["current"] = copy.deepcopy(current)
        _save_teacher_progress(updated, path)
        data = updated

    def finish(status, reason, *, updated=None):
        nonlocal data
        next_data = copy.deepcopy(data if updated is None else updated)
        result = _sequence_report(runtime, next_data, run_id, status, reason, root)
        next_data["runs"][run_id]["status"] = status
        next_data["runs"][run_id]["result"] = copy.deepcopy(result)
        _save_teacher_progress(next_data, path)
        data = next_data
        _save_teacher_progress(result, root / "sequence_progress.json")
        return result

    def prepare_current():
        current = copy.deepcopy(data["current"])
        if current is None:
            _require(runtime.pending_effect is None and
                     not any(r.get("evaluation") is None for r in runtime.records.values()) and
                     len(runtime.organ.queue) == runtime.organ.cursor,
                     "runtime has unfinished work without a teacher current")
            return None
        started = (runtime.pending_effect is not None or
                   len(runtime.organ.queue) > runtime.organ.cursor or
                   any(r.get("lesson_id") == current["lesson_id"] for r in runtime.records.values()))
        _require(not started or current["search_receipt"] is not None,
                 "Missing search_receipt after problem started; saved evidence preserved")
        if started:
            _require(current["auth_receipt"] is not None,
                     "Missing auth_receipt after problem started")
        if current["auth_receipt"] is not None:
            _verify_authorization(runtime, current)
        original = submit_sequence_auth_request(runtime, current["auth_request"])
        original = {key: value for key, value in original.items() if key != "status"}
        if current["auth_receipt"] is None:
            current["auth_receipt"] = original
            save_current(current)
        else:
            _require(current["auth_receipt"] == original, "authorization original receipt mismatch")
        _verify_authorization(runtime, current)
        if current["search_request"] is None:
            auth = current["auth_receipt"]
            current["search_request"] = {"request_id": auth["request_id"] + "/search",
                "authorization_request_id": auth["request_id"],
                "authorization_request_digest": auth["request_digest"],
                "expected_state_digest": runtime.state_digest()}
            save_current(current)
        if current["search_receipt"] is None:
            result = runtime.search_once(search_request=current["search_request"])
            if result.get("status") == "INSUFFICIENT_RESERVE":
                return "search_insufficient_reserve"
            current["search_receipt"] = result
            save_current(current)
        _verify_search_receipt(runtime, current)
        if current["search_receipt"]["status"] == "INSUFFICIENT_RESERVE":
            return "search_insufficient_reserve"
        _verify_pending_identity(runtime, current)
        if runtime.pending_effect is not None:
            if runtime.reconcile_pending()["status"] == "UNRESOLVED":
                return "unresolved_pending"
        return None

    def settle_current():
        nonlocal data
        current = copy.deepcopy(data["current"])
        pending = current.get("pending_receipt")
        if pending is None:
            pending = build_pending_receipt(runtime, current)
            current["pending_receipt"] = pending
            save_current(current)
        if pending["evaluation_id"] not in runtime.evaluations:
            expected = build_pending_receipt(runtime, current)
            _require(pending == expected, "pending receipt differs from current action evidence")
            runtime.feedback(evaluation_id=pending["evaluation_id"],
                             lesson_id=current["lesson_id"], value=float(pending["score"]),
                             authority="owner", search=False)
        verified = verify_settled_problem(runtime, current, pending)
        updated = copy.deepcopy(data)
        updated["problems"].append(verified["verified_row"])
        updated["current"] = None
        batch_count = sum(row["run_id"] == run_id for row in updated["problems"])
        if batch_count == problems:
            return finish("completed", "problem_limit", updated=updated)
        updated["runs"][run_id]["status"] = "running"
        updated["runs"][run_id]["result"] = None
        _save_teacher_progress(updated, path)
        data = updated
        return None

    try:
        pause = prepare_current()
        if pause:
            return finish("paused", pause)
        result = None
        while sum(row["run_id"] == run_id for row in data["problems"]) < problems:
            current = data["current"]
            if current and current.get("pending_receipt") is not None:
                if current["pending_receipt"]["evaluation_id"] in runtime.evaluations:
                    result = settle_current()
                    if result is not None:
                        break
                    continue
            nxt = sequence_next_call(runtime)
            action = nxt["action"]
            if action == "receive_x1":
                if current is None:
                    import random
                    index = sum(row["run_id"] == run_id for row in data["problems"])
                    current = {"run_id": run_id, "problem_index": index,
                        "lesson_id": f"seq.{runtime.core.step_index + 1}",
                        "x1": random.choice((65,66,67,68)), "x2": random.choice((65,66,67,68)),
                        "auth_request": build_sequence_auth_request(runtime, run_id=run_id,
                            problem_index=index, alphabet=(65,66,67,68),
                            budget=budget if index == 0 else 0, count=count,
                            window=window, opportunities=opportunities),
                        "auth_receipt": None, "search_request": None,
                        "search_receipt": None, "pending_receipt": None}
                    save_current(current)
                    pause = prepare_current()
                    if pause:
                        return finish("paused", pause)
                    current = data["current"]
                runtime.receive(payload=[current["x1"]], lesson_id=current["lesson_id"], authority="owner")
            else:
                _require(current is not None and current["lesson_id"] == nxt.get("lesson_id"),
                         f"Teacher progress lesson mismatch for {action}")
                if action.startswith("tick_"):
                    runtime.tick()
                elif action == "receive_x2":
                    runtime.receive(payload=[current["x2"]], lesson_id=current["lesson_id"], authority="owner")
                elif action == "feedback":
                    result = settle_current()
                    if result is not None:
                        break
                else:
                    raise RuntimeError(f"unexpected sequence action {action}")
        if result is None:
            result = finish("completed", "problem_limit")
    except (Exception, KeyboardInterrupt) as exc:
        if data["runs"][run_id]["status"] == "completed":
            raise
        from mind_seed.gate import GateError
        if isinstance(exc, GateError) and str(exc) in (
                "insufficient compute budget", "insufficient feedback learning budget",
                "insufficient waiting budget", "insufficient budget to record an unproven decision"):
            return finish("paused", "insufficient_budget")
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        try:
            finish(status, "interrupted" if status == "interrupted" else "check_failure")
        except Exception as report_error:
            exc.add_note(f"Could not persist failure report: {report_error}")
        raise
    if capture_state:
        before_save = runtime.state_dict()
        runtime.save_checkpoint()
        _require(runtime.state_dict() == before_save, "save_checkpoint changed live runtime state")
        result = {**result, "acceptance_states": {"restored": restored_state, "before_save": before_save}}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=PROJECT / "work" / "character_subject")
    parser.add_argument("--lessons", type=int, default=32)
    parser.add_argument("--task", choices=("course", "information", "sequence"), default="course")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--stage", choices=("AB", "ABCD"))
    parser.add_argument("--budget", type=int, default=0, help="owner-authorized additional compute budget")
    parser.add_argument("--goal-count", type=int, default=None,
                        help="evaluations per authorized finite objective (course default 1, information default 2)")
    parser.add_argument("--goal-window", type=int, default=None,
                        help="events in the course window (course default 6*goal-count+4)")
    parser.add_argument("--opportunities", type=int, default=None,
                        help="future external-call opportunities")
    parser.add_argument("--branches", type=int, default=256,
                        help="future proof branch budget for the information task")
    parser.add_argument("--instructions", type=int, default=131072,
                        help="future goal-prefix instruction limit")
    parser.add_argument("--epsilon", default="0",
                        help="authorized CertArgMax tolerance over the supplied actions")
    parser.add_argument("--run-id", default=None,
                        help="explicit batch run identifier for sequence task "
                             "(resume same ID, new ID starts a fresh batch)")
    args = parser.parse_args()
    # Use is None to distinguish explicit 0 from absent; reject count=0.
    goal_count = args.goal_count
    if goal_count is not None and goal_count < 1:
        raise SystemExit("--goal-count must be positive")
    goal_window = args.goal_window
    if goal_window is not None and goal_window < 1:
        raise SystemExit("--goal-window must be positive")
    opportunities = args.opportunities
    if opportunities is not None and opportunities < 0:
        raise SystemExit("--opportunities must be nonnegative")
    if args.task == "information":
        run_information(args.checkpoint_dir, episodes=args.episodes, budget=args.budget,
                        count=goal_count if goal_count is not None else 2,
                        window=goal_window if goal_window is not None else 12,
                        opportunities=opportunities if opportunities is not None else 6,
                        branches=args.branches,
                        instructions=args.instructions, epsilon=args.epsilon)
    elif args.task == "sequence":
        run_sequence(args.checkpoint_dir, problems=args.lessons, budget=args.budget,
                     count=goal_count if goal_count is not None else 1,
                     window=goal_window if goal_window is not None else SEQ_WINDOW,
                     opportunities=opportunities if opportunities is not None else SEQ_OPPORTUNITIES,
                     run_id=args.run_id)
    else:
        run(args.checkpoint_dir, lessons=args.lessons, stage=args.stage, budget=args.budget,
            count=goal_count if goal_count is not None else SCORE_COUNT,
            window=goal_window,
            opportunities=opportunities)


if __name__ == "__main__":
    main()
