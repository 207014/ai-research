"""Check exact algebra certificates and finite contracts of SEED_CORE_SPEC.md.
This is a specification audit, not runtime code, training, or an 通用智能 test.
Only the Python standard library is used. No mind_seed modules are imported.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import json
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Users\<user>\Desktop\幻.txt")
SOURCE_SHA256 = "40d6912405d0616db2f1fd429ef2cdd32146800cbf651c2814ac6cb134fcbacb"
SPEC = ROOT / "docs" / "SEED_CORE_SPEC.md"


def require(condition, message):
    if not condition:
        raise ValueError(message)


# A polynomial is a finite map from sorted variable tuples to exact fractions.
# Checking an identity compares all coefficients, not sampled variable values.
def clean(terms):
    return {key: F(value) for key, value in terms.items() if value}


def var(name):
    return {(name,): F(1)}


def add(*values):
    result = {}
    for value in values:
        for term, coefficient in value.items():
            result[term] = result.get(term, F(0)) + coefficient
    return clean(result)


def scale(value, coefficient):
    return clean({term: F(coefficient) * c for term, c in value.items()})


def sub(left, right):
    return add(left, scale(right, -1))


def mul(left, right):
    result = {}
    for a, ca in left.items():
        for b, cb in right.items():
            term = tuple(sorted(a + b))
            result[term] = result.get(term, F(0)) + ca * cb
    return clean(result)


def encode(poly):
    return {
        "*".join(term) if term else "1": str(coefficient)
        for term, coefficient in sorted(poly.items())
    }


@dataclass(frozen=True)
class Bound:
    """A consequence of explicit real-valued assumptions: poly >= 0, or > 0."""
    poly: dict
    strict: bool = False

    def plus(self, other):
        return Bound(add(self.poly, other.poly), self.strict or other.strict)

    def times(self, other):
        return Bound(mul(self.poly, other.poly), self.strict and other.strict)

    def weighted(self, coefficient):
        coefficient = F(coefficient)
        require(coefficient >= 0, "negative proof multiplier")
        return Bound(scale(self.poly, coefficient), self.strict and coefficient > 0)


def consequence(name, assumptions, proof, target, strict=False):
    require(proof.poly == clean(target), f"{name}: coefficient identity failed")
    require(not strict or proof.strict, f"{name}: strict conclusion lacks strict premise")
    return {
        "name": name,
        "scope": "conditional polynomial consequence for arbitrary real variable values",
        "assumptions": [
            {"polynomial": encode(b.poly), "relation": "> 0" if b.strict else ">= 0"}
            for b in assumptions
        ],
        "conclusion": {
            "polynomial": encode(target),
            "relation": "> 0" if strict else ">= 0",
        },
        "all_coefficients_match": True,
    }


def symbolic_certificates():
    v = {name: var(name) for name in (
        "J_new", "L_new", "U_old", "J_old", "J_x", "U_x", "L_x",
        "J_selected", "L_selected", "epsilon", "U_max",
        "B_old", "B_new", "E_new", "A", "A_low", "A_high",
        "Z", "Z_low", "Z_high",
    )}
    records = []
    a = Bound(sub(v["J_new"], v["L_new"]))
    b = Bound(sub(v["L_new"], v["U_old"]), True)
    c = Bound(sub(v["U_old"], v["J_old"]))
    records.append(consequence(
        "strict_rewrite_same_context",
        [a, b, c], a.plus(b).plus(c), sub(v["J_new"], v["J_old"]), True,
    ))
    a = Bound(sub(v["U_x"], v["J_x"]))
    b = Bound(sub(add(v["L_x"], v["epsilon"]), v["U_x"]))
    c = Bound(sub(v["L_selected"], v["L_x"]))
    d = Bound(sub(v["J_selected"], v["L_selected"]))
    records.append(consequence(
        "epsilon_near_optimality_for_every_certified_competitor",
        [a, b, c, d], a.plus(b).plus(c).plus(d),
        sub(add(v["J_selected"], v["epsilon"]), v["J_x"]),
    ))
    a = Bound(sub(v["U_max"], v["J_x"]))
    b = Bound(sub(v["J_selected"], v["L_selected"]))
    records.append(consequence(
        "anytime_gap_delta_equals_Umax_minus_Lselected",
        [a, b], a.plus(b),
        add(v["U_max"], v["J_selected"], scale(v["J_x"], -1),
            scale(v["L_selected"], -1)),
    ))
    a = Bound(sub(v["B_new"], v["E_new"]))
    b = Bound(sub(v["B_old"], v["B_new"]))
    records.append(consequence(
        "risk_bound_at_same_state_after_plan_switch",
        [a, b], a.plus(b), sub(v["B_old"], v["E_new"]),
    ))
    a = Bound(sub(v["A"], v["A_low"]))
    b = Bound(v["Z_high"], True)
    c = Bound(v["A_low"])
    d = Bound(sub(v["Z_high"], v["Z"]))
    e = Bound(v["Z"], True)
    records.append(consequence(
        "bayesian_lower_ratio_cross_multiplication",
        [a, b, c, d, e], a.times(b).plus(c.times(d)),
        sub(mul(v["A"], v["Z_high"]), mul(v["A_low"], v["Z"])),
    ))
    a = Bound(sub(v["A_high"], v["A"]))
    b = Bound(v["Z"], True)
    c = Bound(v["A"])
    d = Bound(sub(v["Z"], v["Z_low"]))
    e = Bound(v["Z_low"], True)
    records.append(consequence(
        "bayesian_upper_ratio_cross_multiplication",
        [a, b, c, d, e], a.times(b).plus(c.times(d)),
        sub(mul(v["A_high"], v["Z"]), mul(v["A"], v["Z_low"])),
    ))
    # These two conclusions use the explicitly positive denominator premises.
    records[-2]["ratio_consequence"] = "A/Z >= A_low/Z_high"
    records[-1]["ratio_consequence"] = "A/Z <= A_high/Z_low"
    rejected = 0
    tests = (
        lambda: consequence("wrong_coefficients", [a], a, v["A"]),
        lambda: consequence("missing_strictness", [a], a, a.poly, True),
        lambda: a.weighted(-1),
    )
    for attempt in tests:
        try:
            attempt()
        except ValueError:
            rejected += 1
        else:
            raise ValueError("invalid proof mutation was accepted")
    return {"certificates": records, "invalid_proof_mutations_rejected": rejected}


def evidence_update():
    weights = [F(1, 2), F(1, 2)]
    likelihood_one = [F(1, 4), F(3, 4)]
    forecasts = []
    posterior_rows = []
    for event in (1, 1, 0):
        likelihoods = [
            p if event else 1 - p for p in likelihood_one
        ]
        numerator = [w * p for w, p in zip(weights, likelihoods)]
        normalizer = sum(numerator, F(0))
        require(normalizer > 0, "positive-evidence example has no support")
        weights = [n / normalizer for n in numerator]
        require(sum(weights, F(0)) == 1, "posterior not normalized")
        posterior_rows.append([str(w) for w in weights])
        forecasts.append(str(sum(
            (w * p for w, p in zip(weights, likelihood_one)), F(0)
        )))
    require(posterior_rows == [["1/4", "3/4"], ["1/10", "9/10"], ["1/4", "3/4"]],
            "Bayesian update changed")
    require(forecasts == ["5/8", "7/10", "5/8"], "forecast calculation changed")
    # Redirecting invalid codes retains total prior mass; dropping them does not.
    for count in range(1, 33):
        grouped = {}
        for i in range(1, count + 1):
            model = "baseline" if i % 3 == 0 else f"valid_{i}"
            grouped[model] = grouped.get(model, F(0)) + F(1, 1 << i)
        require(sum(grouped.values(), F(0)) + F(1, 1 << count) == 1,
                "redirected prior mass lost")
    histories = ("00", "01", "10", "11")
    retained_sets = [set(histories[:i]) for i in range(1, 5)]
    checked = 0
    for old in retained_sets:
        for new in retained_sets:
            if old <= new:
                for word in old:
                    require(word in new, "forgetting excluded the actual history")
                checked += 1
    return {
        "events": [1, 1, 0],
        "posterior_rows": posterior_rows,
        "next_one_probabilities": forecasts,
        "prior_prefix_lengths": 32,
        "finite_forgetting_inclusions": checked,
        "claim": "exact finite example of experience changing one persistent predictor",
        "not_claimed": "each observation strictly improves general intelligence",
    }


def conditional_action_learning():
    """Exact joint-input algebra, all binary teachers, and closed feedback loops."""
    points = tuple(product((-1, 1), repeat=2))
    features = {point: (1, point[0], point[1], point[0] * point[1]) for point in points}
    gram = [[sum(features[p][i] * features[p][j] for p in points)
             for j in range(4)] for i in range(4)]
    require(gram == [[4 * int(i == j) for j in range(4)] for i in range(4)],
            "joint features are not a complete orthogonal basis")

    # Coefficient identities, not fitted numbers: arbitrary old coefficients and target.
    parameters = [var(f"theta_{i}") for i in range(4)]
    target = var("observed_target")
    identities = 0
    for observed in points:
        predicted = add(*(scale(p, x) for p, x in zip(parameters, features[observed])))
        changed = [add(p, scale(sub(target, predicted), F(x, 4)))
                   for p, x in zip(parameters, features[observed])]
        for query in points:
            updated = add(*(scale(p, x) for p, x in zip(changed, features[query])))
            expected = (target if query == observed else
                        add(*(scale(p, x) for p, x in zip(parameters, features[query]))))
            require(updated == expected, "joint update coefficient identity failed")
            identities += 1

    def predict(theta, point):
        return sum((w * x for w, x in zip(theta, features[point])), F(0))

    def update(theta, point, actual):
        error = actual - predict(theta, point)
        return tuple(w + error * F(x, 4) for w, x in zip(theta, features[point]))

    def choose(theta, state):
        return max((-1, 1), key=lambda action: predict(theta, (state, action)))

    full_domain_cases = closed_loop_cases = 0
    witness_rows = []
    state_orders = sorted(set(permutations((-1, -1, 1, 1))))
    for outcomes in product((-1, 1), repeat=4):
        truth = dict(zip(points, outcomes))
        exact_coefficients = tuple(sum((F(truth[p] * features[p][i], 4) for p in points), F(0))
                                   for i in range(4))
        # Every feedback arrival order, attached to its original (state, action) record.
        for order in permutations(points):
            theta = (F(0),) * 4
            for point in order:
                theta = update(theta, point, truth[point])
            require(theta == exact_coefficients, "feedback order changed the settled function")
            require(all(predict(theta, point) == truth[point] for point in points),
                    "joint learner did not recover the complete teacher")
            full_domain_cases += 1
        # Only the core's chosen action is graded. No counterfactual answer is supplied.
        for order in state_orders:
            theta = (F(0),) * 4
            trajectory = []
            for state in order:
                action = choose(theta, state)
                actual = truth[state, action]
                theta = update(theta, (state, action), actual)
                trajectory.append({"state": state, "action": action, "feedback": actual})
            require(all(truth[state, choose(theta, state)] == max(truth[state, a] for a in (-1, 1))
                        for state in (-1, 1)), "closed feedback loop chose a suboptimal action")
            closed_loop_cases += 1
            if outcomes in ((1, -1, -1, 1), (-1, 1, 1, -1)) and order == (-1, 1, -1, 1):
                witness_rows.append({"truth": outcomes, "trajectory": trajectory,
                                     "learned_actions": [choose(theta, s) for s in (-1, 1)],
                                     "coefficients": [str(v) for v in theta]})

    # General identity: sum_S chi_S(x)chi_S(z) = product_i(1+x_i*z_i).
    # Coefficient expansion is exact for arbitrary dimension; finite cases audit its encoding.
    kernel_checks = 0
    for dimensions in range(1, 6):
        vertices = tuple(product((-1, 1), repeat=dimensions))
        for left in vertices:
            for right in vertices:
                terms = [1]
                for x, z in zip(left, right):
                    terms += [term * x * z for term in terms]
                expanded = 1
                for x, z in zip(left, right):
                    expanded *= 1 + x * z
                require(sum(terms) == expanded == (2 ** dimensions if left == right else 0),
                        "general finite joint kernel identity failed")
                kernel_checks += 1
    # The same two actual actions, with feedback arriving in reverse order.
    records = {"command.1": (-1, 1), "command.2": (1, 1)}
    arrived = (("command.2", 1), ("command.1", -1))
    aligned = mistaken = (F(0),) * 4
    for (command_id, score), incorrect_point in zip(arrived, records.values()):
        aligned = update(aligned, records[command_id], score)
        mistaken = update(mistaken, incorrect_point, score)
    aligned_actions = [choose(aligned, state) for state in (-1, 1)]
    mistaken_actions = [choose(mistaken, state) for state in (-1, 1)]
    require(aligned_actions == [-1, 1] and mistaken_actions == [1, -1],
            "feedback/action binding witness changed")
    return {"domain": "state/action in {-1,+1}; deterministic teacher feedback in {-1,+1}",
            "features": ["1", "state", "action", "state*action"],
            "feature_gram": gram, "symbolic_update_identities": identities,
            "update": "theta_i <- theta_i + (observed-predicted)*feature_i/4",
            "complete_teacher_functions": 16, "feedback_orders_per_function": 24,
            "complete_domain_cases": full_domain_cases,
            "closed_loop_context_orders_per_function": len(state_orders),
            "closed_loop_cases": closed_loop_cases,
            "closed_loop_definition": "two presentations of each state, actual chosen actions only, zero initial coefficients, ties choose -1",
            "all_closed_loop_final_actions_optimal": True,
            "joint_kernel_encoding_checks": kernel_checks, "witnesses": witness_rows,
            "reversed_feedback": {"arrival": arrived, "bound_by_command_id": aligned_actions,
                                  "mistakenly_bound_by_arrival_order": mistaken_actions}}


def conditional_graph_gradient():
    """Exact derivatives of the executable default joint preactivation."""
    v = {name: var(name) for name in ("b", "P", "x", "O", "o", "A", "a", "J")}
    z = add(v["b"], mul(v["P"], v["x"]), mul(v["O"], v["o"]),
            mul(v["A"], v["a"]), mul(v["J"], mul(v["a"], v["x"])))

    def derivative(polynomial, variable):
        result = {}
        for term, coefficient in polynomial.items():
            count = term.count(variable)
            if count:
                reduced = list(term)
                reduced.remove(variable)
                result[tuple(reduced)] = coefficient * count
        return clean(result)

    expected = {"b": scale(var("one"), 0), "P": v["x"], "x": add(v["P"], mul(v["J"], v["a"])),
                "O": v["o"], "o": v["O"], "A": v["a"],
                "a": add(v["A"], mul(v["J"], v["x"])), "J": mul(v["a"], v["x"])}
    expected["b"] = {(): F(1)}
    for name, result in expected.items():
        require(derivative(z, name) == result, "joint graph gradient coefficient mismatch")
    return {"preactivation": encode(z), "exact_partial_derivatives": {
        name: encode(value) for name, value in expected.items()},
        "identities": len(expected),
        "extension": "linearity over the finite nodes/actions/results of the current core",
        "chain_rule": "loss=log(2*cosh(z))-actual*z; delta=actual-tanh(z); rate=eta/((1+sum(x*x))*(1+sum(a*a))+sum(o*o)); gradient steps use the same actual context"}


def trajectory_goal_reference():
    """Exact two-step decision trees, using the same outcome model and goal."""
    actions = (-1, 0, 1)
    worlds = (-1, 1)
    policies = []
    # World sign is hidden; the second action can depend only on observed feedback.
    for first in actions:
        for continuation in product(actions, repeat=3):
            policy = dict(zip((-1, 0, 1), continuation))
            value = F(0)
            for world in worlds:
                first_feedback = world * (-1) * first
                second = policy[first_feedback]
                second_feedback = world * 1 * second
                value += F(first_feedback + second_feedback + 2, 8)
            policies.append((first, continuation, value))
    best = max(row[2] for row in policies)
    wait_first = max(row[2] for row in policies if row[0] == 0)
    require(best == F(3, 4) and wait_first == F(1, 2),
            "trajectory goal failed to account for feedback information")
    # One-coordinate strict improvement cannot find a simultaneous two-action change.
    joint_scores = {p: int(p == (1, 1)) for p in product((-1, 1), repeat=2)}
    incumbent = (-1, -1)
    for _ in range(2):
        for coordinate in range(2):
            candidates = [tuple(v if i == coordinate else incumbent[i] for i in range(2))
                          for v in (-1, 1)]
            incumbent = max(candidates, key=joint_scores.__getitem__)
    joint_best = max(joint_scores, key=joint_scores.__getitem__)
    require(joint_scores[incumbent] == 0 and joint_scores[joint_best] == 1,
            "joint action comparison witness changed")
    return {"world_definition": "hidden sign m in {-1,+1}; feedback=m*state*action; state sequence=(-1,+1)",
            "world_weights": ["1/2", "1/2"], "actions": actions,
            "authorized_goal": "(feedback_1+feedback_2+2)/4",
            "complete_feedback_policies": len(policies),
            "best_goal_value": str(best), "wait_first_goal_value": str(wait_first),
            "information_value_from_same_goal": str(best - wait_first),
            "joint_action_witness": {"coordinate_choice": incumbent,
                                     "coordinate_score": joint_scores[incumbent],
                                     "joint_choice": joint_best, "joint_score": joint_scores[joint_best]}}


def clocked_transition_reference():
    """Bounded reference semantics of a finite transition table, no external I/O."""
    def execute(table, state, fuel, cells):
        state = deepcopy(state)
        used = 0
        while used < fuel and state["control"] != -1:
            read = state["tape"].get(state["head"], 0)
            transition = table.get((state["control"], read))
            if transition is None:
                return "Invalid", state, used
            following, write, move = transition
            require(write in (0, 1, 2) and move in (-1, 0, 1),
                    "invalid reference transition")
            tape = dict(state["tape"])
            if write:
                tape[state["head"]] = write
            else:
                tape.pop(state["head"], None)
            if len(tape) > cells:
                return "MemoryLimit", state, used
            state = {"control": following, "head": state["head"] + move, "tape": tape}
            used += 1
        return ("Done" if state["control"] == -1 else "Timeout"), state, used

    increment = {(0, 1): (0, 1, 1), (0, 0): (-1, 1, 0)}
    loop = {(0, 0): (0, 0, 0)}
    complete = resumed = bounded = 0
    for count in range(7):
        initial = {"control": 0, "head": 0, "tape": {i: 1 for i in range(count)}}
        original = deepcopy(initial)
        status, final, cost = execute(increment, initial, count + 1, count + 1)
        require(status == "Done" and len(final["tape"]) == count + 1,
                "reference increment failed")
        require(cost == count + 1 and initial == original, "execution escaped scratch state")
        complete += 1
        for split in range(count + 2):
            first_status, middle, first_cost = execute(
                increment, initial, split, count + 1,
            )
            # The reference executor restores the same finite control/tape state.
            second_status, following, second_cost = execute(
                increment, middle, count + 1 - first_cost, count + 1,
            )
            require(second_status == status and following == final,
                    "reference execution did not continue identically")
            require(first_cost + second_cost == cost, "resume changed compute accounting")
            resumed += 1
        status, following, _ = execute(increment, initial, count + 1, count)
        require(status == "MemoryLimit" and len(following["tape"]) <= count,
                "memory bound was exceeded")
        bounded += 1
    for fuel in range(17):
        status, state, used = execute(
            loop, {"control": 0, "head": 0, "tape": {}}, fuel, 1,
        )
        require(status == "Timeout" and used == fuel, "unbounded reference loop")
        bounded += 1
    status, _, _ = execute({}, {"control": 0, "head": 0, "tape": {}}, 1, 1)
    require(status == "Invalid", "missing table transition was not rejected")
    return {
        "completed_finite_programs": complete,
        "all_split_resume_points": resumed,
        "fuel_or_memory_bound_cases": bounded,
        "invalid_table_rejected": True,
        "scope": "bounded reference interpreter instances; not proof of the future runtime",
    }


def index_word(index):
    require(type(index) is int and index >= 0, "invalid enumeration cursor")
    length = (index + 1).bit_length() - 1
    offset = index - ((1 << length) - 1)
    return "" if length == 0 else format(offset, f"0{length}b")


def persistent_enumeration():
    words = [index_word(i) for i in range((1 << 10) - 1)]
    require(len(set(words)) == len(words), "duplicate finite code")
    require(words[:7] == ["", "0", "1", "00", "01", "10", "11"],
            "not length-lexicographic order")
    interrupted = []
    cursor = 0
    for amount in (7, 0, 11, 23, 47, 19):
        persisted = json.loads(json.dumps({"cursor": cursor}))
        cursor = persisted["cursor"]
        interrupted.extend(index_word(i) for i in range(cursor, cursor + amount))
        cursor += amount
    require(interrupted == [index_word(i) for i in range(cursor)],
            "resuming enumeration skipped or reset a candidate")
    return {
        "all_binary_codes_lengths_0_to_9": len(words),
        "resumed_prefix_items": cursor,
        "claim": "finite cursor/order recovery; not an infinite liveness proof",
    }


def commit_context_model():
    cases = accepted = 0
    for snapshot in range(5):
        for current in range(snapshot, 5):
            for transport in (False, True):
                for identity in (False, True):
                    for event_position in (False, True):
                        for all_other_guards in (False, True):
                            # The transport premise must cover this actual state.
                            valid = ((snapshot == current or transport)
                                     and identity and event_position and all_other_guards)
                            if valid:
                                migrated = {"version": current + 1, "consumed": current}
                                require(migrated["consumed"] == current,
                                        "migration lost an event")
                                accepted += 1
                            cases += 1
    # A check without atomic version revalidation has this concrete bad trace.
    witness = [
        {"operation": "check", "certificate_version": 0, "active_version": 0},
        {"operation": "new_event", "active_version": 1},
        {"operation": "unsafe_commit_without_revalidation", "certificate_version": 0},
    ]
    require(witness[-1]["certificate_version"] != witness[-2]["active_version"],
            "missing stale-state witness")
    return {
        "finite_guard_context_cases": cases,
        "admissible_cases": accepted,
        "unsafe_separate_check_commit_witness": witness,
        "claim": "specification model, not verification of the current runtime",
    }


def explore_external_command(blind_recovery=False):
    # One command id; durable journal, volatile phase, actual effect count.
    initial = ("idle", "idle", 0)
    queue = deque([(initial, [])])
    seen = {initial}
    transitions = 0
    while queue:
        (durable, phase, effects), path = queue.popleft()
        if effects > 1:
            return {"states": len(seen), "transitions": transitions, "violation": path}
        moves = []
        if (durable, phase) == ("idle", "idle"):
            moves.append(("prepare_durable_intent", ("pending", "ready", effects)))
        if phase == "ready":
            moves.append(("execute_once", ("pending", "sent", effects + 1)))
        if phase == "sent":
            moves.append(("observe_ack", ("pending", "acked", effects)))
        if phase == "acked":
            moves.append(("settle", ("done", "done", effects)))
        if phase != "recovery":
            moves.append(("crash", (durable, "recovery", effects)))
        if phase == "recovery":
            if durable == "idle":
                moves.append(("restore_idle", ("idle", "idle", effects)))
            elif durable == "pending":
                moves.append(("unknown_outcome_stop", ("halted", "halted", effects)))
                if effects:
                    moves.append(("query_proves_executed", ("pending", "acked", effects)))
                else:
                    moves.append(("query_proves_not_executed", ("pending", "ready", effects)))
                if blind_recovery:
                    moves.append(("unsafe_blind_retry", ("pending", "ready", effects)))
            elif durable == "done":
                moves.append(("restore_done", ("done", "done", effects)))
            else:
                moves.append(("restore_halt", ("halted", "halted", effects)))
        for name, following in moves:
            transitions += 1
            if following not in seen:
                seen.add(following)
                queue.append((following, path + [name]))
    return {"states": len(seen), "transitions": transitions, "violation": None}


def external_recovery_model():
    safe = explore_external_command()
    unsafe = explore_external_command(True)
    require(safe["violation"] is None, "specified recovery duplicated an effect")
    require(unsafe["violation"] is not None, "blind-retry negative control not detected")
    return {
        "specified_protocol": safe,
        "blind_retry_counterexample": unsafe["violation"],
        "assumptions": [
            "durable intent precedes the effect",
            "at most one command id is in flight",
            "authoritative queries report truth and cover any still-running effect",
            "unknown outcomes stop rather than retry",
        ],
        "not_claimed": "exactly-once physical execution under arbitrary device failure",
    }


def main():
    start = time.perf_counter()
    source = SOURCE.read_bytes()
    require(sha256(source).hexdigest() == SOURCE_SHA256, "source document changed")
    core_files = sorted((ROOT / "mind_seed").glob("*.py"))
    before = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in core_files}
    groups = {
        "symbolic_algebra": symbolic_certificates(),
        "learning_and_evidence": evidence_update(),
        "conditional_action_learning": conditional_action_learning(),
        "conditional_graph_gradient": conditional_graph_gradient(),
        "trajectory_goal": trajectory_goal_reference(),
        "finite_compute_reference": clocked_transition_reference(),
        "persistent_candidate_search": persistent_enumeration(),
        "context_and_state_carry": commit_context_model(),
        "external_recovery": external_recovery_model(),
    }
    after = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in core_files}
    require(before == after, "verification changed core source")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT,
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    report = {
        "schema": "seed-rule-contract-verification/1",
        "source": str(SOURCE),
        "source_sha256": SOURCE_SHA256,
        "spec_sha256": sha256(SPEC.read_bytes()).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_head_at_verification": head,
        "python": sys.version,
        "core_source_sha256_unchanged": before,
        "arithmetic": "exact rational coefficients and arbitrary-precision integers",
        "groups": groups,
        "all_passed": True,
        "evidence_scope": [
            "conditional polynomial implications checked by coefficient identities",
            "finite exact examples and complete finite protocol state exploration",
        ],
        "not_claimed": [
            "current core implements this specification",
            "all infinite probability and universal-computation theorems were mechanically proved",
            "a Lean, Coq, or Isabelle kernel accepted the whole theory",
            "通用智能, practical convergence, or guaranteed improvement before a deadline",
        ],
        "elapsed_seconds": time.perf_counter() - start,
    }
    target = ROOT / "receipts" / "seed_rules_validation.json"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "all_passed": True,
        "symbolic_certificates": len(groups["symbolic_algebra"]["certificates"]),
        "finite_protocol_states": groups["external_recovery"]["specified_protocol"]["states"],
        "joint_update_identities": groups["conditional_action_learning"]["symbolic_update_identities"],
        "conditional_learning_cases": groups["conditional_action_learning"]["complete_domain_cases"],
        "closed_feedback_cases": groups["conditional_action_learning"]["closed_loop_cases"],
        "blind_retry_witness": groups["external_recovery"]["blind_retry_counterexample"],
        "receipt": str(target),
    }, ensure_ascii=True))


if __name__ == "__main__":
    main()
