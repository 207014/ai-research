"""Complete-model functional gates (blueprint C1-C8): the restored legs must
actually FUNCTION, and the default (empty legs) must stay bit-identical (P5)."""
import copy

import pytest

from seed.core import CoreConfig, DEFAULT_PROGRAM, Edge, SeedCore

CH = ("in.0", "in.1")
OBS = {"in.0": 1.0, "in.1": -1.0}
TGT = {"in.0": -1.0, "in.1": 1.0}


def _core(**kw):
    kw.setdefault("initial_nodes", 4)
    kw.setdefault("initial_edges", 4)
    return SeedCore(CoreConfig(seed=0, **kw),
                    prediction_channels=CH, action_channels=("act",))


def _step(core, target=TGT):
    core.tick(OBS, forced_actions={"act": 0.0})
    ctx = core.capture_context()
    core.learn(OBS, update=False)
    core.learn_result(ctx, target)


def _live_steps(core, count, *, develop=False):
    for _ in range(count):
        core.tick(OBS, forced_actions={"act": 0.0})
        core.learn(OBS, update=True)
        if develop:
            core.develop()


def _local_grammar(core, ordinals):
    lifetime = core.growth_state.setdefault("lifetime", {})
    for node, ordinal in zip(core.nodes, ordinals):
        lifetime[str(node.uid)] = {"credit": 0.0, "ordinal": ordinal}
    return lifetime


def _local_birth_core():
    core = _core(initial_edges=0, exploration=1.0, proposal_pool=1,
                 growth_amplitude_ratio=0.0)
    _local_grammar(core, [9, 9])  # first two actors each start at add_node
    return core


def test_learning_program_default_equivalence():
    """learn.default=1 program == no program (P5): weights bit-identical."""
    a = _core()
    b = _core()
    b.learning_program = [["const", 0, 1], ["emit", "learn.default", 0], ["halt"]]
    for _ in range(5):
        _step(a)
        _step(b)
    assert a.prediction_weights == b.prediction_weights
    assert [n.bias for n in a.nodes] == [n.bias for n in b.nodes]


def test_learning_program_cannot_disable_floor():
    """Capability floor (owner ruling): learn.default=0 cannot switch off the RTRL
    floor — self-modified learning may augment but must not destroy the ability to
    learn (measured: learn.default=0 collapsed the growth arm to a degenerate predictor)."""
    core = _core()
    core.learning_program = [["const", 0, 0], ["emit", "learn.default", 0], ["halt"]]
    before = copy.deepcopy(core.prediction_weights)
    for _ in range(5):
        _step(core)
    assert core.prediction_weights != before  # RTRL floor still learns despite learn.default=0


def test_learning_program_writes_parameter():
    """set.{slot} proposes a parameter change composed with the RTRL floor.

    It may augment learning, but cannot overwrite the floor's update with an
    absolute value that cancels the just-computed gradient.
    """
    core = _core()
    first_key = sorted(core.prediction_bias)[0]
    before = core.prediction_bias[first_key]
    core.learning_program = [["const", 0, 0.5], ["emit", "set.0", 0],
                             ["const", 0, 0], ["emit", "learn.default", 0], ["halt"]]
    _step(core)
    after = core.prediction_bias[first_key]
    assert after != before
    assert after > before  # the positive proposal is not cancelled by the floor
    assert ("prediction_bias", first_key) in core.last_parameter_credit


def test_prediction_rule_cannot_kill_input_dependence():
    """Capability floor: a constant prediction rule must NOT make the output
    input-independent (the degenerate constant predictor killed next-byte learning).
    The input-dependent neural readout always contributes; the rule only augments."""
    core = _core()
    core.add_result_channel("out.0")
    core.rules["prediction"] = [["const", 0, 0.25], ["emit", "out.0", 0], ["halt"]]
    core.tick(OBS, forced_actions={"act": 0.0})
    p1 = core._predict({"act": 0.0})["out.0"]
    core.learn(OBS, update=False)
    core.tick({"in.0": -1.0, "in.1": 1.0}, forced_actions={"act": 0.0})
    p2 = core._predict({"act": 0.0})["out.0"]
    assert p1 != p2  # floor keeps prediction input-dependent despite constant rule


def test_prediction_rule_delta_is_bounded_and_cannot_saturate_takeover():
    """A self-modified prediction rule may augment the input-dependent readout,
    but an unbounded constant emit must not saturate tanh into an input-independent
    predictor (capability floor: the neural readout always contributes)."""
    core = _core()
    core.add_result_channel("out.0")
    core.rules["prediction"] = [["const", 0, 1e6], ["emit", "out.0", 0], ["halt"]]
    core.tick(OBS, forced_actions={"act": 0.0})
    p1 = core.last_predictions["out.0"]
    core.learn(OBS, update=False)
    core.tick({"in.0": -1.0, "in.1": 1.0}, forced_actions={"act": 0.0})
    p2 = core.last_predictions["out.0"]
    assert p1 != p2
    assert -1.0 <= p1 <= 1.0 and -1.0 <= p2 <= 1.0


def test_full_grammar_proposed():
    """develop uses the complete grammar (>4 families), not the old subset."""
    core = _core(initial_nodes=6, initial_edges=0, exploration=1.0, proposal_pool=1)
    _local_grammar(core, [8, 9, 38, 13, 14, 15])
    _live_steps(core, 48, develop=True)
    cats = {e["category"] for e in core.growth_state["recent"]}
    assert cats >= {"connect", "add_node", "program", "learning_program",
                    "prediction", "selection"}


def test_program_grammar_candidates_valid_and_diverse():
    """C11: expanded program proposals always execute (Done + emit state, never
    Invalid) and are diverse (>2 distinct), so temporal-structure programs are
    reachable — the seed's consequence law selects which survive."""
    import json
    from seed.machine import execute
    core = _core(initial_nodes=4, initial_edges=4)
    inputs = {f"read.bit.{i}": 1.0 for i in range(8)} | {
        "read.present": 1.0, "previous": 0.5, "activation": 0.3, "bias": 0.1}
    codes, found = set(), 0
    for ordinal in range(26 * 60):
        if ordinal % 26 != 12:  # program family index
            continue
        p = core._structured_rewrite(ordinal)
        if p is None:
            continue
        code = p.operations[0]["code"]
        res = execute(code, inputs, fuel=64)
        assert res.status == "Done", (ordinal, res.status)
        assert "state" in res.outputs
        codes.add(json.dumps(code))
        found += 1
    assert found > 0
    assert len(codes) > 2  # generative grammar, not just default / emit-previous


def test_local_program_grammar_can_recombine_one_operand():
    from seed.contact import touches
    from seed.machine import execute, number

    original = [["input", 0, "activation"], ["input", 2, "previous"], ["load", 1, "saved"],
                ["add", 0, 0, 1], ["tanh", 0, 0], ["store", "saved", 0],
                ["emit", "state", 0], ["emit", "action.act", 0], ["halt"]]
    core = _core(initial_nodes=2, initial_edges=0, machine_fuel=len(original))
    actor, = core._contact_indices("act")
    cell = core.nodes[actor]
    cell.program = copy.deepcopy(original)

    def proposed_code(rank):
        operation, = core._structured_rewrite(11 * rank + 7, actor=actor).operations
        assert operation["op"] == "program" and operation["node"] == actor
        return operation["code"]

    assert proposed_code(0) == DEFAULT_PROGRAM
    assert proposed_code(1) == [["input", 0, "previous"], ["emit", "state", 0], ["halt"]]
    for rank in (2, 3, 4):
        assert proposed_code(rank) == core._grow_program(rank, cell.uid)

    input_variants, recombinations = [], []
    for rank in range(5, 8 * 16):
        if rank % 8 < 5:
            continue
        code = proposed_code(rank)
        assert len(code) == len(original)
        changed, = [i for i, (before, after) in enumerate(zip(original, code)) if before != after]
        assert changed in (0, 1, 3)
        assert code[changed][:2] == original[changed][:2]
        if changed < 2:
            input_variants.append(code[changed][2])
        elif code[changed] == ["add", 0, 2, 1]:
            recombinations.append((rank, code))

    assert input_variants and recombinations
    assert all(key not in CH or touches(cell.contact_path, key) for key in input_variants)
    rank, code = recombinations[0]
    core.growth_state.setdefault("lifetime", {})[str(cell.uid)] = {"ordinal": 11 * rank + 7}
    operation, = core.next_rewrite(actor=actor).operations
    assert operation["code"] == code and operation["node"] == actor
    inputs = {"activation": 0.25, "previous": -0.5}
    before = execute(original, inputs, memory={"saved": 0.125}, fuel=len(original))
    after = execute(code, inputs, memory={"saved": 0.125}, fuel=len(original))
    assert before.status == after.status == "Done"
    assert number(before.outputs["state"]) > 0 > number(after.outputs["state"])
    assert after.outputs["state"] == after.outputs["action.act"] == after.state["memory"]["saved"]
    assert cell.program == original
    cell.uid += 100
    assert proposed_code(rank) == code
    code[0][2] = "detached"
    assert cell.program == original


@pytest.mark.parametrize("machine_fuel,tail", [
    (4, [["tanh", 0, 0], ["emit", "state", 0]]),
    (5, [["jz", 0, 1], ["emit", "state", 0]]),
    (5, [["tanh", 0, 0], ["emit", [0], 0]]),
], ids=["over-fuel", "jump", "dynamic-endpoint"])
def test_local_program_mutation_falls_back_outside_its_budget_or_scope(machine_fuel, tail):
    core = _core(initial_nodes=1, initial_edges=0, machine_fuel=machine_fuel)
    cell = core.nodes[0]
    cell.program = [["input", 0, "activation"], ["tanh", 0, 0], *tail, ["halt"]]
    for rank in (5, 6, 7):
        operation, = core._structured_rewrite(11 * rank + 7, actor=0).operations
        assert operation["code"] == core._grow_program(rank, cell.uid)


@pytest.mark.parametrize("error_ema", [0.2, 0.8])
def test_growth_opportunities_rotate_and_only_local_signals_initiate(monkeypatch, error_ema):
    import seed.core as core_module

    unit = core_module._u01

    def sample(seed, namespace, *parts):
        if namespace == "initiate":
            return 0.125 if parts[0] == 32 else 0.5
        return unit(seed, namespace, *parts)

    monkeypatch.setattr(core_module, "_u01", sample)
    core = _core(initial_edges=0, exploration=0.25, proposal_pool=1)
    uids = [node.uid for node in core.nodes]
    sites = _local_grammar(core, [18] * 4)  # local grammar: change program, not cell count
    core.nodes[0].state = 1.0  # strong but expected activity does not request structural work
    sites[str(uids[1])]["contact_error"] = 1.0
    sites[str(uids[2])]["recent_credit"] = 1.0
    core.growth_state.update(error_ema=error_ema, stag_ref={"step": 0, "ema": 0.5},
                             exp_buffer=[{"inputs": OBS, "actions": {"act": 0.0}, "targets": TGT}])

    for step in (7, 8, 16, 24, 32, 40):
        core.step_index = step
        core.develop()

    assert [sites[str(uid)].get("opportunities", 0) for uid in uids] == [2, 1, 1, 1]
    assert [sites[str(uid)].get("initiations", 0) for uid in uids] == [0, 1, 1, 1]
    assert core.search_cursor == 3
    assert [(e["birth_step"], e["initiator_uid"]) for e in core.growth_state["probation"]] == [
        (16, uids[1]), (24, uids[2]), (32, uids[3])]


@pytest.mark.parametrize("ordinal,kind,key", [
    (8, "connect", "source"), (9, "add_node", "parent"),
    (10, "delete_node", "node"), (38, "program", "node"),
])
def test_local_grammar_targets_the_actor_dense_slot_after_node_removal(ordinal, kind, key):
    core = _core(initial_edges=0)
    core.rewrite_candidate(core.propose_rewrite([{"op": "delete_node", "node": 0}]), in_place=True)
    actor = 1
    assert core.nodes[actor].uid != actor
    proposal = core._structured_rewrite(ordinal, actor=actor)
    operation, = proposal.operations
    assert operation["op"] == kind
    assert operation[key] == actor


def test_plasticity_gate_zero_drift():
    """BIO law 1 (C7): with plasticity_gate on, zero error => zero weight drift."""
    core = _core(plasticity_gate=True)
    before = copy.deepcopy(core.prediction_weights)
    # target == prediction => zero error after first settle; feed exact prediction
    core.tick(OBS, forced_actions={"act": 0.0})
    pred = core._predict({"act": 0.0})
    ctx = core.capture_context()
    core.learn(OBS, update=False)
    core.learn_result(ctx, {k: pred[k] for k in CH})  # zero-error target
    assert core.prediction_weights == before


def test_local_growth_preserves_bistable_memory():
    """C9 local autonomy: a local growth edit must NOT wash out a learned bistable
    memory carrier (r_eff>1). Memory is protected by the local attractor, not by
    a global birth exam — 学新不忘旧."""
    from seed.core import Edge
    core = _core(initial_nodes=4, initial_edges=0)
    # node 0 becomes a bistable carrier: strong self-loop => r_eff = 0.85+2.0 > 1
    core.edges.append(Edge(0, 0, 2.0, uid=core._alloc_uid()))
    core.nodes[0].state = 1.0  # held memory = +1
    assert core._node_r_eff(0) > 1.0
    # local growth elsewhere (add a child node), in place, no global exam
    core.rewrite_candidate(core.propose_rewrite([{"op": "add_node"}]), in_place=True)
    # let the body run with no driving input; the carrier must hold its state
    zero = {c: 0.0 for c in CH}
    for _ in range(10):
        core.tick(zero, forced_actions={"act": 0.0})
        core.learn(zero, update=False)
    assert core.nodes[0].state > 0.5  # bistable attractor held the memory


def test_eval_clone_does_not_mutate_shared_experience_memory():
    """Guard: _clone_for_eval(copy_memory=False) shares history, not the writable
    model root; predict-only evaluation (adapt=False, traces=False, update=False) must
    never write into the shared model, and consequence measurement must leave the
    living subject's memory untouched."""
    core = _core(initial_nodes=4, initial_edges=4)
    for _ in range(5):
        core.tick(OBS, forced_actions={"act": 0.0})
        core.learn(OBS, update=True)
    model_before = copy.deepcopy(core.memory["experience_model"])
    clone = core._clone_for_eval(copy_memory=False)
    assert clone.memory["experience_model"] is not core.memory["experience_model"]
    for _ in range(3):
        clone.tick(OBS, forced_actions={"act": 0.0}, traces=False, adapt=False)
        clone.learn(OBS, update=False)
    assert core.memory["experience_model"] == model_before
    assert clone.memory["experience_model"] == model_before
    node = core.nodes[0]
    undo = [{"kind": "parameter", "field": "nodes", "key": node.uid, "attr": "bias",
             "old": node.bias, "new": node.bias + 0.1, "delta": 0.1}]
    core._consequence_multi(undo, core.growth_state["exp_buffer"])
    assert core.memory["experience_model"] == model_before


def test_invalid_node_program_apoptoses_locally_and_life_continues():
    """Life, not software: a self-modified program that becomes non-functional
    (here: unbounded multiplicative memory feedback blowing the VM bit capacity)
    must NOT halt the organism. The bad part is reverted/apoptosed locally and
    the subject keeps living and learning."""
    core = _core(initial_nodes=4, initial_edges=4)
    blowup = [["load", 0, "hold"], ["const", 1, "1e300"], ["mul", 0, 0, 1],
              ["input", 1, "activation"], ["add", 0, 0, 1],
              ["store", "hold", 0], ["emit", "state", 0], ["halt"]]
    core.rewrite_candidate(core.propose_rewrite(
        [{"op": "program", "node": 0, "code": blowup}]), in_place=True)
    steps_before = core.step_index
    for _ in range(12):
        core.tick(OBS, forced_actions={"act": 0.0})
        core.learn(OBS, update=True)
    assert core.step_index == steps_before + 12  # life continued, no halt
    assert core.nodes[0].program == DEFAULT_PROGRAM  # bad part locally reverted
    reasons = [e.get("reason") for e in core.growth_state.get("recent", [])]
    assert "harmful_revert" in reasons or any(
        f.get("reason") == "program_invalid_local_apoptosis"
        for f in core.growth_state.get("forgotten", []))


def test_grow_program_memory_feedback_stays_bounded():
    """Soil law: generated programs with memory feedback must remain total over
    reachable inputs (no exponential blowup past the VM bit capacity)."""
    from seed.machine import execute
    core = _core(initial_nodes=4, initial_edges=4)
    for channel in core.input_weights:
        core.input_weights[channel] = [3.0] * core.node_count
        core.gate_weights[channel] = [3.0] * core.node_count
    checked = 0
    for ordinal in range(26 * 40):
        if ordinal % 26 != 12:
            continue
        proposal = core._structured_rewrite(ordinal)
        if proposal is None:
            continue
        code = proposal.operations[0]["code"]
        if not any(instr[0] == "store" for instr in code):
            continue
        state = None
        for step in range(120):
            inputs = {f"read.bit.{i}": 1.0 for i in range(8)} | {
                "read.present": 1.0, "previous": 1.0, "activation": 100.0, "bias": 3.0}
            result = execute(code, inputs, state=state, fuel=64)
            assert result.status == "Done", (ordinal, step, result.status)
            state = result.state
        checked += 1
    assert checked > 0


def test_legacy_delayed_credit_cannot_award_unattributed_movement():
    """C15 saved parameter movement, not a stable undo or a signed return."""
    core = _core(initial_nodes=4, initial_edges=4)
    for _ in range(4):
        core.tick(OBS, forced_actions={"act": 0.0})
        core.learn(OBS, update=True)
    edge_uid = core.edges[0].uid
    core.growth_state["delayed_credit"] = [{
        "step": core.step_index, "until_step": core.step_index + 1,
        "positions": [["connect", core.nodes[0].uid, core.nodes[1].uid]],
        "new_parameters": [["edges", edge_uid, "weight"]], "acc": 1.0}]
    policy = core._growth_policy()
    h_before = list(policy["h"])
    core.step_index += 2
    core._settle_delayed_credit(core.growth_state)
    assert core.growth_state["delayed_credit"] == []
    assert not core.growth_state.get("families")
    assert policy["h"] == h_before
    receipt = core.growth_state["recent"][-1]
    assert receipt["status"] == "UNKNOWN"
    assert receipt["unknown_reason"] == "missing_identity"
    assert receipt["prediction_advantage"] is None


def _split_parent(core):
    parent = 1
    core.nodes[parent].state = 0.5
    core.prediction_weights[CH[0]][parent] = 1.0
    core.conditional_effects[CH[0]]["act"][parent] = -0.5
    edge = Edge(parent, 2, 0.75, uid=core._alloc_uid())
    core.edges.append(edge)
    return edge


def test_add_node_immediate_undo_restitutes_birth_shares_and_function():
    core = _core(initial_edges=0, growth_amplitude_ratio=0.0)
    edge = _split_parent(core)
    reference = SeedCore.from_state_dict(core.state_dict())
    undo = []
    proposal = core.propose_rewrite([{"op": "add_node", "parent": 1}])
    core.rewrite_candidate(proposal, in_place=True, undo=undo)
    assert core.prediction_weights[CH[0]][1] == core.prediction_weights[CH[0]][-1] == 0.5
    assert core.conditional_effects[CH[0]]["act"][1] == -0.25
    assert core.edges[0].weight == 0.375

    core._apply_undo(undo[0])

    assert core.node_count == reference.node_count
    assert core.prediction_weights == reference.prediction_weights
    assert core.conditional_effects == reference.conditional_effects
    assert [(e.uid, e.weight) for e in core.edges] == [(edge.uid, 0.75)]
    for arm in (core, reference):
        arm.tick(OBS, forced_actions={"act": 0.5}, adapt=False, traces=False)
    assert core.last_logits == reference.last_logits
    assert [n.state for n in core.nodes] == [n.state for n in reference.nodes]


def test_c10_harmful_add_node_revert_is_local_and_uid_robust():
    """Undo refunds the birth shares without copying child learning or erasing parent learning."""
    core = _core(initial_edges=0)
    edge = _split_parent(core)
    parent_uid = core.nodes[1].uid
    undo = []
    proposal = core.propose_rewrite([{"op": "add_node", "parent": 1}])
    core.rewrite_candidate(proposal, in_place=True, undo=undo)
    child_uid = core.nodes[-1].uid
    # Known post-birth deltas, independent of the gradient and clipping.
    core.prediction_weights[CH[0]][1] += 0.125
    core.prediction_weights[CH[0]][-1] -= 0.25
    core.conditional_effects[CH[0]]["act"][1] += 0.0625
    core.edges[0].weight -= 0.125
    core.nodes[1].bias = 0.999
    core.rewrite_candidate(core.propose_rewrite([{"op": "delete_node", "node": 0}]), in_place=True)
    core._apply_undo(undo[0])

    assert all(n.uid != child_uid for n in core.nodes)
    assert core.nodes[0].uid == parent_uid and core.nodes[0].bias == 0.999
    assert core.prediction_weights[CH[0]][0] == 1.125
    assert core.conditional_effects[CH[0]]["act"][0] == -0.4375
    assert [(e.uid, e.weight) for e in core.edges] == [(edge.uid, 0.625)]


def test_c10_probation_ledger_is_json_safe():
    """C10: a probation entry carrying a delete_node undo survives a training-style
    JSON save/load (the node is stored as a plain dict, not a Node instance)."""
    import json
    from seed import persist
    core = _core(initial_nodes=5, initial_edges=4)
    op = {"op": "delete_node", "node": 2}
    undo = [core._capture_undo(op)]
    assert isinstance(undo[0]["node"], dict)
    _, draw = core.draw_rewrite(2)
    core.growth_state["probation"] = [
        {"position": [2], "kind": "delete_node", "ops": [op],
         "until_step": core.step_index + 1, "undo": undo, "draw": draw}]
    blob = json.dumps(core.state_dict(), default=persist._json_default)  # must not raise
    back = SeedCore.from_state_dict(json.loads(blob, object_hook=persist._json_hook))
    entry = back.growth_state["probation"][0]
    assert entry["undo"][0]["uid"] == undo[0]["uid"]
    # the restored undo reconstructs the deleted node locally
    back.rewrite_candidate(back.propose_rewrite([op]), in_place=True)
    n_before = back.node_count
    for u in reversed(entry["undo"]):
        back._apply_undo(u)
    assert back.node_count == n_before + 1


def test_c10_consequence_selection_adjudicates():
    """C10 closed loop: the autonomous grow→consequence→select cycle actually
    adjudicates pieces (beneficial / neutral / harmful_revert), not just admits them."""
    core = _local_birth_core()
    _live_steps(core, 8, develop=True)
    entry, = core.growth_state["probation"]
    _live_steps(core, entry["until_step"] - core.step_index + 1)
    assert core.growth_state["probation"] == []
    receipt = core.growth_state["recent"][-1]
    assert receipt["trial_id"] == list(entry["draw"]["draw_id"])
    assert receipt["reason"] in {"beneficial", "neutral", "harmful_revert", "neutral_revert"}
    assert receipt["prediction_advantage"] is not None


def test_c10_parameter_undo_uid_robust_under_index_shift():
    """C10 async: a parameter undo must restore the right slot by uid even after a
    concurrent delete_node shifts node indices (no stale-index crash/miswrite)."""
    core = _core(initial_nodes=5, initial_edges=4)
    field = "prediction_weights"
    key = sorted(core.prediction_weights)[0]
    target_uid = core.nodes[4].uid
    old = core.prediction_weights[key][4]
    op = {"op": "parameter", "field": field, "key": key, "index": 4, "value": old + 0.5}
    undo = [core._capture_undo(op)]
    core.rewrite_candidate(core.propose_rewrite([op]), in_place=True)
    assert core.prediction_weights[key][4] == old + 0.5
    # concurrent prune deletes node 1 -> the target node shifts from index 4 to 3
    core.rewrite_candidate(core.propose_rewrite([{"op": "delete_node", "node": 1}]), in_place=True)
    for u in reversed(undo):
        core._apply_undo(u)
    idx = next(i for i, n in enumerate(core.nodes) if n.uid == target_uid)
    assert core.prediction_weights[key][idx] == old  # restored on the right node


def test_c10_async_growth_is_not_serially_throttled():
    """C10 async (owner: cells are asynchronous): develop admits multiple pieces
    concurrently on probation instead of one-at-a-time serial hold."""
    core = _local_birth_core()
    parents = [n.uid for n in core.nodes[:2]]
    _live_steps(core, 16, develop=True)
    assert [(e["initiator_uid"], e["kind"]) for e in core.growth_state["probation"]] == [
        (parents[0], "add_node"), (parents[1], "add_node")]


def test_c10_probation_settles_after_json_reload():
    """C10 continuity (能续): a checkpoint saved mid-probation must reload and
    settle without crash — draw_id survives the JSON tuple->list round-trip."""
    import json
    from seed import persist
    core = _local_birth_core()
    _live_steps(core, 8, develop=True)
    entry, = core.growth_state["probation"]
    blob = json.dumps(core.state_dict(), default=persist._json_default)
    back = SeedCore.from_state_dict(json.loads(blob, object_hook=persist._json_hook))
    restored, = back.growth_state["probation"]
    assert tuple(restored["draw"]["draw_id"]) == tuple(entry["draw"]["draw_id"])
    assert restored["initiator_uid"] == entry["initiator_uid"]
    # advance past the window and settle via the real tick path (must not raise)
    back.step_index = restored["until_step"]
    _live_steps(back, 1)
    assert back.growth_state.get("probation") == []


def test_c10_consequence_traceless_clone_preserves_advantage():
    """C10 speed invariant: eligibility traces play no role in the forward error,
    so a traceless consequence clone yields BIT-IDENTICAL advantage A (the clone
    need not copy the O(n^2) traces). Guards the local-counterfactual speedup."""
    core = _core(initial_nodes=6, initial_edges=6)
    _live_steps(core, 40)
    proposal = core.propose_rewrite([{"op": "add_node"}])
    undo = []
    core.rewrite_candidate(proposal, in_place=True, undo=undo)
    exp = core.growth_state["exp_buffer"][-1]
    A_opt = core._consequence(undo, exp)

    def err_of(c):
        c.tick(exp["inputs"], forced_actions=exp["actions"], traces=False)
        p = c.last_predictions or {}
        c.learn(exp["inputs"], update=False)
        return sum(abs(exp["targets"][k] - p.get(k, 0.0)) for k in exp["targets"]) / max(1, len(exp["targets"]))

    cur = SeedCore.from_state_dict(core.state_dict())
    base = SeedCore.from_state_dict(core.state_dict())
    cur.growth_state["probation"] = []
    base.growth_state["probation"] = []
    for u in reversed(undo):
        base._apply_undo(u)
    A_ref = err_of(base) - err_of(cur)
    assert A_opt == A_ref  # traces irrelevant to forward error => exact equality


def _probation_entry(core, kind, position, undo, window_credit=0.0):
    _, draw = core.draw_rewrite(2)
    return {"position": list(position), "kind": kind, "ops": [{"op": kind}],
            "birth_step": core.step_index, "until_step": core.step_index - 1,
            "undo": undo, "draw": draw, "window_credit": window_credit}


def test_c10_selection_measures_unseen_validation(monkeypatch):
    """C10 (owner §一.7): selection measures generalization on UNSEEEN validation
    content, not replayed training (which rewards memorization). The consequence
    must be computed on val_buffer when present."""
    core = _core(initial_nodes=5, initial_edges=4)
    for _ in range(20):
        core.tick(OBS, forced_actions={"act": 0.0})
        core.learn(OBS, update=True)
    val = [{"inputs": {c: 0.3 for c in CH}, "actions": {"act": 0.0}, "targets": TGT}]
    core.growth_state["val_buffer"] = val
    seen = []
    orig = core._consequence_multi

    def spy(undo, buf, k=16):
        seen.append(buf)
        return orig(undo, buf, k)

    monkeypatch.setattr(core, "_consequence_multi", spy)
    node = core.nodes[0]
    undo = [{"kind": "parameter", "field": "nodes", "key": node.uid, "attr": "bias", "old": node.bias}]
    core.growth_state["probation"] = [_probation_entry(core, "parameter", (0, "bias"), undo)]
    core._settle_probation()
    assert core.growth_state["probation"] == []
    assert seen and seen[0] is val  # judged on unseen validation, not the training buffer


def test_c10_neutral_existing_structure_reverted(monkeypatch):
    """Retention + third signal (§17.12): a neutral change to EXISTING structure
    (parameter/rule, no new degree of freedom) is drift that washes learned mappings
    -> reverted regardless of mdiff magnitude (small parameter drift accumulates)."""
    core = _core(initial_nodes=5, initial_edges=4)
    for _ in range(10):
        core.tick(OBS, forced_actions={"act": 0.0})
        core.learn(OBS, update=True)
    node = core.nodes[0]
    undo = [{"kind": "parameter", "field": "nodes", "key": node.uid, "attr": "bias", "old": node.bias}]
    monkeypatch.setattr(core, "_consequence_multi", lambda u, b, k=16: (0.0, 0.2))
    core.growth_state["probation"] = [_probation_entry(core, "parameter", (0, "bias"), undo)]
    core._settle_probation()
    assert core.growth_state["recent"][-1]["reason"] == "neutral_revert"


def test_c10_neutral_new_dof_kept(monkeypatch):
    """Retention + third signal: a neutral NEW degree of freedom (add_node/connect)
    is free capacity / potential beneficial exploration -> kept (not killed at birth;
    reaped later only if it never earns lifetime credit)."""
    core = _core(initial_nodes=5, initial_edges=4)
    for _ in range(10):
        core.tick(OBS, forced_actions={"act": 0.0})
        core.learn(OBS, update=True)
    edge = core.edges[0]
    undo = [{"kind": "connect", "new_uid": edge.uid}]
    monkeypatch.setattr(core, "_consequence_multi", lambda u, b, k=16: (0.0, 0.0))
    entry = _probation_entry(core, "connect", (0, 1), undo)
    entry["new_parameters"] = [["edges", edge.uid, "weight"]]
    core.growth_state["probation"] = [entry]
    core._settle_probation()
    assert core.growth_state["recent"][-1]["reason"] == "neutral"
