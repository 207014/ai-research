"""Apply delayed causal returns to the original birth's grace decision."""

import copy
import hashlib
import json
import math


_KINDS = {"add_node": "node", "connect": "edge"}


def _birth_pieces(entry):
    for undo in entry.get("undo", ()):
        kind = _KINDS.get(undo["kind"])
        if kind and undo.get("new_uid") is not None:
            yield kind, undo["new_uid"]


def _same_birth(record, entry):
    return (record.get("trial_id") == entry.get("trial_id")
            and record.get("identity") == entry.get("identity"))


def _identity_current(core, identity):
    kind, uid = identity[:2]
    return core._delayed_piece_identity([{"kind": kind, "new_uid": uid}]) == identity


def register_neutral_grace(core, ledger):
    grace = core.growth_state.setdefault("neutral_grace", [])
    registered = []
    for kind, uid in _birth_pieces(ledger):
        existing = next((g for g in grace if g["kind"] == kind and g["uid"] == uid
                         and g.get("survival") and _same_birth(g["survival"], ledger)), None)
        if existing is None:
            record = copy.deepcopy({key: ledger.get(key) for key in ("identity", "trial_id", "wires")})
            record["status"] = "PENDING"
            existing = {"step": ledger["step"], "kind": kind, "uid": uid, "survival": record}
            if kind == "node":
                existing["split"] = next(u for u in ledger["undo"] if u.get("new_uid") == uid)
            grace.append(existing)
        registered.append(existing)
    return registered


def _work_fingerprint(core, identity):
    kind, uid = identity[:2]
    if kind == "connect":
        work = [next(edge.weight for edge in core.edges if edge.uid == uid)]
    else:
        index, node = next((i, n) for i, n in enumerate(core.nodes) if n.uid == uid)
        work = [node.bias,
                [{c: row[index] for c, row in weights.items()}
                 for weights in (core.input_weights, core.gate_weights, core.prediction_weights)],
                {c: {a: row[index] for a, row in effects.items()}
                 for c, effects in core.conditional_effects.items()},
                sorted((e.uid, e.weight) for e in core.edges if index in (e.source, e.target))]
    # Structure is checked separately by identity; runtime state and traces are not work.
    return hashlib.sha256(json.dumps(work, sort_keys=True, allow_nan=False).encode()).hexdigest()


def settle_neutral_return(core, entry, result, unknown):
    settled = 0
    for grace in core.growth_state.get("neutral_grace", ()):
        record = grace.get("survival")
        if not record or record["status"] != "PENDING" or not _same_birth(record, entry):
            continue
        identity = record["identity"]
        reason = unknown
        if not identity:
            reason = "missing_identity"
        elif entry.get("invalidated") or not _identity_current(core, identity):
            reason = "piece_changed"
        elif record["wires"] != core._delayed_credit_wires():
            reason = "channels_changed"
        elif reason is None and (result is None or not math.isfinite(result)):
            reason = "missing_return"
        if reason is not None:
            record.update(status="UNKNOWN", unknown_reason=reason)
        else:
            record.update(status="APPLIED", causal_return=result,
                          work=_work_fingerprint(core, identity))
        settled += 1
    return settled


def neutral_reap_decision(core, grace, *, advantage_epsilon):
    """Return hold, keep (retire grace), reap (still gated), or ordinary."""
    piece = grace.get("kind"), grace.get("uid")
    record = grace.get("survival") or {}
    identity = record.get("identity")
    if (record.get("unknown_reason") == "piece_changed"
            or (identity and ((_KINDS[identity[0]], identity[1]) != piece
                              or not _identity_current(core, identity)))):
        return "keep"

    # Legacy and joint births can match pending evidence by UID, even without
    # an isolatable identity. A missing ledger cannot produce more evidence.
    if any(piece in _birth_pieces(entry) for entry in core.growth_state.get("delayed_credit", ())):
        return "hold"

    # The historical reaper protects carrier nodes; also protect their self-loops.
    if piece[0] == "edge":
        edge = next((e for e in core.edges if e.uid == piece[1]), None)
        if edge is not None and edge.source == edge.target and core._node_r_eff(edge.target) > 1.0:
            return "keep"

    if record.get("status") != "APPLIED" or record["wires"] != core._delayed_credit_wires():
        return "ordinary"
    if record["work"] != _work_fingerprint(core, identity):
        return "keep"
    result = record["causal_return"]
    if result > advantage_epsilon:
        return "keep"
    if result < -advantage_epsilon:
        return "reap"
    return "ordinary"
