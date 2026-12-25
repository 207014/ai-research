"""Credit-root enumeration memoized on immutable frozen subtrees.

Reference: a plain recursive walk with the same merge rule (earliest int clock,
an int beats a non-int). Data here keeps non-int clocks to ``None`` only, so the
reference is order independent; the only order-sensitive case (two distinct
non-int clocks for one cid) is unobservable to every caller.
"""

from mind_seed.credit import KNOWN_KERNELS, NUMERIC_KERNEL, CreditRef, collect_credit_roots
from mind_seed.schema import FrozenDict, FrozenList, freeze_json


def cid(tag):
    return (tag * 64)[:64]


def descriptor(tag, clock):
    return {"kernel": NUMERIC_KERNEL, "cid": cid(tag), "terminal_clock": clock}


def reference(value):
    found = {}

    def merge(key, clock):
        if key not in found or (isinstance(clock, int)
                                and (not isinstance(found[key], int) or clock < found[key])):
            found[key] = clock

    def visit(item):
        if isinstance(item, CreditRef):
            merge(item.cid, item.get("terminal_clock"))
        elif isinstance(item, dict):
            if item.get("kernel") in KNOWN_KERNELS and isinstance(item.get("cid"), str):
                merge(item["cid"], item.get("terminal_clock"))
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    return found


def shared_subtree():
    return freeze_json({
        "records": [{"context": {"credit": descriptor("a", 9)}},
                    {"context": {"credit": descriptor("b", None)}},
                    {"nested": [[descriptor("a", 4)], {"deep": descriptor("c", 7)}]}],
        "plain": "x", "count": 3,
    })


def state_with(shared):
    live = CreditRef({"kernel": NUMERIC_KERNEL, "cid": cid("a"), "terminal_clock": 2}, None)
    return {"core": {"credit_ref": live}, "first": shared, "again": [shared, (shared,)],
            "open": [descriptor("b", 5), descriptor("d", None)],
            "foreign": {"kernel": "unknown", "cid": cid("e"), "terminal_clock": 1}}


def test_equals_reference_definition():
    for value in (state_with(shared_subtree()), shared_subtree(), [], {}, descriptor("f", 1)):
        assert collect_credit_roots(value) == reference(value)
    result = collect_credit_roots(state_with(shared_subtree()))
    assert result == {cid("a"): 2, cid("b"): 5, cid("c"): 7, cid("d"): None}


def test_shared_frozen_subtree_is_not_descended_twice(monkeypatch):
    shared = shared_subtree()
    inside, frozen_dicts = set(), set()

    def mark(item):
        if isinstance(item, (FrozenDict, FrozenList)):
            inside.add(id(item))
            if isinstance(item, dict):
                frozen_dicts.add(id(item))
            for child in (item.values() if isinstance(item, dict) else item):
                mark(child)

    mark(shared)
    assert len(frozen_dicts) == 11
    visited = []
    original = FrozenDict.values

    def counted(self):
        visited.append(id(self))
        return original(self)

    monkeypatch.setattr(FrozenDict, "values", counted)
    first = collect_credit_roots(state_with(shared))
    descended = [node for node in visited if node in inside]
    # Three occurrences of the subtree, each frozen dict descended exactly once.
    assert sorted(descended) == sorted(frozen_dicts)
    visited.clear()
    second = collect_credit_roots({"later": shared, "other": state_with(shared)})
    assert [node for node in visited if node in inside] == []
    assert first == second == reference(state_with(shared))


def test_caller_mutation_of_result_does_not_change_later_results():
    shared = shared_subtree()
    expected = reference(shared)
    result = collect_credit_roots(shared)
    result[cid("a")] = -1
    result["forged"] = 0
    result.pop(cid("c"))
    assert collect_credit_roots(shared) == expected
    assert collect_credit_roots({"x": shared}) == expected


def test_frozen_node_with_mutable_child_is_never_memoized():
    held = [descriptor("a", 3)]
    outer = FrozenDict({"held": held, "inner": FrozenDict({"d": FrozenDict(descriptor("b", 8))})})
    assert collect_credit_roots(outer) == {cid("a"): 3, cid("b"): 8}
    held.append(descriptor("c", 1))
    assert collect_credit_roots(outer) == reference(outer) == {cid("a"): 3, cid("b"): 8, cid("c"): 1}
