"""Value-preserving + identity + operation tests for the CoW containers (§26.6).

These verify the CoW layer in isolation (no experience integration): freeze()
must equal freeze_json on equivalent plain data, byte_length must track
mutations, item identity must be stable for compaction-style eviction, and
deepcopy must share the frozen base while copying only the owned overlay.
"""
import copy

import pytest

from mind_seed.cow import CoWDict, CoWList, thaw_cow
from mind_seed.schema import (FrozenDict, FrozenList, canonical_bytes, freeze_json,
                             sha256_json, thaw_json)


def model():
    return {"kind": "experience-model/1", "pos": 0, "updates": 0,
            "modes": {"data": {"kind": "bytes", "size": 2,
                               "submodels": {"a|b": {"unknown": {"counts": {"x": 1, "y": 2},
                                                                  "total": 3, "weight": 0.25},
                                                     "views": {}, "programs": [{"expr": ["in", "x"],
                                                                                  "weight": 1.0}],
                                                     "buffer": [], "updates": 0},
                                             "c|d": {"unknown": {"counts": {"z": 5},
                                                                  "total": 5, "weight": 0.5},
                                                     "views": {}, "programs": [], "buffer": [],
                                                     "updates": 0}}}},
            "stream": [1, 2, 3], "recent_bits": [0.1, 0.2]}


def assert_value_preserving(cow, plain):
    frozen = cow.freeze()
    expected = freeze_json(plain)
    assert canonical_bytes(frozen) == canonical_bytes(expected)
    assert sha256_json(frozen) == sha256_json(expected)
    assert frozen.byte_length == expected.byte_length
    assert cow.byte_length == expected.byte_length


def test_freeze_roundtrip_unmodified():
    plain = model()
    cow = CoWDict(freeze_json(plain))
    assert_value_preserving(cow, plain)


def test_nested_mutation_value_preserving():
    plain = model()
    cow = CoWDict(freeze_json(plain))
    sub = cow["modes"]["data"]["submodels"]["a|b"]
    sub["unknown"]["counts"]["x"] = 99
    sub["updates"] = 7
    plain["modes"]["data"]["submodels"]["a|b"]["unknown"]["counts"]["x"] = 99
    plain["modes"]["data"]["submodels"]["a|b"]["updates"] = 7
    assert_value_preserving(cow, plain)


def test_byte_length_tracks_mutation():
    plain = model()
    cow = CoWDict(freeze_json(plain))
    before = cow.byte_length
    cow["modes"]["data"]["submodels"]["a|b"]["unknown"]["counts"]["new"] = 12345
    plain["modes"]["data"]["submodels"]["a|b"]["unknown"]["counts"]["new"] = 12345
    assert cow.byte_length == freeze_json(plain).byte_length
    assert cow.byte_length != before


def test_identity_stable_across_iteration():
    cow = CoWDict(freeze_json(model()))
    programs = cow["modes"]["data"]["submodels"]["a|b"]["programs"]
    first = list(programs)
    second = list(programs)
    assert first[0] is second[0]
    target = first[0]
    kept = [item for item in programs if item is not target]
    assert kept == []


def test_identity_eviction_like_compact():
    plain = model()
    cow = CoWDict(freeze_json(plain))
    sub = cow["modes"]["data"]["submodels"]["a|b"]
    programs = sub["programs"]
    target = programs[0]
    sub["programs"] = [item for item in sub["programs"] if item is not target]
    plain["modes"]["data"]["submodels"]["a|b"]["programs"] = []
    assert_value_preserving(cow, plain)


def test_deepcopy_shares_frozen_base():
    base = freeze_json(model())
    cow = CoWDict(base)
    clone = copy.deepcopy(cow)
    assert clone.freeze() == cow.freeze()
    clone["pos"] = 42
    assert cow["pos"] == 0
    assert clone["pos"] == 42


def test_deepcopy_unmodified_is_cheap_and_independent():
    cow = CoWDict(freeze_json(model()))
    clone = copy.deepcopy(cow)
    clone["modes"]["data"]["submodels"]["a|b"]["updates"] = 5
    assert cow["modes"]["data"]["submodels"]["a|b"]["updates"] == 0


def test_rollback_restores_checkpoint():
    plain = model()
    cow = CoWDict(freeze_json(plain))
    checkpoint = copy.deepcopy(cow)
    cow["modes"]["data"]["submodels"]["a|b"]["unknown"]["counts"]["x"] = 999
    cow["stream"].append(4)
    cow.clear()
    cow.update(checkpoint)
    assert_value_preserving(cow, plain)


def test_deepcopy_after_list_grows_past_base():
    plain = model()
    cow = CoWDict(freeze_json(plain))
    cow["stream"].append(4)
    cow["stream"].append(5)
    plain["stream"].extend([4, 5])
    clone = copy.deepcopy(cow)
    assert_value_preserving(clone, plain)
    clone["stream"].append(6)
    assert cow["stream"][-1] == 5


def test_deepcopy_after_structural_delete():
    plain = model()
    cow = CoWDict(freeze_json(plain))
    del cow["modes"]["data"]["submodels"]["c|d"]
    del plain["modes"]["data"]["submodels"]["c|d"]
    cow["stream"].pop()
    plain["stream"].pop()
    clone = copy.deepcopy(cow)
    assert_value_preserving(clone, plain)
    assert "c|d" not in clone["modes"]["data"]["submodels"]


def test_freeze_after_mutation_then_byte_read():
    # byte_length re-caches _cow_bytes on read; freeze() must not mistake that
    # re-cache for "unmodified" and return the stale base.
    plain = model()
    cow = CoWDict(freeze_json(plain))
    cow["pos"] = 24
    plain["pos"] = 24
    _ = cow.byte_length  # re-cache after mutation
    assert_value_preserving(cow, plain)
    cow["stream"].append(9)
    plain["stream"].append(9)
    _ = cow.byte_length
    assert_value_preserving(cow, plain)


def test_dict_operations():
    plain = {"a": 1, "b": {"c": 2}, "d": [1, 2]}
    cow = CoWDict(freeze_json(plain))
    cow["e"] = 5
    plain["e"] = 5
    assert cow.get("a") == 1
    assert cow.get("missing", 9) == 9
    assert "b" in cow
    cow.setdefault("f", 6)
    plain["f"] = 6
    cow.pop("a")
    del plain["a"]
    cow.update({"g": 7})
    plain["g"] = 7
    assert_value_preserving(cow, plain)
    assert len(cow) == len(plain)
    assert set(cow.keys()) == set(plain.keys())


def test_list_operations():
    plain = {"xs": [1, 2, 3, 4], "nested": [{"a": 1}, {"b": 2}]}
    cow = CoWDict(freeze_json(plain))
    xs = cow["xs"]
    xs.append(5)
    plain["xs"].append(5)
    xs.extend([6, 7])
    plain["xs"].extend([6, 7])
    xs.insert(0, 0)
    plain["xs"].insert(0, 0)
    assert xs.pop() == 7
    plain["xs"].pop()
    xs.remove(0)
    plain["xs"].remove(0)
    assert_value_preserving(cow, plain)


def test_list_slice_delete_and_assign():
    plain = {"stream": [1, 2, 3, 4, 5]}
    cow = CoWDict(freeze_json(plain))
    del cow["stream"][:2]
    del plain["stream"][:2]
    assert_value_preserving(cow, plain)
    cow["stream"][1:2] = [9, 9]
    plain["stream"][1:2] = [9, 9]
    assert_value_preserving(cow, plain)


def test_list_slice_read_returns_wrappers():
    cow = CoWDict(freeze_json(model()))
    sub = cow["modes"]["data"]["submodels"]["a|b"]
    sub["buffer"] = [{"features": {"k": 1}}, {"features": {"k": 2}}]
    sliced = sub["buffer"][-1:]
    assert len(sliced) == 1
    sliced[0]["features"]["k"] = 99
    assert sub["buffer"][1]["features"]["k"] == 99


def test_sort_and_reverse():
    plain = {"xs": [3, 1, 2]}
    cow = CoWDict(freeze_json(plain))
    cow["xs"].sort()
    plain["xs"].sort()
    assert_value_preserving(cow, plain)
    cow["xs"].reverse()
    plain["xs"].reverse()
    assert_value_preserving(cow, plain)


def test_clear_and_rebuild():
    plain = model()
    cow = CoWDict(freeze_json(plain))
    cow.clear()
    cow.update({"kind": "experience-model/1", "modes": {}})
    assert_value_preserving(cow, {"kind": "experience-model/1", "modes": {}})


def test_thaw_cow_helpers():
    fd = freeze_json({"a": {"b": 1}})
    cow = thaw_cow(fd)
    assert isinstance(cow, CoWDict)
    assert isinstance(cow["a"], CoWDict)
    fl = freeze_json([{"a": 1}])
    cowlist = thaw_cow(fl)
    assert isinstance(cowlist, CoWList)
    assert isinstance(cowlist[0], CoWDict)


def test_popitem_and_index_count():
    cow = CoWDict(freeze_json({"a": 1, "b": 2}))
    key, value = cow.popitem()
    assert key in ("a", "b")
    lst = CoWList(freeze_json([10, 20, 20, 30]))
    assert lst.index(20) == 1
    assert lst.count(20) == 2