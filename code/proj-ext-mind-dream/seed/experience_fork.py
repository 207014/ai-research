"""C17 experience snapshots and local undo ownership, without copying life.

Core integration contract (the core call sites are maintained separately):
    from seed import experience_fork
    # Replace the entire memory if/else in _clone_for_eval:
    clone.memory = experience_fork.fork_memory(self.memory, copy_memory=copy_memory)
    # At the start of _apply_undo, before assigning ANY payload field:
    u = experience_fork.detach_undo(u)

Ownership contract: mutate experience through observe/merge_equivalent/
compact_state, or replace root fields (as experience rewrites/undo do). Nested
containers and historical rows are borrowed read-only; arbitrary direct nested
edits require explicit ownership first. This is NOT a transparent dict/list CoW
layer. In particular dict(model) alone is not an independent writable model.

freeze_model leaves the live representation unchanged: its private snapshot
wraps native buffers as shared prefixes with FIXED visible lengths. The live
list may append; a fork appends private immutable blocks. Compaction must own
even a native list before deleting from it. Otherwise a live deletion would
invalidate frozen indices. Only root/mode/submodel paths are copied, never
historical rows, count tables, or program populations. Cost is O(number of
modes/submodels), not O(lifetime records). Existing external references to old
buffer rows must respect the read-only contract; aliases cannot be revoked.
Helpers are for the single-threaded core, not concurrency.

copy_memory=False shares ordinary memory values read-only; root replacements
and detached undo remain safe. True deep-copies ordinary memory for a selected
writing shadow, once per fork, never the experience model. Reuse that shadow
across ticks. Explicit deepcopy/state_dict exports materialize plain lists;
full export costs O(history), and must not be used as a per-tick snapshot.
"""

from __future__ import annotations

import copy
import itertools
import operator
from collections.abc import Sequence


class _History(Sequence):
    """Immutable prefix plus at most 64 new rows; no per-append history copy.

    Initial plain buffers are adopted, not walked. Historical rows are immutable
    by the experience writer contract. Iteration is iterative even on old lives.
    """

    __slots__ = ("_prefix", "_prefix_size", "_tail")
    _BLOCK = 64

    def __init__(self, prefix, tail=(), *, prefix_size=None):
        self._prefix = prefix
        self._prefix_size = len(prefix) if prefix_size is None else prefix_size
        self._tail = tail

    def __len__(self):
        return self._prefix_size + len(self._tail)

    def appended(self, entry):
        if len(self._tail) < self._BLOCK:
            # The native prefix may have grown on the live branch since the
            # snapshot. Never recapture len(prefix) here, even for size zero.
            return _History(self._prefix, self._tail + (entry,),
                            prefix_size=self._prefix_size)
        return _History(self, (entry,))

    def __iter__(self):
        tails, prefix, size = [], self, 0
        while isinstance(prefix, _History):
            tails.append(prefix._tail)
            size = prefix._prefix_size
            prefix = prefix._prefix
        yield from itertools.islice(prefix, size)
        for tail in reversed(tails):
            yield from tail

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("experience history index out of range")
        node = self
        while isinstance(node, _History):
            if index >= node._prefix_size:
                return node._tail[index - node._prefix_size]
            node = node._prefix
        return node[index]

    def __eq__(self, other):
        if not isinstance(other, Sequence):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    def __deepcopy__(self, memo):
        # The existing core.state_dict deepcopy is the plain-JSON boundary.
        result = []
        memo[id(self)] = result
        result.extend(copy.deepcopy(value, memo) for value in self)
        return result


class _Snapshot:
    __slots__ = ("_model",)

    def __init__(self, model):
        self._model = dict(model)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self


def freeze_model(model):
    """Capture now; future supported writes to the source cannot change it.

    Seal only the snapshot's metadata paths; source identities/types stay the
    same. Native buffers remain appendable on the source while the snapshot
    sees only their captured prefix. No history is walked or copied. The opaque
    snapshot can be reused for any number of forks (forking it is O(root keys)).
    """
    if isinstance(model, _Snapshot):
        return model
    modes = None
    for name, item in model.get("modes", {}).items():
        subs = None
        for signature, sub in item["submodels"].items():
            if not isinstance(sub["buffer"], _History):
                if subs is None:
                    subs = dict(item["submodels"])
                subs[signature] = dict(sub, buffer=_History(sub["buffer"]))
        if subs is not None:
            if modes is None:
                modes = dict(model["modes"])
            modes[name] = dict(item, submodels=subs)
    snapshot = _Snapshot(model)
    if modes is not None:
        snapshot._model["modes"] = modes
    return snapshot


def fork_model(model):
    """Writable experience root over a frozen prefix; use supported writers."""
    return dict(freeze_model(model)._model)


def fork_memory(memory, *, copy_memory=False):
    """Fork experience independently; optionally own ordinary mutable values."""
    result = dict(memory)
    if copy_memory:
        ordinary = {key: value for key, value in memory.items() if key != "experience_model"}
        result.update(copy.deepcopy(ordinary))
    if "experience_model" in memory:
        result["experience_model"] = fork_model(memory["experience_model"])
    return result


def detach_undo(payload):
    """Own ONE local record before restoring it; never loan its mutable fields.

    Covers program/code, VM state/inputs/refs, rule code, learning paths/values,
    ordinary memory, and experience fields. Repeated undo and fork-of-fork undo
    can thus consume the same authoritative record without mutating it.
    """
    return copy.deepcopy(payload)
