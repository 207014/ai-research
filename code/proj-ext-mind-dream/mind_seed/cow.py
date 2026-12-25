"""Copy-on-write JSON containers over a frozen base (§26.6 / I2).

A CoW container shares its frozen base by identity and thaws a child only when
that child is accessed for mutation. Unchanged siblings stay frozen and are
shared O(1) on re-freeze, so a write batch re-serializes only the changed
sub-tree. ``copy.deepcopy`` of a container shares the frozen base and copies
only the owned overlay, giving O(1) rollback checkpoints for a fresh model.

Value-preserving: ``freeze()`` produces exactly the canonical bytes/digest of
``freeze_json`` on the equivalent plain data. Item identity is stable across
repeated access and iteration (wrappers are cached by frozen-child identity),
which the experience compaction's ``item is not program`` eviction relies on.
"""

from __future__ import annotations

from .schema import (FrozenDict, FrozenList, canonical_bytes, freeze_json,
                     _text_bytes)


def _is_frozen(value):
    return isinstance(value, (FrozenDict, FrozenList))


def _child_bytes(value):
    if isinstance(value, (FrozenDict, FrozenList, CoWDict, CoWList)):
        return value.byte_length
    return len(canonical_bytes(value))


def _cow_coerce(value, parent, key):
    """Keep the whole tree CoW: a plain dict/list assigned into a CoW container
    is converted recursively so every descendant is linked and a nested write
    invalidates the ancestor byte cache (no plain/CoW mixing boundary)."""
    if isinstance(value, _CoWBase):
        value._cow_link(parent, key)
        return value
    if isinstance(value, FrozenDict):
        return CoWDict(value, parent, key)
    if isinstance(value, FrozenList):
        return CoWList(value, parent, key)
    if isinstance(value, dict):
        wrapper = CoWDict({}, parent, key)
        for k, v in value.items():
            dict.__setitem__(wrapper, k, _cow_coerce(v, wrapper, k))
        return wrapper
    if isinstance(value, (list, tuple)):
        wrapper = CoWList([], parent, key)
        for i, v in enumerate(value):
            list.append(wrapper, _cow_coerce(v, wrapper, i))
        return wrapper
    return value


class _CoWBase:
    _cow_parent = None
    _cow_key = None
    _cow_bytes = None
    # Dirty tracks "mutated since the frozen base" and is NEVER cleared by a
    # byte_length read. _cow_bytes cannot serve this role: byte_length re-caches
    # it on read, so a mutated-then-measured container would look unmodified and
    # freeze() would wrongly return the stale base.
    _cow_dirty = False

    def _cow_invalidate(self):
        node = self
        while node is not None:
            node._cow_bytes = None
            node._cow_dirty = True
            node = node._cow_parent

    def _cow_link(self, parent, key):
        self._cow_parent = parent
        self._cow_key = key

    def __deepcopy__(self, memo):
        clone = self._cow_clone()
        memo[id(self)] = clone
        return clone

    def _cow_clone(self):
        raise NotImplementedError


class CoWDict(_CoWBase, dict):
    def __init__(self, base, parent=None, key=None):
        dict.__init__(self, base)
        self._cow_base = base if isinstance(base, FrozenDict) else None
        self._cow_wrap = {}
        self._cow_parent = parent
        self._cow_key = key
        self._cow_bytes = base.byte_length if isinstance(base, FrozenDict) else None

    def _cow_wrap_child(self, key, value):
        if _is_frozen(value):
            wrapper = self._cow_wrap.get(id(value))
            if wrapper is None:
                cls = CoWDict if isinstance(value, FrozenDict) else CoWList
                wrapper = cls(value, self, key)
                self._cow_wrap[id(value)] = wrapper
            return wrapper
        return value

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        if _is_frozen(value):
            wrapper = self._cow_wrap_child(key, value)
            dict.__setitem__(self, key, wrapper)
            return wrapper
        return value

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key, value):
        value = _cow_coerce(value, self, key)
        dict.__setitem__(self, key, value)
        self._cow_invalidate()

    def __delitem__(self, key):
        dict.__delitem__(self, key)
        self._cow_invalidate()

    def __iter__(self):
        for key in dict.__iter__(self):
            yield key

    def items(self):
        for key in list(dict.keys(self)):
            yield key, self[key]

    def values(self):
        for key in list(dict.keys(self)):
            yield self[key]

    def keys(self):
        return dict.keys(self)

    def __contains__(self, key):
        return dict.__contains__(self, key)

    def __len__(self):
        return dict.__len__(self)

    def pop(self, key, *default):
        if key in self:
            value = self[key]
            del self[key]
            return value
        if default:
            return default[0]
        raise KeyError(key)

    def popitem(self):
        key = next(iter(self))
        value = self[key]
        del self[key]
        return key, value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, other=(), **kwargs):
        if isinstance(other, dict):
            for key in other:
                self[key] = other[key]
        else:
            for key, value in other:
                self[key] = value
        for key, value in kwargs.items():
            self[key] = value

    def clear(self):
        dict.clear(self)
        self._cow_wrap.clear()
        self._cow_invalidate()

    def copy(self):
        return self.__deepcopy__({})

    def _cow_clone(self):
        # Build from the CURRENT items, not the base: initializing from the base
        # then overlaying resurrects keys deleted since the base was frozen.
        # The base is shared by reference only for freeze()'s unmodified fast path.
        clone = CoWDict({})
        clone._cow_base = self._cow_base
        for key in dict.keys(self):
            value = dict.__getitem__(self, key)
            if isinstance(value, _CoWBase):
                value = value.__deepcopy__({})
                value._cow_link(clone, key)
            dict.__setitem__(clone, key, value)
        clone._cow_bytes = self._cow_bytes
        clone._cow_dirty = self._cow_dirty
        return clone

    @property
    def byte_length(self):
        if self._cow_bytes is None:
            total = 2
            for index, key in enumerate(sorted(dict.keys(self))):
                if index:
                    total += 1
                total += len(_text_bytes(key)) + 1
                total += _child_bytes(dict.__getitem__(self, key))
            self._cow_bytes = total
        return self._cow_bytes

    def freeze(self):
        if self._cow_base is not None and not self._cow_dirty:
            return self._cow_base
        return freeze_json({key: dict.__getitem__(self, key) for key in dict.keys(self)})

    def __repr__(self):
        return f"CoWDict({dict.__repr__(self)})"


class CoWList(_CoWBase, list):
    def __init__(self, base, parent=None, key=None):
        list.__init__(self, base)
        self._cow_base = base if isinstance(base, FrozenList) else None
        self._cow_wrap = {}
        self._cow_parent = parent
        self._cow_key = key
        self._cow_bytes = base.byte_length if isinstance(base, FrozenList) else None

    def _cow_wrap_child(self, index, value):
        if _is_frozen(value):
            wrapper = self._cow_wrap.get(id(value))
            if wrapper is None:
                cls = CoWDict if isinstance(value, FrozenDict) else CoWList
                wrapper = cls(value, self, index)
                self._cow_wrap[id(value)] = wrapper
            return wrapper
        return value

    def _cow_at(self, index):
        value = list.__getitem__(self, index)
        if _is_frozen(value):
            wrapper = self._cow_wrap_child(index, value)
            list.__setitem__(self, index, wrapper)
            return wrapper
        return value

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._cow_at(i) for i in range(*index.indices(len(self)))]
        return self._cow_at(index)

    def __setitem__(self, index, value):
        if isinstance(index, slice):
            list.__setitem__(self, index, [_cow_coerce(v, self, i) for i, v in enumerate(value)])
        else:
            list.__setitem__(self, index, _cow_coerce(value, self, index))
        self._cow_invalidate()

    def __delitem__(self, index):
        list.__delitem__(self, index)
        self._cow_invalidate()

    def __iter__(self):
        for index in range(len(self)):
            yield self._cow_at(index)

    def __len__(self):
        return list.__len__(self)

    def __contains__(self, value):
        return list.__contains__(self, value)

    def append(self, value):
        value = _cow_coerce(value, self, len(self))
        list.append(self, value)
        self._cow_invalidate()

    def extend(self, values):
        for value in values:
            self.append(value)

    def insert(self, index, value):
        value = _cow_coerce(value, self, index)
        list.insert(self, index, value)
        self._cow_invalidate()

    def pop(self, index=-1):
        value = self[index]
        del self[index]
        return value

    def remove(self, value):
        for index in range(len(self)):
            if list.__getitem__(self, index) is value or list.__getitem__(self, index) == value:
                del self[index]
                return
        raise ValueError("list.remove(x): x not in list")

    def clear(self):
        list.clear(self)
        self._cow_wrap.clear()
        self._cow_invalidate()

    def sort(self, *, key=None, reverse=False):
        items = [self[i] for i in range(len(self))]
        items.sort(key=key, reverse=reverse)
        list.__init__(self, items)
        self._cow_invalidate()

    def reverse(self):
        items = [self[i] for i in range(len(self))]
        items.reverse()
        list.__init__(self, items)
        self._cow_invalidate()

    def index(self, value, *args):
        for index in range(len(self)):
            item = self._cow_at(index)
            if item is value or item == value:
                return index
        raise ValueError(f"{value!r} is not in list")

    def count(self, value):
        return sum(1 for item in self if item is value or item == value)

    def copy(self):
        return self.__deepcopy__({})

    def _cow_clone(self):
        # Append the CURRENT items: initializing from the base then assigning by
        # index raises IndexError once the list grew past the base, and leaves
        # stale trailing base items once it shrank. The base is shared by
        # reference only for freeze()'s unmodified fast path.
        clone = CoWList([])
        clone._cow_base = self._cow_base
        for index in range(list.__len__(self)):
            value = list.__getitem__(self, index)
            if isinstance(value, _CoWBase):
                value = value.__deepcopy__({})
                value._cow_link(clone, index)
            list.append(clone, value)
        clone._cow_bytes = self._cow_bytes
        clone._cow_dirty = self._cow_dirty
        return clone

    @property
    def byte_length(self):
        if self._cow_bytes is None:
            total = 2
            for index in range(list.__len__(self)):
                if index:
                    total += 1
                total += _child_bytes(list.__getitem__(self, index))
            self._cow_bytes = total
        return self._cow_bytes

    def freeze(self):
        if self._cow_base is not None and not self._cow_dirty:
            return self._cow_base
        return freeze_json([list.__getitem__(self, index) for index in range(len(self))])

    def __repr__(self):
        return f"CoWList({list.__repr__(self)})"


_MISSING = object()


def thaw_cow(value):
    """Wrap frozen JSON in CoW containers; plain data is returned thawed."""
    if isinstance(value, FrozenDict):
        return CoWDict(value)
    if isinstance(value, FrozenList):
        return CoWList(value)
    from .schema import thaw_json
    return thaw_json(value)