"""Settled-ledger index and read-only lifetime mapping (SPEC §26.1/§26.2, BUILD_H H3).

``Hamt`` is a persistent, content-addressed hash array mapped trie (fanout 16,
four sha256 bits per level — S-class format constants): each node is an immutable
``hidx_<sha>`` object, ``put_many`` returns a new root and never mutates a shared
node, so a flush costs O(batch x log16 n) new nodes. ``LifeMap`` is the read-only
``Mapping`` face of the runtime's records/evaluations: a hot dict, an unflushed
settled tail, then the cold index. Keyed lookup is O(log n) and cross-checks the
c:/e:/l: keys against one another before returning (§26.2); full iteration is
O(lifetime) and exists only for teaching tools and audit.
"""

from __future__ import annotations

from collections.abc import Mapping

from .history import DEFAULT_HISTORY_STORE
from .schema import sha256_bytes, thaw_json


def full_records(state):
    """Materialize the full logical records table from a storage-format state
    (hot dict + settled tail + cold chain). For teaching/audit tools and restore
    validation, never the life hot path."""
    records = dict(state["records"])
    settled = state.get("settled")
    if isinstance(settled, dict):
        for item in [*settled.get("tail", []),
                     *DEFAULT_HISTORY_STORE.settled_items(settled.get("head"))]:
            records.update(thaw_json(item["records"]))
    return records


def full_evaluations(state):
    """Materialize the full logical evaluations table from a storage-format state."""
    evaluations = dict(state["evaluations"])
    settled = state.get("settled")
    if isinstance(settled, dict):
        for item in [*settled.get("tail", []),
                     *DEFAULT_HISTORY_STORE.settled_items(settled.get("head"))]:
            evaluations[item["evaluation_id"]] = thaw_json(item["evaluation"])
    return evaluations


class Hamt:
    """Persistent content-addressed HAMT over a HistoryStore's index nodes."""

    FANOUT = 16
    MAX_DEPTH = 64  # sha256 hex nibbles; a full collision falls back to a bucket

    def __init__(self, store):
        self.store = store

    @staticmethod
    def _hash(key):
        return sha256_bytes(key.encode("utf-8"))

    @staticmethod
    def _nibble(digest, depth):
        return int(digest[depth], 16)

    @staticmethod
    def _leaf(entries):
        return {"kind": "leaf", "entries": sorted(entries, key=lambda entry: entry[0])}

    def get(self, root, key):
        """Return the (segment cid, position) for ``key``, or None."""
        if root is None:
            return None
        digest = self._hash(key)
        depth = 0
        node = self.store.resolve_index(root)
        while node["kind"] == "branch":
            bit = 1 << self._nibble(digest, depth)
            bitmap = node["bitmap"]
            if not bitmap & bit:
                return None
            index = bin(bitmap & (bit - 1)).count("1")
            depth += 1
            node = self.store.resolve_index(node["children"][index])
        for entry_key, value in node["entries"]:
            if entry_key == key:
                return tuple(value)
        return None

    def put_many(self, root, items):
        """Insert (key, (cid, position)) pairs, returning the new root cid."""
        for key, value in items:
            root = self._insert(root, key, list(value), self._hash(key), 0)
        return root

    def _insert(self, root, key, value, digest, depth):
        if root is None:
            return self.store.put_index({"kind": "leaf", "entries": [[key, value]]})
        node = self.store.resolve_index(root)
        if node["kind"] == "leaf":
            entries = [list(entry) for entry in node["entries"]]
            for index, (entry_key, _) in enumerate(entries):
                if entry_key == key:
                    entries[index] = [key, value]
                    return self.store.put_index(self._leaf(entries))
            if depth >= self.MAX_DEPTH:
                return self.store.put_index(self._leaf([*entries, [key, value]]))
            return self._split([*entries, [key, value]], depth)
        bit = 1 << self._nibble(digest, depth)
        bitmap = node["bitmap"]
        children = list(node["children"])
        index = bin(bitmap & (bit - 1)).count("1")
        if bitmap & bit:
            children[index] = self._insert(children[index], key, value, digest, depth + 1)
        else:
            children.insert(index, self.store.put_index(
                {"kind": "leaf", "entries": [[key, value]]}))
            bitmap |= bit
        return self.store.put_index({"kind": "branch", "bitmap": bitmap, "children": children})

    def _split(self, entries, depth):
        groups = {}
        for key, value in entries:
            groups.setdefault(self._nibble(self._hash(key), depth), []).append([key, value])
        if len(groups) == 1:
            nibble = next(iter(groups))
            child = self._build(groups[nibble], depth + 1)
            return self.store.put_index(
                {"kind": "branch", "bitmap": 1 << nibble, "children": [child]})
        children, bitmap = [], 0
        for nibble in sorted(groups):
            children.append(self._build(groups[nibble], depth + 1))
            bitmap |= 1 << nibble
        return self.store.put_index({"kind": "branch", "bitmap": bitmap, "children": children})

    def _build(self, entries, depth):
        if len(entries) == 1 or depth >= self.MAX_DEPTH:
            return self.store.put_index(self._leaf(entries))
        return self._split(entries, depth)

    def keys(self, root):
        """All keys in the trie (O(nodes); audit only)."""
        out, stack = [], [root] if root is not None else []
        while stack:
            node = self.store.resolve_index(stack.pop())
            if node["kind"] == "branch":
                stack.extend(node["children"])
            else:
                out.extend(entry[0] for entry in node["entries"])
        return out


class LifeMap(Mapping):
    """Read-only mapping over hot dict + settled tail + cold HAMT index.

    ``field`` selects what a settled item exposes: ``record`` (one entry per
    command, keyed by command_id) or ``evaluation`` (one entry per evaluation_id).
    Writes never go through here; the Runtime's transaction path owns the hot
    dict and the settlement hand-off.
    """

    def __init__(self, store, hot, tail, index_root, head, *, prefix, field, tail_index=None):
        self.store = store
        self.hot = hot
        self.tail = tail
        self.index_root = index_root
        self.head = head
        self.prefix = prefix
        self.field = field
        self.hamt = Hamt(store)
        if tail_index is None:
            tail_index = {}
            for item in tail:
                for cid in item["records"]:
                    tail_index["c:" + cid] = item
                tail_index["e:" + item["evaluation_id"]] = item
                lesson = item["evaluation"].get("lesson_id")
                if lesson is not None:
                    tail_index["l:" + lesson] = item
        self.tail_index = tail_index

    def _item_pairs(self, item):
        if self.field == "record":
            return list(item["records"].items())
        return [(item["evaluation_id"], item["evaluation"])]

    def _cross_check(self, item, cid, position):
        location = (cid, position)
        if self.hamt.get(self.index_root, "e:" + item["evaluation_id"]) != location:
            raise ValueError("settled index keys disagree on their item")
        for command_id in item["records"]:
            if self.hamt.get(self.index_root, "c:" + command_id) != location:
                raise ValueError("settled index keys disagree on their item")
        lesson = item["evaluation"].get("lesson_id")
        if lesson is not None and self.hamt.get(self.index_root, "l:" + lesson) != location:
            raise ValueError("settled index keys disagree on their item")

    def _cold(self, key):
        location = self.hamt.get(self.index_root, self.prefix + key)
        if location is None:
            return None
        cid, position = location
        item = self.store.settled_item(cid, position)
        self._cross_check(item, cid, position)
        return item

    def _cross_check_tail(self, item):
        if self.tail_index.get("e:" + item["evaluation_id"]) is not item:
            raise ValueError("settled index keys disagree on their item")
        for cid in item["records"]:
            if self.tail_index.get("c:" + cid) is not item:
                raise ValueError("settled index keys disagree on their item")
        lesson = item["evaluation"].get("lesson_id")
        if lesson is not None and self.tail_index.get("l:" + lesson) is not item:
            raise ValueError("settled index keys disagree on their item")

    def __getitem__(self, key):
        if key in self.hot:
            return self.hot[key]
        item = self.tail_index.get(self.prefix + key)
        if item is not None:
            self._cross_check_tail(item)
            if self.field == "record":
                return item["records"][key]
            return item[self.field]
        item = self._cold(key)
        if item is None:
            raise KeyError(key)
        if self.field == "record":
            return item["records"][key]
        return item[self.field]

    def __iter__(self):
        seen = set()
        for key in self.hot:
            seen.add(key)
            yield key
        for item in self.tail:
            for key, _ in self._item_pairs(item):
                if key not in seen:
                    seen.add(key)
                    yield key
        for item in self.store.settled_items(self.head):
            for key, _ in self._item_pairs(item):
                if key not in seen:
                    seen.add(key)
                    yield key

    def __len__(self):
        return sum(1 for _ in self)

    def items(self):
        seen = set()
        for key, value in self.hot.items():
            seen.add(key)
            yield key, value
        for item in self.tail:
            for key, value in self._item_pairs(item):
                if key not in seen:
                    seen.add(key)
                    yield key, value
        for item in self.store.settled_items(self.head):
            for key, value in self._item_pairs(item):
                if key not in seen:
                    seen.add(key)
                    yield key, value

    def values(self):
        for _, value in self.items():
            yield value

    def __eq__(self, other):
        if isinstance(other, Mapping):
            return dict(self.items()) == dict(other.items())
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result