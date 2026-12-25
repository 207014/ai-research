"""Content-addressed, append-only lifetime history segments (SPEC §26, BUILD_H H1).

A segment is one immutable canonical JSON object holding a run of packed events
and a header binding it to its predecessor. Segments live in a process-wide
registry (like the credit store) and are written to every registered checkpoint
root before any journal record names them. A segment is validated the first
time this process decodes it (§26.2, scheme A); the mark lives on the frozen
object, so the cache is keyed by content (cid), never by identity.
"""

from __future__ import annotations

import bisect
import json
import re
import weakref

from .checkpoint import CheckpointError
from .schema import (Event, bounded_float, canonical_bytes, freeze_json, nonnegative_int,
                     sha256_bytes, sha256_json)

SEGMENT_SCHEMA = 1
_CID = re.compile(r"[0-9a-f]{64}")
_FIELDS = {"schema", "kind", "prev", "seq", "count_before", "bytes_before", "items"}
_SETTLED_FIELDS = {"evaluation_id", "evaluation", "records"}
EMPTY_SEGMENTS = freeze_json({"head": None, "count": 0, "bytes": 0, "last_time": None,
                              "segments": 0})


class HistoryValidationError(ValueError):
    """A cold segment or index node failed validation before use (§26.2).

    A ValueError subclass so restore's existing rejection handlers still catch
    it; the Runtime additionally turns it into a safe pause when it surfaces
    from a first-use read after restore.
    """


def checked_event(event):
    """A validated frozen event envelope.

    Validity is a property of the immutable content, so the mark lives on the
    frozen envelope itself (never an id cache, §4:28); a marked one is shared.
    """
    if getattr(event, "_event_checked", False):
        return event
    checked = freeze_json(Event(**event).state_dict())
    checked._event_checked = True
    return checked


def segment_name(cid):
    return "hist_%s.json" % cid


def _valid_cid(value):
    return isinstance(value, str) and _CID.fullmatch(value) is not None


def _validate_header(segment):
    """Validate only the header fields (no items content semantics).

    Used by the index walk (§26.2 scheme A) so a segment whose items are
    tampered (header legal, sha recomputed) is not rejected until its items are
    actually read. Header tampering is still caught here.
    """
    if not isinstance(segment, dict) or set(segment) != _FIELDS:
        raise ValueError("invalid history segment fields")
    if segment["schema"] != SEGMENT_SCHEMA or segment["kind"] not in ("events", "settled"):
        raise ValueError("unsupported history segment")
    seq = nonnegative_int(segment["seq"])
    count_before = nonnegative_int(segment["count_before"])
    bytes_before = nonnegative_int(segment["bytes_before"])
    prev = segment["prev"]
    if (prev is None) != (seq == 0) or (prev is not None and not _valid_cid(prev)):
        raise ValueError("invalid history segment chain link")
    if seq == 0 and (count_before or bytes_before):
        raise ValueError("first history segment must start the history")
    items = segment["items"]
    if not isinstance(items, list) or not items:
        raise ValueError("history segment holds no events")
    return segment


def _validate(segment):
    """Semantic validation of one decoded segment's own content."""
    _validate_header(segment)
    items = segment["items"]
    if segment["kind"] == "events":
        checked = [checked_event(event) for event in items]
        if any(a["time"] > b["time"] for a, b in zip(checked, checked[1:])):
            raise ValueError("archived event order is inconsistent")
    else:
        checked = [_checked_settled(item) for item in items]
    return checked


def _checked_settled(item):
    """A validated frozen settled item: one evaluation with all its records.

    Evaluation-centric (not per-command) so a lesson's many commands share one
    item and the c:/e:/l: index keys all point at it (§26.2 cross-key rule).
    Only self-contained semantics are checked here; bindings against the live
    Core/goal are checked by the Runtime, which holds that context.
    """
    if getattr(item, "_settled_checked", False):
        return item
    if not isinstance(item, dict) or set(item) != _SETTLED_FIELDS:
        raise ValueError("invalid settled item fields")
    evaluation_id = item["evaluation_id"]
    if not isinstance(evaluation_id, str) or not evaluation_id or len(evaluation_id) > 256:
        raise ValueError("invalid settled evaluation identity")
    evaluation, records = item["evaluation"], item["records"]
    if not isinstance(evaluation, dict) or not isinstance(records, dict) or not records:
        raise ValueError("invalid settled item content")
    command_ids = evaluation.get("command_ids")
    if (not isinstance(command_ids, list) or not command_ids
            or any(not isinstance(c, str) or not c for c in command_ids)):
        raise ValueError("settled evaluation has no command ids")
    if len(set(command_ids)) != len(command_ids) or set(command_ids) != set(records):
        raise ValueError("settled records differ from evaluation command ids")
    if (evaluation.get("command_ids_digest") is not None
            and evaluation["command_ids_digest"] != sha256_json(command_ids)):
        raise ValueError("settled evaluation command digest mismatch")
    if evaluation.get("command_id") not in (None, command_ids[0]):
        raise ValueError("settled single-command binding mismatch")
    bounded_float(evaluation["value"])
    if "comparison_value" in evaluation:
        bounded_float(evaluation["comparison_value"])
    channels = None
    if "targets" in evaluation:
        targets = evaluation["targets"]
        if not isinstance(targets, dict) or not targets:
            raise ValueError("invalid settled evaluation targets")
        values = [bounded_float(targets[c]) for c in sorted(targets)]
        value = bounded_float(evaluation["value"])
        if value != sum(values) / len(values) and any(t != value for t in values):
            raise ValueError("settled evaluation summary differs from its discrete targets")
    lesson = evaluation.get("lesson_id")
    if lesson is not None and (not isinstance(lesson, str) or not lesson or len(lesson) > 256):
        raise ValueError("invalid settled evaluation lesson identity")
    for command_id, record in records.items():
        if not isinstance(command_id, str) or not command_id or not isinstance(record, dict):
            raise ValueError("invalid settled record")
        if record.get("evaluation") != evaluation_id:
            raise ValueError("settled record references another evaluation")
        if record.get("obligation") not in (None, "SETTLED"):
            raise ValueError("settled record is not settled")
        record_lesson = record.get("lesson_id")
        if record_lesson is not None and (not isinstance(record_lesson, str)
                                          or not record_lesson or len(record_lesson) > 256):
            raise ValueError("invalid settled action lesson identity")
        if lesson is not None and record_lesson != lesson:
            raise ValueError("settled record lesson binding mismatch")
        if len(command_ids) > 1 and record_lesson is None:
            raise ValueError("settled lesson command lacks its lesson")
        if (evaluation.get("goal_digest") is not None
                and record.get("goal_digest") != evaluation["goal_digest"]):
            raise ValueError("settled record goal binding mismatch")
        context = record.get("context")
        if context is None:
            digest = record.get("context_digest")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("invalid compact settled record")
        elif not isinstance(context, dict):
            raise ValueError("invalid settled record context")
    frozen = freeze_json(item)
    frozen._settled_checked = True
    return frozen


def _finish(segment, checked):
    frozen = freeze_json({**segment, "items": checked})
    frozen._items_bytes = sum(len(canonical_bytes(event)) for event in checked)
    frozen._validated = True
    return frozen


def _offsets(items):
    """Start of each item inside its comma-joined run: off[j+1] = off[j] + len_j + 1."""
    offsets, position = [], 0
    for item in items:
        offsets.append(position)
        position += len(canonical_bytes(item)) + 1
    return offsets


def blob_name(cid):
    return "ctxmem_%s.json" % cid


def index_name(cid):
    return "hidx_%s.json" % cid


EMPTY_SETTLED = freeze_json({"head": None, "count": 0, "bytes": 0, "segments": 0})


def _validate_index(node):
    """Structural validation of one HAMT index node (leaf bucket or branch)."""
    if not isinstance(node, dict):
        raise ValueError("invalid history index node")
    kind = node.get("kind")
    if kind == "leaf":
        if set(node) != {"kind", "entries"}:
            raise ValueError("invalid history index leaf fields")
        entries = node["entries"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("history index leaf holds no entries")
        keys = []
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError("invalid history index entry")
            key, value = entry
            if not isinstance(key, str) or not key:
                raise ValueError("invalid history index key")
            if (not isinstance(value, list) or len(value) != 2
                    or not _valid_cid(value[0])):
                raise ValueError("invalid history index value")
            nonnegative_int(value[1])
            keys.append(key)
        if keys != sorted(keys) or len(set(keys)) != len(keys):
            raise ValueError("history index leaf keys are not canonical")
    elif kind == "branch":
        if set(node) != {"kind", "bitmap", "children"}:
            raise ValueError("invalid history index branch fields")
        bitmap = node["bitmap"]
        if not isinstance(bitmap, int) or isinstance(bitmap, bool) or not 0 <= bitmap <= 0xFFFF:
            raise ValueError("invalid history index bitmap")
        children = node["children"]
        if not isinstance(children, list) or bin(bitmap).count("1") != len(children):
            raise ValueError("history index branch children differ from bitmap")
        if any(not _valid_cid(child) for child in children):
            raise ValueError("invalid history index child")
    else:
        raise ValueError("unsupported history index node")
    return node


_OPEN, _MID, _CLOSE = b'{"events":[', b'],"memory":', b'}'


class ContextRope:
    """``canonical_bytes({"events": history[:N], "memory": memory})`` without
    materializing it (SPEC §26.3): archived events are read from segments, the
    rest from a bounded tail, the memory from its opening-time bytes."""

    def __init__(self, store, head, tail, memory, memory_cid):
        self.store, self.head = store, head
        self.tail = tuple(tail)
        self.memory, self.memory_cid = memory, memory_cid
        if head is None:
            self.archived_count = self.archived_bytes = 0
            self.upto = 0
        else:
            segment = store.resolve(head)
            self.archived_count = segment["count_before"] + len(segment["items"])
            self.archived_bytes = segment["bytes_before"] + segment._items_bytes
            self.upto = segment["seq"] + 1
        self.count = self.archived_count + len(self.tail)
        tail_bytes = sum(len(canonical_bytes(event)) for event in self.tail)
        self.events_bytes = self.archived_bytes + tail_bytes + max(0, self.count - 1)
        self.length = len(_OPEN) + self.events_bytes + len(_MID) + len(memory) + len(_CLOSE)
        self._tail_offsets = None
        self._commitment = None

    def __len__(self):
        return self.length

    def commitment(self):
        if self._commitment is None:
            self._commitment = {
                "events": self.count, "head": self.head, "length": self.length,
                "live": sha256_bytes(canonical_bytes(freeze_json(list(self.tail)))),
                "memory": self.memory_cid}
        return self._commitment

    def __getitem__(self, address):
        if type(address) is not int or not 0 <= address < self.length:
            raise IndexError("context address outside the retained context")
        if address < len(_OPEN):
            return _OPEN[address]
        address -= len(_OPEN)
        if address < self.events_bytes:
            return self._event_byte(address)
        address -= self.events_bytes
        if address < len(_MID):
            return _MID[address]
        address -= len(_MID)
        if address < len(self.memory):
            return self.memory[address]
        return _CLOSE[0]

    def _event_byte(self, address):
        archived_span = self.archived_bytes + self.archived_count
        if address < archived_span:
            starts, _, cids = self.store.index(self.head)
            position = bisect.bisect_right(starts, address, 0, self.upto) - 1
            segment = self.store.resolve(cids[position])
            local = address - starts[position]
            offsets = getattr(segment, "_offsets", None)
            if offsets is None:
                offsets = segment._offsets = _offsets(segment["items"])
            items = segment["items"]
        else:
            local = address - archived_span
            if self._tail_offsets is None:
                self._tail_offsets = _offsets(self.tail)
            offsets, items = self._tail_offsets, self.tail
        index = bisect.bisect_right(offsets, local) - 1
        encoded = canonical_bytes(items[index])
        within = local - offsets[index]
        return encoded[within] if within < len(encoded) else 44  # ","

    def __bytes__(self):
        archived = self.store.events(self.head) if self.head is not None else []
        events = b",".join(canonical_bytes(event) for event in [*archived, *self.tail])
        return _OPEN + events + _MID + self.memory + _CLOSE


class HistoryStore:
    """Process-wide registry of immutable history segments with durable roots.

    Segments not yet durable on every registered root are held strongly; once
    written they are only weakly cached and reloaded (and revalidated) on demand,
    so a long life never keeps its whole past resident.
    """

    def __init__(self):
        self._strong = {}
        self._cache = weakref.WeakValueDictionary()
        self._durable_roots = []
        self._blobs = {}
        # Header index of the most recently read chain, extended as its head
        # advances: (starts, counts_before, cids, seq_of_cid). Content-keyed.
        self._index = ([], [], [], {})
        self.decodes = 0

    def register_durable(self, checkpoint_store) -> None:
        if checkpoint_store is not None and checkpoint_store not in self._durable_roots:
            self._durable_roots.append(checkpoint_store)

    def append(self, events, segments):
        """Pack ``events`` after the chain described by ``segments``; O(segment)."""
        checked = [checked_event(event) for event in events]
        if not checked:
            raise ValueError("no live events to pack")
        last = segments["last_time"]
        if last is not None and checked[0]["time"] < last:
            raise ValueError("archived event order is inconsistent")
        body = {"schema": SEGMENT_SCHEMA, "kind": "events", "prev": segments["head"],
                "seq": segments["segments"], "count_before": segments["count"],
                "bytes_before": segments["bytes"], "items": checked}
        segment = _finish(body, _validate(body))
        cid = segment.digest()
        segment = self._strong.setdefault(cid, self._cache.get(cid, segment))
        self._cache[cid] = segment
        return freeze_json({"head": cid, "count": segments["count"] + len(checked),
                            "bytes": segments["bytes"] + segment._items_bytes,
                            "last_time": checked[-1]["time"],
                            "segments": segments["segments"] + 1})

    def resolve(self, cid):
        """Return the content-validated segment ``cid``; durable bytes sha-checked.

        A header-only cached segment (from resolve_header) is content-validated
        here on first actual read (§26.2 scheme A: tampered items are rejected on
        first use, not during the index walk)."""
        if not _valid_cid(cid):
            raise HistoryValidationError("invalid history segment id")
        segment = self._strong.get(cid) or self._cache.get(cid)
        if segment is not None and getattr(segment, "_validated", False):
            return segment
        if segment is None:
            payload = None
            for root in self._durable_roots:
                if root.has_artifact(segment_name(cid)):
                    # A present file whose bytes differ from its id is tampering,
                    # not absence: read_artifact raises on the digest mismatch.
                    payload = root.read_artifact(segment_name(cid), cid)
                    break
            if payload is None:
                raise HistoryValidationError("history segment is unavailable: %s" % cid)
            self.decodes += 1
            raw = json.loads(payload.decode("utf-8"))
        else:
            raw = segment
        try:
            finished = _finish(raw, _validate(raw))
        except ValueError as exc:
            raise HistoryValidationError(str(exc)) from exc
        if finished.digest() != cid:
            raise HistoryValidationError("history segment content does not match its id")
        self._cache[cid] = finished
        return finished

    def resolve_header(self, cid):
        """Return the segment with only its header validated (items not content-
        checked). Used by the index walk so tampered items are rejected on first
        actual read, not during the walk (§26.2 scheme A). Header tampering is
        still caught here; the sha is checked against the whole segment bytes."""
        if not _valid_cid(cid):
            raise HistoryValidationError("invalid history segment id")
        segment = self._strong.get(cid) or self._cache.get(cid)
        if segment is not None:
            return segment
        payload = None
        for root in self._durable_roots:
            if root.has_artifact(segment_name(cid)):
                payload = root.read_artifact(segment_name(cid), cid)
                break
        if payload is None:
            raise HistoryValidationError("history segment is unavailable: %s" % cid)
        self.decodes += 1
        raw = json.loads(payload.decode("utf-8"))
        try:
            _validate_header(raw)
        except ValueError as exc:
            raise HistoryValidationError(str(exc)) from exc
        frozen = freeze_json(raw)
        if frozen.digest() != cid:
            raise HistoryValidationError("history segment content does not match its id")
        frozen._items_bytes = sum(len(canonical_bytes(item)) for item in frozen["items"])
        frozen._header_validated = True
        self._cache[cid] = frozen
        return frozen

    def check_link(self, segment):
        """Pairwise header check of ``segment`` against its predecessor."""
        if segment["prev"] is None:
            return
        previous = self.resolve_header(segment["prev"])
        if (previous["kind"] != segment["kind"]
                or previous["seq"] + 1 != segment["seq"]
                or previous["count_before"] + len(previous["items"]) != segment["count_before"]
                or previous["bytes_before"] + previous._items_bytes != segment["bytes_before"]):
            raise ValueError("history segment chain is inconsistent")
        if segment["kind"] == "events" and previous["items"][-1]["time"] > segment["items"][0]["time"]:
            raise ValueError("history segment chain is inconsistent")

    def check_head(self, segments):
        """Bind a Core's O(1) descriptor to its validated head segment."""
        if not isinstance(segments, dict) or set(segments) != set(EMPTY_SEGMENTS):
            raise ValueError("invalid saved event segments")
        if segments["head"] is None:
            if segments != EMPTY_SEGMENTS:
                raise ValueError("invalid saved event segments")
            return
        head = self.resolve(segments["head"])
        if getattr(head, "_linked", False) is not True:
            self.check_link(head)
            head._linked = True
        if (nonnegative_int(segments["segments"]) != head["seq"] + 1
                or nonnegative_int(segments["count"]) != head["count_before"] + len(head["items"])
                or nonnegative_int(segments["bytes"]) != head["bytes_before"] + head._items_bytes
                or segments["last_time"] != head["items"][-1]["time"]):
            raise ValueError("saved event segments differ from their head segment")

    def iter_reversed(self, head):
        """Archived events newest first, decoding segments only as far as read."""
        while head is not None:
            segment = self.resolve(head)
            if getattr(segment, "_linked", False) is not True:
                self.check_link(segment)
                segment._linked = True
            yield from reversed(segment["items"])
            head = segment["prev"]

    def events(self, head):
        """All archived events oldest first (O(history); not for hot paths)."""
        chain = []
        while head is not None:
            segment = self.resolve(head)
            if getattr(segment, "_linked", False) is not True:
                self.check_link(segment)
                segment._linked = True
            chain.append(segment["items"])
            head = segment["prev"]
        return [event for items in reversed(chain) for event in items]

    def persist_chain(self, head, root) -> int:
        """Write the not-yet-durable suffix of the chain ending at ``head``.

        Segments are always written oldest first, so the first segment already
        on ``root`` proves every older one is too; cost is O(new segments).
        """
        if root is None or head is None:
            return 0
        pending = []
        while head is not None and not root.has_artifact(segment_name(head)):
            segment = self.resolve(head)
            pending.append((head, segment))
            head = segment["prev"]
        for cid, segment in reversed(pending):
            root.write_artifact(segment_name(cid), canonical_bytes(segment))
        if pending and all(root is store or store.has_artifact(segment_name(cid))
                           for store in self._durable_roots for cid, _ in pending):
            for cid, _ in pending:
                self._strong.pop(cid, None)
        return len(pending)

    def index(self, head):
        """Header index of the chain containing ``head``: parallel lists of item
        stream start offsets, counts before, and cids, in seq order. Advancing
        the head by one segment costs O(1); another chain is rebuilt once."""
        starts, counts, cids, seqs = self._index
        if head is None or head in seqs:
            return starts, counts, cids
        pending, cursor = [], head
        while cursor is not None and cursor not in seqs:
            segment = self.resolve_header(cursor)
            if getattr(segment, "_linked", False) is not True:
                self.check_link(segment)
                segment._linked = True
            pending.append((cursor, segment))
            cursor = segment["prev"]
        if cursor is None:
            starts, counts, cids, seqs = [], [], [], {}
        elif seqs[cursor] != len(cids) - 1:
            keep = seqs[cursor] + 1
            starts, counts, cids = starts[:keep], counts[:keep], cids[:keep]
            seqs = {cid: seq for seq, cid in enumerate(cids)}
        for cid, segment in reversed(pending):
            starts.append(segment["bytes_before"] + segment["count_before"])
            counts.append(segment["count_before"])
            cids.append(cid)
            seqs[cid] = segment["seq"]
        self._index = (starts, counts, cids, seqs)
        return starts, counts, cids

    def is_ancestor(self, older, head):
        """Whether ``older`` lies on the chain ending at ``head`` (or is it)."""
        if older is None:
            return True
        if head is None:
            return False
        self.index(head)
        seqs = self._index[3]
        return older in seqs and seqs[older] <= seqs[head]

    def archived_slice(self, head, start, stop):
        """Archived events [start, stop) of the chain ending at ``head``."""
        starts, counts, cids = self.index(head)
        upto = self._index[3][head] + 1
        out = []
        position = bisect.bisect_right(counts, start, 0, upto) - 1
        while start < stop:
            segment = self.resolve(cids[position])
            local = start - counts[position]
            take = min(len(segment["items"]) - local, stop - start)
            out.extend(segment["items"][local:local + take])
            start += take
            position += 1
        return out

    def put_blob(self, cid, payload) -> None:
        """Pin a suspended frame's opening-time memory bytes (§26.3)."""
        if sha256_bytes(payload) != cid:
            raise ValueError("context memory blob does not match its id")
        self._blobs.setdefault(cid, payload)

    def blob(self, cid):
        if not _valid_cid(cid):
            raise ValueError("invalid context memory id")
        payload = self._blobs.get(cid)
        if payload is not None:
            return payload
        for root in self._durable_roots:
            if root.has_artifact(blob_name(cid)):
                return root.read_artifact(blob_name(cid), cid)
        raise ValueError("context memory blob is unavailable: %s" % cid)

    def persist_blob(self, cid, root) -> int:
        if root is None or root.has_artifact(blob_name(cid)):
            return 0
        root.write_artifact(blob_name(cid), self.blob(cid))
        if all(store.has_artifact(blob_name(cid)) for store in self._durable_roots):
            self._blobs.pop(cid, None)
        return 1

    # ---- settled ledger and HAMT index (H3, SPEC §26.1/§26.2) ----

    def append_settled(self, items, segments):
        """Flush settled evaluation items after the chain ``segments``; O(batch)."""
        checked = [_checked_settled(item) for item in items]
        if not checked:
            raise ValueError("no settled items to flush")
        body = {"schema": SEGMENT_SCHEMA, "kind": "settled", "prev": segments["head"],
                "seq": segments["segments"], "count_before": segments["count"],
                "bytes_before": segments["bytes"], "items": checked}
        segment = _finish(body, _validate(body))
        cid = segment.digest()
        segment = self._strong.setdefault(cid, self._cache.get(cid, segment))
        self._cache[cid] = segment
        return freeze_json({"head": cid, "count": segments["count"] + len(checked),
                            "bytes": segments["bytes"] + segment._items_bytes,
                            "segments": segments["segments"] + 1})

    def check_settled_head(self, segments):
        """Bind a settled chain descriptor to its validated head segment."""
        if not isinstance(segments, dict) or set(segments) != set(EMPTY_SETTLED):
            raise ValueError("invalid saved settled segments")
        if segments["head"] is None:
            if segments != EMPTY_SETTLED:
                raise ValueError("invalid saved settled segments")
            return
        head = self.resolve(segments["head"])
        if head["kind"] != "settled":
            raise ValueError("settled chain head is not a settled segment")
        if getattr(head, "_linked", False) is not True:
            self.check_link(head)
            head._linked = True
        if (nonnegative_int(segments["segments"]) != head["seq"] + 1
                or nonnegative_int(segments["count"]) != head["count_before"] + len(head["items"])
                or nonnegative_int(segments["bytes"]) != head["bytes_before"] + head._items_bytes):
            raise ValueError("saved settled segments differ from their head segment")

    def settled_item(self, cid, position):
        segment = self.resolve(cid)
        if segment["kind"] != "settled":
            raise ValueError("history segment is not a settled segment")
        nonnegative_int(position)
        items = segment["items"]
        if position >= len(items):
            raise ValueError("settled item position outside its segment")
        return items[position]

    def settled_items(self, head):
        """All settled items oldest first (O(lifetime); teach/audit only)."""
        chain = []
        while head is not None:
            segment = self.resolve(head)
            if segment["kind"] != "settled":
                raise ValueError("history segment is not a settled segment")
            if getattr(segment, "_linked", False) is not True:
                self.check_link(segment)
                segment._linked = True
            chain.append(segment["items"])
            head = segment["prev"]
        return [item for items in reversed(chain) for item in items]

    def put_index(self, node):
        """Store one validated HAMT node, returning its content id."""
        _validate_index(node)
        frozen = freeze_json(node)
        cid = frozen.digest()
        frozen._index_validated = True
        stored = self._strong.setdefault(cid, self._cache.get(cid, frozen))
        self._cache[cid] = stored
        return cid

    def resolve_index(self, cid):
        if not _valid_cid(cid):
            raise HistoryValidationError("invalid history index id")
        node = self._strong.get(cid) or self._cache.get(cid)
        if node is not None:
            return node
        payload = None
        for root in self._durable_roots:
            if root.has_artifact(index_name(cid)):
                payload = root.read_artifact(index_name(cid), cid)
                break
        if payload is None:
            raise HistoryValidationError("history index node is unavailable: %s" % cid)
        self.decodes += 1
        raw = json.loads(payload.decode("utf-8"))
        try:
            _validate_index(raw)
        except ValueError as exc:
            raise HistoryValidationError(str(exc)) from exc
        node = freeze_json(raw)
        if node.digest() != cid:
            raise HistoryValidationError("history index node content does not match its id")
        node._index_validated = True
        self._cache[cid] = node
        return node

    def persist_index(self, root, checkpoint_root):
        """Write the not-yet-durable nodes of the HAMT rooted at ``root``.

        Children are written before parents (reversed pre-order), so a parent
        already on disk proves its whole subtree is too; cost is O(new nodes).
        """
        if checkpoint_root is None or root is None:
            return 0
        order, seen, stack = [], set(), [root]
        while stack:
            cid = stack.pop()
            if cid in seen:
                continue
            seen.add(cid)
            node = self.resolve_index(cid)
            order.append(cid)
            if node["kind"] == "branch":
                stack.extend(node["children"])
        pending = [cid for cid in order if not checkpoint_root.has_artifact(index_name(cid))]
        for cid in reversed(pending):
            checkpoint_root.write_artifact(index_name(cid), canonical_bytes(self.resolve_index(cid)))
        if pending and all(store.has_artifact(index_name(cid))
                           for store in self._durable_roots for cid in pending):
            for cid in pending:
                self._strong.pop(cid, None)
        return len(pending)

    def history_object_bytes(self, disk_root=None):
        """This store's history footprint: uncommitted RAM objects plus one
        subject's durable history namespace (§26.5 quota base)."""
        total = sum(len(canonical_bytes(obj)) for obj in self._strong.values())
        total += sum(len(payload) for payload in self._blobs.values())
        if disk_root is not None:
            total += disk_root.history_artifact_bytes()
        return total

    def mark_and_sweep(self, *, segment_heads=(), index_roots=(), blobs=(), collect=None):
        """Complete-root mark&sweep of the history namespace (§26.1).

        Roots = live event/settled chain heads, HAMT index roots and pinned
        ctxmem blobs, plus the retained snapshots/journals of every durable root
        (via ``collect``). Only hist_/hidx_/ctxmem_ orphans are deleted; normal
        history is append-only and never reclaimed. Any failure expanding the
        marks skips the sweep (fail closed: objects are kept, never deleted on
        incomplete marks).
        """
        marks = set()
        gc_error = None
        try:
            for head in segment_heads:
                cursor = head
                while cursor is not None and cursor not in marks:
                    marks.add(cursor)
                    cursor = self.resolve(cursor)["prev"]
            for root in index_roots:
                stack = [root]
                while stack:
                    cid = stack.pop()
                    if cid in marks:
                        continue
                    marks.add(cid)
                    node = self.resolve_index(cid)
                    if node["kind"] == "branch":
                        stack.extend(node["children"])
            marks.update(blobs)
            if collect is not None:
                for store in self._durable_roots:
                    marks |= store.retained_root_cids(collect)
        except (CheckpointError, OSError, ValueError) as exc:
            gc_error = f"{type(exc).__name__}: {exc}"
        retired = 0
        deleted = []
        if gc_error is None:
            for cid in list(self._strong):
                if cid not in marks:
                    self._strong.pop(cid, None)
                    retired += 1
            for cid in list(self._blobs):
                if cid not in marks:
                    self._blobs.pop(cid, None)
                    retired += 1
            for store in self._durable_roots:
                for name in store.list_history_artifacts():
                    cid = name.split("_", 1)[1][:-len(".json")]
                    if cid in marks:
                        continue
                    try:
                        removed = store.delete_history_artifact(name)
                    except OSError:
                        continue
                    if removed:
                        deleted.append(name)
        return {"roots": len(marks), "retired_ram": retired,
                "deleted_artifacts": deleted, "gc_error": gc_error}


def migrate_archive(events, segments, capacity, store):
    """Split a legacy packed archive into segments of at most ``capacity``."""
    for start in range(0, len(events), max(1, capacity)):
        segments = store.append(events[start:start + capacity], segments)
    return segments


DEFAULT_HISTORY_STORE = HistoryStore()


def sha256_history(events) -> str:
    """Canonical digest of a materialized event sequence."""
    return sha256_bytes(canonical_bytes(freeze_json(list(events))))
