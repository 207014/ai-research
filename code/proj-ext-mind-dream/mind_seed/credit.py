"""Immutable chunked credit-trace storage shared by reference across Core copies.

The four full-RTRL eligibility families live in content-addressed binary anchors,
not in mutable Core attributes. A Core holds only an immutable CreditRef; clones
and captured contexts share that ref instead of deep-copying the whole trace, and
state views serialize the small ref descriptor instead of every trace value.
Mutable writes happen in an owned stage and are published as a new immutable
anchor. Durable publication uses the checkpoint artifact interface so a journal
record only commits after the objects it references are reliable. The store
also owns the resource lifecycle: complete-root mark&sweep (RAM retire plus
credit-namespace orphan disk GC), pre-action reservations, and the separate
total-object-bytes / max-rebuild-H quotas.
"""

from __future__ import annotations

import hashlib
import math
import struct
import sys
import weakref
from array import array
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from . import wide
from .checkpoint import CheckpointError
from .schema import FrozenDict, FrozenList, freeze_json, sha256_bytes


# Versioned numeric kernel identity: binary64 precision with an unbounded
# exponent (mind_seed.wide). Anchors written by the plain-f64 kernel stay readable.
NUMERIC_KERNEL = "rtrl-w64-le-v1"
LEGACY_KERNEL = "rtrl-f64-le-v1"
KNOWN_KERNELS = (NUMERIC_KERNEL, LEGACY_KERNEL)
CREDIT_SCHEMA = 1
CREDIT_VERSION = 1
FAMILIES = ("edge", "bias", "input", "gate")
# Bounded rows per binary chunk: historical traces rebuild chunk by chunk and a
# single read never has to materialize or re-hash the whole matrix.
CHUNK_ROWS = 64
# Chunk codecs: one leading byte per chunk. F64 holds every cell as one binary64;
# W64 holds a binary64 mantissa plane followed by an int64 exponent plane.
CODEC_F64 = 0
CODEC_W64 = 1
# Worst-case RAM of one wide cell in an owned stage: a float, an int exponent
# and two list slots.
# Canonical per-cell and per-chunk decoded cost (protocol §4, build A4.0).
# A decoded chunk is two dense C arrays of 8-byte elements, so its footprint is
# exactly the encoded cell count in bytes; the fixed headers are a constant per
# chunk. Both are platform independent on purpose: a quota must not depend on
# sys.getsizeof, or one state would be admitted on one machine and rejected on
# another.
RAM_BYTES_PER_CELL = 16
RAM_FIXED_PER_CHUNK = 256


class CreditCapacityError(RuntimeError):
    """A pre-action reservation exceeded a credit quota; admission stops."""


@dataclass(frozen=True)
class CreditLimits:
    """Separate total-object-bytes and max-rebuild-H quotas (protocol §4).

    A bounded rebuild horizon does not bound total disk occupancy, so the two
    limits are independent controls; None leaves that dimension unbounded.
    """

    max_object_bytes: int | None = None
    max_rebuild_h: int | None = None

    def __post_init__(self):
        for name in ("max_object_bytes", "max_rebuild_h"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool)
                                      or value < 0):
                raise ValueError(f"{name} must be a nonnegative int or None")


# Pre-action reservation categories (§4): dual path, working buffer, settlement,
# compaction and external store. Amounts are canonical object bytes.
RESERVATION_CATEGORIES = ("dual_path", "work_buffer", "settlement", "compaction",
                          "external_store")
# Categories that promise new credit objects (RAM anchors or durable artifacts).
_OBJECT_CATEGORIES = ("dual_path", "work_buffer", "external_store")


def layout_bytes(*, n, edge_count, input_channels, gate_channels) -> int:
    """Worst-case encoded bytes of one full trace anchor for a graph layout.

    Pre-action reservations use this bound: one state step can move any chunk
    from the compact F64 codec to the W64 codec, which needs 16 bytes per cell
    plus the codec byte of every chunk.
    """
    rows = _layout_rows({"n": n, "edge_count": edge_count,
                         "input_channels": tuple(input_channels),
                         "gate_channels": tuple(gate_channels)})
    chunks = -(-rows // CHUNK_ROWS)
    return rows * n * 16 + chunks


def stage_bytes(payload_bytes: int) -> int:
    """Canonical RAM of one owned stage for the cells of a worst-case payload.

    ``payload_bytes`` is a ``layout_bytes`` bound (16 bytes per cell). A staged
    cell is held in the same dense representation a decoded chunk uses, so one
    cell costs ``RAM_BYTES_PER_CELL`` and each chunk adds one fixed header. This
    is a canonical, platform-independent figure -- not a measured object size.
    """
    cells = payload_bytes // 16
    chunks = -(-cells // CHUNK_ROWS)
    return cells * RAM_BYTES_PER_CELL + chunks * RAM_FIXED_PER_CHUNK


class ReservationLedger:
    """Outstanding pre-action reservations per owned transaction (§4).

    Reserving checks the projected total before anything is allocated, so an
    insufficient quota stops admission instead of OOMing at feedback time;
    releasing returns the quota. Recording is pure accounting: it never
    rejects, which lets restore re-establish the debt it already persisted.
    """

    def __init__(self):
        self._entries: dict[str, dict[str, int]] = {}

    def entries(self) -> dict[str, dict[str, int]]:
        return {key: dict(value) for key, value in self._entries.items()}

    def outstanding(self, *, exclude=None) -> dict[str, int]:
        totals = {category: 0 for category in RESERVATION_CATEGORIES}
        for transaction_id, amounts in self._entries.items():
            if transaction_id == exclude:
                continue
            for category, value in amounts.items():
                totals[category] += value
        return totals

    def record(self, transaction_id, amounts) -> dict[str, int]:
        if not isinstance(transaction_id, str) or not transaction_id:
            raise ValueError("reservation needs a transaction identity")
        cleaned = {}
        for category, value in amounts.items():
            if category not in RESERVATION_CATEGORIES:
                raise ValueError(f"unknown reservation category: {category}")
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError("reservation amounts must be nonnegative ints")
            cleaned[category] = value
        self._entries[transaction_id] = cleaned
        return dict(cleaned)

    def release(self, transaction_id) -> bool:
        return self._entries.pop(transaction_id, None) is not None


class WideRow:
    """One trace row held as exact mantissa/exponent planes (W64 chunk).

    Cell k is the wide value (mant[k], exp[k]) of mind_seed.wide.
    """

    __slots__ = ("mant", "exp")

    def __init__(self, mant, exp):
        self.mant = mant
        self.exp = exp

    def __len__(self):
        return len(self.mant)

    def __getitem__(self, k):
        return (self.mant[k], self.exp[k])

    def cells(self):
        return list(zip(self.mant, self.exp))


def row_cells(row):
    """Wide cells of any trace row: plain floats, wide pairs, or a WideRow."""
    if isinstance(row, WideRow):
        return row.cells()
    return [wide.cell(value) for value in row]


def row_band(row):
    """(min, max) frexp exponent of the nonzero cells of a row, or None if all zero.

    A row is either a plain binary64 sequence or a sequence of wide cells, so the
    band is taken over the wide form of each cell in both cases.
    """
    return wide.band_of(wide.cell(v) for v in row)


def _merge_band(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), max(a[1], b[1]))


def _float_block(rows, n):
    """The chunk as one 2D binary64 array when every row is plain floats, else None.

    Rows holding wide cells (tuples or WideRow) do not convert and take the
    per-cell path; a wrong width also falls back so that path raises its error.
    """
    if isinstance(rows, np.ndarray):
        block = rows
    else:
        try:
            block = np.array(rows, dtype=np.float64)
        except (ValueError, TypeError, OverflowError):
            return None
    if block.ndim != 2 or block.shape != (len(rows), n):
        return None
    return block


def _encode_float_block(block):
    """Vectorized _encode_chunk for a plain binary64 chunk: identical bytes and band.

    The per-cell path stores wide.to_float(wide.cell(v)), which maps -0.0 to the
    canonical zero; frexp is exact, so (mantissa, exponent) planes match too.
    """
    if not np.isfinite(block).all():
        raise ValueError("credit values must be finite")
    nonzero = block != 0.0
    mant, exps = np.frexp(block)
    if nonzero.any():
        live = exps[nonzero]
        band = (int(live.min()), int(live.max()))
    else:
        band = None
    if band is None or (wide.F64_NORMAL_MIN <= band[0] and band[1] <= wide.F64_NORMAL_MAX):
        flat = np.where(nonzero, block, 0.0).astype("<f8", copy=False)
        return bytes([CODEC_F64]) + flat.tobytes(), CODEC_F64, band
    mant = np.where(nonzero, mant, 0.0).astype("<f8", copy=False)
    exps = np.where(nonzero, exps, 0).astype("<i8", copy=False)
    return bytes([CODEC_W64]) + mant.tobytes() + exps.tobytes(), CODEC_W64, band


def _encode_chunk(rows, n):
    """One chunk: codec byte, then F64 cells or W64 mantissa and exponent planes.

    F64 is chosen exactly when every cell is a plain binary64 or a wide value
    inside the lossless binary64 exponent range; the encoding is never lossy.
    Returns (bytes, codec, band).
    """
    block = _float_block(rows, n)
    if block is not None:
        return _encode_float_block(block)
    band = None
    storable = True
    for row in rows:
        if len(row) != n:
            raise ValueError("credit row width differs from the declared layout")
        cells = row_cells(row)
        band = _merge_band(band, wide.band_of(cells))
        storable = storable and all(
            m == 0.0 or wide.F64_NORMAL_MIN <= e <= wide.F64_NORMAL_MAX
            for m, e in cells)
    if storable:
        flat = array("d")
        for row in rows:
            flat.extend(wide.to_float(cell) for cell in row_cells(row))
        if sys.byteorder != "little":
            flat.byteswap()
        return bytes([CODEC_F64]) + flat.tobytes(), CODEC_F64, band
    mant, exp = array("d"), array("q")
    for row in rows:
        for m, e in row_cells(row):
            mant.append(m)
            exp.append(e)
    if sys.byteorder != "little":
        mant.byteswap()
        exp.byteswap()
    return bytes([CODEC_W64]) + mant.tobytes() + exp.tobytes(), CODEC_W64, band


def _chunk_body_bytes(codec, count, n):
    return count * n * (8 if codec == CODEC_F64 else 16)


def _split_chunks(payload, descriptor):
    """Cut a durable payload back into its chunks using the descriptor layout."""
    n = descriptor["n"]
    segments = descriptor["segments"]
    size, total = segments["chunk_rows"], segments["rows"]
    legacy = descriptor["kernel"] == LEGACY_KERNEL
    chunks, offset = [], 0
    for index in range(segments["chunks"]):
        count = min(size, total - index * size)
        if legacy:
            length = _chunk_body_bytes(CODEC_F64, count, n)
        else:
            length = 1 + _chunk_body_bytes(segments["codecs"][index], count, n)
        chunks.append(payload[offset:offset + length])
        offset += length
    if offset != len(payload):
        raise ValueError("durable credit payload differs from its chunk layout")
    return tuple(chunks)


def _layout_rows(descriptor) -> int:
    n = descriptor["n"]
    return (descriptor["edge_count"] + n
            + n * len(descriptor["input_channels"])
            + n * len(descriptor["gate_channels"]))


def _family_row_range(descriptor, family, channel=None):
    """Start row and row count of one family in the canonical row order."""
    n = descriptor["n"]
    edge_count = descriptor["edge_count"]
    input_channels = descriptor["input_channels"]
    gate_channels = descriptor["gate_channels"]
    if family == "edge":
        return 0, edge_count
    if family == "bias":
        return edge_count, n
    if family == "input":
        start = edge_count + n + input_channels.index(channel) * n
        return start, n
    if family == "gate":
        start = edge_count + n + len(input_channels) * n + gate_channels.index(channel) * n
        return start, n
    raise ValueError("unknown credit family")


class _RowView:
    """One row inside a whole-chunk plane pair: an index, not a copied array.

    Per-row memoryviews cost about 324 B per cell when materialized for a whole
    chunk (mostly object headers); this view costs the same as any small object
    and adds nothing per cell. A plain-codec row yields floats (exactly as the
    historical loader did), a wide-codec row yields (mantissa, exponent) cells.
    """

    __slots__ = ("chunk", "index")

    def __init__(self, chunk, index):
        self.chunk = chunk
        self.index = index

    def __len__(self):
        return self.chunk.n

    def __getitem__(self, k):
        return self.chunk.cell(self.index, k)

    def __iter__(self):
        for k in range(self.chunk.n):
            yield self.chunk.cell(self.index, k)

    def cells(self):
        start = self.index * self.chunk.n
        if self.chunk.wide:
            return list(zip(self.chunk.mant[start:start + self.chunk.n],
                            self.chunk.exp[start:start + self.chunk.n]))
        return list(self.chunk.mant[start:start + self.chunk.n])


class _ChunkRows:
    """Decoded rows of one chunk held as dense planes plus a row offset.

    Both planes are ``array('d')``/``array('q')``: 8 bytes per element, no
    per-element Python object. The decoded footprint is therefore exactly the
    encoded cell count in bytes (16 B per wide cell, 8 B per plain cell), so
    admitting one chunk never inflates the object quota.
    """

    __slots__ = ("mant", "exp", "n", "count", "wide")

    def __init__(self, mant, exp, n, count, wide):
        self.mant = mant
        self.exp = exp
        self.n = n
        self.count = count
        self.wide = wide

    def __len__(self):
        return self.count

    def cell(self, row, k):
        offset = row * self.n + k
        if self.wide:
            return (self.mant[offset], self.exp[offset])
        return self.mant[offset]

    def __getitem__(self, row):
        return _RowView(self, row)


class CreditAnchor:
    """One immutable content-addressed binary trace payload, decoded per chunk on demand."""

    __slots__ = ("cid", "chunks", "descriptor", "byte_length", "_decoded", "_bands", "_rows")

    def __init__(self, cid: str, chunks: tuple, descriptor: Mapping):
        self.cid = cid
        self.chunks = chunks
        self.descriptor = descriptor
        self.byte_length = sum(len(chunk) for chunk in chunks)
        self._decoded = {}
        self._bands = {}
        self._rows = {}

    def __deepcopy__(self, memo):
        return self

    @property
    def ram_bytes(self) -> int:
        """Encoded payload plus the canonical decoded size of every read chunk.

        The decoded cost is accounted at ``RAM_BYTES_PER_CELL`` (16) per cell plus
        ``RAM_FIXED_PER_CHUNK`` per chunk: a canonical, platform-independent figure,
        never a ``sys.getsizeof`` estimate that would differ between machines for
        one state. It is deliberately conservative. A W64 chunk really decodes to
        two dense 8-byte planes (16 B/cell); an F64 chunk decodes to one 8-byte
        plane (8 B/cell) yet is still charged 16, so a quota never depends on which
        codec a chunk happened to choose.
        """
        decoded = 0
        for index in self._decoded:
            count = min(self._chunk_rows(),
                        self.descriptor["segments"]["rows"] - index * self._chunk_rows())
            decoded += count * self.descriptor["n"] * RAM_BYTES_PER_CELL + RAM_FIXED_PER_CHUNK
        return self.byte_length + decoded

    def payload(self) -> bytes:
        return b"".join(self.chunks)

    def _legacy(self) -> bool:
        return self.descriptor["kernel"] == LEGACY_KERNEL

    def _chunk_rows(self) -> int:
        return self.descriptor["segments"]["chunk_rows"]

    def _decode(self, index):
        rows = self._decoded.get(index)
        if rows is not None:
            return rows
        n = self.descriptor["n"]
        size = self._chunk_rows()
        count = min(size, self.descriptor["segments"]["rows"] - index * size)
        raw = self.chunks[index]
        codec, body = (CODEC_F64, raw) if self._legacy() else (raw[0], raw[1:])
        if len(body) != _chunk_body_bytes(codec, count, n):
            raise ValueError("credit chunk length differs from its codec and layout")
        if codec == CODEC_F64:
            flat = array("d")
            flat.frombytes(body)
            if sys.byteorder != "little":
                flat.byteswap()
            if not np.isfinite(np.frombuffer(body, dtype="<f8")).all():
                raise ValueError("credit F64 cell is not finite")
            rows = _ChunkRows(flat, None, n, count, wide=False)
        elif codec == CODEC_W64:
            half = count * n * 8
            mant, exp = array("d"), array("q")
            mant.frombytes(body[:half])
            exp.frombytes(body[half:])
            if sys.byteorder != "little":
                mant.byteswap()
                exp.byteswap()
            # §4 decode trust boundary: a stored wide cell is either the canonical
            # zero (0.0, 0) or a finite mantissa in [0.5, 1) with an exponent inside
            # the kernel capacity. Corrupt or tampered durable bytes fail closed.
            m_plane = np.frombuffer(body[:half], dtype="<f8")
            e_plane = np.frombuffer(body[half:], dtype="<i8")
            zero = m_plane == 0.0
            if (e_plane[zero] != 0).any():
                raise ValueError("credit W64 zero cell must have exponent 0")
            live_m, live_e = m_plane[~zero], e_plane[~zero]
            magnitude = np.abs(live_m)
            if not (np.isfinite(live_m).all() and (magnitude >= 0.5).all()
                    and (magnitude < 1.0).all()
                    and (live_e >= -wide.EXP_LIMIT).all() and (live_e <= wide.EXP_LIMIT).all()):
                raise ValueError("credit W64 cell is not a canonical wide value")
            rows = _ChunkRows(mant, exp, n, count, wide=True)
        else:
            raise ValueError("unknown credit chunk codec")
        self._decoded[index] = rows
        return rows

    def row(self, index):
        size = self._chunk_rows()
        return self._decode(index // size)[index % size]

    def band(self, index):
        """Exponent band of the chunk holding row ``index`` (None when all zero)."""
        chunk = index // self._chunk_rows()
        if not self._legacy():
            band = self.descriptor["segments"]["bands"][chunk]
            return None if band is None else (band[0], band[1])
        if chunk not in self._bands:
            band = None
            for row in self._decode(chunk):
                band = _merge_band(band, row_band(row))
            self._bands[chunk] = band
        return self._bands[chunk]

    def rows(self, family, channel=None):
        """Row views (binary64 memoryview or WideRow) for one family."""
        key = (family, channel)
        cached = self._rows.get(key)
        if cached is not None:
            return cached
        start, count = _family_row_range(self.descriptor, family, channel)
        result = [self.row(start + i) for i in range(count)]
        self._rows[key] = result
        return result

    def matrix(self, family, channel=None):
        """Read-only binary64 (rows, n) matrix of one family, or None if any chunk
        it spans is W64. Values equal rows() bit for bit. A copy across chunk
        boundaries costs 8 B per cell, inside the 16 B per decoded cell already
        charged by ram_bytes for an F64 chunk."""
        key = ("matrix", family, channel)
        if key in self._rows:
            return self._rows[key]
        start, count = _family_row_range(self.descriptor, family, channel)
        n = self.descriptor["n"]
        size = self._chunk_rows()
        parts, row, end, result = [], start, start + count, None
        while row < end:
            index, offset = divmod(row, size)
            chunk = self._decode(index)
            if chunk.wide:
                break
            take = min(size - offset, end - row)
            plane = np.frombuffer(chunk.mant, dtype=np.float64).reshape(chunk.count, n)
            parts.append(plane[offset:offset + take])
            row += take
        else:
            if not parts:
                result = np.zeros((0, n))
            elif len(parts) == 1:
                result = parts[0]
            else:
                result = np.concatenate(parts)
            result.flags.writeable = False
        self._rows[key] = result
        return result


class CreditRef(FrozenDict):
    """Immutable serializable trace descriptor bound to its anchor.

    The dict items are the small journal/state payload (layout, UID row order,
    numeric kernel, chunked anchor cid, bounded segments, terminal clock). The
    anchor is held by a private strong reference so in-memory contexts keep it
    alive; it is never serialized and is shared, not copied, by deepcopy.
    """

    def __init__(self, descriptor: Mapping, anchor: CreditAnchor):
        super().__init__(descriptor)
        self._anchor = anchor

    @property
    def anchor(self) -> CreditAnchor:
        return self._anchor

    @property
    def cid(self) -> str:
        return self["cid"]

    def rows(self, family, channel=None):
        return self._anchor.rows(family, channel)

    def matrix(self, family, channel=None):
        return self._anchor.matrix(family, channel)

    def row_start(self, family, channel=None) -> int:
        return _family_row_range(self, family, channel)[0]


def _validate_uid_order(edge_uids, node_uids, *, edge_count, n):
    """Numeric-kernel cells are bound to stable UIDs; publish and resolve share one rule."""
    for key, uids, count in (("edge_uids", edge_uids, edge_count),
                             ("node_uids", node_uids, n)):
        if uids is None:
            raise ValueError("credit descriptor %s is required for the numeric kernel" % key)
        if (not isinstance(uids, (list, tuple)) or len(uids) != count
                or any(not isinstance(u, int) or isinstance(u, bool) or u < 0 for u in uids)
                or len(set(uids)) != len(uids)):
            raise ValueError("credit descriptor %s is not a valid UID order" % key)


def _descriptor(cid, *, n, edge_count, input_channels, gate_channels,
                chunks, rows, byte_length, terminal_clock, codecs, bands,
                edge_uids, node_uids):
    return {
        "schema": CREDIT_SCHEMA,
        "kernel": NUMERIC_KERNEL,
        "version": CREDIT_VERSION,
        "cid": cid,
        "n": n,
        "edge_count": edge_count,
        "input_channels": list(input_channels),
        "gate_channels": list(gate_channels),
        "segments": {"chunk_rows": CHUNK_ROWS, "chunks": chunks,
                     "rows": rows, "bytes": byte_length,
                     "codecs": list(codecs),
                     "bands": [None if band is None else list(band) for band in bands],
                     "edge_uids": None if edge_uids is None else list(edge_uids),
                     "node_uids": None if node_uids is None else list(node_uids)},
        "terminal_clock": terminal_clock,
    }


def _pack_families(families, *, n, edge_count, input_channels, gate_channels):
    """Canonical row order: edge, bias, input channels sorted, gate channels sorted."""
    ordered = []
    ordered.extend(families["edge"])
    ordered.extend(families["bias"])
    for channel in input_channels:
        ordered.extend(families["input"][channel])
    for channel in gate_channels:
        ordered.extend(families["gate"][channel])
    chunks, codecs, bands = [], [], []
    for start in range(0, len(ordered), CHUNK_ROWS):
        chunk, codec, band = _encode_chunk(ordered[start:start + CHUNK_ROWS], n)
        chunks.append(chunk)
        codecs.append(codec)
        bands.append(band)
    return tuple(chunks), len(ordered), codecs, bands


class CreditStore:
    """Content-addressed immutable anchor registry with optional durable roots.

    RAM entries are strong references; an anchor stays alive while any ref or
    context holds it. ``mark_and_sweep`` reclaims only truly unreachable
    anchors: roots are the caller's state refs, every live RAM CreditRef, and
    every retained snapshot/journal of the durable roots. Durable publication
    and lookup reuse the checkpoint atomic artifact interface.
    """

    def __init__(self, limits: CreditLimits | None = None):
        self._anchors = {}
        self._durable_roots = []
        self._persisted = set()
        # Live refs are marked through weak values so an anchor held anywhere
        # in the process (contexts, VM frames, owned stages) stays reachable
        # without the registry owning it.
        self._live_refs = weakref.WeakValueDictionary()
        self.limits = limits if limits is not None else CreditLimits()
        self.reservations = ReservationLedger()

    def _track(self, ref: CreditRef) -> CreditRef:
        self._live_refs[id(ref)] = ref
        return ref

    def live_ref_cids(self) -> set:
        return {ref.cid for ref in self._live_refs.values()}

    def register_durable(self, checkpoint_store) -> None:
        if checkpoint_store is not None and checkpoint_store not in self._durable_roots:
            self._durable_roots.append(checkpoint_store)

    def publish(self, families, *, n, edge_count, input_channels, gate_channels,
                terminal_clock, edge_uids=None, node_uids=None) -> CreditRef:
        _validate_uid_order(edge_uids, node_uids, edge_count=edge_count, n=n)
        input_channels = tuple(sorted(input_channels))
        gate_channels = tuple(sorted(gate_channels))
        chunks, rows, codecs, bands = _pack_families(
            families, n=n, edge_count=edge_count,
            input_channels=input_channels, gate_channels=gate_channels)
        payload = b"".join(chunks)
        cid = sha256_bytes(payload)
        descriptor = _descriptor(
            cid, n=n, edge_count=edge_count, input_channels=input_channels,
            gate_channels=gate_channels, chunks=len(chunks), rows=rows,
            byte_length=len(payload), terminal_clock=terminal_clock,
            codecs=codecs, bands=bands, edge_uids=edge_uids, node_uids=node_uids)
        anchor = self._anchors.get(cid)
        if anchor is None:
            anchor = CreditAnchor(cid, chunks, descriptor)
            self._anchors[cid] = anchor
        return self._track(CreditRef(descriptor, anchor))

    def _load_durable(self, cid, descriptor):
        name = "credit_%s.bin" % cid
        for root in self._durable_roots:
            try:
                payload = root.read_artifact(name, cid)
            except Exception:
                continue
            if len(payload) != descriptor["segments"]["bytes"]:
                raise ValueError("durable credit anchor byte length differs from its descriptor")
            chunks = _split_chunks(payload, descriptor)
            anchor = CreditAnchor(cid, chunks, descriptor)
            self._anchors[cid] = anchor
            self._persisted.add(cid)
            return anchor
        return None

    def resolve(self, descriptor) -> CreditRef:
        if not isinstance(descriptor, Mapping):
            raise ValueError("credit ref descriptor must be a mapping")
        if descriptor.get("schema") != CREDIT_SCHEMA:
            raise ValueError("unsupported credit schema")
        if descriptor.get("kernel") not in KNOWN_KERNELS:
            raise ValueError("unsupported credit numeric kernel")
        if descriptor.get("version") != CREDIT_VERSION:
            raise ValueError("unsupported credit version")
        cid = descriptor.get("cid")
        if not isinstance(cid, str) or len(cid) != 64 or any(c not in "0123456789abcdef" for c in cid):
            raise ValueError("invalid credit anchor cid")
        for key in ("n", "edge_count", "input_channels", "gate_channels", "segments", "terminal_clock"):
            if key not in descriptor:
                raise ValueError("credit ref descriptor is missing layout binding")
        if descriptor["kernel"] == NUMERIC_KERNEL:
            segments = descriptor["segments"]
            if (len(segments.get("codecs", ())) != segments["chunks"]
                    or len(segments.get("bands", ())) != segments["chunks"]
                    or any(codec not in (CODEC_F64, CODEC_W64) for codec in segments["codecs"])):
                raise ValueError("credit ref descriptor is missing chunk codecs or bands")
            _validate_uid_order(segments.get("edge_uids"), segments.get("node_uids"),
                                edge_count=descriptor["edge_count"], n=descriptor["n"])
        anchor = self._anchors.get(cid)
        if anchor is None:
            anchor = self._load_durable(cid, descriptor)
        if anchor is None:
            raise ValueError("credit anchor is unavailable: %s" % cid)
        if anchor.descriptor["segments"]["bytes"] != descriptor["segments"]["bytes"]:
            raise ValueError("credit anchor layout differs from its descriptor")
        return self._track(CreditRef(freeze_json(dict(descriptor)), anchor))

    def persist(self, ref: CreditRef, root=None) -> None:
        """Write the anchor atomically before any journal record references it."""
        roots = [root] if root is not None else self._durable_roots
        payload = ref.anchor.payload()
        name = "credit_%s.bin" % ref.cid
        for checkpoint_store in roots:
            if checkpoint_store is None:
                continue
            checkpoint_store.write_artifact(name, payload)
            self._persisted.add(ref.cid)

    def persist_cid(self, cid: str, root) -> None:
        """Publish a held anchor by cid to ``root``; an absent anchor must already
        be on that root's disk, or the journal would name a missing object."""
        if root is None:
            return
        anchor = self._anchors.get(cid)
        if anchor is None:
            if not root.has_credit_artifact(cid):
                raise CheckpointError(
                    "credit anchor %s is neither resident nor durable in %s" % (cid, root.root))
            return
        root.write_artifact("credit_%s.bin" % cid, anchor.payload())
        self._persisted.add(cid)

    def retire_unrooted(self, root_cids) -> int:
        """Drop every unrooted anchor from RAM, persisted or not.

        A persisted anchor is re-loadable from its durable root, so retiring it
        from RAM is always safe. An unpersisted anchor that no root and no live
        CreditRef references is a true orphan (a superseded intermediate trace or
        a discarded trial stage); keeping it would grow RAM without bound over a
        long life. ``mark_and_sweep`` passes roots that include every live RAM
        CreditRef, so an anchor still referenced in memory is never dropped here.
        Without a durable store, a thawed descriptor export is restorable only
        while some live ref still holds its anchor; persistence requires an
        attached checkpoint store.
        """
        roots = set(root_cids)
        retired = 0
        for cid in list(self._anchors):
            if cid not in roots:
                del self._anchors[cid]
                retired += 1
        return retired

    def drop_unreferenced(self, cids) -> int:
        """Retire the given anchors from RAM unless a live CreditRef still holds
        them. The caller passes only anchors no committed root names."""
        live = self.live_ref_cids()
        dropped = 0
        for cid in cids:
            if cid not in live and self._anchors.pop(cid, None) is not None:
                dropped += 1
        return dropped

    def object_bytes(self) -> int:
        """Total credit object footprint: RAM anchors plus the durable namespace.

        Each storage tier is counted once per object; an anchor resident in
        both RAM and disk occupies both. This is the total-bytes quota base,
        independent of the rebuild horizon.
        """
        total = sum(anchor.ram_bytes for anchor in self._anchors.values())
        for checkpoint_store in self._durable_roots:
            total += checkpoint_store.credit_artifact_bytes()
        return total

    def scoped_object_bytes(self, root_cids, disk_root=None) -> int:
        """Object bytes for one subject's own roots: its referenced RAM anchors
        plus its own durable credit namespace. The process-wide registry may
        hold other subjects' anchors; a per-subject quota must not count those.
        """
        total = sum(self._anchors[cid].ram_bytes for cid in root_cids if cid in self._anchors)
        if disk_root is not None:
            total += disk_root.credit_artifact_bytes()
        return total

    def durable_root_cids(self) -> set:
        """Cids referenced by retained snapshots/journals of every durable root.

        A snapshot left behind by a failed prune is still on disk and still
        marks its objects; journal deltas keep pre-compaction heads reachable.
        """
        cids = set()
        for checkpoint_store in self._durable_roots:
            cids |= checkpoint_store.retained_root_cids(collect_credit_cids)
        return cids

    def reserve(self, transaction_id, *, rebuild_h=0, current_bytes=None, **amounts) -> dict:
        """Pre-action admission (§4): check quotas before anything is allocated.

        Projected object bytes (current footprint + outstanding reservations +
        this request) and the rebuild horizon are checked against their
        separate limits. CreditCapacityError stops admission without touching
        existing debt: pending effects, OPEN contexts and other reservations.
        ``current_bytes`` scopes the footprint to the calling subject's own roots;
        when omitted the process-wide total is used.
        """
        unknown = set(amounts) - set(RESERVATION_CATEGORIES)
        if unknown:
            raise ValueError(f"unknown reservation categories: {sorted(unknown)}")
        if not isinstance(rebuild_h, int) or isinstance(rebuild_h, bool) or rebuild_h < 0:
            raise ValueError("rebuild_h must be a nonnegative int")
        limits = self.limits
        if limits.max_object_bytes is not None:
            outstanding = self.reservations.outstanding(exclude=transaction_id)
            base = self.object_bytes() if current_bytes is None else current_bytes
            projected = (base
                         + sum(outstanding[category] for category in _OBJECT_CATEGORIES)
                         + sum(amounts.get(category, 0) for category in _OBJECT_CATEGORIES))
            if projected > limits.max_object_bytes:
                raise CreditCapacityError(
                    "credit object bytes reservation exceeds the authorized total: "
                    f"projected {projected} > {limits.max_object_bytes}")
        if limits.max_rebuild_h is not None and rebuild_h > limits.max_rebuild_h:
            raise CreditCapacityError(
                f"credit rebuild horizon {rebuild_h} exceeds the authorized maximum "
                f"{limits.max_rebuild_h}")
        return self.reservations.record(transaction_id, amounts)

    def release(self, transaction_id) -> bool:
        return self.reservations.release(transaction_id)

    def mark_and_sweep(self, root_cids) -> dict:
        """Complete-root mark&sweep: RAM retire plus credit-namespace disk GC.

        Roots = caller state roots ∪ live RAM refs ∪ retained snapshots and
        journals of every durable root. Only credit_<cid>.bin orphans are
        deleted; audit artifacts, journals and snapshots are never touched.
        If the durable root enumeration fails, the disk sweep is skipped (fail
        closed: objects are kept, never deleted on incomplete marks).
        """
        roots = set(root_cids) | self.live_ref_cids()
        gc_error = None
        try:
            roots |= self.durable_root_cids()
        except (CheckpointError, OSError, ValueError) as exc:
            gc_error = f"{type(exc).__name__}: {exc}"
        retired = self.retire_unrooted(roots)
        deleted = []
        if gc_error is None:
            sweep_ok: dict[str, bool] = {}
            for checkpoint_store in self._durable_roots:
                for name in checkpoint_store.list_credit_artifacts():
                    cid = name[len("credit_"):-len(".bin")]
                    if cid in roots:
                        continue
                    try:
                        removed = checkpoint_store.delete_credit_artifact(name)
                    except OSError:
                        sweep_ok[cid] = False
                        continue
                    if removed:
                        deleted.append(name)
                    sweep_ok.setdefault(cid, True)
            for cid, ok in sweep_ok.items():
                if ok:
                    self._persisted.discard(cid)
        return {"roots": len(roots), "retired_ram": retired,
                "deleted_artifacts": deleted, "gc_error": gc_error}


class OwnedCreditStage:
    """Mutable working buffer for one owned credit transaction.

    The stage owns the writable families and their dirty range; committing
    publishes a new immutable anchor and never mutates a previously shared ref.
    """

    def __init__(self, families):
        self.families = families
        self.dirty = {family for family in FAMILIES if family in families}

    @classmethod
    def zeros(cls, *, n, edge_count, input_channels, gate_channels):
        families = {
            "edge": [[0.0] * n for _ in range(edge_count)],
            "bias": [[0.0] * n for _ in range(n)],
            "input": {channel: [[0.0] * n for _ in range(n)] for channel in input_channels},
            "gate": {channel: [[0.0] * n for _ in range(n)] for channel in gate_channels},
        }
        return cls(families)

    def commit(self, *, terminal_clock, edge_uids=None, node_uids=None, store=None) -> CreditRef:
        store = DEFAULT_CREDIT_STORE if store is None else store
        families = self.families
        n = len(families["bias"])
        edge_count = len(families["edge"])
        return store.publish(
            families, n=n, edge_count=edge_count,
            input_channels=tuple(families["input"]), gate_channels=tuple(families["gate"]),
            terminal_clock=terminal_clock, edge_uids=edge_uids, node_uids=node_uids)


# One process-wide content-addressed registry. Anchors are immutable and keyed by
# content hash, so sharing across cores and runtimes is safe; durable roots are
# registered per checkpoint store and looked up by cid.
DEFAULT_CREDIT_STORE = CreditStore()


def _merge_clock(found, cid, clock):
    if cid not in found or (isinstance(clock, int)
                            and (not isinstance(found[cid], int) or clock < found[cid])):
        found[cid] = clock


def collect_credit_roots(value):
    """Walk a state and map every referenced credit cid to its terminal clock.

    One enumeration serves mark&sweep and the rebuild-horizon admission: live
    core, baseline, pending/owned transactions, OPEN contexts, VM frame state
    and proof/audit structures all serialize their refs into the state, so a
    single walk covers every root the runtime persists. The earliest terminal
    clock per cid wins (a cid is one immutable payload).

    A frozen subtree whose every container child is itself frozen cannot
    change, so its root map is kept on the object itself (content, not id,
    §4:28) and a later walk merges it without descending. Callers always get
    a fresh dict.
    """
    found = {}
    # Frame [roots, memoizable]: frozen containers own one; plain containers
    # write into the nearest frozen ancestor's frame and make it unmemoizable.
    stack = [(value, [found, False], None)]
    while stack:
        item, parent, own = stack.pop()
        if own is not None:
            if own[1]:
                item._credit_roots = own[0]
            else:
                parent[1] = False
            for cid, clock in own[0].items():
                _merge_clock(parent[0], cid, clock)
            continue
        if isinstance(item, CreditRef):
            _merge_clock(parent[0], item.cid, item.get("terminal_clock"))
            continue
        if not isinstance(item, (dict, list, tuple)):
            continue
        if isinstance(item, (FrozenDict, FrozenList)):
            memo = item.__dict__.get("_credit_roots")
            if memo is not None:
                for cid, clock in memo.items():
                    _merge_clock(parent[0], cid, clock)
                continue
            frame = [{}, True]
            stack.append((item, parent, frame))
        else:
            frame = parent
            frame[1] = False
        if isinstance(item, dict):
            # dict, not typing.Mapping: every state mapping is a dict subclass
            # (FrozenDict and CreditRef included), so the concrete dict check is
            # equivalent here and avoids the ABC __instancecheck__ that dominated
            # this root walk's CPU (§11 profile: hundreds of millions of calls).
            candidate = item.get("cid")
            if item.get("kernel") in KNOWN_KERNELS and isinstance(candidate, str):
                _merge_clock(frame[0], candidate, item.get("terminal_clock"))
            children = item.values()
        else:
            children = item
        for child in children:
            if isinstance(child, (dict, list, tuple)):
                stack.append((child, frame, None))
    return found


def collect_credit_cids(value):
    """Walk a frozen state and collect every referenced credit anchor cid."""
    return set(collect_credit_roots(value))