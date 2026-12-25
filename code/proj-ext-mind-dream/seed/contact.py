"""Contact on a digital surface. Socket addresses carry no task labels."""

import hashlib
from functools import lru_cache


def initial_paths(count):
    """Tile the surface for already-existing cells without inventing ancestors."""
    if count < 1:
        raise ValueError("a surface needs a living cell")
    depth = count.bit_length() - 1
    leaves = [format(i, f"0{depth}b") if depth else "" for i in range(1 << depth)]
    splits = count - len(leaves)
    return [piece for i, p in enumerate(leaves) for piece in
            ((p + "0", p + "1") if i < splits else (p,))]


@lru_cache(maxsize=4096)
def _prefix(channel, depth):
    # SHAKE supplies more address bits as tissue subdivides; no fixed depth cap.
    digest = hashlib.shake_256(channel.encode("utf-8")).digest((depth + 7) // 8)
    return ''.join(format(byte, '08b') for byte in digest)[:depth]


def touches(path, channel):
    return not path or _prefix(channel, len(path)) == path


def daughter_paths(path, occupied):
    """Bud into touching free surface, otherwise partition the mother's tile."""
    depth = max(map(len, occupied), default=len(path))
    width = 1 << (depth - len(path))
    start = int(path or '0', 2) * width
    end = start + width
    left, right = 0, 1 << depth
    for other in occupied:
        span = 1 << (depth - len(other))
        lo = int(other or '0', 2) * span
        if lo + span <= start:
            left = max(left, lo + span)
        elif lo >= end:
            right = min(right, lo)
    gaps = (start - left, right - end)
    # Both faces are physical. On a tie preserve the historical sibling direction.
    side = max(range(2), key=lambda i: (min(width, gaps[i]), i == int(path.endswith('0'))))
    if not gaps[side]:
        return [path + '0', path + '1']
    shift = min(width, gaps[side]).bit_length() - 1
    lo = end if side else start - (1 << shift)
    return [path, format(lo >> shift, f'0{depth - shift}b')]


def neighbors(paths):
    """Only occupied intervals sharing an endpoint are in surface contact."""
    depth = max(map(len, paths), default=0)
    rows = [[] for _ in paths]
    last_end = last_cell = None
    for i in sorted(range(len(paths)), key=paths.__getitem__):
        p = paths[i]
        start = int(p or '0', 2) << (depth - len(p))
        if start == last_end:
            rows[i].append(last_cell)
            rows[last_cell].append(i)
        last_end, last_cell = start + (1 << (depth - len(p))), i
    return tuple(tuple(row) for row in rows)
