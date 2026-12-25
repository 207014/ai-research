"""Reference implementation of the frozen M6 heredity mutation law.

This module is intentionally CPU/pure-Python first. GPU copy kernels must match these
semantics; tests use it as the readable oracle for reachability and structural events.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .m6_config import M6Config
from .m6_reaction import (
    CONNECTED_DEST_COUNT,
    CONNECTED_SOURCE_COUNT,
    decode_reaction_v3,
    encode_reaction_v3,
    remap_destination,
    remap_source,
)

GenomeWord = tuple[int, int]


@dataclass(frozen=True)
class MutationStats:
    point_flips: int = 0
    source_remaps: int = 0
    destination_remaps: int = 0
    insertions: int = 0
    deletions: int = 0
    duplications: int = 0
    capacity_blocked: int = 0


def _replace(stats: MutationStats, **updates: int) -> MutationStats:
    values = stats.__dict__.copy()
    for key, delta in updates.items():
        values[key] = int(values[key]) + int(delta)
    return MutationStats(**values)


def valid_random_reaction(rng: np.random.Generator) -> GenomeWord:
    """Draw one syntax-connected but behavior-neutral v3 reaction.

    Source/destination are uniform over connected low-level channels. Gain has symmetric
    nonzero sign/magnitude. No high-level behavior is represented here.
    """
    src = int(rng.integers(0, CONNECTED_SOURCE_COUNT))
    dst = int(rng.integers(0, CONNECTED_DEST_COUNT))
    sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
    magnitude_code = int(rng.integers(1, 257))
    gain = sign * (magnitude_code / 32.0)
    bias_code = int(rng.integers(-511, 512))
    bias = bias_code / 64.0
    src_addr = int(rng.integers(-128, 128))
    dst_addr = int(rng.integers(-128, 128))
    selector = int(rng.integers(0, 256))
    reserved = int(rng.integers(0, 256))
    return encode_reaction_v3(
        src,
        dst,
        gain=gain,
        bias=bias,
        src_addr=src_addr,
        dst_addr=dst_addr,
        selector=selector,
        reserved=reserved,
    )


def _flip_one_bit(lo: int, hi: int, bit: int) -> GenomeWord:
    bit = int(bit)
    if not (0 <= bit < 64):
        raise ValueError("bit 必须位于 [0,63]")
    if bit < 32:
        lo = (int(lo) ^ (1 << bit)) & 0xFFFFFFFF
    else:
        hi = (int(hi) ^ (1 << (bit - 32))) & 0xFFFFFFFF
    return int(lo), int(hi)


def mutate_copied_instruction(
    word: GenomeWord,
    rng: np.random.Generator,
    cfg: M6Config,
) -> tuple[GenomeWord, MutationStats]:
    """Apply per-instruction point error then neutral channel-field remap."""
    lo, hi = int(word[0]), int(word[1])
    stats = MutationStats()

    if float(rng.random()) < float(cfg.copy_point_error_rate):
        lo, hi = _flip_one_bit(lo, hi, int(rng.integers(0, 64)))
        stats = _replace(stats, point_flips=1)

    if float(rng.random()) < float(cfg.copy_channel_remap_rate):
        if int(rng.integers(0, 2)) == 0:
            old = decode_reaction_v3(lo, hi).src
            # Uniform over valid targets except current when current is connected.
            target = int(rng.integers(0, CONNECTED_SOURCE_COUNT - (1 if 0 <= old < CONNECTED_SOURCE_COUNT else 0)))
            if 0 <= old < CONNECTED_SOURCE_COUNT and target >= old:
                target += 1
            lo = remap_source(lo, target)
            stats = _replace(stats, source_remaps=1)
        else:
            old = decode_reaction_v3(lo, hi).dst
            target = int(rng.integers(0, CONNECTED_DEST_COUNT - (1 if 0 <= old < CONNECTED_DEST_COUNT else 0)))
            if 0 <= old < CONNECTED_DEST_COUNT and target >= old:
                target += 1
            lo = remap_destination(lo, target)
            stats = _replace(stats, destination_remaps=1)
    return (int(lo), int(hi)), stats


def mutate_genome_reference(
    genome: Iterable[GenomeWord],
    rng: np.random.Generator,
    cfg: M6Config,
) -> tuple[list[GenomeWord], MutationStats]:
    """Copy a genome with frozen M6 per-instruction and one categorical structural event."""
    source = [(int(lo), int(hi)) for lo, hi in genome]
    copied: list[GenomeWord] = []
    stats = MutationStats()
    for word in source:
        new_word, s = mutate_copied_instruction(word, rng, cfg)
        copied.append(new_word)
        stats = MutationStats(**{
            key: int(getattr(stats, key)) + int(getattr(s, key))
            for key in stats.__dict__
        })

    u = float(rng.random())
    p_insert = float(cfg.copy_insert_rate)
    p_delete = float(cfg.copy_delete_rate)
    p_duplicate = float(cfg.copy_duplicate_rate)
    max_len = int(cfg.genome_max_instructions)

    if u < p_insert:
        if len(copied) < max_len:
            pos = int(rng.integers(0, len(copied) + 1))
            copied.insert(pos, valid_random_reaction(rng))
            stats = _replace(stats, insertions=1)
        else:
            stats = _replace(stats, capacity_blocked=1)
    elif u < p_insert + p_delete:
        if len(copied) > 1:
            pos = int(rng.integers(0, len(copied)))
            del copied[pos]
            stats = _replace(stats, deletions=1)
    elif u < p_insert + p_delete + p_duplicate:
        if copied:
            seg_len = int(rng.integers(1, 5))
            seg_len = min(seg_len, len(copied))
            start = int(rng.integers(0, len(copied) - seg_len + 1))
            room = max_len - len(copied)
            if room >= seg_len:
                pos = int(rng.integers(0, len(copied) + 1))
                copied[pos:pos] = copied[start:start + seg_len]
                stats = _replace(stats, duplications=1)
            else:
                stats = _replace(stats, capacity_blocked=1)

    return copied, stats


def neutral_channel_reachability_audit(
    cfg: M6Config,
    *,
    offspring: int = 10_000,
    base_len: int = 8,
    seed: int = 6102026,
) -> dict[str, object]:
    """No-selection mutation-supply audit frozen by M6 theory.

    Each offspring is an independent copy of a neutral connected base genome; we count
    actual remap targets and valid-insertion endpoints. This tests the mutation operator,
    not ecological fitness.
    """
    if base_len <= 0:
        raise ValueError("base_len 必须 > 0")
    rng = np.random.default_rng(int(seed))
    base = [
        encode_reaction_v3(i % CONNECTED_SOURCE_COUNT, i % CONNECTED_DEST_COUNT, gain=1.0)
        for i in range(int(base_len))
    ]
    source_seen: set[int] = set()
    dest_seen: set[int] = set()
    source_remaps = 0
    dest_remaps = 0
    insertions = 0

    for _ in range(int(offspring)):
        child, stats = mutate_genome_reference(base, rng, cfg)
        source_remaps += stats.source_remaps
        dest_remaps += stats.destination_remaps
        insertions += stats.insertions
        # Count connected endpoints actually present in the resulting neutral child.
        for lo, hi in child:
            w = decode_reaction_v3(lo, hi)
            if 0 <= w.src < CONNECTED_SOURCE_COUNT:
                source_seen.add(w.src)
            if 0 <= w.dst < CONNECTED_DEST_COUNT:
                dest_seen.add(w.dst)

    return {
        "offspring": int(offspring),
        "base_len": int(base_len),
        "source_seen": tuple(sorted(source_seen)),
        "destination_seen": tuple(sorted(dest_seen)),
        "source_coverage": len(source_seen),
        "destination_coverage": len(dest_seen),
        "source_remaps": int(source_remaps),
        "destination_remaps": int(dest_remaps),
        "insertions": int(insertions),
    }
