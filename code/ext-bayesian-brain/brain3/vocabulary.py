"""Append-only ByteLevel BPE expansion and explicit lexical-state migration.

This module prepares a tokenizer transition. It never changes the active
tokenizer, course, checkpoint, or memory store implicitly. Keeping token IDs
preserves inherited rows; it does not preserve segmentation or softmax mass.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any


def byte_alphabet() -> dict[int, str]:
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    characters = values.copy()
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            characters.append(256 + extra)
            extra += 1
    return dict(zip(values, map(chr, characters)))


def _pairs(values: list) -> list[tuple[str, str]]:
    result = []
    for value in values:
        pair = value.split(" ") if isinstance(value, str) else value
        if len(pair) != 2:
            raise ValueError("invalid BPE merge")
        result.append(tuple(pair))
    return result


def _identity(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_token_array(array, vocab_size: int) -> None:
    """Reject overflow-prone storage as well as out-of-range token values."""
    import numpy as np

    if type(vocab_size) is not int or vocab_size <= 5:
        raise ValueError("invalid vocabulary size")
    if array.dtype.kind not in "iu" or not array.size:
        raise ValueError("token array must contain integers")
    if np.iinfo(array.dtype).max < vocab_size - 1:
        raise ValueError("token storage dtype cannot represent this vocabulary")
    if int(array.min()) < 0 or int(array.max()) >= vocab_size:
        raise ValueError("token outside corpus vocabulary")


def extend_byte_bpe(parent: dict, donor: dict, target_size: int) -> tuple[dict, dict]:
    """Keep parent IDs/ranks and append byte coverage, then donor merge closure.

    Donor preprocessing and special tokens are deliberately not imported. They
    are separate model contracts, not part of lexical merge reuse.
    """
    if parent["model"]["type"] != "BPE" or donor["model"]["type"] != "BPE":
        raise ValueError("ByteLevel BPE models required")
    if parent.get("normalizer") is not None or parent.get("pre_tokenizer", {}).get("type") != "ByteLevel":
        raise ValueError("parent must be the unnormalized ByteLevel tokenizer")
    result = copy.deepcopy(parent)
    vocab = result["model"]["vocab"]
    old_size = len(vocab)
    if sorted(vocab.values()) != list(range(old_size)):
        raise ValueError("parent token IDs must be contiguous")
    if type(target_size) is not int or target_size < old_size + sum(
            symbol not in vocab for symbol in byte_alphabet().values()):
        raise ValueError("target must fit inherited vocabulary and all 256 bytes")
    rows = []
    for value, symbol in sorted(byte_alphabet().items()):
        if symbol not in vocab:
            token_id = len(vocab)
            vocab[symbol] = token_id
            rows.append({"id": token_id, "kind": "byte", "byte": value})
    merges = _pairs(result["model"]["merges"])
    original_merges = len(merges)
    seen = set(merges)
    consumed = 0
    for left, right in _pairs(donor["model"]["merges"]):
        if len(vocab) >= target_size:
            break
        consumed += 1
        if left not in vocab or right not in vocab:
            raise ValueError("donor merge dependency is absent")
        joined = left + right
        if joined not in vocab:
            token_id = len(vocab)
            rows.append({"id": token_id, "kind": "merge",
                         "left": vocab[left], "right": vocab[right],
                         "left_bytes": len(left), "right_bytes": len(right)})
            vocab[joined] = token_id
        if (left, right) not in seen:
            merges.append((left, right))
            seen.add((left, right))
    if len(vocab) != target_size:
        raise ValueError("donor cannot fill target vocabulary")
    result["model"]["merges"] = [list(pair) for pair in merges]
    receipt = {"schema": "brain3-vocabulary-expansion/v1", "old_size": old_size,
               "new_size": target_size, "parent_identity": _identity(parent),
               "donor_identity": _identity(donor), "tokenizer_identity": _identity(result),
               "preserved_merge_ranks": original_merges, "donor_merges_consumed": consumed,
               "rows": rows, "inherited_ids_preserved": True,
               "segmentation_preserved": False, "softmax_preserved": False}
    receipt["identity"] = _identity(receipt)
    return result, receipt


def expand_lexical_state(model: dict, optimizer: dict, parameter_names: list[str],
                         receipt: dict, *, new_bias_offset: float = -8.0) -> tuple[dict, dict]:
    """Expand only vocabulary rows; preserve old rows, moments and counters.

    New rows use byte/merge composition, zero Adam moments and a conservative
    initial output bias. This is an initialization, not a calibrated or
    function-preserving checkpoint promotion. Unchanged tensors are shared
    read-only with the input to avoid copying the full recurrent model.
    """
    import torch

    if receipt.get("schema") != "brain3-vocabulary-expansion/v1":
        raise ValueError("unsupported expansion receipt")
    identity = receipt.get("identity")
    if identity != _identity({k: v for k, v in receipt.items() if k != "identity"}):
        raise ValueError("expansion receipt identity mismatch")
    old, new = receipt["old_size"], receipt["new_size"]
    rows = receipt["rows"]
    if [row["id"] for row in rows] != list(range(old, new)):
        raise ValueError("new row IDs must be contiguous")
    if not math.isfinite(new_bias_offset) or new_bias_offset >= 0:
        raise ValueError("new output bias offset must be finite and negative")
    for row in rows:
        if row["kind"] == "byte":
            if type(row["byte"]) is not int or not 0 <= row["byte"] < 256:
                raise ValueError("invalid byte row")
        elif (row["kind"] != "merge" or any(
                type(row[key]) is not int or not 0 <= row[key] < row["id"]
                for key in ("left", "right")) or any(
                type(row[key]) is not int or row[key] <= 0
                for key in ("left_bytes", "right_bytes"))):
            raise ValueError("invalid merge dependency")
    names = ("encoder.embedding.weight", "lm_head.weight", "lm_head.bias")
    if any(name not in model or model[name].shape[0] != old for name in names):
        raise ValueError("model vocabulary rows differ from expansion parent")
    ids = [item for group in optimizer["param_groups"] for item in group["params"]]
    if len(ids) != len(parameter_names) or len(set(ids)) != len(ids) or len(set(parameter_names)) != len(ids):
        raise ValueError("explicit parameter order does not match optimizer")
    lookup = dict(zip(parameter_names, ids))
    if any(name not in lookup for name in names):
        raise ValueError("lexical parameters absent from optimizer order")
    migrated = dict(model)
    opt = dict(optimizer, state={key: dict(value) for key, value in optimizer["state"].items()},
               param_groups=[dict(group, params=list(group["params"])) for group in optimizer["param_groups"]])
    with torch.no_grad():
        for name in names:
            source = model[name]
            target = source.new_empty((new, *source.shape[1:]))
            target[:old].copy_(source)
            mean = source.mean(dim=0)
            for row in rows:
                index = row["id"]
                if name == "lm_head.bias":
                    target[index].copy_(mean + new_bias_offset)
                elif row["kind"] == "byte":
                    target[index].copy_(mean)
                else:
                    left, right = row["left_bytes"], row["right_bytes"]
                    target[index].copy_((target[row["left"]] * left + target[row["right"]] * right) / (left + right))
            migrated[name] = target
            state = opt["state"].get(lookup[name], {})
            for key, value in list(state.items()):
                if not torch.is_tensor(value) or value.ndim == 0:
                    continue
                if value.shape != source.shape:
                    raise ValueError("optimizer tensor shape differs from lexical parameter")
                expanded = value.new_zeros(target.shape)
                expanded[:old].copy_(value)
                state[key] = expanded
    return migrated, opt


def prepare_checkpoint_state(raw: dict, receipt: dict, tokenizer: dict,
                             tokenizer_file_sha256: str) -> dict:
    """Prepare a staging state only after the current course was retired safely."""
    import torch
    from .block_lm import Brain3BlockLM, BlockLMConfig
    from .checkpoint import tokenizer_hash_matches
    from .learning_stages import validate_checkpoint_contract, LearningStage

    if validate_checkpoint_contract(raw.get("extra")) is not LearningStage.FOUNDATION_PRETRAINING:
        raise ValueError("vocabulary migration currently requires Foundation")
    extra = raw.get("extra") or {}
    if ((extra.get("clean_pretraining") or {}).get("status") != "course_retired"
            or not (extra.get("pretraining_confirmation") or {}).get("capability_guard_passed")):
        raise ValueError("vocabulary migration requires a safely retired course")
    if not tokenizer_hash_matches(raw.get("tokenizer_hash"), receipt["parent_file_sha256"]):
        raise ValueError("checkpoint tokenizer differs from expansion parent")
    if _identity(tokenizer) != receipt["tokenizer_identity"]:
        raise ValueError("candidate tokenizer differs from expansion receipt")
    if raw["config"]["vocab_size"] != receipt["old_size"]:
        raise ValueError("checkpoint vocabulary differs from expansion parent")
    with torch.device("meta"):
        template = Brain3BlockLM(BlockLMConfig(**raw["config"]))
    names = [name for name, _ in template.named_parameters()]
    model, optimizer = expand_lexical_state(raw["model"], raw["optimizer"], names, receipt)
    out = dict(raw, model=model, optimizer=optimizer,
               config=dict(raw["config"], vocab_size=receipt["new_size"]),
               tokenizer_hash=tokenizer_file_sha256, extra=copy.deepcopy(extra))
    out["extra"]["vocabulary_migration"] = {
        "schema": "brain3-vocabulary-checkpoint-migration/v1",
        "status": "requires_bias_calibration", "expansion_identity": receipt["identity"],
        "old_tokenizer_sha256": receipt["parent_file_sha256"],
        "new_tokenizer_sha256": tokenizer_file_sha256,
        "old_size": receipt["old_size"], "new_size": receipt["new_size"],
        "inherited_global_step": raw["global_step"],
        "inherited_seen_tokens": raw["seen_tokens"],
        "inherited_rows_and_moments_preserved": True,
        "segmentation_and_softmax_preserved": False,
    }
    return out
