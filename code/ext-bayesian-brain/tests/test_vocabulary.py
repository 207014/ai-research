import copy
import json

import pytest
import torch
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteDecoder

from brain3.vocabulary import byte_alphabet, extend_byte_bpe, expand_lexical_state, validate_token_array


def fixture():
    symbols = byte_alphabet()
    vocab = {"<unk>": 0, **{value: i + 1 for i, value in enumerate(symbols.values())}}
    parent = Tokenizer(BPE(vocab, [], unk_token="<unk>"))
    parent.pre_tokenizer = ByteLevel(add_prefix_space=False)
    parent.decoder = ByteDecoder()
    parent = json.loads(parent.to_str())
    donor = copy.deepcopy(parent)
    donor["model"]["vocab"].update({"ab": len(vocab), "abc": len(vocab) + 1})
    donor["model"]["merges"] = [["a", "b"], ["ab", "c"]]
    return parent, donor


def test_append_ids_byte_coverage_and_exact_text_roundtrip():
    parent, donor = fixture()
    result, receipt = extend_byte_bpe(parent, donor, 259)
    assert all(result["model"]["vocab"][token] == index for token, index in parent["model"]["vocab"].items())
    assert result["added_tokens"] == parent["added_tokens"]
    assert set(byte_alphabet().values()) <= result["model"]["vocab"].keys()
    tok = Tokenizer.from_str(json.dumps(result))
    for text in ("abc", "中文𰻞", "Русский العربية हिन्दी", "\x01\x7f", "x\n\t=3"):
        encoded = tok.encode(text, add_special_tokens=False)
        assert 0 not in encoded.ids
        assert tok.decode(encoded.ids, skip_special_tokens=False) == text
    assert not receipt["softmax_preserved"]


def test_missing_bytes_are_added_before_merges():
    parent, donor = fixture()
    symbol = byte_alphabet()[244]
    del parent["model"]["vocab"][symbol]
    parent["model"]["vocab"] = {key: i for i, key in enumerate(parent["model"]["vocab"])}
    _, receipt = extend_byte_bpe(parent, donor, 258)
    assert receipt["rows"][0] == {"id": 256, "kind": "byte", "byte": 244}
    with pytest.raises(ValueError):
        extend_byte_bpe(parent, donor, 256)


def test_migration_preserves_old_logits_moments_and_counter_but_not_softmax():
    parent, donor = fixture()
    _, receipt = extend_byte_bpe(parent, donor, 259)
    torch.manual_seed(7)
    names = ["encoder.embedding.weight", "core.weight", "lm_head.weight", "lm_head.bias"]
    model = {names[0]: torch.randn(257, 8), names[1]: torch.randn(8, 8),
             names[2]: torch.randn(257, 8), names[3]: torch.randn(257)}
    optimizer = {"param_groups": [{"params": list(range(4)), "lr": 1e-6}],
                 "state": {i: {"step": 700000, "exp_avg": torch.ones_like(model[name]),
                               "exp_avg_sq": torch.ones_like(model[name]) * 2}
                           for i, name in enumerate(names)}}
    migrated, opt = expand_lexical_state(model, optimizer, names, receipt)
    for i, name in enumerate(names):
        old = model[name]
        assert torch.equal(migrated[name][:len(old)], old)
        assert opt["state"][i]["step"] == 700000
        assert torch.equal(opt["state"][i]["exp_avg"][:len(old)], optimizer["state"][i]["exp_avg"])
        if name != "core.weight":
            assert torch.count_nonzero(opt["state"][i]["exp_avg"][257:]) == 0
    assert migrated["core.weight"] is model["core.weight"]
    ids = torch.tensor([4, 10, 34])
    before = model[names[0]][ids] @ model[names[1]]
    after = migrated[names[0]][ids] @ migrated[names[1]]
    old_logits = before @ model[names[2]].T + model[names[3]]
    new_logits = after @ migrated[names[2]].T + migrated[names[3]]
    assert torch.equal(old_logits, new_logits[:, :257])
    # Use a zero hidden state: saturated random logits can hide the extra
    # denominator mass through finite-precision rounding.
    assert not torch.equal(model[names[3]].softmax(-1), migrated[names[3]].softmax(-1)[:257])
    bad = dict(receipt, identity="wrong")
    with pytest.raises(ValueError, match="identity"):
        expand_lexical_state(model, optimizer, names, bad)


def test_large_vocabulary_requires_wide_storage_and_rejects_invalid_ids():
    validate_token_array(np.array([0, 31999], dtype=np.uint16), 32000)
    validate_token_array(np.array([0, 127999], dtype=np.int32), 128000)
    with pytest.raises(ValueError, match="dtype"):
        validate_token_array(np.array([0, 31999], dtype=np.uint16), 128000)
    for ids in ([0, 128000], [-1, 12]):
        with pytest.raises(ValueError, match="outside"):
            validate_token_array(np.array(ids, dtype=np.int32), 128000)


def test_checkpoint_preparation_preserves_counters_and_requires_retirement():
    from dataclasses import asdict
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.optim import DMLFriendlyAdamW
    from brain3.vocabulary import prepare_checkpoint_state, _identity

    parent, donor = fixture()
    tokenizer, receipt = extend_byte_bpe(parent, donor, 259)
    receipt['parent_file_sha256'] = 'a' * 64
    receipt['identity'] = _identity({k: v for k, v in receipt.items() if k != 'identity'})
    model = Brain3BlockLM(BlockLMConfig(vocab_size=257, dim=8, conv_channels=12, dilations=(1, 2)))
    optimizer = DMLFriendlyAdamW(model.parameters())
    raw = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'config': asdict(model.config),
           'global_step': 123, 'seen_tokens': 456, 'tokenizer_hash': 'a' * 64,
           'extra': {'clean_pretraining': {'status': 'course_retired'},
                     'pretraining_confirmation': {'capability_guard_passed': True}}}
    prepared = prepare_checkpoint_state(raw, receipt, tokenizer, 'b' * 64)
    assert prepared['global_step'] == 123 and prepared['seen_tokens'] == 456
    assert prepared['config']['vocab_size'] == 259
    assert prepared['model']['lm_head.weight'].shape == (259, 8)
    assert prepared['tokenizer_hash'] == 'b' * 64
    assert torch.equal(prepared['model']['lm_head.weight'][:257], raw['model']['lm_head.weight'])
    raw['extra']['clean_pretraining']['status'] = 'running'
    with pytest.raises(ValueError, match='retired'):
        prepare_checkpoint_state(raw, receipt, tokenizer, 'b' * 64)
