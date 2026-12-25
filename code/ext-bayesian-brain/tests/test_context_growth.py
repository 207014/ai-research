import copy
import json

import numpy as np
import pytest
import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig
from brain3.context_growth import widen_context_channels, grow_context_and_handoff, finish_context_transaction
from brain3.optim import DMLFriendlyAdamW


def setup_model():
    torch.manual_seed(41)
    net = Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=4,
        dilations=(1, 2), context_residual_dilations=(3, 5), context_identity_bypass=True,
        cognitive_expansion_hidden=12, cognitive_expansion_blocks=2, cognitive_growth_gate=.25))
    opt = DMLFriendlyAdamW(net.parameters(), lr=.003, weight_decay=.01)
    x = torch.randint(1, 47, (1, 24))
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        net.language_logits(x).square().mean().backward(); opt.step()
    opt.zero_grad(set_to_none=True)
    return net, opt, x


def test_birth_preserves_all_depths_rng_and_mature_adam():
    net, opt, x = setup_model()
    before = net.reasoning_logits(x, anchors=[4, 13, 22], ticks=8, collect_depths=True)
    moments = copy.deepcopy(opt.state[net.encoder.convs[1].weight])
    weights = net.encoder.convs[1].weight.detach().clone()
    identity = net.encoder.embedding.weight
    rng = torch.random.get_rng_state().clone()
    report = widen_context_channels(net, opt, 12)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert net.encoder.embedding.weight is identity
    assert report['receptive_field'] == 23
    after = net.reasoning_logits(x, anchors=[4, 13, 22], ticks=8, collect_depths=True)
    for a, b in zip(before['depth_logits'], after['depth_logits']):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
    state = opt.state[net.encoder.convs[1].weight]
    assert state['step'] == moments['step']
    for key in ['exp_avg', 'exp_avg_sq']:
        assert torch.equal(state[key][:4, :4], moments[key])
    assert torch.equal(net.encoder.convs[1].weight[:4, :4], weights)
    assert all(region['step'] == 0 for region in state['coordinate_ages'])
    assert sum(p.numel() for group in opt.param_groups for p in group['params']) == sum(p.numel() for p in net.parameters())
    assert {id(p) for p in opt.param_groups[0]['params']} == {id(p) for p in net.parameters()}


def test_new_channels_wake_projection_then_hidden_and_remain_causal():
    net, opt, x = setup_model()
    widen_context_channels(net, opt, 12)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        net.language_logits(x).square().mean().backward()
        assert net.encoder.proj.weight.grad[:, 4:].abs().sum() > 0
        opt.step()
    assert net.encoder.convs[0].weight.grad[4:].abs().sum() > 0
    altered = x.clone(); altered[:, 12:] = (altered[:, 12:] % 46)+1
    torch.testing.assert_close(net.language_logits(x)[:, :12], net.language_logits(altered)[:, :12])
    restored = Brain3BlockLM(BlockLMConfig(**vars(net.config)))
    restored.load_state_dict(net.state_dict(), strict=True)
    new_opt = DMLFriendlyAdamW(restored.parameters())
    new_opt.load_state_dict(opt.state_dict())
    assert new_opt.state[restored.encoder.convs[0].weight]['coordinate_ages'][0]['step'] == 3


def test_existing_regional_age_and_dormancy_survive_context_growth():
    net, opt, _ = setup_model()
    parameter = net.encoder.convs[0].weight
    opt.fresh_coordinates(parameter, [[1, 2], [0, 8], [0, 3]], active=False)
    widen_context_channels(net, opt, 12)
    regions = opt.state[net.encoder.convs[0].weight]['coordinate_ages']
    assert regions[0] == {'box': [[1, 2], [0, 8], [0, 3]], 'step': 0, 'active': False}
    opt._validate_coordinate_ages(net.encoder.convs[0].weight, opt.state[net.encoder.convs[0].weight])
    with pytest.raises(ValueError, match='strictly increase'):
        widen_context_channels(net, opt, 12)


def test_atomic_handoff_preserves_position_history_lr_and_recovers_publication(tmp_path, monkeypatch):
    from brain3 import pretraining
    from brain3.checkpoint import build_ckpt
    net, opt, _ = setup_model()
    val = dict(identity='fixed', anchor_mean_ce={'0': 4., '1': 3.9},
               anchor_ce_gain={'1': .1})
    progress = dict(plan_identity='a'*64, corpus_id='b'*64, cursor=19, status='user_pause',
        language_blocks=10, baseline_development=val, baseline_confirmation=val,
        last_validation=val, adaptive_lr=None,
        dynamics_repair_state={'exposure': {'mismatch': .25, 'address': 0.}},
        cognitive_gate_control_state={'approved_gate': .25, 'previous_gate': .125, 'healthy_windows': 1})
    rng = np.random.default_rng(3)
    cp = build_ckpt(net, opt, config=net.config, global_step=123, seen_tokens=444,
                   epoch=0, shard=0, block_offset=19, data_rng=rng,
                   extra={'clean_pretraining': progress})
    plan = dict(identity='a'*64, corpus_id='b'*64, course_number=23, selected_lr=.003,
        checkpoint=str(tmp_path/'brain3.pt'), tokenizer=None, eval_every=1024,
        cognitive_gate_control={'mode': 'heldout_probe', 'step': .03125,
                                'healthy_windows': 2, 'min_hard_best_depth': 2})
    (tmp_path/'course_receipt.json').write_text('{}')
    monkeypatch.setattr(pretraining, 'load_runtime', lambda *_: (net, opt, rng, torch.device('cpu'), cp))
    result = grow_context_and_handoff(plan, work=tmp_path, channels=12)
    saved = torch.load(plan['checkpoint'], weights_only=False)
    state = saved['extra']['clean_pretraining']
    successor = json.loads((tmp_path/'plan.json').read_text())
    assert saved['global_step'] == 123 and saved['seen_tokens'] == 444 and saved['block_offset'] == 19
    assert state['cursor'] == 19 and state['language_blocks'] == 10
    assert state['dynamics_repair_state'] == progress['dynamics_repair_state']
    assert successor['eval_every'] == 256 and successor['course_number'] == 24
    assert 'min_hard_best_depth' not in successor['cognitive_gate_control']
    assert saved['config']['conv_channels'] == 12
    assert result['projection_gradient_probe'] > 0
    journal = tmp_path/'context_growth_transaction.json'
    tx = json.loads(journal.read_text()); tx['status'] = 'prepared'; journal.write_text(json.dumps(tx))
    (tmp_path/'course_receipt.json').unlink()
    assert finish_context_transaction(tmp_path, plan['checkpoint']) == result
    assert json.loads(journal.read_text())['status'] == 'committed'
