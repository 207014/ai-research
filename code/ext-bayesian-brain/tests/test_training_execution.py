import copy
import json
from types import SimpleNamespace

import pytest
import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.optim import DMLFriendlyAdamW
from brain3.pretraining_policy import foundation_validation_interval
from brain3.train_block import dense_lm_chunk_tokens


def test_validation_returns_to_normal_only_after_all_components_are_open():
    plan = {'eval_every': 256, 'cognitive_gate_control': {'step': .125}}
    cfg = BlockLMConfig(vocab_size=47, dim=8)
    for field in ['mismatch_full_weight', 'address_repair_gate', 'cognitive_growth_gate']:
        setattr(cfg, field, .5)
        assert foundation_validation_interval(plan, cfg) == 256
        setattr(cfg, field, 1.)
    assert foundation_validation_interval(plan, cfg) == 1024
    assert foundation_validation_interval({'eval_every': 128}, cfg) == 128


def test_dense_budget_keeps_local_16gb_limit_and_uses_measured_cuda32_budget(monkeypatch):
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=128000),
        lm_head=SimpleNamespace(weight=SimpleNamespace(device=torch.device('cuda'))))
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=16*2**30))
    assert dense_lm_chunk_tokens(model) == 1023
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=32*2**30))
    assert dense_lm_chunk_tokens(model) == 2048
    assert dense_lm_chunk_tokens(model, 128) == 128
    model.lm_head.weight.device = torch.device('cpu')
    assert dense_lm_chunk_tokens(model) == 1023


def test_checkpoint_budget_respects_container_instead_of_host_ram(tmp_path, monkeypatch):
    import psutil
    from brain3.checkpoint import _host_staging_capacity
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=100*2**30))
    (tmp_path/'memory.max').write_text(str(32*2**30))
    (tmp_path/'memory.current').write_text(str(20*2**30))
    assert _host_staging_capacity(tmp_path) == 12*2**30
    (tmp_path/'memory.max').write_text('max')
    assert _host_staging_capacity(tmp_path) == 100*2**30


def test_single_write_checkpoint_preserves_complete_cpu_payload_and_atomic_destination(tmp_path, monkeypatch):
    from brain3 import checkpoint
    from brain3.learning_stages import stamp_stage, LearningStage
    from brain3.checkpoint import save_ckpt
    state = dict(model={'weight': torch.randn(7, 3)}, optimizer={'state': {
        0: {'step': 10000, 'exp_avg': torch.ones(7, 3), 'exp_avg_sq': torch.ones(7, 3)*.1,
            'coordinate_ages': [{'box': [[4,7],[0,3]], 'step': 2, 'active': True}]}}},
        global_step=123, seen_tokens=4096, epoch=0, shard=0, block_offset=19,
        extra=stamp_stage({}, LearningStage.FOUNDATION_PRETRAINING))
    monkeypatch.setattr(checkpoint, '_tensor_staging_size', lambda _: (100, True))
    monkeypatch.setattr(checkpoint, '_host_staging_capacity', lambda: 9*2**30)
    path = str(tmp_path/'brain3.pt')
    save_ckpt(state, path, stream_tensors=True)
    saved = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    assert torch.equal(saved['model']['weight'], state['model']['weight'])
    assert torch.equal(saved['optimizer']['state'][0]['exp_avg'], state['optimizer']['state'][0]['exp_avg'])
    assert saved['optimizer']['state'][0]['coordinate_ages'][0]['step'] == 2
    assert saved['global_step'] == 123 and saved['block_offset'] == 19
    assert json.loads((tmp_path/'brain3.meta.json').read_text())['serialization_profile'] == 'cpu_ram_staging'
    assert not list(tmp_path.glob('.checkpoint_stage_*'))
    # Failure before atomic replacement must retain the previous valid model.
    monkeypatch.setattr(checkpoint, '_save_cpu_staged', lambda *_: (_ for _ in ()).throw(OSError('disk failure')))
    with pytest.raises(OSError, match='disk failure'):
        save_ckpt({**state, 'global_step': 124}, path, stream_tensors=True)
    assert torch.load(path, weights_only=False)['global_step'] == 123


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA execution contract')
def test_fused_cuda_keeps_mature_and_newborn_ages_and_resumes():
    torch.manual_seed(4)
    p = torch.nn.Parameter(torch.randn(8, 7, device='cuda'))
    fresh = torch.nn.Parameter(p[4:].detach().clone())
    opt = DMLFriendlyAdamW([p], lr=.001, weight_decay=.02)
    opt.state[p] = {'step': 10000, 'exp_avg': torch.zeros_like(p), 'exp_avg_sq': torch.zeros_like(p)}
    opt.fresh_coordinates(p, [[4,8],[0,7]], active=False)
    ref = torch.optim.AdamW([fresh], lr=.001, weight_decay=.02, fused=True)
    for index in range(5):
        if index == 2:
            opt.activate_fresh_coordinates(p, True)
            fresh.data.copy_(p[4:])
        p.grad = torch.full_like(p, .7)
        if index < 2: p.grad[4:].zero_()
        opt.step()
        if index >= 2:
            fresh.grad = p.grad[4:].clone(); ref.step()
            torch.testing.assert_close(p[4:], fresh, atol=2e-7, rtol=2e-6)
        assert opt.last_cuda_fused_parameters == 1
        if index == 3:
            opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert type(opt.state[p]['step']) is int and opt.state[p]['step'] == 10005
    assert opt.state[p]['coordinate_ages'][0]['step'] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA execution contract')
def test_fused_cuda_matches_cpu_adam_for_varied_gradients_and_mature_moments():
    left = torch.nn.Parameter(torch.randn(17, 13))
    right = torch.nn.Parameter(left.detach().cuda())
    cpu = DMLFriendlyAdamW([left], lr=2e-4, betas=(.85,.995), weight_decay=.03)
    gpu = DMLFriendlyAdamW([right], lr=2e-4, betas=(.85,.995), weight_decay=.03)
    for index in range(6):
        gradient = torch.randn_like(left)
        left.grad = gradient; right.grad = gradient.cuda()
        cpu.step(); gpu.step()
        torch.testing.assert_close(left, right.cpu(), atol=2e-7, rtol=2e-6)
    assert gpu.last_cuda_fused_parameters == 1
    assert all(not torch.is_tensor(s['step']) for s in gpu.state.values())
