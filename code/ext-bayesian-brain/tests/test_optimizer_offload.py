import copy

import pytest
import torch

from brain3.checkpoint import move_optimizer_state_to_param_device
from brain3.optim import DMLFriendlyAdamW
from brain3.train_block import bounded_dense_chunk_tokens
from brain3.train_telemetry import bounded_squared_sum


@pytest.mark.parametrize("chunk", [1, 7, 64])
def test_offloaded_adam_matches_normal_updates_and_exact_resume(chunk):
    torch.manual_seed(123)
    left = torch.nn.Parameter(torch.randn(11, 7))
    right = torch.nn.Parameter(left.detach().clone())
    options = dict(lr=2e-4, weight_decay=.03, betas=(.9, .99), eps=1e-8)
    normal = DMLFriendlyAdamW([left], **options)
    offload = DMLFriendlyAdamW([right], **options, state_offload_min_numel=1, offload_chunk_numel=chunk)
    resumed_param = resumed = None
    for index in range(6):
        gradient = torch.randn_like(left)
        left.grad = gradient.clone()
        right.grad = gradient.clone()
        normal.step()
        offload.step()
        # Different elementwise kernel widths can differ by floating rounding.
        torch.testing.assert_close(left, right, rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(normal.state[left]['exp_avg'], offload.state[right]['exp_avg'], rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(normal.state[left]['exp_avg_sq'], offload.state[right]['exp_avg_sq'], rtol=2e-6, atol=1e-7)
        if resumed is not None:
            resumed_param.grad = gradient.clone()
            resumed.step()
            assert torch.equal(resumed_param, right)
            assert torch.equal(resumed.state[resumed_param]['exp_avg'], offload.state[right]['exp_avg'])
        if index == 2:
            saved = copy.deepcopy(offload.state_dict())
            offload.load_state_dict(saved)
            move_optimizer_state_to_param_device(offload)
            assert offload.state[right]['step'] == 3
            assert offload.state[right]['exp_avg'].device.type == 'cpu'
            assert torch.equal(saved['state'][0]['exp_avg'], offload.state[right]['exp_avg'])
            resumed_param = torch.nn.Parameter(right.detach().clone())
            resumed = DMLFriendlyAdamW([resumed_param], **options, state_offload_min_numel=1, offload_chunk_numel=chunk)
            resumed.load_state_dict(copy.deepcopy(saved))


def test_saved_resident_optimizer_can_load_directly_into_offload_policy():
    param = torch.nn.Parameter(torch.ones(8))
    source = DMLFriendlyAdamW([param])
    param.grad = torch.ones(8)
    source.step()
    target = DMLFriendlyAdamW([param], state_offload_min_numel=1, offload_chunk_numel=3)
    target.load_state_dict(source.state_dict())
    assert target.offloads(param)
    assert target.state[param]['step'] == 1
    assert torch.equal(source.state[param]['exp_avg'], target.state[param]['exp_avg'])
    assert source.state[param]['exp_avg'].data_ptr() != target.state[param]['exp_avg'].data_ptr()


def test_larger_vocab_keeps_temporary_logits_bounded():
    assert bounded_dense_chunk_tokens(32000, 4095) == 4095
    assert bounded_dense_chunk_tokens(128000, 4095) == 1023
    assert bounded_dense_chunk_tokens(128000, 128) == 128


def test_bounded_gradient_reduction_keeps_every_coordinate():
    value = torch.arange(37, dtype=torch.float32) - 18
    assert torch.equal(bounded_squared_sum(value, chunk_elements=5), value.square().sum())
