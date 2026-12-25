import torch

from tools.measure_dialogue_depth import supervised_anchors


def test_supervised_anchors_skip_masked_targets():
    labels = torch.tensor([[-100, -100, 7, -100, 9, 10]])
    assert supervised_anchors(labels) == [1, 3, 4]


def test_supervised_anchors_rejects_short_input():
    import pytest

    with pytest.raises(ValueError):
        supervised_anchors(torch.tensor([[-100]]))
