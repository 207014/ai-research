import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig
from brain3.learning_stages import LearningStage


def tiny_model():
    torch.manual_seed(0)
    config = BlockLMConfig(vocab_size=32, dim=16, conv_channels=4, ticks=2,
                           n_anchors=2, context_residual_dilations=(),
                           cognitive_expansion_blocks=0, plastic_newborn_max=8)
    return Brain3BlockLM(config).eval()


def test_recall_gate_is_born_closed_and_legacy_checkpoints_still_load():
    model = tiny_model()
    assert float(torch.sigmoid(model.recall_gate)) < 0.2
    legacy = {name: value for name, value in model.state_dict().items()
              if name != "recall_gate"}
    reloaded = tiny_model()
    reloaded.load_state_dict(legacy, strict=True)
    assert torch.equal(reloaded.recall_gate.detach(), model.recall_gate.detach())


def test_gate_controls_recalled_attention_contribution():
    model = tiny_model()
    tokens = torch.randint(1, 30, (1, 10))
    stage = LearningStage.MEMORY_PRETRAINING

    def run(gate_value: float):
        with torch.no_grad():
            model.recall_gate.fill_(gate_value)
        thought = model.begin_thought(tokens)
        model.attach_recalled_memory(
            thought, torch.randn(1, 4, 16), torch.randn(1, 4, 16),
            ("a", "b", "c", "d"), stage=stage)
        model.cognitive_step(thought, include_recalled_memory=True,
                             learning_stage=stage)
        return model.lm_head(thought.state)

    closed = run(-30.0)
    opened = run(30.0)
    assert not torch.allclose(closed, opened, atol=1e-3)


def test_gate_receives_gradient_from_the_normal_readout():
    model = tiny_model()
    stage = LearningStage.MEMORY_PRETRAINING
    thought = model.begin_thought(torch.randint(1, 30, (1, 10)))
    model.attach_recalled_memory(
        thought, torch.randn(1, 4, 16), torch.randn(1, 4, 16),
        ("a", "b", "c", "d"), stage=stage)
    model.cognitive_step(thought, include_recalled_memory=True, learning_stage=stage)
    logits = model.lm_head(thought.state).float()
    logits.logsumexp(dim=-1).mean().backward()
    assert model.recall_gate.grad is not None
    assert torch.isfinite(model.recall_gate.grad)


def test_closed_gate_makes_recalled_step_equal_to_off():
    model = tiny_model()
    tokens = torch.randint(1, 30, (1, 10))
    stage = LearningStage.MEMORY_PRETRAINING
    with torch.no_grad():
        model.recall_gate.fill_(-30.0)
        off_thought = model.begin_thought(tokens)
        model.cognitive_step(off_thought, include_recalled_memory=False)
        off = model.lm_head(off_thought.state)
        normal_thought = model.begin_thought(tokens)
        normal_thought.pre_recall_query = normal_thought.query
        model.attach_recalled_memory(
            normal_thought, torch.randn(1, 4, 16), torch.randn(1, 4, 16),
            ("a", "b", "c", "d"), stage=stage)
        model.cognitive_step(normal_thought, include_recalled_memory=True,
                             learning_stage=stage)
        normal = model.lm_head(normal_thought.state)
    assert torch.allclose(off, normal, atol=1e-4)
