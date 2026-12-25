"""A0 (BUILD_0 L-class): the two true capability ceilings plus the growth
mutation amplitude must be rewritable birth genes, not module constants.

These gates pin "input -> expected value": default birth values stay on the
current trajectory, the learning rewrite whitelist admits the three L fields,
an unknown field is still refused, and credit_clip actually bounds the remote
credit (a zero clip leaves the remote-driven node bias untouched).
"""

import pytest

from mind_seed.core import CoreConfig, SeedCore


def _core():
    return SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0.0))


def _learn_rewrite(core, field, value):
    return core.rewrite_candidate(core.propose_rewrite(
        [{"op": "learning", "field": field, "value": value}], source="fixed_grammar"))


def test_l_class_birth_defaults_are_unchanged():
    config = CoreConfig()
    assert config.weight_limit == 3.0
    assert config.credit_clip == 1.0
    assert config.growth_amplitude_ratio == 0.01


@pytest.mark.parametrize("field,value", [
    ("weight_limit", 4.0),
    ("credit_clip", 0.5),
    ("growth_amplitude_ratio", 0.02),
])
def test_learning_rewrite_admits_l_class_genes(field, value):
    core = _core()
    candidate = _learn_rewrite(core, field, value)
    assert getattr(candidate.config, field) == value
    # The other birth genes are untouched by a single-field rewrite.
    assert candidate.config.learning_rate == core.config.learning_rate


def test_learning_rewrite_still_refuses_unknown_field():
    core = _core()
    with pytest.raises(ValueError, match="permission"):
        _learn_rewrite(core, "not_a_gene", 1.0)


def test_credit_clip_bounds_remote_credit():
    def bias_after(clip):
        core = _learn_rewrite(_core(), "credit_clip", clip)
        core.tick({"obs.signal": 1.0}, forced_actions={"act.motor": 1.0})
        before = core.nodes[0].bias
        core.learn({"obs.signal": -1.0}, update=True)
        return before, core.nodes[0].bias

    zero_before, zero_after = bias_after(0.0)
    one_before, one_after = bias_after(1.0)
    # Zero remote credit cannot move the remote-driven node bias.
    assert zero_after == zero_before
    # The default clip does move it on the same real error.
    assert one_after != one_before