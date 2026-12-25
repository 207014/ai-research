"""Full growth loop: Core forms hypotheses, learns, proposes self-rewrites."""

from mind_seed.core import SeedCore
from mind_seed.schema import canonical_bytes


def test_full_growth_loop_simple_pattern():
    """Candidate construction test: Core proposes and applies a rewrite.

    Scenario:
    - Simple alternating pattern: 0, 1, 0, 1, ...
    - Core starts with tiny buffer (16) and high exploration
    - Core's fixed capacity family proposes buffer expansion
    - Rewrite_candidate constructs the modified Core
    - Rewritten Core continues operating

    This verifies candidate construction and continued learning. The test selects
    a declared grammar rank; it does not establish autonomous discovery, live
    trial acceptance, or improved ability.
    """
    # Use None contract to enable all rewrite types
    contract = None

    # Create Core with small initial capacity
    from mind_seed.core import CoreConfig
    config = CoreConfig(
        seed=12345,
        initial_nodes=4,
        initial_edges=4,
        learning_rate=0.05,
        exploration=0.3,
    )
    core = SeedCore(config=config)

    # Ensure experience model starts small
    core.ensure_experience()
    model = core.memory["experience_model"]
    model["buffer_size"] = 16  # Very small
    model["max_programs"] = 8

    # Define simple alternating pattern
    pattern = [0.0, 1.0] * 20  # 40 observations

    # Phase 1: Initial learning (expect high error)
    initial_errors = []
    for i in range(10):
        obs_val = pattern[i % len(pattern)]
        predictions, _ = core.tick({"obs.signal": obs_val})

        # Provide feedback for next observation
        next_val = pattern[(i + 1) % len(pattern)]
        core.learn({"obs.signal": next_val})

        # Record prediction error
        if "obs.signal" in predictions:
            pred = predictions["obs.signal"]
            error = abs(pred - next_val)
            initial_errors.append(error)

    avg_initial_error = sum(initial_errors) / len(initial_errors) if initial_errors else 1.0

    # Phase 2: Directly invert the fixed capacity family's legal target list.
    fields = ("max_views", "max_programs", "max_keys", "max_stream", "buffer_size", "refresh")
    values = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    choices = [(field, value) for field in fields for value in values if value != model[field]]
    rank = choices.index(("buffer_size", 32))
    core.search_cursor = 4 * (23 * rank + 19)
    proposal = core.next_rewrite(contract)
    assert proposal.source == "fixed_grammar"
    assert proposal.operations == [{"op": "experience", "field": "buffer_size", "value": 32}]
    assert core.memory["experience_model"]["buffer_size"] == 16
    pre_rewrite_digest = core.state_digest()

    # Phase 3: Construct the rewritten candidate
    rewritten = core.rewrite_candidate(proposal)
    assert rewritten is not None, "Rewrite should succeed"
    assert rewritten.memory["experience_model"]["buffer_size"] == 32
    assert rewritten.step_index == core.step_index == 10
    assert rewritten.all_events() == core.all_events()
    assert canonical_bytes(SeedCore.from_state_dict(rewritten.state_dict()).state_dict()) == canonical_bytes(rewritten.state_dict())

    # Verify rewritten Core is different
    post_rewrite_digest = rewritten.state_digest()
    assert post_rewrite_digest != pre_rewrite_digest, "Rewrite should change Core state"

    # Phase 4: Continue learning with rewritten Core
    post_errors = []
    for i in range(10, 20):
        obs_val = pattern[i % len(pattern)]
        predictions, _ = rewritten.tick({"obs.signal": obs_val})

        next_val = pattern[(i + 1) % len(pattern)]
        rewritten.learn({"obs.signal": next_val})

        if "obs.signal" in predictions:
            pred = predictions["obs.signal"]
            error = abs(pred - next_val)
            post_errors.append(error)

    # Final check: Core can continue operating after rewrite
    assert len(post_errors) > 0, "Rewritten Core should produce predictions"
    assert rewritten.step_index == 20 and core.step_index == 10
    assert core.state_digest() == pre_rewrite_digest
    avg_post = sum(post_errors) / len(post_errors) if post_errors else 1.0
    print(f"Initial avg error: {avg_initial_error:.3f}, Post-rewrite avg error: {avg_post:.3f}")

    # The rewrite ran and Core continues operating; we do NOT assert "error
    # decreased" because that needs long-term statistics to prove. This test
    # verified candidate construction and continued learning in that candidate.


def test_growth_loop_short_history_keeps_node_opportunity_without_installing():
    """A short diagnostic history neither blocks growth nor installs its candidate."""
    core = SeedCore()
    core.ensure_experience()

    model = core.memory["experience_model"]
    model["recent_bits"] = [0.5, 0.6]
    nodes = core.node_count
    core.search_cursor = 4 * 9
    proposal = core.next_rewrite(None)
    assert proposal.source == "fixed_grammar"
    assert proposal.operations == [{"op": "add_node"}]
    assert core.node_count == nodes
    assert model["recent_bits"] == [0.5, 0.6]
    assert core.search_cursor == 4 * 9 + 1
