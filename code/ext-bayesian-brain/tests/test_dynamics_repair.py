import copy

import pytest
import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM, multi_depth_reasoning_loss
from brain3.optim import DMLFriendlyAdamW


def model():
    torch.manual_seed(31)
    return Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=12,
                                     dilations=(1, 2), mismatch_observed_dim=2))


def test_tau_migration_preserves_birth_and_observes_new_coordinates():
    cell = model().liquid
    state = torch.zeros(2, 8)
    other = torch.ones_like(state)
    before = cell(state, other, state, state, .05)
    cell.begin_full_mismatch_migration()
    after = cell(state, other, state, state, .05)
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    cell.set_mismatch_full_weight(1.)
    expected = ((torch.tanh(cell.drive(torch.cat((state, other, state, state), -1)))
                 - state).square().mean(-1, keepdim=True) + 1e-8).sqrt()
    torch.testing.assert_close(cell(state, other, state, state, .05)[2], expected)


def test_dead_address_repair_preserves_scores_and_wakes_both_projections():
    from brain3.dynamics_repair import repair_model_dynamics
    net = model()
    with torch.no_grad():
        net.query.weight[2:4].zero_(); net.query.bias[2:4].zero_()
        net.context_memory.key.weight[2:4].zero_()
    opt = DMLFriendlyAdamW(net.parameters(), lr=1e-3, weight_decay=0.)
    x = torch.randint(1, 47, (1, 32))
    before = net.reasoning_logits(x, ticks=4, collect_depths=True)['logits'].detach()
    rng = torch.random.get_rng_state().clone()
    report = repair_model_dynamics(net, opt)
    after = net.reasoning_logits(x, ticks=4, collect_depths=True)['logits'].detach()
    assert report['address_rows'] == [2, 3]
    assert torch.equal(rng, torch.random.get_rng_state())
    assert torch.equal(before, after)
    net.set_address_repair_gate(.25)
    for parameter in (net.query.weight, net.query.bias, net.context_memory.key.weight):
        opt.activate_fresh_coordinates(parameter, True)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = net.reasoning_logits(x, ticks=4, collect_depths=True)
        loss, _ = multi_depth_reasoning_loss(out, x, record_stats=False)
        loss.backward(); opt.step()
    for param in [net.query.weight, net.context_memory.key.weight]:
        assert torch.isfinite(param.grad).all()
        assert param.grad[2:4].abs().sum() > 0
    assert opt.state[net.query.weight]['coordinate_ages'][0]['step'] == 2


@pytest.mark.parametrize('offload', [False, True])
def test_new_coordinate_adam_matches_fresh_adam_and_resumes(offload):
    p = torch.nn.Parameter(torch.ones(4, 3))
    new = torch.nn.Parameter(p[2:].detach().clone())
    opt = DMLFriendlyAdamW([p], lr=1e-3, weight_decay=.02,
                           state_offload_min_numel=1 if offload else 0,
                           offload_chunk_numel=4)
    opt.state[p] = {'step': 10000, 'exp_avg': torch.zeros_like(p),
                    'exp_avg_sq': torch.zeros_like(p)}
    opt.fresh_coordinates(p, [[2, 4], [0, 3]])
    ref = torch.optim.AdamW([new], lr=1e-3, weight_decay=.02)
    for i in range(4):
        grad = torch.full_like(p, .7 + .1*i)
        p.grad = grad; new.grad = grad[2:].clone()
        opt.step(); ref.step()
        torch.testing.assert_close(p[2:], new, rtol=1e-6, atol=1e-7)
        if i == 1:
            state = copy.deepcopy(opt.state_dict()); opt.load_state_dict(state)
    assert opt.state[p]['step'] == 10004
    assert opt.state[p]['coordinate_ages'][0]['step'] == 4


def test_repair_controller_never_moves_tau_address_and_cognitive_together():
    from brain3.dynamics_repair import next_repair_probe, repair_is_active
    net = model()
    net.liquid.begin_full_mismatch_migration()
    net.config.mismatch_legacy_dim = 2
    net.config.mismatch_observed_dim = 8
    net.config.mismatch_full_weight = 0.
    net.config.address_repair_rows = (2, 3)
    net.config.address_repair_gate = 0.
    assert next_repair_probe(net, .125) == ('mismatch', .125)
    net.set_mismatch_full_weight(1.)
    assert next_repair_probe(net, .125) == ('address', .125)
    net.set_address_repair_gate(1.)
    assert next_repair_probe(net, .125) is None
    assert repair_is_active(net, {'training_probe': None}, .125) is False

    # Reaching the final visible exposure is not the same thing as committing
    # its trained transaction.  Cognitive growth must remain locked until the
    # final training probe has passed its confirmation windows.
    pending = {
        'training_probe': {
            'component': 'address',
            'candidate': 1.0,
            'origin_cursor': 128,
        }
    }
    assert repair_is_active(net, pending, .125) is True


def test_exposure_probe_rejects_deep_regression_and_resumes_exactly():
    from brain3.dynamics_repair import advance_repair, REPAIR_CONTROL, repair_exposure
    net = model()
    net.liquid.begin_full_mismatch_migration()
    net.config.mismatch_legacy_dim = 2
    net.config.mismatch_full_weight = 0.
    value = {'identity': 'frozen', 'anchor_mean_ce': {'0': 4., '4': 3.8, '8': 4.1},
             'anchor_ce_gain': {'4': .2}}
    state = {'reference': value, 'healthy_windows': 1,
             'exposure': repair_exposure(net), 'last_good_exposure': repair_exposure(net)}
    events = []
    worse = copy.deepcopy(value); worse['anchor_mean_ce']['8'] += .1
    result, stop, changed, rollback = advance_repair(net, state, value, REPAIR_CONTROL,
        lambda: worse, lambda _: True, lambda event, **kw: events.append(kw), cursor=128)
    assert not stop and not changed and net.config.mismatch_full_weight == 0.
    assert events[-1]['accepted'] is False
    state['healthy_windows'] = 1
    result, stop, changed, rollback = advance_repair(net, state, value, REPAIR_CONTROL,
        lambda: value, lambda _: True, lambda *args, **kw: None, cursor=256)
    assert not stop and changed and not rollback
    assert net.config.mismatch_full_weight == REPAIR_CONTROL['step']/2
    assert state['training_probe']['origin_cursor'] == 256
    assert net.config.cognitive_growth_gate == 1.
    assert copy.deepcopy(state)['exposure'] == repair_exposure(net)

    # A trained structural candidate is only committed after the required
    # healthy windows. Once committed, the next probe should accelerate again
    # up to the configured ceiling; transactional rollback must not turn the
    # controller into a permanently tiny fixed-step ramp.
    state['healthy_windows'] = REPAIR_CONTROL['healthy_windows'] - 1
    result, stop, changed, rollback = advance_repair(
        net, state, value, REPAIR_CONTROL,
        lambda: value, lambda _: True, lambda *args, **kw: None, cursor=512)
    assert not stop and changed and not rollback
    assert state['training_probe'] is None
    assert state['probe_step'] == REPAIR_CONTROL['step']


def test_repair_rebase_does_not_double_backoff_after_transactional_rollback():
    from brain3.dynamics_repair import advance_repair, REPAIR_CONTROL, repair_exposure
    net = model()
    net.liquid.begin_full_mismatch_migration()
    net.config.mismatch_legacy_dim = 2
    net.config.mismatch_full_weight = 1.
    net.config.address_repair_rows = (2, 3)
    net.config.address_repair_gate = .25
    reference = {'identity': 'frozen', 'anchor_mean_ce': {'0': 4., '4': 3.8, '8': 4.1},
                 'anchor_ce_gain': {'4': .2}}
    drifted = copy.deepcopy(reference)
    drifted['anchor_mean_ce']['8'] += .1
    state = {
        'reference': reference,
        'healthy_windows': 0,
        'exposure': repair_exposure(net),
        'last_good_exposure': repair_exposure(net),
        'probe_step': 1./256,
        'rollback_backoff_applied': True,
        'training_probe': None,
    }
    events = []
    result, stop, changed, rollback = advance_repair(
        net, state, drifted, REPAIR_CONTROL,
        lambda: drifted, lambda _: True,
        lambda event, **kw: events.append((event, kw)), cursor=512)
    assert not stop and not changed and not rollback
    assert state['probe_step'] == 1./256
    assert 'rollback_backoff_applied' not in state
    assert events[-1][0] == 'dynamics_repair_hold_rebase'
    assert events[-1][1]['rollback_backoff_reused'] is True


def test_compensation_removal_converts_only_expansion_moment_units():
    from brain3.structural_growth import expand_cognitive_model
    from brain3.dynamics_repair import repair_model_dynamics
    net = expand_cognitive_model(model(), hidden_dim=16, blocks=2)
    opt = DMLFriendlyAdamW(net.parameters())
    for p in net.parameters():
        opt.state[p] = {'step': 9, 'exp_avg': torch.ones_like(p)*32,
                        'exp_avg_sq': torch.ones_like(p)*1024}
    old = opt.state[net.liquid.tau_logits]['exp_avg'].clone()
    report = repair_model_dynamics(net, opt, compensation=32.)
    assert report['rescaled_expansion_moments'] == 8
    assert torch.equal(opt.state[net.liquid.tau_logits]['exp_avg'], old)
    for p in net.cognitive_expansion.parameters():
        assert opt.state[p]['step'] == 9
        assert torch.equal(opt.state[p]['exp_avg'], torch.ones_like(p))
        assert torch.equal(opt.state[p]['exp_avg_sq'], torch.ones_like(p))


def test_formal_repair_preserves_cursor_and_persists_a_loadable_checkpoint(tmp_path, monkeypatch):
    import numpy as np
    from dataclasses import asdict
    from brain3 import pretraining
    from brain3.dynamics_repair import repair_checkpoint_and_handoff
    from brain3.checkpoint import build_ckpt
    import json
    net = model()
    with torch.no_grad():
        net.query.weight[2:4].zero_(); net.query.bias[2:4].zero_()
        net.context_memory.key.weight[2:4].zero_()
    opt = DMLFriendlyAdamW(net.parameters(), lr=1.2e-6)
    rng = np.random.default_rng(2)
    val = {'identity': 'frozen', 'ppl': {'language': 4.}, 'language_ce': 1.4,
           'anchor_mean_ce': {'0': 1.4, '4': 1.3, '8': 1.5}, 'anchor_ce_gain': {'4': .1}}
    progress = dict(plan_identity='a'*64, corpus_id='b'*64, status='user_pause',
                    cursor=17, language_blocks=9, selected_lr=1.5e-6,
                    baseline_development=val, baseline_confirmation=val)
    cp = build_ckpt(net, opt, config=net.config, global_step=100, seen_tokens=400,
                    epoch=0, shard=0, block_offset=17, data_rng=rng,
                    extra={'clean_pretraining': progress})
    plan = dict(identity='a'*64, corpus_id='b'*64, course_number=22,
                checkpoint=str(tmp_path/'brain3.pt'), selected_lr=1.5e-6,
                tokenizer=None, validation_blocks=4, seed=2,
                cognitive_gate_control={'step': .03125}, language_ratio=1)
    (tmp_path/'course_receipt.json').write_text('{}')
    monkeypatch.setattr(pretraining, 'load_runtime', lambda *_: (net, opt, rng, torch.device('cpu'), cp))
    monkeypatch.setattr(pretraining, 'corpus_assets', lambda _: (
        {'val_blocks_interleaved_across': ['chinese']}, {'dev': None, 'confirm': None}))
    monkeypatch.setattr(pretraining, 'evaluate', lambda *args, **kw: copy.deepcopy(val))
    result = repair_checkpoint_and_handoff(plan, work=tmp_path)
    saved = torch.load(plan['checkpoint'], weights_only=False)
    next_plan = json.loads((tmp_path/'plan.json').read_text())
    assert saved['global_step'] == 100 and saved['block_offset'] == 17
    assert saved['extra']['clean_pretraining']['cursor'] == 17
    assert next_plan['course_number'] == 23
    assert saved['extra']['clean_pretraining']['plan_identity'] == next_plan['identity']
    restored = Brain3BlockLM(BlockLMConfig(**saved['config']))
    restored.load_state_dict(saved['model'], strict=True)
    restored_opt = DMLFriendlyAdamW(restored.parameters())
    restored_opt.load_state_dict(saved['optimizer'])
    assert max(result['preservation'].values()) == 0.
    assert result['address_rows'] == [2, 3]
    assert all(v > 0 for v in result['address_gradient_probe'].values())
    # Simulate interruption after atomic checkpoint replacement, before the
    # multi-file metadata publication. Re-entry must not reinitialize weights.
    journal = tmp_path/'dynamics_repair_transaction.json'
    tx = json.loads(journal.read_text()); tx['status'] = 'prepared'
    journal.write_text(json.dumps(tx))
    (tmp_path/'birth_validation.json').unlink()
    (tmp_path/'course_receipt.json').unlink()
    from brain3.dynamics_repair import finish_repair_transaction
    assert finish_repair_transaction(tmp_path, plan['checkpoint']) == result
    assert json.loads(journal.read_text())['status'] == 'committed'


def test_depth_aware_lr_does_not_hide_deep_regression_behind_language_gain():
    from brain3.lr_efficiency import objective, LREfficiency
    weights = {'language': .50, '1': .15, '2': .10, '4': .10, '6': .075, '8': .075}
    before = dict(schema='brain3-clean-foundation-fullcontext-validation/v3', identity='frozen',
                  blocks=4, tokens_per_block=4096, mean_ce={k: 4. for k in weights},
                  language_domain_ce={'chinese': 4.}, competency_ce={'chinese_core': 4.})
    after = copy.deepcopy(before)
    after['mean_ce']['language'] -= .01
    after['mean_ce']['8'] += .2
    assert objective(after) < objective(before)
    assert objective(after, depth_weights=weights) > objective(before, depth_weights=weights)
    c = LREfficiency(contract_identity='a'*64, depth_weights=weights)
    assert LREfficiency.restore(c.snapshot(), contract_identity='a'*64).depth_weights == weights


def test_hidden_address_rows_do_not_age_before_their_first_exposure():
    p = torch.nn.Parameter(torch.ones(4, 3))
    opt = DMLFriendlyAdamW([p], lr=.001, weight_decay=0.)
    opt.state[p] = {'step': 10000, 'exp_avg': torch.zeros_like(p), 'exp_avg_sq': torch.zeros_like(p)}
    opt.fresh_coordinates(p, [[2, 4], [0, 3]], active=False)
    for _ in range(12):
        p.grad = torch.ones_like(p); p.grad[2:].zero_(); opt.step()
    assert opt.state[p]['coordinate_ages'][0]['step'] == 0
    assert torch.equal(p[2:], torch.ones_like(p[2:]))
    opt.activate_fresh_coordinates(p, True)
    p.grad = torch.ones_like(p); opt.step()
    torch.testing.assert_close(p[2:], torch.full_like(p[2:], .999), atol=1e-7, rtol=0)
    assert opt.state[p]['coordinate_ages'][0]['step'] == 1


def test_address_fallback_masks_learned_query_rows_before_normalization():
    net = model(); net.config.address_repair_rows = (2, 3); net.set_address_repair_gate(0.)
    x = torch.randn(2, 8)
    before = torch.nn.functional.normalize(net._address_query(x), dim=-1)
    with torch.no_grad():
        net.query.weight[2:4].fill_(100.)
        net.query.bias[2:4].fill_(30.)
    after = torch.nn.functional.normalize(net._address_query(x), dim=-1)
    assert torch.equal(before, after)


def test_architecture_fingerprint_is_platform_independent_but_content_sensitive(tmp_path):
    from brain3.architecture_guard import sha
    left, right = tmp_path/'left.py', tmp_path/'right.py'
    left.write_bytes(b'a = 1\nb = 2\n')
    right.write_bytes(b'a = 1\r\nb = 2\r\n')
    assert sha(left) == sha(right)
    right.write_bytes(b'a = 1\r\nb = 3\r\n')
    assert sha(left) != sha(right)


def test_training_guard_requires_paired_evidence_but_probe_remains_strict():
    from brain3.dynamics_repair import depth_guard
    ref = {'identity': 'fixed', 'anchor_mean_ce': {'8': 4.},
           'domain_order': ['chinese'], 'per_block_ce': {'8': [4.]*64}}
    noisy = copy.deepcopy(ref)
    noisy['anchor_mean_ce']['8'] = 4.04
    noisy['per_block_ce']['8'] = [3.64, 4.44]*32
    assert not depth_guard(ref, noisy, .025)
    assert depth_guard(ref, noisy, .025, require_paired_support=True)
    supported = copy.deepcopy(noisy)
    supported['per_block_ce']['8'] = [4.04]*64
    assert not depth_guard(ref, supported, .025, require_paired_support=True)


def test_cognitive_probe_separates_adaptation_room_from_commit_health():
    from brain3.dynamics_repair import cognitive_probe_evidence
    origin = {
        'identity': 'fixed',
        'anchor_mean_ce': {'0': 4.0, '4': 3.8, '8': 4.1},
    }
    mild = copy.deepcopy(origin)
    mild['anchor_mean_ce']['4'] += .03
    mild['anchor_mean_ce']['8'] += .07
    evidence = cognitive_probe_evidence(
        origin, mild, origin, commit_limit=.025, catastrophe_limit=.10)
    assert evidence['catastrophe_safe'] is True
    assert evidence['commit_healthy'] is False
    assert evidence['max_depth_regression_ce'] == pytest.approx(.07)

    catastrophic = copy.deepcopy(origin)
    catastrophic['anchor_mean_ce']['8'] += .15
    evidence = cognitive_probe_evidence(
        origin, catastrophic, origin, commit_limit=.025, catastrophe_limit=.10)
    assert evidence['catastrophe_safe'] is False
    assert evidence['commit_healthy'] is False


def test_cognitive_training_probe_keeps_fast_recovery_and_commits():
    from brain3.dynamics_repair import (
        start_cognitive_training_probe, advance_cognitive_training_probe,
        cognitive_training_gate)
    state = {'healthy_windows': 0, 'training_probe': None}
    start_cognitive_training_probe(
        state, current_gate=1/32, candidate_gate=5/128, cursor=100,
        origin_canary={'identity': 'fixed'}, probe_step=1/128,
        ramp_updates=512, cost_budget_updates=1280)
    assert cognitive_training_gate(state['training_probe'], 100) == pytest.approx(1/32)
    assert cognitive_training_gate(state['training_probe'], 356) == pytest.approx((1/32 + 5/128)/2)
    assert cognitive_training_gate(state['training_probe'], 612) == pytest.approx(5/128)

    first = {'catastrophe_safe': True, 'commit_healthy': False,
             'max_depth_regression_ce': .06, 'commit_limit': .025}
    assert advance_cognitive_training_probe(
        state, first, catastrophe_ok=True, commit_ok=False,
        required_windows=2, window_updates=256, max_total_updates=1280) == 'hold'

    second = {'catastrophe_safe': True, 'commit_healthy': False,
              'max_depth_regression_ce': .04, 'commit_limit': .025}
    assert advance_cognitive_training_probe(
        state, second, catastrophe_ok=True, commit_ok=False,
        required_windows=2, window_updates=256, max_total_updates=1280) == 'hold'
    assert state['training_probe']['projected_total_updates'] < 1280

    third = {'catastrophe_safe': True, 'commit_healthy': True,
             'max_depth_regression_ce': .02, 'commit_limit': .025}
    assert advance_cognitive_training_probe(
        state, third, catastrophe_ok=True, commit_ok=True,
        required_windows=2, window_updates=256, max_total_updates=1280) == 'commit'
    assert state['training_probe']['projected_total_updates'] == 768


def test_cognitive_training_probe_rejects_recovery_slower_than_smaller_steps():
    from brain3.dynamics_repair import (
        start_cognitive_training_probe, advance_cognitive_training_probe)
    state = {'healthy_windows': 0, 'training_probe': None}
    start_cognitive_training_probe(
        state, current_gate=1/32, candidate_gate=5/128, cursor=100,
        origin_canary={'identity': 'fixed'}, probe_step=1/128,
        ramp_updates=512, cost_budget_updates=1280)
    first = {'catastrophe_safe': True, 'commit_healthy': False,
             'max_depth_regression_ce': .075, 'commit_limit': .025}
    assert advance_cognitive_training_probe(
        state, first, catastrophe_ok=True, commit_ok=False,
        required_windows=2, window_updates=256, max_total_updates=1280) == 'hold'
    second = {'catastrophe_safe': True, 'commit_healthy': False,
              'max_depth_regression_ce': .08, 'commit_limit': .025}
    assert advance_cognitive_training_probe(
        state, second, catastrophe_ok=True, commit_ok=False,
        required_windows=2, window_updates=256, max_total_updates=1280) == 'hold'
    third = {'catastrophe_safe': True, 'commit_healthy': False,
             'max_depth_regression_ce': .075, 'commit_limit': .025}
    assert advance_cognitive_training_probe(
        state, third, catastrophe_ok=True, commit_ok=False,
        required_windows=2, window_updates=256, max_total_updates=1280) == 'rollback'
    assert state['training_probe']['projected_total_updates'] > 1280


def test_cognitive_training_probe_rejects_catastrophe_immediately():
    from brain3.dynamics_repair import (
        start_cognitive_training_probe, advance_cognitive_training_probe)
    state = {'healthy_windows': 0, 'training_probe': None}
    start_cognitive_training_probe(
        state, current_gate=1/32, candidate_gate=5/128, cursor=100,
        origin_canary={'identity': 'fixed'}, probe_step=1/128,
        ramp_updates=512, cost_budget_updates=1280)
    catastrophic = {'catastrophe_safe': False, 'commit_healthy': False,
                    'max_depth_regression_ce': .2, 'commit_limit': .025}
    assert advance_cognitive_training_probe(
        state, catastrophic, catastrophe_ok=False, commit_ok=False,
        required_windows=2, window_updates=256, max_total_updates=1280) == 'rollback'


def test_cognitive_ramp_cost_scales_with_span_and_strong_target_commits_fast():
    from brain3.dynamics_repair import (
        cognitive_ramp_updates, cognitive_cost_budget_updates,
        cognitive_commit_can_chain,
        start_cognitive_training_probe, advance_cognitive_training_probe)

    assert cognitive_ramp_updates(1/32, 256) == 256
    assert cognitive_ramp_updates(1/64, 256) == 256
    assert cognitive_ramp_updates(1/128, 256) == 256
    assert cognitive_cost_budget_updates(256, 256) == 768

    state = {'healthy_windows': 0, 'training_probe': None}
    start_cognitive_training_probe(
        state, current_gate=1/32, candidate_gate=5/128, cursor=100,
        origin_canary={'identity': 'fixed'}, probe_step=1/128,
        ramp_updates=256, cost_budget_updates=768)
    strong = {'catastrophe_safe': True, 'commit_healthy': True,
              'max_depth_regression_ce': .01, 'commit_limit': .025}
    assert advance_cognitive_training_probe(
        state, strong, catastrophe_ok=True, commit_ok=True,
        required_windows=2, window_updates=256, max_total_updates=768) == 'commit'
    assert cognitive_commit_can_chain(strong, spent_updates=256, ramp_updates=256)
    weak = dict(strong, max_depth_regression_ce=.02)
    assert not cognitive_commit_can_chain(weak, spent_updates=256, ramp_updates=256)
    assert not cognitive_commit_can_chain(strong, spent_updates=512, ramp_updates=256)


def test_cognitive_retry_step_uses_measured_damage_instead_of_blind_halving():
    from brain3.dynamics_repair import cognitive_retry_step

    probe = {
        'probe_step': 1/64,
        'last_deficit_ce': .136,
        'projected_total_updates': None,
        'cost_budget_updates': 1024,
    }
    retry = cognitive_retry_step(probe, catastrophe_limit=.10)
    assert 1/128 < retry < 1/64

    very_bad = dict(probe, last_deficit_ce=.40)
    assert cognitive_retry_step(very_bad, catastrophe_limit=.10) == pytest.approx(1/256)


def test_cognitive_probe_durable_origin_restores_exact_weights_optimizer_rng_and_cursor(tmp_path):
    import numpy as np
    from brain3.checkpoint import build_ckpt, save_ckpt
    from brain3.pretraining import restore_cognitive_probe_origin

    net = model()
    opt = DMLFriendlyAdamW(net.parameters(), lr=1e-3, weight_decay=0.)
    x = torch.randint(1, 47, (1, 24))
    out = net.reasoning_logits(x, ticks=2, collect_depths=True)
    loss, _ = multi_depth_reasoning_loss(out, x, record_stats=False)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    rng = np.random.default_rng(7)
    candidate = 5/128
    net.set_cognitive_growth_gate(1/32)
    expected = {name: value.detach().clone() for name, value in net.state_dict().items()}
    progress = {
        'corpus_id': 'b'*64,
        'cursor': 17,
        'cognitive_gate_control_state': {
            'approved_gate': 1/32,
            'previous_gate': 0.,
            'healthy_windows': 0,
            'probe_step': 1/128,
            'approved_history': [0., 1/32],
            'training_probe': {
                'origin_gate': 1/32,
                'candidate_gate': candidate,
                'origin_cursor': 17,
                'origin_canary': {'identity': 'fixed'},
                'probe_step': 1/128,
                'ramp_updates': 512,
                'windows': 0,
                'peak_deficit_ce': 0.,
                'peak_deficit_updates': 0,
                'last_deficit_ce': 0.,
                'projected_total_updates': None,
            },
        },
    }
    state = build_ckpt(
        net, opt, config=net.config, global_step=91, seen_tokens=4096,
        epoch=0, shard=0, block_offset=17, data_rng=rng,
        extra={'clean_pretraining': progress})
    path = tmp_path/'brain3.pt'
    save_ckpt(state, str(path))

    with torch.no_grad():
        next(net.parameters()).add_(10.)
    net.set_cognitive_growth_gate(.5)
    rng.random(10)
    restored = restore_cognitive_probe_origin(
        net, opt, rng, path, expected_cursor=17, corpus_id='b'*64)
    assert restored['global_step'] == 91
    assert restored['progress']['cursor'] == 17
    assert net.config.cognitive_growth_gate == pytest.approx(1/32)
    for name, value in net.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
