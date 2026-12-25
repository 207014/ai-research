"""Canonical, function-preserving repayment of historical widening debt.

Tau exposure, repaired addressing and cognitive capacity advance one at a time.
Only frozen-development observations select exposure; targets never enter F.
"""
from __future__ import annotations

import copy
import math

import torch


REPAIR_CONTROL = {"step": .0625, "healthy_windows": 2, "depth_ce_guard": .025,
                  "probe_depth_ce_guard": .01}


def finish_repair_transaction(work, checkpoint, *, journal_name='dynamics_repair_transaction.json',
                              event_key='dynamics_repair', action='repair'):
    """Recover metadata publication after the checkpoint's atomic replacement."""
    from .pretraining import read, write, sha
    journal = work/journal_name
    if not journal.exists():
        return None
    transaction = read(journal)
    if transaction['status'] == 'committed':
        return None
    cp = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    progress = (cp.get('extra') or {}).get('clean_pretraining') or {}
    if progress.get('plan_identity') != transaction['plan']['identity']:
        return None  # Atomic replacement did not happen; old state is intact.
    event = (cp['extra'].get(event_key) or [])[-1]
    if (event['identity'] != transaction['event_identity']
            or cp['global_step'] != transaction['result']['global_step']):
        raise ValueError("repair journal/checkpoint identity mismatch")
    write(work/'course_receipt.json', transaction['receipt'])
    plan = transaction['plan']
    plan['course_receipt'] = sha(work/'course_receipt.json')
    write(work/'birth_validation.json', transaction['birth'])
    write(work/'plan.json', plan)
    write(work/'readiness.json', dict(action=action, status='ready', result=transaction['result']))
    transaction['status'] = 'committed'
    write(journal, transaction)
    return transaction['result']


@torch.no_grad()
def repair_model_dynamics(model, optimizer, *, seed=20261017, compensation=1.):
    if model.config.mismatch_legacy_dim is not None or model.config.address_repair_rows:
        raise ValueError("historical dynamics repair already exists")
    query, key = model.query, model.context_memory.key
    dead = (query.weight.count_nonzero(dim=1) == 0) & (key.weight.count_nonzero(dim=1) == 0)
    if query.bias is not None:
        dead &= query.bias == 0
    rows = dead.nonzero().flatten().cpu().tolist()
    observed = model.liquid.mismatch_observed_dim
    model.liquid.begin_full_mismatch_migration()
    model.config.mismatch_legacy_dim = observed
    model.config.mismatch_observed_dim = model.config.dim
    model.set_mismatch_full_weight(0. if observed < model.config.dim else 1.)
    model.config.address_repair_rows = tuple(rows)
    model.set_address_repair_gate(0. if rows else 1.)
    generator = torch.Generator(device=key.weight.device).manual_seed(int(seed))
    # K is seeded asymmetrically; Q remains exact zero. K's gate sits BEFORE
    # normalization, so the migration changes neither old norms nor old scores.
    if rows:
        values = torch.empty((len(rows), model.config.dim), device=key.weight.device,
                             dtype=key.weight.dtype)
        torch.nn.init.xavier_uniform_(values, generator=generator)
        key.weight[rows] = values * .01
        runs = []
        for row in rows:
            if runs and runs[-1][1] == row:
                runs[-1][1] += 1
            else:
                runs.append([row, row+1])
        for lo, hi in runs:
            optimizer.fresh_coordinates(query.weight, [[lo, hi], [0, model.config.dim]], active=False)
            optimizer.fresh_coordinates(key.weight, [[lo, hi], [0, model.config.dim]], active=False)
            if query.bias is not None:
                optimizer.fresh_coordinates(query.bias, [[lo, hi]], active=False)
    if not math.isfinite(compensation) or compensation < 1.:
        raise ValueError("invalid inherited gradient units")
    rescaled = 0
    # Convert only the formerly compensated modules' moment units. Do not
    # erase their learned weights or the mature F's Adam history.
    for param in model.cognitive_expansion.parameters():
        state = optimizer.state.get(param)
        if state and compensation != 1.:
            state['exp_avg'].div_(compensation)
            state['exp_avg_sq'].div_(compensation**2)
            rescaled += 1
    return {"legacy_mismatch_dim": observed, "target_mismatch_dim": model.config.dim,
            "address_rows": rows, "seed": seed, "rescaled_expansion_moments": rescaled,
            "removed_gradient_multiplier": compensation,
            "moment_conversion": "current gradient-unit conversion; historical clipping is not undone"}


def next_repair_probe(model, step):
    if model.config.mismatch_full_weight < 1.:
        return 'mismatch', min(1., model.config.mismatch_full_weight+step)
    if model.config.address_repair_rows and model.config.address_repair_gate < 1.:
        return 'address', min(1., model.config.address_repair_gate+step)
    return None


def repair_is_active(model, state, step):
    """True until both structural exposure and its trained transaction are done.

    The final exposure probe can already set the visible gate to 1.0 while a
    ``training_probe`` still needs its confirmation windows.  Looking only at
    ``next_repair_probe`` would therefore release the cognitive gate one
    validation too early and violate the durable probe transaction.
    """
    return bool((state or {}).get('training_probe')) or next_repair_probe(model, step) is not None


def set_repair_exposure(model, component, value):
    if component == 'mismatch':
        model.set_mismatch_full_weight(value)
    elif component == 'address':
        model.set_address_repair_gate(value)
    else:
        raise ValueError("unknown dynamics repair component")


def repair_exposure(model):
    return {'mismatch': float(model.config.mismatch_full_weight),
            'address': float(model.config.address_repair_gate)}


def depth_guard(reference, candidate, limit, *, require_paired_support=False):
    if reference['identity'] != candidate['identity']:
        raise ValueError("dynamics repair validation identity changed")
    before, after = reference['anchor_mean_ce'], candidate['anchor_mean_ce']
    if set(before) != set(after) or not before:
        raise ValueError("dynamics repair needs matched causal anchor depths")
    for key in before:
        if not math.isfinite(after[key]):
            return False
        if after[key]-before[key] <= limit:
            continue
        old = (reference.get('per_block_ce') or {}).get(key)
        new = (candidate.get('per_block_ce') or {}).get(key)
        if not require_paired_support or old is None or new is None:
            return False
        # Training windows change weights, so a few difficult heldout anchors
        # can move the point mean. Match the LR controller's stratified paired
        # evidence rather than treating one noisy mean as structural damage.
        import numpy as np
        domains = reference.get('domain_order') or []
        if (domains != candidate.get('domain_order') or not domains
                or len(old) != len(new) or len(old) % len(domains)):
            raise ValueError("invalid paired dynamics guard blocks")
        delta = np.asarray(new, dtype=np.float64)-np.asarray(old, dtype=np.float64)
        if not np.isfinite(delta).all():
            return False
        strata = delta.reshape(-1, len(domains)).T
        draws = np.random.default_rng(20261017).integers(
            0, strata.shape[1], size=(512, len(domains), strata.shape[1]))
        bootstrap = strata[np.arange(len(domains))[None, :, None], draws].mean((1, 2))
        if float(np.quantile(bootstrap, .025)) > limit:
            return False
    return True


def cognitive_probe_evidence(origin, candidate, reference, *, commit_limit, catastrophe_limit):
    """Classify a cognitive exposure candidate without pretending it is already adapted.

    ``commit_limit`` is the normal trained-state guard.  ``catastrophe_limit`` is
    deliberately wider and is used only to decide whether a candidate is safe
    enough to receive a short transactional adaptation window.  Passing the
    latter never commits a gate by itself.
    """
    commit_limit = float(commit_limit)
    catastrophe_limit = float(catastrophe_limit)
    if (not math.isfinite(commit_limit) or not math.isfinite(catastrophe_limit)
            or not 0. < commit_limit <= catastrophe_limit):
        raise ValueError('invalid cognitive probe evidence limits')
    regressions = {
        key: float(candidate['anchor_mean_ce'][key]) - float(origin['anchor_mean_ce'][key])
        for key in origin['anchor_mean_ce']
    }
    if set(regressions) != set(candidate['anchor_mean_ce']) or not regressions:
        raise ValueError('cognitive probe needs matched causal anchor depths')
    max_regression = max(0., max(regressions.values()))
    catastrophe_safe = (
        max_regression <= catastrophe_limit
        and
        depth_guard(origin, candidate, catastrophe_limit, require_paired_support=True)
        and depth_guard(reference, candidate, catastrophe_limit, require_paired_support=True)
    )
    commit_healthy = (
        depth_guard(origin, candidate, commit_limit, require_paired_support=True)
        and depth_guard(reference, candidate, commit_limit, require_paired_support=True)
    )
    return {
        'catastrophe_safe': bool(catastrophe_safe),
        'commit_healthy': bool(commit_healthy),
        'commit_limit': commit_limit,
        'catastrophe_limit': catastrophe_limit,
        'max_depth_regression_ce': max_regression,
        'depth_regression_ce': regressions,
    }


def cognitive_training_gate(probe, cursor):
    """Linearly expose one provisional cognitive target while F is training."""
    origin_cursor = int(probe['origin_cursor'])
    ramp_updates = int(probe['ramp_updates'])
    if ramp_updates < 1:
        raise ValueError('invalid cognitive ramp length')
    progress = min(1., max(0., (int(cursor) - origin_cursor) / ramp_updates))
    return float(probe['origin_gate']) + (
        float(probe['candidate_gate']) - float(probe['origin_gate'])
    ) * progress


def cognitive_ramp_updates(probe_step, window_updates):
    """Reach every sanctioned Cognitive candidate within one evidence window.

    The configured structural step is already capped at 1/32.  A second ramp
    window only delays the same frozen-dev decision while rented GPU time keeps
    accumulating.  Safety comes from the transaction rollback at the next
    256-update evidence boundary, not from stretching the interpolation itself.
    """
    probe_step = float(probe_step)
    if not math.isfinite(probe_step) or probe_step <= 0.:
        raise ValueError('invalid cognitive ramp step')
    if type(window_updates) is not int or window_updates < 1:
        raise ValueError('invalid cognitive ramp validation window')
    return int(window_updates)


def cognitive_cost_budget_updates(ramp_updates, window_updates):
    """Bound adaptation by GPU opportunity cost, not unlimited patience."""
    if type(ramp_updates) is not int or ramp_updates < 1:
        raise ValueError('invalid cognitive ramp length')
    if type(window_updates) is not int or window_updates < 1:
        raise ValueError('invalid cognitive validation window')
    return max(3 * window_updates, ramp_updates + 2 * window_updates)


def cognitive_commit_can_chain(evidence, *, spent_updates, ramp_updates):
    """Only clearly healthy, on-budget commits may start the next ramp at once."""
    return bool(
        evidence.get('commit_healthy', False)
        and float(evidence['max_depth_regression_ce']) <= float(evidence['commit_limit']) * .5
        and int(spent_updates) <= int(ramp_updates)
    )


def cognitive_retry_step(probe, *, catastrophe_limit, min_step=1./256):
    """Pick retry span from measured damage/cost instead of blind halving."""
    step = float(probe['probe_step'])
    deficit = float(probe.get('last_deficit_ce', 0.))
    projected = probe.get('projected_total_updates')
    budget = int(probe['cost_budget_updates'])
    catastrophe_limit = float(catastrophe_limit)
    min_step = float(min_step)
    if not 0. < min_step <= step or catastrophe_limit <= 0.:
        raise ValueError('invalid cognitive retry bounds')
    if deficit > catastrophe_limit:
        factor = max(min_step / step, min(.85, .90 * catastrophe_limit / deficit))
    elif projected is not None and int(projected) > budget:
        factor = max(.55, min(.85, math.sqrt(budget / float(projected))))
    else:
        factor = .75
    return max(min_step, step * factor)


def start_cognitive_training_probe(state, *, current_gate, candidate_gate, cursor,
                                   origin_canary, probe_step, ramp_updates,
                                   cost_budget_updates):
    """Open one provisional ramp-trained cognitive-gate transaction."""
    if state.get('training_probe') is not None:
        raise ValueError('cognitive training probe already active')
    current_gate = float(current_gate)
    candidate_gate = float(candidate_gate)
    probe_step = float(probe_step)
    if not (0. <= current_gate < candidate_gate <= 1.):
        raise ValueError('invalid cognitive training probe gates')
    if not math.isfinite(probe_step) or probe_step <= 0.:
        raise ValueError('invalid cognitive training probe step')
    if type(ramp_updates) is not int or ramp_updates < 1:
        raise ValueError('invalid cognitive training probe ramp length')
    if type(cost_budget_updates) is not int or cost_budget_updates < ramp_updates:
        raise ValueError('invalid cognitive training probe cost budget')
    state['healthy_windows'] = 0
    state['training_probe'] = {
        'origin_gate': current_gate,
        'candidate_gate': candidate_gate,
        'origin_cursor': int(cursor),
        'origin_canary': copy.deepcopy(origin_canary),
        'probe_step': probe_step,
        'ramp_updates': ramp_updates,
        'cost_budget_updates': cost_budget_updates,
        'windows': 0,
        'peak_deficit_ce': 0.,
        'peak_deficit_updates': 0,
        'last_deficit_ce': 0.,
        'projected_total_updates': None,
    }
    return state['training_probe']


def advance_cognitive_training_probe(state, evidence, *, catastrophe_ok, commit_ok, required_windows,
                                     window_updates, max_total_updates):
    """Return hold/commit/rollback for a provisional trained cognitive gate.

    During the ramp, catastrophic held-out evidence rolls back immediately.
    Once the target exposure is reached, post-peak recovery speed projects the
    remaining cost. A route that costs more than the bounded smaller-step
    opportunity cost is rolled back to the complete durable origin.
    """
    probe = state.get('training_probe')
    if probe is None:
        raise ValueError('no cognitive training probe is active')
    if type(required_windows) is not int or required_windows < 1:
        raise ValueError('invalid cognitive training probe window count')
    if type(window_updates) is not int or window_updates < 1:
        raise ValueError('invalid cognitive training probe window size')
    if type(max_total_updates) is not int or max_total_updates < required_windows * window_updates:
        raise ValueError('invalid cognitive training probe cost budget')
    probe['windows'] = int(probe.get('windows', 0)) + 1
    current_deficit = float(evidence['max_depth_regression_ce'])
    probe['last_deficit_ce'] = current_deficit
    spent_updates = probe['windows'] * window_updates
    if current_deficit >= float(probe.get('peak_deficit_ce', 0.)):
        probe['peak_deficit_ce'] = current_deficit
        probe['peak_deficit_updates'] = spent_updates
    if not catastrophe_ok or not evidence.get('catastrophe_safe', False):
        return 'rollback'
    if spent_updates < int(probe['ramp_updates']):
        return 'hold'
    strong_commit = (
        commit_ok
        and evidence.get('commit_healthy', False)
        and current_deficit <= float(evidence['commit_limit']) * .5
    )
    if commit_ok and evidence.get('commit_healthy', False) and (
        probe['windows'] >= required_windows or strong_commit
    ):
        probe['projected_total_updates'] = spent_updates
        return 'commit'
    if probe['windows'] < required_windows:
        return 'hold'

    if spent_updates >= max_total_updates:
        return 'rollback'
    peak_deficit = float(probe.get('peak_deficit_ce', current_deficit))
    peak_updates = int(probe.get('peak_deficit_updates', spent_updates))
    recovery_updates = spent_updates - peak_updates
    if recovery_updates <= 0:
        return 'hold'
    recovered = peak_deficit - current_deficit
    if recovered <= 0.:
        probe['projected_total_updates'] = None
        return 'rollback'
    recovery_per_update = recovered / recovery_updates
    remaining_deficit = max(0., current_deficit - float(evidence['commit_limit']))
    projected_total = spent_updates + math.ceil(remaining_deficit / recovery_per_update)
    probe['projected_total_updates'] = int(projected_total)
    if projected_total > max_total_updates:
        return 'rollback'
    return 'hold'


def repair_checkpoint_and_handoff(plan, *, work):
    """Paused unique checkpoint -> exact birth -> identity-bound same-position course."""
    import gc
    import time
    from .checkpoint import build_ckpt, save_ckpt
    from .pretraining import load_runtime, read, write, sha, plan_identity
    from .pretraining_policy import handoff_base_learning_rate
    from .structural_recovery import _identity, _plan_identity, MUTABLE_PLAN_FIELDS

    recovered = finish_repair_transaction(work, plan['checkpoint'])
    if recovered is not None:
        return recovered

    model, optimizer, rng, device, cp = load_runtime(plan['checkpoint'], plan)
    extra = copy.deepcopy(cp.get('extra') or {})
    progress = extra['clean_pretraining']
    if progress['plan_identity'] != plan_identity(plan) or progress['status'] not in {
        'user_pause', 'bounded_pause', 'structural_gate_guard_pause', 'resource_pause'}:
        raise ValueError("dynamics repair requires the current safely paused course")
    generator = torch.Generator(device=device).manual_seed(20261017)
    x = torch.randint(1, model.config.vocab_size, (1, 64), device=device, generator=generator)
    anchors = [7, 23, 47]
    def capture():
        with torch.no_grad():
            output = model.reasoning_logits(x, ticks=8, anchors=anchors, collect_depths=True)
            return {k: v.detach().cpu().clone() for k, v in enumerate(output['depth_logits'])}
    model.eval()
    before = capture()
    control = plan.get('cognitive_gate_control') or {}
    compensation = (min(1./model.config.cognitive_growth_gate, 1./control['step'])
                    if control.get('gradient_compensation') == 'inverse_gate'
                    and model.config.cognitive_growth_gate > 0 else 1.)
    report = repair_model_dynamics(model, optimizer, compensation=compensation)
    after = capture()
    preservation = {str(k): float((before[k]-after[k]).abs().max()) for k in before}
    if max(preservation.values()) != 0.:
        raise RuntimeError("dynamics repair changed the inherited birth function")
    # One real backward, no optimizer update, at a temporary small K exposure.
    # This checks the formerly dead mathematical path, not only initialization.
    if report['address_rows']:
        model.set_address_repair_gate(1./32)
        optimizer.zero_grad(set_to_none=True)
        try:
            output = model.reasoning_logits(x, ticks=8, anchors=anchors, collect_depths=False)
            loss = torch.nn.functional.cross_entropy(
                output['logits'].reshape(-1, model.config.vocab_size).float(),
                x[:, [a+1 for a in anchors]].reshape(-1))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("repaired addressing produced a nonfinite probe loss")
            loss.backward()
            report['address_gradient_probe'] = {
                name: float(param.grad[report['address_rows']].abs().sum().detach().cpu())
                for name, param in [('query', model.query.weight), ('key', model.context_memory.key.weight)]}
            if not all(math.isfinite(v) and v > 0 for v in report['address_gradient_probe'].values()):
                raise RuntimeError("repaired addressing still lacks a live Q/K gradient path")
        finally:
            model.set_address_repair_gate(0.)
            optimizer.zero_grad(set_to_none=True)
        del output, loss
    event = dict(schema='brain3-dynamics-repair', unix=time.time(),
                 predecessor_plan_identity=plan['identity'], global_step=cp['global_step'],
                 cursor=progress['cursor'], preservation=preservation, **report)
    event['identity'] = _identity(event)
    extra.setdefault('dynamics_repair', []).append(event)
    history = extra.setdefault('foundation_courses', [])
    history.append({'course_number': plan['course_number'], 'plan_identity': plan['identity'],
                    'corpus_id': plan['corpus_id'], 'global_step': cp['global_step'],
                    'cursor': progress['cursor'], 'status': 'dynamics_repair_handoff'})
    successor = {k: copy.deepcopy(v) for k,v in plan.items() if k not in MUTABLE_PLAN_FIELDS}
    base_lr = handoff_base_learning_rate(progress, optimizer.param_groups[0]['lr'])
    successor.update(course_number=plan['course_number']+1,
                     predecessor_plan_identity=plan['identity'], predecessor_corpus_id=plan['corpus_id'],
                     course_start_lr=base_lr, language_ratio=1,
                     dynamics_repair_control=dict(REPAIR_CONTROL),
                     dynamics_repair_event_identity=event['identity'])
    successor['lr_depth_weights'] = {'language': .50, '1': .15, '2': .10,
                                     '4': .10, '6': .075, '8': .075}
    successor['cognitive_gate_control'].pop('gradient_compensation', None)
    successor['identity'] = _plan_identity(successor)
    receipt = read(work/'course_receipt.json')
    receipt.update(course_number=successor['course_number'], plan_identity=successor['identity'],
                   predecessor_plan_identity=plan['identity'], predecessor_corpus_id=plan['corpus_id'],
                   inherited_global_step=cp['global_step'], inherited_seen_tokens=cp['seen_tokens'],
                   inherited_effective_lr=base_lr, course_start_lr=base_lr,
                   dynamics_repair=event, preserved_data_cursor=progress['cursor'])
    # The old course's birth sample is no longer the new course's baseline.
    # Capture it through the exact same frozen partitions at the unchanged birth.
    from .pretraining import corpus_assets, evaluate
    corpus, arrays = corpus_assets(plan)
    domains = corpus['val_blocks_interleaved_across']
    dev_id = progress['baseline_development']['identity']
    con_id = progress['baseline_confirmation']['identity']
    dev = evaluate(model, arrays['dev'], device, successor, dev_id, domains, plan['validation_blocks'])
    confirm = evaluate(model, arrays['confirm'], device, successor, con_id, domains)
    progress.update(plan_identity=successor['identity'], baseline_development=dev,
                    baseline_confirmation=confirm, last_validation=dev,
                    status='bounded_pause', adaptive_lr=None, bad_windows=0,
                    clocks={'training': 0., 'validation': 0., 'persistence': 0.},
                    dynamics_repair_state={'exposure': repair_exposure(model),
                                           'healthy_windows': 0, 'reference': dev,
                                           'last_good_exposure': repair_exposure(model)})
    progress['selected_lr'] = float(successor['selected_lr'])
    progress.pop('lr_transition', None)
    progress['last_probe'] = {'training_seconds': 0., 'language_ce': dev['language_ce']}
    # Existing gate approval is kept fixed until legacy dynamics have migrated.
    if progress.get('cognitive_gate_control_state'):
        progress['cognitive_gate_control_state']['healthy_windows'] = 0
    state = build_ckpt(model, optimizer, config=model.config,
                       global_step=cp['global_step'], seen_tokens=cp['seen_tokens'],
                       epoch=cp['epoch'], shard=cp['shard'], block_offset=cp['block_offset'],
                       tokenizer_path=plan['tokenizer'], data_rng=rng, extra=extra,
                       copy_tensors=False)
    successor.update(status='ready', runtime_lr=float(successor['selected_lr']), last_dynamics_repair=event)
    birth = dict(schema='brain3-foundation-course-birth/v2', course_number=successor['course_number'],
                 plan_identity=successor['identity'], corpus_id=plan['corpus_id'],
                 development=dev, confirmation=confirm)
    result = dict(course_number=successor['course_number'], plan_identity=successor['identity'],
                  global_step=state['global_step'], cursor=progress['cursor'], **report,
                  preservation=preservation)
    write(work/'dynamics_repair_transaction.json', dict(status='prepared',
          event_identity=event['identity'], plan=successor, receipt=receipt, birth=birth, result=result))
    del cp; gc.collect()
    save_ckpt(state, plan['checkpoint'], stream_tensors=True)
    return finish_repair_transaction(work, plan['checkpoint'])


def advance_repair(model, state, final, control, evaluate, capability_ok, emit, *, cursor=None):
    """One validation-driven transition with transactional trained exposure probes."""
    limit = float(control['depth_ce_guard'])
    healthy = capability_ok(final) and depth_guard(
        state['reference'], final, limit, require_paired_support=True)
    trained_probe = state.get('training_probe')
    if not healthy:
        if trained_probe is not None:
            emit('dynamics_repair_training_probe_reject',
                 component=trained_probe['component'],
                 candidate=trained_probe['candidate'],
                 origin_cursor=trained_probe['origin_cursor'])
            return final, False, False, True
        current = repair_exposure(model)
        rollback_backoff_applied = bool(state.pop('rollback_backoff_applied', False))
        current_step = float(state.get('probe_step', control['step']))
        next_step = current_step if rollback_backoff_applied else max(1./1024, current_step/2.)
        state.update(exposure=current, last_good_exposure=copy.deepcopy(current),
                     healthy_windows=0, reference=copy.deepcopy(final),
                     probe_step=next_step)
        emit('dynamics_repair_hold_rebase', exposure=current, probe_step=next_step,
             rollback_backoff_reused=rollback_backoff_applied,
             reason='committed_exposure_drift_hold_without_gate_only_weight_mismatch')
        return final, False, False, False

    if trained_probe is None:
        state.pop('rollback_backoff_applied', None)

    state['healthy_windows'] += 1
    if trained_probe is not None:
        if state['healthy_windows'] < int(control['healthy_windows']):
            return final, False, False, False
        state.update(
            last_good_exposure=repair_exposure(model),
            exposure=repair_exposure(model),
            healthy_windows=0,
            probe_step=min(float(control['step']),
                           float(trained_probe['probe_step']) * 2.),
            training_probe=None,
        )
        if repair_exposure(model)[trained_probe['component']] == 1.0:
            state['reference'] = final
        emit('dynamics_repair_training_probe_commit',
             component=trained_probe['component'],
             candidate=trained_probe['candidate'],
             origin_cursor=trained_probe['origin_cursor'],
             exposure=repair_exposure(model))
        return final, False, True, False

    probe_step = float(state.get('probe_step', control['step']))
    probe = next_repair_probe(model, probe_step)
    if probe is None or state['healthy_windows'] < int(control['healthy_windows']):
        return final, False, False, False
    if cursor is None:
        raise ValueError('transactional dynamics probe requires cursor')
    state['healthy_windows'] = 0
    component, candidate = probe
    before = repair_exposure(model)
    set_repair_exposure(model, component, candidate)
    try:
        tested = evaluate()
        accepted = (capability_ok(tested)
                    and depth_guard(final, tested, float(control['probe_depth_ce_guard']))
                    and depth_guard(state['reference'], tested, limit,
                                    require_paired_support=True))
    except Exception:
        set_repair_exposure(model, component, before[component])
        raise
    emit('dynamics_repair_probe', component=component, candidate=candidate,
         accepted=accepted, anchor_ce_gain=tested['anchor_ce_gain'])
    if accepted:
        state.update(
            exposure=repair_exposure(model),
            training_probe={
                'component': component,
                'candidate': float(candidate),
                'origin_cursor': int(cursor),
                'origin_exposure': before,
                'origin_canary': final,
                'probe_step': probe_step,
            },
        )
        return tested, False, True, False
    set_repair_exposure(model, component, before[component])
    state['probe_step'] = max(1./1024, probe_step/2.)
    return final, False, False, False
