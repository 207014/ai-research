"""Function-preserving context-channel growth on the single current model."""
from __future__ import annotations

import copy
import time

import torch
from torch import nn


@torch.no_grad()
def widen_context_channels(model, optimizer, channels=512, *, seed=20261017):
    """Grow only causal context channels, retaining mature weights and Adam.

    Old output channels ignore new inputs. New hidden channels have live random
    features; only their final projection is zero-born. Thus the old function
    is preserved without the double-zero gradient trap. Work is proportional
    to the small context stack; the embedding/head/F are never cloned.
    """
    old = int(model.config.conv_channels)
    channels = int(channels)
    if channels <= old:
        raise ValueError('context channels must strictly increase')
    encoder = model.encoder
    if encoder.channels != old:
        raise ValueError('context config/module width mismatch')
    added = 0
    rng = torch.Generator(device=encoder.proj.weight.device).manual_seed(seed)

    def replace_parameter(source, target, inherited):
        nonlocal added
        target[inherited].copy_(source)
        added += target.numel()-source.numel()
        occurrences = 0
        for group in optimizer.param_groups:
            for index, parameter in enumerate(group['params']):
                if parameter is source:
                    group['params'][index] = target
                    occurrences += 1
        if occurrences != 1:
            raise ValueError('context parameter must have exactly one optimizer owner')
        previous = optimizer.state.pop(source, None)
        if previous:
            migrated = {}
            for key, value in previous.items():
                if torch.is_tensor(value) and tuple(value.shape) == tuple(source.shape):
                    out = torch.zeros(target.shape, dtype=value.dtype, device=value.device)
                    out[inherited].copy_(value)
                    migrated[key] = out
                else:
                    migrated[key] = copy.deepcopy(value)
            optimizer.state[target] = migrated
            # Complement of the top-left inherited box: disjoint slabs.
            for axis, (before, after) in enumerate(zip(source.shape, target.shape)):
                if after > before:
                    box = [[0, int(source.shape[j] if j < axis else target.shape[j])]
                           for j in range(target.ndim)]
                    box[axis] = [int(before), int(after)]
                    optimizer.fresh_coordinates(target, box)
        # A wholly untrained parameter needs no regional ages: normal Adam
        # already starts its complete tensor at step zero.

    def widen(layer, *, first=False, projection=False):
        source = layer.weight
        incoming = layer.in_channels if first else channels
        outgoing = layer.out_channels if projection else channels
        # No random module construction: preserve global CPU/CUDA RNG streams.
        grown = copy.copy(layer)
        grown._parameters = layer._parameters.copy()
        weight = torch.empty((outgoing, incoming, *layer.kernel_size),
                             dtype=source.dtype, device=source.device)
        if projection:
            weight.zero_()
        else:
            nn.init.kaiming_uniform_(weight, nonlinearity='relu', generator=rng)
            if not first:
                weight[:old, old:].zero_()
        grown.weight = nn.Parameter(weight, requires_grad=source.requires_grad)
        inherited = tuple(slice(0, size) for size in source.shape)
        replace_parameter(source, grown.weight, inherited)
        if layer.bias is not None and not projection:
            grown.bias = nn.Parameter(torch.zeros(outgoing, dtype=layer.bias.dtype,
                                                   device=layer.bias.device),
                                      requires_grad=layer.bias.requires_grad)
            replace_parameter(layer.bias, grown.bias, (slice(0, old),))
        grown.in_channels, grown.out_channels = incoming, outgoing
        return grown

    for index, layer in enumerate(encoder.convs):
        encoder.convs[index] = widen(layer, first=index == 0)
    for index, layer in enumerate(encoder.residual_convs):
        encoder.residual_convs[index] = widen(layer)
    encoder.proj = widen(encoder.proj, projection=True)
    encoder.channels = channels
    model.config.conv_channels = channels
    return dict(schema='brain3-context-channel-growth', old_channels=old,
                channels=channels, added_parameters=added, seed=seed,
                receptive_field=encoder.receptive_field)


def finish_context_transaction(work, checkpoint):
    from .dynamics_repair import finish_repair_transaction
    return finish_repair_transaction(work, checkpoint,
        journal_name='context_growth_transaction.json', event_key='context_growth', action='context')


def grow_context_and_handoff(plan, *, work, channels=512):
    """Paused checkpoint -> same-function wider context -> same-position resume."""
    from .checkpoint import build_ckpt, save_ckpt
    from .pretraining import load_runtime, read, write, plan_identity
    from .structural_recovery import _identity, _plan_identity, MUTABLE_PLAN_FIELDS

    recovered = finish_context_transaction(work, plan['checkpoint'])
    if recovered is not None:
        return recovered
    model, optimizer, rng, device, cp = load_runtime(plan['checkpoint'], plan)
    extra = copy.deepcopy(cp.get('extra') or {})
    progress = extra['clean_pretraining']
    if progress['plan_identity'] != plan_identity(plan) or progress['status'] not in {
        'user_pause', 'bounded_pause', 'resource_pause', 'dynamics_repair_guard_pause',
        'structural_gate_guard_pause'}:
        raise ValueError('context growth requires the current safely paused course')
    if (progress.get('adaptive_lr') or {}).get('probe'):
        raise ValueError('settle the active LR probe before context growth')

    generator = torch.Generator(device=device).manual_seed(20261017)
    x = torch.randint(1, model.config.vocab_size, (1, 96), device=device, generator=generator)
    anchors = [7, 31, 63, 94]
    def capture():
        with torch.no_grad():
            output = model.reasoning_logits(x, ticks=8, anchors=anchors, collect_depths=True)
            return {str(k): v.detach().cpu().clone() for k, v in enumerate(output['depth_logits'])}
    model.eval()
    # Changing convolution channel geometry may select a different TF32
    # kernel. Compare the mathematical birth in full FP32, not two unrelated
    # reduced-mantissa algorithms. Training's precision settings are restored.
    with torch.backends.cudnn.flags(allow_tf32=False, benchmark=False, deterministic=True):
        before = capture()
        report = widen_context_channels(model, optimizer, channels)
        after = capture()
    preservation = {k: float((before[k]-after[k]).abs().max()) for k in before}
    for key in before:
        torch.testing.assert_close(after[key], before[key], atol=2e-5, rtol=2e-6)
    # First update must reach new projection columns. No optimizer update here.
    optimizer.zero_grad(set_to_none=True)
    try:
        logits = model.language_logits(x)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, model.config.vocab_size),
                                                 x[:, 1:].reshape(-1))
        loss.backward()
        grad = model.encoder.proj.weight.grad[:, report['old_channels']:]
        gradient = float(grad.abs().sum().detach().cpu())
        if not torch.isfinite(grad).all() or not gradient > 0:
            raise RuntimeError('new context channels have no live learning path')
    finally:
        optimizer.zero_grad(set_to_none=True)
    event = dict(**report, unix=time.time(), global_step=cp['global_step'],
                 cursor=progress['cursor'], preservation=preservation,
                 projection_gradient_probe=gradient, predecessor_plan_identity=plan['identity'])
    event['identity'] = _identity(event)
    extra.setdefault('context_growth', []).append(event)
    extra.setdefault('foundation_courses', []).append(dict(
        course_number=plan['course_number'], plan_identity=plan['identity'],
        corpus_id=plan['corpus_id'], global_step=cp['global_step'],
        cursor=progress['cursor'], status='context_growth_handoff'))
    successor = {k: copy.deepcopy(v) for k, v in plan.items() if k not in MUTABLE_PLAN_FIELDS}
    successor.update(course_number=plan['course_number']+1,
                     predecessor_plan_identity=plan['identity'],
                     predecessor_corpus_id=plan['corpus_id'], eval_every=256,
                     context_channels=channels, context_growth_event_identity=event['identity'])
    gate = successor['cognitive_gate_control']
    gate.pop('min_hard_best_depth', None)
    gate.update(step=.125, healthy_windows=2)
    successor['identity'] = _plan_identity(successor)
    # Objective policy changed, not the LR. Rebind the controller contract while
    # retaining its approved LR factor, history, cooldown and accumulated time.
    adaptive = progress.get('adaptive_lr')
    if adaptive:
        from .pretraining_policy import foundation_objective_identity
        from .lr_efficiency import controller_contract_identity
        adaptive['contract_identity'] = controller_contract_identity(
            foundation_objective_identity(successor), progress['baseline_development']['identity'],
            float(plan.get('runtime_lr', plan['selected_lr'])), adaptive.get('domain_weights'))
    progress.update(plan_identity=successor['identity'], status='bounded_pause')
    gate_state = progress.get('cognitive_gate_control_state')
    if gate_state is not None:
        gate_state.update(healthy_windows=0, probe_step=1./32,
                          reference=copy.deepcopy(progress['last_validation']))
    receipt = read(work/'course_receipt.json')
    receipt.update(course_number=successor['course_number'], plan_identity=successor['identity'],
                   predecessor_plan_identity=plan['identity'], predecessor_corpus_id=plan['corpus_id'],
                   inherited_global_step=cp['global_step'], inherited_seen_tokens=cp['seen_tokens'],
                   preserved_data_cursor=progress['cursor'], context_growth=event)
    birth = dict(schema='brain3-foundation-course-birth/v2', course_number=successor['course_number'],
                 plan_identity=successor['identity'], corpus_id=plan['corpus_id'],
                 development=progress['baseline_development'], confirmation=progress['baseline_confirmation'],
                 function_preserving_context_growth=event['identity'])
    successor.update(status='ready', runtime_lr=float(plan.get('runtime_lr', plan['selected_lr'])))
    result = dict(course_number=successor['course_number'], plan_identity=successor['identity'],
                  global_step=cp['global_step'], cursor=progress['cursor'], **report,
                  preservation=preservation, projection_gradient_probe=gradient)
    state = build_ckpt(model, optimizer, config=model.config, global_step=cp['global_step'],
        seen_tokens=cp['seen_tokens'], epoch=cp['epoch'], shard=cp['shard'],
        block_offset=cp['block_offset'], tokenizer_path=plan['tokenizer'], data_rng=rng,
        extra=extra, copy_tensors=False)
    write(work/'context_growth_transaction.json', dict(status='prepared', event_identity=event['identity'],
          plan=successor, receipt=receipt, birth=birth, result=result))
    save_ckpt(state, plan['checkpoint'], stream_tensors=True)
    return finish_context_transaction(work, plan['checkpoint'])
