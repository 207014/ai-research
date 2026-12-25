"""Read-only, paired endpoint diagnostics. No course, exam files or subject updates."""
import hashlib
import itertools

import numpy as np

from scripts.world_eval import byte_obs, predicted_byte
from scripts.world_measurements import NEUTRAL_ACT, aggregate, answer_metrics, answer_window
from seed.core import _available_memory_bytes
from seed.world import C16WorldOrgan


PROTOCOL = 'lifetime-frozen-history-mc/v1'
FIT_BLOCKS, SCORE_BLOCKS = 8, 4
RIDGE = 0.01


def _wires(core):
    neutral, actions = {}, dict(NEUTRAL_ACT)
    limits = dict.fromkeys(actions, (-1.0, 1.0))
    if 'world.act' in core.action_channels:
        neutral = {k: spec['neutral'] for k, spec in C16WorldOrgan().input_semantics().items()
                   if k.startswith('world.')}
        actions['world.act'] = 0.0
        limits['world.act'] = (0.0, 0.0)
    return neutral, actions, limits


def _forward(core, stream, wires, memory_available):
    """Private fork per question/episode; settle only when the next input arrives."""
    neutral, actions, limits = wires
    fork = core._clone_for_eval()
    fork.growth_state = core.growth_state  # read-only under adapt=False / update=False
    fork._choice_memory_available = memory_available  # match exogenous VM wire across endpoints
    for byte in stream:
        obs = byte_obs(byte) | neutral
        if fork.pending:
            fork.learn(obs, update=False)
        predictions, _ = fork.tick(obs, forced_actions=actions, action_limits=limits,
                                   adapt=False, traces=False)
        yield predictions, fork.nodes


def _history(core, items, wires, memory_available):
    rows = []
    for item in items:
        window, prefix = answer_window(item)
        answers = bytes(predicted_byte(pred) for i, (pred, _) in enumerate(
            _forward(core, window[:-1], wires, memory_available)) if i + 1 >= prefix)
        rows.append(answer_metrics(window, prefix, answers) | {'item_hex': item.hex()})
    return aggregate(rows)


def _retention(start, end=None):
    # Preserve every saved row above, but count each nonempty window only once.
    unique = {}
    for i, row in enumerate(start):
        if row['measured']:
            unique.setdefault(row['window_hex'], i)
    mastered = [i for i in unique.values() if start[i]['whole_correct'] == 1]
    result = {'criterion': 'nonempty teacher-forced answer window, every predicted byte correct',
              'unit': 'distinct historical window; indices are zero-based saved rows',
              'measured_questions': len(unique), 'baseline_mastered': mastered,
              'status': ('baseline_established' if mastered else
                         'no_baseline_mastery' if unique else 'no_measurable_history')}
    if end is not None:
        kept = [i for i in mastered if end[i]['whole_correct'] == 1]
        result.update(retained=kept, lost=[i for i in mastered if i not in kept],
                      newly_correct=[i for i in unique.values()
                                     if i not in mastered and end[i]['whole_correct'] == 1],
                      retained_fraction=len(kept) / len(mastered) if mastered else None)
    return result


def _episodes(seed, blocks):
    # Full factorial per nuisance block: other lags, nuisance bits and the common
    # query cannot predict the target. Every episode starts from the same fork point.
    rng = np.random.default_rng(seed)
    histories = np.array(list(itertools.product((0, 1), repeat=4)), dtype=np.uint8)
    result = []
    for _ in range(blocks):
        nuisance = 2 * rng.integers(128, size=4, dtype=np.uint8)
        for bits in rng.permutation(histories):
            result.append(bytes(nuisance | bits) + b'\x00')
    return result


def _features(core, episodes, wires, memory_available):
    states = []
    for episode in episodes:
        for _, nodes in _forward(core, episode, wires, memory_available):
            pass  # sample only AFTER processing the constant fifth (query) byte
        states.append([n.state for n in nodes])
    return np.array(states)


def _targets(episodes):
    return np.array([[2 * (episode[-1-k] & 1) - 1 for k in range(1, 5)]
                     for episode in episodes])


def _decode(xfit, yfit, xscore, yscore):
    center, bias = xfit.mean(axis=0), yfit.mean(axis=0)
    x = xfit - center
    w = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ (yfit - bias))
    pred = (xscore - center) @ w + bias
    r2 = 1 - ((yscore - pred)**2).sum(axis=0) / ((yscore - yscore.mean(axis=0))**2).sum(axis=0)
    return {'r2_delay_1_to_4': r2.tolist(), 'mc_1_to_4': float(np.maximum(r2, 0).sum())}


def _permuted(labels, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(block) for block in labels.reshape(-1, 16, 4)])


def _mc(core, wires, memory_available):
    fit, score = _episodes(48101, FIT_BLOCKS), _episodes(48102, SCORE_BLOCKS)
    xf, xs = [_features(core, episodes, wires, memory_available) for episodes in (fit, score)]
    yf, ys = _targets(fit), _targets(score)
    return {'scope': 'external linear decodability of frozen node states, not autonomous recall',
            'design': 'four past bit-0 values; current byte fixed at zero; fresh fork per episode',
            'metric': 'held-out R2 per lag; MC sums positive parts; no confidence claim',
            'fit_episodes': len(fit), 'score_episodes': len(score), 'ridge': RIDGE,
            'stream_sha256': [hashlib.sha256(b''.join(s)).hexdigest() for s in (fit, score)],
            'fixed_mean_r2': 0.0,  # exact: fit/test balanced at every lag
            'permutation_floor': _decode(xf, _permuted(yf, 48103), xs, _permuted(ys, 48104)),
            **_decode(xf, yf, xs, ys)}


def measures(core, retention_items=None, *, before=None) -> dict:
    """Start with saved progress['life']['retention_items']; finish with before=<start report>.

    Both reports are JSON-safe. Send results only to a report, never progress/selection.
    An empty history is reportable and does not disable the independent synthetic MC probe.
    """
    if core.pending:
        raise ValueError('a completed heartbeat is required')
    if (retention_items is None) == (before is None):
        raise ValueError('provide either saved retention_items or the baseline before report')
    channels = [sorted(core.prediction_channels), sorted(core.action_channels)]
    if before is None:
        if isinstance(retention_items, (str, bytes)):
            raise TypeError('retention_items must be a sequence of saved questions')
        items = [it.encode('utf-8') if isinstance(it, str) else it for it in retention_items]
        if any(not isinstance(it, bytes) for it in items):
            raise TypeError('historical questions must be text or bytes')
        available = _available_memory_bytes()
    else:
        if before['protocol'] != PROTOCOL or before['channels'] != channels or before['step'] > core.step_index:
            raise ValueError('incompatible baseline protocol, channels or step')
        items = [bytes.fromhex(row['item_hex']) for row in before['history']['rows']]
        available = before['resource_memory_available']
    wires = _wires(core)
    history = _history(core, items, wires, available)
    report = {'protocol': PROTOCOL, 'step': core.step_index, 'channels': channels,
              'resource_memory_available': available, 'history': history,
              'history_scope': 'saved historical retention_items, not independent acceptance',
              'mc': _mc(core, wires, available)}
    if before is None:
        return report | {'retention': _retention(history['rows'])}
    if (report['mc']['stream_sha256'] != before['mc']['stream_sha256'] or
        any((a['window_hex'], a['prefix_bytes']) != (b['window_hex'], b['prefix_bytes'])
            for a, b in zip(before['history']['rows'], history['rows'], strict=True))):
        raise ValueError('endpoint questions or MC episodes differ from baseline')
    return {'start': before, 'end': report, 'retention': _retention(before['history']['rows'], history['rows']),
            'mc_delta': report['mc']['mc_1_to_4'] - before['mc']['mc_1_to_4']}
