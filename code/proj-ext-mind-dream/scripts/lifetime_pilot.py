"""Isolated lifetime course. Reads one snapshot, never saves to its source.

Teaching is only via the normal living shell. A measurement fork sees one
whole trial with frozen learning and cannot affect either the course or files.
"""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from seed.persist import load_state, save_state
from scripts.lifetime_selection import selection_buffer
from scripts.lifetime_measures import measures
from scripts.world_progress import file_identity, seen_prefix, validate_cursor
from seed.shell import LiveShell
from seed.world import C16WorldOrgan, balanced_trials


def assay(core, trials):
    rows = []
    # Independent neutral waiting time per nuisance block; within each block
    # all four cells share the same starting body, clock and exploration draw.
    idle = LiveShell(C16WorldOrgan(), save_every=0)
    idle.core = core._clone_for_eval()
    idle.core.growth_state = core.growth_state
    idle.step = core.step_index
    starts = {}
    for key in sorted({t.instance_id.rsplit(':', 2)[0] for t in trials}):
        starts[key] = (idle.core._clone_for_eval(), copy.deepcopy(idle.organ.inner))
        idle.step_once(adapt=False)
    for trial in trials:
        key = trial.instance_id.rsplit(':', 2)[0]
        ref, text_body = starts[key]
        organ = C16WorldOrgan(trials=[trial], inner=copy.deepcopy(text_body))
        lane = LiveShell(organ, save_every=0)
        lane.core = ref._clone_for_eval()
        lane.core.growth_state = core.growth_state  # frozen, read-only rule inputs
        lane.step = lane.core.step_index
        while organ.trial is not None:
            query = organ.phase == 'query'
            lane.step_once(adapt=False)
            if query:
                origin = lane.core.last_selection['channel_origins']['world.act']
        rows.append({**organ.last_outcome, 'block': key, 'choice_origin': origin,
                     'query_start': ref.step_index + 1 + len(trial.distractors),
                     'cue': trial.cue, 'instruction': trial.instruction,
                     'success': int(organ.last_outcome['result'] > 0)})
    return rows


def paired(frozen, live):
    blocks = defaultdict(list)
    for a, b in zip(frozen, live, strict=True):
        if a['instance_id'] != b['instance_id']:
            raise ValueError('paired trials differ')
        blocks[a['block']].append((a['success'], b['success']))
    if not blocks or any(len(rows) != 4 for rows in blocks.values()):
        raise ValueError('incomplete four-cell design')
    x = np.array([np.mean(rows, axis=0) for rows in blocks.values()])
    a, b = x.mean(axis=0)
    rng = np.random.default_rng(1618)
    sampled = x[rng.integers(len(x), size=(4096, len(x)))].mean(axis=1)
    interval = lambda values: np.quantile(values, [.025, .975]).tolist()
    return {'blocks': len(x), 'events': len(live), 'frozen': float(a), 'live': float(b),
            'delta': float(b-a), 'live_block_bootstrap_95': interval(sampled[:,1]),
            'paired_delta_block_bootstrap_95': interval(sampled[:,1]-sampled[:,0]),
            'unit': 'balanced nuisance block; conditional on this one life, not seeds'}


def pilot(source, train_file, train_blocks, exam_blocks, checkpoint=None, matched_frozen=None):
    if checkpoint and (checkpoint.resolve() == source.resolve() or checkpoint.exists()):
        raise ValueError('new, distinct isolated checkpoint required')
    if matched_frozen and (matched_frozen.exists() or checkpoint is None or matched_frozen.resolve() == checkpoint.resolve()):
        raise ValueError('matched control requires its own new output and an isolated checkpoint')
    if train_blocks < 1 or exam_blocks < 2:
        raise ValueError('need a course and independent blocks')
    training = balanced_trials(train_blocks, seed=6741, split='course', noise_alphabet=range(128))
    exam = balanced_trials(exam_blocks, seed=8173, split='exam', noise_alphabet=range(192, 256))
    sources = [*sorted((ROOT / 'seed').glob('*.py')), Path(__file__).resolve(),
               *(ROOT/'scripts'/name for name in ('lifetime_selection.py', 'world_measurements.py',
                                                    'world_progress.py', 'world_eval.py',
                                                    'build_world.py', 'lifetime_measures.py'))]
    hashes = {str(p.relative_to(ROOT)): file_identity(p)['sha256'] for p in sources}
    source_id = file_identity(source)
    organ = C16WorldOrgan(trials=training)
    life = LiveShell(organ, save_path=checkpoint, save_every=0)
    raw = load_state(source)
    if raw is None:
        raise FileNotFoundError(source)
    life.load_state_dict(raw)
    del raw
    if organ.trial_index or organ.phase_index or organ.trials != training:
        raise ValueError('pilot expects a pre-course historical snapshot; use shell restore for a running C16 course')
    start = life.step
    old = life.progress['life']
    initial_counts = {k: life.core.growth_state.get(k, 0) for k in ('attempts','accepted')}
    initial_world = {k: getattr(organ,k) for k in ('advances','stalls','repeats')}
    executable = [n.program for n in life.core.nodes] + list(life.core.rules.values())
    growth_readers = [i for i, prog in enumerate(executable) if 'growth.' in repr(prog)]
    data = train_file.read_bytes()
    if hashlib.sha256(data).hexdigest() != old['file']['sha256']:
        raise ValueError('text stream differs from historical life')
    validate_cursor(life, old, data)
    selection = selection_buffer(train_file.parent, life.progress, data,
                                 course_trials=training, exam_trials=exam, noise_alphabet=range(128,192))
    life.core.growth_state['val_buffer'] = selection
    before = measures(life.core, old.get('retention_items', []))
    print('selection bound; starting frozen arm', file=sys.stderr, flush=True)
    def course(lane, adapt):
        offset = old['read_offset']
        choices = []
        settlements = []
        body = lane.organ
        while body.trial is not None:
            if body.unread_count < 2 and offset < len(data):
                chunk = data[offset:offset+1500]
                body.feed(chunk)
                offset += len(chunk)
            query = body.phase == 'query'
            lane.step_once(adapt=adapt)
            if adapt:
                settlements.extend(dict(row) for row in lane.core.growth_state.get('recent', [])
                                   if row.get('step') == lane.step - 1)
            if query:
                choices.append(dict(body.last_outcome, choice_origin=lane.core.last_selection['channel_origins']['world.act']))
        return offset, choices, settlements

    twin = LiveShell(copy.deepcopy(organ), save_every=0)
    twin.core = life.core._clone_for_eval()
    twin.core.growth_state = life.core.growth_state  # frozen runs first
    twin.step = start
    frozen_offset, _, _ = course(twin, False)
    frozen = assay(twin.core, exam)
    if matched_frozen:
        reference = dict(old, fed=old['fed']+frozen_offset-old['read_offset'],
                         read_offset=frozen_offset, consumed=twin.organ.bytes_read,
                         processed=old['processed']+twin.step-start)
        reference['seen_offset'] = seen_prefix(reference,twin.organ)
        twin.progress = {'life': {k: reference[k] for k in ('file','start','processed','consumed','fed','read_offset','seen_offset')}}
        save_state(matched_frozen, twin.state_dict(), overwrite=False)
    del twin.core
    print('same-age control finished; starting learning arm', file=sys.stderr, flush=True)
    offset, choices, settlements = course(life, True)
    if twin.step != life.step:
        raise ValueError('unmatched lifetime budgets')
    old['fed'] += offset - old['read_offset']
    old['read_offset'] = offset
    old['consumed'] = organ.bytes_read
    old['processed'] += life.step - start
    old['seen_offset'] = seen_prefix(old, organ)
    validate_cursor(life, old, data)
    if checkpoint:
        life.save()
    learned = assay(life.core, exam)
    endpoints = measures(life.core, before=before)
    return {'scope': 'bounded mixed-life diagnostic; no release; novel nuisance bytes, not new language or rules',
            'source': source_id, 'start': start, 'end': life.step,
            'selection_items': len(selection), 'selection_sha256': hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest(),
            'training_events': len(choices), 'train_successes': sum(c['result']>0 for c in choices),
            'training_choice_origins': dict(Counter(c['choice_origin'] for c in choices)),
            'growth_settlements': settlements,
            'growth_changes': {k: life.core.growth_state.get(k, 0)-v for k,v in initial_counts.items()},
            'text_changes': {k: getattr(organ,k)-v for k,v in initial_world.items()},
            'source_node_or_rule_growth_readers': growth_readers,
            'source_sha256': hashes,
            'endpoints': endpoints,
            'exam': paired(frozen, learned), 'frozen_trials': frozen, 'learned_trials': learned,
            'training_outcomes': choices}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('train_file', type=Path)
    p.add_argument('--train-blocks', type=int, default=32)
    p.add_argument('--exam-blocks', type=int, default=16)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--matched-frozen', type=Path)
    a = p.parse_args()
    print(json.dumps(pilot(a.source, a.train_file, a.train_blocks, a.exam_blocks, a.checkpoint, a.matched_frozen)))
