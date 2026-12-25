"""Run the existing sequence teacher and preserve verifiable batch evidence.

The teacher owns execution and resume semantics. This wrapper owns immutable
batch snapshots, strict report checks, and independent-process restore evidence.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from mind_seed import CharacterOrgan, SeedCore, SeedRuntime
from mind_seed.checkpoint import CheckpointStore
from mind_seed.schema import canonical_bytes, sha256_json
from scripts.continuation_acceptance import parameter_projection, param_diff
from scripts.teach import _build_teacher_progress, run_sequence


def _load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _save_original(path, value):
    path = Path(path)
    if path.exists():
        if canonical_bytes(_load(path)) != canonical_bytes(value):
            raise RuntimeError(f'Original evidence differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    CheckpointStore._atomic_write(path, canonical_bytes(value), '.formal_')


def _restore(root):
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
    if not runtime.restore_latest():
        raise RuntimeError('Existing subject checkpoint required')
    return runtime.state_dict()


def _before_summary(state):
    return {'step': state['core']['step_index'], 'sequence': state['sequence'],
            'core_digest': sha256_json(state['core']),
            'rewrite_count': state['core']['rewrite_count'],
            'remaining_budget': state['remaining_budget']}


def _verify_batch(before, after, result, teacher, run_id, problems, *, historical_after=True):
    """Verify stable teacher evidence against the actual batch ledgers."""
    meta = teacher['runs'][run_id]
    if result != meta['result'] or result['status'] != 'completed' or meta['status'] != 'completed':
        raise RuntimeError('Completed result differs from stable teacher original')
    if teacher['active_run_id'] == run_id and teacher['current'] is not None:
        raise RuntimeError('Active completed batch retains an unfinished current problem')
    if result['before'] != _before_summary(before):
        raise RuntimeError('Batch original before snapshot binding mismatch')
    for key, value in _before_summary(after).items():
        if historical_after and result['after'][key] != value:
            raise RuntimeError(f'Batch after snapshot binding mismatch: {key}')
    rows = [r for r in result['rows'] if r['run_id'] == run_id]
    originals = [r for r in teacher['problems'] if r['run_id'] == run_id]
    if rows != originals or len(rows) != problems or result['problems_completed'] != problems:
        raise RuntimeError('Batch rows/count differ from teacher original')
    if [r['problem_index'] for r in rows] != list(range(problems)):
        raise RuntimeError('Batch problem indices are not complete and ordered')
    commands, evaluations, lessons = [], [], []
    for row in rows:
        ids = row['command_ids']
        if len(ids) != 4 or len(set(ids)) != 4 or row['settled'] is not True:
            raise RuntimeError('Each settled problem requires four distinct commands')
        records = [after['records'][cid] for cid in ids]
        steps = [r['step'] for r in records]
        if not all(a < b for a, b in zip(steps, steps[1:])):
            raise RuntimeError('Command steps are not strictly ordered')
        evaluation = after['evaluations'][row['evaluation_id']]
        if (evaluation['command_ids'] != ids or evaluation['value'] != row['score']
                or evaluation['authority'] != 'owner' or evaluation['lesson_id'] != row['lesson_id']
                or evaluation['goal_digest'] != row['goal_digest']
                or evaluation['command_ids_digest'] != sha256_json(ids)):
            raise RuntimeError('Actual evaluation does not bind row commands/value/goal')
        if any(r['evaluation'] != row['evaluation_id'] or r['lesson_id'] != row['lesson_id']
               or r['goal_digest'] != row['goal_digest'] for r in records):
            raise RuntimeError('Actual action record back-reference mismatch')
        if len({sha256_json(r['goal_epoch']) for r in records}) != 1:
            raise RuntimeError('Problem records span different goal epochs')
        first = int(row['output_1'] is not None and row['output_1'] == row['target_1'])
        second = int(row['output_2'] is not None and row['output_2'] == row['target_2'])
        if (row['target_1'] != row['x1'] or row['target_2'] != row['x2']
                or row['first_correct'] != first or row['second_correct'] != second
                or row['score'] != first + second - 1 or row['exact'] != bool(first and second)):
            raise RuntimeError('Problem score does not match required target/output fields')
        commands.extend(ids)
        evaluations.append(row['evaluation_id'])
        lessons.append(row['lesson_id'])
    if len(set(commands)) != 4 * problems or len(set(evaluations)) != problems or len(set(lessons)) != problems:
        raise RuntimeError('Batch command/evaluation/lesson identities are reused')
    if historical_after and (set(after['records']) - set(before['records']) != set(commands)
            or set(after['evaluations']) - set(before['evaluations']) != set(evaluations)):
        raise RuntimeError('Actual ledger additions differ from batch result')
    stats = {'run_id': run_id, 'first_correct_count': sum(r['first_correct'] for r in rows),
             'second_correct_count': sum(r['second_correct'] for r in rows),
             'exact_count': sum(bool(r['exact']) for r in rows),
             'score_mean': sum(r['score'] for r in rows) / problems, 'distribution': {}}
    for row in rows:
        key = f"({row['x1']},{row['x2']})"
        stats['distribution'][key] = stats['distribution'].get(key, 0) + 1
    if result['score_mean'] != stats['score_mean'] or result['exact_rate'] != stats['exact_count'] / problems:
        raise RuntimeError('Stable result aggregate statistics mismatch')
    return stats


def _independent_restore(root, expected, attempt, source_commit):
    output = attempt / 'independent_restore.json'
    with (attempt / 'independent_restore.log').open('x', encoding='utf-8') as log:
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               '--restore-root', str(root), '--restore-output', str(output)],
                              cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    evidence = _load(output) if output.exists() else None
    receipt = {'source_commit': source_commit, 'kind': 'current_read_only_restore_check',
               'historical_execution_pid_known': False,
               'observed_at': datetime.now(timezone.utc).isoformat(), 'parent_pid': os.getpid(),
               'child_pid': evidence['pid'] if evidence else None, 'exit_code': proc.returncode,
               'expected_state_sha256': sha256_json(expected),
               'actual_state_sha256': evidence['state_sha256'] if evidence else None,
               'equal': bool(evidence and evidence['pid'] != os.getpid() and proc.returncode == 0
                             and canonical_bytes(expected) == canonical_bytes(evidence['state']))}
    _save_original(attempt / 'recovery_check.json', receipt)
    if not receipt['equal']:
        raise RuntimeError('Independent process restore does not match observed current state')
    return receipt


def run_batch(root, out_dir, *, run_id, problems=16, budget=0, count=1,
              window=16, opportunities=9, expected_before_state_path=None):
    """Resume or inspect a batch without replacing its original start/end."""
    root, out_dir = Path(root).resolve(), Path(out_dir).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', run_id):
        raise ValueError('run_id must be a safe nonempty batch name')
    if not root.is_dir() or not any(root.glob('checkpoint_*.json')):
        raise RuntimeError('Existing subject checkpoint required')
    attempt = out_dir / 'attempts' / uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    source_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip()
    params = dict(problems=problems, budget=budget, count=count, window=window, opportunities=opportunities)
    invocation = {'source_commit': source_commit, 'pid': os.getpid(), 'run_id': run_id,
                  'root': str(root), 'params': params, 'entry_mode': None,
                  'observed_at': datetime.now(timezone.utc).isoformat()}
    before_path, after_path = out_dir / 'before_state.json', out_dir / 'after_state.json'
    try:
        teacher, _ = _build_teacher_progress(root)
        meta = teacher['runs'].get(run_id)
        mode = 'first' if meta is None else ('completed' if meta['status'] == 'completed' else 'resume')
        invocation['entry_mode'] = mode
        _save_original(attempt / 'invocation.json', invocation)
        request = {'run_id': run_id, 'target_problems': problems, 'budget': budget,
                   'course_config': {'count': count, 'window': window, 'opportunities': opportunities}}
        if meta is not None and meta['request'] != request:
            raise RuntimeError('Batch request differs from teacher original')
        if mode == 'first' and any(item['status'] != 'completed' for item in teacher['runs'].values()):
            raise RuntimeError('Another unfinished teacher batch blocks this first start')
        saved_result = out_dir / 'result.json'
        if saved_result.exists() and (meta is None or _load(saved_result) != meta['result']):
            raise RuntimeError('Existing result file differs from this teacher batch original')
        live = _restore(root)
        _save_original(attempt / 'entry_state.json', live)
        if meta is not None and (not before_path.is_file() or not (out_dir / 'before_meta.json').is_file()):
            raise RuntimeError('Original batch before evidence missing; cannot reconstruct history')
        before = _load(before_path) if before_path.exists() else live
        if meta is not None and meta['before'] != _before_summary(before):
            raise RuntimeError('Saved original before does not bind teacher batch')
        if mode == 'first' and canonical_bytes(before) != canonical_bytes(live):
            raise RuntimeError('First-start state differs from saved original before')
        if expected_before_state_path is not None:
            expected = _load(expected_before_state_path)
            if canonical_bytes(before) != canonical_bytes(expected):
                raise RuntimeError('Expected preceding batch endpoint differs from original before')
        if mode == 'first':
            _save_original(before_path, before)
            if not (out_dir / 'before_meta.json').exists():
                _save_original(out_dir / 'before_meta.json', {
                    'commit': source_commit, 'run_id': run_id, 'params': params,
                    'before_step': before['core']['step_index'],
                    'before_rewrite_count': before['core']['rewrite_count'],
                    'before_remaining_budget': before['remaining_budget']})
        before_meta = _load(out_dir / 'before_meta.json')
        if (before_meta['run_id'] != run_id or before_meta['params'] != params
                or before_meta['before_step'] != before['core']['step_index']
                or before_meta['before_rewrite_count'] != before['core']['rewrite_count']
                or before_meta['before_remaining_budget'] != before['remaining_budget']):
            raise RuntimeError('Original before metadata binding mismatch')
        if mode == 'completed':
            result = copy.deepcopy(meta['result'])
            after = _load(after_path) if after_path.exists() else None
        else:
            result = run_sequence(root, run_id=run_id, **params, capture_state=True,
                                  expected_restored_state=live)
            states = result.pop('acceptance_states', None)
            after = states['before_save'] if states else _restore(root)
        teacher, _ = _build_teacher_progress(root)
        if result != teacher['runs'][run_id]['result']:
            raise RuntimeError('Returned result differs from teacher stable result')
        _save_original(attempt / 'result.json', result)
        current = _restore(root)
        _save_original(attempt / 'observed_state.json', current)
        recovery = _independent_restore(root, current, attempt, source_commit)
        if result['status'] != 'completed':
            report = {**invocation, 'status': result['status'], 'result': result,
                      'recovery': recovery, 'original_before_sha256': sha256_json(before)}
            _save_original(attempt / 'report.json', report)
            return report
        stats = _verify_batch(before, after if after is not None else current, result,
                              teacher, run_id, problems, historical_after=after is not None)
        if mode != 'completed' and canonical_bytes(after) != canonical_bytes(current):
            raise RuntimeError('New batch after snapshot differs from restored live endpoint')
        if after is not None:
            _save_original(after_path, after)
        _save_original(out_dir / 'result.json', result)
        report = {**invocation, 'status': 'completed', 'checks_passed': True,
                  'evidence_status': 'complete' if after is not None else 'historical_after_missing',
                  'original_before_sha256': sha256_json(before),
                  'original_after_sha256': sha256_json(after) if after is not None else None,
                  'observed_current_sha256': sha256_json(current), 'recovery': recovery,
                  'stats': stats, 'parameter_change': (param_diff(parameter_projection(before), parameter_projection(after))
                      if after is not None else {'status': 'unavailable', 'reason': 'historical after snapshot missing'})}
        _save_original(attempt / 'report.json', report)
        return report
    except BaseException as exc:
        error = {**invocation, 'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc)}
        try:
            error['observed_state'] = _restore(root)
            error['teacher_progress'] = _load(root / 'sequence_teacher_progress.json') if (root / 'sequence_teacher_progress.json').exists() else None
        except Exception as evidence_error:
            error['evidence_error'] = str(evidence_error)
        _save_original(attempt / 'error.json', error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id')
    parser.add_argument('--checkpoint-dir', type=Path, default=PROJECT / 'work' / 'character_subject')
    parser.add_argument('--evidence-dir', type=Path)
    parser.add_argument('--expected-before-state-path', type=Path)
    parser.add_argument('--problems', type=int, default=16)
    parser.add_argument('--restore-root', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--restore-output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.restore_root:
        state = _restore(args.restore_root)
        _save_original(args.restore_output, {'pid': os.getpid(), 'state_sha256': sha256_json(state), 'state': state})
        return 0
    if not args.run_id:
        parser.error('--run-id is required')
    report = run_batch(args.checkpoint_dir, args.evidence_dir or PROJECT / 'work' / 'sequence_formal' / args.run_id,
                       run_id=args.run_id, problems=args.problems,
                       expected_before_state_path=args.expected_before_state_path)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['status'] == 'completed' else 2


if __name__ == '__main__':
    sys.exit(main())
