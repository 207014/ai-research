"""Sequence-course acceptance script.

Generates verifiable evidence for the two-character sequence course
implementation.  Must be run against a committed implementation; exits
non-zero when any required artifact check fails.

Usage:
    python scripts/sequence_acceptance.py [--live-src PATH]

Output:  work/sequence_acceptance/<commit_sha>/<unique_acceptance_id>/
  1_consistency.json      — all-entry journal consistency (likelihood=1/16)
  2_recovery.json         — 9 semantic crash points and two-problem batch recovery
  3_resource_scoring.json — resource non-grant and scoring checks
  4_receipt.json          — required isolated copy single-problem receipt
  5_diagnostic.json       — required 16-combination controlled traversal
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import os
import uuid
from datetime import datetime, timezone
import json
import random
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from mind_seed import (CharacterOrgan, CoreConfig, GoalSpec, PriorSpec,
                      SeedCore, SeedRuntime)
from mind_seed.machine import number as _num
from mind_seed.schema import canonical_bytes, sha256_json
from scripts.teach import (
    _decode_byte, _verify_model_journal_consistency, authorize_sequence_course,
    run_sequence, sequence_score,
)


def _source_commit():
    """Return the full HEAD commit SHA.  Requires a clean, committed tree.

    Raises RuntimeError if uncommitted working-tree changes OR staged-but-
    uncommitted changes exist — the artifact must bind the exact code that ran.
    """
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT), text=True).strip()
        # Check both staged and unstaged changes.
        staged_dirty = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=str(PROJECT)).returncode != 0
        unstaged_dirty = subprocess.run(
            ["git", "diff", "--quiet"],
            cwd=str(PROJECT)).returncode != 0
        if staged_dirty or unstaged_dirty:
            raise RuntimeError(
                f"Source tree has uncommitted {'staged ' if staged_dirty else ''}"
                f"{'and unstaged ' if staged_dirty and unstaged_dirty else ''}"
                f"changes; formal acceptance must run against a clean committed "
                f"tree.  Commit or stash changes before running.")
        return sha
    except Exception as exc:
        raise RuntimeError(f"Cannot read git HEAD: {exc}") from exc


def _seq_subject(path, budget=10000):
    runtime = SeedRuntime.local(
        SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
        CharacterOrgan(), checkpoint_dir=path, budget=budget)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.save_checkpoint()
    return runtime


# ─────────────────────────────────────────────────────────────────────────────
# Artifact 1: All-entry journal consistency
# ─────────────────────────────────────────────────────────────────────────────

def artifact_1_consistency(out_dir, source_commit):
    """Run one complete problem, verify every journal entry has support > 0.

    Expected: entries_checked >= 7, schedule_checked == 7, likelihood == 1/16.
    """
    with _fixture() as td:
        root = Path(td)
        _seq_subject(root)
        random.seed(42)
        run_sequence(root, problems=1, budget=8192, count=1, window=16, opportunities=9)

        rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
        rt.restore_latest()
        report = _verify_model_journal_consistency(rt)
        assert report["status"] == "ok", f"Consistency check failed: {report}"
        assert report['schedule_checked'] == 7 and Fraction(report['likelihood']) == Fraction(1, 16)

        # Per-entry breakdown — use full journal index for causal prefix (R7).
        from mind_seed.future import _kernel
        from mind_seed.schema import canonical_bytes as _cb

        prior = PriorSpec(**rt.future["prior"])
        model = prior.base
        journal = rt.future["journal"]
        history_events = rt.core._history_view()

        entries = []
        for index, entry in enumerate(journal):
            answer = entry["answer"]
            h = {"events": history_events[:entry["prefix"]], "causal": journal[:index]}
            dist = _kernel(model, entry["request"], h)
            matched_mass = sum(
                Fraction(m) for m, a in dist if _cb(a) == _cb(answer))
            entries.append({
                "journal_index": index,
                "kind": entry["request"].get("kind"),
                "method": answer.get("method") if isinstance(answer, dict) else None,
                "matched_mass": str(matched_mass),
                "distribution_size": len(dist),
                "is_receive": (isinstance(answer, dict)
                               and answer.get("method") == "receive"),
            })

        # Two receive schedule entries must each have mass=1/4 (4-symbol alphabet).
        receive_masses = [e["matched_mass"] for e in entries
                          if e.get("is_receive")]
        assert len(receive_masses) == 2, \
            f"Expected 2 receives, got {len(receive_masses)}"
        for m in receive_masses:
            assert Fraction(m) == Fraction(1, 4), f"Receive mass {m} != 1/4"

        result = {
            "artifact": "1_consistency",
            "source_commit": source_commit,
            "status": "ok",
            "entries_checked": report["entries_checked"],
            "schedule_checked": report["schedule_checked"],
            "likelihood": report["likelihood"],
            "entries": entries,
            "receive_masses": receive_masses,
            "receive_mass_expected": "1/4",
            "note": ("Every journal entry (all kinds) has matched_mass > 0. "
                     "Two receive schedule entries each have mass=1/4. "
                     "Likelihood=1/16 for a normal problem with 4-symbol alphabet."),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "1_consistency.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Artifact 2: Cross-process recovery record
# ─────────────────────────────────────────────────────────────────────────────


def _fixture():
    work = PROJECT / 'work' / 'sequence_acceptance_fixtures'
    work.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix='acceptance_', dir=work)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())


def _restore(root):
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
    if not runtime.restore_latest():
        raise RuntimeError('Acceptance subject did not restore')
    return runtime


def _file_manifest(root):
    return {str(path.relative_to(root)): {
        'bytes': path.stat().st_size,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    } for path in sorted(root.rglob('*')) if path.is_file()}


def _teacher(root):
    path = root / 'sequence_teacher_progress.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def _snapshot(runtime, teacher):
    state = runtime.state_dict()
    return {
        'pid': os.getpid(), 'state_digest': runtime.state_digest(),
        'state_sha256': sha256_json(state), 'runtime': state,
        'teacher': copy.deepcopy(teacher), 'teacher_sha256': sha256_json(teacher),
        'remaining_budget': str(runtime.remaining_budget),
        'initial_budget': str(runtime.initial_budget),
        'cursor': runtime.core.search_cursor, 'goal_digest': runtime.goal.digest,
        'goal_epoch': copy.deepcopy(runtime.goal_epoch),
        'rewrite_status': copy.deepcopy(runtime.rewrite_status),
        'pending_effect': copy.deepcopy(runtime.pending_effect),
        'prior_events': [e['payload'] for e in runtime.core.all_events() if e.get('type') == 'prior'],
    }


def _semantic_match(point, runtime, teacher, problem_index):
    current = teacher.get('current') or {}
    if current.get('problem_index') != problem_index:
        return False
    auth = current.get('auth_request') or {}
    priors = [e['payload'] for e in runtime.core.all_events()
              if e.get('type') == 'prior'
              and e.get('payload', {}).get('request_id') == auth.get('request_id')]
    pending = runtime.pending_effect
    lesson = current.get('lesson_id')
    records = [r for r in runtime.records.values() if r.get('lesson_id') == lesson]
    search = current.get('search_request') or {}
    rs = runtime.rewrite_status or {}
    bound_search = bool(search) and rs.get('search_request_id') == search.get('request_id')
    if point == 'auth_before':
        return (all(k in current for k in ('run_id', 'lesson_id', 'x1', 'x2'))
                and all(k in auth for k in ('request_id', 'request_digest', 'goal', 'prior', 'quantum'))
                and not priors and current.get('auth_receipt') is None)
    if point == 'auth_after':
        return len(priors) == 1 and current.get('auth_receipt') is None
    if point == 'search_before':
        return bool(search) and current.get('search_receipt') is None and not bound_search
    if point == 'candidate_pending':
        return (bound_search and rs.get('status') == 'CANDIDATE_PENDING'
                and bool(rs.get('proposal')) and current.get('search_receipt') is None)
    if point == 'search_final':
        return (bound_search and rs.get('status') not in (None, 'CANDIDATE_PENDING')
                and current.get('search_receipt') is None)
    if point == 'first_action_prepared':
        return (pending is not None and pending.get('lesson_id') == lesson
                and 'result' not in pending and not records)
    if point == 'action_result':
        return (pending is not None and pending.get('lesson_id') == lesson
                and 'result' in pending and pending['id'] not in runtime.records)
    if point == 'feedback_committed':
        receipt = current.get('pending_receipt') or {}
        return (receipt.get('evaluation_id') in runtime.evaluations
                and not any(r.get('run_id') == current.get('run_id')
                            and r.get('problem_index') == problem_index
                            for r in teacher.get('problems', [])))
    return False


def _worker(config):
    """One worker implementation; observe only after real durable writes."""
    import scripts.teach as teach
    root, evidence = Path(config['root']), Path(config['evidence'])
    mode, point = config['mode'], config['point']
    before = _snapshot(_restore(root), _teacher(root))
    trace = []
    original_commit = SeedRuntime._commit
    original_save = teach._save_teacher_progress
    target_index = config.get('problem_index', 0)

    def observe(runtime, teacher, origin, budget_before=None, cursor_before=None,
                rewrite_before=None, added_records=None):
        current = teacher.get('current') or {}
        trace.append({
            'origin': origin, 'budget_before': budget_before,
            'budget_after': str(runtime.remaining_budget),
            'cursor_before': cursor_before, 'cursor_after': runtime.core.search_cursor,
            'state_digest': runtime.state_digest(), 'sequence': runtime.sequence,
            'step': runtime.core.step_index, 'goal_digest': runtime.goal.digest,
            'goal_epoch': copy.deepcopy(runtime.goal_epoch),
            'pending_id': (runtime.pending_effect or {}).get('id'),
            'pending_has_result': 'result' in (runtime.pending_effect or {}),
            'record_ids': list(runtime.records), 'evaluation_ids': list(runtime.evaluations),
            'execute_journal': [
                {'index': i, 'command_id': e['request'].get('command_id')}
                for i, e in enumerate((runtime.future or {}).get('journal', []))
                if e['request'].get('kind') == 'execute'],
            'rewrite_status': copy.deepcopy(runtime.rewrite_status),
            'rewrite_before': rewrite_before,
            'added_records': added_records or {},
            'current': copy.deepcopy(current),
        })
        if mode == 'crash' and _semantic_match(point, runtime, teacher, target_index):
            _write_json(evidence, {
                'source_commit': config['source_commit'], 'point': point,
                'semantic_hit': True, 'origin': origin, 'before': before,
                'crash': _snapshot(runtime, teacher), 'trace': trace,
            })
            os._exit(83)

    def commit(runtime, **kwargs):
        # Simulated runtimes share the class but never own the live store.
        live = (runtime.checkpoints is not None
                and runtime.checkpoints.root.resolve() == root.resolve())
        budget_before, cursor_before = str(runtime.remaining_budget), runtime.core.search_cursor
        rewrite_before = copy.deepcopy(runtime.rewrite_status)
        record_ids_before = set(runtime.records)
        result = original_commit(runtime, **kwargs)
        if live:
            added_records = {key: copy.deepcopy(runtime.records[key])
                             for key in set(runtime.records) - record_ids_before}
            observe(runtime, _teacher(root), 'runtime_commit', budget_before, cursor_before,
                    rewrite_before, added_records)
        return result

    def save(data, path):
        result = original_save(data, path)
        observe(_restore(root), _teacher(root), 'teacher_save')
        return result

    SeedRuntime._commit = commit
    teach._save_teacher_progress = save
    if mode == 'crash' and point == 'verify_fault':
        original_verify = teach._verify_model_journal_consistency

        def fault(runtime):
            original_verify(runtime)
            raise ValueError('acceptance injected journal verification fault')
        teach._verify_model_journal_consistency = fault
    args = dict(problems=config['problems'], budget=config['budget'], count=1,
                window=16, opportunities=9, run_id=config['run_id'])
    random.seed(41)
    try:
        result = teach.run_sequence(root, **args)
    except Exception as exc:
        if mode == 'crash' and point == 'verify_fault':
            report = json.loads((root / 'sequence_progress.json').read_text(encoding='utf-8'))
            snap = _snapshot(_restore(root), _teacher(root))
            hit = (report.get('status') == 'failed'
                   and report.get('problems_completed') == 0
                   and bool((snap['teacher'].get('current') or {}).get('pending_receipt')))
            _write_json(evidence, {'source_commit': config['source_commit'], 'point': point,
                                  'semantic_hit': hit, 'error': str(exc), 'report': report,
                                  'before': before, 'crash': snap, 'trace': trace})
            os._exit(83)
        raise
    runtime, teacher = _restore(root), _teacher(root)
    after = _snapshot(runtime, teacher)
    support = teach._verify_model_journal_consistency(runtime)
    replay = None
    if mode == 'recover' and result.get('status') == 'completed':
        result2 = teach.run_sequence(root, **args)
        replay = {
            'result_equal': canonical_bytes(result2) == canonical_bytes(result),
            'runtime_unchanged': _restore(root).state_digest() == after['state_digest'],
            'teacher_unchanged': sha256_json(_teacher(root)) == after['teacher_sha256'],
        }
    _write_json(evidence, {'source_commit': config['source_commit'], 'point': point,
                          'semantic_hit': False, 'before': before, 'after': after,
                          'result': result, 'journal_support': support,
                          'completed_replay': replay, 'trace': trace})
    return 0


def _run_worker(root, out_dir, *, point, mode, run_id, source_commit,
                budget=0, problems=1, problem_index=0):
    evidence = out_dir / f'{mode}.json'
    config = {'root': str(root), 'evidence': str(evidence), 'point': point,
              'mode': mode, 'run_id': run_id, 'source_commit': source_commit,
              'budget': budget, 'problems': problems, 'problem_index': problem_index}
    config_path = out_dir / f'{mode}_config.json'
    _write_json(config_path, config)
    with (out_dir / f'{mode}.log').open('x', encoding='utf-8') as log:
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               '--worker', str(config_path)], cwd=PROJECT,
                              stdout=log, stderr=subprocess.STDOUT)
    data = json.loads(evidence.read_text(encoding='utf-8')) if evidence.exists() else None
    return proc.returncode, data


def _restore_comparison(crash, recovery):
    expected = copy.deepcopy(crash['crash']['runtime'])
    normalized = expected.get('pending_effect') is not None and not expected.get('halted')
    if normalized:
        expected['halted'] = 'external outcome unresolved after recovery'
    return {
        'raw_equal': canonical_bytes(crash['crash']['runtime']) == canonical_bytes(recovery['before']['runtime']),
        'halted_normalized': normalized,
        'expected_halted': expected.get('halted'),
        'actual_halted': recovery['before']['runtime'].get('halted'),
        'expected_state_sha256': sha256_json(expected),
        'actual_state_sha256': recovery['before']['state_sha256'],
        'exact_after_documented_normalization': canonical_bytes(expected) == canonical_bytes(recovery['before']['runtime']),
    }


def _assert_recovery(crash, recovery, *, point, problems, budget):
    checks = {}
    a, b = crash['crash'], recovery['after']
    current, result, state = a['teacher']['current'], recovery['result'], b['runtime']
    auth = current['auth_request']
    checks['independent_processes'] = a['pid'] != b['pid']
    checks['exact_restore'] = _restore_comparison(crash, recovery)['exact_after_documented_normalization']
    checks['teacher_exact_restore'] = recovery['before']['teacher_sha256'] == a['teacher_sha256']
    checks['journal_supported'] = recovery['journal_support'].get('status') == 'ok'
    checks['initial_budget_once'] = (_num(b['initial_budget'])
                                     == _num(crash['before']['initial_budget']) + budget)
    rows = [r for r in result.get('rows', []) if r.get('run_id') == current['run_id']]
    all_trace = crash['trace'] + recovery['trace']
    bound = [t['current'] for t in all_trace if
             t.get('current', {}).get('auth_request', {}).get('request_id') == auth['request_id']]
    auth_receipts = [c['auth_receipt'] for c in bound if c.get('auth_receipt')]
    checks['request_preserved'] = bool(bound) and all(c['auth_request'] == auth for c in bound)
    checks['draws_preserved'] = bool(bound) and all(
        (c['lesson_id'], c['x1'], c['x2']) == (current['lesson_id'], current['x1'], current['x2'])
        for c in bound)
    checks['auth_receipt_bound'] = bool(auth_receipts) and all(
        r['request_digest'] == auth['request_digest']
        and r['goal_digest'] == GoalSpec(**auth['goal']).digest
        and r['prior_digest'] == PriorSpec(**auth['prior']).digest for r in auth_receipts)
    priors = [p for p in b['prior_events'] if p.get('request_id') == auth['request_id']]
    checks['one_authorization'] = len(priors) == 1
    checks['receipt_matches_durable_prior'] = len(priors) == 1 and bool(auth_receipts) and all(
        all(r.get(key) == priors[0].get(key) for key in (
            'request_id', 'request_digest', 'goal_digest', 'goal_epoch',
            'prior_digest', 'quantum_digest', 'anchor', 'anchor_digest'))
        for r in auth_receipts)
    if current.get('auth_receipt'):
        checks['goal_epoch_preserved'] = all(
            r['goal_epoch'] == current['auth_receipt']['goal_epoch'] for r in auth_receipts)
    sr = current.get('search_request')
    if sr:
        checks['search_request_preserved'] = all(c.get('search_request') == sr
                                                 for c in bound if c.get('search_request') is not None)
    search_receipts = [c['search_receipt'] for c in bound if c.get('search_receipt')]
    rs = a.get('rewrite_status') or {}
    if point in ('candidate_pending', 'search_final'):
        checks['candidate_reused'] = bool(search_receipts) and all(
            r.get('candidate_digest') == rs.get('candidate_digest')
            and r.get('cursor_after_generation') == rs.get('cursor_after_generation')
            and r.get('generation_cost') == rs.get('generation_cost')
            for r in search_receipts)
        checks['no_regeneration'] = all(t['cursor_before'] == t['cursor_after']
                                       for t in recovery['trace'] if t['origin'] == 'runtime_commit')
    if point == 'search_final':
        checks['final_search_reused'] = bool(search_receipts) and all(
            all(r.get(k) == v for k, v in rs.items()) for r in search_receipts)
    if point == 'first_action_prepared':
        checks['paused_unknown'] = result.get('status') == 'paused' and result.get('stop_reason') == 'unresolved_pending'
        checks['zero_completed'] = result.get('problems_completed') == 0
        checks['pending_preserved'] = b['pending_effect'] == a['pending_effect']
        checks['no_actions_or_evaluations'] = (state['records'] == a['runtime']['records']
                                               and state['evaluations'] == a['runtime']['evaluations'])
        checks['organ_exactly_unchanged'] = state['organ'] == a['runtime']['organ']
        checks['no_extra_debit'] = b['remaining_budget'] == a['remaining_budget']
        checks['no_regeneration'] = b['cursor'] == a['cursor']
    else:
        checks['completed'] = result.get('status') == 'completed' and len(rows) == problems
        checks['teacher_completed'] = (b['teacher'].get('current') is None
                                        and b['teacher']['runs'][current['run_id']]['status'] == 'completed')
        checks['completed_replay_noop'] = bool(recovery.get('completed_replay')) and all(recovery['completed_replay'].values())
        checks['four_commands_one_eval_each'] = len(rows) == problems and all(
            len(r['command_ids']) == len(set(r['command_ids'])) == 4
            and r['evaluation_id'] in state['evaluations']
            and state['evaluations'][r['evaluation_id']]['command_ids'] == r['command_ids']
            and all(state['records'][cid]['evaluation'] == r['evaluation_id']
                    for cid in r['command_ids']) for r in rows)
        checks['no_duplicate_actions'] = len(state['records']) == 4 * problems
        checks['no_duplicate_evaluations'] = len(state['evaluations']) == problems
        if point == 'action_result':
            pending = a['pending_effect']
            record = state['records'].get(pending['id'], {})
            checks['pending_command_settled_once'] = pending['id'] in rows[0]['command_ids']
            additions = [t['added_records'][pending['id']] for t in recovery['trace']
                         if pending['id'] in t.get('added_records', {})]
            checks['durable_result_reused'] = len(additions) == 1 and all(
                additions[0].get(key) == expected for key, expected in {
                    'result': pending['result'], 'context': pending['context'],
                    'step': pending['staged']['step_index'], 'goal_digest': pending['goal_digest'],
                    'goal_epoch': pending['goal_epoch'], 'lesson_id': pending['lesson_id'],
                }.items())
            transition = {'inputs': pending['context']['observations'],
                          'actions': pending['context']['actions'], 'outputs': pending['result']}
            checks['compacted_evidence_bound'] = (record.get('context_digest') == sha256_json(pending['context'])
                                                   and record.get('transition_digest') == sha256_json(transition)
                                                   and record.get('step') == pending['staged']['step_index'])
        if point in ('feedback_committed', 'verify_fault'):
            eid = current['pending_receipt']['evaluation_id']
            checks['evaluation_exactly_reused'] = state['evaluations'].get(eid) == a['runtime']['evaluations'].get(eid)
            checks['no_extra_debit'] = b['remaining_budget'] == a['remaining_budget']
            checks['runtime_exactly_unchanged'] = b['state_sha256'] == a['state_sha256']
    grant_id = f"sequence/{current['run_id']}/grant"
    checks['grant_once'] = ((grant_id in state['grants'] and _num(state['grants'][grant_id]['amount']) == budget)
                           if budget else grant_id not in state['grants'])
    previous_ids = set(crash['before']['runtime']['records'])
    previous_evaluations = set(crash['before']['runtime']['evaluations'])
    debit_checks = []
    executions, generations, certification_checks, charge_checks = {}, {}, [], []
    for t in all_trace:
        for e in t['execute_journal']:
            executions[(sha256_json(t['goal_epoch']), e['index'])] = e['command_id']
        status = t.get('rewrite_status') or {}
        prior_status = t.get('rewrite_before') or {}
        if (t['origin'] == 'runtime_commit'
                and prior_status.get('status') == 'CANDIDATE_PENDING'
                and status.get('status') != 'CANDIDATE_PENDING'):
            expected_cost = status.get('certification_cost')
            certification_checks.append(
                _num(t['budget_before']) - _num(t['budget_after'])
                == _num(expected_cost if expected_cost is not None else 0))
        if (t['origin'] == 'runtime_commit'
                and t['cursor_before'] != t['cursor_after']):
            sid = status.get('search_request_id')
            generations.setdefault(sid, []).append({
                'cost': str(_num(t['budget_before']) - _num(t['budget_after'])),
                'expected': status.get('generation_cost'),
                'cursor_before': t['cursor_before'], 'cursor_after': t['cursor_after']})
        ids = set(t['record_ids'])
        evaluation_ids = set(t['evaluation_ids'])
        if t['origin'] == 'runtime_commit':
            debit = _num(t['budget_before']) - _num(t['budget_after'])
            new_commands = len(ids - previous_ids)
            new_evaluations = evaluation_ids - previous_evaluations
            generation = t['cursor_before'] != t['cursor_after']
            certified = (prior_status.get('status') == 'CANDIDATE_PENDING'
                         and status.get('status') != 'CANDIDATE_PENDING')
            expected_debit = (new_commands * (
                _num(state['core']['config']['tick_cost'])
                + len(state['capability']['action_limits'])
                * _num(state['core']['config']['action_cost'])))
            expected_debit += sum(len(state['evaluations'][eid]['command_ids'])
                                  * _num(state['core']['config']['tick_cost'])
                                  for eid in new_evaluations)
            if generation:
                expected_debit += _num(status.get('generation_cost') or 0)
            if certified:
                expected_debit += _num(status.get('certification_cost') or 0)
            if debit >= 0:
                charge_checks.append(debit == expected_debit)
        if ids - previous_ids:
            debit_checks.append(t['origin'] == 'runtime_commit' and
                                _num(t['budget_before']) - _num(t['budget_after'])
                                == (_num(state['core']['config']['tick_cost'])
                                    + len(state['capability']['action_limits'])
                                    * _num(state['core']['config']['action_cost'])))
        previous_ids = ids
        previous_evaluations = evaluation_ids
    checks['actions_debited_once'] = all(debit_checks) and len(debit_checks) == 4 * len(rows)
    executed_ids = list(executions.values())
    checks['organ_executed_once'] = (len(executed_ids) == len(set(executed_ids))
                                     == 4 * len(rows))
    checks['generation_debited_once'] = bool(generations) and all(
        sid is not None and len(items) == 1
        and items[0]['expected'] is not None
        and _num(items[0]['cost']) == _num(items[0]['expected'])
        for sid, items in generations.items())
    checks['certification_debit_matches_receipt'] = bool(certification_checks) and all(certification_checks)
    checks['no_unexplained_or_duplicate_debits'] = bool(charge_checks) and all(charge_checks)
    return checks


def artifact_2_recovery(out_dir, source_commit):
    scenarios = []
    points = ('auth_before', 'auth_after', 'search_before', 'candidate_pending',
              'search_final', 'first_action_prepared', 'action_result',
              'feedback_committed', 'verify_fault')
    for name in (*points, 'batch_second_auth_before'):
        print(f'      recovery: {name}', flush=True)
        directory = out_dir / 'recovery' / name
        directory.mkdir(parents=True, exist_ok=False)
        point = 'auth_before' if name == 'batch_second_auth_before' else name
        budget, problems, index = (8192, 2, 1) if name == 'batch_second_auth_before' else (0, 1, 0)
        entry = {'name': name, 'point': point, 'source_commit': source_commit, 'pass': False}
        try:
            with _fixture() as td:
                root = Path(td)
                runtime = _seq_subject(root)
                if point == 'auth_before' and index == 0:
                    authorize_sequence_course(runtime, (65, 66, 67, 68), count=1,
                                              window=16, opportunities=9,
                                              run_id='acceptance.old.valid')
                    from mind_seed.future import posterior_bounds
                    entry['old_course_support'] = posterior_bounds(runtime)
                    assert entry['old_course_support']['status'] == 'VALID'
                    assert runtime.core.search_cursor == 0
                run_id = f'acceptance.{name}.{uuid.uuid4().hex}'
                kw = dict(point=point, run_id=run_id, source_commit=source_commit,
                          budget=budget, problems=problems, problem_index=index)
                code, crash = _run_worker(root, directory, mode='crash', **kw)
                entry.update(crash_exit_code=code, crash_evidence=str(directory / 'crash.json'))
                assert code == 83 and crash is not None and crash['semantic_hit'], 'requested durable semantic breakpoint was not hit'
                code2, recovery = _run_worker(root, directory, mode='recover', **kw)
                entry.update(recovery_exit_code=code2, recovery_evidence=str(directory / 'recover.json'))
                assert code2 == 0 and recovery is not None, 'recovery subprocess failed'
                checks = _assert_recovery(crash, recovery, point=point, problems=problems, budget=budget)
                entry.update(checks=checks, crash_pid=crash['crash']['pid'], recovery_pid=recovery['after']['pid'],
                             restore_comparison=_restore_comparison(crash, recovery),
                             budget_before=crash['crash']['remaining_budget'], budget_after=recovery['after']['remaining_budget'],
                             cursor_before=crash['crash']['cursor'], cursor_after=recovery['after']['cursor'],
                             rows=recovery['result']['rows'], journal_support=recovery['journal_support'])
                archive = root / 'artifacts'
                if archive.is_dir():
                    shutil.copytree(archive, directory / 'artifacts')
                    entry['archive_manifest'] = _file_manifest(directory / 'artifacts')
                entry['pass'] = all(checks.values())
        except Exception as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
        scenarios.append(entry)
        print(f"      {name}: pass={entry['pass']} {entry.get('error', '')}", flush=True)
    result = {'artifact': '2_recovery', 'source_commit': source_commit,
              'scenarios': scenarios, 'required_semantic_points': list(points),
              'all_pass': len(scenarios) == 10 and all(s['pass'] for s in scenarios)}
    _write_json(out_dir / '2_recovery.json', result)
    return result

def artifact_3_resource_scoring(out_dir, source_commit):
    checks = []

    # 3a: grant=0 must not add any resource grant
    with _fixture() as td:
        root = Path(td)
        rt = _seq_subject(root)
        grants_before = dict(rt.grants)
        budget_before = rt.remaining_budget
        authorize_sequence_course(rt, (65, 66, 67, 68), count=1, window=16, opportunities=9)
        grants_after = dict(rt.grants)
        budget_after = rt.remaining_budget
        no_new_grant = grants_after == grants_before
        budget_not_increased = budget_after <= budget_before
        checks.append({
            "name": "no_implicit_grant_on_zero",
            "grants_before_count": len(grants_before),
            "grants_after_count": len(grants_after),
            "budget_before": str(budget_before),
            "budget_after": str(budget_after),
            "no_new_grant": no_new_grant,
            "budget_not_increased": budget_not_increased,
            "pass": no_new_grant and budget_not_increased,
        })

    # 3b–3d: sequence_score validation
    dummy_ctx = {
        "observations": {f"read.bit.{i}": 1.0 for i in range(8)} | {"read.present": 1.0},
        "actions": {f"write.bit.{i}": 1.0 for i in range(8)} | {"write.present": 1.0},
    }
    dummy_recall_ctx = {
        "observations": {f"read.bit.{i}": 1.0 for i in range(8)} | {"read.present": -1.0},
        "actions": {f"write.bit.{i}": 1.0 for i in range(8)} | {"write.present": 1.0},
    }
    for check_name, records_bad in [
        ("duplicate_command_ids_rejected", [
            {"command_id": "c1", "lesson_id": "seq.1", "step": 1, "context": dummy_ctx},
            {"command_id": "c1", "lesson_id": "seq.1", "step": 2, "context": dummy_ctx},
            {"command_id": "c3", "lesson_id": "seq.1", "step": 3, "context": dummy_recall_ctx},
            {"command_id": "c4", "lesson_id": "seq.1", "step": 4, "context": dummy_recall_ctx},
        ]),
        ("mixed_lessons_rejected", [
            {"command_id": "c1", "lesson_id": "seq.1", "step": 1, "context": dummy_ctx},
            {"command_id": "c2", "lesson_id": "seq.2", "step": 2, "context": dummy_ctx},
            {"command_id": "c3", "lesson_id": "seq.1", "step": 3, "context": dummy_recall_ctx},
            {"command_id": "c4", "lesson_id": "seq.1", "step": 4, "context": dummy_recall_ctx},
        ]),
        ("non_increasing_steps_rejected", [
            {"command_id": "c1", "lesson_id": "seq.1", "step": 1, "context": dummy_ctx},
            {"command_id": "c2", "lesson_id": "seq.1", "step": 1, "context": dummy_ctx},
            {"command_id": "c3", "lesson_id": "seq.1", "step": 3, "context": dummy_recall_ctx},
            {"command_id": "c4", "lesson_id": "seq.1", "step": 4, "context": dummy_recall_ctx},
        ]),
    ]:
        try:
            sequence_score(records_bad)
            rejected = False
        except ValueError:
            rejected = True
        checks.append({"name": check_name, "pass": rejected})

    all_pass = all(c["pass"] for c in checks)
    result_data = {
        "artifact": "3_resource_scoring",
        "source_commit": source_commit,
        "all_pass": all_pass,
        "checks": checks,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "3_resource_scoring.json").write_text(
        json.dumps(result_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return result_data


# ─────────────────────────────────────────────────────────────────────────────
# Artifact 4: Isolated copy single-problem receipt
# ─────────────────────────────────────────────────────────────────────────────

def artifact_4_receipt(out_dir, live_src, source_commit):
    import hashlib
    from mind_seed.schema import canonical_bytes as _cb

    with _fixture() as td:
        isolated = Path(td) / "isolated"
        shutil.copytree(str(live_src), str(isolated))

        rt0 = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=isolated)
        rt0.restore_latest()
        state0_digest = hashlib.sha256(_cb(rt0.state_dict())).hexdigest()

        random.seed(99)
        result = run_sequence(isolated, problems=1, budget=0, count=1,
                              window=16, opportunities=9,
                              run_id=f'acceptance.receipt.{uuid.uuid4().hex}')

        rt1 = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=isolated)
        rt1.restore_latest()
        state1_digest = hashlib.sha256(_cb(rt1.state_dict())).hexdigest()
        consistency = _verify_model_journal_consistency(rt1)
        from scripts.continuation_acceptance import parameter_projection, param_diff
        parameter_change = param_diff(parameter_projection(rt0.state_dict()),
                                      parameter_projection(rt1.state_dict()))

        row = [r for r in result['rows'] if r['run_id'] == result['run_id']][0]
        receipt = {
            "artifact": "4_receipt",
            "source_commit": source_commit,
            "live_src": str(live_src),
            "before": {
                "step": result["before"]["step"],
                "rewrite_count": result["before"]["rewrite_count"],
                "core_digest": result["before"]["core_digest"],
                "state_sha256": state0_digest,
            },
            "goal_digest": row["goal_digest"],
            "prior_digest": row["prior_digest"],
            "lesson_id": row["lesson_id"],
            "x1": row["x1"], "x2": row["x2"],
            "target_1": row["target_1"], "target_2": row["target_2"],
            "output_1": row["output_1"], "output_2": row["output_2"],
            "first_correct": row["first_correct"],
            "second_correct": row["second_correct"],
            "score": row["score"],
            "exact": row["exact"],
            "command_ids": row["command_ids"],
            "evaluation_id": row["evaluation_id"],
            "recall1_write_bit0": row.get("recall1_write_bit0"),
            "recall2_write_bit0": row.get("recall2_write_bit0"),
            "after": result["after"],
            "after_state_sha256": state1_digest,
            "journal_consistency": consistency,
            'parameter_change': parameter_change,
            "pass": (result["problems_completed"] == 1
                     and row["settled"]
                     and consistency["status"] == "ok"),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "4_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    return receipt


# ─────────────────────────────────────────────────────────────────────────────
# Artifact 5: 16-combination controlled traversal
# ─────────────────────────────────────────────────────────────────────────────

def artifact_5_diagnostic(out_dir, live_src, source_commit):
    with _fixture() as td:
        isolated = Path(td) / "isolated"
        shutil.copytree(str(live_src), str(isolated))

        organ = CharacterOrgan()
        runtime = SeedRuntime.local(SeedCore(), organ, checkpoint_dir=isolated)
        runtime.restore_latest()
        runtime._ready()
        from mind_seed.future import posterior_bounds
        assert posterior_bounds(runtime)["status"] == "VALID"

        alphabet = (65, 66, 67, 68)
        combinations = [(x1, x2) for x1 in alphabet for x2 in alphabet]

        results = []
        for combo_idx, (x1, x2) in enumerate(combinations):
            authorize_sequence_course(runtime, alphabet, count=1, window=16, opportunities=9)
            runtime.search_once()

            lesson_id = f"seq.{runtime.core.step_index + 1}"
            runtime.receive(payload=[x1], lesson_id=lesson_id, authority="owner")
            runtime.tick()
            runtime.receive(payload=[x2], lesson_id=lesson_id, authority="owner")
            runtime.tick()
            t3 = runtime.tick()
            t4 = runtime.tick()

            act3 = runtime.records[t3["command_id"]]["context"]["actions"]
            act4 = runtime.records[t4["command_id"]]["context"]["actions"]
            out1 = _decode_byte(act3, "write")
            out2 = _decode_byte(act4, "write")
            first_correct = int(out1 is not None and out1 == x1)
            second_correct = int(out2 is not None and out2 == x2)
            score = first_correct + second_correct - 1

            eval_id = f"evaluation.{runtime.core.step_index}"
            runtime.feedback(evaluation_id=eval_id, lesson_id=lesson_id,
                             value=float(score), authority="owner", search=False)
            support = _verify_model_journal_consistency(runtime)
            assert support['status'] == 'ok'
            results.append({
                "combo_idx": combo_idx, "x1": x1, "x2": x2, "lesson_id": lesson_id,
                "out1": out1, "out2": out2,
                "first_correct": first_correct, "second_correct": second_correct,
                "score": score,
                "t3_write_present": act3.get("write.present", -1.0),
                "t4_write_present": act4.get("write.present", -1.0),
                "t3_write_bit0": act3.get("write.bit.0", -1.0),
                "t4_write_bit0": act4.get("write.bit.0", -1.0),
                'journal_support': support,
            })

    recall_absent = sum(1 for r in results
                        if r["t3_write_present"] <= 0 and r["t4_write_present"] <= 0)
    exact = sum(1 for r in results if r["score"] == 1)
    first_correct_count = sum(1 for r in results if r["first_correct"])
    all_outputs = [v for r in results for v in (r["out1"], r["out2"]) if v is not None]
    even_count = sum(1 for v in all_outputs if v % 2 == 0)

    diag = {
        "artifact": "5_diagnostic",
        "source_commit": source_commit,
        "kind": "controlled_traversal_16_combinations",
        "note": ("Continuous learning trajectory — each problem's feedback updates "
                 "the Core before the next. NOT a fixed-point capability measurement."),
        "summary": {
            "recall_pairs_both_absent": recall_absent,
            "exact_both_correct": exact,
            "first_position_correct": first_correct_count,
            "total_outputs_emitted": len(all_outputs),
            "even_outputs": even_count,
            "odd_outputs": len(all_outputs) - even_count,
        },
        "results": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "5_diagnostic.json").write_text(
        json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    return diag


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live-src', type=Path, default=PROJECT / 'work' / 'character_subject')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return _worker(json.loads(args.worker.read_text(encoding='utf-8')))
    source_commit = _source_commit()
    acceptance_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:12]
    out_dir = PROJECT / 'work' / 'sequence_acceptance' / source_commit[:12] / acceptance_id
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f'[acceptance] commit={source_commit}', flush=True)
    print(f'[acceptance] output={out_dir}', flush=True)
    live_src = args.live_src.resolve()
    source_exists = live_src.is_dir() and any(live_src.glob('checkpoint_*.json'))
    source_before = _file_manifest(live_src) if source_exists else None
    failures, artifacts = [], {}
    jobs = [
        ('1_consistency', lambda: artifact_1_consistency(out_dir, source_commit)),
        ('2_recovery', lambda: artifact_2_recovery(out_dir, source_commit)),
        ('3_resource_scoring', lambda: artifact_3_resource_scoring(out_dir, source_commit)),
        ('4_receipt', lambda: artifact_4_receipt(out_dir, live_src, source_commit)),
        ('5_diagnostic', lambda: artifact_5_diagnostic(out_dir, live_src, source_commit)),
    ]
    for name, run in jobs:
        print(f'[acceptance] {name} ...', flush=True)
        try:
            if name in ('4_receipt', '5_diagnostic') and not source_exists:
                raise RuntimeError('Required formal source checkpoint is missing')
            result = run()
            passed = result.get('all_pass', result.get('pass', result.get('status', 'ok') == 'ok'))
            if name == '5_diagnostic':
                passed = len(result.get('results', [])) == 16
            if not passed:
                failures.append(f'{name}: required checks failed')
            artifacts[name] = {'pass': bool(passed), 'path': str(out_dir / (name + '.json'))}
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            failures.append(f'{name}: {error}')
            artifacts[name] = {'pass': False, 'error': error}
            path = out_dir / (name + '.json')
            if not path.exists():
                _write_json(path, {'artifact': name, 'source_commit': source_commit,
                                   'status': 'failed', 'pass': False, 'error': error})
        print(f'[acceptance] {name}: {artifacts[name]}', flush=True)
    source_after = _file_manifest(live_src) if source_exists else None
    source_unchanged = source_exists and source_before == source_after
    if not source_unchanged:
        failures.append('Formal source missing or complete file manifest changed')
    try:
        if _source_commit() != source_commit:
            failures.append('Source commit changed during acceptance')
    except RuntimeError as exc:
        failures.append(str(exc))
    summary = {'source_commit': source_commit, 'acceptance_id': acceptance_id,
               'status': 'failed' if failures else 'passed', 'artifacts': artifacts,
               'failures': failures, 'formal_source': str(live_src),
               'formal_source_unchanged': source_unchanged,
               'formal_source_manifest_before': source_before,
               'formal_source_manifest_after': source_after,
               'scope': 'Infrastructure recovery and bounded learning diagnostics; no 通用智能 or capability claim.'}
    _write_json(out_dir / 'summary.json', summary)
    (out_dir / 'source_commit.txt').write_text(source_commit + chr(10), encoding='utf-8')
    print(json.dumps({'status': summary['status'], 'failures': failures,
                      'output': str(out_dir)}, ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
