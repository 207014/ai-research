"""Bounded wrapper recovery checks using disposable project-work subjects."""
import copy
import json
import tempfile
from pathlib import Path

import pytest

from mind_seed import CharacterOrgan, CoreConfig, GoalSpec, SeedCore, SeedRuntime
from scripts import sequence_formal as formal


@pytest.fixture
def subject():
    base = formal.PROJECT / 'work' / 'sequence_formal_wrapper_tests'
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as directory:
        root = Path(directory) / 'subject'
        runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
                                    CharacterOrgan(), checkpoint_dir=root, budget=10000)
        runtime.set_goal(GoalSpec.feedback(), authority='owner')
        runtime.save_checkpoint()
        yield root, Path(directory) / 'evidence'


def test_completed_replay_after_new_batch_preserves_original_and_process_receipt(subject, monkeypatch):
    root, evidence = subject
    first = evidence / 'first'
    formal.run_batch(root, first, run_id='first', problems=1)
    second = evidence / 'second'
    formal.run_batch(root, second, run_id='second', problems=1,
                     expected_before_state_path=first / 'after_state.json')
    before_bytes = (first / 'before_state.json').read_bytes()
    result_bytes = (first / 'result.json').read_bytes()
    live = formal._restore(root)
    monkeypatch.setattr(formal, 'run_sequence', lambda *a, **k: pytest.fail('completed retry executed teacher'))
    report = formal.run_batch(root, first, run_id='first', problems=1)
    assert report['entry_mode'] == 'completed' and report['checks_passed']
    assert report['original_after_sha256'] != report['observed_current_sha256']
    assert report['recovery']['equal'] and report['recovery']['parent_pid'] != report['recovery']['child_pid']
    assert formal._restore(root) == live
    assert (first / 'before_state.json').read_bytes() == before_bytes
    assert (first / 'result.json').read_bytes() == result_bytes
    report2 = formal.run_batch(root, second, run_id='second', problems=1,
                              expected_before_state_path=first / 'after_state.json')
    assert report2['checks_passed']


def test_interrupted_resume_keeps_original_before(subject, monkeypatch):
    root, evidence = subject
    original = SeedRuntime._commit
    interrupted = []

    def commit(runtime, **kwargs):
        result = original(runtime, **kwargs)
        if (runtime.checkpoints is not None and runtime.checkpoints.root.resolve() == root.resolve()
                and len(runtime.records) == 1 and not interrupted):
            interrupted.append(True)
            raise KeyboardInterrupt('wrapper test after durable first action')
        return result
    monkeypatch.setattr(SeedRuntime, '_commit', commit)
    with pytest.raises(KeyboardInterrupt):
        formal.run_batch(root, evidence, run_id='resume', problems=1)
    before = (evidence / 'before_state.json').read_bytes()
    assert formal._restore(root)['core']['step_index'] == 1
    monkeypatch.setattr(SeedRuntime, '_commit', original)
    report = formal.run_batch(root, evidence, run_id='resume', problems=1)
    assert report['entry_mode'] == 'resume' and report['checks_passed']
    assert (evidence / 'before_state.json').read_bytes() == before
    assert len(formal._restore(root)['records']) == 4
    assert len(formal._restore(root)['evaluations']) == 1


def test_missing_original_before_is_not_reconstructed(subject):
    root, evidence = subject
    formal.run_batch(root, evidence, run_id='missing', problems=1)
    (evidence / 'before_state.json').unlink()
    with pytest.raises(RuntimeError, match='before evidence missing'):
        formal.run_batch(root, evidence, run_id='missing', problems=1)
    assert not (evidence / 'before_state.json').exists()


def test_missing_historical_after_returns_stable_result_without_fabricating(subject, monkeypatch):
    root, evidence = subject
    formal.run_batch(root, evidence, run_id='missing', problems=1)
    result = (evidence / 'result.json').read_bytes()
    (evidence / 'after_state.json').unlink()
    monkeypatch.setattr(formal, 'run_sequence', lambda *a, **k: pytest.fail('completed retry executed teacher'))
    report = formal.run_batch(root, evidence, run_id='missing', problems=1)
    assert report['status'] == 'completed'
    assert report['evidence_status'] == 'historical_after_missing'
    assert report['parameter_change']['status'] == 'unavailable'
    assert not (evidence / 'after_state.json').exists()
    assert (evidence / 'result.json').read_bytes() == result


def test_binding_mismatch_rejected_before_teacher_execution(subject, monkeypatch):
    root, evidence = subject
    formal.run_batch(root, evidence, run_id='bound', problems=1)
    monkeypatch.setattr(formal, 'run_sequence', lambda *a, **k: pytest.fail('invalid binding executed teacher'))
    with pytest.raises(RuntimeError, match='request differs'):
        formal.run_batch(root, evidence, run_id='bound', problems=2)
    with pytest.raises(RuntimeError, match='preceding batch endpoint'):
        formal.run_batch(root, evidence, run_id='bound', problems=1,
                         expected_before_state_path=evidence / 'after_state.json')
    before = formal._load(evidence / 'before_state.json')
    before['remaining_budget'] = '7'
    (evidence / 'before_state.json').write_text(json.dumps(before), encoding='utf-8')
    with pytest.raises(RuntimeError, match='does not bind teacher'):
        formal.run_batch(root, evidence, run_id='bound', problems=1)


def test_completion_checks_require_real_evaluation_order_and_fields(subject):
    root, evidence = subject
    formal.run_batch(root, evidence, run_id='checks', problems=1)
    before, after = formal._load(evidence / 'before_state.json'), formal._load(evidence / 'after_state.json')
    result = formal._load(evidence / 'result.json')
    teacher, _ = formal._build_teacher_progress(root)
    bad = copy.deepcopy(after)
    bad['evaluations'][result['rows'][0]['evaluation_id']]['value'] = 1.5
    with pytest.raises(RuntimeError, match='Actual evaluation'):
        formal._verify_batch(before, bad, result, teacher, 'checks', 1)
    bad = copy.deepcopy(after)
    bad['evaluations'][result['rows'][0]['evaluation_id']]['command_ids'].reverse()
    with pytest.raises(RuntimeError, match='Actual evaluation'):
        formal._verify_batch(before, bad, result, teacher, 'checks', 1)
    bad = copy.deepcopy(result)
    del bad['rows'][0]['score']
    with pytest.raises(RuntimeError, match='stable teacher'):
        formal._verify_batch(before, after, bad, teacher, 'checks', 1)
    bad = copy.deepcopy(after)
    bad['sequence'] += 1
    with pytest.raises(RuntimeError, match='sequence'):
        formal._verify_batch(before, bad, result, teacher, 'checks', 1)
    bad_teacher = copy.deepcopy(teacher)
    bad_teacher['current'] = {'run_id': 'checks'}
    with pytest.raises(RuntimeError, match='unfinished current'):
        formal._verify_batch(before, after, result, bad_teacher, 'checks', 1)
    bad_teacher['active_run_id'] = 'another_unfinished_batch'
    assert formal._verify_batch(before, after, result, bad_teacher, 'checks', 1)['run_id'] == 'checks'


def test_known_first_start_conflicts_never_write_batch_start(subject, monkeypatch):
    root, evidence = subject
    monkeypatch.setattr(formal, 'run_sequence', lambda *a, **k: pytest.fail('known conflict executed teacher'))
    teacher = {'runs': {'unfinished': {'status': 'paused'}}, 'active_run_id': 'unfinished', 'current': None}
    monkeypatch.setattr(formal, '_build_teacher_progress', lambda root: (teacher, None))
    with pytest.raises(RuntimeError, match='unfinished teacher batch'):
        formal.run_batch(root, evidence, run_id='new', problems=1)
    assert not (evidence / 'before_state.json').exists()
    teacher['runs'] = {}
    formal._save_original(evidence / 'result.json', {'run_id': 'wrong'})
    with pytest.raises(RuntimeError, match='Existing result file'):
        formal.run_batch(root, evidence, run_id='new', problems=1)
    assert not (evidence / 'before_state.json').exists()
