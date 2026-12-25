import json
import time
import functools
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.brain3_training_dashboard import Dashboard, Telemetry, DEFAULT_LOG, RUN_ID, LANGUAGE_GROUPS
from tools.brain3_training_dashboard import CleanRuler, Trace, RECENT_STEP_ROWS
from tools.clean_ruler_history import READING_SCHEMA


def _has_display() -> bool:
    """Whether a Tk interpreter can actually be created here.

    The dashboard is a desktop window, so these tests need one.  The training box
    is headless, and there they failed with `no display name and no $DISPLAY` --
    five permanent failures that are not a defect in anything and that would hide
    a real one.  Skip is the honest answer: the code under test is identical, only
    the screen is missing.
    """
    if sys.platform == 'win32' or os.name == 'nt':
        return True
    if os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'):
        return True
    try:
        import tkinter
        tkinter.Tk()
    except Exception:
        return False
    return True


requires_display = pytest.mark.skipif(
    not _has_display(),
    reason="headless: the training dashboard is a Tk window and there is no display",
)


def isolated_tk(function):
    """Exercise one Tk interpreter per process, matching the real launcher.

    Windows Tcl package globals are unreliable across repeated Tk creation /
    destruction in one pytest process; this also isolates history children.
    """
    @functools.wraps(function)
    def run(*args, **kwargs):
        if os.environ.get('BRAIN3_TEST_TK_CHILD') == '1':
            return function(*args, **kwargs)
        bound = inspect.signature(function).bind(*args, **kwargs)
        payload = {key: {'value':str(value), 'path':isinstance(value, Path)}
                   for key,value in bound.arguments.items()}
        source = ('import runpy,json;from pathlib import Path;'
                  'p=json.loads(' + repr(json.dumps(payload)) + ');'
                  'kw={k:Path(v["value"]) if v["path"] else v["value"] for k,v in p.items()};'
                  'm=runpy.run_path(' + repr(str(Path(__file__).resolve())) + ');'
                  'm[' + repr(function.__name__) + '](**kw)')
        result = subprocess.run([sys.executable, '-B', '-c', source],
            env=dict(os.environ, BRAIN3_TEST_TK_CHILD='1', PYTHONUTF8='1',
                     PYTHONIOENCODING='utf-8'), capture_output=True,
            text=True, encoding='utf-8', errors='replace', timeout=60)
        assert result.returncode == 0, (result.stdout or '') + (result.stderr or '')
    return run


def test_compact_history_preserves_extrema_and_rollback():
    trace = Trace()
    for i in range(100000):
        trace.append((i, 9000. if i == 55555 else float(i % 7)))
    overview = trace.screen_rows(0, 99999, 1000)
    assert (55555, 9000.) in overview
    assert len(overview) < 1010
    assert trace.screen_rows(55550, 55560, 1000) == trace[55550:55561]
    assert len(trace.values)*trace.values.itemsize < 1700000
    del trace[60000:]
    trace.append((60000, 123.))
    assert len(trace) == 60001 and trace[-1] == (60000, 123.)
    assert (55555, 9000.) in trace.screen_rows(0, 60000, 1000)


def test_health_rejects_stale_remote_pid_and_uses_birth_validation(tmp_path):
    from collections import deque
    from tools.brain3_training_dashboard import Tail
    log = tmp_path/'training.jsonl';log.write_text('')
    # Health projection is independent of a Tk interpreter and chart widgets.
    ui = Dashboard.__new__(Dashboard)
    ui.log_path, ui.tail, ui._pending_rows = log, Tail(log), deque()
    ui.data, ui.course = Telemetry(), {}
    ui.last_process_scan, ui.training_pid, ui.remote_snapshot = 0., None, None
    remote = tmp_path/'remote_status.json'
    remote.write_text(json.dumps({'active': True, 'training_pid': 123,
                                  'updated_unix': time.time()-60}))
    ui._scan_training_process()
    assert ui.training_pid is None and ui._health_state()[0] == 'stale'
    remote.write_text(json.dumps({'active': False, 'training_pid': None,
                                  'updated_unix': time.time()}))
    ui.last_process_scan = 0;ui._scan_training_process()
    assert ui.training_pid is None and ui._health_state()[0] == 'stopped'
    ui.birth_development = {'ppl': {'language': 321., '2': 123.},
                            'competency_ppl': {'chinese_core': 111.}}
    assert ui._current_validation()['_birth']
    assert ui._current_validation()['ppl']['language'] == 321.
    ui.remote_snapshot = {'updated_unix': time.time()};ui.training_pid = 123
    ui.data.ingest({'run': RUN_ID, 'event': 'step', 'mode': 'language',
                    'global_step': 1, 'loss': float('nan'), 'unix': time.time()})
    assert ui._health_state()[0] == 'nonfinite'


def test_recent_payloads_bounded_while_complete_chart_history_remains():
    model = Telemetry()
    for i in range(RECENT_STEP_ROWS+100):
        model.ingest({'run': RUN_ID, 'event': 'step', 'global_step': i,
                      'mode': 'language', 'lr': 1e-6, 'loss': 4.})
    assert len(model.steps) == RECENT_STEP_ROWS
    assert len(model.mode_steps['language']) == RECENT_STEP_ROWS
    assert model.step_count == RECENT_STEP_ROWS+100
    assert len(model.trace('loss_language')) == RECENT_STEP_ROWS+100


def replay(path=DEFAULT_LOG):
    model=Telemetry()
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            try: row=json.loads(line)
            except ValueError: continue
            model.ingest(row)
    return model


def test_real_clean_pretraining_log_contract():
    model=replay()
    assert model.last_step and model.last_step['global_step']>=282904
    assert model.last_by_mode['language'] and model.last_by_mode['reasoning']
    assert model.last_validation and model.last_validation['schema']=='brain3-training-telemetry/v1'
    assert model.last_validation['blocks']>0
    assert model.last_validation['tokens_per_block']==4096
    assert model.last_validation['blocks']%model.last_validation['domains']==0
    assert {'language','1','2'}<=set(model.last_validation['ppl'])
    assert {'language','1','2'}<=set(model.last_validation['mean_ce'])
    assert {k for k,_ in LANGUAGE_GROUPS} <= set(model.last_validation['competency_ppl'])
    assert model.last_checkpoint and model.last_checkpoint['global_step']<=model.last_step['global_step']
    assert model.last_pause
    status=model.last_pause['status']
    assert status in {'bounded_pause','user_pause','resource_pause'} or status.endswith('_guard_pause')
    assert model.bad_rows==0


def test_monitor_accepts_only_current_lineage_and_prunes_uncommitted_resume():
    model=Telemetry()
    assert not model.ingest({'run':'obsolete','event':'step','global_step':9,'mode':'language'})
    model.ingest({'run':RUN_ID,'event':'start','initial_step':100})
    for step in range(101,106):
        assert model.ingest({'run':RUN_ID,'event':'step','global_step':step,'mode':'language',
                             'cursor':step-100,'loss':4.0,'lr':1e-6})
    model.ingest({'run':RUN_ID,'event':'start','initial_step':103})
    assert [r['global_step'] for r in model.steps]==[101,102,103]
    assert model.ingest({'run':RUN_ID,'event':'step','global_step':104,'mode':'reasoning',
                         'cursor':4,'loss':3.0,'lr':1e-6,'reasoning_ticks':1})
    assert model.last_step['global_step']==104


def live_contract_fixture(tmp_path):
    """Copy the telemetry beside a locally consistent plan/corpus/receipt triple.

    The repository no longer carries the stale local corpus directories, so the
    UI contract test builds its own fixtures instead of depending on experiment
    artifacts that were cleaned up.
    """
    import hashlib
    import shutil

    log = tmp_path / "training.jsonl"
    shutil.copyfile(DEFAULT_LOG, log)
    source = DEFAULT_LOG.parent
    plan = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    ratio = int(plan["language_ratio"])
    rows = int(plan.get("train_blocks") or 40000)
    rows = max(rows, 4000)
    rows -= rows % ratio
    meta = {
        "schema": "brain3-foundation-core-corpus/v2",
        "block": 4096,
        "storage_dtype": "uint32",
        "vocab_size": 128000,
        "tokenizer_sha256": "0" * 64,
        "train_blocks": rows,
        "val_blocks": 1,
        "confirmation_blocks": 1,
        "train_tokens": rows * 4096,
        "quality2_required": True,
        "val_blocks_interleaved_across": ["chinese"],
        "sources": {"chinese": {}},
        "quota_train_blocks": {"chinese": rows},
        "limits": {"train_blocks_quota": rows},
        "train_layout": "contiguous domain ranges: chinese",
        "train_sha256": "3" * 64,
        "val_sha256": "1" * 64,
        "confirmation_sha256": "2" * 64,
    }
    meta["corpus_id"] = hashlib.sha256(
        json.dumps(meta, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    (corpus / "tok_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    plan["corpus"] = str(corpus)
    plan["corpus_id"] = meta["corpus_id"]
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    receipt = json.loads((source / "course_receipt.json").read_text(encoding="utf-8"))
    receipt["plan_identity"] = plan["identity"]
    (tmp_path / "course_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    return log


@isolated_tk
@requires_display
def test_current_dashboard_ui_renders_only_live_contract(tmp_path):
    log = live_contract_fixture(tmp_path)
    ui=Dashboard(log,tmp_path/'state.json')
    ui.root.withdraw()
    try:
        if hasattr(ui, '_history_process'):
            ui._history_process.wait(timeout=30)
            ui._adopt_history()
        while ui.tail.offset<log.stat().st_size:
            rows=ui.tail.poll()
            if not rows: break
            for row in rows: ui.data.ingest(row)
        ui.root.update_idletasks()
        ui._refresh_cards();ui._refresh_dev();ui._refresh_detail()
        for chart in ui.charts: chart.render()
        assert [ui.tabs.tab(tab,'text') for tab in ui.tabs.tabs()]==[
            '趋势','拍数对比','梯度明细','验证','记忆阶段','运行详情'
        ]
        assert len(ui.cards)==15
        assert len(ui.charts)==24
        assert len(ui.dev_table.get_children())==len(LANGUAGE_GROUPS)
        assert all(widget.cget('text')!='—' for widget in ui.cards.values())
        assert ui.data.bad_rows==0
        ui._write_state()
        state=json.loads((tmp_path/'state.json').read_text(encoding='utf-8'))
        assert state['schema']=='brain3-clean-pretraining-dashboard/v1'
        assert state['run']==RUN_ID
        assert state['global_step']==ui.data.last_step['global_step']
        assert state['rendered_charts']==24 and state['tabs']==6
        source=Path(__file__).resolve().parents[1]/'tools'/'brain3_training_dashboard.py'
        text=source.read_text(encoding='utf-8')
        for obsolete in ('REORGANIZATION','fresh_canary','canary_depth','growth_1024','training_monitor_metrics'):
            assert obsolete not in text
    finally:
        ui.close()


@isolated_tk
@requires_display
def test_chart_view_supports_zoom_pan_and_latest_follow():
    ui=Dashboard(DEFAULT_LOG, None)
    ui.root.withdraw()
    try:
        chart=ui.charts[0]
        chart._plot_geometry=(100.0, 900.0, 1000.0, 50000.0)
        chart.reset_view()
        chart._zoom_from_event(type('Event', (), {'x':500})(), 0.8)
        assert chart._view_end-chart._view_start < 49000
        frozen=(chart._view_start, chart._view_end)
        chart._drag_anchor=(500.0, frozen)
        chart._pan(type('Event', (), {'x':520})())
        assert chart._view_start != frozen[0]
        chart.show_latest()
        assert chart.follow_latest and chart._view_span==1024
        chart.reset_view()
        assert not chart.follow_latest and chart._view_start is None
    finally:
        ui.close()


@isolated_tk
@requires_display
def test_course_handoff_reloads_budget_and_validation_without_window_restart(tmp_path):
    log=tmp_path/'training.jsonl'
    log.write_text('',encoding='utf-8')
    def write_course(course,rows,epochs):
        identity=str(course)*64
        corpus=tmp_path/f'course{course}'
        corpus.mkdir(exist_ok=True)
        (corpus/'tok_meta.json').write_text(json.dumps({
            'corpus_id':identity,'train_blocks':rows,'val_sha256':identity,
        }),encoding='utf-8')
        (tmp_path/'course_receipt.json').write_text(json.dumps({
            'plan_identity':identity,'inherited_global_step':421260,
        }),encoding='utf-8')
        (tmp_path/'plan.json').write_text(json.dumps({
            'identity':identity,'corpus_id':identity,'corpus':str(corpus),
            'course_number':course,'language_ratio':4,'epochs':epochs,
            'eval_every':1024,'save_every':2048,'selected_lr':1.5e-6,
            'execution_deadline':'2070-01-01T17:00:00+08:00',
        }),encoding='utf-8')
    write_course(6,23552,2)
    ui=Dashboard(log,tmp_path/'state.json')
    ui.root.withdraw()
    try:
        assert ui.course['total_updates']==58880
        ui.data.ingest({'run':RUN_ID,'event':'step','global_step':571260,
                        'cursor':150000,'mode':'language','loss':3.,'lr':1e-6})
        write_course(8,65536,16)
        ui._refresh_course_contract()
        assert ui.course['total_updates']==1310720
        assert ui.course['course_number']==8
        assert ui._birth_step()==421260
        for course in (6,8):
            row={'run':RUN_ID,'schema':'brain3-training-telemetry/v1',
                 'event':'foundation_validation','validation_role':'lr_development',
                 'domains':4,'blocks':64,'tokens_per_block':4096,
                 'validation_identity':str(course)*64+':64:4096',
                 'global_step':570000+course}
            with log.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')
        ui._poll()
        assert len(ui.data.validations)==2
        assert ui.data.validations[0]['validation_identity'].startswith('6'*64)
        assert ui.data.last_validation['validation_identity'].startswith('8'*64)
        ui._refresh_cards()
        assert '150,000/1,310,720' in ui.cards['course_progress'].cget('text')
        assert ui.cards['eta'].cget('text').startswith('定时保存')
        ui._write_state()
        state=json.loads((tmp_path/'state.json').read_text(encoding='utf-8'))
        assert state['remaining_updates']==1160720
        assert state['course_number']==8
        assert state['eta_seconds']>0
    finally:
        ui.close()


@isolated_tk
@requires_display
def test_zoom_keeps_live_follow_and_uses_full_range_for_zoom_out(tmp_path):
    log=tmp_path/'training.jsonl'
    log.write_text('',encoding='utf-8')
    ui=Dashboard(log,None)
    ui.root.withdraw()
    try:
        chart=ui.charts[0]
        chart._plot_geometry=(0.,1000.,4000.,5000.)
        chart._data_bounds=(0.,5000.)
        chart._zoom_from_event(type('Event',(),{'x':500})(),.8)
        assert chart.follow_latest
        assert chart._visible_bounds(0.,6000.)[1]==6000.
        chart.reset_view()
        chart._view_start,chart._view_end=4000.,5000.
        chart._zoom_from_event(type('Event',(),{'x':500})(),1.25)
        assert chart._view_span==1250.
    finally:
        ui.close()


def validation_row(step,ruler,ppl):
    return {'run':RUN_ID,'schema':'brain3-training-telemetry/v1',
            'event':'foundation_validation','validation_role':'lr_development',
            'domains':4,'blocks':64,'tokens_per_block':4096,
            'validation_identity':ruler+':64:4096:d0,1,2,3,4,6,8:a15',
            'global_step':step,'ppl':{'language':ppl},
            'competency_ppl':{'chinese_core':ppl}}


def test_changed_validation_ruler_is_recorded_not_bridged():
    # A PPL curve is one reading per held-out set.  When the ruler changes the
    # two sides are not comparable, so the change must stay visible instead of
    # being plotted as a single continuous trend.
    model=Telemetry()
    old='a'*64
    new='b'*64
    assert model.ingest(validation_row(700000,old,100.))
    assert model.ingest(validation_row(710000,old,110.))
    assert model.validation_ruler==old
    assert model.ingest(validation_row(720000,new,400.))
    assert model.ingest(validation_row(730000,new,380.))
    assert model.validation_ruler==new
    assert [r['global_step'] for r in model.validations]==[700000,710000,720000,730000]
    assert model.unbound_validations==0
    rulers=[]
    for row in model.validations:
        rulers.append(row['_validation_ruler'])
    assert rulers==[old,old,new,new]


def test_validation_without_identity_is_never_charted():
    model=Telemetry()
    assert model.ingest(validation_row(700000,'a'*64,100.))
    assert not model.ingest(validation_row(710000,'',999.))
    assert len(model.validations)==1
    assert model.unbound_validations==1


@isolated_tk
@requires_display
def test_ppl_charts_mark_the_step_where_the_ruler_changed(tmp_path):
    log=tmp_path/'training.jsonl'
    log.write_text('',encoding='utf-8')
    ui=Dashboard(log,None)
    ui.root.withdraw()
    try:
        ui.data.ingest(validation_row(700000,'a'*64,100.))
        ui.data.ingest(validation_row(720000,'b'*64,400.))
        assert ui._ruler_change_steps()==[720000]
        marked=[chart for chart in ui.charts if chart.ruler_marks]
        assert marked, 'every PPL chart must expose its ruler-change marks'
        assert all(chart.ruler_marks==ui._ruler_change_steps for chart in marked)
        assert '评测集' in ui._ruler_notice()
    finally:
        ui.close()


def ruler_reading(step, ppl, course):
    return json.dumps({'schema': READING_SCHEMA, 'measured_at': f'2026-10-17T{step % 24:02d}:00:00+08:00',
                       'checkpoint_step': step, 'course_number': course, 'ppl': ppl,
                       'ce': 6.9, 'no_digit_ppl': ppl - 4, 'eval_blocks_sha256': '32c73c46',
                       'model_tokenizer_sha256': 'e2a9ac67',
                       'model_vocabulary_superset_proof': {'block_vocab_size': 32000}},
                      ensure_ascii=False)


def series_lines(chart):
    """Every drawn polyline with the series weight; grid lines use the default."""
    drawn = []
    original = chart.create_line
    def spy(*args, **kwargs):
        drawn.append(kwargs)
        return original(*args, **kwargs)
    chart.create_line = spy
    try:
        chart.render()
    finally:
        chart.create_line = original
    assert chart.find_all(), 'the chart drew nothing at all; this assertion would be vacuous'
    return [item for item in drawn if item.get('width') == 2]


@isolated_tk
@requires_display
def test_clean_ruler_panel_never_invents_a_trend_it_has_not_measured(tmp_path):
    log=tmp_path/'training.jsonl'
    log.write_text('',encoding='utf-8')
    history=tmp_path/'history.jsonl'
    ui=Dashboard(log,None)
    ui.root.withdraw()
    try:
        panel=next(c for c in ui.charts if c.title.startswith('冻结中文留出尺'))
        ui.clean_ruler=CleanRuler(history,tmp_path/'pending_boundary.json')
        panel.point_caption=ui.clean_ruler.caption
        # A withdrawn canvas reports 1x1 and the draw bails out as too short,
        # which would make every "no line" assertion below pass for free.
        panel.winfo_width=lambda: 900
        panel.winfo_height=lambda: 420
        assert panel.min_points_for_line==3

        # No reading at all: the panel says the instrument is empty.
        assert ui._clean_ruler_series()==[]
        panel.render()
        assert '尚无读数' in panel.empty_text and series_lines(panel)==[]

        # One reading: a marker, and the note refuses to call it a trend.
        history.write_text(ruler_reading(936089,1016.78,25)+'\n',encoding='utf-8')
        ui.clean_ruler.reload(force=True)
        series=ui._clean_ruler_series()
        assert len(series)==1 and series[0][2]==[(936089,1016.78)]
        panel.render()
        assert series_lines(panel)==[], 'one reading must never be drawn as a line'
        assert '一个点不是趋势' in ui.clean_ruler.note(936089)

        # Two readings, the state this project is actually in: still no line.
        history.write_text(ruler_reading(338254,941.2,4)+'\n'+ruler_reading(936089,1016.78,25)+'\n',
                           encoding='utf-8')
        ui.clean_ruler.reload(force=True)
        note=ui.clean_ruler.note(936089)
        panel.render()
        assert len(ui._clean_ruler_series()[0][2])==2
        assert series_lines(panel)==[], 'two readings describe a difference, not a slope'
        assert 'ΔCE +0.0772' in note and '两点之间没有任何中间读数' in note

        # Three readings: now it is a curve, each point labelled by its course.
        history.write_text(''.join(ruler_reading(step,1000.+i,20+i)+'\n'
                                   for i,step in enumerate((700000,800000,900000))),
                           encoding='utf-8')
        ui.clean_ruler.reload(force=True)
        note=ui.clean_ruler.note(936089)
        panel.render()
        assert len(series_lines(panel))==1
        assert [panel.point_caption(step) for step in (700000,800000,900000)]==['C20','C21','C22']
        assert '3 次读数' in note
    finally:
        ui.close()


@isolated_tk
@requires_display
def test_clean_ruler_panel_survives_a_broken_history_line(tmp_path):
    log=tmp_path/'training.jsonl'
    log.write_text('',encoding='utf-8')
    history=tmp_path/'history.jsonl'
    history.write_text('{"schema": broken\n'+ruler_reading(936089,1016.78,25)+'\n',
                       encoding='utf-8')
    boundary=tmp_path/'pending_boundary.json'
    boundary.write_text(json.dumps({'schema':'brain3-clean-ruler-boundary/v1','course_number':26,
                                    'checkpoint_step':950000,'command':'python -B tools/run_clean_ruler.py'}),
                        encoding='utf-8')
    ui=Dashboard(log,None)
    ui.root.withdraw()
    try:
        ui.clean_ruler=CleanRuler(history,boundary)
        note=ui.clean_ruler.note(999000)
        assert len(ui.clean_ruler.points())==1, 'a broken line must not hide the readings'
        assert '1 行无法解析' in note
        assert '尚未测量' in note and 'run_clean_ruler.py' in note
    finally:
        ui.close()
