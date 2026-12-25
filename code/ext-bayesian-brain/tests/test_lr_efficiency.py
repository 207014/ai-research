"""Current Foundation LR contract: held-out progress, bounded probes and rollback."""
import pytest
from brain3.lr_efficiency import LREfficiency,objective

CONTRACT='a'*64

def controller(**kwargs):
    return LREfficiency(contract_identity=CONTRACT,**kwargs)

def validation(ce=4.,identity='fixed',bump=0.):
    return {'schema':'brain3-clean-foundation-fullcontext-validation/v3',
            'identity':identity,'blocks':44,'tokens_per_block':4096,
            'mean_ce':{'language':ce,'1':ce-.2,'2':ce-.1},
            'language_domain_ce':{str(i):ce+(bump if i==0 else 0.) for i in range(11)},
            'competency_ce':{str(i):ce+(bump if i==0 else 0.) for i in range(11)}}

def observe(c,ce,time_priority=False,**kwargs):
    return c.observe(validation(ce,**kwargs),unix=(c.last_unix or 0)+300,
                     cursor=(c.last_cursor or 0)+256,stage='foundation',
                     time_priority=time_priority)

def plateau_probe():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    ce=4.
    for _ in range(4):ce-=.01;observe(c,ce)
    for _ in range(3):record=observe(c,ce)
    assert record['reason']=='persistent_plateau_bounded_up_probe'
    return c,ce

def test_continuous_improvement_holds_lr_instead_of_periodic_probes():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    for i in range(1,25):
        r=observe(c,4-i*.003)
        assert c.factor==1 and c.probe is None
        assert r['reason']=='validation_improving_hold_effective_lr'

def test_plateau_requires_stable_history_before_small_probe():
    c,ce=plateau_probe()
    assert c.factor==pytest.approx(1.2)
    assert c.stable_factor==1.
    assert c.probe['windows']==0

def test_failed_probe_restores_stable_and_reserves_recovery_windows():
    c,ce=plateau_probe()
    r=observe(c,ce+.002)
    assert r['reason']=='probe_rejected_restore_full_training_origin'
    assert c.factor==1 and c.cooldown_windows==4
    origin=c.rollback_pending['origin_cursor']
    c.complete_rollback(cursor=origin,training_seconds=c.last_unix)
    for i in range(3):
        observe(c,ce)
        assert c.factor==1 and c.probe is None

def test_successful_probe_requires_two_windows_and_ten_percent_speed_gain():
    c,ce=plateau_probe()
    observe(c,ce-.02)
    assert c.stable_factor==1 and c.probe is not None
    r=observe(c,ce-.04)
    assert r['reason']=='probe_confirmed_faster_after_two_windows'
    assert c.stable_factor==pytest.approx(1.2) and c.probe is None
    restored=LREfficiency.restore(c.snapshot(),contract_identity=CONTRACT)
    assert restored.snapshot()==c.snapshot()

def test_neutral_probe_keeps_its_weights_instead_of_paying_a_full_rollback():
    """A probe that proves neither harm nor benefit must not discard training.

    Rollback exists to remove weights that are demonstrably worse.  A neutral
    window is not that, and restoring a durable origin discarded roughly 10%
    of every update this trainer ever ran.
    """
    c,ce=plateau_probe()
    assert c.probe is not None
    first=observe(c,ce+.0005)
    assert first['reason']=='confirm_small_probe_second_window'
    assert c.probe is not None and c.rollback_pending is None
    r=observe(c,ce+.0005)
    assert r['reason']=='probe_closed_no_proven_harm_weights_kept'
    assert r['probe_closed_without_rollback'] is True
    assert r['weights_discarded'] is False
    # LR returns to its stable value, the probe is closed, and nothing asks
    # the trainer to restore the durable origin.
    assert c.probe is None and c.rollback_pending is None
    assert c.factor==pytest.approx(c.stable_factor)==1.
    assert c.failed_directions==['up']
    assert c.next_probe_direction=='down'
    # The closed decision is durable state, not an in-memory leftover.
    restored=LREfficiency.restore(c.snapshot(),contract_identity=CONTRACT)
    assert restored.snapshot()==c.snapshot()
    assert restored.rollback_pending is None and restored.probe is None

def test_proven_harm_still_pays_the_full_rollback():
    """The safety property that justified rollback in the first place."""
    c,ce=plateau_probe()
    r=observe(c,ce+.002)
    assert r['reason']=='probe_rejected_restore_full_training_origin'
    assert c.rollback_pending is not None
    assert 'probe_closed_without_rollback' not in r
    origin=c.rollback_pending['origin_cursor']
    c.complete_rollback(cursor=origin,training_seconds=c.last_unix)
    assert c.rollback_pending is None

def test_domain_regression_adjusts_gently_and_identity_cannot_change():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    r=observe(c,3.99,bump=.2)
    assert r['risk_adjusted_ce_per_gpu_hour']<0 and c.factor==pytest.approx(.9)
    assert c.cooldown_windows==4 and c.bad_windows==0
    with pytest.raises(ValueError,match='identity'):observe(c,3.98,identity='changed')

def test_regression_reduction_cannot_ratchet_down_during_recovery_window():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    observe(c,3.99,bump=.2)
    assert c.factor==pytest.approx(.9)
    for index in range(4):
        r=observe(c,3.99,bump=.4+.2*index)
        assert r['reason']=='regression_recovery_cooldown_hold_lr'
        assert c.factor==pytest.approx(.9)
        assert c.bad_windows==0
    assert c.cooldown_windows==0

def test_only_current_foundation_policy_and_bounded_lr_are_supported():
    with pytest.raises(ValueError):controller(profile='legacy')
    c=controller(current_factor=10.)
    assert c.learning_rate(3e-6,stage='foundation')==8e-6
    c.current_factor=.01
    assert c.learning_rate(3e-6,stage='foundation')==2e-7
    assert objective(validation())==pytest.approx(.8*4+.15*3.8+.05*3.9)

def test_plateau_compares_lower_lr_after_rejected_higher_lr():
    c,ce=plateau_probe()
    observe(c,ce+.002)
    c.complete_rollback(cursor=c.rollback_pending['origin_cursor'],training_seconds=c.last_unix)
    for _ in range(5):r=observe(c,ce)
    assert r['reason']=='persistent_plateau_bounded_down_probe'
    assert c.factor==pytest.approx(.9) and c.probe['direction']=='down'
    observe(c,ce-.003)
    r=observe(c,ce-.006)
    assert r['reason']=='probe_confirmed_faster_after_two_windows'
    assert c.stable_factor==pytest.approx(.9)

def test_two_unhelpful_directions_do_not_cause_endless_plateau_search():
    c,ce=plateau_probe()
    for _ in range(2):
        observe(c,ce+.002)
        c.complete_rollback(cursor=c.rollback_pending['origin_cursor'],training_seconds=c.last_unix)
        for _ in range(5):r=observe(c,ce)
    assert set(c.failed_directions)=={'up','down'}
    for _ in range(12):
        r=observe(c,ce)
        assert c.factor==1 and c.probe is None
    assert r['reason']=='both_directions_unhelpful_hold_and_report_plateau'
    observe(c,ce-.006);observe(c,ce-.012)
    assert c.failed_directions==[]

def test_full_probe_restore_recovers_weights_adam_rng_and_next_update(tmp_path):
    import copy
    import numpy as np
    import torch
    from brain3 import BlockLMConfig,Brain3BlockLM,DMLFriendlyAdamW
    from brain3.checkpoint import build_ckpt,save_ckpt
    from brain3.pretraining import restore_probe_origin
    torch.manual_seed(7)
    model=Brain3BlockLM(BlockLMConfig(vocab_size=23,dim=8,conv_channels=12,dilations=(1,2),n_anchors=4))
    opt=DMLFriendlyAdamW(model.parameters(),lr=2e-5)
    for p in model.parameters():p.grad=torch.ones_like(p)*.03
    opt.step();opt.zero_grad(set_to_none=True)
    rng=np.random.default_rng(13)
    progress={'cursor':100,'corpus_id':'fixed','adaptive_lr':{'probe':{'origin_cursor':100}}}
    saved=build_ckpt(model,opt,config=model.config,global_step=200,seen_tokens=409600,
                     epoch=0,shard=0,block_offset=100,data_rng=rng,extra={'clean_pretraining':progress})
    path=tmp_path/'brain3.pt';save_ckpt(saved,str(path))
    expected_rng=rng.integers(0,1000,size=5);expected_torch=torch.rand(5)
    ref=copy.deepcopy(model);reference_opt=DMLFriendlyAdamW(ref.parameters(),lr=2e-5)
    reference_opt.load_state_dict(copy.deepcopy(saved['optimizer']))
    for p in model.parameters():p.grad=torch.ones_like(p)*.8
    opt.step();rng.integers(0,1000,size=30);torch.rand(30)
    result=restore_probe_origin(model,opt,rng,path,expected_cursor=100,corpus_id='fixed')
    assert result['global_step']==200 and result['progress']['cursor']==100
    assert np.array_equal(rng.integers(0,1000,size=5),expected_rng)
    assert torch.equal(torch.rand(5),expected_torch)
    for m in (model,ref):
        for p in m.parameters():p.grad=torch.ones_like(p)*.06
    opt.step();reference_opt.step()
    for p,q in zip(model.parameters(),ref.parameters()):
        assert torch.equal(p,q)
        assert opt.state[p]['step']==reference_opt.state[q]['step']
        assert torch.equal(opt.state[p]['exp_avg'],reference_opt.state[q]['exp_avg'])
        assert torch.equal(opt.state[p]['exp_avg_sq'],reference_opt.state[q]['exp_avg_sq'])
    with pytest.raises(ValueError,match='origin mismatch'):
        restore_probe_origin(model,opt,rng,path,expected_cursor=101,corpus_id='fixed')

def test_single_small_regression_does_not_ratchet_lr_down():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    for _ in range(5):
        r=observe(c,4.0012)
        assert r['reason']=='single_window_regression_observe_without_lowering'
        assert c.factor==1
        observe(c,4.)
        assert c.factor==1

def test_two_supported_regressions_reduce_lr():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    observe(c,4.002)
    assert c.factor==1
    r=observe(c,4.004)
    assert r['reason']=='validation_regression_reduce_ten_percent_and_recover'
    assert c.factor==pytest.approx(.9)

def test_time_priority_reduces_on_first_supported_regression():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    r=observe(c,4.002,time_priority=True)
    assert r['reason']=='validation_regression_reduce_ten_percent_and_recover'
    assert r['time_priority'] is True
    assert c.factor==pytest.approx(.9)
    assert c.cooldown_windows==1

def test_time_priority_plateau_probes_after_two_windows():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    ce=4.
    for _ in range(3):
        ce-=.01;observe(c,ce,time_priority=True)
    observe(c,ce,time_priority=True)
    r=observe(c,ce,time_priority=True)
    assert r['reason']=='persistent_plateau_bounded_up_probe'
    assert c.factor==pytest.approx(1.2)
    assert c.probe['windows']==0

def test_time_priority_plateau_needs_only_two_fresh_hold_windows_after_a_move():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    c.current_factor=.72;c.stable_factor=.72
    c.hold_windows=0;c.plateau_windows=0;c.cooldown_windows=0
    observe(c,4.,time_priority=True)
    r=observe(c,4.,time_priority=True)
    assert r['reason']=='persistent_plateau_bounded_up_probe'
    assert c.factor==pytest.approx(.864)
    assert c.probe['windows']==0

def test_time_priority_can_commit_clear_probe_after_one_window():
    c=controller();c.observe(validation(),unix=0,cursor=0,stage='foundation')
    ce=4.
    for _ in range(3):
        ce-=.01;observe(c,ce,time_priority=True)
    observe(c,ce,time_priority=True)
    observe(c,ce,time_priority=True)
    r=observe(c,ce-.02,time_priority=True)
    assert r['reason']=='probe_confirmed_faster_after_one_window'
    assert c.stable_factor==pytest.approx(1.2)
    assert c.probe is None and c.cooldown_windows==1

def test_time_priority_rejects_clear_negative_probe_after_one_window_even_if_ci_is_ambiguous():
    import numpy as np
    from brain3.lr_efficiency import paired_intervals
    def sample(ce,jitter):
        v=validation(ce)
        v['per_block_ce']={k:(np.full(44,x)+jitter).tolist() for k,x in v['mean_ce'].items()}
        return v
    zero=np.zeros(44);jitter=np.repeat([.1,-.1,.1,-.1],11)
    a=sample(4.,zero);b=sample(4.02,jitter)
    ci=paired_intervals(a,b)
    assert ci['weighted'][0]<0<ci['weighted'][1]
    c=controller();c.observe(a,unix=0,cursor=0,stage='foundation')
    c.begin_probe('up',canary=a,cursor=0)
    r=c.observe(b,unix=300,cursor=256,stage='foundation',time_priority=True)
    assert r['reason']=='probe_rejected_restore_full_training_origin'
    assert c.factor==1 and c.probe is None and c.rollback_pending is not None

def test_time_priority_backlog_applies_saved_supported_regression_once():
    c=controller(current_factor=.8,stable_factor=.8,bad_windows=1,nominal_lr=1.5e-6)
    event=c.apply_time_priority_backlog()
    assert event['reason']=='time_priority_apply_supported_regression_backlog'
    assert c.factor==pytest.approx(.72)
    assert c.cooldown_windows==1 and c.bad_windows==0
    assert c.apply_time_priority_backlog() is None

def test_external_probe_cancel_is_neutral_and_does_not_add_cooldown():
    c,ce=plateau_probe()
    assert c.probe is not None
    origin=c.probe['origin_cursor']
    c.cancel_probe()
    assert c.factor==c.stable_factor==1.
    assert c.probe is None and c.rollback_pending is not None
    assert c.cooldown_windows==0 and c.failed_directions==[]
    c.complete_rollback(cursor=origin,training_seconds=c.last_unix)
    assert c.rollback_pending is None and c.cooldown_windows==0

def test_time_priority_normalizes_legacy_interrupted_probe_cooldown():
    c=controller(current_factor=.72,stable_factor=.72,cooldown_windows=4)
    event=c.normalize_time_priority_state()
    assert event['reason']=='clear_legacy_interrupted_probe_cooldown'
    assert event['previous_cooldown_windows']==4
    assert c.cooldown_windows==0
    assert c.normalize_time_priority_state() is None
    c.cooldown_windows=4;c.failed_directions=['up']
    assert c.normalize_time_priority_state() is None and c.cooldown_windows==4

def high_loss_validation(*,chinese=6.5,depth_bump=0.):
    v=validation()
    order=['chinese','english','math','code']
    domains={'chinese':chinese,'english':4.0,'math':4.0,'code':4.0}
    v['domain_order']=order
    v['language_domain_ce']=domains
    v['competency_ce']=dict(domains)
    v['per_block_ce']={
        'language':sum(([domains[name]] for name in order),[])*11,
        '1':[3.8+depth_bump]*44,
        '2':[3.9+depth_bump]*44,
    }
    return v

def test_high_loss_priority_domain_restores_lr_floor_and_uses_ten_percent_up_probe():
    c=controller(current_factor=.72,stable_factor=.72,nominal_lr=1.5e-6,
                 domain_weights={'chinese':.75,'english':1/12,'math':1/12,'code':1/12})
    v=high_loss_validation()
    event=c.normalize_time_priority_state(v)
    assert event['reason']=='restore_high_loss_recovery_lr_floor'
    assert c.factor==pytest.approx(4.0)
    c.last_canary=v;c.last_cursor=0;c.last_unix=0
    c.hold_windows=1;c.plateau_windows=1;c.cooldown_windows=0
    r=c.observe(v,unix=300,cursor=256,stage='foundation',time_priority=True)
    assert r['reason']=='persistent_plateau_bounded_up_probe'
    assert c.factor==pytest.approx(4.4)

def test_high_loss_priority_domain_does_not_lower_lr_on_depth_noise_alone():
    c=controller(current_factor=.8,stable_factor=.8,
                 domain_weights={'chinese':.75,'english':1/12,'math':1/12,'code':1/12})
    a=high_loss_validation(chinese=6.5)
    b=high_loss_validation(chinese=6.502,depth_bump=.08)
    c.observe(a,unix=0,cursor=0,stage='foundation',time_priority=True)
    r=c.observe(b,unix=300,cursor=256,stage='foundation',time_priority=True)
    assert r['reason']=='high_loss_priority_domain_hold_lr_despite_depth_regression'
    assert c.factor==pytest.approx(.8)

def test_paired_block_uncertainty_prevents_lowering_on_unsupported_mean_changes():
    import numpy as np
    from brain3.lr_efficiency import paired_intervals
    def sample(ce,jitter):
        v=validation(ce)
        v['per_block_ce']={k:(np.full(44,x)+jitter).tolist() for k,x in v['mean_ce'].items()}
        return v
    zero=np.zeros(44);jitter=np.repeat([.02,-.02,.02,-.02],11)
    a=sample(4.,zero);b=sample(4.0012,jitter);d=sample(4.0024,-jitter)
    ci=paired_intervals(a,b)
    assert ci['language'][0]<0<ci['language'][1]
    c=controller();c.observe(a,unix=0,cursor=0,stage='foundation')
    c.observe(b,unix=300,cursor=256,stage='foundation')
    c.observe(d,unix=600,cursor=512,stage='foundation')
    assert c.factor==1 and c.bad_windows==0

def test_foundation_evaluation_reports_same_position_depths_and_block_losses():
    import numpy as np
    import torch
    from brain3 import BlockLMConfig,Brain3BlockLM
    from brain3.pretraining import evaluate
    model=Brain3BlockLM(BlockLMConfig(vocab_size=47,dim=8,conv_channels=12,dilations=(1,2),n_anchors=4))
    blocks=np.random.default_rng(1).integers(1,47,size=(11,512),dtype=np.int32)
    plan={
        'validation_tokens':512,
        'validation_reasoning_depths':[0,1,2],
        'validation_reasoning_anchors':4,
        'reasoning_rejection_window_tokens':4,
        'validation_rejection_windows':1,
        'reasoning_adaptive_ticks':[1,2],
        'reasoning_rejection_min_gain_ce':.05,
        'competency_groups':{
            str(i):{'domains':[str(i)],'target_ppl':None} for i in range(11)
        },
    }
    values=evaluate(model,blocks,torch.device('cpu'),plan,'fixed',[str(i) for i in range(11)])
    assert model.training and all(p.grad is None for p in model.parameters())
    assert set(values['anchor_mean_ce'])=={'0','1','2'}
    assert values['anchor_mean_ce']['1']==pytest.approx(values['mean_ce']['1'])
    for k in ('language','1','2'):
        assert len(values['per_block_ce'][k])==11
        assert sum(values['per_block_ce'][k])/11==pytest.approx(values['mean_ce'][k])
