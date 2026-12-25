"""Curriculum objectives, paired uncertainty, guards and phase recovery agree."""
import numpy as np
import pytest
from brain3.lr_efficiency import LREfficiency,objective,paired_intervals,controller_contract_identity
from brain3.pretraining_policy import curriculum_objective_weights

NAMES=['chinese','english','math','code']
PRIORITY=dict(zip(NAMES,[.625,.125,.125,.125]))
BALANCED=dict.fromkeys(NAMES,.25)

def sample(values):
    blocks=np.tile(np.asarray(values,dtype=float),16)
    losses={k:(blocks-offset).tolist() for k,offset in [('language',0),('1',.2),('2',.1)]}
    return {'schema':'brain3-clean-foundation-fullcontext-validation/v3','identity':'fixed',
            'blocks':64,'tokens_per_block':4096,'domain_order':list(NAMES),
            'mean_ce':{k:float(np.mean(v)) for k,v in losses.items()},'per_block_ce':losses,
            'language_domain_ce':dict(zip(NAMES,values)),
            'competency_ce':{n+'_core':v for n,v in zip(NAMES,values)}}

def test_chinese_progress_is_not_overruled_by_small_other_domain_noise():
    a=sample([6,3,3,3]);b=sample([5.99,3.004,3.004,3.004])
    assert objective(b)>objective(a)
    assert objective(a,PRIORITY)-objective(b,PRIORITY)==pytest.approx(.00475)
    assert paired_intervals(a,b,PRIORITY)['weighted'][0]>0
    controller=LREfficiency(contract_identity='a'*64,domain_weights=PRIORITY)
    controller.observe(a,unix=0,cursor=0,stage='foundation')
    decision=controller.observe(b,unix=100,cursor=1024,stage='foundation')
    assert decision['reason']=='validation_improving_hold_effective_lr'
    assert controller.factor==1 and decision['objective_domain_weights']==PRIORITY

def test_nonpriority_capability_regression_still_triggers_protection():
    a=sample([6,3,3,3]);b=sample([5,3.03,3,3])
    controller=LREfficiency(contract_identity='a'*64,domain_weights=PRIORITY)
    controller.observe(a,unix=0,cursor=0,stage='foundation')
    decision=controller.observe(b,unix=100,cursor=1024,stage='foundation')
    assert decision['max_capability_regression_ce']==pytest.approx(.03)
    assert decision['reason']=='validation_regression_reduce_ten_percent_and_recover'
    assert controller.factor==pytest.approx(.9)

def test_phase_rebase_preserves_lr_but_replaces_speed_evidence_and_restores():
    plan={'domain_curriculum':{'priority_weights':PRIORITY,'balanced_weights':BALANCED}}
    weights=curriculum_objective_weights(plan,{'phase':'priority'},NAMES)
    contract=controller_contract_identity('a'*64,'fixed',1.5e-6,weights)
    controller=LREfficiency(contract_identity=contract,domain_weights=weights,current_factor=.8,stable_factor=.8)
    controller.observe(sample([6,3,3,3]),unix=0,cursor=0,stage='foundation')
    final=sample([5.99,3,3,3]);controller.observe(final,unix=100,cursor=1024,stage='foundation')
    weights=curriculum_objective_weights(plan,{'phase':'balanced'},NAMES)
    next_contract=controller_contract_identity('a'*64,'fixed',1.5e-6,weights)
    assert next_contract!=contract
    rebased=controller.rebase(domain_weights=weights,canary=final,unix=100,cursor=1024,contract_identity=next_contract)
    assert rebased.factor==controller.factor and rebased.stable_factor==controller.stable_factor
    assert rebased.history==[] and rebased.completed_windows==0 and rebased.cooldown_windows==2
    assert objective(final,BALANCED)==pytest.approx(objective(final))
    restored=LREfficiency.restore(rebased.snapshot(),contract_identity=next_contract)
    assert restored.snapshot()==rebased.snapshot()
    with pytest.raises(ValueError,match='different training/validation contract'):
        LREfficiency.restore(rebased.snapshot(),contract_identity=contract)

@pytest.mark.parametrize('fault',['order','coverage','sum','negative','missing_blocks'])
def test_weighted_objective_fails_closed_on_ambiguous_layout(fault):
    value=sample([6,3,3,3]);weights=dict(PRIORITY)
    if fault=='order':value.pop('domain_order')
    elif fault=='coverage':weights.pop('code')
    elif fault=='sum':weights['code']+=.01
    elif fault=='negative':weights['code']=-.125;weights['chinese']+=.25
    else:value.pop('per_block_ce')
    with pytest.raises(ValueError):objective(value,weights)

def test_rebase_cannot_discard_an_unresolved_probe():
    controller=LREfficiency(contract_identity='a'*64,domain_weights=PRIORITY)
    value=sample([6,3,3,3]);controller.observe(value,unix=0,cursor=0,stage='foundation')
    controller.begin_probe('up',canary=value,cursor=0)
    with pytest.raises(ValueError,match='unresolved'):
        controller.rebase(domain_weights=BALANCED,canary=value,unix=1,cursor=0,contract_identity='b'*64)
