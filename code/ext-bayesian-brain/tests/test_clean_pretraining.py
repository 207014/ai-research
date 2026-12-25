import copy, json, math
import numpy as np
import pytest
import torch
from brain3.block_lm import BlockLMConfig,Brain3BlockLM,multi_depth_reasoning_loss,causal_rejection_reasoning_loss
from brain3.optim import DMLFriendlyAdamW
from brain3.structural_growth import widen_model,migrate_optimizer,preservation_report,expand_cognitive_model
from brain3.pretraining_policy import learning_rate,update_slot,total_updates,reasoning_depth_floor,foundation_objective_identity,validate_plan,capability_guard,cognitive_growth_gate,cognitive_gate_validation_healthy,cognitive_gate_probe_candidate,cognitive_gate_fallback_candidate,curriculum_epoch_order,foundation_lr_stage
from brain3.structural_recovery import select_recovery_gate,rebirth_cognitive_expansion
from brain3.checkpoint import build_ckpt,save_ckpt
from brain3.lr_efficiency import LREfficiency,controller_contract_identity
from brain3.train_block import dense_lm_streamed_backward
from brain3.pretraining import ppl_from_ce
from brain3.pretraining import (
    DEPTH_CLASSIFIER_KEY, DEPTH_CLASSIFIER_TELEMETRY_DEFAULT, DepthInstrument,
    depth_instrument_plan, reasoning_update_with_depth_instrument,
)
from brain3.depth_classifier import DepthLabel
from brain3.learning_stages import LearningStage, stamp_stage, validate_checkpoint_contract


def test_ppl_metric_saturates_only_finite_extreme_ce():
    assert ppl_from_ce(5.0)==pytest.approx(math.exp(5.0))
    assert math.isfinite(ppl_from_ce(1000.0))
    assert ppl_from_ce(1000.0)>1e300
    with pytest.raises(ValueError,match='non-finite CE'):
        ppl_from_ce(float('inf'))

def tiny():
    torch.manual_seed(123)
    return Brain3BlockLM(BlockLMConfig(vocab_size=47,dim=8,conv_channels=12,dilations=(1,2),ticks=2,n_anchors=4))

def test_new_address_rows_preserve_birth_and_receive_recurrent_gradient():
    parent=tiny();child=widen_model(parent,16,seed=17)
    assert max(preservation_report(parent,child,length=24).values())<2e-5
    assert torch.count_nonzero(child.query.weight[8:])>0
    assert torch.count_nonzero(child.context_memory.key.weight[8:])>0
    child.set_growth_gate(.1)
    x=torch.randint(1,47,(1,32))
    out=child.reasoning_logits(x,ticks=2,collect_depths=True)
    loss,_=multi_depth_reasoning_loss(out,x,record_stats=False);loss.backward()
    for name in ('query.weight','context_memory.key.weight'):
        gradient=dict(child.named_parameters())[name].grad[8:]
        assert torch.isfinite(gradient).all() and gradient.norm()>0,name

def test_internal_cognitive_expansion_preserves_4096_style_interface_and_receives_gradient():
    parent=tiny();child=expand_cognitive_model(parent,hidden_dim=32,blocks=2,seed=19)
    assert child.config.dim==parent.config.dim
    assert child.config.cognitive_growth_gate==0.0
    assert child.config.cognitive_expansion_hidden==32
    assert child.config.cognitive_expansion_blocks==2
    assert max(preservation_report(parent,child,length=24).values())<2e-5
    for block in child.cognitive_expansion:
        assert torch.count_nonzero(block.down.weight)==0
        assert torch.count_nonzero(block.down.bias)==0
    child.set_cognitive_growth_gate(.1)
    x=torch.randint(1,47,(1,32))
    out=child.reasoning_logits(x,ticks=2,collect_depths=True)
    loss,_=multi_depth_reasoning_loss(out,x,record_stats=False);loss.backward()
    down=sum(float(block.down.weight.grad.abs().sum()) for block in child.cognitive_expansion)
    assert math.isfinite(down) and down>0

def test_zero_gate_rebirth_is_function_preserving_and_trainable():
    parent=tiny();child=expand_cognitive_model(parent,hidden_dim=32,blocks=2,seed=19)
    child.set_cognitive_growth_gate(.125)
    opt=DMLFriendlyAdamW(child.parameters(),lr=1e-4,weight_decay=0.)
    x=torch.randint(1,47,(1,32))
    opt.zero_grad(set_to_none=True)
    out=child.reasoning_logits(x,ticks=2,collect_depths=True)
    loss,_=multi_depth_reasoning_loss(out,x,record_stats=False);loss.backward();opt.step()
    expansion=[p for block in child.cognitive_expansion for p in block.parameters()]
    assert any(p in opt.state for p in expansion)
    child.set_cognitive_growth_gate(0.)
    before=child.reasoning_logits(x,ticks=2,collect_depths=True)['logits'].detach().clone()
    result=rebirth_cognitive_expansion(child,opt,seed=23)
    after=child.reasoning_logits(x,ticks=2,collect_depths=True)['logits'].detach()
    assert result['start_gate']==pytest.approx(.03125)
    assert torch.equal(before,after)
    assert all(p not in opt.state for p in expansion)
    for block in child.cognitive_expansion:
        assert torch.count_nonzero(block.down.weight)==0
        assert torch.count_nonzero(block.down.bias)==0
    opt.zero_grad(set_to_none=True)
    out=child.reasoning_logits(x,ticks=2,collect_depths=True)
    loss,_=multi_depth_reasoning_loss(out,x,record_stats=False);loss.backward()
    down=sum(float(block.down.weight.grad.abs().sum()) for block in child.cognitive_expansion)
    assert math.isfinite(down) and down>0

def test_mature_adam_history_and_resume_remain_exact(tmp_path):
    parent=tiny();opt=DMLFriendlyAdamW(parent.parameters(),lr=1e-5,weight_decay=0.)
    p=parent.lm_head.weight
    opt.state[p]={'step':1000,'exp_avg':torch.full_like(p,.3),'exp_avg_sq':torch.full_like(p,.4)}
    child=widen_model(parent,16,seed=17);grown=migrate_optimizer(parent,opt,child)
    ref=copy.deepcopy(child);ropt=DMLFriendlyAdamW(ref.parameters(),lr=1e-5)
    ropt.load_state_dict(copy.deepcopy(grown.state_dict()))
    for m in (child,ref):m.lm_head.weight.grad=torch.full_like(m.lm_head.weight,.7)
    grown.step();ropt.step()
    assert torch.equal(child.lm_head.weight,ref.lm_head.weight)
    assert grown.state[child.lm_head.weight]['step']==1001
    assert 'growth_age' not in grown.state[child.lm_head.weight]
    saved=copy.deepcopy(grown.state_dict());ropt.load_state_dict(saved)
    for m in (child,ref):m.lm_head.weight.grad=torch.full_like(m.lm_head.weight,.2)
    grown.step();ropt.step()
    assert torch.equal(child.lm_head.weight,ref.lm_head.weight)

def test_dml_adam_matches_standard_adamw_equation():
    p=torch.nn.Parameter(torch.tensor([1.25,-.75,.5],dtype=torch.float32))
    opt=DMLFriendlyAdamW([p],lr=2e-3,betas=(.9,.99),eps=1e-8,weight_decay=.03)
    exp_avg=torch.tensor([.2,-.1,.05],dtype=torch.float32)
    exp_avg_sq=torch.tensor([.04,.09,.16],dtype=torch.float32)
    opt.state[p]={'step':7,'exp_avg':exp_avg.clone(),'exp_avg_sq':exp_avg_sq.clone()}
    original=p.detach().clone();gradient=torch.tensor([.3,-.4,.2],dtype=torch.float32)
    p.grad=gradient.clone()
    step=8;beta1,beta2=.9,.99;lr=2e-3;wd=.03;eps=1e-8
    expected_param=original*(1-lr*wd)
    expected_m1=exp_avg*beta1+gradient*(1-beta1)
    expected_m2=exp_avg_sq*beta2+gradient.square()*(1-beta2)
    denom=expected_m2.sqrt()/math.sqrt(1-beta2**step)+eps
    expected_param.addcdiv_(expected_m1,denom,value=-(lr/(1-beta1**step)))
    opt.step()
    assert torch.allclose(p,expected_param,rtol=0,atol=1e-7)
    assert torch.allclose(opt.state[p]['exp_avg'],expected_m1,rtol=0,atol=1e-7)
    assert torch.allclose(opt.state[p]['exp_avg_sq'],expected_m2,rtol=0,atol=1e-7)
    assert opt.state[p]['step']==step

def test_dense_ce_chunk_partition_changes_only_floating_reduction_order():
    a=tiny();b=copy.deepcopy(a);x=torch.randint(1,47,(1,24))
    loss_a=dense_lm_streamed_backward(a,x,chunk_tokens=7)
    loss_b=dense_lm_streamed_backward(b,x,chunk_tokens=23)
    assert torch.allclose(loss_a,loss_b,atol=2e-6,rtol=2e-6)
    for (name,pa),(_,pb) in zip(a.named_parameters(),b.named_parameters()):
        if pa.grad is None:assert pb.grad is None,name
        else:assert torch.allclose(pa.grad,pb.grad,atol=3e-6,rtol=3e-4),name

def test_batched_depth_readout_matches_per_depth_call_exactly():
    """Batching depths 1..k into one lm_head GEMM must change nothing.

    Each per-depth call re-read the whole dim x vocab weight matrix, so a
    16-tick step streamed ~35.7 GB of identical weights.  The batched form
    is the same shared lm_head applied to the stacked depth states, so it
    must be forward- and gradient-identical -- this is a pure bandwidth
    change, never a training-semantics change.
    """
    from brain3.block_lm import ThoughtState

    model=tiny();torch.manual_seed(5)
    tokens=torch.randint(1,47,(2,32));anchors=[2,7,11,16,22,27];ticks=5

    produced=copy.deepcopy(model)
    batched=produced.reasoning_logits(
        tokens,anchors=anchors,ticks=ticks,collect_depths=True)['depth_logits']

    reference=copy.deepcopy(model);reference.eval()
    with torch.no_grad():
        addr=reference._apply_growth_gate(reference.encoder.embedding(tokens))
        keys,values=reference._build_bank(addr,addr)
        states=reference.encode_causal_positions(tokens,anchors)
        thought=ThoughtState(state=states,content=states,
                             query=reference._address(addr[:,anchors]),
                             history_mean=states,keys=keys,values=values)
        t=torch.tensor(anchors,dtype=torch.long);src=torch.arange(keys.shape[1])
        causal=src[None,None,:]<t[None,:,None]
        single=[reference.lm_head(states)]
        for _ in range(ticks):
            reference.cognitive_step(thought,allowed_memory=causal)
            single.append(reference.lm_head(thought.state))

    assert len(batched)==len(single)==ticks+1
    for depth,(a,b) in enumerate(zip(batched,single)):
        assert torch.equal(a,b),f'depth {depth} logits changed'

    def per_depth_with_grad():
        m=copy.deepcopy(model);m.train()
        addr=m._apply_growth_gate(m.encoder.embedding(tokens))
        keys,values=m._build_bank(addr,addr)
        states=m.encode_causal_positions(tokens,anchors)
        th=ThoughtState(state=states,content=states,
                        query=m._address(addr[:,anchors]),
                        history_mean=states,keys=keys,values=values)
        t=torch.tensor(anchors,dtype=torch.long);src=torch.arange(keys.shape[1])
        causal=src[None,None,:]<t[None,:,None]
        out=[m.lm_head(states)]
        for _ in range(ticks):
            m.cognitive_step(th,allowed_memory=causal)
            out.append(m.lm_head(th.state))
        return m,out

    def grads(depth_logits,module):
        payload={'anchors':anchors,'depth_logits':depth_logits,'ticks_used':ticks}
        loss,_=multi_depth_reasoning_loss(payload,tokens,record_stats=False)
        loss.backward()
        return float(loss),{n:p.grad.detach().clone()
                            for n,p in module.named_parameters() if p.grad is not None}

    batched_module=copy.deepcopy(model);batched_module.train()
    batched_out=batched_module.reasoning_logits(
        tokens,anchors=anchors,ticks=ticks,collect_depths=True)
    lb,gb=grads(batched_out['depth_logits'],batched_module)

    ref_module,single_grad=per_depth_with_grad()
    lr,gr=grads(single_grad,ref_module)

    assert abs(lb-lr)<2e-5
    assert gb and set(gb)==set(gr)
    for name in gr:
        scale=max(1e-8,float(gr[name].abs().max()))
        assert float((gr[name]-gb[name]).abs().max())/scale<1e-4,name

@pytest.mark.parametrize('mode',['full','off','shuffle'])
def test_sparse_pre_projection_matches_full_projection_outputs_and_gradients(mode):
    a=tiny();b=copy.deepcopy(a)
    b.encode_causal_positions=lambda tokens,positions:b.encode_causal_sequence(tokens)[:,positions]
    x=torch.randint(1,47,(2,32))
    torch.manual_seed(200);oa=a.reasoning_logits(x,ticks=3,collect_depths=True,retrieval_mode=mode)
    torch.manual_seed(200);ob=b.reasoning_logits(x,ticks=3,collect_depths=True,retrieval_mode=mode)
    for left,right in zip(oa['depth_logits'],ob['depth_logits']):assert torch.allclose(left,right,atol=2e-6)
    la,_=multi_depth_reasoning_loss(oa,x,record_stats=False);lb,_=multi_depth_reasoning_loss(ob,x,record_stats=False)
    la.backward();lb.backward()
    for (name,pa),(_,pb) in zip(a.named_parameters(),b.named_parameters()):
        if pa.grad is None:assert pb.grad is None,name
        else:assert torch.allclose(pa.grad,pb.grad,atol=3e-6,rtol=3e-4),name

def test_adaptive_reasoning_uses_observable_uncertainty_and_valid_depth():
    model=tiny();x=torch.randint(1,47,(1,32));choices=(1,2,3,4,6,8)
    output=model.reasoning_logits(x,adaptive_ticks=choices,adaptive_power=2.0,collect_depths=True)
    assert output['ticks_used'] in choices
    assert len(output['depth_logits'])==output['ticks_used']+1
    assert 0.0<=output['uncertainty_entropy_ratio']<=1.0
    loss,_=multi_depth_reasoning_loss(output,x,record_stats=False);loss.backward()
    assert torch.isfinite(loss)

def test_reasoning_depth_quota_has_exact_floor_counts_and_resume_is_index_stable():
    depths=(1,2,3,4,6,8);weights=(5,4,4,3,2,2)
    cycle=[reasoning_depth_floor(i,depths,weights) for i in range(sum(weights))]
    assert {depth:cycle.count(depth) for depth in depths}==dict(zip(depths,weights))
    assert [reasoning_depth_floor(i,depths,weights) for i in range(7,20)]==cycle[7:]

def test_full_exposure_depth_quota_prioritizes_16_ticks_without_starving_shallow_depths():
    depths=(1,2,4,8,16);weights=(1,1,2,4,8)
    cycle=[reasoning_depth_floor(i,depths,weights) for i in range(sum(weights))]
    assert {depth:cycle.count(depth) for depth in depths}==dict(zip(depths,weights))
    assert cycle.count(16)==sum(weights)//2

def test_rejection_anchor_windows_are_contiguous_bounded_and_budgeted():
    model=tiny();anchors=model.pick_anchor_windows(64,7,window_tokens=2)
    assert len(anchors)==4
    assert all(0<=anchor<=62 for anchor in anchors)
    for start in range(0,len(anchors),2):
        assert anchors[start:start+2]==list(range(anchors[start],anchors[start]+2))

def test_causal_rejection_selects_only_helpful_same_f_depths():
    tokens=torch.tensor([[1,2,3,4,5]])
    anchors=[0,1,2,3];vocab=8
    zero=torch.zeros((1,4,vocab),requires_grad=True)
    depth1=torch.zeros((1,4,vocab),requires_grad=True)
    depth2=torch.zeros((1,4,vocab),requires_grad=True)
    targets=tokens[:,1:][:,anchors]
    with torch.no_grad():
        # depth1 wins the first 2-token continuation; depth2 wins the second.
        for index,target in enumerate(targets[0].tolist()):
            if index<2:depth1[0,index,target]=4.
            else:depth2[0,index,target]=4.
    result={'anchors':anchors,'depth_logits':[zero,depth1,depth2],'ticks_used':2}
    replay,stats=causal_rejection_reasoning_loss(
        result,tokens,candidate_depths=(1,2),window_tokens=2,min_gain_ce=.05)
    assert stats['windows']==2 and stats['accepted_windows']==2
    assert stats['selected_depth_counts']=={'1':1,'2':1}
    assert stats['mean_gain_ce']>0
    replay.backward()
    assert depth1.grad is not None and depth2.grad is not None
    assert zero.grad is None or torch.count_nonzero(zero.grad)==0

def test_causal_rejection_can_defer_training_stats_without_changing_credit():
    tokens=torch.tensor([[1,2,3,4,5]])
    anchors=[0,1,2,3];vocab=8
    zero=torch.zeros((1,4,vocab),requires_grad=True)
    depth1=torch.zeros((1,4,vocab),requires_grad=True)
    depth2=torch.zeros((1,4,vocab),requires_grad=True)
    targets=tokens[:,1:][:,anchors]
    with torch.no_grad():
        for index,target in enumerate(targets[0].tolist()):
            if index<2:depth1[0,index,target]=4.
            else:depth2[0,index,target]=4.
    result={'anchors':anchors,'depth_logits':[zero,depth1,depth2],'ticks_used':2}
    replay,stats=causal_rejection_reasoning_loss(
        result,tokens,candidate_depths=(1,2),window_tokens=2,
        min_gain_ce=.05,record_stats=False)
    device=stats['_device_stats']
    assert stats['windows']==2
    assert int(device['accepted_windows'])==2
    assert {name:int(value) for name,value in device['selected_depth_counts'].items()}=={'1':1,'2':1}
    assert float(device['accepted_gain_sum'])>0
    replay.backward()
    assert depth1.grad is not None and depth2.grad is not None

def test_reasoning_forward_cannot_see_future_tokens_used_by_rejection_judge():
    model=tiny();torch.manual_seed(77)
    left=torch.randint(1,47,(1,32));right=left.clone();anchor=13
    right[:,anchor+1:]=torch.randint(1,47,right[:,anchor+1:].shape)
    a=model.reasoning_logits(left,anchors=[anchor],ticks=2,collect_depths=True)
    b=model.reasoning_logits(right,anchors=[anchor],ticks=2,collect_depths=True)
    for la,lb in zip(a['depth_logits'],b['depth_logits']):
        assert torch.allclose(la,lb,atol=1e-6,rtol=1e-6)

def test_lr_schedule_and_data_cursor_are_resume_invariant():
    plan={'warmup_blocks':64}
    assert total_updates(4096,4)==5120
    assert update_slot(4,4096,4)==(0,3,'reasoning')
    assert update_slot(5120,4096,4)==(1,0,'language')
    assert learning_rate(0,1e-4,plan)==pytest.approx(1e-4/64)
    assert learning_rate(100,1e-4,plan)==1e-4
    assert learning_rate(4095,1e-4,plan)==1e-4
    before=[learning_rate(i,1e-4,plan) for i in range(4096)]
    resumed=[learning_rate(i,1e-4,plan) for i in range(2048,4096)]
    assert before[2048:]==resumed


def test_lr_adaptation_is_serialized_with_structural_transactions_not_full_gate():
    assert foundation_lr_stage(
        schedule_ready=True, full_window=True,
        repair_active=False, cognitive_training_active=False,
    ) == 'foundation'
    assert foundation_lr_stage(
        schedule_ready=True, full_window=True,
        repair_active=True, cognitive_training_active=False,
    ) == 'foundation_schedule'
    assert foundation_lr_stage(
        schedule_ready=True, full_window=True,
        repair_active=False, cognitive_training_active=True,
    ) == 'foundation_schedule'
    assert foundation_lr_stage(
        schedule_ready=False, full_window=True,
        repair_active=False, cognitive_training_active=False,
    ) == 'foundation_schedule'

def test_lr_evidence_is_bound_to_one_current_training_contract():
    plan={
        'identity':'a'*64,'language_ratio':4,
        'reasoning_adaptive_ticks':[1,2,3,4,6,8],
        'reasoning_depth_weights':[5,4,4,3,2,2],
        'reasoning_uncertainty_power':2.0,
        'reasoning_rejection_window_tokens':4,
        'reasoning_rejection_weight':.2,
        'reasoning_rejection_min_gain_ce':.05,
    }
    objective=foundation_objective_identity(plan)
    changed=dict(plan,reasoning_rejection_weight=.3)
    assert objective!=foundation_objective_identity(changed)
    contract=controller_contract_identity(objective,'heldout-A',3e-6)
    state=LREfficiency(contract_identity=contract,current_factor=.23,stable_factor=.23).snapshot()
    assert state['schema']=='brain3-validation-speed-lr'
    assert 'factor_index' not in state
    assert LREfficiency.restore(state,contract_identity=contract).factor==pytest.approx(.23)
    other=controller_contract_identity(objective,'heldout-B',3e-6)
    with pytest.raises(ValueError):LREfficiency.restore(state,contract_identity=other)

def test_continuation_course_start_lr_is_explicit_and_validated():
    plan={
        'schema':'brain3-clean-pretraining','initialization':'continue_current_foundation',
        'identity':'a'*64,'checkpoint':'brain3.pt','course_number':2,
        'predecessor_plan_identity':'b'*64,'predecessor_corpus_id':'c'*64,
        'course_receipt':'d'*64,'base_dim':1024,'target_dim':4096,'epochs':1,
        'language_ratio':4,'warmup_blocks':1,'gate_blocks':1,'eval_every':256,'save_every':512,
        'lr_control':'heldout_validation_only','selected_lr':3e-6,'course_start_lr':1e-6,
        'max_grad_rms':.00055,'emergency_grad_norm':30.,'validation_blocks':24,
        'validation_domain_count':12,'competency_guard_ce':.025,
        'source_catastrophe_guard_ce':.10,
        'validation_tokens':4096,'validation_reasoning_anchors':15,
        'validation_reasoning_depths':[0,1,2,3,4,6,8],
        'reasoning_adaptive_ticks':[1,2,3,4,6,8],
        'reasoning_uncertainty_power':2.,'reasoning_depth_weights':[5,4,4,3,2,2],
        'reasoning_rejection_window_tokens':4,'reasoning_rejection_weight':.2,
        'reasoning_rejection_min_gain_ce':.05,'validation_rejection_windows':4,
        'competency_groups':{'x':{'domains':['x'],'target_ppl':None}},
    }
    assert validate_plan(dict(plan))['course_start_lr']==1e-6
    with pytest.raises(ValueError,match='course-start'):
        validate_plan(dict(plan,course_start_lr=0.))

def test_capability_guard_allows_source_rebalancing_but_stops_capability_or_source_collapse():
    reference={
        'identity':'fixed',
        'language_domain_ce':{'web_zh':6.0,'clean_zh':6.0,'en':3.0},
        'competency_ce':{'chinese_core':6.0,'english_core':3.0},
    }
    rebalanced={
        'identity':'fixed',
        'language_domain_ce':{'web_zh':6.06,'clean_zh':5.96,'en':3.0},
        'competency_ce':{'chinese_core':6.01,'english_core':3.0},
    }
    passed,domains,groups=capability_guard(reference,rebalanced,.025,.10)
    assert passed and domains['web_zh']==pytest.approx(.06) and groups['chinese_core']==pytest.approx(.01)

    capability_bad=copy.deepcopy(rebalanced)
    capability_bad['competency_ce']['chinese_core']=6.03
    assert not capability_guard(reference,capability_bad,.025,.10)[0]

    source_bad=copy.deepcopy(rebalanced)
    source_bad['language_domain_ce']['web_zh']=6.11
    source_bad['competency_ce']['chinese_core']=6.01
    assert not capability_guard(reference,source_bad,.025,.10)[0]

def test_checkpoint_clock_sidecar_is_bound_to_actual_file(tmp_path):
    model=tiny();opt=DMLFriendlyAdamW(model.parameters())
    cp=build_ckpt(model,opt,config=model.config,global_step=1,seen_tokens=10,epoch=0,shard=0,block_offset=1,
        extra={'clean_pretraining':{'clocks':{'training':1.,'validation':2.,'persistence':3.}}})
    path=tmp_path/'brain3.pt';save_ckpt(cp,str(path));meta=json.loads(path.with_suffix('.meta.json').read_text())
    assert meta['checkpoint_mtime_ns']==path.stat().st_mtime_ns
    assert meta['checkpoint_bytes']==path.stat().st_size
    assert meta['runtime_clocks']['persistence']>3.

def test_streamed_checkpoint_is_normal_mmap_readable_full_state(tmp_path):
    model=tiny();opt=DMLFriendlyAdamW(model.parameters())
    x=torch.randint(1,47,(1,24));out=model.reasoning_logits(x,ticks=2,collect_depths=True)
    loss,_=multi_depth_reasoning_loss(out,x,record_stats=False);loss.backward();opt.step()
    cp=build_ckpt(model,opt,config=model.config,global_step=2,seen_tokens=48,epoch=0,shard=0,block_offset=2,copy_tensors=False)
    path=tmp_path/'streamed.pt';save_ckpt(cp,str(path),stream_tensors=True)
    loaded=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    for name,value in cp['model'].items():assert torch.equal(value,loaded['model'][name]),name
    for key,state in cp['optimizer']['state'].items():
        for field,value in state.items():
            if torch.is_tensor(value):assert torch.equal(value,loaded['optimizer']['state'][key][field])
    assert not list(tmp_path.glob('.checkpoint_stage_*'))



def test_structural_recovery_gate_schedule_and_selection_are_evidence_bound():
    plan={'gate_blocks':16384,'cognitive_gate_start':.25}
    assert cognitive_growth_gate(0,plan,.25)==pytest.approx(.25)
    assert cognitive_growth_gate(8192,plan,.25)==pytest.approx(.625)
    assert cognitive_growth_gate(16384,plan,.25)==pytest.approx(1.)
    scan=[
        {'gate':.1875,'anchor_ce_gain':{'4':.076},'difficulty_best_depth':{'hard':4}},
        {'gate':.25,'anchor_ce_gain':{'4':.0528},'difficulty_best_depth':{'hard':3}},
        {'gate':.3125,'anchor_ce_gain':{'4':.0208},'difficulty_best_depth':{'hard':3}},
    ]
    assert select_recovery_gate(scan,min_gain_ce=.05)==pytest.approx(.25)
    assert select_recovery_gate(scan,min_gain_ce=.05,max_gate=.20)==pytest.approx(.1875)


def test_structural_recovery_gate_control_requires_heldout_evidence():
    plan={
        'reasoning_rejection_min_gain_ce':.05,
        'cognitive_gate_control':{
            'mode':'heldout_probe','step':.03125,'healthy_windows':2,'min_hard_best_depth':2,
        },
    }
    healthy={'anchor_ce_gain':{'4':.0528},'difficulty_depth_curve':{'hard':{'best_depth':3}}}
    weak_gain={'anchor_ce_gain':{'4':.049},'difficulty_depth_curve':{'hard':{'best_depth':3}}}
    shallow={'anchor_ce_gain':{'4':.08},'difficulty_depth_curve':{'hard':{'best_depth':1}}}
    assert cognitive_gate_validation_healthy(healthy,plan) is True
    # Foundation capacity admission must not require post-training reasoning
    # gains or a prescribed optimal depth. Relative guards run at the trainer.
    assert cognitive_gate_validation_healthy(weak_gain,plan) is True
    assert cognitive_gate_validation_healthy(shallow,plan) is True
    assert cognitive_gate_validation_healthy({'anchor_ce_gain': {'4': float('nan')}},plan) is False
    assert cognitive_gate_probe_candidate(.25,plan)==pytest.approx(.28125)
    assert cognitive_gate_probe_candidate(.99,plan)==pytest.approx(1.0)
    assert cognitive_gate_probe_candidate(.25,plan,step=1/1024)==pytest.approx(.25+1/1024)
    assert cognitive_gate_fallback_candidate(.25,plan)==pytest.approx(.21875)
    assert cognitive_gate_fallback_candidate(.01,plan)==pytest.approx(0.0)


def test_fixed_domain_sampling_is_truly_balanced_with_unequal_source_ranges():
    ranges=[('chinese',0,8192),('english',8192,16384),('math',16384,32768),('code',32768,49152)]
    weights={name:.25 for name,_,_ in ranges}
    order=curriculum_epoch_order(ranges,weights,17)
    counts={name:0 for name in weights}
    for row in order:
        for name,start,end in ranges:
            if start <= int(row) < end:
                counts[name]+=1
                break
    assert counts=={name:12288 for name in weights}


def test_structural_recovery_plan_contract_requires_formal_event_and_fixed_sampling():
    plan={
        'schema':'brain3-clean-pretraining','initialization':'continue_current_foundation',
        'identity':'a'*64,'checkpoint':'brain3.pt','course_number':17,
        'predecessor_plan_identity':'b'*64,'predecessor_corpus_id':'c'*64,
        'course_receipt':'d'*64,'base_dim':1024,'target_dim':4096,'epochs':1,
        'language_ratio':4,'warmup_blocks':1,'gate_blocks':16384,'eval_every':1024,'save_every':2048,
        'lr_control':'heldout_validation_only','selected_lr':1.5e-6,'course_start_lr':1e-6,
        'max_grad_rms':.001,'emergency_grad_norm':60.,'validation_blocks':64,
        'validation_domain_count':4,'competency_guard_ce':.025,'source_catastrophe_guard_ce':.10,
        'validation_tokens':4096,'validation_reasoning_anchors':15,
        'validation_reasoning_depths':[0,1,2,3,4,6,8],
        'reasoning_adaptive_ticks':[1,2,3,4,6,8],
        'reasoning_uncertainty_power':2.,'reasoning_depth_weights':[5,4,4,3,2,2],
        'reasoning_rejection_window_tokens':4,'reasoning_rejection_weight':.2,
        'reasoning_rejection_min_gain_ce':.05,'validation_rejection_windows':4,
        'competency_groups':{name+'_core':{'domains':[name],'target_ppl':None}
                             for name in ('chinese','english','math','code')},
        'course_mode':'capability_recovery',
        'recovery_competencies':['recurrent_depth_4','recurrent_depth_6','recurrent_depth_8'],
        'cognitive_gate_start':.25,'recovery_event_identity':'e'*64,
        'cognitive_gate_control':{
            'mode':'heldout_probe','step':.03125,'healthy_windows':2,'min_hard_best_depth':2,
        },
        'domain_sampling_weights':{name:.25 for name in ('chinese','english','math','code')},
    }
    assert validate_plan(dict(plan))['cognitive_gate_start']==pytest.approx(.25)
    with pytest.raises(ValueError,match='recalibration event'):
        validate_plan(dict(plan,recovery_event_identity='bad'))
    with pytest.raises(ValueError,match='probe step'):
        validate_plan(dict(plan,cognitive_gate_control=dict(plan['cognitive_gate_control'],step=0)))
    curriculum={
        'priority_domain':'chinese','priority_weights':{name:.25 for name in ('chinese','english','math','code')},
        'balanced_weights':{name:.25 for name in ('chinese','english','math','code')},
        'priority_lr_multiplier':1.,'ramp_language_blocks':1,'release_confirmations':2,
        'release_priority_ce_gain':.1,
    }
    with pytest.raises(ValueError,match='mutually exclusive'):
        validate_plan(dict(plan,domain_curriculum=curriculum))

    full=dict(plan)
    full.update(
        cognitive_gate_control={'mode':'full_exposure'},
        reasoning_adaptive_ticks=[1,2,4,8,16],
        reasoning_depth_weights=[1,1,2,4,8],
        validation_reasoning_depths=[0,1,2,4,8,16],
        lr_depth_weights={'language':.35,'1':.05,'2':.05,'4':.10,'8':.15,'16':.30},
    )
    assert validate_plan(full)['cognitive_gate_control']=={'mode':'full_exposure'}
    with pytest.raises(ValueError,match='accepts no probe parameters'):
        validate_plan(dict(full,cognitive_gate_control={'mode':'full_exposure','step':.125}))


# ---- the depth instrument rides the reasoning update, off by default -------

LADDER=(1,2,4)

def instrument(spec,dim=8):
    return DepthInstrument(
        depth_instrument_plan({'depth_classifier':spec}),DepthLabel(LADDER),dim,
        device=torch.device('cpu'))

def reasoning_update(plan_key=None,*,direct=False):
    """One whole reasoning update, exactly as `train_segment` drives it."""
    torch.manual_seed(31)
    model=tiny();opt=DMLFriendlyAdamW(model.parameters(),lr=1e-3,weight_decay=0.)
    x=torch.randint(1,47,(1,32))
    output=model.reasoning_logits(
        x,anchors=model.pick_anchor_windows(32,3,window_tokens=2),ticks=4,
        collect_depths=True)
    if direct:
        base,_=multi_depth_reasoning_loss(output,x,protect_early=.12,record_stats=False)
        probe=None
    else:
        spec=depth_instrument_plan({'depth_classifier':plan_key} if plan_key else {})
        probe=DepthInstrument(spec,DepthLabel(LADDER),model.config.dim,
                              device=torch.device('cpu')) if spec is not None else None
        base=reasoning_update_with_depth_instrument(
            output,x,protect_early=.12,ticks=4,probe=probe)
    replay,_=causal_rejection_reasoning_loss(
        output,x,candidate_depths=LADDER,window_tokens=2,min_gain_ce=.05,record_stats=False)
    loss=base+.2*replay
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    event=probe.due_event() if probe is not None else None
    return model,float(loss),probe,event

def depth_rollout(model,x,anchors,ticks=4):
    return model.reasoning_logits(x,anchors=anchors,ticks=ticks,collect_depths=True)

def test_default_depth_stats_are_exactly_the_contract_they_always_were():
    torch.manual_seed(9)
    off=copy.deepcopy(tiny());on=copy.deepcopy(off)
    x=torch.randint(1,47,(2,32));anchors=[2,7,11,16]
    loss_off,stats_off=multi_depth_reasoning_loss(
        depth_rollout(off,x,anchors),x,record_stats=False)
    loss_on,stats_on=multi_depth_reasoning_loss(
        depth_rollout(on,x,anchors),x,record_stats=False,collect_depth_ce=True)
    assert stats_off=={'depths':5}
    assert set(stats_on)=={'depths','depth_ce'}
    assert torch.equal(loss_off.detach(),loss_on.detach())
    loss_off.backward();loss_on.backward()
    for (name,pa),(_,pb) in zip(off.named_parameters(),on.named_parameters()):
        if pa.grad is None:assert pb.grad is None,name
        else:assert torch.equal(pa.grad,pb.grad),name
    rich=multi_depth_reasoning_loss(depth_rollout(off,x,anchors),x)[1]
    assert set(rich)=={'depths','early_ce','deep_ce','overthink_penalty'}

def test_collected_depth_ce_is_a_detached_device_tensor_of_depths_by_anchors():
    model=tiny();x=torch.randint(1,47,(2,32));anchors=[2,7,11,16]
    output=depth_rollout(model,x,anchors)
    for record_stats in (True,False):
        _,stats=multi_depth_reasoning_loss(
            copy.copy(output),x,record_stats=record_stats,collect_depth_ce=True)
        depth_ce=stats['depth_ce']
        assert depth_ce.shape==(5,2*len(anchors))
        assert depth_ce.requires_grad is False and depth_ce.grad_fn is None
        assert depth_ce.device==output['logits'].device
        assert torch.allclose(depth_ce[0],torch.nn.functional.cross_entropy(
            output['depth_logits'][0].reshape(-1,output['depth_logits'][0].shape[-1]),
            x[:,1:][:,anchors].reshape(-1),reduction='none').reshape(2*len(anchors)))

def test_asking_for_the_matrix_adds_no_device_to_host_copy():
    model=tiny();x=torch.randint(1,47,(2,32));anchors=[2,7,11,16]
    output=depth_rollout(model,x,anchors)
    calls=[];original=torch.Tensor.cpu
    def counting_cpu(self,*args,**kwargs):
        calls.append(1);return original(self,*args,**kwargs)
    torch.Tensor.cpu=counting_cpu
    try:
        multi_depth_reasoning_loss(copy.copy(output),x,record_stats=False)
        assert calls==[]
        _,stats=multi_depth_reasoning_loss(
            copy.copy(output),x,record_stats=False,collect_depth_ce=True)
        assert calls==[] and stats['depth_ce'].device.type=='cpu'
    finally:
        torch.Tensor.cpu=original

def test_the_absent_plan_key_is_a_strict_no_op():
    assert depth_instrument_plan({}) is None
    assert depth_instrument_plan({'depth_classifier':False}) is None
    assert depth_instrument_plan({'depth_classifier':{'enabled':False}}) is None
    with pytest.raises(ValueError,match='depth classifier'):
        depth_instrument_plan({'depth_classifier':{'enabled':True,'stride':4}})
    with pytest.raises(ValueError,match='depth classifier'):
        depth_instrument_plan({'depth_classifier':{}})
    reference,reference_loss,probe,event=reasoning_update(direct=True)
    ordinary,ordinary_loss,off_probe,off_event=reasoning_update(None)
    assert probe is None and off_probe is None and off_event is None
    assert ordinary_loss==reference_loss
    for (name,pa),(_,pb) in zip(reference.named_parameters(),ordinary.named_parameters()):
        assert torch.equal(pa,pb),name

def test_the_instrument_cannot_move_the_foundation_loss_or_the_weights():
    enabled,enabled_loss,probe,event=reasoning_update({'enabled':True,'telemetry_every':1})
    reference,reference_loss,_,_=reasoning_update(direct=True)
    assert enabled_loss==reference_loss
    for (name,pa),(_,pb) in zip(reference.named_parameters(),enabled.named_parameters()):
        assert torch.equal(pa,pb),name
    assert probe.classifier.steps==1 and probe.updates==1
    assert torch.count_nonzero(probe.classifier.head.weight)>0
    assert event is not None and event['window_rollouts']==1

def test_the_instrument_travels_in_extra_and_never_enters_model_state(tmp_path):
    model=tiny();opt=DMLFriendlyAdamW(model.parameters(),lr=1e-3)
    probe=instrument({'enabled':True})
    x=torch.randint(1,47,(1,32))
    output=model.reasoning_logits(x,ticks=4,collect_depths=True)
    reasoning_update_with_depth_instrument(
        output,x,protect_early=.12,ticks=4,probe=probe).backward()
    opt.step()
    extra=stamp_stage({},LearningStage.FOUNDATION_PRETRAINING)
    extra[DEPTH_CLASSIFIER_KEY]=probe.stash()
    cp=build_ckpt(model,opt,config=model.config,global_step=1,seen_tokens=32,epoch=0,shard=0,
                  block_offset=1,extra=extra,copy_tensors=False)
    assert not set(cp['model'])&set(probe.classifier.state_dict())
    path=tmp_path/'brain3.pt';save_ckpt(cp,str(path))
    loaded=torch.load(path,map_location='cpu',weights_only=False)
    tiny().load_state_dict(loaded['model'],strict=True)
    assert validate_checkpoint_contract(loaded['extra']) is LearningStage.FOUNDATION_PRETRAINING
    resumed=instrument({'enabled':True});resumed.adopt(loaded['extra'])
    assert resumed.updates==1 and resumed.labelled==len(output['anchors'])
    for name,value in probe.classifier.state_dict().items():
        assert torch.equal(resumed.classifier.state_dict()[name],value)
    resumed.adopt({'learning_stage':'foundation_pretraining'})
    assert resumed.updates==0 and resumed.classifier.steps==0
    assert torch.count_nonzero(resumed.classifier.head.weight)==0

def test_resuming_a_segment_adopts_the_instrument_from_the_same_extra():
    torch.manual_seed(41)
    probe=instrument({'enabled':True})
    probe.observe(torch.rand(4,4)+1.,torch.randn(1,4,8),4)
    extra={DEPTH_CLASSIFIER_KEY:probe.stash()}
    fresh=DepthInstrument(
        depth_instrument_plan({'depth_classifier':{'enabled':True}}),DepthLabel(LADDER),8,
        device=torch.device('cpu'),extra=extra)
    assert fresh.updates==probe.updates==1
    assert fresh.labelled==probe.labelled
    for name,value in probe.classifier.state_dict().items():
        assert torch.equal(fresh.classifier.state_dict()[name],value)
    assert DepthInstrument(
        depth_instrument_plan({'depth_classifier':{'enabled':True}}),DepthLabel(LADDER),8,
        device=torch.device('cpu'),extra={}).updates==0

def test_a_changed_tick_ladder_rebirths_the_instrument_born_silent():
    probe=instrument({'enabled':True})
    stale={DEPTH_CLASSIFIER_KEY:probe.stash()}
    probe.adopt(stale)
    assert probe.reborn is False and probe.updates==0
    widened=DepthInstrument(
        depth_instrument_plan({'depth_classifier':{'enabled':True}}),
        DepthLabel((1,2,4,8)),8,device=torch.device('cpu'))
    widened.adopt(stale)
    assert widened.reborn is True and widened.updates==0
    assert widened.classifier.labels.ticks==(1,2,4,8)
    assert widened.classifier.n_classes==5
    assert torch.count_nonzero(widened.classifier.head.weight)==0

def test_depth_classifier_telemetry_reports_everything_it_was_asked_to():
    probe=instrument({'enabled':True})
    torch.manual_seed(5)
    for _ in range(DEPTH_CLASSIFIER_TELEMETRY_DEFAULT-1):
        probe.observe(torch.rand(1,4)+1.,torch.randn(1,4,8),4)
        assert probe.due_event() is None
    probe.observe(torch.tensor([[3.,float('inf'),float('inf'),float('inf')],
                                [3.,float('inf'),float('inf'),float('inf')],
                                [1.,float('inf'),float('inf'),float('inf')],
                                [1.,float('inf'),float('inf'),float('inf')]]),
                  torch.randn(1,4,8),2)
    event=probe.due_event()
    assert set(event)>={'anchors_seen','labelled','rolling_accuracy','per_class_accuracy',
                        'ticks_used_histogram','predicted_class_histogram'}
    assert event['telemetry_every']==DEPTH_CLASSIFIER_TELEMETRY_DEFAULT
    assert event['window_rollouts']==DEPTH_CLASSIFIER_TELEMETRY_DEFAULT
    assert event['anchors_seen']==4*DEPTH_CLASSIFIER_TELEMETRY_DEFAULT
    # Only the first of the four anchors had a usable column; the other three
    # were never observed at all and must not be relabelled as depth 0.
    assert event['labelled']==event['anchors_seen']-3
    assert event['unlabelled']==3
    assert event['window_labelled']==61
    assert sum(event['ticks_used_histogram'].values())==DEPTH_CLASSIFIER_TELEMETRY_DEFAULT
    assert event['ticks_used_histogram']['2']==1
    assert sum(event['predicted_class_histogram'].values())==event['window_labelled']
    assert sum(event['labelled_class_histogram'].values())==event['window_labelled']
    assert event['labelled_class_histogram']['2']==1
    assert event['rolling_accuracy']==event['window_correct']/event['window_labelled']
    assert event['per_class_accuracy']['2']['support']==1
    assert event['per_class_accuracy']['3']['accuracy'] is None
    assert event['per_class_accuracy']['3']['support']==0
    json.dumps({'event':'depth_classifier','global_step':3,'cursor':9,**event},allow_nan=False)
    assert probe.due_event() is None
    probe.observe(torch.rand(1,4)+1.,torch.randn(1,4,8),4)
    assert probe.due_event() is None

def test_the_depth_event_cannot_overwrite_the_telemetry_envelope(tmp_path):
    from brain3.train_telemetry import TrainingTelemetry

    probe=instrument({'enabled':True,'telemetry_every':1})
    probe.observe(torch.rand(1,4)+1.,torch.randn(1,4,8),4)
    path=tmp_path/'training.jsonl'
    telemetry=TrainingTelemetry(path,run='r',checkpoint=str(tmp_path/'brain3.pt'),
                                corpus_id='c',train_path=str(path),val_path=None,
                                initial_step=0,model_dim=8,seed=0)
    event=probe.due_event()
    telemetry.log('depth_classifier',global_step=3,cursor=9,mode='reasoning',**event)
    telemetry.close()
    line=json.loads(path.read_text(encoding='utf-8').strip().splitlines()[-1])
    assert line['schema']=='brain3-training-telemetry/v1'
    assert line['event']=='depth_classifier'
    assert (line['global_step'],line['cursor'],line['mode'])==(3,9,'reasoning')
    assert line['instrument_schema']=='brain3-depth-classifier/v1'
    assert line['anchors_seen']==4 and line['labelled']==4

def test_anytime_and_stop_supervision_are_finite_and_trainable():
    """A continuous thinker is paid for stopping and for never degrading late."""
    model = tiny()
    x = torch.randint(1, 47, (1, 32))
    out = model.reasoning_logits(x, ticks=2, collect_depths=True)
    loss, stats = multi_depth_reasoning_loss(
        out, x, record_stats=True, anytime_margin=0.15,
        anytime_weight=0.5, stop_weight=0.25,
    )
    assert torch.isfinite(loss)
    assert math.isfinite(stats["anytime_penalty"]) and stats["anytime_penalty"] >= 0
    assert math.isfinite(stats["stop_loss"]) and stats["stop_loss"] >= 0
    loss.backward()
    assert model.cognitive_stop_head.weight.grad is not None
    assert torch.isfinite(model.cognitive_stop_head.weight.grad).all()
