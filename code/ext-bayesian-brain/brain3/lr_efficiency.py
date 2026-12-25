"""Foundation LR control: hold useful progress, probe only after a persistent plateau.
One live model/Adam; fixed heldout next-token CE and active training time.
"""
from dataclasses import dataclass,field,asdict
import hashlib
import json
import math
import numpy as np
from .pretraining_policy import LR_OBJECTIVE_WEIGHTS

FOUNDATION_SCHEMA='brain3-clean-foundation-fullcontext-validation/v3'
STATE_SCHEMA='brain3-validation-speed-lr'
RULE='hold_progress_probe_plateau'
MIN_EFFECTIVE_LR=2e-7
MAX_EFFECTIVE_LR=8e-6
UP_PROBE_MULTIPLIER=1.20
HIGH_LOSS_UP_PROBE_MULTIPLIER=1.10
DOWN_PROBE_MULTIPLIER=0.90
TIME_PRIORITY_FAST_REJECT_GAIN=-.005
HIGH_LOSS_DOMAIN_CE=5.5
HIGH_LOSS_MIN_FACTOR=4.0

def controller_contract_identity(objective_identity,validation_identity,nominal_lr,domain_weights=None):
    weights=json.dumps(domain_weights or {},sort_keys=True,separators=(',',':'))
    raw=f'{objective_identity}|{validation_identity}|{float(nominal_lr):.17g}|{weights}'.encode('utf-8')
    return hashlib.sha256(raw).hexdigest()

def _domain_weights(value,weights):
    domains=value.get('language_domain_ce') or {}
    names=value.get('domain_order')
    if (not names or len(names)!=len(set(names)) or set(names)!=set(domains)
            or set(weights)!=set(domains)):
        raise ValueError('weighted objective requires explicit matching domain order')
    values=np.asarray([weights[name] for name in names],dtype=np.float64)
    if not np.isfinite(values).all() or (values<=0).any() or abs(float(values.sum())-1.)>1e-9:
        raise ValueError('invalid objective domain weights')
    return values

def metric_ce(value,key,domain_weights=None):
    if not domain_weights:return float(value['mean_ce'][key])
    weights=_domain_weights(value,domain_weights)
    data=np.asarray((value.get('per_block_ce') or {}).get(key,[]),dtype=np.float64)
    if (data.shape!=(value['blocks'],) or len(data)%len(weights)
            or not np.isfinite(data).all() or (data<=0).any()):
        raise ValueError('weighted objective requires complete finite block losses')
    return float(data.reshape(-1,len(weights)).mean(axis=0)@weights)

def objective(value,domain_weights=None,depth_weights=None):
    depth_weights = depth_weights or LR_OBJECTIVE_WEIGHTS
    if (not isinstance(value,dict) or value.get('schema')!=FOUNDATION_SCHEMA
            or not value.get('identity') or value.get('blocks',0)<=0
            or value.get('tokens_per_block')!=4096):
        raise ValueError('invalid fixed foundation validation')
    ce=value.get('mean_ce') or {};domains=value.get('language_domain_ce') or {}
    groups=value.get('competency_ce') or {};domain_count=len(domains)
    if (domain_count<1 or value['blocks']%domain_count
            or any(not math.isfinite(float(v)) or float(v)<=0 for v in domains.values())):
        raise ValueError('invalid foundation domain CE')
    if not groups or any(not math.isfinite(float(v)) or float(v)<=0 for v in groups.values()):
        raise ValueError('invalid foundation competency CE')
    if any(k not in ce or not math.isfinite(float(ce[k])) or float(ce[k])<=0 for k in depth_weights):
        raise ValueError('invalid foundation CE')
    return sum(w*metric_ce(value,k,domain_weights) for k,w in depth_weights.items())

def paired_intervals(before,after,domain_weights=None,depth_weights=None):
    depth_weights = depth_weights or LR_OBJECTIVE_WEIGHTS
    """Stratified paired block bootstrap; no model updates or training RNG."""
    old=before.get('per_block_ce');new=after.get('per_block_ce')
    if not old or not new:
        if domain_weights:raise ValueError('weighted intervals require block losses')
        return None
    count=after['blocks'];domain_count=len(after.get('language_domain_ce') or {})
    if (domain_count<1 or before['blocks']!=count or count%domain_count
            or set(before.get('language_domain_ce') or {})!=set(after.get('language_domain_ce') or {})):
        raise ValueError('changed paired validation size')
    weights=np.full(domain_count,1./domain_count)
    if domain_weights:
        weights=_domain_weights(after,domain_weights)
        if before.get('domain_order')!=after.get('domain_order'):
            raise ValueError('changed paired domain order')
        _domain_weights(before,domain_weights)
    deltas={}
    for key in depth_weights:
        a=np.asarray(old[key],dtype=np.float64);b=np.asarray(new[key],dtype=np.float64)
        if a.shape!=(count,) or b.shape!=(count,) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('invalid paired block CE')
        deltas[key]=a-b
    draws=np.random.default_rng(20261014).integers(
        0,count//domain_count,size=(512,domain_count,count//domain_count))
    domain_axis=np.arange(domain_count)[None,:,None]
    def interval(delta):
        strata=delta.reshape(-1,domain_count).T
        boot=strata[domain_axis,draws].mean(axis=2)@weights
        return [float(v) for v in np.quantile(boot,[.025,.975])]
    return {'weighted':interval(sum(depth_weights[k]*deltas[k] for k in depth_weights)),
            'language':interval(deltas['language']),
            'method':'95pct_stratified_paired_block_bootstrap','replicates':512,
            'domain_weights':dict(domain_weights or {})}

@dataclass
class LREfficiency:
    contract_identity:str=''
    last_canary:dict|None=None
    last_unix:float|None=None
    last_cursor:int|None=None
    completed_windows:int=0
    history:list=field(default_factory=list)
    bad_windows:int=0
    profile:str='foundation'
    rule:str=RULE
    current_factor:float=1.0
    stable_factor:float=1.0
    nominal_lr:float=3e-6
    hold_windows:int=0
    plateau_windows:int=0
    cooldown_windows:int=0
    probe:dict|None=None
    probe_failures:int=0
    best_ce:float|None=None
    next_probe_direction:str='up'
    failed_directions:list=field(default_factory=list)
    rollback_pending:dict|None=None
    failure_reference_ce:float|None=None
    domain_weights:dict=field(default_factory=dict)
    depth_weights:dict=field(default_factory=dict)

    def __post_init__(self):
        if self.profile!='foundation' or self.rule!=RULE:raise ValueError('only the current foundation LR policy is supported')
        if (len(self.contract_identity)!=64
                or any(ch not in '0123456789abcdef' for ch in self.contract_identity.lower())):
            raise ValueError('invalid LR controller contract identity')
        if (not math.isfinite(self.current_factor) or self.current_factor<=0
                or not math.isfinite(self.stable_factor) or self.stable_factor<=0):
            raise ValueError('invalid factor')
        if self.depth_weights and (any(not math.isfinite(v) or v <= 0 for v in self.depth_weights.values())
                                   or abs(sum(self.depth_weights.values())-1.) > 1e-9):
            raise ValueError('invalid LR depth weights')

    @property
    def factor(self):return self.current_factor

    def learning_rate(self,base_lr,*,stage):
        v=float(base_lr)
        if not math.isfinite(v) or v<=0:raise ValueError('invalid base LR')
        self.nominal_lr=v
        return max(MIN_EFFECTIVE_LR,min(MAX_EFFECTIVE_LR,v*self.factor)) if stage=='foundation' else v

    def _bounded(self,factor):return max(MIN_EFFECTIVE_LR/self.nominal_lr,min(MAX_EFFECTIVE_LR/self.nominal_lr,factor))

    def _priority_domain(self,canary):
        if not self.domain_weights:return None
        name=max(self.domain_weights,key=self.domain_weights.get)
        if self.domain_weights[name]<.5:return None
        domains=canary.get('language_domain_ce') or {}
        return name if name in domains else None

    def _high_loss_recovery(self,canary):
        name=self._priority_domain(canary)
        return bool(name is not None and float(canary['language_domain_ce'][name])>=HIGH_LOSS_DOMAIN_CE)

    def observe(self,canary,*,unix,cursor,stage,time_priority=False):
        ce=objective(canary,self.domain_weights,self.depth_weights);unix=float(unix);cursor=int(cursor)
        if not math.isfinite(unix) or cursor<0:raise ValueError('invalid active training time/cursor')
        if self.last_cursor is not None and cursor<=self.last_cursor:raise ValueError('non-increasing validation cursor')
        message={'cursor':cursor,'stage':stage,'weighted_ce':ce,'clock':'active_training_seconds','heldout_gradient_used':False,
                 'objective_domain_weights':dict(self.domain_weights),
                 'objective_language_ce':metric_ce(canary,'language',self.domain_weights)}
        reason='initialize_heldout_baseline'
        if self.last_canary is not None:
            if canary['identity']!=self.last_canary['identity']:raise ValueError('changed validation identity')
            old=objective(self.last_canary,self.domain_weights,self.depth_weights);dt=unix-self.last_unix
            if dt<=0:raise ValueError('nonpositive active training time')
            before=self.last_canary['language_domain_ce'];now=canary['language_domain_ce']
            before_groups=self.last_canary.get('competency_ce') or {};now_groups=canary.get('competency_ce') or {}
            if set(before)!=set(now):raise ValueError('changed validation domains')
            if set(before_groups)!=set(now_groups) or not now_groups:raise ValueError('changed validation competencies')
            source_regression=max(now[k]-before[k] for k in now)
            capability_regression=max(now_groups[k]-before_groups[k] for k in now_groups)
            priority_domain=self._priority_domain(canary)
            priority_regression=(now[priority_domain]-before[priority_domain]) if priority_domain else 0.
            high_loss_recovery=bool(time_priority and self._high_loss_recovery(canary))
            penalty=.8*max(0.,capability_regression-.025)
            delta=old-ce;lang_delta=metric_ce(self.last_canary,'language',self.domain_weights)-metric_ce(canary,'language',self.domain_weights)
            intervals=paired_intervals(self.last_canary,canary,self.domain_weights,self.depth_weights)
            message['paired_delta_ce_interval']=intervals
            speed=(delta-penalty)*3600/dt
            sample={'cursor':cursor,'stage':stage,'factor':self.factor,
                    'hours':dt/3600,'net_delta_ce':delta,'improvement_ce_per_gpu_hour':delta*3600/dt,
                    'risk_adjusted_ce_per_gpu_hour':speed,
                    'max_capability_regression_ce':capability_regression,
                    'max_source_regression_ce':source_regression,'weighted_ce':ce,
                    'priority_domain':priority_domain,'priority_domain_regression_ce':priority_regression,
                    'high_loss_recovery':high_loss_recovery}
            self.history=(self.history+[sample])[-24:];self.completed_windows+=1;message.update(sample)
            severe=lang_delta<-.01 or capability_regression>.025 or source_regression>.1
            point_bad=delta<-.001 or lang_delta<-.001 or penalty>0
            supported=(intervals['weighted'][1]<0 or intervals['language'][1]<0) if intervals else True
            unhealthy=severe or (point_bad and supported)
            self.bad_windows=self.bad_windows+1 if unhealthy else 0
            if stage!='foundation':reason='scheduled_ramp_or_cooldown_or_partial_window'
            else:
                cooldown_after_move=1 if time_priority else 4
                plateau_required=2 if time_priority else 3
                hold_required=2 if time_priority else 4
                self.hold_windows+=1
                in_cooldown=self.cooldown_windows>0
                if in_cooldown:self.cooldown_windows-=1
                if self.probe is not None:
                    self.probe['windows']+=1
                    self.probe['hours']+=dt/3600
                    self.probe['gain']+=delta-penalty
                    rate=self.probe['gain']/self.probe['hours']
                    origin_intervals=paired_intervals(self.probe['origin_canary'],canary,self.domain_weights,self.depth_weights)
                    confirmed_gain=origin_intervals is None or origin_intervals['weighted'][0]>0
                    fast_confirm=(time_priority and self.probe['windows']>=1 and self.probe['gain']>.001
                                  and rate>=self.probe['reference_speed']*1.1 and confirmed_gain)
                    fast_reject=(time_priority and self.probe['windows']==1
                                 and self.probe['gain']<=TIME_PRIORITY_FAST_REJECT_GAIN)
                    harmful=unhealthy or fast_reject
                    unproven=(self.probe['windows']>=2 and not harmful
                              and (self.probe['gain']<=.001
                                   or rate<self.probe['reference_speed']*1.1
                                   or not confirmed_gain))
                    if harmful:
                        direction=self.probe['direction']
                        if direction not in self.failed_directions:self.failed_directions.append(direction)
                        self.rollback_pending=dict(self.probe)
                        self.current_factor=self.stable_factor;self.probe=None
                        self.probe_failures=len(self.failed_directions);self.cooldown_windows=cooldown_after_move;self.hold_windows=0;self.plateau_windows=0
                        self.next_probe_direction='down' if direction=='up' else 'up'
                        reason='probe_rejected_restore_full_training_origin'
                    elif unproven:
                        # No paired evidence of harm, so the trained weights stay.
                        reason='probe_closed_no_proven_harm_weights_kept'
                        message.update(self.close_unproven_probe(message=reason))
                    elif fast_confirm or self.probe['windows']>=2:
                        direction=self.probe['direction']
                        windows=self.probe['windows']
                        self.stable_factor=self.current_factor;self.probe=None
                        self.probe_failures=0;self.cooldown_windows=cooldown_after_move;self.hold_windows=0;self.plateau_windows=0
                        self.failed_directions=[];self.failure_reference_ce=None
                        self.next_probe_direction='down' if direction=='up' else 'up'
                        reason=('probe_confirmed_faster_after_one_window' if windows==1
                                else 'probe_confirmed_faster_after_two_windows')
                    else:reason='confirm_small_probe_second_window'
                elif unhealthy and in_cooldown:
                    # A reduction/probe decision must get a full recovery window before
                    # another LR move.  Do not let correlated held-out regressions ratchet
                    # the LR down every validation interval.
                    self.bad_windows=0;self.plateau_windows=0
                    reason='regression_recovery_cooldown_hold_lr'
                elif unhealthy and high_loss_recovery and priority_regression<=.01 and source_regression<=.1 and capability_regression<=.05:
                    # Brain3 full-exposure recovery empirically tolerates deep-state
                    # oscillation while the dominant high-loss language domain keeps
                    # recovering. Do not ratchet LR down on depth noise alone.
                    self.bad_windows=0;self.plateau_windows+=1
                    reason='high_loss_priority_domain_hold_lr_despite_depth_regression'
                elif unhealthy and (self.bad_windows>=2 or severe or time_priority):
                    self.current_factor=self._bounded(self.stable_factor*.9)
                    self.stable_factor=self.current_factor;self.hold_windows=0;self.plateau_windows=0;self.cooldown_windows=cooldown_after_move
                    self.bad_windows=0
                    self.failed_directions=[];self.probe_failures=0;self.failure_reference_ce=None
                    reason='validation_regression_reduce_ten_percent_and_recover'
                elif unhealthy:
                    self.plateau_windows=0
                    reason='single_window_regression_observe_without_lowering'
                elif delta>.0005 and lang_delta>=-.0005 and (intervals is None or intervals['weighted'][0]>0):
                    self.plateau_windows=0
                    reason='validation_improving_hold_effective_lr'
                    if self.failure_reference_ce is not None and ce<self.failure_reference_ce-.01:
                        self.failed_directions=[];self.probe_failures=0;self.failure_reference_ce=None
                else:
                    self.plateau_windows+=1;reason='plateau_observation_hold_lr'
                    if self.plateau_windows>=plateau_required and self.hold_windows>=hold_required and not in_cooldown and self.cooldown_windows==0 and self.rollback_pending is None:
                        directions=('up',) if high_loss_recovery else (self.next_probe_direction,'down' if self.next_probe_direction=='up' else 'up')
                        up_multiplier=HIGH_LOSS_UP_PROBE_MULTIPLIER if high_loss_recovery else UP_PROBE_MULTIPLIER
                        direction=next((d for d in directions
                                        if d not in self.failed_directions and abs(self._bounded(self.stable_factor*(up_multiplier if d=='up' else DOWN_PROBE_MULTIPLIER))-self.stable_factor)>1e-12),None)
                        if direction is not None:
                            self.begin_probe(direction,canary=canary,cursor=cursor,
                                             up_multiplier=up_multiplier)
                            reason='persistent_plateau_bounded_'+direction+'_probe'
                        else:reason='both_directions_unhelpful_hold_and_report_plateau'
        self.best_ce=ce if self.best_ce is None else min(self.best_ce,ce)
        self.last_canary=canary;self.last_unix=unix;self.last_cursor=cursor
        message.update(next_factor=self.factor,stable_factor=self.stable_factor,reason=reason,time_priority=bool(time_priority),
                       window_count=self.completed_windows,hold_windows=self.hold_windows,
                       plateau_windows=self.plateau_windows,cooldown_windows=self.cooldown_windows,
                       probe_failures=self.probe_failures,probe_active=self.probe is not None,
                       rollback_required=self.rollback_pending is not None,next_probe_direction=self.next_probe_direction,rule=RULE)
        return message

    def apply_time_priority_backlog(self):
        """Act once on already-supported regression evidence after a policy upgrade."""
        if self.probe is not None or self.rollback_pending is not None or self.bad_windows<1:
            return None
        previous=self.stable_factor
        self.current_factor=self._bounded(self.stable_factor*.9);self.stable_factor=self.current_factor
        self.bad_windows=0;self.hold_windows=0;self.plateau_windows=0;self.cooldown_windows=1
        self.failed_directions=[];self.probe_failures=0;self.failure_reference_ce=None
        return {'previous_factor':previous,'next_factor':self.factor,'reason':'time_priority_apply_supported_regression_backlog'}

    def begin_probe(self,direction,*,canary,cursor,up_multiplier=None):
        if direction not in ('up','down'):raise ValueError('invalid LR probe direction')
        if self.probe is not None or self.rollback_pending is not None:raise ValueError('LR probe already active')
        if direction in self.failed_directions:raise ValueError('LR probe direction already failed under this contract')
        up_multiplier=UP_PROBE_MULTIPLIER if up_multiplier is None else float(up_multiplier)
        candidate=self._bounded(self.stable_factor*(up_multiplier if direction=='up' else DOWN_PROBE_MULTIPLIER))
        if abs(candidate-self.stable_factor)<=1e-12:raise ValueError('LR probe cannot move within bounds')
        recent=[h['risk_adjusted_ce_per_gpu_hour'] for h in self.history[-6:]
                if h['stage']=='foundation' and abs(h['factor']-self.stable_factor)<1e-8]
        reference=max(0.,sum(recent[-3:])/len(recent[-3:])) if recent else 0.
        self.probe={'windows':0,'hours':0.,'gain':0.,'reference_speed':reference,
                    'direction':direction,'origin_canary':canary,'origin_cursor':int(cursor),'origin_best_ce':self.best_ce}
        self.current_factor=candidate;self.plateau_windows=0;self.hold_windows=0

    def cancel_probe(self):
        if self.probe is None:return
        self.rollback_pending=dict(self.probe);self.probe=None
        # External/user/bounded pauses are neutral interruptions, not evidence
        # that the candidate LR was bad. Roll back exactly to the durable
        # origin without imposing a fresh search cooldown.
        self.current_factor=self.stable_factor;self.cooldown_windows=0
        self.hold_windows=0;self.plateau_windows=0

    def close_unproven_probe(self, *, message):
        """Close a probe that failed to prove benefit WITHOUT discarding its work.

        A full rollback buys exactly one thing: it removes weights that are
        demonstrably worse.  Absence of proof of benefit is not proof of harm,
        and paying a 1024-update checkpoint restore for it is how this trainer
        threw away ~10% of all its updates.  So a probe whose paired evidence
        never crossed into "worse" keeps the weights it produced and only
        returns the learning rate to its stable value; the direction is still
        recorded as failed so the search does not repeat it.

        A probe that IS proven harmful still goes through rollback_pending and
        is restored from the durable origin exactly as before.
        """
        if self.probe is None:
            raise ValueError('no LR probe is active')
        direction = self.probe['direction']
        if direction not in self.failed_directions:
            self.failed_directions.append(direction)
        self.probe_failures = len(self.failed_directions)
        self.current_factor = self.stable_factor
        self.probe = None
        self.rollback_pending = None
        self.cooldown_windows = 1
        self.hold_windows = 0
        self.plateau_windows = 0
        self.next_probe_direction = 'down' if direction == 'up' else 'up'
        return {
            'probe_closed_without_rollback': True,
            'direction': direction,
            'reason': message,
            'weights_discarded': False,
        }

    def normalize_time_priority_state(self,canary=None):
        """Normalize legacy conservative state for Brain3 full-exposure recovery."""
        event={}
        if canary is not None and self._high_loss_recovery(canary) and self.stable_factor<HIGH_LOSS_MIN_FACTOR:
            event['previous_factor']=self.stable_factor
            self.stable_factor=self.current_factor=self._bounded(HIGH_LOSS_MIN_FACTOR)
            self.failed_directions=[];self.probe_failures=0
            self.hold_windows=0;self.plateau_windows=0;self.cooldown_windows=0;self.bad_windows=0
            event.update(next_factor=self.stable_factor,
                         reason='restore_high_loss_recovery_lr_floor')
        if (self.probe is not None or self.rollback_pending is not None
                or self.cooldown_windows<=1 or self.failed_directions):
            return event or None
        previous=self.cooldown_windows
        self.cooldown_windows=0
        event.setdefault('reason','clear_legacy_interrupted_probe_cooldown')
        event.update(previous_cooldown_windows=previous,cooldown_windows=0)
        return event

    def complete_rollback(self,*,cursor,training_seconds):
        origin=self.rollback_pending
        if origin is None or cursor!=origin['origin_cursor']:raise ValueError('rollback origin mismatch')
        self.last_canary=origin['origin_canary'];self.last_cursor=cursor;self.last_unix=float(training_seconds)
        baseline_ce=objective(self.last_canary,self.domain_weights,self.depth_weights)
        self.best_ce=min(origin['origin_best_ce'],baseline_ce) if origin['origin_best_ce'] is not None else baseline_ce
        if self.failure_reference_ce is None:self.failure_reference_ce=objective(self.last_canary,self.domain_weights,self.depth_weights)
        self.rollback_pending=None

    def snapshot(self):return {'schema':STATE_SCHEMA,**asdict(self)}

    def rebase(self,*,domain_weights,canary,unix,cursor,contract_identity):
        """Start comparable evidence for a new phase without changing the accepted LR."""
        if self.probe is not None or self.rollback_pending is not None:
            raise ValueError('cannot rebase an unresolved LR probe')
        result=LREfficiency(contract_identity=contract_identity,profile=self.profile,
                            current_factor=self.factor,stable_factor=self.stable_factor,
                            nominal_lr=self.nominal_lr,cooldown_windows=2,
                            domain_weights=dict(domain_weights),depth_weights=dict(self.depth_weights))
        result.observe(canary,unix=unix,cursor=cursor,stage='foundation')
        return result

    @classmethod
    def restore(cls,value,*,contract_identity):
        if not value or value.get('schema')!=STATE_SCHEMA:raise ValueError('invalid current LR controller snapshot')
        payload={k:v for k,v in value.items() if k!='schema'}
        if payload.get('contract_identity')!=contract_identity:raise ValueError('LR evidence belongs to a different training/validation contract')
        result=cls(**payload)
        if result.last_canary is not None:objective(result.last_canary,result.domain_weights,result.depth_weights)
        return result
