import json
from pathlib import Path
from datetime import datetime
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
allowed={'local_dialogue','cross_session','temporal_order','fact_update','knowledge_use','experience_use','memory_missing'}
errs=[]; ids=set(); total_events=0; lines=0
for ln,line in enumerate(p.open('r',encoding='utf-8'),1):
    if not line.strip(): errs.append((ln,'blank_line')); continue
    lines+=1
    try: o=json.loads(line)
    except Exception as ex: errs.append((ln,'json',str(ex))); continue
    sid=o.get('sample_id')
    if sid in ids: errs.append((ln,sid,'duplicate_sample'))
    ids.add(sid)
    if o.get('primary_type') not in allowed: errs.append((sid,'bad_primary_type',o.get('primary_type')))
    if o.get('training_purpose')!='memory_dialogue_sft': errs.append((sid,'bad_purpose'))
    evs=o.get('events',[]); total_events+=len(evs)
    by={}; prev_t=None
    for idx,e in enumerate(evs):
        eid=e.get('event_id')
        if eid in by: errs.append((sid,eid,'duplicate_event'))
        by[eid]=idx
        try: t=datetime.fromisoformat(e['observed_time'])
        except Exception: errs.append((sid,eid,'bad_time')); continue
        if prev_t and t<prev_t: errs.append((sid,eid,'time_backwards'))
        prev_t=t
        role=e.get('role')
        if role=='assistant' and e.get('train_target') is not True: errs.append((sid,eid,'assistant_target'))
        if role!='assistant' and e.get('train_target') is True: errs.append((sid,eid,'nonassistant_target'))
        if role not in {'user','assistant','tool'}: errs.append((sid,eid,'bad_role',role))
    for e in evs:
        rev=e.get('revision_of')
        if rev and rev not in by: errs.append((sid,e['event_id'],'bad_revision',rev))
        if rev and by[rev]>=by[e['event_id']]: errs.append((sid,e['event_id'],'revision_not_prior',rev))
    for c in o.get('checks',[]):
        tid=c.get('target_event_id')
        if tid not in by: errs.append((sid,'missing_check_target',tid)); continue
        if evs[by[tid]].get('role')!='assistant': errs.append((sid,tid,'check_target_not_assistant'))
        for sup in c.get('support_event_ids',[]):
            if sup not in by: errs.append((sid,tid,'missing_support',sup)); continue
            if by[sup]>=by[tid]: errs.append((sid,tid,'support_not_prior',sup))
    for f in o.get('feedback_links',[]):
        a=f.get('action_event_id'); b=f.get('outcome_event_id')
        if f.get('outcome_status') not in {'success','failure','partial','unknown'}: errs.append((sid,'bad_outcome_status',f.get('outcome_status')))
        if a not in by or b not in by: errs.append((sid,'bad_feedback_ref',a,b)); continue
        if by[a]>=by[b]: errs.append((sid,'feedback_order',a,b))
print('LINES',lines,'EVENTS',total_events,'BYTES',p.stat().st_size,'ERRORS',len(errs))
for x in errs[:200]: print('ERR',x)
