import json
from pathlib import Path
from datetime import datetime
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
want={'xm_chat_880007','xm_chat_880008'}
errs=[]
for ln,line in enumerate(p.open('r',encoding='utf-8'),1):
    if not line.strip():
        errs.append((ln,'blank'))
        continue
    o=json.loads(line)
    if o.get('sample_id') not in want:
        continue
    evs=o['events']; by={e['event_id']:e for e in evs}; order={e['event_id']:i for i,e in enumerate(evs)}
    print('\n',o['sample_id'],'events',len(evs),'sessions',len(o['sessions']))
    last=None
    for e in evs:
        t=datetime.fromisoformat(e['observed_time'])
        if last and t<last: errs.append((o['sample_id'],e['event_id'],'time_backwards'))
        last=t
        if e['role']=='assistant' and not e['train_target']: errs.append((o['sample_id'],e['event_id'],'assistant_not_target'))
        if e['role']!='assistant' and e['train_target']: errs.append((o['sample_id'],e['event_id'],'nonassistant_target'))
        if e['revision_of'] and e['revision_of'] not in by: errs.append((o['sample_id'],e['event_id'],'bad_revision'))
    for c in o.get('checks',[]):
        tid=c['target_event_id']
        if tid not in by: errs.append((o['sample_id'],tid,'missing_check_target')); continue
        if by[tid]['role']!='assistant': errs.append((o['sample_id'],tid,'check_target_not_assistant'))
        print('CHECK',tid,by[tid]['role'],by[tid]['content'])
        for sid in c['support_event_ids']:
            if sid not in by: errs.append((o['sample_id'],sid,'missing_support')); continue
            if order[sid]>=order[tid]: errs.append((o['sample_id'],tid,'support_not_earlier',sid))
            print('  SUPPORT',sid,by[sid]['role'],by[sid]['content'])
    for f in o.get('feedback_links',[]):
        a,b=f['action_event_id'],f['outcome_event_id']
        if a not in by or b not in by: errs.append((o['sample_id'],'feedback_missing',a,b)); continue
        if order[a]>=order[b]: errs.append((o['sample_id'],'feedback_order',a,b))
        print('FB',a,by[a]['role'],by[a]['content'],'=>',b,by[b]['role'],by[b]['content'])
print('\nERRORS',len(errs))
for x in errs: print('ERR',x)
