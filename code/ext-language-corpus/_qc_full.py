import json,os
from datetime import datetime
from collections import Counter
PATH=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"
errors=[]; samples=[]; ids=set(); total_events=0; types=Counter()
with open(PATH,'r',encoding='utf-8') as f:
 for ln,line in enumerate(f,1):
  if not line.strip():
   errors.append((ln,'blank_line')); continue
  try: obj=json.loads(line)
  except Exception as e:
   errors.append((ln,'json_parse',str(e))); continue
  sid=obj.get('sample_id')
  if sid in ids: errors.append((ln,'duplicate_sample_id',sid))
  ids.add(sid); samples.append(obj); types[obj.get('primary_type')]+=1
  evs=obj.get('events',[]); total_events+=len(evs)
  em={e.get('event_id'):e for e in evs}; seen=set(); prev=None
  sessions={s.get('session_id') for s in obj.get('sessions',[])}
  for i,e in enumerate(evs):
   eid=e.get('event_id')
   if eid in seen: errors.append((ln,sid,'duplicate_event_id',eid))
   seen.add(eid)
   if e.get('session_id') not in sessions: errors.append((ln,sid,'bad_session_ref',eid,e.get('session_id')))
   if e.get('train_target') != (e.get('role')=='assistant'): errors.append((ln,sid,'bad_train_target',eid))
   try: dt=datetime.fromisoformat(e.get('observed_time'))
   except Exception: errors.append((ln,sid,'bad_time',eid,e.get('observed_time'))); dt=None
   if dt is not None and prev is not None and dt<prev: errors.append((ln,sid,'time_backwards',eid))
   if dt is not None: prev=dt
   rev=e.get('revision_of')
   if rev:
    if rev not in em: errors.append((ln,sid,'bad_revision_ref',eid,rev))
    else:
     try:
      if int(rev[1:])>=int(eid[1:]): errors.append((ln,sid,'revision_not_prior',eid,rev))
     except Exception: errors.append((ln,sid,'revision_id_format',eid,rev))
  for c in obj.get('checks',[]):
   t=c.get('target_event_id'); sups=c.get('support_event_ids',[])
   if t not in em: errors.append((ln,sid,'check_bad_target',t)); continue
   try: ti=int(t[1:])
   except Exception: errors.append((ln,sid,'check_target_format',t)); continue
   for s in sups:
    if s not in em: errors.append((ln,sid,'check_bad_support',t,s)); continue
    try:
     if int(s[1:])>=ti: errors.append((ln,sid,'check_support_not_prior',t,s))
    except Exception: errors.append((ln,sid,'check_support_format',t,s))
  for fb in obj.get('feedback_links',[]):
   a=fb.get('action_event_id'); o=fb.get('outcome_event_id')
   if a not in em: errors.append((ln,sid,'feedback_bad_action',a))
   if o not in em: errors.append((ln,sid,'feedback_bad_outcome',o))
   if a in em and o in em:
    try:
     if int(a[1:])>=int(o[1:]): errors.append((ln,sid,'feedback_not_forward',a,o))
    except Exception: errors.append((ln,sid,'feedback_id_format',a,o))
print('LINES',len(samples),'EVENTS',total_events,'BYTES',os.path.getsize(PATH),'ERRORS',len(errors))
print('TYPES',dict(types))
print('LAST',[(x.get('sample_id'),x.get('primary_type'),len(x.get('events',[]))) for x in samples[-10:]])
if errors:
 for e in errors[:100]: print('ERR',e)
 raise SystemExit(1)
print('QC_OK')
