import json
from pathlib import Path
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
objs=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
for o in objs:
    if o.get('sample_id')!='xm_chat_880010':
        continue
    cand=[e for e in o['events'] if e['role']=='assistant' and '提前约定这类目标不计数' in e['content']]
    if len(cand)!=1: raise SystemExit(('action candidates',[(e['event_id'],e['content']) for e in cand]))
    for f in o.get('feedback_links',[]):
        if '缓慢移动目标' in f.get('scope',''):
            f['action_event_id']=cand[0]['event_id']
with p.open('w',encoding='utf-8',newline='\n') as f:
    for o in objs: f.write(json.dumps(o,ensure_ascii=False,separators=(',',':'))+'\n')
print('fixed',cand[0]['event_id'])
