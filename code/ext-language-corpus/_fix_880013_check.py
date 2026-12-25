import json
from pathlib import Path
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
objs=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
for o in objs:
    if o.get('sample_id')!='xm_chat_880013':
        continue
    target=[e for e in o['events'] if e['role']=='assistant' and '可以补成“她拐上沿河的维修联络线' in e['content']]
    if len(target)!=1: raise SystemExit(('target',[(e['event_id'],e['content']) for e in target]))
    for c in o.get('checks',[]):
        if 'service spur仍开放给回库运行' in c.get('required_facts',[]):
            c['target_event_id']=target[0]['event_id']
with p.open('w',encoding='utf-8',newline='\n') as f:
    for o in objs: f.write(json.dumps(o,ensure_ascii=False,separators=(',',':'))+'\n')
print('fixed',target[0]['event_id'])
