import json
from pathlib import Path
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
objs=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
for o in objs:
    if o.get('sample_id')!='xm_chat_880009': continue
    bytext=lambda needle,role=None:[e for e in o['events'] if needle in e['content'] and (role is None or e['role']==role)]
    t=bytext('对，而且试点老师为了这个单元很可能投入了额外反馈','assistant')
    if len(t)!=1: raise SystemExit(('target',len(t)))
    for c in o['checks']:
        if '试点班与对照班分数变化不能直接解释为AI因果效果' in c.get('required_facts',[]):
            c['target_event_id']=t[0]['event_id']
with p.open('w',encoding='utf-8',newline='\n') as f:
    for o in objs: f.write(json.dumps(o,ensure_ascii=False,separators=(',',':'))+'\n')
print('fixed')
