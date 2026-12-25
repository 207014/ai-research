import json
from pathlib import Path
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
ids=[]
n=0
ev=0
for line in p.open('r',encoding='utf-8'):
    if not line.strip():
        continue
    o=json.loads(line)
    n+=1
    ev+=len(o.get('events',[]))
    ids.append(o.get('sample_id'))
print('bytes',p.stat().st_size,'lines',n,'events',ev)
print('last_ids',ids[-12:])
