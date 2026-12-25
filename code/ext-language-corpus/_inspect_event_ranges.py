import json
from pathlib import Path
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
ranges={
'xm_chat_880007':[(43,56),(95,110),(121,146),(147,178)],
'xm_chat_880008':[(1,32),(55,72),(73,100),(99,120),(121,152)]}
for line in p.open('r',encoding='utf-8'):
    o=json.loads(line)
    sid=o.get('sample_id')
    if sid not in ranges: continue
    print('\n###',sid)
    for a,b in ranges[sid]:
        print('RANGE',a,b)
        for e in o['events'][a-1:b]:
            print(e['event_id'],e['role'],e['content'])
