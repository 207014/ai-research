import json
from pathlib import Path
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
for ln,line in enumerate(p.open('r',encoding='utf-8'),1):
    if not line.strip():
        print('blank',ln); continue
    try:
        json.loads(line)
    except json.JSONDecodeError as e:
        print('BAD_LINE',ln,'len',len(line),'pos',e.pos,'msg',e.msg)
        a=max(0,e.pos-120); b=min(len(line),e.pos+120)
        print(repr(line[a:b]))
        dec=json.JSONDecoder(); pos=0; objs=[]
        while pos < len(line):
            while pos < len(line) and line[pos].isspace(): pos+=1
            if pos>=len(line): break
            try:
                o,end=dec.raw_decode(line,pos)
            except Exception as ex:
                print('RAW_FAIL_AT',pos,repr(line[pos:pos+200]),ex); break
            objs.append((o.get('sample_id'),pos,end))
            pos=end
        print('RAW_OBJECTS',objs)
