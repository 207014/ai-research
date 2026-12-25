import json,re,hashlib
from pathlib import Path
raw=Path(r'D:\语料\手写语料'); clean=Path(r'D:\语料\手写语料_纯净')
cn={p.name for p in clean.glob('*.jsonl')}; miss=[p for p in raw.glob('*.jsonl') if p.name not in cn]
def hline(line):
    try:o=json.loads(line)
    except:return None
    s=json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'))
    return hashlib.sha256(re.sub(r'\s+','',s).encode()).digest()
chs=set()
for p in clean.glob('*.jsonl'):
    for line in p.open('r',encoding='utf-8'):
        h=hline(line)
        if h: chs.add(h)
print('clean hashes',len(chs))
for p in miss:
    n=hit=0
    for line in p.open('r',encoding='utf-8'):
        h=hline(line)
        if h: n+=1; hit += (h in chs)
    print(p.name,'rows',n,'exact_overlap',hit)
