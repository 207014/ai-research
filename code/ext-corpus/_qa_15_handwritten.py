import json,re,hashlib,os
from pathlib import Path
raw=Path(r'D:\语料\手写语料'); clean=Path(r'D:\语料\手写语料_纯净')
cn={p.name for p in clean.glob('*.jsonl')}
files=[p for p in raw.glob('*.jsonl') if p.name not in cn]
ph=re.compile(r'\{\{[^}]+\}\}|<PLACEHOLDER>|\[PLACEHOLDER\]|TODO|TEMPLATE|变量占位|待填',re.I)
cjk=re.compile(r'[\u4e00-\u9fff]')
seen=set(); total=bad=placeholder=dups=chars=cjkchars=records=0
for p in files:
    st={'n':0,'bad':0,'ph':0,'dup':0,'chars':0,'cjk':0}
    with p.open('r',encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            st['n']+=1; records+=1
            try:o=json.loads(line)
            except Exception: st['bad']+=1; bad+=1; continue
            s=json.dumps(o,ensure_ascii=False,sort_keys=True)
            st['chars']+=len(s); chars+=len(s); cc=len(cjk.findall(s)); st['cjk']+=cc; cjkchars+=cc
            if ph.search(s): st['ph']+=1; placeholder+=1
            h=hashlib.sha256(re.sub(r'\s+','',s).encode()).hexdigest()
            if h in seen: st['dup']+=1; dups+=1
            seen.add(h)
    print(f"{p.name}\t{p.stat().st_size/1024:.1f}KB\trows={st['n']} bad={st['bad']} placeholder={st['ph']} dup={st['dup']} cjk={st['cjk']/max(st['chars'],1):.3f}")
print('TOTAL',len(files),'files',records,'rows','bad',bad,'placeholder',placeholder,'dup',dups,'MB',sum(p.stat().st_size for p in files)/1024/1024,'cjk',cjkchars/max(chars,1))
