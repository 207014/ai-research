import json, glob, os, hashlib, statistics
from collections import Counter
root=r'D:\语料\手写语料'
fs=sorted(glob.glob(os.path.join(root,'corpus_language_core_*.jsonl')))
print('FILES',len(fs))
texts=[]; forms=Counter(); dturn=[]; bad=0; total=0
for f in fs:
    data=open(f,'rb').read(); sha=hashlib.sha256(data).hexdigest()
    try: lines=data.decode('utf-8').splitlines()
    except Exception as e:
        print('BAD_UTF8',os.path.basename(f),repr(e)); bad+=1; continue
    good=0; last=[]
    for i,l in enumerate(lines,1):
        if not l.strip(): continue
        try:o=json.loads(l)
        except Exception as e:
            print('BAD_JSON',os.path.basename(f),i,repr(e)); bad+=1; continue
        good+=1; total+=1; t=o.get('text',''); texts.append(t); forms[o.get('form','?')]+=1; last.append(o.get('subdomain','?'))
        if o.get('form')=='dialogue' and isinstance(o.get('turns'),int): dturn.append(o['turns'])
    print(os.path.basename(f),'lines',good,'bytes',len(data),'sha',sha[:12],'last3',last[-3:])
c=Counter(hashlib.sha256(t.encode('utf-8')).hexdigest() for t in texts)
print('TOTAL',total,'BAD',bad,'DUP_GROUPS',sum(1 for v in c.values() if v>1))
print('FORMS',dict(forms))
if texts:
    ls=[len(t) for t in texts]; print('AVGCHARS',round(sum(ls)/len(ls),1),'MEDIAN',statistics.median(ls),'MAX',max(ls))
if dturn: print('DIALOGUES',len(dturn),'AVG_TURNS',round(sum(dturn)/len(dturn),1),'MIN',min(dturn),'MAX',max(dturn))
