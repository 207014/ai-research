from pathlib import Path
import json, os, random, re
base=Path(r'D:\语料')
# COIG-Writer: use final answer only, never thought.
src=base/'中文新增候选_20261015'/'COIG-Writer'/'all_human_data.json'
dst=base/'四类预训练语料_最终整理'/'01_中文语料'/'01_基础语言主料'/'07_COIG-Writer人工校验中文创作'/'中文创作_仅正文.jsonl'
dst.parent.mkdir(parents=True,exist_ok=True)
data=json.load(src.open('r',encoding='utf-8'))
seen=set(); keep=0;b=0
with dst.open('w',encoding='utf-8',newline='\n') as fo:
    for o in data:
        ans=o.get('answer','')
        if not isinstance(ans,str) or len(ans.strip())<100: continue
        h=re.sub(r'\s+','',ans)
        if h in seen: continue
        seen.add(h)
        rec={'domain':'人工校验_中文创作','text':ans.strip(),'source':'m-a-p/COIG-Writer'}
        s=json.dumps(rec,ensure_ascii=False)+'\n'; fo.write(s);keep+=1;b+=len(s.encode())
print('COIG_WRITER',keep,'rows',round(b/1024/1024,2),'MB')

# QA GPT4o filtered corpus and final Chinese stats.
gpt=base/'四类预训练语料_最终整理'/'01_中文语料'/'01_基础语言主料'/'05_GPT4o-Magpie中文语言表达'/'中文语言.jsonl'
qwen=base/'四类预训练语料_最终整理'/'01_中文语料'/'01_基础语言主料'/'04_Qwen3-235B中文语言写作'/'中文语言_无CoT.jsonl'
def audit_jsonl(p):
    n=bad=code=0; totalchars=cjk=0; samples=[]
    with p.open('r',encoding='utf-8') as f:
        for i,line in enumerate(f):
            try:o=json.loads(line)
            except:bad+=1;continue
            n+=1;t=o.get('text','')
            totalchars+=sum(ch.isalpha() for ch in t);cjk+=sum('\u4e00'<=ch<='\u9fff' for ch in t)
            if '```' in t:code+=1
            if len(samples)<3 and n in (1,100,1000):samples.append(t[:220].replace('\n',' '))
    return n,bad,code,cjk/max(totalchars,1),samples
for p in (qwen,gpt): print('AUDIT',p.name,audit_jsonl(p))
zh=base/'四类预训练语料_最终整理'/'01_中文语料'
def st(root):
    n=b=0
    for p in root.rglob('*'):
        if p.is_file(): n+=1;b+=p.stat().st_size
    return n,b
for sub in ['01_基础语言主料','02_中文推理补充','99_后训练候选_暂不用于Foundation']:
    n,b=st(zh/sub);print(sub,n,round(b/1024**3,3),'GB')
n1,b1=st(zh/'01_基础语言主料');n2,b2=st(zh/'02_中文推理补充');na,ba=st(zh)
print('FOUNDATION_TOTAL',n1+n2,round((b1+b2)/1024**3,3),'GB')
print('ALL_CHINESE',na,round(ba/1024**3,3),'GB')
