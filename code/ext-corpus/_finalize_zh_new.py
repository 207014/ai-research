import json, os, shutil
from pathlib import Path
import pyarrow.parquet as pq
base=Path(r'D:\语料')
q=base/'四类预训练语料_最终整理'/'01_中文语料'/'01_基础语言主料'/'04_Qwen3-235B中文语言写作'/'中文语言_无CoT.jsonl'
tmp=q.with_suffix('.tmp.jsonl')
blocked_prefix=('exam/','gavinluo/','EduChat-Math','meta-math/','stem_zh/','logi_qa/','human_value/')
keep=drop=bad=0; bout=0
with q.open('r',encoding='utf-8') as fi,tmp.open('w',encoding='utf-8',newline='\n') as fo:
    for line in fi:
        try:o=json.loads(line)
        except Exception: bad+=1; continue
        s=str(o.get('source',''))
        if any(s.startswith(x) for x in blocked_prefix): drop+=1; continue
        fo.write(line); keep+=1; bout+=len(line.encode('utf-8'))
os.replace(tmp,q)
print('QWEN_REFINED keep',keep,'drop',drop,'bad',bad,'MB',round(bout/1024/1024,2))

src=base/'中文新增候选_20261015'/'SmolTalk_语言分片'
main=base/'四类预训练语料_最终整理'/'01_中文语料'/'01_基础语言主料'/'06_SmolTalk-Chinese自然语言'
sup=base/'四类预训练语料_最终整理'/'01_中文语料'/'02_中文推理补充'/'SmolTalk-Chinese自然任务补充'
main_names=['creative-writing.parquet','editing.parquet','everyday.parquet','rewrite.parquet','role-playing.parquet','summary.parquet','translate.parquet']
sup_names=['advice-seeking.parquet','brainstorming.parquet','planning.parquet']
def link(names,dst):
    dst.mkdir(parents=True,exist_ok=True); n=b=rows=0
    for name in names:
        s=src/name; d=dst/name
        if d.exists():
            if d.stat().st_size!=s.stat().st_size: d.unlink()
            else:
                n+=1;b+=s.stat().st_size;rows+=pq.ParquetFile(s).metadata.num_rows;continue
        os.link(s,d); n+=1;b+=s.stat().st_size;rows+=pq.ParquetFile(s).metadata.num_rows
    return n,b,rows
print('SMOL_MAIN',link(main_names,main))
print('SMOL_SUP',link(sup_names,sup))

# stats excluding 99_
zh=base/'四类预训练语料_最终整理'/'01_中文语料'
def st(root):
    n=b=0
    for p in root.rglob('*'):
        if p.is_file(): n+=1;b+=p.stat().st_size
    return n,b
mn,mb=st(zh/'01_基础语言主料'); sn,sb=st(zh/'02_中文推理补充'); an,ab=st(zh)
print('MAIN',mn,round(mb/1024**3,3),'GB')
print('SUP',sn,round(sb/1024**3,3),'GB')
print('FOUNDATION',mn+sn,round((mb+sb)/1024**3,3),'GB')
print('ALL',an,round(ab/1024**3,3),'GB')
