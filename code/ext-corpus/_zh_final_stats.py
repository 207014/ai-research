from pathlib import Path
import json
base=Path(r'D:\语料\四类预训练语料_最终整理')

def st(root):
    n=b=0
    for p in root.rglob('*'):
        if p.is_file():n+=1;b+=p.stat().st_size
    return n,b
zh=base/'01_中文语料'
for sub in ['01_基础语言主料','02_中文推理补充','99_后训练候选_暂不用于Foundation']:
    n,b=st(zh/sub);print(sub,n,round(b/1024**3,3),'GB')
n1,b1=st(zh/'01_基础语言主料');n2,b2=st(zh/'02_中文推理补充');na,ba=st(zh)
print('FOUNDATION',n1+n2,round((b1+b2)/1024**3,3),'GB')
print('ALL_CHINESE',na,round(ba/1024**3,3),'GB')
# Update manifest with current category totals and notes
mp=base/'分类总清单.json'
try:d=json.load(mp.open('r',encoding='utf-8'))
except Exception:d={}
d['chinese_current']={
 'foundation_main':{'files':n1,'logical_bytes':b1,'logical_gb':round(b1/1024**3,3)},
 'foundation_supplement':{'files':n2,'logical_bytes':b2,'logical_gb':round(b2/1024**3,3)},
 'foundation_total':{'files':n1+n2,'logical_bytes':b1+b2,'logical_gb':round((b1+b2)/1024**3,3)},
 'all_including_99_candidates':{'files':na,'logical_bytes':ba,'logical_gb':round(ba/1024**3,3)},
 'handwritten_audit':'手写语料_纯净 119 个 JSONL 已全部纳入；另补人工批准锚点 1 个及根目录 15 个 QA 通过且与纯净集无精确重复的连续语言文件。历史 V2-V12 约 8.035GB 因模板泄漏/顺序破坏曾被撤销训练资格并删除，当前未发现可安全恢复副本。',
 'new_language_sources':['Qwen3-235B Thinking-2507 严格语言最终回答（无CoT）','GPT-4o/GPT-4o-mini Magpie 严格语言样本','SmolTalk-Chinese 语言型分片','COIG-Writer 人工校验中文创作（仅正文）']
}
mp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
print('MANIFEST_UPDATED')
