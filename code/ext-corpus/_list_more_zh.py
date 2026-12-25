import requests
repos=['Jackrong/Chinese-Qwen3-235B-Thinking-2507-Distill-100k','Mxode/Chinese-Instruct','opencsg/smoltalk-chinese']
for repo in repos:
    print('\n###',repo)
    u='https://huggingface.co/api/datasets/'+repo+'/tree/main?recursive=true&expand=false&limit=1000'
    r=requests.get(u,timeout=30); print('status',r.status_code)
    if r.ok:
        items=r.json()
        for x in items:
            p=x.get('path',''); size=x.get('size',0) or 0
            if repo.startswith('Jackrong') and ('jsonl' in p or p.endswith('README.md')): print(p,size)
            elif repo.startswith('Mxode') and (p.startswith('magpie/') or p=='README.md'): print(p,size)
            elif repo.startswith('opencsg') and (p.endswith('.parquet') or p.endswith('.json') or p.endswith('.jsonl') or p=='README.md'): print(p,size)
