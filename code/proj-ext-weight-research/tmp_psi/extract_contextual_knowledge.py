import json, re, urllib.request
URL="http://127.0.0.1:8099/completion"
def gen(prompt,n=200):
    data=json.dumps({"prompt":prompt,"n_predict":n,"temperature":0.3,"cache_prompt":True}).encode()
    req=urllib.request.Request(URL,data=data,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=120) as r: return json.loads(r.read()).get("content","")
    except Exception as ex: return f"[ERR {ex}]"
domains=[
 ("国家首都","用「X的首都是Y。」格式列出10个国家及其首都，每行一条。"),
 ("动物食物","用「X吃Y。」格式列出10种动物及其食物，每行一条。"),
 ("职业工作","用「X负责Y。」格式列出10种职业及其工作内容，每行一条。"),
 ("自然现象","用「X导致Y。」格式列出10个自然现象及其结果，每行一条。"),
 ("工具用途","用「X用来Y。」格式列出10种工具及其用途，每行一条。"),
 ("材料制品","用「X可以制成Y。」格式列出10种材料及其制品，每行一条。"),
]
allrel=[]
for name,instr in domains:
    txt=gen(f"{instr}\n",150)
    rels=re.findall(r"([\u4e00-\u9fffA-Za-z]+)(?:的首都是|吃|负责|导致|用来|可以制成)([\u4e00-\u9fffA-Za-z]+)",txt)
    print(f"[{name}] 提取{len(rels)}关系 样本{rels[:5]}",flush=True)
    allrel += [(a,b,name) for a,b in rels]
json.dump(allrel,open(r"C:\权重研究\reverse_35b\contextual_knowledge.json","w",encoding="utf-8"),ensure_ascii=False)
print(f"总上下文有意义关系{len(allrel)}条 → contextual_knowledge.json",flush=True)