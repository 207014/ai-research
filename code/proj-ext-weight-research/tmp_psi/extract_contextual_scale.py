import json, re, urllib.request
URL="http://127.0.0.1:8099/completion"
def gen(prompt,n=250):
    data=json.dumps({"prompt":prompt,"n_predict":n,"temperature":0.4,"cache_prompt":True}).encode()
    req=urllib.request.Request(URL,data=data,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=150) as r: return json.loads(r.read()).get("content","")
    except Exception as ex: return f"[ERR {ex}]"
domains=[
 ("国家首都","用「X的首都是Y。」格式列出15个国家及其首都，每行一条。"),
 ("动物食物","用「X吃Y。」格式列出15种动物及其食物，每行一条。"),
 ("职业工作","用「X负责Y。」格式列出15种职业及其工作，每行一条。"),
 ("自然现象","用「X导致Y。」格式列出15个自然现象及其结果，每行一条。"),
 ("工具用途","用「X用来Y。」格式列出15种工具及其用途，每行一条。"),
 ("材料制品","用「X可以制成Y。」格式列出15种材料及其制品，每行一条。"),
 ("动物栖息","用「X生活在Y。」格式列出15种动物及其栖息地，每行一条。"),
 ("植物特征","用「X有Y。」格式列出15种植物及其特征，每行一条。"),
 ("食物味道","用「X味道Y。」格式列出15种食物及其味道，每行一条。"),
 ("身体功能","用「X用来Y。」格式列出15个身体部位及其功能，每行一条。"),
 ("季节特征","用「X天气Y。」格式列出四季及月份的特征，每行一条。"),
 ("颜色象征","用「X象征Y。」格式列出10种颜色及其象征，每行一条。"),
 ("乐器类别","用「X属于Y。」格式列出15种乐器及其类别，每行一条。"),
 ("运动器材","用「X需要Y。」格式列出15种运动及其器材，每行一条。"),
 ("学科研究","用「X研究Y。」格式列出15种学科及其研究对象，每行一条。"),
 ("容器盛放","用「X装Y。」格式列出15种容器及其盛放物，每行一条。"),
 ("能源产生","用「X产生Y。」格式列出15种能源及其产物，每行一条。"),
 ("交通工具","用「X行驶在Y。」格式列出15种交通工具及其行驶环境，每行一条。"),
]
allrel=[]
for name,instr in domains:
    txt=gen(f"{instr}\n",250)
    rels=re.findall(r"([\u4e00-\u9fffA-Za-z]+)(?:的首都是|吃|负责|导致|用来|可以制成|生活在|有|味道|象征|属于|需要|研究|装|产生|行驶在)([\u4e00-\u9fffA-Za-z]+)",txt)
    rels=[(a,b) for a,b in rels if a!="X" and b!="Y" and len(a)>=1 and len(b)>=1]
    print(f"[{name}] {len(rels)}关系",flush=True)
    allrel += [(a,b,name) for a,b in rels]
allrel=list(dict.fromkeys(allrel))
json.dump(allrel,open(r"C:\权重研究\reverse_35b\contextual_knowledge_scale.json","w",encoding="utf-8"),ensure_ascii=False)
print(f"总规模化上下文关系{len(allrel)}条{len(domains)}域 → contextual_knowledge_scale.json",flush=True)