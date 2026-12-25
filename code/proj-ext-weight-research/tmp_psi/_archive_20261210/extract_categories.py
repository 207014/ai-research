import json, re, urllib.request
URL="http://127.0.0.1:8099/completion"
def gen(prompt,n=300):
    data=json.dumps({"prompt":prompt,"n_predict":n,"temperature":0.2,"cache_prompt":True}).encode()
    req=urllib.request.Request(URL,data=data,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=150) as r: return json.loads(r.read()).get("content","")
    except Exception as ex: return f"[ERR {ex}]"
rel=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
objs=list(dict.fromkeys([b for a,b,d in rel]))
print(f"上下文关系{len(rel)}条 唯一对象{len(objs)}个")
# 分批问类别
cats={}
for i in range(0,len(objs),15):
    batch=objs[i:i+15]
    txt=gen(f"用「X是Y。」格式给出下列每个词所属的类别（Y为简短类别名），每行一条：{('、'.join(batch))}\n",250)
    for a,b in re.findall(r"([\u4e00-\u9fffA-Za-z]+)是([\u4e00-\u9fffA-Za-z]+)",txt):
        if a in batch and b!=a: cats[a]=b
    print(f"批{i//15} 累计类别{len(cats)}",flush=True)
# 建2跳链 X→Y→Z (X→Y来自上下文,Y→Z来自类别)
chains=[]
for a,b,d in rel:
    if b in cats and cats[b]!=a: chains.append((a,b,cats[b],d))
print(f"2跳跨域链{len(chains)}条")
print("样本:",chains[:15])
json.dump({"relations":rel,"categories":cats,"chains2hop":chains},open(r"C:\权重研究\reverse_35b\contextual_chains.json","w",encoding="utf-8"),ensure_ascii=False)