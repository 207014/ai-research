# 35B远距联想地面真值:问原版中国↔苹果/看书↔宇宙大爆炸怎么搭桥,捕获真实联想链
import json, urllib.request
URL="http://127.0.0.1:8099/completion"
def gen(prompt,n=300,temp=0.7):
    data=json.dumps({"prompt":prompt,"n_predict":n,"temperature":temp,"cache_prompt":True}).encode()
    req=urllib.request.Request(URL,data=data,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=180) as r: return json.loads(r.read()).get("content","")
    except Exception as ex: return f"[ERR {ex}]"
probes=[
 "问：中国和苹果之间有什么联系？请一步步联想，说明中间经过哪些概念。\n答：",
 "问：从「看书」出发，自由联想，能不能联想到「宇宙大爆炸」？请写出中间的联想链条，一步步说明。\n答：",
 "问：「红色」能让你联想到哪些事物？列出10个，并说明为什么。\n答：",
 "问：从「竹子」出发，经过几步联想能到「中国」？写出链条。\n答：",
]
out=[]
for p in probes:
    r=gen(p)
    print("="*60,flush=True); print(p,flush=True); print(r[:600],flush=True)
    out.append({"prompt":p,"response":r})
json.dump(out,open(r"C:\权重研究\reverse_35b\association_groundtruth.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("\n[35B远距联想地面真值] 存association_groundtruth.json",flush=True)