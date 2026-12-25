# 35B跨模态联想地面真值:概念→声音/画面/感受,验整团联想跨模态
import json, urllib.request
URL="http://127.0.0.1:8099/completion"
def gen(prompt,n=250,temp=0.7):
    data=json.dumps({"prompt":prompt,"n_predict":n,"temperature":temp,"cache_prompt":True}).encode()
    req=urllib.request.Request(URL,data=data,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=180) as r: return json.loads(r.read()).get("content","")
    except Exception as ex: return f"[ERR {ex}]"
probes=[
 "问：「苹果」让你联想到什么画面、声音、味道？分别说明。\n答：",
 "问：「雷声」让你联想到什么画面和感受？\n答：",
 "问：从「红色」出发，能联想到哪些画面、声音、情绪？跨感官说明。\n答：",
 "问：「大海」这个词，能唤起哪些视觉、听觉、触觉的联想？\n答：",
]
out=[]
for p in probes:
    r=gen(p); print("="*50,flush=True); print(p,flush=True); print(r[:500],flush=True)
    out.append({"prompt":p,"response":r})
json.dump(out,open(r"C:\权重研究\reverse_35b\crossmodal_groundtruth.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("\n[跨模态联想地面真值] 存crossmodal_groundtruth.json",flush=True)