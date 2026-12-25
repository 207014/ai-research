# 组合规律分析：跨层功能流（write→read匹配）=能力怎么组合成智能
import json, numpy as np
from collections import defaultdict
d=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding="utf-8"))
def clean(ws):
    return set(w.strip().lower() for w in ws if len(w.strip())>=2 and not w.startswith(''))
# 跨层匹配：L层专家写概念 ∩ L+1层专家读概念 → 功能流边
print("=== 跨层功能流（write→read概念匹配）===")
flow_edges=0; chains=[]
for L in range(39):
    cur=d[str(L)]; nxt=d[str(L+1)]
    # 下一层每个专家的读概念集
    nxt_read={e:clean(nxt[e]["read"]+nxt[e].get("read2",[])) for e in nxt}
    edges=0
    for e in cur:
        wset=clean(cur[e]["write"]+cur[e].get("write2",[]))
        if not wset: continue
        for e2 in nxt:
            inter=wset & nxt_read[e2]
            if len(inter)>=1:
                edges+=1
                if L in [0,19,38] and len(inter)>=2:
                    chains.append((L,e,e2,list(inter)[:3]))
    flow_edges+=edges
    if L%5==0: print(f"  L{L}→L{L+1}: {edges}条功能流边")
print(f"总功能流边: {flow_edges}")
print("\n=== 强连接样本（共享>=2概念）===")
for L,e,e2,inter in chains[:12]:
    print(f"  L{L}专家{e} →写{inter}→ L{L+1}专家{e2}读")
# 统计：每个专家平均连多少下游
print("\n=== 组合密度 ===")
print(f"平均每层功能流边: {flow_edges/39:.0f}")
print(f"每专家平均下游连接: {flow_edges/39/256:.1f}")
json.dump({"total_edges":flow_edges,"sample_chains":chains[:50]},open(r"C:\权重研究\reverse_35b\composition_flow.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("saved composition_flow.json")