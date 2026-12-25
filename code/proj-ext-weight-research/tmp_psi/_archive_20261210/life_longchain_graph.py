# 远距联想reach探针:建语义图(relations+类别桥)找长路径,测纯权重N跳遍历reach衰减
import sys, json, numpy as np, random
from collections import defaultdict, deque
random.seed(7)
data = json.load(open(r"C:\权重研究\reverse_35b\contextual_chains.json", encoding="utf-8"))
rels = data["relations"]; cats = data["categories"]
print("relations", len(rels), "categories type", type(cats), flush=True)
if isinstance(cats, dict):
    print("categories sample", list(cats.items())[:5], flush=True)
elif isinstance(cats, list):
    print("categories sample", cats[:5], flush=True)

# 建有向语义图:relation a→b + 类别桥(概念→类别,类别→概念)
G = defaultdict(set)
for a, b, dom in rels:
    if a and b and a != "X" and b != "Y" and a != b:
        G[a].add(b)
# 类别桥:同域概念共享类别节点→跨概念连接
if isinstance(cats, dict):
    for concept, cat in cats.items():
        if isinstance(cat, str) and concept and cat:
            G[concept].add(cat)
    # 类别→同域其他概念(反向桥)
    cat2concept = defaultdict(set)
    for concept, cat in cats.items():
        if isinstance(cat, str): cat2concept[cat].add(concept)
    for cat, members in cat2concept.items():
        for m1 in members:
            for m2 in members:
                if m1 != m2: G[m1].add(m2)
print("图节点", len(G), "边", sum(len(v) for v in G.values()), flush=True)

# BFS找最长简单路径(无环),采样起点
def longest_paths(G, maxlen=6, nsample=40):
    paths = []
    starts = [n for n in G if len(G[n]) >= 1]
    random.shuffle(starts)
    for s in starts[:nsample]:
        # DFS找从s出发的最长简单路径
        best = [s]
        stack = [(s, [s])]
        while stack:
            node, path = stack.pop()
            if len(path) > len(best): best = path
            if len(path) >= maxlen: continue
            for nb in G[node]:
                if nb not in path:
                    stack.append((nb, path + [nb]))
        if len(best) >= 3: paths.append(best)
    paths.sort(key=len, reverse=True)
    return paths

paths = longest_paths(G)
print(f"\n=== 长路径(>=3跳) {len(paths)}条 ===", flush=True)
for p in paths[:15]:
    print(f"  {len(p)-1}跳: {'→'.join(p)}", flush=True)
# 按跳数统计
hopcount = defaultdict(int)
for p in paths: hopcount[len(p)-1] += 1
print("跳数分布", dict(hopcount), flush=True)
json.dump({"paths": paths[:60], "graph_size": len(G)}, open(r"C:\权重研究\reverse_35b\longchain_paths.json", "w", encoding="utf-8"), ensure_ascii=False)
print("[远距图长路径探针完成] 存longchain_paths.json", flush=True)