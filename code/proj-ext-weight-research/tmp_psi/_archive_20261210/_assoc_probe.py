import json, sys
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
prog=json.load(open("C:/权重研究/reverse_35b/complete_program.json",encoding="utf-8"))
assoc={}; nexp=0; multi=0
for L,exps in prog.items():
    for eid,e in exps.items():
        nexp+=1
        rd=[t for t in e.get("read",[]) if not t.startswith("[PAD")]
        wt=[t for t in e.get("write",[]) if not t.startswith("[PAD")]
        if rd and wt:
            ri=lv.encode(rd[0].strip()); wi=lv.encode(wt[0].strip())
            if ri and wi:
                if ri[0] in assoc: multi+=1
                assoc[ri[0]]=wi[0]
srcs=set(assoc.keys()); tgts=set(assoc.values())
chains2=[(x,y,assoc[y]) for x,y in assoc.items() if y in assoc and assoc[y]!=x]
# novel: X->Z not directly stored
novel2=[(x,y,z) for x,y,z in chains2 if assoc.get(x)!=z]
chains3=[(x,y,assoc[y],assoc[assoc[y]]) for x,y in assoc.items() if y in assoc and assoc[y] in assoc and assoc[assoc[y]]!=x and assoc.get(x)!=assoc[assoc[y]]]
print(f"experts={nexp} assoc_unique_src={len(srcs)} unique_tgt={len(tgts)} src_collisions={multi}")
print(f"2hop_chains={len(chains2)} novel2(X->Z not stored)={len(novel2)} 3hop_novel={len(chains3)}")
print(f"sample novel2:", [(lv.decode([x]),lv.decode([y]),lv.decode([z])) for x,y,z in novel2[:8]])
print(f"sample 3hop:", [(lv.decode([x]),lv.decode([y]),lv.decode([z]),lv.decode([w])) for x,y,z,w in chains3[:5]])
# how many unique tokens involved in novel2 (capacity need)
toks2=set()
for x,y,z in novel2: toks2.update([x,y,z])
print(f"novel2 unique tokens={len(toks2)} (PKM sub need >= this for unique-key)")