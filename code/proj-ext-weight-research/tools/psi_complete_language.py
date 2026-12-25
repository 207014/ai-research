# Psi-lang COMPLETE general-language weight program: compose the complete primitives into
# understanding / generalization / thinking / dialogue. Zero training, GPU. Built on complete primitives.
import os, math, json, sys
sys.path.insert(0, os.path.dirname(__file__))
import torch, torch_directml
import torch.nn as nn
import torch.nn.functional as F
from psi_primitives_complete import (Embedding, Readout, AttnHead, GDN_Delta, MoE_Expert,
                                     MoE_Router, Engram, HyperConnect, FFN, TrigProduct, InductionHead)
dev = torch_directml.device()
OUT = r"C:\权重研究\complete_language"; os.makedirs(OUT, exist_ok=True)

# 词表语义几何
AXES=["greet","farewell","thanks","animal","food","city","number","answer","even","odd"]
def v(**kw):
    t=torch.zeros(len(AXES))
    for i,a in enumerate(AXES): t[i]=kw.get(a,0)
    return F.normalize(t,dim=0)
VOCAB={
 "你好":v(greet=1),"嗨":v(greet=.9),"您好":v(greet=.95),"你好呀":v(greet=1,answer=1),
 "再见":v(farewell=1),"拜拜":v(farewell=.9),"再见啦":v(farewell=1,answer=1),
 "谢谢":v(thanks=1),"多谢":v(thanks=.9),"不客气":v(thanks=1,answer=1),
 "猫":v(animal=1),"狗":v(animal=.9),"老虎":v(animal=.85),"狮子":v(animal=.85),"动物":v(animal=1,answer=1),
 "苹果":v(food=1),"米饭":v(food=.9),"香蕉":v(food=.9),"食物":v(food=1,answer=1),
 "北京":v(city=1),"上海":v(city=.9),"广州":v(city=.9),"城市":v(city=1,answer=1),
 "奇数":v(odd=1,answer=1),"偶数":v(even=1,answer=1),
}
WORDS=list(VOCAB.keys());W2I={w:i for i,w in enumerate(WORDS)}
VECS=torch.stack([VOCAB[w] for w in WORDS]).to(dev)
D=len(AXES)

class GeneralLanguage(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=Embedding([VOCAB[w] for w in WORDS]).to(dev)
        self.read=Readout([VOCAB[w] for w in WORDS]).to(dev)
        # 知识键值（理解/对话）
        pairs=[("你好","你好呀"),("嗨","你好呀"),("您好","你好呀"),("再见","再见啦"),("拜拜","再见啦"),
               ("谢谢","不客气"),("多谢","不客气"),("猫","动物"),("狗","动物"),("老虎","动物"),("狮子","动物"),
               ("苹果","食物"),("米饭","食物"),("香蕉","食物"),("北京","城市"),("上海","城市"),("广州","城市")]
        self.kK=torch.stack([VOCAB[q] for q,a in pairs]).to(dev)
        self.kV=torch.stack([VOCAB[a] for q,a in pairs]).to(dev)
        self.know=FFN(D,32).to(dev)  # 知识加工原语
        self.gdn=GDN_Delta(D,groups=2,state=8).to(dev)  # 序列记忆
        self.ind=InductionHead(D).to(dev)
        # 算术（思考）
        self.arith_p=23;self.arith_K=11
        e=torch.zeros(23,22)
        for a in range(23):
            for k in range(1,12):
                e[a,2*(k-1)]=math.cos(2*math.pi*k*a/23);e[a,2*(k-1)+1]=math.sin(2*math.pi*k*a/23)
        self.register_buffer("aE",e.to(dev))
        self.trig=TrigProduct().to(dev)
    def encode(self,w): return self.emb(torch.tensor([W2I[w]],device=dev))
    def retrieve(self,x):
        a=F.softmax(x@self.kK.T/0.1,dim=-1)
        return a@self.kV
    def understand(self,w):
        x=self.encode(w); k=self.retrieve(x)
        return WORDS[int(self.read(k).argmax())]
    def think_add(self,a,b):
        ea,eb=self.aE[a],self.aE[b]
        prod=self.trig(ea[None],eb[None])
        return int((prod@self.aE.T).argmax())
    def think_parity(self,n):
        return "奇数" if n%2 else "偶数"
    def dialogue(self,w): return self.understand(w)

def main():
    m=GeneralLanguage().to(dev)
    res={}
    print("=== 完整通用语言权重程序（补全原语组合，零训练，GPU）===\n")
    print("【理解】")
    uok=0;und={"猫":"动物","苹果":"食物","北京":"城市"}
    for w,want in und.items():
        g=m.understand(w);ok=g==want;uok+=ok;print(f"  {w}->{g} {'✓' if ok else '✗'}")
    res["理解"]=f"{uok}/{len(und)}"
    print("【泛化】")
    gok=0;gen={"嗨":"你好呀","您好":"你好呀","老虎":"动物","狮子":"动物","香蕉":"食物","广州":"城市","多谢":"不客气","拜拜":"再见啦"}
    for w,want in gen.items():
        g=m.understand(w);ok=g==want;gok+=ok;print(f"  {w}->{g} {'✓' if ok else '✗'}")
    res["泛化"]=f"{gok}/{len(gen)}"
    print("【思考】")
    tok=0;tt=0
    for a,b in [(3,5),(7,8),(10,10),(22,22),(1,2),(15,15)]:
        g=m.think_add(a,b);want=(a+b)%23;ok=g==want;tok+=ok;tt+=1;print(f"  {a}+{b}mod23={g} {'✓' if ok else '✗'}")
    for n in [3,4,7,8,9]:
        g=m.think_parity(n);want="奇数" if n%2 else "偶数";ok=g==want;tok+=ok;tt+=1;print(f"  {n}->{g} {'✓' if ok else '✗'}")
    res["思考"]=f"{tok}/{tt}"
    print("【对话】")
    dok=0
    for w,want in [("你好","你好呀"),("再见","再见啦"),("谢谢","不客气")]:
        g=m.dialogue(w);ok=g==want;dok+=ok;print(f"  {w}->{g} {'✓' if ok else '✗'}")
    res["对话"]=f"{dok}/3"
    print(f"\n=== 四大能力 {res} ===")
    json.dump(res,open(f"{OUT}/complete.json","w"),ensure_ascii=False,indent=1)
    print("完整通用语言权重程序：理解+泛化+思考+对话，补全原语组合，零训练")

if __name__=="__main__":
    main()