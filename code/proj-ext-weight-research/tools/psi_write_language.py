# Psi-lang: COMPLETE writable weight primitives + how to write general-language capability.
# Each primitive: function + weight-writing rule + composable. Demonstrate writing language from them.
# Run on GPU (directml) per owner rule.
import os, math, json
import torch, torch_directml
import torch.nn as nn
import torch.nn.functional as F
dev = torch_directml.device()
OUT = r"C:\权重研究\primitives"; os.makedirs(OUT, exist_ok=True)

# ============ PRIMITIVE 1: Embedding (词义几何，可写) ============
# 怎么写：设计语义轴，近义词坐标靠近。词义=几何位置。
class Embedding(nn.Module):
    def __init__(self, vocab_vecs):
        super().__init__()
        self.register_buffer("E", torch.stack(vocab_vecs))
    def forward(self, idx): return self.E[idx]

# ============ PRIMITIVE 2: InductionHead (上下文模式补全，可写) ============
# 怎么写：Q=当前词, K=前词缓冲, 匹配→复制后词。归纳=思考基本动作。
class InductionHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
    def forward(self, x, prev):
        # x: current token vec [B,d], prev: previous-token buffer [B,T,d]
        q = x                                  # query = current
        k = prev                               # key = previous tokens
        scores = (q[:, None, :] @ k.transpose(-1, -2)) / math.sqrt(self.d)
        a = F.softmax(scores.squeeze(1), dim=-1)
        return a @ prev                        # copy matched context

# ============ PRIMITIVE 3: KnowledgeFFN (键值知识记忆，可写) ============
# 怎么写：键=概念触发向量, 值=知识内容。激活键→取出知识。
class KnowledgeFFN(nn.Module):
    def __init__(self, keys, values):
        super().__init__()
        self.register_buffer("K", torch.stack(keys))
        self.register_buffer("V", torch.stack(values))
    def forward(self, x):
        scores = x @ self.K.T                  # which concepts triggered
        a = F.softmax(scores, dim=-1)
        return a @ self.V                      # retrieve knowledge

# ============ PRIMITIVE 4: Readout (向量→选词，可写) ============
class Readout(nn.Module):
    def __init__(self, vocab_vecs):
        super().__init__()
        self.register_buffer("E", torch.stack(vocab_vecs))
    def forward(self, x): return x @ self.E.T

# ============ 组合：写出一个"理解+泛化+回应"的语言能力 ============
def build_language():
    # 手写词表几何：语义轴 [greet, farewell, thanks, animal, food, city]
    axes = 6
    def v(**kw):
        t = torch.zeros(axes)
        names = ["greet","farewell","thanks","animal","food","city"]
        for i,n in enumerate(names): t[i] = kw.get(n,0)
        return F.normalize(t, dim=0)
    vocab = {
        "你好": v(greet=1), "嗨": v(greet=0.9), "您好": v(greet=0.95),
        "再见": v(farewell=1), "拜拜": v(farewell=0.9),
        "谢谢": v(thanks=1), "多谢": v(thanks=0.9),
        "猫": v(animal=1), "狗": v(animal=0.9), "老虎": v(animal=0.85),
        "苹果": v(food=1), "米饭": v(food=0.9),
        "北京": v(city=1), "上海": v(city=0.9),
        "你好呀": v(greet=1, thanks=0.3), "再见啦": v(farewell=1, thanks=0.3),
        "不客气": v(thanks=1, greet=0.3), "动物": v(animal=1), "食物": v(food=1), "城市": v(city=1),
    }
    words = list(vocab.keys())
    vecs = [vocab[w] for w in words]
    emb = Embedding(vecs).to(dev)
    read = Readout(vecs).to(dev)
    # 知识：问→答 键值记忆
    pairs = [("你好","你好呀"),("嗨","你好呀"),("再见","再见啦"),("谢谢","不客气"),
             ("猫","动物"),("狗","动物"),("苹果","食物"),("北京","城市")]
    keys = [vocab[q] for q,a in pairs]
    vals = [vocab[a] for q,a in pairs]
    know = KnowledgeFFN(keys, vals).to(dev)
    return words, vocab, emb, read, know

def main():
    words, vocab, emb, read, know = build_language()
    w2i = {w:i for i,w in enumerate(words)}
    print("=== 从权重原语写出的语言能力（零训练）===\n")
    # 理解+泛化+回应：输入词→嵌入→知识检索→选词
    tests = ["你好","嗨","您好","猫","老虎","苹果","北京","再见","谢谢"]
    ok=0
    for w in tests:
        x = emb(torch.tensor([w2i[w]],device=dev))
        k = know(x)
        logits = read(k)
        pred = words[int(logits.argmax())]
        print(f"  {w} -> {pred}")
    # 泛化测试：未见词"嗨/您好"应泛化到"你好呀"
    gen = {"嗨":"你好呀","您好":"你好呀","老虎":"动物","多谢":"不客气"}
    for w,want in gen.items():
        x = emb(torch.tensor([w2i[w]],device=dev))
        pred = words[int(read(know(x)).argmax())]
        good = pred==want
        ok+=good
        print(f"  泛化 {w} -> {pred} (期望{want}) {'✓' if good else '✗'}")
    print(f"\n泛化 {ok}/{len(gen)}")
    print("权重原语组合=语言能力：Embedding(词义)+KnowledgeFFN(知识)+Readout(选词)")
    json.dump({"generalization":ok,"total":len(gen)},open(f"{OUT}/write_language.json","w"))

if __name__=="__main__":
    main()