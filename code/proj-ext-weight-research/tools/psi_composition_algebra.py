# Ψ-lang 组合代数（权重架构=能力组合的通用语法）。纯权重，非模型架构。
# 能力=原语关联的组合。运算：串联>>/并联|/路由route/递归recur/检索lookup。
# 演示：组合出能力 + 融合多能力到同一套权重（owner愿景）。
import numpy as np

def serial(f, g):
    """串联 f>>g：f输出喂g（信息流/推理链）。"""
    return lambda x: g(f(x))
def parallel(f, g):
    """并联 f|g：同输入输出相加（多专家/多知识融合）。"""
    return lambda x: f(x) + g(x)
def route(router, branches):
    """路由 route：按输入选分支（MoE）。router(x)→权重, branches列表。"""
    def f(x):
        w = router(x); out = np.zeros_like(branches[0](x))
        for i, b in enumerate(branches): out += w[i] * b(x)
        return out
    return f
def recur(f, state0, decay):
    """递归 recur：带状态循环（GDN/记忆）。"""
    def step(x, s):
        s = s * decay + f(x, s)
        return s, s
    return step
def lookup(table, keyfn):
    """检索 lookup：查表（Engram）。keyfn(x)→行索引。"""
    return lambda x: table[keyfn(x)]

class Assoc:
    """方向关联原语（通用律 W@k=v 的秩一写）。能力的基本积木。"""
    def __init__(self, d):
        self.d=d; self.W=np.zeros((d,d))
    def write(self, k, v):
        k=np.asarray(k,float); v=np.asarray(v,float)
        self.W += np.outer(v - self.W@k, k)/(k@k)
        return self
    def __call__(self, x): return self.W@x

if __name__=="__main__":
    np.random.seed(0); d=64
    def unit(): v=np.random.randn(d); return v/np.linalg.norm(v)
    # 概念方向
    中国,北京,法国,巴黎,城市 = unit(),unit(),unit(),unit(),unit()
    print("=== 组合代数演示（权重架构）===")
    # 1) 并联融合：两个知识关联融合进同一套权重（多模型能力融合）
    A=Assoc(d).write(中国,北京)   # "模型A"的能力
    B=Assoc(d).write(法国,巴黎)   # "模型B"的能力
    fused_W=A.W+B.W               # 融合到同一套权重
    fused=lambda x: fused_W@x
    def near(v,target): return float(v@target)/(np.linalg.norm(v)*np.linalg.norm(target)+1e-9)
    print(f"1 并联融合: 中国→北京 相似度{near(fused(中国),北京):.3f}, 法国→巴黎 相似度{near(fused(法国),巴黎):.3f} (两能力共存一套权重)")
    # 2) 串联：推理链 中国→北京→城市
    know=Assoc(d).write(中国,北京)
    know2=Assoc(d).write(北京,城市)
    chain=serial(know, know2)
    print(f"2 串联推理: 中国→{near(chain(中国),城市):.3f}城市 (中国→北京→城市)")
    # 3) 路由：按输入选知识分支（MoE式）
    branches=[Assoc(d).write(中国,北京), Assoc(d).write(法国,巴黎)]
    def router(x):
        s=np.array([near(x,中国),near(x,法国)]); s=np.exp(s*5); return s/s.sum()
    moe=route(router,branches)
    print(f"3 路由: 中国→北京{near(moe(中国),北京):.3f}, 法国→巴黎{near(moe(法国),巴黎):.3f}")
    # 4) 检索：查表（Engram式）
    table=np.stack([北京,巴黎,城市]); concepts=[中国,法国,北京]
    def keyfn(x): return int(np.argmax([near(x,c) for c in concepts]))
    eng=lookup(table, keyfn)
    print(f"4 检索: 查表中国→北京{near(eng(中国),北京):.3f}")
    print("\n=== 结论 ===")
    print("组合代数(串联/并联/路由/递归/检索)=权重架构的通用语法")
    print("能力=方向关联原语的组合；融合=并联多套关联进同一权重；移植=写关联到目标权重")
    print("=> 基于能力写权重+权重架构，融合多模型能力到同一模型（owner愿景落地）")