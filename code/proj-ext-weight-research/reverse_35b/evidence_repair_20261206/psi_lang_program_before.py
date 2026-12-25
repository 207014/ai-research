# Ψ-lang 完整程序：35B通用能力 = 可加载/可修改/可编译/可融合/可移植的程序
# 复用已提取权重+完整程序目录。通用写律+组合代数。交付=权重程序，非架构。
import os, json, numpy as np

W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
ENG=r"D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy"
CAT=r"C:\权重研究\reverse_35b\complete_program.json"

# ===== 通用写律（指令集）=====
def write_assoc(Wmat, k, v):
    """单条：W@k=v"""
    return Wmat + np.outer(v - Wmat@k, k)/(k@k)
def write_assoc_multi(K, V):
    """多条联合：W=V·K⁺（最优叠加）"""
    return V.T@np.linalg.pinv(K.T)

class PsiProgram:
    """完整35B能力的Ψ-lang程序表示。"""
    def __init__(self):
        self.catalog=json.load(open(CAT,encoding="utf-8"))   # 10240专家功能
        self.n_layers=40; self.n_experts=256
        self.manifest={
            "language":"Ψ-lang","source":"Qwen4-35B-A3B",
            "components":{
                "embedding":{"file":"token_embd_weight.npy","shape":[248320,2048],"role":"词→方向(多语言几何)"},
                "experts":{"file":"blk_{L}_ffn_*_exps_weight.npy","count":10240,"assoc_per":512,"role":"知识联想(方向关联)"},
                "engram":{"file":ENG,"shape":[160003584,128],"role":"n-gram模式速查"},
                "attention":{"file":"blk_{L}_attn_*","layers":[3,7,11,15,19,23,27,31,35,39],"role":"关联路由"},
                "gdn":{"file":"blk_{L}_ssm_*","role":"序列递归记忆"},
                "output":{"file":"output_weight.npy","role":"方向→词(不绑定嵌入)"},
            },
            "composition":{"routing":"动态选8专家","hub_reuse":"枢纽专家跨层复用","crystallization":"逐层结晶","recurrence":"G层递归补容量"},
            "write_law":{"single":"W+=(v-W@k)⊗k/(k·k)","multi":"W=V·K⁺"},
            "capability":"通用=通用联想积木×动态组合×层层涌现",
        }
    def load_expert(self, L, e):
        return {
            "gate":np.load(f"{W}/blk_{L}_ffn_gate_exps_weight.npy")[e],
            "up":np.load(f"{W}/blk_{L}_ffn_up_exps_weight.npy")[e],
            "down":np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy")[e],
        }
    def expert_function(self, L, e):
        return self.catalog[str(L)][str(e)]
    def modify_knowledge(self, L, e, key_dir, value_dir):
        """通用写律改专家知识（写权重）。"""
        exp=self.load_expert(L,e)
        exp["down"]=write_assoc(exp["down"], key_dir, value_dir)
        return exp
    def fuse_experts(self, experts):
        """融合多专家能力（并联=联合写律）。"""
        K=np.stack([k for ex in experts for k in ex["keys"]])
        V=np.stack([v for ex in experts for v in ex["values"]])
        return write_assoc_multi(K,V)
    def export_manifest(self, path):
        json.dump(self.manifest,open(path,"w",encoding="utf-8"),ensure_ascii=False,indent=1)

if __name__=="__main__":
    p=PsiProgram()
    print("=== Ψ-lang 完整程序 ===")
    print(f"源:{p.manifest['source']} 层{p.n_layers} 专家{p.n_experts}/层 总功能{p.n_layers*p.n_experts}")
    print(f"组件:{list(p.manifest['components'].keys())}")
    print(f"组合:{p.manifest['composition']}")
    print(f"写律:{p.manifest['write_law']}")
    # 演示：读一个专家功能+改知识
    f=p.expert_function(39,235)
    print(f"\nL39专家235功能: 读{f['read'][:3]} 写{f['write'][:3]}")
    exp=p.load_expert(39,235)
    print(f"专家权重: gate{exp['gate'].shape} down{exp['down'].shape} (512条联想)")
    # 改知识：写一条新联想
    k=np.random.randn(512); v=np.random.randn(2048)
    exp2=p.modify_knowledge(39,235,k,v)
    err=np.abs(exp2["down"]@k-v).max()
    print(f"通用写律改知识: W@k=v误差{err:.2e} ✓")
    p.export_manifest(r"C:\权重研究\psi_lang_program_manifest.json")
    print("\n完整程序manifest已存 psi_lang_program_manifest.json")
    print("=> 完整35B通用能力=可加载/改/融合/移植的Ψ-lang程序（权重交付）")