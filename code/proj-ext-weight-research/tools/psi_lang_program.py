import argparse
import json
from pathlib import Path

import numpy as np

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
    """供联合编译读取的源权重，尚不代表 life 权重或能力。"""

    def __init__(self, weights_dir=W):
        self.weights_dir = Path(weights_dir)
        self.n_layers = 40
        router = self.tensor("blk_0_ffn_gate_inp_weight")
        self.n_experts, self.source_width = router.shape
        self.manifest = {
            "language": "Ψ-lang",
            "source": "Qwen4-35B-A3B",
            "weights_dir": str(self.weights_dir),
            "main_layers": self.n_layers,
            "source_width": self.source_width,
            "experts_per_layer": self.n_experts,
            "engram_file": ENG,
            "status": "source_weights_only",
            "life_weights_exported": False,
            "general_capability_transfer_verified": False,
        }

    def tensor(self, name):
        return np.load(self.weights_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    def load_layer(self, layer):
        prefix = f"blk_{layer}_"
        tensors = {
            path.stem[len(prefix):]: np.load(path, mmap_mode="r", allow_pickle=False)
            for path in sorted(self.weights_dir.glob(prefix + "*.npy"))
        }
        if not tensors:
            raise FileNotFoundError(f"No source tensors for layer {layer}")
        required = [
            "ffn_gate_inp_weight", "ffn_gate_exps_weight", "ffn_up_exps_weight", "ffn_down_exps_weight",
            "ffn_gate_inp_shexp_weight", "ffn_gate_shexp_weight", "ffn_up_shexp_weight", "ffn_down_shexp_weight",
            "hc_attn_norm_weight", "hc_attn_down_inject_weight", "hc_attn_up_weight",
            "hc_ffn_norm_weight", "hc_ffn_down_inject_weight", "hc_ffn_up_weight",
        ]
        if "attn_qkv_gate_weight" in tensors:
            kind = "GDN"
            required += ["attn_qkv_gate_weight", "ssm_a", "ssm_beta_alpha_weight",
                         "ssm_conv1d_weight", "ssm_dt_bias", "ssm_norm_weight", "ssm_out_weight"]
        else:
            kind = "attention"
            required += ["attn_q_weight", "attn_k_weight", "attn_v_weight", "attn_output_weight",
                         "attn_q_norm_weight", "attn_k_norm_weight"]
        missing = [name for name in required if name not in tensors]
        if missing:
            raise ValueError(f"Layer {layer} missing coupled weights: {missing}")
        return {"layer": layer, "sequence_kind": kind, "weights": tensors}

    def iter_layers(self):
        for layer in range(self.n_layers):
            yield self.load_layer(layer)

    def load_io(self):
        tensors = {
            path.stem: np.load(path, mmap_mode="r", allow_pickle=False)
            for path in sorted(self.weights_dir.glob("*.npy"))
            if not path.name.startswith("blk_")
        }
        for name in ("token_embd_weight", "output_weight", "output_hc_norm_weight",
                     "output_hc_down_weight", "output_hc_up_weight"):
            if name not in tensors:
                raise ValueError(f"Missing source input/output weight: {name}")
        return tensors

    def load_engram(self):
        return np.load(ENG, mmap_mode="r", allow_pickle=False)

    def load_expert(self, L, e):
        if not 0 <= e < self.n_experts:
            raise ValueError(f"Invalid expert id: {e}")
        return {name: self.tensor(f"blk_{L}_ffn_{name}_exps_weight")[e]
                for name in ("gate", "up", "down")}

    def expert_function(self, L, e):
        weights = self.load_expert(L, e)
        return {
            "weights": weights,
            "router_row": self.tensor(f"blk_{L}_ffn_gate_inp_weight")[e],
            "input": "hc_ffn_mixed",
            "expression": "down @ (silu(gate @ x) * (up @ x))",
            "output": "routed_sum_plus_gated_shared_expert_then_hc_scatter",
        }

    def expert_summary(self, L, e):
        with open(CAT, encoding="utf-8") as stream:
            return json.load(stream)[str(L)][str(e)]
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=W)
    args = parser.parse_args()
    program = PsiProgram(args.weights)
    kinds = {}
    tensor_count = 0
    ple_layers = []
    for block in program.iter_layers():
        kind = block["sequence_kind"]
        kinds[kind] = kinds.get(kind, 0) + 1
        tensor_count += len(block["weights"])
        if any(name.startswith("ple_") for name in block["weights"]):
            ple_layers.append(block["layer"])
    io = program.load_io()
    print(json.dumps({
        "source_layers": program.n_layers,
        "experts": program.n_layers * program.n_experts,
        "sequence_kinds": kinds,
        "layer_tensors": tensor_count,
        "input_output_tensors": {name: list(value.shape) for name, value in io.items()},
        "ple_layers": ple_layers,
        "engram_present": Path(ENG).is_file(),
        "life_transfer_verified": False,
    }, ensure_ascii=False, indent=2))