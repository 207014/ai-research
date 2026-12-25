import numpy as np, json
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
g=np.load(f"{W}/blk_0_ffn_gate_inp_weight.npy")
print("gate_inp blk0 shape",g.shape,"dtype",g.dtype,"norm",round(float(np.linalg.norm(g)),2))
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding="utf-8"))
e0=prog["0"]["0"]
print("complete_program expert fields:",list(e0.keys()))
print("has routing/gate field?", any(k in e0 for k in ["routing","gate","gate_inp","select","router"]))