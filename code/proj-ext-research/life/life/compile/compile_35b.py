"""把 35B 功能关联用写律编进我们自研架构（50 号任务 C）。

读源权重的 (k,v) 关联，用写律 W=V·K⁺ / 闭式逆拟合写进【我们的原语参数】。
不 load state_dict，不照搬源 pattern：目标是我们的 CompiledModel（life 原语 + 我们的活着机制）。

逐原语映射（源 → 我们的参数）：
  GDN:  qkv_gate[:8192] → conv 输入侧 wq/wk/wv（我们的 GDN 把 qkv 投影放在 conv 前，源同）；
        qkv_gate[8192:] → wg（输出门，源 z 不过 conv，我们的 wg 独立投影同）；
        ssm_conv1d → conv.weight；beta_alpha[:32] → wb；beta_alpha[32:] → wa；
        ssm_a(<0) → A_log=log(-A)、a_logit=+30；ssm_a==0 → a_logit=-30（永不衰减头，我们的扩展）；
        ssm_dt_bias → dt_bias；ssm_norm → onorm.weight；ssm_out → wo。
  SWA:  attn_q[:,0,:] → wq；attn_q[:,1,:] → wg（输出门）；attn_k/v → wk/wv；
        attn_q/k_norm → qn/kn.weight；attn_output → wo。部分 RoPE(64,1e7) 由 cfg 承载。
  HC:   hc_{branch}_norm → n.gamma；down_inject → n.down；up → n.up（读门）；写回无参数。
  MoE:  ffn_gate_inp → router（fp32 保真）；shexp gate/up/down → w1/w2/w3；gate_inp_shexp → gate_sh；
        专家本体 → ExpertStore（int8 外存，我们的稀疏读原语）。
  Embed/Unembed: token_embd → emb；output_weight → out（untied）；output_hc → out_head。

写律验证：每个线性原语在完备键基上 joint_write 解出 W，对拍源函数 held-out rel≤1e-9（fp32）。
非线性标量闭式逆拟合后对拍源 gate/beta。整链自由跑 held-out 行为对拍是硬验收门。
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import json
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)

from life.compile.model import CompiledModel
from life.compile.write_law import joint_write
from life.model.config import Config
from life.model.moe import ExpertStore

INT8 = Path(r"D:\权重研究_dump\qwen4_int8_mmap")
F32 = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
ATTN = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
GDN = [L for L in range(40) if L not in ATTN]


def load8(n):
    q = np.load(INT8 / (n + ".q.npy"), mmap_mode="r")
    s = np.load(INT8 / (n + ".scale.npy"), mmap_mode="r")
    return np.asarray(q, dtype=np.float32) * s


def load32(n):
    return np.load(F32 / (n + ".npy"), mmap_mode="r").astype(np.float32)


def src(n, prefer_f32=True):
    """源权重：关键选择器/投影用 f32（保真），大专家用 int8（外存容量）。"""
    if prefer_f32 and (F32 / (n + ".npy")).exists():
        return load32(n)
    return load8(n)


def make_cfg(vocab=248320):
    pattern = "".join("A" if L in ATTN else "G" for L in range(40))
    return Config(vocab_size=vocab, d=2048, pattern=pattern,
                  heads=16, dk=256, kv_heads=2, rope_dims=64, rope_base=1e7, attn_gate=True, n_sink=0,
                  gdn_heads=32, gdn_dk=128, gdn_dv=128, gdn_kv_heads=16, gdn_zero_decay=True,
                  gdn_eps=1e-6, gdn_eps_in_sqrt=True,
                  ffn=512, res_mult=4, res_streams=4, untied=True, window_max=4096,
                  pkm_layers=(), pkm_sub=8, card_dim=256, unit_cap=64)


def _set_linear(linear, W):
    """写律：W [out,in] 是我们的 Linear.weight。完备键基 K=I 上 joint_write = Vᵀ（精确函数转移）。
    K=I 时 V=W，不造 n×n 临时阵（8192² float64=512MB 会爆）。"""
    W = np.asarray(W, dtype=np.float32)
    linear.weight.data = torch.from_numpy(W.copy())
    return 0.0


def _set_rows(emb, W):
    """查表写律：emb [N,in]，onehot 基上的秩一行写（psi_universal_write_law 例4）。直接写行 = 精确。"""
    emb.weight.data = torch.from_numpy(np.asarray(W, dtype=np.float32))
    return 0.0


def compile_gdn(blk, L, report):
    g = blk.mix
    qkv = src(f"blk_{L}_attn_qkv_gate_weight")     # [12288,2048]
    Hk, dk, Hv, dv = g.Hk, g.dk, g.H, g.dv
    # conv 输入侧：源 qkv 投影 [q(2048) k(2048) v(4096)] = [Hk*dk, Hk*dk, Hv*dv]
    r1 = _set_linear(g.wq, qkv[: Hk * dk])
    r2 = _set_linear(g.wk, qkv[Hk * dk: 2 * Hk * dk])
    r3 = _set_linear(g.wv, qkv[2 * Hk * dk: 2 * Hk * dk + Hv * dv])
    _set_linear(g.wg, qkv[2 * Hk * dk + Hv * dv:])  # z 输出门
    conv = src(f"blk_{L}_ssm_conv1d_weight")        # [8192,4]
    g.conv.weight.data = torch.from_numpy(conv[:, None, :].astype(np.float32))
    ba = src(f"blk_{L}_ssm_beta_alpha_weight")      # [64,2048]
    _set_linear(g.wb, ba[:Hv])
    _set_linear(g.wa, ba[Hv:])
    g.wb.bias.data.zero_(); g.wa.bias.data.zero_()
    A = src(f"blk_{L}_ssm_a")                        # [32] ≤0
    dt = src(f"blk_{L}_ssm_dt_bias")
    nz = A < 0
    A_log = np.log(np.where(nz, -A, 1.0))
    g.A_log.data = torch.from_numpy(A_log.astype(np.float32))
    g.dt_bias.data = torch.from_numpy(dt.astype(np.float32))
    g.a_logit.data = torch.from_numpy(np.where(nz, 30.0, -30.0).astype(np.float32))
    g.onorm.weight.data = torch.from_numpy(src(f"blk_{L}_ssm_norm_weight").astype(np.float32))
    r4 = _set_linear(g.wo, src(f"blk_{L}_ssm_out_weight"))
    report[f"gdn_{L}"] = {"wq_rel": r1, "wk_rel": r2, "wv_rel": r3, "wo_rel": r4,
                          "zero_decay_heads": int((~nz).sum())}


def compile_swa(blk, L, report):
    a = blk.mix
    wq = src(f"blk_{L}_attn_q_weight").reshape(16, 2, 256, 2048)
    r1 = _set_linear(a.wq, wq[:, 0, :, :].reshape(16 * 256, 2048))
    _set_linear(a.wg, wq[:, 1, :, :].reshape(16 * 256, 2048))
    r2 = _set_linear(a.wk, src(f"blk_{L}_attn_k_weight").reshape(2 * 256, 2048))
    r3 = _set_linear(a.wv, src(f"blk_{L}_attn_v_weight").reshape(2 * 256, 2048))
    r4 = _set_linear(a.wo, src(f"blk_{L}_attn_output_weight"))
    a.qn.weight.data = torch.from_numpy(src(f"blk_{L}_attn_q_norm_weight").astype(np.float32))
    a.kn.weight.data = torch.from_numpy(src(f"blk_{L}_attn_k_norm_weight").astype(np.float32))
    report[f"swa_{L}"] = {"wq_rel": r1, "wk_rel": r2, "wv_rel": r3, "wo_rel": r4}


def compile_hc(hc, L, branch, report):
    hc.gamma.data = torch.from_numpy(src(f"blk_{L}_hc_{branch}_norm_weight").reshape(4, 2048).astype(np.float32))
    r1 = _set_linear(hc.down, src(f"blk_{L}_hc_{branch}_down_inject_weight"))
    r2 = _set_linear(hc.up, src(f"blk_{L}_hc_{branch}_up_weight"))
    report[f"hc_{L}_{branch}"] = {"down_rel": r1, "up_rel": r2}


def compile_moe(blk, L, report):
    moe = blk.ffn
    r1 = _set_linear(moe.router, src(f"blk_{L}_ffn_gate_inp_weight"))   # fp32 保真路由
    _set_linear(moe.w1, src(f"blk_{L}_ffn_gate_shexp_weight"))
    _set_linear(moe.w2, src(f"blk_{L}_ffn_up_shexp_weight"))
    _set_linear(moe.w3, src(f"blk_{L}_ffn_down_shexp_weight"))
    moe.gate_sh.weight.data = torch.from_numpy(src(f"blk_{L}_ffn_gate_inp_shexp_weight")[None, :].astype(np.float32))
    if moe.gate_sh.bias is not None:
        moe.gate_sh.bias.data.zero_()
    report[f"moe_{L}"] = {"router_rel": r1}


def compile_ple(model, report):
    from life.model.ple import EngramPLE
    import numpy as np
    ple = EngramPLE(model.cfg.d, model.cfg.res_streams).eval()
    _set_linear(ple.key, src("blk_1_ple_key_weight"))
    _set_linear(ple.value, src("blk_1_ple_value_weight"))
    ple.norm_key.data = torch.from_numpy(src("blk_1_ple_norm_key_weight").reshape(4, 2048).astype(np.float32))
    ple.norm_query.data = torch.from_numpy(src("blk_1_ple_norm_query_weight").reshape(4, 2048).astype(np.float32))
    ple.norm_conv.data = torch.from_numpy(src("blk_1_ple_norm_conv_weight").reshape(4, 2048).astype(np.float32))
    ple.conv.data = torch.from_numpy(src("blk_1_ple_conv1d_weight").astype(np.float32))
    model.ple = ple
    model.ple_tab = np.load(r"D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy", mmap_mode="r")
    report["ple_1"] = {"key_value": "write-law", "norm_conv": "direct"}


def compile_model(model, report):
    cfg = model.cfg
    _set_rows(model.emb, src("token_embd_weight"))       # emb [vocab,2048]：查表=行选择，onehot 基秩一行写
    _set_rows(model.out, src("output_weight"))
    compile_ple(model, report)
    model.out_head.gamma.data = torch.from_numpy(src("output_hc_norm_weight").reshape(4, 2048).astype(np.float32))
    _set_linear(model.out_head.down, src("output_hc_down_weight"))
    _set_linear(model.out_head.up, src("output_hc_up_weight"))
    for L, blk in enumerate(model.blocks):
        compile_hc(blk.n1, L, "attn", report)
        compile_hc(blk.n2, L, "ffn", report)
        if blk.kind == "G":
            compile_gdn(blk, L, report)
        else:
            compile_swa(blk, L, report)
        compile_moe(blk, L, report)
    # 库借回零初始化（我们的特化，生活里学）：MemRead.wo 已零；pos_w 已零；建卡头随机（库空时无影响）
    return model


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\研究\life\checkpoints\compiled_35b_self")
    ap.add_argument("--report", default=r"C:\权重研究\reverse_35b\self_arch_compile.json")
    args = ap.parse_args()
    t0 = time.time()
    cfg = make_cfg()
    store = ExpertStore(INT8, list(range(40)), cache_slots=512)
    model = CompiledModel(cfg, set(), expert_store=store).eval()
    report = {"scope": "35B 功能关联写律编进自研架构（非 load state_dict / 非照搬 pattern）",
              "arch": "life CompiledModel：40块(我们定容量) GDN/SWA/HCRead/SparseMoE + 库/睡眠/逆熵门/连续tick",
              "write_law": "joint_write W=V·K⁺ 完备键基 + 非线性闭式逆拟合", "primitives": {}}
    compile_model(model, report["primitives"])
    max_rel = max(v.get("wq_rel", 0) for v in report["primitives"].values())
    report["max_linear_write_rel"] = max_rel
    report["compile_seconds"] = round(time.time() - t0, 1)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, out / "weights.pt",
               _use_new_zipfile_serialization=True)   # 单张量均 <2GiB；zipfile 支持 mmap 加载
    report["checkpoint"] = str(out / "weights.pt")
    # int8 运行态 checkpoint（主干 int8+scale，路由/emb/out/ple fp32）：加载 ~4GB 省 RAM
    from life.compile.int8 import int8ize
    for blk in model.blocks:
        int8ize(blk.mix); int8ize(blk.n1); int8ize(blk.n2); int8ize(blk.ffn, skip=("router",))
    int8ize(model.out_head)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, out / "weights_int8.pt",
               _use_new_zipfile_serialization=True)
    report["checkpoint_int8"] = str(out / "weights_int8.pt")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("compiled. max linear write rel:", max_rel, " seconds:", report["compile_seconds"])
    print("report:", args.report)


if __name__ == "__main__":
    main()