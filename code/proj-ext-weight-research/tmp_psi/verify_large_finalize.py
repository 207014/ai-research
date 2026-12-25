# 补充：DML 召回子集（500 对）对照 CPU 逐条预测；然后汇总写 verify_large_parity.json。
import sys, json, time
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, r"C:\权重研究\tmp_psi")
import numpy as np
import torch
from verify_large_load_recall import load_model, make_pairs, recall

torch.set_num_threads(4)


def main():
    t0 = time.time()
    import torch_directml
    dml = torch_directml.device()
    m, cfg, lv, Pk, sd = load_model(dml)
    READ, WTOK = make_pairs(lv, 500)
    ok, preds = recall(m, lv, Pk, READ, WTOK, dml, log_every=250)
    cpu = json.load(open(r"C:\权重研究\tmp_psi\verify_large_recall_cpu_full.json", encoding="utf-8"))
    same = sum(int(a == b) for a, b in zip(preds, cpu["preds"][:500]))
    dml_res = {"n": 500, "ok": ok, "pct": ok / 5, "pred_match_cpu": same, "seconds": time.time() - t0}
    print(f"[DML召回] {ok}/500={ok/5:.1f}%  与CPU逐条一致 {same}/500", flush=True)

    par = json.load(open(r"C:\权重研究\tmp_psi\verify_large_parity_raw.json", encoding="utf-8"))
    og = json.load(open(r"C:\权重研究\tmp_psi\verify_large_open_gen.json", encoding="utf-8"))
    r800 = json.load(open(r"C:\权重研究\tmp_psi\verify_large_recall_cpu800.json", encoding="utf-8"))
    diag = json.load(open(r"C:\权重研究\tmp_psi\verify_large_bwd_diag.json", encoding="utf-8"))
    thr = json.load(open(r"C:\权重研究\tmp_psi\verify_large_sdpa_threshold.json", encoding="utf-8"))

    report = {
        "date": "2026-12-08",
        "checkpoint": r"C:\权重研究\transfer_35b_9b\life_gen_massive1024.pt",
        "build_script": r"C:\权重研究\tmp_psi\life_gen_massive1024_gpu.py",
        "life_code": r"D:\研究\life",
        "env": {"python": r"C:\权重研究\gpu_env\Scripts\python.exe", "torch": torch.__version__, "threads": 4},
        "load_recipe": {
            "steps": [
                "blob = torch.load(ckpt, map_location='cpu', weights_only=False); cfg, sd, Pk = blob['cfg'], blob['state_dict'], blob['Pk']",
                "lv = BPEVocab.from_file(r'D:\\研究\\life\\vocab\\bpe_32k\\vocab.json')",
                "m = LifeModel(cfg, lv.end_ids)  # cfg 来自 checkpoint（heads=1 dk=512 chunk=8 window_max=128 pkm_sub=1024 pkm_heads=1 pkm_k=1 pkm_dq=128）",
                "m.blocks[3].mix.wq = nn.Linear(512, 512, bias=True); m.blocks[3].mix.wk = nn.Linear(512, 512, bias=True)  # 构建脚本36行",
                "m.blocks[5].ffn.w1 = nn.Linear(512, 512, bias=True)  # 构建脚本118行",
                "m.load_state_dict(sd, strict=True); m.eval()",
                "读出矩阵 enK = normalize(life_emb_str.npy[:V] @ Pk.T)（构建脚本125行；Pk=[256,512] 只存 checkpoint，enK 需重算）",
            ],
            "strict_missing": 0, "strict_unexpected": 0,
            "naive_load_actual": {"missing": 0, "unexpected": 3,
                                  "unexpected_keys": ["blocks.3.mix.wq.bias", "blocks.3.mix.wk.bias", "blocks.5.ffn.w1.bias"],
                                  "note": "任务背景说裸加载留162个随机键；实测该 checkpoint 裸 LifeModel(cfg)+strict=False 只丢3个bias键（其余全部加载）。"
                                          "162 可能来自更早的别的 checkpoint/配置。裸加载的真正错误：swa3 的 wq/wk 无 bias（丢掉 c*3/Rc*3 的 rope 偏置），"
                                          "pkm.w1 无 bias（丢掉 silu 门常数3.0 → 门变成 silu(0)=0，PKM 输出全零）。"},
        },
        "recall": {
            "acceptance": "READ token序列 → 末层残差 h[256:512] 归一化 → argmax(enK @ hn) == write首token",
            "pairs_source": "complete_program.json 按构建脚本61-74行重算（未找到已存配对产物）",
            "cpu_full": {"n": cpu["n"], "ok": cpu["ok"], "pct": cpu["pct"], "seconds": cpu["seconds"]},
            "cpu_first800": {"n": 800, "ok": r800["ok"], "pct": r800["pct"]},
            "dml_first500": dml_res,
            "build_logs_reference": {"gen1024.log": "8702/10181=85.5%", "gen1024b.log": "8741/10181=85.9%"},
            "verdict": "CPU 全量 8741/10181=85.86%，与 gen1024b.log 的 8741 完全同数；期望≈85.5% 达成（85.5 是 gen1024.log 那次构建）。",
        },
        "open_generation": {
            "method": "全词表 logits 贪心续写，逐 token 喂入、状态接力，各12 token，CPU",
            "correct_load": og["prefixes"],
            "naive_load": og["naive_prefixes"],
            "verdict": "正确加载后开放生成仍是复读（ echo 前缀或末词）。该 checkpoint 是 READ→WRITE 检索编译器，"
                       "不是语言模型；正确加载修复了召回（85.9%）但不改变开放生成质量。",
        },
        "cpu_dml_parity": {
            "input": {"B": 1, "T": 16, "seed": 7, "ids": par["input_ids"]},
            "forward_logits": par["forward"],
            "backward_eval_mode": {
                "loss_cpu": par["backward"]["loss_cpu"], "loss_dml": par["backward"]["loss_dml"],
                "worst10": par["backward"]["worst10"],
                "note": "eval 模式、无 teacher（路径确定）。141 个参数中 15 个 rel>0.5。"
                        "GDN 各层与 PKM 全部 ≤1.9e-6（今天修复的部分在大配置下正常）；分叉全部来自 SWA 的 SDPA 反向。",
            },
            "block_localization": diag,
        },
        "new_dml_bug": {
            "operator": "aten::scaled_dot_product_attention 融合反向（DirectML 后端）",
            "symptom": "softmax 饱和（注意力分数差 ≳ 30，或 q==k）时 dq/dk 被冲成 0 或错值；dv 也随饱和程度出错。前向正确。"
                       "MATH 后端同样错（q=k scale=5 时 dq 精确 0）⇒ 是 DML 算子级问题，不是融合 kernel 选择问题。",
            "impact_on_this_checkpoint": "构建脚本把 swa3/swa7 的 wq/wk 乘 F=50*sqrt(512)≈1131，注意力硬饱和 ⇒ "
                                          "blocks.3/7.mix.wq/wk（含bias）在 DML 上梯度恒 0，wv/n1 及上游 emb/ffn 梯度大幅错误。"
                                          "CPU 梯度正确。前向与召回不受影响（DML 500 对预测与 CPU 完全一致）。",
            "threshold_scan": thr,
            "minimal_repro_file": r"C:\权重研究\tmp_psi\verify_large_sdpa_minimal.py",
            "minimal_repro_output": "scale=1: dq 一致(rel 5.8e-6)；scale=5: CPU |dq|max=2.03e-6, DML=0, DML-MATH=0；scale=20 同样。B1 H1 T4 dh64 即复现。",
            "life_code_site": r"D:\研究\life\life\model\attn.py:54 (SWA.forward 的 F.scaled_dot_product_attention)",
            "not_fixed": "按要求未改 life 代码。",
        },
        "artifacts": {
            "scripts": [r"C:\权重研究\tmp_psi\verify_large_load_recall.py",
                        r"C:\权重研究\tmp_psi\verify_large_open_gen.py",
                        r"C:\权重研究\tmp_psi\verify_large_parity.py",
                        r"C:\权重研究\tmp_psi\verify_large_bwd_diag.py",
                        r"C:\权重研究\tmp_psi\verify_large_naive_diag.py",
                        r"C:\权重研究\tmp_psi\verify_large_swa_repro.py",
                        r"C:\权重研究\tmp_psi\verify_large_rope_repro.py",
                        r"C:\权重研究\tmp_psi\verify_large_rope_noncontig.py",
                        r"C:\权重研究\tmp_psi\verify_large_rope_sdpa_isolate.py",
                        r"C:\权重研究\tmp_psi\verify_large_sdpa_mask_repro.py",
                        r"C:\权重研究\tmp_psi\verify_large_block_repro.py",
                        r"C:\权重研究\tmp_psi\verify_large_swa_grad_isolate.py",
                        r"C:\权重研究\tmp_psi\verify_large_sdpa_scale_repro.py",
                        r"C:\权重研究\tmp_psi\verify_large_sdpa_threshold.py",
                        r"C:\权重研究\tmp_psi\verify_large_sdpa_minimal.py",
                        r"C:\权重研究\tmp_psi\verify_large_finalize.py"],
            "raw_json": ["verify_large_recall_cpu_full.json", "verify_large_recall_cpu800.json", "verify_large_open_gen.json",
                         "verify_large_parity_raw.json", "verify_large_bwd_diag.json", "verify_large_sdpa_threshold.json"],
        },
    }
    dst = r"C:\权重研究\reverse_35b\verify_large_parity.json"
    json.dump(report, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[写]", dst, flush=True)


if __name__ == "__main__":
    main()