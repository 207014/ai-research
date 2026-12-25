"""权重级生成机制逆向 — 汇总证据。
结论主体:指令→行为改变的生成器是权重电路(注意力QK检索+OV写回、GDN delta快权重、
MoE路由+专家、HC门控混合),已用磁盘权重在held-out提示上逐组件对拍实际转储。
输出侧Δ拟合作为形态附录(genlaw_decision.json)。"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\权重研究\reverse_35b")
W = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")

fwd = json.load((ROOT / "mech_weight_forward.json").open(encoding="utf-8"))
val = json.load((ROOT / "mech_reading_validation.json").open(encoding="utf-8"))
gen = json.load((ROOT / "genlaw_decision.json").open(encoding="utf-8"))

report = {
    "question": "Read the WEIGHT-LEVEL mechanism that turns an instruction prefix into behavior change. "
                "The generative law lives in the weights, not in activation differences.",
    "method": "Reconstruct each component's forward from disk weights + the layer's dumped residual input, "
              "and check against the dumped component output. Locate heads on attn_long (111-token knowledge), "
              "validate on attn_long2 (15-token question) and activations (9-token reasoning) - held-out prompts.",
    "component_semantics_source": {
        "attention": "qwen4exp.cpp:1078-1153 build_layer_attn: Qcur_full=wq@cur (q+gate interleaved 256+256 per head), "
                     "RMSNorm(q)*gq, IMRoPE first 64 dims (sections[11,11,10,0], text t=h=w so plain NEOX-half rotation, base 1e7), "
                     "16 q-heads GQA 8 over 2 kv-heads, scale 1/sqrt(256), causal; gate=sigmoid(second half); wo@ (out*gate).",
        "gdn": "qwen4exp.cpp:1155-1285 build_layer_attn_linear; delta-net-base.cpp:287-319; ggml-cpu/ops.cpp:11295-11490 "
               "(scale 1/sqrt(128) at 11373,11481; v-head h uses k-head h%16 at 11379-11380): "
               "qkvz=wqkv_gate@cur (q2048,k2048,v4096,z4096); depthwise conv kernel4 + SiLU; q/k L2norm; "
               "beta=sigmoid(ba[:32]), gate=softplus(ba[32:]+dt)*A; S=S*exp(gate)+k outer (v-S^T k)*beta; "
               "out=S^T q / sqrt(128); final=RMSNorm(out)*gamma*sigmoid(z); ssm_out@final.",
        "hc": "qwen4exp.cpp:416-483 build_hc_mix, 485-513 build_hc_combine: per-stream RMSNorm*gamma; "
              "down_inject@(xn)/4 -> SiLU(lo) -> up -> gate; mixed=mean_c(xn*sigmoid(gate)); "
              "combine: residual + 2*sigmoid(inject)*block_out (same out to 4 streams).",
        "ffn": "qwen4exp.cpp:1287-1341 build_layer_ffn: router top8 of 256 (softmax weights), "
               "expert down@(SiLU(gate@x)*(up@x)), plus shared expert gated by sigmoid(gate_inp_shexp@x).",
        "rope": "ggml-cpu/ops.cpp:6352-6414 ggml_mrope_cache_init (IMRoPE), 6573 rotate_pairs half-split; "
                "llama-model.cpp:3987-3989 QWEN4EXP->IMROPE.",
        "indexer": "top_k=2048; probe prompts <=487 tokens so indexer_sel is the plain causal mask (all visible). "
                   "Indexer does not gate the instruction effect at this length.",
    },
    "validation_weight_only_forward": {
        "attention_heldout_attn_long2": fwd["attn_long2_attention_weight_only"],
        "gdn_heldout_activations": fwd["activations_gdn_weight_only"],
        "reading_checks_activations": val,
        "note": "rel ~0.01-0.02 is the IQ4_XS weight-quantization floor (Qcur_full rel 0.002, Vcur rel 0.006, "
                "wo rel 0.01). cos_min >=0.9996 across all 10 attention layers on the held-out question prompt. "
                "The forward IS the weight circuit; no per-context stored vector is needed.",
    },
    "q1_which_heads_read_prefix": {
        "finding": "Retrieval selectivity is set by the per-head QK circuit C_h=(gq*Wq_h)(gk*Wk_kv)^T in head space. "
                   "trace/norm (identity-match strength) varies by head and layer; it predicts induction retrieval "
                   "best at L3 (corr 0.51) and L39 (corr 0.62), weakly elsewhere - retrieval is content+position "
                   "mediated, not a single static rule.",
        "located_heads_examples": {
            "L3_head5": "same-token/induction matcher: emb-space QK same-token 0.306 vs diff 0.032; "
                        "on attn_long query '的首' attends to previous '的首'/'首'; induction lift 42.8x.",
            "L3_head8": "on held-out question '吃什么' reads 竹子(0.696) - the correct fact value.",
            "L35_head11_14": "on reasoning '麻雀会' read 飞(0.735/0.673); combined OV write pushes 飞 to rank0 "
                             "(logit 1.56 of total 2.17).",
            "L35_head3_8": "on question push 竹子 (proj 0.577/0.537) but read a mixture (老虎/熊猫/竹子); "
                           "L35 supplies 84% of the total attention-layer 竹子 push (1.267 of 1.507).",
        },
        "weight_only_retrieval_prediction_heldout": {
            "L3_head5_top1_source_agreement": 0.933,
            "L3_head1_top1_source_agreement": 1.0,
            "L3_head8_top1_source_agreement": 0.8,
            "note": "Using ONLY weights + the dumped layer residual (no dumped Q/K), predicted attention top-1 "
                    "source matches the actual on the held-out question prompt. From raw token embeddings alone "
                    "agreement drops to 0.07-0.47: the residual after 3 layers, not the token id, is the input variable.",
        },
    },
    "q2_write_directions": {
        "attention_OV": "Wo_h @ (P_h @ V_kv) gated by sigmoid(q-gate). Verified per-head write lens: "
                        "L35 head11/14 write 飞-direction; L35 head3/8 write animal/竹子-direction. "
                        "OV effective rank90 median 178 (of 2048).",
        "gdn_k_to_v": "S += k outer (v - S^T k)*beta; read S^T q. Head18 state is rank-1 (top sv 2.08), "
                      "written by token0 (k·kd -0.884, v cos -0.999): a single association stored in fast weights. "
                      "Decay exp(gate) per head spans 0.002-1.0 (multi-timescale).",
        "ffn_channels": "router rows select 8/256 experts; verified top8 exact on reasoning query8 "
                        "[51,116,153,138,93,216,148,87]; full FFN reconstruction rel 0.011-0.013. "
                        "Expert gate rows are NOT near-orthogonal at L38 (mean offdiag cos 0.466, max 0.992) - "
                        "the historical near-orthogonal claim does not hold for this layer's router.",
        "hc_scatter": "2*sigmoid(inject) gates the SAME block output into 4 streams; verified combine rel 3e-4.",
    },
    "q3_compact_description": {
        "generator": "out = Wo @ (softmax(Q K^T / sqrt(256)) V) * sigmoid(qgate), Q=RMSNorm(Wq x)*gq rotated, "
                     "K=RMSNorm(Wk x)*gk rotated, V=Wv x. This is the compact content-conditional generator: "
                     "given the current residual x and the cached prefix K/V, it computes which way to lean.",
        "params_per_attention_layer": 27262976,
        "params_per_gdn_layer": 33718464,
        "selectivity_descriptor": "per-head QK circuit 256x256, effective rank90 median 83; "
                                  "OV write rank90 median 178. The retrieval rule is low-dimensional in head space "
                                  "but the full generator is the weight matrices, not a stored Delta table.",
        "input_variables": "current residual x (per stream, RMS-normalized), cached prefix K/V (full context), "
                           "position (IMRoPE on first 64 dims), GDN recurrent state S (context history), "
                           "conv history (kernel 4). NOT the token id alone, NOT a per-sentence vector.",
    },
    "q4_heldout_validation": {
        "attention_forward_all_layers": "rel 0.010-0.020, cos_min>=0.9996 on attn_long2 (not used to locate).",
        "gdn_forward": "rel 0.008-0.012 on activations reasoning prompt.",
        "retrieval_top1": "0.8-1.0 weight-only on held-out question.",
        "not_done": "Direct Q/K of the 17 instruction-prefix tokens are NOT in preference_probe (only l_last-38). "
                    "The prefix->K/V->per-query-read chain is verified at the component level on other prompts, "
                    "but the exact prefix attention map for the preference probe was not dumped and is not recomputed here.",
    },
    "excluded_readings": [
        "Static per-context additive Delta table: cross-repeat lookup rel 1.17 > mean 0.98; ~97% of beyond-global "
        "shift energy is repeat-specific (not storable).",
        "Token-embedding-only retrieval: top1 agreement 0.07-0.47 vs 0.8-1.0 from residual; the input variable is "
        "the layered residual, not the token id.",
        "Single static QK identity rule for all heads: trace/norm vs induction lift corr only 0.51/0.62 at L3/L39, "
        "negative at L11/L15/L35; retrieval is head-specific and content-mediated.",
        "Indexer as the instruction gate: top_k=2048 > probe length, sel is plain causal mask.",
        "Near-orthogonal router rows at L38: mean offdiag cos 0.466 (historical claim was for expert gate matrices, "
        "not the router; router rows are correlated).",
    ],
    "output_side_appendix": {
        "file": "genlaw_decision.json",
        "summary": "Delta is content-dependent (cross-repeat cos 0.094), not additive. A rank-256 linear operator on "
                   "the residual captures 20% of held-out shift energy (rel 0.894 vs mean 0.967); confirmation splits "
                   "23%/28%. This is the OUTPUT shape of the weight mechanism, not the mechanism itself. The ~80% "
                   "uncaptured energy is the prefix K/V readout that is not a function of the current residual alone.",
        "flat_lowrank_best_rel": gen["H2_operator"]["flat_lowrank_ridge"]["best_rel"],
        "flat_lowrank_best_energy": gen["H2_operator"]["flat_lowrank_ridge"]["best_energy"],
        "mean_baseline_rel": gen["H1_additive"]["global_mean_rel"],
        "lookup_cross_repeat_rel": gen["H1_additive"]["lookup_sentence_position_cross_repeat_rel"],
        "shift_cross_repeat_cos_median": gen["noise_floor"]["shift_cross_repeat_cos_median"],
        "behavior_boundary_rank128_top1_match": gen["behavior_output_head"]["boundary_newline_token"]["rank128_top1_match"],
        "behavior_boundary_rank128_logit_shift_rel": gen["behavior_output_head"]["boundary_newline_token"]["rank128_logit_shift_rel"],
    },
    "verdict": "The generative law exists and is the weight circuit itself: attention QK retrieval + OV write, "
               "GDN delta fast-weights, MoE routing, HC gated scatter. Reconstructed weight-only on held-out prompts "
               "to the quantization floor (rel ~0.01, cos>=0.9996). The instruction effect is generated per-query by "
               "reading prefix K/V through these circuits - it is NOT a storable per-context vector and NOT a fixed "
               "matrix on the current residual. The compact descriptor is the set of weight matrices "
               "(~27M/attention layer, ~34M/GDN layer) whose per-head QK selectivity is rank~83 in head space.",
}

out_path = ROOT / "mech_weight_mechanism.json"
with out_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("artifact", out_path)
print(json.dumps(report["verdict"], ensure_ascii=False))