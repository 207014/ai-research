import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import Config
from life.model.model import LifeModel


def budget(cfg):
    with torch.device("meta"):
        model = LifeModel(cfg, [])
    parameters = {name: p.numel() for name, p in model.named_parameters()}
    assert all(p.device.type == "meta" for p in model.parameters())
    groups = {}
    for name, count in parameters.items():
        group = ".".join(name.split(".")[:2]) if name.startswith("blocks.") else name.split(".")[0]
        groups[group] = groups.get(group, 0) + count
    buffers = sum(b.numel() * b.element_size() for b in model.buffers())
    d, H, dk, dv = cfg.d, cfg.heads, cfg.dk, cfg.dv
    C = H * (2 * dk + dv)
    rows = []
    for i, kind in enumerate(cfg.pattern):
        terms = {}
        if kind == "G":
            terms["qkv"] = d * H * (2 * dk + dv)
            terms["beta_and_decay_projection"] = 2 * d * H
            terms["output_gate_projection"] = d * H * dv
            terms["output_projection"] = d * H * dv
            terms["depthwise_conv"] = C * cfg.conv_k
            terms["delta_contract_update_read"] = 3 * H * dk * dv
        else:
            terms["swa_projections"] = 4 * d * H * dk
            terms["swa_score_and_read"] = 2 * (cfg.window_max + cfg.n_sink) * H * dk
        if i in cfg.pkm_layers:
            terms["pkm_query"] = d * cfg.pkm_heads * cfg.pkm_dq
            terms["pkm_half_key_scores"] = 2 * cfg.pkm_heads * cfg.pkm_sub * (cfg.pkm_dq // 2)
            terms["pkm_room_projection"] = d * cfg.pkm_heads
            terms["pkm_value_and_room_reduce"] = cfg.pkm_heads * (cfg.pkm_k + 1) * d
            terms["pkm_gate_and_output_projection"] = 2 * d * d
        else:
            terms["dense_swiglu"] = 3 * d * cfg.ffn
        rows.append({"layer": i, "kind": kind, "ffn": "PKM" if i in cfg.pkm_layers else "SwiGLU",
                     "mac_terms": terms, "mac": sum(terms.values())})
    total = sum(parameters.values())
    nG, nA = cfg.pattern.count("G"), cfg.pattern.count("A")
    gdn_state = nG * (H * dk * dv + (cfg.conv_k - 1) * C)
    swa_state = nA * (cfg.window_max - 1) * 2 * H * dk
    model_shared = parameters["mem_values.weight"]
    assert model_shared == cfg.pkm_sub ** 2 * d
    assert len({id(b.ffn.values[0]) for b in model.blocks if hasattr(b.ffn, "values")}) <= 1
    cross_items = cfg.ret_rounds * cfg.k_ret + max(cfg.ev_fetch_cap, 0) + cfg.n_ident
    return {
        "config": asdict(cfg), "allocation_device": "meta", "numerical_model_executed": False,
        "parameter_count": total, "parameter_groups": groups, "registered_buffers_bytes": buffers,
        "parameter_bytes_fp32": total * 4, "shared_pkm_value_parameters": model_shared,
        "shared_pkm_value_bytes_fp32": model_shared * 4,
        "dense_adamw_fp32_weight_grad_two_moments_bytes": total * 16,
        "optimizer_scope": "All parameters trainable and dense fp32 states; excludes activations, temporaries, allocator and library. Sparse optimizers/frozen parameters require a separate count.",
        "layers": rows, "logit_head_mac": d * cfg.vocab_size,
        "no_library_steady_token_mac": sum(r["mac"] for r in rows) + d * cfg.vocab_size,
        "mac_scope": "Batch-one token, saturated SWA window, no cross-memory plan. One multiply-accumulate counts as one MAC (about two FLOPs); excludes norm, nonlinearities, softmax/topk, indexing, copy, runtime overhead and retrieval events. Not a speed measurement.",
        "variable_memory_work": {
            "cross_layers": nA, "slots_per_query_with_identity": cross_items,
            "cross_projection_mac_per_token_per_A_layer": 2 * d * d,
            "cross_score_value_mac_per_attended_token_per_A_layer": 2 * d,
            "shared_memkv_mac_per_plan_content_row_per_forward_call": 2 * d * d,
            "card_mac_per_stored_unit": d * cfg.card_dim,
            "query_mac_per_queried_unit": d * cfg.card_dim,
            "library_candidate_score_mac_per_query_per_round_per_eligible_card": cfg.card_dim,
            "remark": "Retrieved row counts, padded plan sizes, identity and library size are runtime inputs; these costs cannot be hidden in a fixed token MAC total.",
        },
        "batch_one_state": {
            "gdn_S_and_conv_bytes_fp32": gdn_state * 4,
            "swa_KV_bytes_fp32": swa_state * 4,
            "swa_position_bytes_int64": nA * (cfg.window_max - 1) * 8,
            "pending_unit_hbuf_bytes_fp32_upper": cfg.unit_cap * d * 4,
            "excluded": "Episodic library, identity/cache, retrieval carry/plan, activations, allocator and host metadata.",
        },
        "library_content_storage": {
            "TorchLibrary_bytes_per_content_token_fp32": d * 4,
            "million_content_tokens_fp32_bytes": 1_000_000 * d * 4,
            "scope": "Content rows only, excluding cards/metadata/duplication; numerical int8 quantization in TorchLibrary keeps floating tensor storage.",
        },
        "source_compute_ratio": None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or not args.report.parent.is_dir():
        parser.error("Use a new report under an existing directory")
    archived = Config(vocab_size=32284, d=1536, heads=8, dk=64, dv=64, ffn=4608,
                      card_dim=256, chunk=8, window_max=128,
                      pkm_layers=(), pkm_sub=64, pkm_heads=2, pkm_k=4, pkm_dq=128, n_sink=1)
    full = replace(archived, pkm_layers=(2, 5), pkm_sub=512, pkm_k=32, window_max=512)
    cases = {"archived_d1536_probe_config": budget(archived),
             "full_memory_d1536_budget_scenario_not_selected_checkpoint": budget(full)}
    assert all(r["ffn"] == "SwiGLU" for r in cases["archived_d1536_probe_config"]["layers"])
    assert [r["layer"] for r in cases[next(reversed(cases))]["layers"] if r["ffn"] == "PKM"] == [2, 5]
    hashes = {name: hashlib.sha256((LIFE / "life/model" / name).read_bytes()).hexdigest()
              for name in ("model.py", "config.py", "gdn.py", "attn.py", "memory.py", "lib.py")}
    report = {"schema": "psi-native-resource-account/v1", "source_sha256": hashes,
              "cases": cases, "checkpoint_modified": False, "training_started": False}
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    for name, case in cases.items():
        print(json.dumps({"case": name, "parameters": case["parameter_count"],
                          "fp32_GiB": case["parameter_bytes_fp32"] / 2 ** 30,
                          "no_library_MAC": case["no_library_steady_token_mac"],
                          "dense_training_min_GiB": case["dense_adamw_fp32_weight_grad_two_moments_bytes"] / 2 ** 30}), flush=True)


if __name__ == "__main__":
    main()
