# Psi-lang: CAUSAL TRACING v2 — component-level patching (localize reasoning circuit).
# Patch MLP output (knowledge) and attention output (routing) at subject position per layer.
# Localizes WHICH layer's WHICH component carries the reasoning -> causal circuit graph.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\causal"; os.makedirs(OUT, exist_ok=True)

CLEAN = "法国的首都是巴黎，巴黎所在的国家是"
CORRUPT = "xx的首都是yy，yy所在的国家是"
TARGET = "法国"


def tlogit(model, ids, tid):
    with torch.no_grad():
        return float(model(ids).logits[0, -1, tid])


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    nL = model.config.num_hidden_layers
    tid = tok(TARGET, add_special_tokens=False).input_ids[0]
    cids = tok(CLEAN, return_tensors="pt").input_ids
    xids = tok(CORRUPT, return_tensors="pt").input_ids
    T = cids.shape[1]
    # subject position: last token of second "巴黎" (the multi-hop subject)
    seq = cids[0].tolist()
    baj = tok("巴黎", add_special_tokens=False).input_ids
    positions = [i + len(baj) - 1 for i in range(len(seq) - len(baj) + 1) if seq[i:i+len(baj)] == baj]
    subj_pos = positions[-1] if positions else T - 1
    print(f"subject pos={subj_pos} (last 巴黎 token)", flush=True)

    cl = tlogit(model, cids, tid); xl = tlogit(model, xids, tid)
    print(f"clean={cl:.2f} corrupt={xl:.2f}", flush=True)

    # capture clean MLP outputs (down_proj) and attention outputs per layer
    clean_mlp = {}; clean_attn = {}
    hooks = []
    for li in range(nL):
        def mkm(li):
            def hook(mod, args, output):
                clean_mlp[li] = output.detach().clone()
            return hook
        def mka(li):
            def hook(mod, args, output):
                clean_attn[li] = (output[0] if isinstance(output, tuple) else output).detach().clone()
            return hook
        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_hook(mkm(li)))
        hooks.append(model.model.layers[li].self_attn.register_forward_hook(mka(li)))
    with torch.no_grad():
        model(cids)
    for h in hooks:
        h.remove()

    def patch_mlp(li):
        def hook(mod, args, output):
            out = output.clone(); out[0, subj_pos] = clean_mlp[li][0, subj_pos]; return out
        return hook
    def patch_attn(li):
        def hook(mod, args, output):
            o = output[0] if isinstance(output, tuple) else output
            o = o.clone(); o[0, subj_pos] = clean_attn[li][0, subj_pos]
            return (o,) + output[1:] if isinstance(output, tuple) else o
        return hook

    print("\n=== MLP knowledge causal restoration (patch MLP@subject per layer) ===")
    mlp_rest = {}
    for li in range(nL):
        h = model.model.layers[li].mlp.down_proj.register_forward_hook(patch_mlp(li))
        p = tlogit(model, xids, tid); h.remove()
        r = (p - xl) / (cl - xl + 1e-8); mlp_rest[li] = round(r, 3)
        print(f"  L{li:2d} MLP: {r:.3f} {'#'*int(max(r,0)*30)}")
    print("\n=== attention routing causal restoration (patch attn@subject per layer) ===")
    attn_rest = {}
    for li in range(nL):
        h = model.model.layers[li].self_attn.register_forward_hook(patch_attn(li))
        p = tlogit(model, xids, tid); h.remove()
        r = (p - xl) / (cl - xl + 1e-8); attn_rest[li] = round(r, 3)
        print(f"  L{li:2d} attn: {r:.3f} {'#'*int(max(r,0)*30)}")

    mtop = sorted(mlp_rest.items(), key=lambda x: -x[1])[:5]
    atop = sorted(attn_rest.items(), key=lambda x: -x[1])[:5]
    print(f"\nmost causal MLP layers: {mtop}")
    print(f"most causal attn layers: {atop}")
    json.dump(dict(mlp_rest=mlp_rest, attn_rest=attn_rest, mlp_top=mtop, attn_top=atop, subj_pos=subj_pos),
              open(f"{OUT}/causal.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("CAUSAL CIRCUIT DONE")


if __name__ == "__main__":
    main()