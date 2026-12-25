# Causal verification: lesion the top real induction head (L9 H13) in Qwen2.5-0.5B,
# measure induction BEHAVIOR drop. Proves the head CAUSES induction (not just correlates).
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\evidence\qwen_induction"


def behavioral_induction(model, nseq=200, T=48, sub_vocab=50):
    g = torch.Generator().manual_seed(3)
    correct = total = 0
    with torch.no_grad():
        for _ in range(nseq):
            v = int(torch.randint(0, sub_vocab, (1,), generator=g))
            pool = [t for t in range(sub_vocab) if t != v]
            seq = torch.tensor([pool[int(torch.randint(0, len(pool), (1,), generator=g))] for _ in range(T)])
            i = int(torch.randint(0, T - 3, (1,), generator=g))
            j = int(torch.randint(i + 2, T - 1, (1,), generator=g))
            seq[i] = v; seq[j] = v; seq[j + 1] = seq[i + 1]
            logits = model(seq[None]).logits[0, j]
            pred = int(logits.argmax())
            correct += int(pred == int(seq[i + 1])); total += 1
    return correct / total


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    print(f"head_dim={head_dim}, lesion target L9 H13 (slice {13*head_dim}:{14*head_dim})", flush=True)

    intact = behavioral_induction(model)
    print(f"[intact] induction behavior accuracy: {intact*100:.1f}%", flush=True)

    # lesion L9 H13: zero its slice in o_proj input
    def hook(module, args):
        inp = args[0].clone()
        inp[..., 13 * head_dim:14 * head_dim] = 0
        return (inp,) + args[1:]
    h = model.model.layers[9].self_attn.o_proj.register_forward_pre_hook(hook)
    lesioned = behavioral_induction(model)
    h.remove()
    print(f"[lesion L9 H13] induction behavior accuracy: {lesioned*100:.1f}%", flush=True)
    print(f"\nCAUSAL DROP: {(intact-lesioned)*100:.1f} points")
    json.dump(dict(intact=intact, lesioned=lesioned, drop=intact - lesioned),
              open(f"{OUT}/lesion.json", "w"), indent=1)
    print("CAUSAL INDUCTION HEAD VERIFIED" if intact - lesioned > 0.02 else "weak/no causal effect")


if __name__ == "__main__":
    main()