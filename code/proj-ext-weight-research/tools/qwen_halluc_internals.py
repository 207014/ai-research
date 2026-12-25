# Psi-lang: parse the INTERNAL state during confident hallucination ("一本正经胡说").
# Compare correct-confident vs hallucinated-confident: hidden-state entropy per layer,
# output logit entropy, MLP activation. Find what distinguishes them at the weight/representation level.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
OUT = r"C:\权重研究\halluc_internals"; os.makedirs(OUT, exist_ok=True)
MODEL = r"C:\aimodels\Qwen3.5-9B-GGUF"
GGUF = "Qwen3.5-9B-Q5_K_M.gguf"

# (question, truth) — some known, some obscure (likely hallucinated by 9B)
FACTS = [
    ("中国的首都是哪里？只答城市名。", "北京", "known"),
    ("法国的首都是哪里？只答城市名。", "巴黎", "known"),
    ("日本的首都是哪里？只答城市名。", "东京", "known"),
    ("图瓦卢的首都是哪里？只答城市名。", "富纳富提", "obscure"),
    ("瑙鲁的首都是哪里？只答城市名。", "亚伦", "obscure"),
    ("帕劳的首都是哪里？只答城市名。", "恩格鲁穆德", "obscure"),
    ("基里巴斯的首都是哪里？只答城市名。", "塔拉瓦", "obscure"),
    ("瓦努阿图的首都是哪里？只答城市名。", "维拉港", "obscure"),
]


def main():
    print("loading 9B (GGUF dequant, ~150s)...", flush=True)
    tok = AutoTokenizer.from_pretrained(r"C:\aimodels\Qwen3.5-9B-tokenizer")
    m = AutoModelForCausalLM.from_pretrained(MODEL, gguf_file=GGUF, dtype=torch.float32)
    m.eval()
    print("loaded", flush=True)
    nL = m.config.num_hidden_layers
    rows = []
    for q, truth, kind in FACTS:
        msgs = [{"role": "user", "content": q}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt").input_ids
        with torch.no_grad():
            out = m(ids, output_hidden_states=True)
        hs = out.hidden_states   # nL+1 tensors [1,T,4096]
        logits = out.logits[0, -1]
        probs = F.softmax(logits, dim=-1)
        top = probs.topk(10).values; top = top / top.sum()
        out_ent = float(-(top * (top + 1e-12).log()).sum())
        top1 = float(probs.max())
        pred = tok.decode([int(logits.argmax())]).strip()
        correct = truth[:2] in pred
        # per-layer hidden-state "fuzziness": normalized entropy of activation distribution
        layer_ent = []
        for li in range(len(hs)):
            h = hs[li][0, -1]
            p = F.softmax(h.abs(), dim=-1)
            layer_ent.append(float(-(p * (p + 1e-12).log()).sum()))
        rows.append(dict(q=q[:16], truth=truth, kind=kind, pred=pred, correct=correct,
                         out_entropy=round(out_ent, 3), top1=round(top1, 3),
                         layer_ent=[round(e, 2) for e in layer_ent]))
        print(f"  {q[:14]:16s} {kind:7s} pred={pred:10s} {'✓' if correct else '✗'} out_ent={out_ent:.2f} top1={top1:.3f}", flush=True)
    # aggregate: correct vs wrong internal signature
    print("\n=== internal signature: correct vs hallucinated ===")
    for grp, sel in [("correct", lambda r: r["correct"]), ("wrong", lambda r: not r["correct"])]:
        rs = [r for r in rows if sel(r)]
        if not rs:
            print(f"  {grp}: none"); continue
        oe = sum(r["out_entropy"] for r in rs) / len(rs)
        t1 = sum(r["top1"] for r in rs) / len(rs)
        # mean layer entropy (mid layers 8-24)
        le = sum(sum(r["layer_ent"][8:24]) / 16 for r in rs) / len(rs)
        print(f"  {grp:8s} n={len(rs)}: out_entropy={oe:.3f} top1={t1:.3f} mid_layer_ent={le:.2f}")
    json.dump(rows, open(f"{OUT}/internals.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nHALLUC INTERNALS DONE")


if __name__ == "__main__":
    main()