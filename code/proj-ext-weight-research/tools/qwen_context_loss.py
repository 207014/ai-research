# Psi-lang: CONTEXT LOSS -> NONSENSE. Degrade context progressively, measure answer fuzziness.
# Hypothesis: losing context info -> fuzzy representations -> hallucination/nonsense.
# Quantifies how much context loss triggers nonsense (connects hallucination=fuzzy).
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\context_loss"; os.makedirs(OUT, exist_ok=True)

CASES = [
    ("小明最喜欢吃苹果。小红最喜欢吃香蕉。", "小明最喜欢吃什么？", "苹果"),
    ("张三住在北京。李四住在上海。", "张三住在哪个城市？", "北京"),
    ("公司的CEO是王五。CTO是赵六。", "公司的CEO是谁？", "王五"),
    ("这本书的作者是鲁迅。那本书的作者是巴金。", "这本书的作者是谁？", "鲁迅"),
]


def fuzz(probs):
    top = probs.topk(10).values; top = top / top.sum()
    ent = float(-(top * (top + 1e-12).log()).sum())
    return ent, float(probs.max())


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(0)
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]   # fraction of context tokens masked
    results = []
    for ctx, q, truth in CASES:
        ctx_ids = torch.tensor(tok(ctx, add_special_tokens=False).input_ids)
        row = dict(context=ctx, question=q, truth=truth, levels=[])
        for frac in levels:
            # mask random fraction of context tokens
            masked = ctx_ids.clone()
            nmask = int(len(ctx_ids) * frac)
            if nmask > 0:
                idx = torch.randperm(len(ctx_ids), generator=g)[:nmask]
                masked[idx] = tok.eos_token_id   # corrupt context tokens
            deg_ctx = tok.decode(masked.tolist())
            msgs = [{"role": "user", "content": f"已知：{deg_ctx}\n问题：{q}\n只回答名字。"}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").input_ids
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=6, do_sample=False,
                                     output_scores=True, return_dict_in_generate=True,
                                     pad_token_id=tok.eos_token_id)
            ans = tok.decode(out.sequences[0][ids.shape[1]:], skip_special_tokens=True).strip()
            probs = F.softmax(out.scores[0][0], dim=-1)
            ent, t1 = fuzz(probs)
            correct = truth in ans
            row["levels"].append(dict(mask_frac=frac, answer=ans, correct=correct,
                                      entropy=round(ent, 3), top1=round(t1, 3)))
        results.append(row)
        print(f"\n=== {q} (truth={truth}) ===")
        for lv in row["levels"]:
            print(f"  mask{lv['mask_frac']:.2f}: {lv['answer']:10s} {'✓' if lv['correct'] else '✗'} ent={lv['entropy']:.2f} t1={lv['top1']:.3f}")

    # aggregate: correctness & fuzziness vs context loss
    print("\n=== CONTEXT LOSS -> NONSENSE (aggregate) ===")
    agg = []
    for frac in levels:
        rs = [r["levels"][i] for r in results for i in [levels.index(frac)]]
        cr = sum(x["correct"] for x in rs) / len(rs)
        ent = sum(x["entropy"] for x in rs) / len(rs)
        t1 = sum(x["top1"] for x in rs) / len(rs)
        agg.append(dict(mask_frac=frac, correct_rate=round(cr, 2), entropy=round(ent, 3), top1=round(t1, 3)))
        print(f"  mask{frac:.2f}: correct_rate={cr:.2f} entropy={ent:.3f} top1={t1:.3f}")
    json.dump(dict(cases=results, aggregate=agg), open(f"{OUT}/context_loss.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nCONTEXT LOSS DONE")


if __name__ == "__main__":
    main()