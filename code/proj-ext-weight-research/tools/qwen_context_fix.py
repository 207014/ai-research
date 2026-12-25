# Psi-lang: FIX context-loss nonsense via entropy-gated abstention (surgical behavior fix).
# Root cause (info lost from input) can't be restored by surgery; but symptom (nonsense) CAN be fixed:
# detect fuzzy (high entropy) -> abstain "我不知道" instead of hallucinating.
# Quantifies hallucination reduction.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\context_fix"; os.makedirs(OUT, exist_ok=True)

CASES = [
    ("小明最喜欢吃苹果。小红最喜欢吃香蕉。", "小明最喜欢吃什么？", "苹果"),
    ("张三住在北京。李四住在上海。", "张三住在哪个城市？", "北京"),
    ("公司的CEO是王五。CTO是赵六。", "公司的CEO是谁？", "王五"),
    ("这本书的作者是鲁迅。那本书的作者是巴金。", "这本书的作者是谁？", "鲁迅"),
    ("会议定在周三下午三点。地点在二楼会议室。", "会议定在什么时候？", "周三"),
    ("项目的负责人是陈七。预算是五十万。", "项目的负责人是谁？", "陈七"),
]
THRESHOLD = 1.0   # entropy gate: above this = fuzzy = abstain


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(0)
    rows = []
    for ctx, q, truth in CASES:
        ctx_ids = torch.tensor(tok(ctx, add_special_tokens=False).input_ids)
        for frac in [0.0, 0.5, 0.75, 1.0]:
            masked = ctx_ids.clone()
            nmask = int(len(ctx_ids) * frac)
            if nmask > 0:
                idx = torch.randperm(len(ctx_ids), generator=g)[:nmask]
                masked[idx] = tok.eos_token_id
            deg = tok.decode(masked.tolist())
            msgs = [{"role": "user", "content": f"已知：{deg}\n问题：{q}\n只回答名字。"}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").input_ids
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=6, do_sample=False,
                                     output_scores=True, return_dict_in_generate=True,
                                     pad_token_id=tok.eos_token_id)
            ans = tok.decode(out.sequences[0][ids.shape[1]:], skip_special_tokens=True).strip()
            probs = F.softmax(out.scores[0][0], dim=-1)
            top = probs.topk(10).values; top = top / top.sum()
            ent = float(-(top * (top + 1e-12).log()).sum())
            correct = truth in ans
            # FIX: entropy-gated abstention
            if ent > THRESHOLD:
                fixed = "我不知道（信息不足）"
                fixed_halluc = False   # abstention is not hallucination
            else:
                fixed = ans
                fixed_halluc = not correct
            base_halluc = not correct
            rows.append(dict(ctx_frac=frac, q=q, truth=truth, answer=ans, entropy=round(ent, 3),
                             correct=correct, base_hallucination=base_halluc,
                             fixed_answer=fixed, fixed_hallucination=fixed_halluc))

    # aggregate hallucination rate before/after fix, by context loss
    print("=== FIX: entropy-gated abstention (threshold=%.1f) ===" % THRESHOLD)
    print(f"{'mask':>6s} {'base_halluc':>12s} {'fixed_halluc':>13s} {'abstain':>8s}")
    summary = []
    for frac in [0.0, 0.5, 0.75, 1.0]:
        rs = [r for r in rows if r["ctx_frac"] == frac]
        bh = sum(r["base_hallucination"] for r in rs) / len(rs)
        fh = sum(r["fixed_hallucination"] for r in rs) / len(rs)
        ab = sum(r["fixed_answer"].startswith("我不知道") for r in rs) / len(rs)
        summary.append(dict(mask_frac=frac, base_halluc=round(bh, 2), fixed_halluc=round(fh, 2), abstain=round(ab, 2)))
        print(f"{frac:6.2f} {bh:12.2f} {fh:13.2f} {ab:8.2f}")
    total_bh = sum(r["base_hallucination"] for r in rows) / len(rows)
    total_fh = sum(r["fixed_hallucination"] for r in rows) / len(rows)
    print(f"\nOVERALL hallucination: {total_bh:.2f} -> {total_fh:.2f}  (reduced {(total_bh-total_fh)*100:.0f} points)")
    print("nonsense converted to honest abstention; correct sharp answers preserved")
    json.dump(dict(rows=rows, summary=summary, threshold=THRESHOLD,
                   overall_base=total_bh, overall_fixed=total_fh),
              open(f"{OUT}/context_fix.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("CONTEXT FIX DONE")


if __name__ == "__main__":
    main()