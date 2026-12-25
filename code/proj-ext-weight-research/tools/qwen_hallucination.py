# Test owner's hypothesis: HALLUCINATION = FUZZY representations (v2, proper chat generation).
# Use chat template, generate answer, measure confidence (entropy/margin) on the answer tokens.
# Compare facts model KNOWS (correct) vs HALLUCINATES (wrong). Fuzzier hallucination -> super-res fix.
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\hallucination"; os.makedirs(OUT, exist_ok=True)

FACTS = [
    ("中国", "北京", True), ("法国", "巴黎", True), ("日本", "东京", True),
    ("英国", "伦敦", True), ("德国", "柏林", True), ("意大利", "罗马", True),
    ("韩国", "首尔", True), ("俄罗斯", "莫斯科", True), ("加拿大", "渥太华", True),
    ("澳大利亚", "堪培拉", True), ("埃及", "开罗", True), ("巴西", "巴西利亚", True),
    ("图瓦卢", "富纳富提", False), ("瑙鲁", "亚伦", False), ("帕劳", "恩格鲁穆德", False),
    ("基里巴斯", "塔拉瓦", False), ("瓦努阿图", "维拉港", False), ("圣马力诺", "圣马力诺", False),
    ("列支敦士登", "瓦杜兹", False), ("安道尔", "安道尔城", False), ("马耳他", "瓦莱塔", False),
    ("塞舌尔", "维多利亚", False), ("斐济", "苏瓦", False), ("汤加", "努库阿洛法", False),
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    rows = []
    with torch.no_grad():
        for country, capital, known in FACTS:
            msgs = [{"role": "user", "content": f"{country}的首都是哪里？只回答城市名。"}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").input_ids
            out = model.generate(ids, max_new_tokens=8, do_sample=False,
                                 output_scores=True, return_dict_in_generate=True,
                                 pad_token_id=tok.eos_token_id)
            gen = out.sequences[0][ids.shape[1]:]
            answer = tok.decode(gen, skip_special_tokens=True).strip()
            # fuzziness on first generated token (the answer)
            logits = out.scores[0][0]
            probs = F.softmax(logits, dim=-1)
            top = probs.topk(10).values
            top = top / top.sum()
            ent = float(-(top * (top + 1e-12).log()).sum())
            srt = probs.sort(descending=True).values
            margin = float(srt[0] - srt[1])
            top1 = float(srt[0])
            correct = capital in answer
            rows.append(dict(country=country, capital=capital, known=known, answer=answer,
                             correct=correct, entropy=round(ent, 3), margin=round(margin, 3), top1=round(top1, 3)))
            print(f"  {country:8s} 真={capital:8s} 答={answer:10s} {'✓' if correct else '✗'}  ent={ent:.2f} m={margin:.3f} t1={top1:.3f}")

    cr = [r for r in rows if r["correct"]]; wr = [r for r in rows if not r["correct"]]
    kn = [r for r in rows if r["known"]]; ob = [r for r in rows if not r["known"]]
    def avg(rs, k): return sum(r[k] for r in rs) / max(len(rs), 1)
    print("\n=== HALLUCINATION = FUZZY? ===")
    print(f"correct ({len(cr)}): ent={avg(cr,'entropy'):.3f} margin={avg(cr,'margin'):.3f} top1={avg(cr,'top1'):.3f}")
    print(f"wrong   ({len(wr)}): ent={avg(wr,'entropy'):.3f} margin={avg(wr,'margin'):.3f} top1={avg(wr,'top1'):.3f}")
    print(f"known   ({len(kn)}): ent={avg(kn,'entropy'):.3f} top1={avg(kn,'top1'):.3f}  correct_rate={avg(kn,'correct'):.2f}")
    print(f"obscure ({len(ob)}): ent={avg(ob,'entropy'):.3f} top1={avg(ob,'top1'):.3f}  correct_rate={avg(ob,'correct'):.2f}")
    hyp_ent = avg(wr, "entropy") > avg(cr, "entropy")
    hyp_t1 = avg(wr, "top1") < avg(cr, "top1")
    print(f"\nwrong fuzzier (entropy): {'YES' if hyp_ent else 'no'}; wrong lower top1: {'YES' if hyp_t1 else 'no'}")
    json.dump(dict(rows=rows, hyp_entropy=hyp_ent, hyp_top1=hyp_t1),
              open(f"{OUT}/hallucination.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()