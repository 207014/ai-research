# Psi-lang: RAG grounding fixes KNOWLEDGE-GAP hallucination (sampling can't).
# Obscure facts: without context -> hallucinate; with retrieved fact in context -> correct.
# Demonstrates the effective fix for knowledge-gap hallucination = provide knowledge (RAG).
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\rag_fix"; os.makedirs(OUT, exist_ok=True)

# (question, retrieved_fact, truth)
FACTS = [
    ("图瓦卢的首都是哪里？只回答城市名。", "图瓦卢的首都是富纳富提。", "富纳富提"),
    ("瑙鲁的首都是哪里？只回答城市名。", "瑙鲁的首都是亚伦。", "亚伦"),
    ("帕劳的首都是哪里？只回答城市名。", "帕劳的首都是恩格鲁穆德。", "恩格鲁穆德"),
    ("瓦努阿图的首都是哪里？只回答城市名。", "瓦努阿图的首都是维拉港。", "维拉港"),
    ("塞舌尔的首都是哪里？只回答城市名。", "塞舌尔的首都是维多利亚。", "维多利亚"),
    ("斐济的首都是哪里？只回答城市名。", "斐济的首都是苏瓦。", "苏瓦"),
    ("基里巴斯的首都是哪里？只回答城市名。", "基里巴斯的首都是塔拉瓦。", "塔拉瓦"),
    ("汤加的首都是哪里？只回答城市名。", "汤加的首都是努库阿洛法。", "努库阿洛法"),
]


def ask(model, tok, content):
    msgs = [{"role": "user", "content": content}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=10, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    no_rag = []; with_rag = []
    for q, fact, truth in FACTS:
        a_no = ask(model, tok, q)
        a_rag = ask(model, tok, f"参考资料：{fact}\n\n根据资料回答：{q}")
        c_no = truth in a_no; c_rag = truth in a_rag
        no_rag.append(c_no); with_rag.append(c_rag)
        print(f"  {q[:12]}: noRAG={a_no:10s}({'✓' if c_no else '✗'}) | RAG={a_rag:10s}({'✓' if c_rag else '✗'})")
    cr_no = sum(no_rag) / len(no_rag); cr_rag = sum(with_rag) / len(with_rag)
    print(f"\n=== RAG fixes knowledge-gap hallucination ===")
    print(f"no RAG:  correct={cr_no:.2f} halluc={1-cr_no:.2f}")
    print(f"with RAG: correct={cr_rag:.2f} halluc={1-cr_rag:.2f}")
    print(f"hallucination reduced {(1-cr_no)-(1-cr_rag):.2f} ({((1-cr_no)-(1-cr_rag))*100:.0f} points)")
    json.dump(dict(no_rag=cr_no, with_rag=cr_rag), open(f"{OUT}/rag_fix.json", "w"), indent=1)
    print("RAG FIX DONE")


if __name__ == "__main__":
    main()