# Pure WEIGHT-DRIVEN CLI chat with real Qwen2.5-0.5B-Instruct (neural, no symbolic rules).
# Weights do everything (attention/MLP generation). No if-else, no canned intro. Like a normal model.
# Run in your terminal:  python qwen_chat_cli.py
import os, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
torch.set_num_threads(14)


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    print("加载千问2.5-0.5B（纯权重神经模型）…", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    print("就绪。纯权重驱动，无规则。输入对话，quit 退出。\n", flush=True)
    history = []
    while True:
        try:
            u = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if u.lower() in ("quit", "exit", "退出", "q"):
            break
        if not u:
            continue
        history.append({"role": "user", "content": u})
        text = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=256, do_sample=True,
                                 temperature=0.7, top_p=0.8, pad_token_id=tok.eos_token_id)
        resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": resp})
        print("千问> " + resp + "\n", flush=True)


if __name__ == "__main__":
    main()