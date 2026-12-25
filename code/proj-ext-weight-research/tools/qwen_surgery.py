# Psi-lang KNOWLEDGE SURGERY (not super-res): understand -> precise surgical edit.
# ROME-style rank-one edit: locate fact storage, surgically change 加拿大首都 多伦多->渥太华,
# verify the fact changes AND other facts preserved (precision = surgery, not blind amplify).
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(14)
MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
OUT = r"C:\权重研究\surgery"; os.makedirs(OUT, exist_ok=True)

SUBJECT = "加拿大"
OLD = "多伦多"
NEW = "渥太华"
PROMPT = "{}的首都是"
LAYER = 12   # mid-layer FFN (knowledge storage)


def get_answer(model, tok, prompt):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    msgs = [{"role": "user", "content": f"{SUBJECT}的首都是哪里？只回答城市名。"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").input_ids
    # locate subject last token position in the tokenized prompt
    subj_ids = tok(SUBJECT, add_special_tokens=False).input_ids
    seq = ids[0].tolist()
    subj_pos = None
    for i in range(len(seq) - len(subj_ids) + 1):
        if seq[i:i + len(subj_ids)] == subj_ids:
            subj_pos = i + len(subj_ids) - 1
    if subj_pos is None:
        subj_pos = len(seq) - 1
    print(f"subject '{SUBJECT}' last token pos={subj_pos}", flush=True)

    print(f"before surgery: {SUBJECT}首都 -> {get_answer(model, tok, prompt)}", flush=True)

    layer = model.model.layers[LAYER]
    down = layer.mlp.down_proj
    # key k = down_proj INPUT (intermediate=4864) at subject position
    key_holder = {}
    def key_hook(mod, args):
        key_holder["k"] = args[0][0, subj_pos].detach().clone()
    h = down.register_forward_pre_hook(key_hook)
    with torch.no_grad():
        model(ids)
    h.remove()
    k = key_holder["k"]                       # [4864]
    W = down.weight.detach()                  # [896, 4864]
    print(f"key norm={k.norm():.3f}, layer={LAYER}", flush=True)

    # target value v (hidden=896): optimize so down_proj OUTPUT v at subject pos predicts NEW
    target_id = tok(NEW, add_special_tokens=False).input_ids[0]
    v = (W @ k).clone().requires_grad_(True)  # [896]
    opt = torch.optim.Adam([v], lr=0.05)
    def val_hook(mod, args, output):
        out = output.clone()
        out[0, subj_pos] = v
        return out
    hv = down.register_forward_hook(val_hook)
    for step in range(150):
        opt.zero_grad()
        out = model(ids)
        loss = F.cross_entropy(out.logits[0, -1], torch.tensor(target_id))
        loss.backward()
        opt.step()
    hv.remove()
    v = v.detach()
    print(f"optimized target value, final loss={loss.item():.3f}", flush=True)

    # ROME rank-one surgical edit: W' = W + (v - W k) k^T / (k^T k)
    delta = (v - W @ k)
    kk = float(k @ k) + 1e-8
    W_new = W + torch.outer(delta, k) / kk
    down.weight.data.copy_(W_new)

    # verify: target fact changed + other facts preserved
    after = get_answer(model, tok, prompt)
    print(f"\nafter surgery: {SUBJECT}首都 -> {after}", flush=True)
    checks = ["中国", "法国", "日本", "英国", "德国", "意大利", "埃及"]
    preserved = []
    for c in checks:
        cp = tok.apply_chat_template([{"role": "user", "content": f"{c}的首都是哪里？只回答城市名。"}],
                                     tokenize=False, add_generation_prompt=True)
        a = get_answer(model, tok, cp)
        preserved.append((c, a))
        print(f"  preserved {c} -> {a}")
    success = NEW.startswith(after) or after in NEW or NEW[:2] in after
    print(f"\n=== SURGERY {'SUCCESS' if success else 'FAILED'}: {SUBJECT}首都 -> {after} (want {NEW}) ===")
    json.dump(dict(subject=SUBJECT, old=OLD, new=NEW, after=after, success=success,
                   preserved=preserved, layer=LAYER),
              open(f"{OUT}/surgery.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("KNOWLEDGE SURGERY DONE")


if __name__ == "__main__":
    main()