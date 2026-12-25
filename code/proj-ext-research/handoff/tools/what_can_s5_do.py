"""What can the s5 model actually do? Two fair probes, both on things it WAS trained on:
  (A) continue a real article (stage-1 course: article text, next-token prediction)
  (B) finish an arithmetic equation (stage-4 course: stepped arithmetic)
Greedy decoding, so the result is reproducible. Read-only. ASCII-safe via backslashreplace."""
import sys, random
sys.path.insert(0, "D:/研究/life")
import torch
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.train.data import load_texts, load_vocab

torch.set_num_threads(14)
CK = "D:/研究/life/checkpoints/s5_d256.pt"
ROOT = "D:/语料/四类预训练语料_最终整理"
A = lambda s: s.encode("ascii", "backslashreplace").decode()
voc = load_vocab(CK + "/vocab.json")
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(torch.load(CK + "/weights.pt", weights_only=True)["model"], strict=True)
m.eval()


@torch.no_grad()
def greedy(prompt_ids, n_new):
    """Greedy continuation. Fresh context per prompt (one passage at a time, as in training).
    Feed each generated token back as the next input (the first version re-fed the prompt's last
    token every step, which made every continuation garbage)."""
    ctx = m.new_ctx(1, [TorchLibrary(cfg.card_dim)])
    out = []
    t = torch.tensor([prompt_ids])
    lg = m(t, ctx, window=256)["logits"][0, -1]       # logits for the token right after the prompt
    for _ in range(n_new):
        nxt = int(lg.argmax())
        out.append(nxt)
        lg = m(torch.tensor([[nxt]]), ctx, window=256)["logits"][0, -1]
        if len(out) >= 2 and nxt in voc.end_ids and out[-2] in voc.end_ids:
            break                                  # two sentence ends in a row = it wants to stop
    return out


tr, wi = load_texts(ROOT, ["01_中文语料"], limit=20000)
rnd = random.Random(11)
# probe A: continue WITNESS docs (never trained on), skip very short ones
long_wi = [t for t in wi if len(t) > 300]
print("=== (A) continue an unseen article: prompt 120 chars -> model writes the next <=60 ===")
for t in rnd.sample(long_wi, 4):
    p = t[:120]
    cont = voc.decode(greedy(voc.encode(p), 60))
    print("\n[PROMPT]", A(p))
    print("[MODEL ]", A(cont))

print("\n=== (B) finish the equation (prompt is exactly the stage-4 format) ===")
for q in ["37+48=？", "512-287=？", "46×7=？", "9+8=？", "120-45=？"]:
    cont = voc.decode(greedy(voc.encode(q), 12))
    truth = {"37+48=？": "85", "512-287=？": "225", "46×7=？": "322", "9+8=？": "17", "120-45=？": "75"}[q]
    print(f"  {q:12s} -> {A(cont.split('。')[0]):12s} | correct answer: {truth}")
