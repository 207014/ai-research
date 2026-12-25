"""Stage-4 diagnosis, measured (not guessed): (1) why the corpus math stream cannot teach at S0;
(2) how much s4 (corpus math) forgot of language and facts. ASCII-only output."""
import sys, random, collections
sys.path.insert(0, "D:/研究/life")
import torch
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.train.data import load_texts, load_vocab, make_stream
from life.train import stages
from life.train.train import StreamSource

torch.set_num_threads(14)
ROOT = "D:/语料/四类预训练语料_最终整理"
CK = "D:/研究/life/checkpoints/"
voc = load_vocab(CK + "s3_d256.pt/vocab.json")
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
QF = ("question", "problem", "instruction", "input", "prompt")


def load(name):
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(torch.load(CK + name + "/weights.pt", weights_only=True)["model"], strict=True)
    m.eval()
    return m


def runs_of(ts):
    out = []
    for t in ts:
        if out and t == out[-1][-1] + 1:
            out[-1].append(t)
        else:
            out.append([t])
    return out


# ---- 1. the corpus math stream
tr, wi = stages.load_records(ROOT, ("04_数学语料",), limit=8000, balance=True)
raw = [" ".join(str(next((d[k] for k in QF if d.get(k)), "")).split()) for d in tr]
pairs = stages.extract_qa(tr)
ids, tg = stages.math_qa_stream(pairs, voc, n_tokens=16384)(random.Random(0))
n_eq = len(runs_of(tg))
print("records", len(tr), "-> qa_pairs", len(pairs), "kept", round(len(pairs) / len(tr), 3))
print("question_truncated_at_200_frac", round(sum(len(r) > 200 for r in raw) / len(raw), 3),
      "question_len_mean", round(sum(map(len, raw)) / len(raw), 1))
print("question_mostly_ascii_frac", round(sum(sum(c.isascii() for c in r) > 0.8 * len(r) for r in raw) / len(raw), 3))
print("answer_len_mean", round(sum(len(a) for _, a in pairs) / len(pairs), 1),
      "answers_with_nondigit_frac", round(sum(any(not c.isdigit() for c in a) for _, a in pairs) / len(pairs), 3))
print("stream_tokens", len(ids), "equations", n_eq, "tokens_per_equation", round(len(ids) / n_eq, 1),
      "answer_token_frac", round(len(tg) / len(ids), 4))
print("symbols_single_token", {s: len(voc.encode(s)) == 1 for s in "+-=x*?answer" if False} if False else
      {s: len(voc.encode(s)) == 1 for s in ["+", "-", "=", "×", "*", "？", "答", "：", "；", "。"]})

m4 = load("s4_d256.pt")
wi_make = stages.math_qa_stream(stages.extract_qa(wi), voc, n_tokens=16384)
src = StreamSource(wi_make, B=2, seed=807)
ctx = m4.new_ctx(2, [TorchLibrary(cfg.card_dim) for _ in range(2)])
hit = tot = 0
truth, pred_ans = collections.Counter(), collections.Counter()
with torch.no_grad():
    for _ in range(16):
        x, y, tgs = src.next(256)
        pred = m4(x, ctx, window=256)["logits"].argmax(-1)
        for b in range(2):
            for r in runs_of(tgs[b]):
                tot += len(r)
                hit += sum(int(pred[b, t] == y[b, t]) for t in r)
                truth.update(y[b, r].tolist())
                pred_ans[voc.decode(pred[b, r].tolist())] += 1
print("s4 witness answer token_acc", round(hit / tot, 3), "| always-most-common-digit baseline",
      round(truth.most_common(1)[0][1] / tot, 3), "| n", tot)
print("s4 top predicted answers", [(a.encode("ascii", "backslashreplace").decode(), c) for a, c in pred_ans.most_common(6)])

# ---- 2. forgetting: language witness loss + stage-3 fact recall
_, wi_txt = load_texts(ROOT, ["01_中文语料"], limit=20000)
_, ev3 = stages.stage3(ROOT, voc, categories=("01_中文语料",), limit=20000)
for name in ("s2_d256.pt", "s3_d256.pt", "s4_d256.pt"):
    m = load(name)
    src = StreamSource(make_stream(wi_txt, voc), B=2, seed=99)
    ctx = m.new_ctx(2, [TorchLibrary(cfg.card_dim) for _ in range(2)])
    ls = []
    with torch.no_grad():
        for _ in range(8):
            x, y, _ = src.next(256)
            ls.append(m(x, ctx, targets=y, window=256)["loss"].item())
    r3 = ev3(m, n_windows=24, B=2)
    print(name, "| zh_witness_loss", round(sum(ls) / len(ls), 4), "| stage3_answer_acc", round(r3["answer_acc"], 4), "n", r3["n_targets"])
