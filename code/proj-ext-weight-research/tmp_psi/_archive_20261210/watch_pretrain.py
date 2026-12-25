"""盯续训：每存盘一次就测说话+见证损失，写进日志；通顺即报。

判据（不凭感觉）：
  1 见证 nats/字（eval_docs，考卷语料，与训练不交）持续降
  2 生成样本：5 个开头各接 20 字，人工可读的通顺度
  3 复读度：生成里最长重复片段占比（车轱辘话指标）
每 500 步存盘触发一次（检测 weights.pt mtime 变化），全程 2 线程 Idle 不抢训练。
"""
import sys, time, json, os
from pathlib import Path
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
os.chdir(LIFE)
torch.set_num_threads(2)
from life.model.config import VALIDATION
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model import vocab as V
from life.model.vocab import BPEVocab
from life.tools.growth_curve import load_split, eval_docs, ROOT

CK = Path(r"D:/研究/evidence/lang_base_20261208c/pretrained/weights.pt")
LOG = Path(r"D:/研究/evidence/lang_base_watch.jsonl")
PROMPTS = ["今天天气", "中国的首都是", "我们一起去", "他说的话", "这个问题"]

voc = BPEVocab.from_file("checkpoints/tokenizer/vocab.json")
split = load_split(ROOT, need_pretrain=200, need_live=200, need_witness=60)
wit = split["witness"]["dlg"]
allowed = list(voc.end_ids) + list(range(V.N_SPECIAL, voc.size))


def rep_ratio(s):
    """最长重复二元组占比：车轱辘话指标。"""
    if len(s) < 4:
        return 0.0
    from collections import Counter
    bg = Counter(s[i:i+2] for i in range(len(s)-1))
    top = bg.most_common(1)[0][1]
    return top / max(1, len(s)-1)


def snapshot():
    m = LifeModel(VALIDATION, voc.end_ids)
    m.load_state_dict(torch.load(str(CK), weights_only=True)["model"], strict=True)
    m.eval()
    v, c = eval_docs(m, voc, wit, True, max_docs=30)
    gens = {}
    for p in PROMPTS:
        ids = voc.encode(p)
        lib = TorchLibrary(256)
        ctx = m.new_ctx(1, [lib], identity=[[]])
        ctx.write = False
        with torch.no_grad():
            lg = m(torch.tensor([ids]), ctx, window=256)["logits"][0, -1]
            out = []
            for _ in range(20):
                sel = torch.full_like(lg, float("-inf"))
                sel[allowed] = lg[allowed]
                t = int(sel.argmax())
                if t in voc.end_ids:
                    break
                out.append(t)
                lg = m(torch.tensor([[t]]), ctx, window=256)["logits"][0, -1]
        gens[p] = voc.decode(out)
    rr = sum(rep_ratio(g) for g in gens.values()) / len(gens)
    rec = dict(ts=time.strftime("%H:%M"), nats_per_char=round(v, 4),
               rep_ratio=round(rr, 3), gens=gens)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{rec['ts']}] 见证 {v:.3f} nats/字  复读度 {rr:.2f}", flush=True)
    for p, g in gens.items():
        print(f"  {p} → {g!r}", flush=True)


last_mtime = 0
print("盯续训启动", flush=True)
while True:
    try:
        mt = CK.stat().st_mtime
        if mt != last_mtime:
            last_mtime = mt
            time.sleep(3)   # 等原子换入完成
            snapshot()
        # 训练进程没了且已存最终盘 ⇒ 收尾退出
        log = Path(r"D:/研究/evidence/lang_base_continue.log").read_text(encoding="utf-8", errors="ignore")
        if "续训完成" in log:
            print("续训完成，收尾", flush=True)
            break
    except Exception as e:
        print("watch err:", type(e).__name__, str(e)[:120], flush=True)
    time.sleep(60)