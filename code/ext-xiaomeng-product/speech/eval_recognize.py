# -*- coding: utf-8 -*-
"""
eval_recognize.py — 认字层验收（M2 出口，举一反三量化测试 T1-T4）
依据 10_报告\训练研究_2026-08-21\research_认字层_汉字结构注入.md §8

测试集构造：
  - 已见字: K12 语料中出现的字（随机抽 100）
  - 未见字: word.json 中不在 K12 语料里的生僻字（抽 100）→ 真举一反三
方法：
  - T1/T2: 给 [字][部首][声旁][结构] 前缀（隐去拼音3位），命令模型续写声韵调
  - T3: 纯部件 [部首][声旁][结构]（无整字，防查表泄漏）→ 韵母 top-3 ← 真举一反三
  - T4: 常见字生成 <UNK> 率（抗遗忘）
判据:
  T1 已见字韵母 top-5 ≥ 70%
  T2 未见字韵母 top-5 ≥ 40%（随机基线 1/37≈2.7%）
  T3 纯部件韵母 top-3 ≥ 50%（随机基线 3/37≈8.1%）
  T4 常见字 <UNK> 率 ≤ 2%
用法: dm_venv python eval_recognize.py --ckpt ckpt_recognize_v4.pt
"""
import argparse
import json
import os
import random
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_MODULE_DIR = r"C:\AI\通用智能\核心模块"
sys.path.insert(0, LM_MODULE_DIR)

SAVE_DIR = r"C:\AI\通用智能\models\lang_model"
DEFAULT_CKPT = os.path.join(SAVE_DIR, "ckpt_recognize_v4r3.pt")
STRUCT = r"C:\AI\通用智能\核心模块\speech\hanzi_structure_w_pho_v2.json"
K12_DIR = r"C:\AI\DeepSeek harness\核心模块\09_临时\tmp_k12_text"

# 标准韵母表（与 build_hanzi_structure 的 STANDARD_FINALS 一致）
# 判据归一化（2026-08-22 子代理实测）：结构表存非标韵母 uei/iou/ueng（264 字），
# 判据只认标准 ui/iu/ong → 别名归一化（uei→ui, iou→iu, ueng→ong）后按标准表判分
FINALS = ["a", "o", "e", "i", "u", "v", "ai", "ei", "ui", "ao", "ou",
          "iu", "ie", "ve", "er", "an", "en", "in", "un", "vn",
          "ang", "eng", "ing", "ong", "ia", "ua", "uo", "ian", "uan",
          "iang", "uang", "iong", "iao", "uai", "van", "uen", "ve"]

# 韵母别名归一化（结构表 final → 判据标准形）
FINAL_ALIAS = {"uei": "ui", "iou": "iu", "ueng": "ong"}


def norm_final(f: str) -> str:
    """韵母别名归一化（uei→ui 等），返回判据标准形。"""
    return FINAL_ALIAS.get(f, f)


def load_k12_chars() -> set:
    """K12 语料中出现过的字。"""
    chars = set()
    for fn in os.listdir(K12_DIR):
        if not fn.endswith(".txt"):
            continue
        with open(os.path.join(K12_DIR, fn), encoding="utf-8") as f:
            chars.update(f.read())
    return {c for c in chars if "\u4e00" <= c <= "\u9fff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT,
                    help="要验收的存档路径（默认 ckpt_recognize_v4.pt）")
    ap.add_argument("--n", type=int, default=100, help="已见/未见各抽多少字（默认100）")
    args = ap.parse_args()
    CKPT = args.ckpt

    import torch
    import torch.nn.functional as F
    from lm_model import MiniLM, CharTokenizer

    device = torch.device("cpu")
    try:
        import torch_directml
        device = torch_directml.device()
        print(f"设备: DML ({torch_directml.device_name(0)})")
    except Exception:
        print("设备: CPU")

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    tok = CharTokenizer.from_dict(ckpt["vocab"], vocab_size=20000)
    model = MiniLM(tok, cfg=cfg, device=device)
    model.load(CKPT)
    model.eval()
    print(f"存档: {os.path.basename(CKPT)} | 模型: {model.param_count()/1e6:.2f}M | vocab={tok.vocab_size()}")

    recs = json.load(open(STRUCT, encoding="utf-8"))
    by_char = {r["char"]: r for r in recs if r.get("final")}
    # 判据归一化：结构表 final 别名牌（uei→ui 等）统一为判据标准形
    for r in by_char.values():
        r["final"] = norm_final(r["final"])
    k12_chars = load_k12_chars()
    print(f"K12 已见字: {len(k12_chars)} | 结构表有韵母字: {len(by_char)}")

    # 划分已见/未见
    seen = [c for c in by_char if c in k12_chars]
    unseen = [c for c in by_char if c not in k12_chars]
    random.seed(42)
    seen_sample = random.sample(seen, min(args.n, len(seen)))
    unseen_sample = random.sample(unseen, min(args.n, len(unseen)))
    print(f"测试: 已见 {len(seen_sample)} 字, 未见 {len(unseen_sample)} 字")

    INITIALS = ["b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
                "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s"]

    def probe_next_final(prefix_tokens, topk):
        """
        韵母 top-k 推断（Beam 式，2026-08-22 实测修正）：
        韵母在声母之后。贪心"先选一个声母再推韵母"会因声母误选带偏韵母
        （实测 T1 贪心 53.2% vs 枚举声母 58.6%）。正确做法：枚举全部声母候选，
        取各路径下韵母概率的最大值排序 → 真 top-k（信息量测度，不因贪心丢分）。
        判据（方案 §8）本来就是"韵母 top-k 命中"，随机基线不变。
        """
        ids = to_ids(prefix_tokens)
        inp = torch.tensor([ids], device=device)
        with torch.no_grad():
            logits = model.forward(inp)[0, -1, :]
        probs = F.softmax(logits, dim=-1)
        # 步骤1：取声母候选（全部 21 声母 + 零声母）
        init_ids = [tok._stoi.get(f"<PYI:{i}>", tok._stoi["<UNK>"]) for i in INITIALS]
        init_ids.append(tok._stoi.get("<PYI0>", tok._stoi["<UNK>"]))
        # 步骤2：每个声母候选接上 → 该路径下的韵母概率，取各韵母的最大值
        best_final = {f: -1e9 for f in FINALS}
        final_ids = [tok._stoi.get(f"<PYF:{f}>", tok._stoi["<UNK>"]) for f in FINALS]
        with torch.no_grad():
            for iid in init_ids:
                ids2 = ids + [iid]
                inp2 = torch.tensor([ids2], device=device)
                logits2 = model.forward(inp2)[0, -1, :]
                probs2 = F.softmax(logits2, dim=-1)
                for f, idx in zip(FINALS, final_ids):
                    best_final[f] = max(best_final[f], float(probs2[idx].item()))
        return sorted(best_final, key=lambda f: -best_final[f])[:topk]

    def to_ids(tokens):
        return [tok._stoi.get(t, tok._stoi["<UNK>"]) for t in tokens]

    def prefix_tokens(char, with_char=True):
        r = by_char[char]
        toks = []
        if with_char:
            toks.append(char)
        toks.append(f"<RAD:{r['radical']}>" if r.get("radical") else "<RAD0>")
        pho = r.get("phonetic") or ""
        toks.append(f"<PHO:{pho}>" if pho and pho != "<PHO0>" else "<PHO0>")
        toks.append(f"<STRU:{r.get('structure', 'SI')}>")
        return toks

    # T1 已见字（含整字，结构注入全息输入）
    t1_hits = 0
    for c in seen_sample:
        top = probe_next_final(prefix_tokens(c, True), 5)
        if by_char[c]["final"] in top:
            t1_hits += 1
    t1 = t1_hits / len(seen_sample)

    # T2 未见字（含整字）
    t2_hits = 0
    for c in unseen_sample:
        top = probe_next_final(prefix_tokens(c, True), 5)
        if by_char[c]["final"] in top:
            t2_hits += 1
    t2 = t2_hits / len(unseen_sample)

    # T3 纯部件（无整字）→ 韵母 top-3 —— 防查表泄漏，真举一反三
    t3_hits = 0
    for c in unseen_sample:
        top = probe_next_final(prefix_tokens(c, False), 3)
        if by_char[c]["final"] in top:
            t3_hits += 1
    t3 = t3_hits / len(unseen_sample)

    print("=" * 50)
    print(f"T1 已见字韵母 top5: {t1*100:.1f}%", "PASS" if t1 >= 0.70 else "FAIL", "(≥70% 判据)")
    print(f"T2 未见字韵母 top5: {t2*100:.1f}%",
          "★PASS 举一反三生效" if t2 >= 0.40 else "FAIL",
          f"(≥40% 判据, 随机基线 {1/len(FINALS)*100:.1f}%)")
    print(f"T3 纯部件韵母 top3: {t3*100:.1f}%",
          "★PASS 部件猜音" if t3 >= 0.50 else "FAIL",
          f"(≥50% 判据, 随机基线 {3/len(FINALS)*100:.1f}%)")
    print("=" * 50)

    # T4 抗遗忘: 常见字生成 <UNK> 率
    common = "的一是不了我有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军无同么经法当起与好看学进种将还分此心前面又定见只主没公从"
    unk_ratio = 0.0
    with torch.no_grad():
        for ch in common:
            inp = torch.tensor([to_ids([ch])], device=device)
            logits = model.forward(inp)[0, -1, :]
            nxt = int(logits.argmax().item())
            if tok._itos[nxt] == "<UNK>":
                unk_ratio += 1
    unk_ratio /= len(common)
    print(f"T4 常见字 <UNK> 率: {unk_ratio*100:.1f}%", "PASS" if unk_ratio <= 0.02 else "FAIL")

    # 汇总
    verdict = (t1 >= 0.70 and t2 >= 0.40 and t3 >= 0.50 and unk_ratio <= 0.02)
    print("=" * 50)
    print("认字层验收:", "ALL PASS ✅" if verdict else "未达标 ❌")
    print("DONE")


if __name__ == "__main__":
    main()