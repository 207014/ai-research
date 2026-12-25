# -*- coding: utf-8 -*-
"""
speech_train.py —— SpeechHead 训练主脚本。
数据：BZNSYP（wavs/ + ProsodyLabeling/）。
流程：
  1) 预处理（离线，可断点续跑）：wav → 特征(mel/f0/energy) + 文本 → G2P 音素 → 存 .npz
  2) 对齐：迭代式单调对齐（ITER，MAS 的简化冷启动版，免 teacher）：
       初始 = 均匀分段；每 epoch 用当前 duration 预测重分段 → 训练 mel/f0/energy
  3) 训练：AdamW(foreach=False, DML 兼容) → 保存 speech_head.pt
  4) 验证：合成一段固定文本 → wav，人工可懂即过

用法（在 核心模块 目录下）：
  & "C:\AI\DeepSeek harness\09_临时\dm_venv\Scripts\python.exe" -m speech.speech_train --prepare
  & "C:\AI\DeepSeek harness\09_临时\dm_venv\Scripts\python.exe" -m speech.speech_train --train --epochs 30
"""
import argparse
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from speech.speech_g2p import TextToPhoneme
from speech.speech_features import SR, N_MELS, extract_features, load_wav_mono
from speech.speech_head import SpeechHead

# ---- 路径（可改）----
BASE = r"C:\AI\通用智能\核心模块"
BZNSYP = r"C:\AI\训练资料\音频\bznsyp"
PREP_CACHE = os.path.join(BASE, "speech", "_prep_cache")     # 预处理缓存 .npz
SAVE_DIR = r"C:\AI\通用智能\models\lang_model"
SAVE_PATH = os.path.join(SAVE_DIR, "speech_head.pt")

# ---- 音素词表（与 speech_g2p 输出一致）----
INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
            "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"]
FINALS = ["a", "o", "e", "i", "u", "v", "ai", "ei", "ui", "ao", "ou",
          "iu", "ie", "ve", "er", "an", "en", "in", "un", "vn",
          "ang", "eng", "ing", "ong", "ia", "ua", "uo", "ian", "uan",
          "iang", "uang", "iong", "iao", "uai", "van", "uen", "ve"]
TONES = ["1", "2", "3", "4", "5"]
PHONEME_LIST = ["[PAD]"] + INITIALS + FINALS + TONES + ["[UNK]"]
PHONEME2ID = {p: i for i, p in enumerate(PHONEME_LIST)}
PAD_ID = PHONEME2ID["[PAD]"]


def text_to_ids(g2p: TextToPhoneme, text: str, max_len: int = 200) -> np.ndarray:
    """文本 → 音素 id 数组（截断 + 补 pad）。"""
    ph = g2p.to_phonemes(text)[:max_len]
    ids = [PHONEME2ID.get(p, PHONEME2ID["[UNK]"]) for p in ph]
    ids = ids + [PAD_ID] * (max_len - len(ids))
    return np.array(ids, dtype=np.int64)


# =====================================================================
# 第 1 步：预处理（wav + 标注 → .npz 缓存）
# =====================================================================
def prepare(g2p: TextToPhoneme, max_samples: int = 0):
    """
    扫描 BZNSYP：
      wavs/*.wav                  ← 语音
      ProsodyLabeling/*.txt       ← 每行：wav 名 汉字文本
    产出：PREP_CACHE/*.npz {phoneme_ids, mel, f0, energy}
    """
    os.makedirs(PREP_CACHE, exist_ok=True)
    wavs = sorted(glob.glob(os.path.join(BZNSYP, "wavs", "*.wav")))
    print(f"发现 {len(wavs)} 个 wav")
    labels = {}
    for txt in glob.glob(os.path.join(BZNSYP, "ProsodyLabeling", "*.txt")):
        with open(txt, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    labels[os.path.basename(parts[0])] = "".join(parts[1:])
    print(f"发现 {len(labels)} 条标注")
    done = 0
    skip = 0
    for w in wavs:
        base = os.path.basename(w)
        label = labels.get(base)
        if not label:
            skip += 1
            continue
        # 缓存存在则跳过（断点续跑）
        cache_path = os.path.join(PREP_CACHE, base.replace(".wav", ".npz"))
        if os.path.exists(cache_path):
            done += 1
            continue
        try:
            audio = load_wav_mono(w)                 # 16k 单声道
            if len(audio) < SR // 2:                 # <0.5s 跳过
                skip += 1
                continue
            mel, f0, energy = extract_features(audio)
            ids = text_to_ids(g2p, label)
            np.savez_compressed(cache_path,
                                phoneme_ids=ids, mel=mel, f0=f0, energy=energy)
            done += 1
        except Exception as e:
            skip += 1
            if skip < 5:
                print(f"  跳过 {base}: {e}")
        if max_samples and done >= max_samples:
            break
    print(f"预处理完成：{done} 条，跳过 {skip} 条 → {PREP_CACHE}")


def load_cache() -> list:
    """读预处理缓存 → list[dict]。"""
    items = []
    for npz in sorted(glob.glob(os.path.join(PREP_CACHE, "*.npz"))):
        d = np.load(npz)
        items.append({
            "phoneme_ids": d["phoneme_ids"],
            "mel": d["mel"], "f0": d["f0"], "energy": d["energy"],
        })
    return items


# =====================================================================
# 第 2 步：单调对齐（ITER：均匀初始化 + duration 迭代重分段）
# =====================================================================
def uniform_align(ph_len: int, frame_len: int) -> np.ndarray:
    """均匀分段：返回每音素帧数 [ph_len]（总和=frame_len，每音素≥1）。"""
    if ph_len <= 0:
        return np.zeros(0, dtype=np.int64)
    if frame_len < ph_len:
        frame_len = ph_len                      # 保底：每音素至少 1 帧
    base = frame_len // ph_len
    rem = frame_len % ph_len
    d = np.full(ph_len, base, dtype=np.int64)
    d[:rem] += 1
    return d


def refine_align(duration_logits: np.ndarray, frame_len: int) -> np.ndarray:
    """用模型预测的 duration（log 帧数）重分段：软max 分配帧数。"""
    ph_len = len(duration_logits)
    if ph_len <= 0:
        return np.zeros(0, dtype=np.int64)
    if frame_len < ph_len:
        return uniform_align(ph_len, frame_len)
    exp = np.exp(duration_logits - duration_logits.max())
    w = exp / (exp.sum() + 1e-8)
    raw = w * frame_len
    d = np.maximum(np.floor(raw).astype(np.int64), 1)
    # 校正余数（使总和=frame_len）
    diff = frame_len - d.sum()
    if diff > 0:
        idx = np.argsort(-(raw - d))[:diff]
        d[idx] += 1
    elif diff < 0:
        idx = np.argsort(raw - d)[:-diff]
        d[idx] -= 1
        d = np.maximum(d, 1)
    return d


def expand_target(durations: np.ndarray, mel: np.ndarray,
                  f0: np.ndarray, energy: np.ndarray):
    """
    按音素时长展开特征 → 每音素一帧的监督目标。
    durations: [P] 帧数（总和≈mel 帧数）
    返回: (mel_p, f0_p, energy_p) 各 [P, ...]（每音素一帧=该音素段的平均）
    """
    P = len(durations)
    if P == 0:
        return np.zeros((0, mel.shape[1])), np.zeros(0), np.zeros(0)
    bounds = np.cumsum(durations)
    start = 0
    mel_p = np.zeros((P, mel.shape[1]))
    f0_p = np.zeros(P)
    e_p = np.zeros(P)
    for i in range(P):
        s, e = start, min(int(bounds[i]), len(mel))
        if e <= s:
            s = max(0, e - 1)
            e = s + 1
        mel_p[i] = mel[s:e].mean(axis=0)
        seg_f0 = f0[s:e]
        f0v = seg_f0[seg_f0 > 0]
        f0_p[i] = f0v.mean() if len(f0v) else 0.0
        e_p[i] = energy[s:e].mean() if (e > s) else energy[max(0, s - 1)]
        start = e
    return mel_p, f0_p, e_p


# =====================================================================
# 第 3 步：训练
# =====================================================================
def collate(batch: list, max_ph: int = 200, max_mel: int = 1000):
    """打包 batch → 张量。返回 (ph_ids, mel, f0, energy, ph_len, mel_len)。"""
    B = len(batch)
    ph = np.zeros((B, max_ph), dtype=np.int64)
    mel = np.zeros((B, max_mel, N_MELS), dtype=np.float32)
    f0 = np.zeros((B, max_mel), dtype=np.float32)
    en = np.zeros((B, max_mel), dtype=np.float32)
    ph_len = np.zeros(B, dtype=np.int64)
    mel_len = np.zeros(B, dtype=np.int64)
    for i, item in enumerate(batch):
        ids = item["phoneme_ids"]
        pl = int((ids != PAD_ID).sum())
        pl = min(pl, max_ph)
        ph[i, :pl] = ids[:pl]
        ph_len[i] = pl
        ml = min(len(item["mel"]), max_mel)
        mel[i, :ml] = item["mel"][:ml]
        f0[i, :ml] = item["f0"][:ml]
        en[i, :ml] = item["energy"][:ml]
        mel_len[i] = ml
    return (torch.tensor(ph), torch.tensor(mel), torch.tensor(f0),
            torch.tensor(en), torch.tensor(ph_len), torch.tensor(mel_len))


def train(args):
    """主训练循环。"""
    os.makedirs(SAVE_DIR, exist_ok=True)
    items = load_cache()
    if not items:
        print("缓存为空！先跑 --prepare（BZNSYP 数据是否放好？）")
        return
    if args.max_samples:
        items = items[:args.max_samples]     # 小规模验证（--max_samples 同时限制 train）
    print(f"训练样本: {len(items)}")
    random.seed(0)
    random.shuffle(items)
    n_val = max(1, int(len(items) * 0.05))
    val_items, train_items = items[:n_val], items[n_val:]

    device = torch.device("cpu")
    dml_ok = False
    try:
        import torch_directml
        device = torch_directml.device()
        dml_ok = True
        print(f"设备: DML ({torch_directml.device_name(0)})")
    except Exception:
        print("设备: CPU（未找到 torch_directml）")
    if args.device == "cpu":
        device = torch.device("cpu")
        dml_ok = False

    head = SpeechHead(phoneme_vocab_size=len(PHONEME_LIST))
    head.to(device)
    print(f"SpeechHead 参数: {head.param_count()}")

    # DML 训练默认禁用 foreach（同 lm_model 修复）：
    #   torch 2.x AdamW 默认 foreach=True → _foreach_lerp_ DML 不支持 → 回退 CPU 变慢
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, foreach=False)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        decay = 1.0 - min(step / (args.epochs * 100), 1.0)
        return args.lr * (0.1 + 0.9 * decay)

    best_val = float("inf")
    global_step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        random.shuffle(train_items)
        head.train()
        ep_losses = []
        for i in range(0, len(train_items), args.batch_size):
            batch = train_items[i:i + args.batch_size]
            ph, mel, f0, en, ph_len, mel_len = collate(batch)
            ph, mel, f0, en = ph.to(device), mel.to(device), f0.to(device), en.to(device)
            B = ph.shape[0]
            # 每样本独立对齐 + 展开 → 目标
            mel_t = torch.zeros_like(mel)
            f0_t = torch.zeros_like(f0)
            en_t = torch.zeros_like(en)
            dur_t = torch.zeros_like(ph, dtype=torch.float32)   # log 帧数监督
            for b in range(B):
                pl, ml = int(ph_len[b]), int(mel_len[b])
                if pl == 0 or ml == 0:
                    continue
                if epoch == 0:
                    d = uniform_align(pl, ml)
                else:
                    with torch.no_grad():
                        logits = head(ph[b:b+1, :pl], None)["duration"][0]
                        d = refine_align(logits.detach().cpu().numpy(), ml)
                mel_p, f0_p, e_p = expand_target(d, mel[b].cpu().numpy()[:ml],
                                                 f0[b].cpu().numpy()[:ml],
                                                 en[b].cpu().numpy()[:ml])
                mel_t[b, :pl] = torch.tensor(mel_p)
                f0_t[b, :pl] = torch.tensor(f0_p)
                en_t[b, :pl] = torch.tensor(e_p)
                dur_t[b, :pl] = torch.log(torch.tensor(d, dtype=torch.float32) + 1e-6)
            # 前向
            out = head(ph, None)
            pred_mel = out["mel"]          # [B, max_ph, 80]
            pred_f0 = out["pitch"]         # [B, max_ph]
            pred_en = out["energy"]
            pred_dur = out["duration"]
            # 损失（只算有效音素位）
            valid = (ph != PAD_ID).float()
            loss_mel = F.mse_loss(pred_mel * valid.unsqueeze(-1),
                                  mel_t * valid.unsqueeze(-1))
            loss_f0 = F.mse_loss(pred_f0 * valid, f0_t * valid)
            loss_en = F.mse_loss(pred_en * valid, en_t * valid)
            loss_dur = F.mse_loss(pred_dur * valid, dur_t * valid)
            loss = loss_mel + 0.5 * loss_f0 + 0.5 * loss_en + 1.0 * loss_dur
            optimizer.zero_grad()
            loss.backward()
            for g in optimizer.param_groups:
                g["lr"] = lr_at(global_step)
            optimizer.step()
            global_step += 1
            ep_losses.append(float(loss.item()))
            if global_step % args.log_every == 0:
                print(f"[step {global_step}] loss={loss.item():.4f} "
                      f"mel={loss_mel.item():.3f} f0={loss_f0.item():.3f} "
                      f"dur={loss_dur.item():.3f} "
                      f"({(time.time()-t0)/global_step*1000:.0f}ms/step)")
        # 验证
        head.eval()
        vloss = 0.0
        with torch.no_grad():
            for i in range(0, len(val_items), args.batch_size):
                batch = val_items[i:i + args.batch_size]
                ph, mel, f0, en, ph_len, mel_len = collate(batch)
                out = head(ph, None)
                vloss += float(out["mel"].mean())
        vloss /= max(1, len(val_items) // args.batch_size + 1)
        improved = vloss < best_val
        if improved:
            best_val = vloss
            torch.save({
                "state_dict": head.state_dict(),
                "phoneme_list": PHONEME_LIST,
                "cfg": {"n_mels": N_MELS, "hidden": 256, "n_layers": 4},
            }, SAVE_PATH)
            print(f"[epoch {epoch}] val={vloss:.3f} ★ 已存 {SAVE_PATH}")
        else:
            print(f"[epoch {epoch}] val={vloss:.3f}")
        if args.epochs > 3 and epoch >= 2 and vloss > best_val * 3:
            print("早停（val 恶化）")
            break
    print(f"训练完成 {global_step} 步，{time.time()-t0:.0f}s。最优模型 → {SAVE_PATH}")


def synthesize_probe(g2p: TextToPhoneme, text: str,
                     out_path: str = os.path.join(BASE, "speech", "_probe.wav")):
    """训练后验证：文本 → 波形（人工可懂即过）。"""
    from speech.speech_vocoder import MathVocoder
    device = torch.device("cpu")
    try:
        import torch_directml
        device = torch_directml.device()
    except Exception:
        pass
    ckpt = torch.load(SAVE_PATH, map_location="cpu")
    head = SpeechHead(phoneme_vocab_size=len(ckpt["phoneme_list"]))
    head.load_state_dict(ckpt["state_dict"])
    head.to(device)
    head.eval()
    ids = text_to_ids(g2p, text)
    ids_t = torch.tensor([ids], device=device)
    with torch.no_grad():
        out = head(ids_t, None)
    dur = torch.exp(out["duration"][0]).cpu().numpy()
    dur = np.maximum(dur, 1).astype(int)
    total = int(dur.sum())
    mel = np.repeat(out["mel"][0].cpu().numpy(), dur, axis=0)[:total]
    f0 = np.repeat(out["pitch"][0].cpu().numpy(), dur, axis=0)[:total]
    f0 = np.exp(f0)
    f0[f0 < 60] = 0.0
    v = MathVocoder()
    wave = v.synth(mel, f0)
    v.save_wav(wave, out_path)
    print(f"合成 {text} → {out_path} ({len(wave)/SR:.2f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="预处理 BZNSYP → 缓存")
    ap.add_argument("--train", action="store_true", help="训练")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--device", choices=["dml", "cpu"], default="dml")
    ap.add_argument("--max_samples", type=int, default=0, help="0=全部")
    ap.add_argument("--probe", type=str, default="", help="训练后合成验证文本")
    args = ap.parse_args()

    g2p = TextToPhoneme(r"C:\AI\DeepSeek harness\09_临时\chinese-xinhua\data\word.json")
    if args.prepare:
        prepare(g2p, max_samples=args.max_samples)
    if args.train:
        train(args)
    if args.probe:
        synthesize_probe(g2p, args.probe)


if __name__ == "__main__":
    main()
