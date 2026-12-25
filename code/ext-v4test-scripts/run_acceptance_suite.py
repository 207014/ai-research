#!/usr/bin/env python3
"""GPT-SoVITS green-gate acceptance test suite."""
import os, sys, json, glob, warnings
import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")

FINETUNE_ROOT = r"C:\AI\DeepSeek harness\09_临时\finetune"

failures = []
passed = []

def check(name, cond, detail=""):
    if cond:
        passed.append(name)
        print(f"  PASS  {name}")
    else:
        failures.append((name, detail))
        print(f"  FAIL  {name}  {detail}")

print("=== GPT-SoVITS Green-Gate Acceptance Test Suite ===\n")

# ── 1. Data Directories ──
print("== 1. Data Files ==")
data_dir = os.path.join(FINETUNE_ROOT, "data", "xier")
sliced_dir = os.path.join(data_dir, "sliced_audios")

check("data/xier exists", os.path.isdir(data_dir))
check("sliced_audios exists", os.path.isdir(sliced_dir))

wavs = sorted([f for f in os.listdir(sliced_dir) if f.endswith(".wav")])
check("113 sliced wavs", len(wavs) == 113, f"got {len(wavs)}")

bad = []
durs = []
for f in wavs:
    fp = os.path.join(sliced_dir, f)
    try:
        d, sr = sf.read(fp, dtype="float32", always_2d=False)
        if d.ndim != 1:
            bad.append((f, "not mono"))
        if len(d) == 0:
            bad.append((f, "empty"))
        durs.append(len(d) / sr)
    except Exception as e:
        bad.append((f, str(e)[:50]))
check("all mono non-empty", len(bad) == 0, str(bad[:3]))
check("dur 2-10s each", all(2.0 <= d <= 10.5 for d in durs),
      f"outliers: {[(wavs[i], round(durs[i],2)) for i in range(len(durs)) if not (2.0<=durs[i]<=10.5)][:5]}")
check("total dur 348-358s", 348 <= sum(durs) <= 358, f"{sum(durs):.1f}s")
check("avg dur 2.5-4s", 2.5 <= np.mean(durs) <= 4.0, f"{np.mean(durs):.2f}s")

# ── 2. Text Mapping ──
print("== 2. Text Mapping ==")
txt1 = os.path.join(data_dir, "1-name2text.txt")
check("1-name2text exists", os.path.exists(txt1))
lines1 = [l for l in open(txt1, encoding="utf-8").read().splitlines() if l]
check("113 lines", len(lines1) == 113, f"got {len(lines1)}")

slice_names = {f.replace(".wav", "") for f in wavs}
text_names = {l.split("|")[0] for l in lines1}
check("slice names == text names", slice_names == text_names,
      f"only-in-slices: {slice_names - text_names}, only-in-text: {text_names - slice_names}")

# ── 3. Phonemization ──
print("== 3. Phonemization ==")
txt2 = os.path.join(data_dir, "2-name2text.txt")
check("2-name2text exists", os.path.exists(txt2))
lines2 = [l for l in open(txt2, encoding="utf-8").read().splitlines() if l]
check("113 lines", len(lines2) == 113, f"got {len(lines2)}")

w2ph_err = []
for l in lines2:
    p = l.split("|")
    if len(p) != 4:
        w2ph_err.append((p[0], "split!=4"))
        continue
    n_ph = len(p[1].split(" "))
    n_w2ph = sum(map(int, p[2].split(" ")))
    if n_ph != n_w2ph:
        w2ph_err.append((p[0], n_ph, n_w2ph))
check("word2ph sum == phone count", len(w2ph_err) == 0, str(w2ph_err[:3]))

# ── 4. Feature Files ──
print("== 4. Feature Files ==")
for sub in ["3-bert", "4-cnhubert", "5-wav32k"]:
    sub_path = os.path.join(data_dir, sub)
    if os.path.isdir(sub_path):
        n = len([f for f in os.listdir(sub_path) if f.endswith((".pt", ".wav"))])
        check(f"{sub} = 113", n == 113, f"got {n}")
    else:
        check(f"{sub} = 113", False, "dir not found")

sem_file = os.path.join(data_dir, "6-name2semantic.tsv")
if os.path.exists(sem_file):
    sem_lines = [l for l in open(sem_file, encoding="utf-8").read().splitlines() if l]
    check("6-name2semantic 113 lines", len(sem_lines) == 113, f"got {len(sem_lines)}")
    sem_bad = []
    for l in sem_lines:
        parts = l.split("\t")
        if len(parts) != 2:
            sem_bad.append((parts[0], "no tab"))
            continue
        try:
            [int(x) for x in parts[1].split(" ")]
        except:
            sem_bad.append((parts[0], str(sys.exc_info()[1])[:40]))
    check("all int semantic tokens", len(sem_bad) == 0, str(sem_bad[:3]))
else:
    check("6-name2semantic exists", False)

# ── 5. Feature Shapes ──
print("== 5. Feature Shapes ==")
cnh_dir = os.path.join(data_dir, "4-cnhubert")
import torch
if os.path.isdir(cnh_dir):
    shape_bad = []
    for f in sorted(glob.glob(os.path.join(cnh_dir, "*.pt")))[:113]:
        t = torch.load(f, map_location="cpu", weights_only=True)
        if t.shape[1] != 768 or t.dim() != 3:
            shape_bad.append((os.path.basename(f), tuple(t.shape)))
    check("cnhubert [1, 768, T]", len(shape_bad) == 0, str(shape_bad[:3]))

bert_dir = os.path.join(data_dir, "3-bert")
if os.path.isdir(bert_dir):
    bert_bad = []
    for f in sorted(glob.glob(os.path.join(bert_dir, "*.pt")))[:113]:
        t = torch.load(f, map_location="cpu", weights_only=True)
        if t.shape[0] != 1024 or t.dim() != 2:
            bert_bad.append((os.path.basename(f), tuple(t.shape)))
    check("bert [1024, n]", len(bert_bad) == 0, str(bert_bad[:3]))

    ph_count = {}
    for l in lines2:
        p = l.split("|")
        ph_count[p[0]] = len(p[1].split(" "))
    mismatch = []
    for f in sorted(glob.glob(os.path.join(bert_dir, "*.pt"))):
        name = os.path.basename(f)[:-3]
        t = torch.load(f, map_location="cpu", weights_only=True)
        if name in ph_count and t.shape[1] != ph_count[name]:
            mismatch.append((name, t.shape[1], ph_count[name]))
    check("bert cols == phone count", len(mismatch) == 0, str(mismatch[:3]))

wav32k_dir = os.path.join(data_dir, "5-wav32k")
if os.path.isdir(wav32k_dir):
    sr_bad = []
    for f in sorted(glob.glob(os.path.join(wav32k_dir, "*.wav")))[:113]:
        d, sr = sf.read(f)
        if sr != 32000 or d.ndim != 1:
            sr_bad.append((os.path.basename(f), sr, d.ndim))
    check("5-wav32k all 32k mono", len(sr_bad) == 0, str(sr_bad[:3]))

# ── 6. Dependencies ──
print("== 6. Dependencies ==")
for m in ["speechbrain", "librosa", "soundfile", "scipy", "numpy", "torch", "transformers"]:
    try:
        __import__(m)
        check(f"dep {m}", True)
    except Exception as e:
        check(f"dep {m}", False, str(e)[:60])

# ── 7. ECAPA Baseline ──
print("== 7. ECAPA Baseline (quick) ==")
sys.path.insert(0, os.path.join(FINETUNE_ROOT, "scripts", "ta_shim"))
from speechbrain.inference.speaker import SpeakerRecognition
from scipy.signal import resample_poly

ecapa_dir = os.path.join(FINETUNE_ROOT, "models", "ecapa")
os.makedirs(ecapa_dir, exist_ok=True)
model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir=ecapa_dir,
)

ref_audio = os.path.join(FINETUNE_ROOT, "weights", "ref_audio_xier_long.wav")
slices = [os.path.join(sliced_dir, f) for f in wavs[:3]]

def load16k(p):
    data, sr = sf.read(p, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        g = int(np.gcd(int(sr), 16000))
        data = resample_poly(data, 16000//g, int(sr)//g).astype(np.float32)
    return data

def get_emb(p):
    wav = load16k(p)
    if len(wav) < 16000:
        wav = np.pad(wav, (0, 16000 - len(wav)))
    wav_t = torch.from_numpy(wav[np.newaxis, :])
    with torch.no_grad():
        emb = model.encode_batch(wav_t, normalize=True)
    return emb.reshape(-1).cpu().numpy()

def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

embs_a = [get_emb(p) for p in slices]
emb_a_mean = np.mean(embs_a, axis=0)

emb_ref = get_emb(ref_audio)
ref_sim = cos_sim(emb_ref, emb_a_mean)
check("ref audio ECAPA > 0.75", ref_sim > 0.75, f"{ref_sim:.4f}")

# ── 8. V2 Synthesis Samples ──
print("== 8. V2 synthesis ECAPA ==")
v2_samp_dir = os.path.join(FINETUNE_ROOT, "weights", "samples")
v2_files = sorted(glob.glob(os.path.join(v2_samp_dir, "finetuned_*.wav")))[:4]
check(">=4 V2 samples", len(v2_files) >= 4, f"got {len(v2_files)}")

v2_sims = [cos_sim(emb_a_mean, get_emb(f)) for f in v2_files]
check("V2 best ECAPA > 0.65", max(v2_sims) > 0.65, f"best={max(v2_sims):.4f}")

# ── 9. V4 Weights ──
print("== 9. V4 Pretrained Weights ==")
v4_pretrained = os.path.join(FINETUNE_ROOT, "..", "v4test", "pretrained")
for name, min_mb in [("s2Gv4.pth", 700), ("vocoder.pth", 50), ("s1v3.ckpt", 140)]:
    path = os.path.join(v4_pretrained, name)
    exists = os.path.exists(path)
    size_mb = os.path.getsize(path) / 1024 / 1024 if exists else 0
    check(f"V4 {name} >= {min_mb}MB", exists and size_mb >= min_mb,
          f"exists={exists}, size={size_mb:.1f}MB")

# All done
print(f"\n== RESULT: passed={len(passed)}, failed={len(failures)} ==")
if failures:
    print("FAILURES:")
    for n, d in failures:
        print(f"  - {n}: {d}")
    sys.exit(1)
print("ALL TESTS PASSED - Green Gate Clear")