#!/usr/bin/env python3
"""V2 ECAPA similarity + frequency analysis using existing samples."""
import os, sys, glob, json, warnings
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy import fft

warnings.filterwarnings("ignore")

# Paths
SLICES_DIR = r"C:\AI\DeepSeek harness\09_临时\finetune\data\xier\sliced_audios"
V2_SAMPLES = r"C:\AI\DeepSeek harness\09_临时\finetune\weights\samples"
TA_SHIM = r"C:\AI\DeepSeek harness\09_临时\finetune\scripts\ta_shim"
OUTPUT = r"C:\AI\DeepSeek harness\09_临时\v4test\samples"
os.makedirs(OUTPUT, exist_ok=True)

# Original slices (A)
slice_paths = [
    os.path.join(SLICES_DIR, "xier_040.wav"),
    os.path.join(SLICES_DIR, "xier_104.wav"),
    os.path.join(SLICES_DIR, "xier_035.wav"),
]

# V2 finetuned samples (C_v2)
v2_files = sorted(glob.glob(os.path.join(V2_SAMPLES, "finetuned_*.wav")))[:4]

# Reference audio
ref_audio = r"C:\AI\DeepSeek harness\09_临时\finetune\weights\ref_audio_xier_long.wav"

# Setup torchaudio shim
sys.path.insert(0, TA_SHIM)
import torchaudio
print(f"[OK] torchaudio shim: {torchaudio.__file__}")
print(f"  version: {torchaudio.__version__}")

import torch
from speechbrain.inference.speaker import SpeakerRecognition

# Load ECAPA
print("Loading ECAPA model...")
ecapa_model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir=r"C:\AI\DeepSeek harness\09_临时\models\ecapa",
)
print("  [OK] ECAPA loaded")

# Helper functions
def load16k(path):
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        g = int(np.gcd(int(sr), 16000))
        data = resample_poly(data, 16000//g, int(sr)//g).astype(np.float32)
    return data

def get_emb(path):
    wav = load16k(path)
    if len(wav) < 16000:
        wav = np.pad(wav, (0, 16000 - len(wav)))
    wav_t = torch.from_numpy(wav[np.newaxis, :])
    with torch.no_grad():
        emb = ecapa_model.encode_batch(wav_t, normalize=True)
    return emb.reshape(-1).cpu().numpy()

def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def freq_analysis(path):
    """Return (band_0_4k_pct, band_4k_8k_pct, band_8k_12k_pct, band_12k_16k_pct, band_16kplus_pct, band_8kplus_pct, sr)"""
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    
    n = len(data)
    f = fft.rfftfreq(n, d=1/sr)
    spec = np.abs(fft.rfft(data))
    total_energy = np.sum(spec ** 2)
    if total_energy < 1e-12:
        total_energy = 1e-12
    
    def band_pct(lo, hi):
        mask = (f >= lo) & (f < hi)
        return float(np.sum(spec[mask] ** 2) / total_energy * 100)
    
    return {
        "0-4k": band_pct(0, 4000),
        "4k-8k": band_pct(4000, 8000),
        "8k-12k": band_pct(8000, 12000),
        "12k-16k": band_pct(12000, 16000),
        "16k+": band_pct(16000, sr//2),
        "8k+": band_pct(8000, sr//2),
        "sr": sr,
    }

# === ECAPA ANALYSIS ===
print("\n" + "=" * 60)
print("ECAPA-TDNN Speaker Similarity")
print("=" * 60)

# A: original slices
print("\n[A] Original Seele slices:")
embs_a = []
valid_slices = [p for p in slice_paths if os.path.exists(p)]
for p in valid_slices:
    emb = get_emb(p)
    embs_a.append(emb)
    print(f"  {os.path.basename(p)}: OK")

emb_a_mean = np.mean(embs_a, axis=0)
print(f"  A_mean computed from {len(embs_a)} slices")

# Ref audio
print("\n[Ref] Reference audio:")
emb_ref = get_emb(ref_audio)
ref_sim = cos_sim(emb_ref, emb_a_mean)
print(f"  cos(ref_audio, A_mean) = {ref_sim:.4f}")

# C_v2: finetuned samples
print("\n[C_v2] V2 Finetuned synthesis:")
v2_results = []
for vf in v2_files:
    emb = get_emb(vf)
    sim = cos_sim(emb_a_mean, emb)
    v2_results.append(sim)
    print(f"  {os.path.basename(vf)}: cos(A_mean, C_v2) = {sim:.4f}")

avg_v2 = np.mean(v2_results)
print(f"\n  V2 Average: {avg_v2:.4f}")
print(f"  V2 Best: {max(v2_results):.4f}")
print(f"  V2 Worst: {min(v2_results):.4f}")

# === FREQUENCY ANALYSIS ===
print("\n" + "=" * 60)
print("Frequency Band Analysis")
print("=" * 60)

rows = []
for label, src in [("Original Slice (A)", valid_slices[0]), 
                    ("Ref Audio", ref_audio)] + \
                   [(f"V2_finetuned_{i+1}", f) for i, f in enumerate(v2_files)]:
    fa = freq_analysis(src)
    rows.append((label, fa))

print(f"\n{'Sample':<30s} {'SR':>6s} {'0-4k':>7s} {'4-8k':>7s} {'8-12k':>7s} {'12-16k':>8s} {'16k+':>7s} {'8k+':>7s}")
print("-" * 79)
for label, fa in rows:
    sr_label = f"{fa['sr']/1000:.0f}k" if fa['sr'] >= 1000 else str(fa['sr'])
    print(f"{label:<30s} {sr_label:>6s} {fa['0-4k']:>6.1f}% {fa['4k-8k']:>6.1f}% {fa['8k-12k']:>6.1f}% {fa['12k-16k']:>7.1f}% {fa['16k+']:>6.1f}% {fa['8k+']:>6.1f}%")

# === SUMMARY ===
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"\nECAPA Similarity to Original Voice:")
print(f"  V2 Finetuned (current): {avg_v2:.4f} (best: {max(v2_results):.4f})")
print(f"  Target > 0.85: {'ACHIEVED' if avg_v2 > 0.85 else 'NOT ACHIEVED'}")

print(f"\nHigh-Frequency Content (>8kHz):")
v2_8kplus = np.mean([freq_analysis(f)["8k+"] for f in v2_files])
orig_8kplus = freq_analysis(valid_slices[0])["8k+"]
print(f"  Original slice: {orig_8kplus:.1f}%")
print(f"  V2 finetuned avg: {v2_8kplus:.1f}%")

# Save results
results = {
    "v2_ecapa_avg": round(float(avg_v2), 4),
    "v2_ecapa_best": round(float(max(v2_results)), 4),
    "v2_ecapa_worst": round(float(min(v2_results)), 4),
    "v2_8kplus_pct": round(float(v2_8kplus), 1),
    "orig_8kplus_pct": round(float(orig_8kplus), 1),
    "ref_audio_v4_sr": "48kHz known from weights/config",
    "v2_output_sr": "32kHz known from samples",
}
res_path = os.path.join(OUTPUT, "v2_baseline_results.json")
with open(res_path, "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\nResults saved to: {res_path}")
print("\nDone!")