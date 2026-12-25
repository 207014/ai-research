#!/usr/bin/env python3
"""
V4 Zero-shot Inference Test - FIXED version.
Writes 4 test WAVs using the V4 pretrained models.
"""
import os, sys, json, time, warnings, glob
warnings.filterwarnings("ignore")

# ──── PATHS (ASCII-safe alias) ────
V4ROOT = r"C:\AI\DeepSeek harness\09_临时\v4test"
PRETRAINED = os.path.join(V4ROOT, "pretrained")
SRC = os.path.join(V4ROOT, "src")
OUTPUT = os.path.join(V4ROOT, "samples", "v4_zeroshot")
TA_SHIM = r"C:\AI\DeepSeek harness\09_临时\finetune\scripts\ta_shim"
REF_AUDIO = r"C:\AI\DeepSeek harness\09_临时\finetune\weights\ref_audio_xier_long.wav"
V2_SAMPLES = r"C:\AI\DeepSeek harness\09_临时\finetune\weights\samples"

os.makedirs(OUTPUT, exist_ok=True)

# Verify all files exist
required = [
    os.path.join(PRETRAINED, "s2Gv4.pth"),
    os.path.join(PRETRAINED, "vocoder.pth"),
    os.path.join(PRETRAINED, "s1v3.ckpt"),
    REF_AUDIO,
]
for p in required:
    assert os.path.exists(p), f"MISSING: {p}"

# ──── Setup Python path ────
sys.path.insert(0, TA_SHIM)  # torchaudio shim first
sys.path.insert(0, os.path.join(SRC, "GPT_SoVITS"))
sys.path.insert(0, SRC)

import numpy as np
import soundfile as sf
import torch
import torchaudio  # shim will handle this
import librosa

device = torch.device("cpu")
print(f"Device: {device}")
print(f"Torch: {torch.__version__}")

# ════════════════════════════════════════
# 1. LOAD V4 MODELS
# ════════════════════════════════════════

# 1a. SoVITS V4
print("\n[1/4] Loading SoVITS V4...")
from GPT_SoVITS.process_ckpt import load_sovits_new
from GPT_SoVITS.module.models import SynthesizerTrnV3

dict_s2 = load_sovits_new(os.path.join(PRETRAINED, "s2Gv4.pth"))
weight_s2 = dict_s2["weight"]
config_s2 = dict_s2["config"]

# Convert config dict to attribute-accessible recursively
class DictToAttr:
    def __init__(self, d):
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, DictToAttr(v))
            else:
                setattr(self, k, v)

hps = DictToAttr(config_s2)
hps.model.semantic_frame_rate = "25hz"
hps.model.version = "v4"

vq_model = SynthesizerTrnV3(
    hps.data.filter_length // 2 + 1,
    hps.train.segment_size // hps.data.hop_length,
    n_speakers=hps.data.n_speakers,
    **vars(hps.model),
)
vq_model = vq_model.to(device)
vq_model.eval()
print(f"  [OK] VQ model: {sum(p.numel() for p in vq_model.parameters())/1e6:.1f}M params")

result = vq_model.load_state_dict(weight_s2, strict=False)
print(f"  [OK] Weights loaded. Missing: {len(result.missing_keys)}, Unexpected: {len(result.unexpected_keys)}")

# 1b. GPT V4 (s1v3)
print("\n[2/4] Loading GPT V4...")
from GPT_SoVITS.AR.models.t2s_lightning_module import Text2SemanticLightningModule

dict_s1 = torch.load(os.path.join(PRETRAINED, "s1v3.ckpt"), map_location="cpu", weights_only=False)
weight_s1 = dict_s1["weight"]
config_s1 = dict_s1["config"]
if isinstance(config_s1, str):
    config_s1 = json.loads(config_s1)

t2s_model = Text2SemanticLightningModule(config_s1, "****", is_train=False)
t2s_model.load_state_dict(weight_s1)
t2s_model = t2s_model.to(device)
t2s_model.eval()
print(f"  [OK] GPT model: {sum(p.numel() for p in t2s_model.parameters())/1e6:.1f}M params")

# 1c. HiFi-GAN V4 vocoder
print("\n[3/4] Loading HiFi-GAN V4 vocoder...")
from GPT_SoVITS.module.models import Generator

hifigan = Generator(
    initial_channel=100,
    resblock="1",
    resblock_kernel_sizes=[3, 7, 11],
    resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    upsample_rates=[10, 6, 2, 2, 2],
    upsample_initial_channel=512,
    upsample_kernel_sizes=[20, 12, 4, 4, 4],
    gin_channels=0,
    is_bias=True,
)
hifigan.remove_weight_norm()

dict_voc = torch.load(os.path.join(PRETRAINED, "vocoder.pth"), map_location="cpu", weights_only=False)
result_voc = hifigan.load_state_dict(dict_voc, strict=False)
hifigan = hifigan.to(device)
hifigan.eval()
print(f"  [OK] Vocoder: {sum(p.numel() for p in hifigan.parameters())/1e6:.1f}M params, Missing: {len(result_voc.missing_keys)}")

# 1d. SSL (CNHuBERT) + BERT
print("\n[4/4] Loading SSL + BERT...")
from GPT_SoVITS.feature_extractor import cnhubert
# Need to set the base path
cnhubert.cnhubert_base_path = os.path.join(SRC, "GPT_SoVITS", "pretrained_models", "chinese-hubert-base")
ssl_model = cnhubert.get_model()
ssl_model = ssl_model.to(device)
ssl_model.eval()
print(f"  [OK] CNHuBERT SSL loaded")

from transformers import AutoModelForMaskedLM, AutoTokenizer
bert_path = os.path.join(SRC, "GPT_SoVITS", "pretrained_models", "chinese-roberta-wwm-ext-large")
bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
bert_model = AutoModelForMaskedLM.from_pretrained(bert_path)
bert_model = bert_model.to(device)
bert_model.eval()
print(f"  [OK] BERT loaded")

# ════════════════════════════════════════
# 2. INFERENCE SETUP
# ════════════════════════════════════════

# Mel function for V4
from GPT_SoVITS.module.mel_processing import mel_spectrogram_torch

mel_fn_v4 = lambda x: mel_spectrogram_torch(
    x, n_fft=1280, win_size=1280, hop_size=320,
    num_mels=100, sampling_rate=32000, fmin=0, fmax=None, center=False,
)

spec_min, spec_max = -12, 2
norm_spec = lambda x: (x - spec_min) / (spec_max - spec_min) * 2 - 1
denorm_spec = lambda x: (x + 1) / 2 * (spec_max - spec_min) + spec_min

from GPT_SoVITS.text import cleaned_text_to_sequence
from GPT_SoVITS.text.cleaner import clean_text

def get_bert_feature(text, word2ph):
    with torch.no_grad():
        inputs = bert_tokenizer(text, return_tensors="pt")
        for k in inputs:
            inputs[k] = inputs[k].to(device)
        res = bert_model(**inputs, output_hidden_states=True)
        res = torch.cat(res.hidden_states[-3:-2], -1)[0].cpu()[1:-1]
    assert len(word2ph) == len(text)
    phone_feat = []
    for i in range(len(word2ph)):
        phone_feat.append(res[i].repeat(word2ph[i], 1))
    return torch.cat(phone_feat, dim=0).T

REF_TEXT = "太阳从东方升起，照耀着这片大地。"

# Get reference text features
phones1, word2ph1, norm_text1 = clean_text(REF_TEXT, "all_zh")
phones1 = cleaned_text_to_sequence(phones1)
bert1 = get_bert_feature(norm_text1, word2ph1)
print(f"\nReference audio: {os.path.basename(REF_AUDIO)}")
print(f"Reference text: {REF_TEXT}")
print(f"Ref phones: {len(phones1)}, BERT: {bert1.shape}")

# Extract prompt from reference audio
print("Extracting prompt from reference audio...")
with torch.no_grad():
    wav16k, _ = librosa.load(REF_AUDIO, sr=16000, mono=True)
    wav16k = torch.from_numpy(wav16k.astype(np.float32)).to(device).unsqueeze(0)
    zero_wav = torch.zeros(int(16000 * 0.3), dtype=torch.float32).to(device)
    wav16k = torch.cat([wav16k.squeeze(0), zero_wav], dim=0).unsqueeze(0)
    
    ssl_out = ssl_model.model(wav16k)["last_hidden_state"].transpose(1, 2)
    codes = vq_model.extract_latent(ssl_out)
    prompt_semantic = codes[0, 0]
    prompt = prompt_semantic.unsqueeze(0).to(device)
    print(f"  Prompt shape: {prompt.shape}")

# Get reference spectrogram
wav32k, _ = librosa.load(REF_AUDIO, sr=32000, mono=True)
wav32k = torch.from_numpy(wav32k.astype(np.float32)).to(device).unsqueeze(0)
mel_ref = norm_spec(mel_fn_v4(wav32k))
print(f"  Ref mel: {mel_ref.shape}")

# ════════════════════════════════════════
# 3. SYNTHESIZE 4 TEST SENTENCES
# ════════════════════════════════════════

TEST_SENTENCES = [
    "你好，我是小梦。",
    "太阳每天都会按时升起呢。",
    "今晚的月色真美。",
    "我一定会保护好大家的。",
]

hz = 50
max_sec = 30

print("\n" + "=" * 60)
print("V4 Zero-shot Synthesis")
print("=" * 60)

results = []

for i, text in enumerate(TEST_SENTENCES):
    print(f"\n--- [{i+1}/4] {text} ---")
    t_start = time.time()
    
    with torch.no_grad():
        # Get target text features
        phones2, word2ph2, norm_text2 = clean_text(text, "all_zh")
        phones2 = cleaned_text_to_sequence(phones2)
        bert2 = get_bert_feature(norm_text2, word2ph2)
        
        # Concatenate ref + target
        bert = torch.cat([bert1, bert2], dim=1).to(device).unsqueeze(0)
        all_phoneme_ids = torch.LongTensor(phones1 + phones2).to(device).unsqueeze(0)
        all_phoneme_len = torch.tensor([all_phoneme_ids.shape[-1]], device=device)
        
        # GPT inference
        pred_semantic, idx = t2s_model.model.infer_panel(
            all_phoneme_ids,
            all_phoneme_len,
            prompt,
            bert,
            top_k=15,
            top_p=0.6,
            temperature=0.6,
            early_stop_num=hz * max_sec,
        )
        pred_semantic = pred_semantic[:, -idx:].unsqueeze(0)
        print(f"  GPT done: pred {pred_semantic.shape}")
        
        # V4 decode_encp for reference
        phoneme_ids_t1 = torch.LongTensor(phones1).to(device).unsqueeze(0)
        fea_ref, _ = vq_model.decode_encp(prompt.unsqueeze(0), phoneme_ids_t1, mel_ref[:, :, :min(mel_ref.shape[2], 500)])
        
        # V4 decode_encp for target
        phoneme_ids_t2 = torch.LongTensor(phones2).to(device).unsqueeze(0)
        fea_todo, _ = vq_model.decode_encp(pred_semantic, phoneme_ids_t2, 
                                           mel_ref[:, :, :min(mel_ref.shape[2], 500)])
        
        # CFM diffusion (V4)
        Tref = 500
        Tchunk = 1000
        chunk_len = Tchunk - Tref
        
        fea_todo_chunks = []
        idx_ch = 0
        while idx_ch < fea_todo.shape[2]:
            chunk = fea_todo[:, :, idx_ch:idx_ch + chunk_len]
            if chunk.shape[-1] == 0:
                break
            fea = torch.cat([fea_ref[:, :, -Tref:], chunk], dim=2).transpose(2, 1)
            cfm_out = vq_model.cfm.inference(
                fea,
                torch.LongTensor([fea.shape[1]]).to(device),
                mel_ref[:, :, -Tref:],
                sample_steps=8,
                inference_cfg_rate=0.0,
            )
            cfm_out = cfm_out[:, :, mel_ref.shape[2]:]
            fea_todo_chunks.append(cfm_out.cpu())
            mel_ref = cfm_out[:, :, -Tref:].cpu()
            fea_ref = fea_todo[:, :, -Tref:].cpu()
            idx_ch += chunk_len
        
        # Combine chunks
        cfm_result = torch.cat(fea_todo_chunks, dim=2)
        cfm_result = denorm_spec(cfm_result)
        
        # Vocoder
        wav_out = hifigan(cfm_result.to(device))
        audio = wav_out[0, 0].cpu().numpy()
    
    elapsed = time.time() - t_start
    
    # Normalize
    max_amp = np.abs(audio).max()
    if max_amp > 0.95:
        audio = audio / max_amp * 0.95
    
    out_path = os.path.join(OUTPUT, f"v4_zeroshot_{i+1}.wav")
    sf.write(out_path, audio, 48000)
    
    duration = len(audio) / 48000
    print(f"  Output: {out_path}")
    print(f"  Duration: {duration:.2f}s, Inference: {elapsed:.1f}s, RTF: {elapsed/duration:.1f}x")
    
    results.append({
        "index": i+1,
        "text": text,
        "path": out_path,
        "sr": 48000,
        "duration_s": duration,
        "inference_s": elapsed,
        "rtf": elapsed/duration,
    })

# ════════════════════════════════════════
# 4. ECAPA SIMILARITY + FREQUENCY ANALYSIS
# ════════════════════════════════════════

print("\n" + "=" * 60)
print("ECAPA Speaker Similarity Analysis")
print("=" * 60)

# Load ECAPA model
from speechbrain.inference.speaker import SpeakerRecognition
from scipy.signal import resample_poly

ecapa_dir = r"C:\AI\DeepSeek harness\09_临时\models\ecapa"
os.makedirs(ecapa_dir, exist_ok=True)

ecapa_model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir=ecapa_dir,
)
print("ECAPA model loaded")

def load_16k(path):
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        g = int(np.gcd(int(sr), 16000))
        data = resample_poly(data, 16000//g, int(sr)//g).astype(np.float32)
    return data

def get_emb(path):
    wav = load_16k(path)
    if len(wav) < 16000:
        wav = np.pad(wav, (0, 16000-len(wav)))
    wav_t = torch.from_numpy(wav[np.newaxis, :])
    with torch.no_grad():
        emb = ecapa_model.encode_batch(wav_t, normalize=True)
    return emb.reshape(-1).cpu().numpy()

def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

# Original Seele slices
slice_paths = [
    os.path.join(V4ROOT, "..", "finetune", "data", "xier", "sliced_audios", "xier_040.wav"),
    os.path.join(V4ROOT, "..", "finetune", "data", "xier", "sliced_audios", "xier_104.wav"),
    os.path.join(V4ROOT, "..", "finetune", "data", "xier", "sliced_audios", "xier_035.wav"),
]

# Filter to existing slices
slices_avail = [p for p in slice_paths if os.path.exists(p)]
print(f"\nOriginal Seele slices (A): {len(slices_avail)} found")

embs_a = []
for sp in slices_avail:
    emb = get_emb(sp)
    embs_a.append(emb)
    print(f"  {os.path.basename(sp)}: OK")

emb_a_mean = np.mean(embs_a, axis=0)
print(f"  A_mean computed from {len(embs_a)} slices")

# Get V4 synthesis embeddings
print("\nV4 zero-shot (C_v4) embeddings:")
v4_embeddings = []
for r in results:
    emb = get_emb(r["path"])
    v4_embeddings.append(emb)
    sim = cos_sim(emb_a_mean, emb)
    r["ecapa"] = sim
    print(f"  [{r['index']}] cos(A_mean, C_v4) = {sim:.4f}")

# Get V2 finetuned embeddings
print("\nV2 finetuned (C_v2) embeddings:")
v2_paths = sorted(glob.glob(os.path.join(V2_SAMPLES, "finetuned_*.wav")))[:4]
v2_embeddings = []
for vp in v2_paths:
    emb = get_emb(vp)
    v2_embeddings.append(emb)
    sim = cos_sim(emb_a_mean, emb)
    print(f"  {os.path.basename(vp)}: cos(A_mean, V2) = {sim:.4f}")

# ════════════════════════════════════════
# 5. FREQUENCY ANALYSIS
# ════════════════════════════════════════

print("\n" + "=" * 60)
print("Frequency Analysis")
print("=" * 60)

from scipy import fft as scipy_fft

def freq_analysis(path, label):
    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    
    n = len(data)
    freqs = scipy_fft.rfftfreq(n, d=1/sr)
    spectrum = np.abs(scipy_fft.rfft(data))
    total_energy = np.sum(spectrum ** 2) + 1e-12
    
    bands = {
        "0-4k": (freqs >= 0) & (freqs < 4000),
        "4k-8k": (freqs >= 4000) & (freqs < 8000),
        "8k-12k": (freqs >= 8000) & (freqs < 12000),
        "12k-16k": (freqs >= 12000) & (freqs < 16000),
        "16k+": freqs >= 16000,
    }
    
    result = {"label": label, "sr": sr}
    for name, mask in bands.items():
        result[f"band_{name}"] = np.sum(spectrum[mask] ** 2) / total_energy * 100
    
    # High-frequency total (8kHz+)
    mask_8kplus = freqs >= 8000
    result["band_8kplus"] = np.sum(spectrum[mask_8kplus] ** 2) / total_energy * 100
    
    return result

print(f"\n{'Sample':<35s} {'SR':>6s} {'0-4k':>8s} {'4-8k':>8s} {'8-12k':>8s} {'12-16k':>9s} {'16k+':>8s} {'8k+%':>8s}")
print("-" * 90)

# Original slices
for sp in slices_avail:
    fa = freq_analysis(sp, os.path.basename(sp))
    print(f"{fa['label']:<35s} {fa['sr']:>6d} {fa['band_0-4k']:>7.1f}% {fa['band_4k-8k']:>7.1f}% {fa['band_8k-12k']:>7.1f}% {fa['band_12k-16k']:>8.1f}% {fa['band_16k+']:>7.1f}% {fa['band_8kplus']:>7.1f}%")

# Reference audio
fa_ref = freq_analysis(REF_AUDIO, "ref_audio_xier_long.wav")
print(f"{fa_ref['label']:<35s} {fa_ref['sr']:>6d} {fa_ref['band_0-4k']:>7.1f}% {fa_ref['band_4k-8k']:>7.1f}% {fa_ref['band_8k-12k']:>7.1f}% {fa_ref['band_12k-16k']:>8.1f}% {fa_ref['band_16k+']:>7.1f}% {fa_ref['band_8kplus']:>7.1f}%")

# V4 zero-shot
for r in results:
    fa = freq_analysis(r["path"], f"V4_zshot_{r['index']}")
    print(f"{fa['label']:<35s} {fa['sr']:>6d} {fa['band_0-4k']:>7.1f}% {fa['band_4k-8k']:>7.1f}% {fa['band_8k-12k']:>7.1f}% {fa['band_12k-16k']:>8.1f}% {fa['band_16k+']:>7.1f}% {fa['band_8kplus']:>7.1f}%")

# V2 finetuned
for vp in v2_paths:
    fa = freq_analysis(vp, os.path.basename(vp))
    print(f"{fa['label']:<35s} {fa['sr']:>6d} {fa['band_0-4k']:>7.1f}% {fa['band_4k-8k']:>7.1f}% {fa['band_8k-12k']:>7.1f}% {fa['band_12k-16k']:>8.1f}% {fa['band_16k+']:>7.1f}% {fa['band_8kplus']:>7.1f}%")

# ════════════════════════════════════════
# 6. COMPARISON TABLE
# ════════════════════════════════════════

print("\n" + "=" * 70)
print("COMPARISON: V2 Fine-tuned vs V4 Zero-shot")
print("=" * 70)

avg_v4 = np.mean([r["ecapa"] for r in results])
avg_v2 = np.mean([cos_sim(emb_a_mean, emb) for emb in v2_embeddings])

# Frequency averages
v4_freq_8kplus = np.mean([freq_analysis(r["path"], "")["band_8kplus"] for r in results])
v2_freq_8kplus = np.mean([freq_analysis(vp, "")["band_8kplus"] for vp in v2_paths])

print(f"\n{'Metric':<30s} {'V2 Fine-tuned':>18s} {'V4 Zero-shot':>18s} {'Improvement':>14s}")
print("-" * 80)
print(f"{'ECAPA Similarity':<30s} {avg_v2:>17.4f} {avg_v4:>17.4f} {avg_v4-avg_v2:+>13.4f}")
print(f"{'High-freq (>8kHz) %':<30s} {v2_freq_8kplus:>17.1f}% {v4_freq_8kplus:>17.1f}% {v4_freq_8kplus-v2_freq_8kplus:+>13.1f}%")
print(f"{'Output Sample Rate':<30s} {'32000 Hz':>18s} {'48000 Hz':>18s} {'+16000 Hz':>14s}")
print(f"{'Avg Inference Time':<30s} {'-':>18s} {np.mean([r['inference_s'] for r in results]):>17.1f}s {'-':>14s}")

print(f"\n{'='*70}")
print(f"ECAPA > 0.85 target: {'ACHIEVED' if avg_v4 > 0.85 else 'NOT ACHIEVED'} (V4 avg={avg_v4:.4f})")
print(f"V4 > V2 ECAPA: {'YES' if avg_v4 > avg_v2 else 'NO'} ({avg_v4-avg_v2:+.4f})")
print(f"{'='*70}")

# Save results summary
summary = {
    "version": "v4_zeroshot",
    "v4_avg_ecapa": round(float(avg_v4), 4),
    "v2_avg_ecapa": round(float(avg_v2), 4),
    "ecapa_delta": round(float(avg_v4 - avg_v2), 4),
    "ecapa_target_0.85_met": bool(avg_v4 > 0.85),
    "v4_avg_highfreq_pct": round(float(v4_freq_8kplus), 1),
    "v2_avg_highfreq_pct": round(float(v2_freq_8kplus), 1),
    "highfreq_delta_pct": round(float(v4_freq_8kplus - v2_freq_8kplus), 1),
    "v4_output_sr": 48000,
    "v2_output_sr": 32000,
    "results": results,
}

summary_path = os.path.join(V4ROOT, "samples", "v4_test_summary.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\nSummary saved to: {summary_path}")

print("\nDONE - V4 zero-shot inference test complete")