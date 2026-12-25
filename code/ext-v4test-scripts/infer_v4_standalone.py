#!/usr/bin/env python3
"""Standalone V4 zero-shot inference - direct model calls, no api.py needed."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")

PRETRAINED = r"C:\AI\DeepSeek harness\09_临时\v4test\pretrained"
SRC = r"C:\AI\DeepSeek harness\09_临时\v4test\src"
TA_SHIM = r"C:\AI\DeepSeek harness\09_临时\finetune\scripts\ta_shim"
OUTPUT = r"C:\AI\DeepSeek harness\09_临时\v4test\samples\v4_zeroshot"
os.makedirs(OUTPUT, exist_ok=True)

# Paths
SOVITS_PATH = os.path.join(PRETRAINED, "s2Gv4.pth")
GPT_PATH = os.path.join(PRETRAINED, "s1v3.ckpt")
VOCODER_PATH = os.path.join(PRETRAINED, "vocoder.pth")
REF_AUDIO = r"C:\AI\DeepSeek harness\09_临时\finetune\weights\ref_audio_xier_long.wav"

# Verify all exist
for p in [SOVITS_PATH, GPT_PATH, VOCODER_PATH, REF_AUDIO]:
    assert os.path.exists(p), f"MISSING: {p}"

# Import setup - order matters!
sys.path.insert(0, TA_SHIM)  # torchaudio shim FIRST
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, "GPT_SoVITS"))

import torch
import torchaudio  # shim import (must be after ta_shim on sys.path)
import numpy as np
import soundfile as sf
import librosa

device = torch.device("cpu")
print(f"Device: {device}")
print(f"Torch: {torch.__version__}")

# ========== 1. Load SoVITS V4 ==========
print("\n[1/5] Loading SoVITS V4 weights...")
from GPT_SoVITS.process_ckpt import load_sovits_new

dict_s2 = load_sovits_new(SOVITS_PATH)
weight_s2 = dict_s2["weight"]
config_s2 = dict_s2["config"]

# Parse config
from GPT_SoVITS.TTS_infer_pack.TTS import DictToAttrRecursive
hps = DictToAttrRecursive(config_s2)
hps.model.semantic_frame_rate = "25hz"
hps.model.version = "v4"

from GPT_SoVITS.module.models import SynthesizerTrnV3
vq_model = SynthesizerTrnV3(
    hps.data.filter_length // 2 + 1,
    hps.train.segment_size // hps.data.hop_length,
    n_speakers=hps.data.n_speakers,
    **vars(hps.model),
)
vq_model = vq_model.to(device)
vq_model.eval()
print(f"  [OK] SoVITS V4: {sum(p.numel() for p in vq_model.parameters())/1e6:.1f}M params")

load_result = vq_model.load_state_dict(weight_s2, strict=False)
print(f"  Missing: {len(load_result.missing_keys)}, Unexpected: {len(load_result.unexpected_keys)}")

# ========== 2. Load GPT V4 ==========
print("\n[2/5] Loading GPT V4 (s1v3.ckpt)...")
dict_s1 = torch.load(GPT_PATH, map_location="cpu", weights_only=False)
weight_s1 = dict_s1["weight"]
config_s1 = dict_s1["config"]
if isinstance(config_s1, str):
    config_s1 = json.loads(config_s1)

from GPT_SoVITS.AR.models.t2s_lightning_module import Text2SemanticLightningModule
t2s_model = Text2SemanticLightningModule(config_s1, "****", is_train=False)
t2s_model.load_state_dict(weight_s1)
t2s_model = t2s_model.to(device)
t2s_model.eval()
print(f"  [OK] GPT: {sum(p.numel() for p in t2s_model.parameters())/1e6:.1f}M params")

# ========== 3. Load HiFi-GAN vocoder ==========
print("\n[3/5] Loading HiFi-GAN vocoder...")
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

dict_voc = torch.load(VOCODER_PATH, map_location="cpu", weights_only=False)
voc_result = hifigan.load_state_dict(dict_voc, strict=False)
hifigan = hifigan.to(device)
hifigan.eval()
print(f"  [OK] Vocoder: {sum(p.numel() for p in hifigan.parameters())/1e6:.1f}M params")

# ========== 4. Load SSL + BERT models ==========
print("\n[4/5] Loading SSL + BERT models...")
from GPT_SoVITS.feature_extractor import cnhubert
cnhubert.cnhubert_base_path = os.path.join(SRC, "GPT_SoVITS", "pretrained_models", "chinese-hubert-base")
ssl_model = cnhubert.get_model()
ssl_model = ssl_model.to(device)
ssl_model.eval()

from transformers import AutoModelForMaskedLM, AutoTokenizer
bert_path = os.path.join(SRC, "GPT_SoVITS", "pretrained_models", "chinese-roberta-wwm-ext-large")
bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
bert_model = AutoModelForMaskedLM.from_pretrained(bert_path)
bert_model = bert_model.to(device)
bert_model.eval()
print(f"  [OK] Models loaded")

# ========== 5. Text processing utilities ==========
from GPT_SoVITS.text import cleaned_text_to_sequence
from GPT_SoVITS.text.cleaner import clean_text
from GPT_SoVITS.module.mel_processing import mel_spectrogram_torch

# Mel function for V4
mel_fn_v4 = lambda x: mel_spectrogram_torch(
    x, n_fft=1280, win_size=1280, hop_size=320,
    num_mels=100, sampling_rate=32000, fmin=0, fmax=None, center=False,
)

spec_min, spec_max = -12, 2
norm_spec = lambda x: (x - spec_min) / (spec_max - spec_min) * 2 - 1
denorm_spec = lambda x: (x + 1) / 2 * (spec_max - spec_min) + spec_min

def get_bert_feature(text, word2ph):
    with torch.no_grad():
        inputs = bert_tokenizer(text, return_tensors="pt")
        for k in inputs:
            inputs[k] = inputs[k].to(device)
        res = bert_model(**inputs, output_hidden_states=True)
        res = torch.cat(res["hidden_states"][-3:-2], -1)[0].cpu()[1:-1]
    assert len(word2ph) == len(text), f"{len(word2ph)} != {len(text)}"
    phone_level_feature = []
    for i in range(len(word2ph)):
        phone_level_feature.append(res[i].repeat(word2ph[i], 1))
    phone_level_feature = torch.cat(phone_level_feature, dim=0)
    return phone_level_feature.T

def get_phones_and_bert(text, language):
    phones, word2ph, norm_text = clean_text(text, language)
    phones = cleaned_text_to_sequence(phones)
    bert = get_bert_feature(norm_text, word2ph)
    return phones, bert, norm_text

# ========== 6. Extract prompt from reference audio ==========
REF_TEXT = "太阳从东方升起，照耀着这片大地。"

print("\n[5/5] Extracting prompt from reference audio...")
with torch.no_grad():
    wav16k, _ = librosa.load(REF_AUDIO, sr=16000, mono=True)
    wav16k = torch.from_numpy(wav16k.astype(np.float32))
    zero_wav = torch.zeros(int(16000 * 0.3), dtype=torch.float32)
    wav16k = torch.cat([wav16k, zero_wav]).to(device).unsqueeze(0)
    
    ssl_content = ssl_model.model(wav16k)["last_hidden_state"].transpose(1, 2)
    codes = vq_model.extract_latent(ssl_content)
    prompt_semantic = codes[0, 0]
    prompt = prompt_semantic.unsqueeze(0).to(device)
    print(f"  Prompt shape: {prompt.shape}")

# Get reference BERT features
phones1, bert1, norm_text1 = get_phones_and_bert(REF_TEXT, "all_zh")
print(f"  Ref phones: {len(phones1)}, BERT: {bert1.shape}")

# ========== 7. Synthesize 4 test sentences ==========
TEST_SENTENCES = [
    "你好，我是小梦。",
    "太阳每天都会按时升起呢。",
    "今晚的月色真美。",
    "我一定会保护好大家的。",
]

hz = 50  # semantic frame rate
max_sec = 30

for i, text in enumerate(TEST_SENTENCES):
    print(f"\n--- Test {i+1}/4: \"{text}\" ---")
    t_start = time.time()
    
    phones2, bert2, norm_text2 = get_phones_and_bert(text, "all_zh")
    
    with torch.no_grad():
        bert = torch.cat([bert1, bert2], 1).to(device).unsqueeze(0)
        all_phoneme_ids = torch.LongTensor(phones1 + phones2).to(device).unsqueeze(0)
        all_phoneme_len = torch.tensor([all_phoneme_ids.shape[-1]]).to(device)
        
        # GPT inference
        pred_semantic, idx = t2s_model.model.infer_panel(
            all_phoneme_ids, all_phoneme_len, prompt, bert,
            top_k=15, top_p=0.6, temperature=0.6,
            early_stop_num=hz * max_sec,
        )
        pred_semantic = pred_semantic[:, -idx:].unsqueeze(0)
        print(f"  GPT done: pred {pred_semantic.shape}")
        
        # Get reference spectrogram (V4 path)
        ref_32k, _ = librosa.load(REF_AUDIO, sr=32000, mono=True)
        ref_32k = torch.from_numpy(ref_32k.astype(np.float32)).to(device).unsqueeze(0)
        mel2 = mel_fn_v4(ref_32k)
        mel2 = norm_spec(mel2)
        
        # V4 decode: prompt -> encoder -> diffusion features
        phoneme_ids1 = torch.LongTensor(phones1).to(device).unsqueeze(0)
        fea_ref, _ = vq_model.decode_encp(prompt.unsqueeze(0), phoneme_ids1)
        
        # We need to truncate to min length
        T_min = min(mel2.shape[2], fea_ref.shape[2])
        mel2 = mel2[:, :, :T_min]
        fea_ref = fea_ref[:, :, :T_min]
        
        Tref, Tchunk = 500, 1000
        if T_min > Tref:
            mel2 = mel2[:, :, -Tref:]
            fea_ref = fea_ref[:, :, -Tref:]
            T_min = Tref
        
        chunk_len = Tchunk - T_min
        phoneme_ids2_t = torch.LongTensor(phones2).to(device).unsqueeze(0)
        
        fea_todo, _ = vq_model.decode_encp(pred_semantic, phoneme_ids2_t)
        
        # CFM diffusion (chunked)
        cfm_ress = []
        idx_ch = 0
        while True:
            fea_chunk = fea_todo[:, :, idx_ch:idx_ch + chunk_len]
            if fea_chunk.shape[-1] == 0:
                break
            idx_ch += chunk_len
            fea = torch.cat([fea_ref, fea_chunk], 2).transpose(2, 1)
            cfm_res = vq_model.cfm.inference(
                fea, torch.LongTensor([fea.size(1)]).to(device),
                mel2, sample_steps=8, inference_cfg_rate=0,
            )
            cfm_res = cfm_res[:, :, mel2.shape[2]:]
            mel2 = cfm_res[:, :, -T_min:]
            fea_ref = fea_chunk[:, :, -T_min:]
            cfm_ress.append(cfm_res)
        
        cfm_res = torch.cat(cfm_ress, 2)
        cfm_res = denorm_spec(cfm_res)
        
        # Vocoder
        wav_gen = hifigan(cfm_res)
        audio = wav_gen[0, 0].cpu().numpy()
    
    elapsed = time.time() - t_start
    
    # Normalize
    max_audio = np.abs(audio).max()
    if max_audio > 1:
        audio = audio / max_audio
    
    out_path = os.path.join(OUTPUT, f"v4_zeroshot_{i+1}.wav")
    sf.write(out_path, audio, 48000)
    
    print(f"  Output: {out_path}")
    print(f"  Duration: {len(audio)/48000:.2f}s, Inference: {elapsed:.2f}s, RTF: {elapsed/(len(audio)/48000):.2f}x")

print(f"\n{'='*60}")
print(f"V4 inference complete! 4 files saved to:")
print(f"  {OUTPUT}")
print(f"{'='*60}")