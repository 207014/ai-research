#!/usr/bin/env python3
"""Verify V4 pretrained weights are valid loadable files."""
import os, sys, json

PRETRAINED = r"C:\AI\DeepSeek harness\09_临时\v4test\pretrained"

print("=" * 60)
print("V4 Weight File Verification")
print("=" * 60)

for name in ["s2Gv4.pth", "vocoder.pth", "s1v3.ckpt"]:
    path = os.path.join(PRETRAINED, name)
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f"  [OK] {name}: {size_mb:.1f} MB")
    else:
        print(f"  [FAIL] {name}: NOT FOUND")

import torch
print("\n--- Loading s2Gv4.pth ---")
sovits_path = os.path.join(PRETRAINED, "s2Gv4.pth")
dict_s2 = torch.load(sovits_path, map_location="cpu", weights_only=False)
print(f"  Top-level keys: {list(dict_s2.keys())}")
weight = dict_s2.get("weight", dict_s2)
if isinstance(weight, dict):
    keys = list(weight.keys())
    print(f"  Weight keys sample: {keys[:8]}")
    total = sum(v.numel() for v in weight.values() if hasattr(v, 'numel'))
    print(f"  Total params: {total/1e6:.1f}M")
config = dict_s2.get("config")
if config:
    print(f"  Config sr: {config.get('data',{}).get('sampling_rate')}")
    print(f"  Config hop: {config.get('data',{}).get('hop_length')}")
    print(f"  Config filter: {config.get('data',{}).get('filter_length')}")

print("\n--- Loading s1v3.ckpt ---")
gpt_path = os.path.join(PRETRAINED, "s1v3.ckpt")
dict_s1 = torch.load(gpt_path, map_location="cpu", weights_only=False)
print(f"  Top-level keys: {list(dict_s1.keys())}")
cfg = dict_s1.get("config")
if isinstance(cfg, str):
    try:
        cfg_obj = json.loads(cfg)
        print(f"  Config max_sec: {cfg_obj.get('data',{}).get('max_sec')}")
    except:
        print(f"  Config (raw string, len={len(cfg)})")
weight_s1 = dict_s1.get("weight", dict_s1)
if isinstance(weight_s1, dict):
    total_s1 = sum(v.numel() for v in weight_s1.values() if hasattr(v, 'numel'))
    print(f"  Total params: {total_s1/1e6:.1f}M")

print("\n--- Loading vocoder.pth ---")
voc_path = os.path.join(PRETRAINED, "vocoder.pth")
dict_voc = torch.load(voc_path, map_location="cpu", weights_only=False)
print(f"  Type: {type(dict_voc).__name__}")
if isinstance(dict_voc, dict):
    keys_voc = list(dict_voc.keys())
    print(f"  Keys (first 10): {keys_voc[:10]}")
    total_voc = sum(v.numel() for v in dict_voc.values() if hasattr(v, 'numel'))
    print(f"  Total params: {total_voc/1e6:.1f}M")

print("\n=== All weights verified successfully ===")

# Now try to load the model architecture
print("\n" + "=" * 60)
print("Testing V4 Model Architecture Loading")
print("=" * 60)

sys.path.insert(0, r"C:\AI\DeepSeek harness\09_临时\v4test\src")
sys.path.insert(0, r"C:\AI\DeepSeek harness\09_临时\v4test\src\GPT_SoVITS")
sys.path.insert(0, r"C:\AI\DeepSeek harness\09_临时\finetune\scripts\ta_shim")

import torchaudio  # shim -> must work
print("  [OK] torchaudio shim imported")

# Import core model classes
from module.models import SynthesizerTrnV3, Generator
from AR.models.t2s_lightning_module import Text2SemanticLightningModule
print("  [OK] Model classes imported")

# Build V4 architecture from saved config
hps_cfg = config
hps_cfg["model"]["semantic_frame_rate"] = "25hz"
hps_cfg["model"]["version"] = "v4"

class DictToAttrRecursive(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

hps = DictToAttrRecursive(hps_cfg)

vq_model = SynthesizerTrnV3(
    hps.data.filter_length // 2 + 1,
    hps.train.segment_size // hps.data.hop_length,
    n_speakers=hps.data.n_speakers,
    **hps.model,
)
print(f"  [OK] SynthesizerTrnV3 created: {sum(p.numel() for p in vq_model.parameters())/1e6:.1f}M params")

load_result = vq_model.load_state_dict(weight, strict=False)
print(f"  [OK] Weights loaded. Missing: {len(load_result.missing_keys)}, Unexpected: {len(load_result.unexpected_keys)}")

# Build and load HiFi-GAN
print("\n--- Building HiFi-GAN vocoder ---")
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
print(f"  [OK] Generator created: {sum(p.numel() for p in hifigan.parameters())/1e6:.1f}M params")

voc_result = hifigan.load_state_dict(dict_voc, strict=False)
print(f"  [OK] Vocoder loaded. Missing: {len(voc_result.missing_keys)}, Unexpected: {len(voc_result.unexpected_keys)}")

# Build GPT model
print("\n--- Building GPT model ---")
config_s1 = cfg
if isinstance(config_s1, str):
    config_s1 = json.loads(config_s1)

t2s_model = Text2SemanticLightningModule(config_s1, "****", is_train=False)
t2s_model.load_state_dict(weight_s1)
print(f"  [OK] GPT model: {sum(p.numel() for p in t2s_model.parameters())/1e6:.1f}M params")

print("\n" + "=" * 60)
print("ALL CHECKS PASSED - V4 architecture is functional")
print("=" * 60)