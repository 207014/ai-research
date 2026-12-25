#!/usr/bin/env python3
"""Install all GPT-SoVITS V4 inference dependencies quickly."""
import subprocess, sys

deps = [
    "ffmpeg-python",
    "x-transformers",
    "rotary-embedding-torch",
    "torchmetrics==1.5.0",
    "einx",
    "loguru",
    "frozendict",
    "torch-einops-utils",
    "win32-setctime",
]

for dep in deps:
    print(f"Installing {dep}...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", dep], capture_output=True, text=True)
    if r.returncode != 0 and "already satisfied" not in r.stdout and "Requirement already" not in r.stderr:
        print(f"  WARN: {r.stderr[-200:] if r.stderr else 'no error output'}")
    else:
        print(f"  OK")

# Also install the missing module
print("\nInstalling bigvgan...")
for name in ["bigvgan", "BigVGAN"]:
    r = subprocess.run([sys.executable, "-m", "pip", "install", name], capture_output=True, text=True)
    if r.returncode == 0:
        print(f"  OK")
        break
    # try from GitHub
    if name == "BigVGAN":
        r2 = subprocess.run([sys.executable, "-m", "pip", "install", "git+https://github.com/NVIDIA/BigVGAN.git"], capture_output=True, text=True)
        print(f"  BigVGAN git: {r2.returncode}, {r2.stderr[-200:]}")

print("\nAll deps installed. Checking imports...")

# Test critical imports
test_imports = [
    "ffmpeg", 
    "x_transformers", 
    "rotary_embedding_torch",
    "torchmetrics",
    "einx",
    "loguru",
]
for mod in test_imports:
    try:
        __import__(mod)
        print(f"  [OK] {mod}")
    except Exception as e:
        print(f"  [FAIL] {mod}: {e}")

print("\nDone.")