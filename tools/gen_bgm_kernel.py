#!/usr/bin/env python3
"""Generate the Kaggle MusicGen BGM kernel for a story.

Same recipe as the proven covid19-bgm kernel, with a per-story prompt.
Run on Kaggle (GPU), download /kaggle/working/bgm.wav into assets/audio/.

Usage: python tools/gen_bgm_kernel.py [out-dir]   (default: .kaggle-bgm)
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = os.path.basename(ROOT)

PROMPT = """calm ambient background music, soft warm pads, slow evolving chords, gentle and hopeful, storytelling underscore, no percussion, no drums, no bass drop, very subtle and low energy"""

TEMPLATE = r'''import subprocess, sys, time

def install(pkgs):
    for attempt in range(6):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--default-timeout=100"] + pkgs)
        if r.returncode == 0:
            return
        print(f"pip attempt {attempt+1} failed ({r.returncode}), retrying...", flush=True)
        time.sleep(30)
    raise RuntimeError("pip install failed")

install(["torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0", "transformers==4.44.2", "accelerate", "scipy"])

import torch
import torchaudio
from transformers import AutoProcessor, MusicgenForConditionalGeneration

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, flush=True)

print("Loading MusicGen...", flush=True)
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")
processor = AutoProcessor.from_pretrained("facebook/musicgen-small")

try:
    model = model.to(device)
    if device == "cuda":
        model = model.half()
except Exception as e:
    print("cuda load failed:", e, "-> cpu", flush=True)
    device = "cpu"
    model = model.to("cpu").float()

prompt = __PROMPT__

print("Generating 30s...", flush=True)
inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)

try:
    with torch.no_grad():
        audio = model.generate(**inputs, max_new_tokens=1500)
except Exception as e:
    print("cuda generate failed:", e, "-> cpu", flush=True)
    model = model.to("cpu").float()
    inputs = inputs.to("cpu")
    with torch.no_grad():
        audio = model.generate(**inputs, max_new_tokens=1500)

audio = audio[0].float().cpu()  # (channels, samples)
sr = model.config.audio_encoder.sampling_rate  # 32000
torchaudio.save("/kaggle/working/bgm_30s.wav", audio, sr)

n = audio.shape[-1]
reps = 8
looped = audio.repeat(1, reps)
torchaudio.save("/kaggle/working/bgm.wav", looped, sr)

print(f"seg={n/sr:.2f}s total={looped.shape[-1]/sr:.2f}s", flush=True)
print("KERNEL_DONE", flush=True)
'''


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, ".kaggle-bgm")
    os.makedirs(out_dir, exist_ok=True)

    src = TEMPLATE.replace("__PROMPT__", json.dumps(PROMPT))

    kernel_path = os.path.join(out_dir, "musicgen.py")
    with open(kernel_path, "w") as f:
        f.write(src)
    print(f"wrote {kernel_path} ({len(src)} chars)")

    meta = {
        "id": f"sadique2k22/{SLUG}-bgm",
        "title": f"{SLUG}-bgm",
        "code_file": "musicgen.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "category_ids": ["gpu"],
        "docker_image_python_version": "3.11",
    }
    meta_path = os.path.join(out_dir, "kernel-metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()