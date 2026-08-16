#!/usr/bin/env python3
"""Generate the Kaggle Chatterbox TTS kernel for a story.

Faithful port of the proven chatterbox-tts kernel family (sunlight /
independence-day) — differences:
  * slugs the kernel id from the repo dir name
  * requests whisper WORD timestamps too (karaoke captions need them)
  * emits timing.json in house format with per-line `words` arrays

Usage: python tools/gen_kaggle_kernel.py [out-dir]   (default: .kaggle)
"""
import base64
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = os.path.basename(ROOT)

TEMPLATE = r'''import subprocess, sys, time, base64, os, json

def install(pkgs):
    for attempt in range(6):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--default-timeout=100"] + pkgs)
        if r.returncode == 0:
            return
        print(f"pip attempt {attempt+1} failed ({r.returncode}), retrying in 30s...", flush=True)
        time.sleep(30)
    raise RuntimeError("pip install failed after retries")

install(["torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0", "chatterbox-tts"])

import perth
if perth.PerthImplicitWatermarker is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker

import torch
import chatterbox.models.s3tokenizer.s3tokenizer as s3tok
_orig_lm = s3tok.S3Tokenizer.log_mel_spectrogram
def _lm(self, audio, padding=0):
    if not torch.is_tensor(audio):
        audio = torch.from_numpy(audio)
    audio = audio.float().to(self.device)
    return _orig_lm(self, audio, padding)
s3tok.S3Tokenizer.log_mel_spectrogram = _lm

import numpy as np
import chatterbox.models.voice_encoder.voice_encoder as ve
_orig_emb = ve.VoiceEncoder.embeds_from_mels
def _emb(self, mels, mel_lens=None, as_spk=False, batch_size=32, **kw):
    mels = [np.asarray(m).astype(np.float32) for m in mels]
    return _orig_emb(self, mels, mel_lens, as_spk, batch_size, **kw)
ve.VoiceEncoder.embeds_from_mels = _emb

REF_B64 = "__REF_B64__"

with open("/kaggle/working/ref.wav", "wb") as f:
    f.write(base64.b64decode(REF_B64))

from chatterbox.tts_turbo import ChatterboxTurboTTS
print("Loading Chatterbox on GPU...", flush=True)
model = ChatterboxTurboTTS.from_pretrained(device="cuda")
print("Loaded.", flush=True)

import torchaudio

def chunk_text(text, max_chars=420):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(p) > max_chars:
            if cur:
                chunks.append(cur); cur = ""
            for line in p.split("\n"):
                line = line.strip()
                while len(line) > max_chars:
                    chunks.append(line[:max_chars]); line = line[max_chars:]
                if line:
                    chunks.append(line)
            continue
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur); cur = p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks

TEXT = __TEXT__
OUT_WAV = "__OUT_WAV__"

try:
    chunks = chunk_text(TEXT)
    wavs = [model.generate(c, audio_prompt_path="/kaggle/working/ref.wav", exaggeration=0.5) for c in chunks]
    wav = torch.cat(wavs, dim=-1)
    out = f"/kaggle/working/{OUT_WAV}"
    torchaudio.save(out, wav, model.sr)
    print(f"narration: {len(chunks)} chunks, {wav.shape[-1]/model.sr:.2f}s -> {out}", flush=True)
except Exception as e:
    print(f"TTS FAILED: {e}", flush=True)
    raise

install(["faster-whisper"])

from faster_whisper import WhisperModel
try:
    wm = WhisperModel("small", device="cuda", compute_type="auto")
    segments, _ = wm.transcribe(out, language="en", word_timestamps=True)
    lines = []
    dur = 0.0
    for seg in segments:
        dur = max(dur, seg.end)
        words = []
        for w in seg.words:
            words.append({"t": round(w.start, 3), "dur": round(w.end - w.start, 3), "text": w.word.strip()})
        lines.append({"t": round(seg.start, 3), "dur": round(seg.end - seg.start, 3),
                      "text": seg.text.strip(), "words": words})
    result = {"01": {"duration": round(dur, 3), "lines": lines}}
    with open("/kaggle/working/timing.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"timing: {dur:.2f}s, {len(lines)} lines, {sum(len(l['words']) for l in lines)} words", flush=True)
except Exception as e:
    print(f"timing FAILED (non-fatal): {e}", flush=True)

print("KERNEL_DONE", flush=True)
'''


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, ".kaggle")
    os.makedirs(out_dir, exist_ok=True)

    ref = os.path.join(ROOT, "assets", "voice", "ref.wav")
    with open(ref, "rb") as f:
        ref_b64 = base64.b64encode(f.read()).decode()

    with open(os.path.join(ROOT, "assets", "narration", "narration.txt")) as f:
        text = f.read().strip()

    src = (
        TEMPLATE
        .replace("__REF_B64__", ref_b64)
        .replace("__TEXT__", json.dumps(text, indent=1))
        .replace("__OUT_WAV__", f"{SLUG}-narration.wav")
    )

    kernel_path = os.path.join(out_dir, "kernel.py")
    with open(kernel_path, "w") as f:
        f.write(src)
    print(f"wrote {kernel_path} ({len(src)} chars)")

    meta = {
        "id": f"sadique2k22/chatterbox-tts-{SLUG}",
        "title": f"chatterbox-tts-{SLUG}",
        "code_file": "kernel.py",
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