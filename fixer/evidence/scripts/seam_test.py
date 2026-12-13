#!/usr/bin/env python3
"""Does SAME-L's chunked decode (chunk 128, overlap 8: the MLX default) change the top end at chunk seams?
Encode a file with SAME-L (CPU), decode the same latents chunked and un-chunked, compare per latent frame.
Run with the MLX venv python:
  vendor/stable-audio-3/optimized/mlx/.venv/bin/python fixer/evidence/scripts/seam_test.py FILE.wav [SECONDS]"""
import math, os, sys
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parents[3]; MLX = ROOT / "vendor/stable-audio-3/optimized/mlx"
sys.path[:0] = [str(MLX), str(MLX / "scripts")]
import mlx.core as mx
mx.set_default_device(mx.cpu)
f = str(Path(sys.argv[1]).resolve()); secs = float(sys.argv[2]) if len(sys.argv) > 2 else 60
os.chdir(MLX)
import sa3_mlx
from models.defs.audio_encoding import patch_audio
from models.defs.sa3_pipeline import patched_decode
enc, _ = sa3_mlx.load_encoder("same-l", mx.float32); dec, chunk_fn, (ch, ov) = sa3_mlx.load_decoder("same-l", mx.float32)
y, sr = sf.read(f, always_2d=True, dtype="float32")
T = math.ceil(secs * sr / 4096); n = T * 4096
x = np.pad(y[:n].T, ((0, 0), (0, max(0, n - len(y)))))
z = enc(mx.array(patch_audio(x[None], patch_size=256))); mx.eval(z)
a = np.array(patched_decode(chunk_fn(dec, z, ch, ov), 256, 2))[0]
b = np.array(patched_decode(dec(z), 256, 2))[0]
d = a - b
print(f"latents {z.shape}; chunked vs un-chunked: residual {10*np.log10(np.mean(d**2)/np.mean(b**2)):.1f} dB rel. signal")
def hf_mid(s):
    S = np.abs(np.fft.rfft(s.mean(0) * np.hanning(s.shape[1]))) ** 2 + 1e-20; fr = np.fft.rfftfreq(s.shape[1], 1 / sr)
    return 10 * np.log10(S[(fr >= 1e4) & (fr < 1.6e4)].sum() / S[(fr >= 1e3) & (fr < 5e3)].sum())
seams = list(range(ch + ov, T, ch))
worst = 0
for k in range(T):
    sl = slice(k * 4096, (k + 1) * 4096)
    diff = abs(hf_mid(a[:, sl]) - hf_mid(b[:, sl])); worst = max(worst, diff)
    if any(abs(k - s) <= 1 for s in seams):
        r = 10 * np.log10(np.mean(d[:, sl] ** 2) / (np.mean(b[:, sl] ** 2) + 1e-20) + 1e-20)
        print(f"  frame {k:4d} (seam ±1): HF/mid chunked {hf_mid(a[:, sl]):6.1f} vs full {hf_mid(b[:, sl]):6.1f} dB, residual {r:6.1f} dB")
print(f"worst per-frame HF/mid difference anywhere: {worst:.2f} dB")
