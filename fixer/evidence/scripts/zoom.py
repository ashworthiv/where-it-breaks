#!/usr/bin/env python3
"""Zoom on one flagged event: spectrogram ±W s, HF(10-16k) and mid(1-5k) envelopes at hop 256, beat grid, latent grid.
Usage: .venv/bin/python fixer/evidence/scripts/zoom.py FILE.wav CENTER_S [W_S] OUT.png"""
import sys, numpy as np, soundfile as sf, librosa, librosa.display, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
f, c = sys.argv[1], float(sys.argv[2]); w = float(sys.argv[3]) if len(sys.argv) > 4 else 3.0; out = sys.argv[-1]
y, sr = librosa.load(f, sr=44100, mono=True)
a, b = int(max(0, c - w) * sr), int(min(len(y) / sr, c + w) * sr); seg = y[a:b]
S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=256)) ** 2 + 1e-12; fr = librosa.fft_frequencies(sr=sr, n_fft=1024)
t = np.arange(S.shape[1]) * 256 / sr + a / sr
hf = 10 * np.log10(S[(fr >= 1e4) & (fr < 1.6e4)].sum(0)); mid = 10 * np.log10(S[(fr >= 1e3) & (fr < 5e3)].sum(0))
_, bt = librosa.beat.beat_track(y=y, sr=sr, hop_length=512, units="time")
fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
ax[0].pcolormesh(t, fr, 10 * np.log10(S / S.max()), vmin=-90, vmax=0, cmap="magma", shading="auto"); ax[0].set_ylabel("Hz")
ax[1].plot(t, hf, label="10-16 kHz dB"); ax[1].plot(t, mid, label="1-5 kHz dB"); ax[1].plot(t, hf - mid, label="ratio dB")
for x in bt[(bt > a / sr) & (bt < b / sr)]:
    for q in ax: q.axvline(x, color="c", lw=.6, alpha=.7)
for k in range(int(a / 4096), int(b / 4096) + 1):
    ax[1].axvline(k * 4096 / sr, color="gray", lw=.3, alpha=.4)
ax[1].legend(fontsize=7); ax[0].set_title(f"{f.split('/')[-2]}/{f.split('/')[-1]} @ {c}s (cyan = beats, gray = latent frames)")
fig.tight_layout(); fig.savefig(out, dpi=90)
