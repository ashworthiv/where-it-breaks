#!/usr/bin/env python3
"""Re-run detect.py on each prototype output and compare with the original, frame by frame, in the processed window.
Reports: hf_collapse/hiss_burst/glitch frames flagged in the window, worst per-frame HF-ratio deviation inside the
processed regions (detector metric, dB below local median), and HF (10-16 kHz) spectral flatness of the ADDED signal
vs. the context's HF flatness (a naturalness proxy: noise-like fill scores near the noise end)."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer"))
import detect as D

def window_stats(res, f0, f1, regs):
    fl = {k: 0 for k in ("hf_collapse", "hiss_burst", "glitch")}
    r = np.array(res["curves"]["hf_ratio_db"]); m = np.array(res["curves"]["hf_ratio_local_med"])
    # recompute per-frame flags from curves is not exported; count regions' flagged frames instead
    for g in res["regions"]:
        if f0 <= g["frames"][0] < f1:
            for k in fl:
                if k in g["types"]: fl[k] += g["flagged_frames"]
    worst = [float(np.min((r - m)[a:b])) for a, b in regs]
    return fl, worst

def hf_flat(x):
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=256)) ** 2 + 1e-20
    f = librosa.fft_frequencies(sr=44100, n_fft=1024); b = S[(f >= 10000) & (f < 16000)]
    fl = np.exp(np.mean(np.log(b), 0)) / np.mean(b, 0)
    w = b.sum(0); return float(np.sum(fl * w) / np.sum(w))

d = Path(sys.argv[1]); art = json.loads(Path(sys.argv[2]).read_text())
t0, t1 = float(sys.argv[3]), float(sys.argv[4])
F = D.FRAME; f0, f1 = int(t0 * 44100 / F), int(t1 * 44100 / F)
regs = [tuple(g["frames"]) for g in art["regions"] if "hf_collapse" in g["types"] and t0 <= g["start_s"] < t1]
orig = Path(art["file"]); y, _ = sf.read(str(orig), always_2d=True); mono = y.mean(1)
ctx = mono[int(t0 * 44100) - 2 * 44100:int(t0 * 44100)]
base = D.analyse(orig)
R0 = np.array(base["curves"]["hf_ratio_local_med"])
def below_ref(res):  # frames in window whose HF/mid ratio is >= 9 dB under the ORIGINAL's local median (fixed reference)
    r = np.array(res["curves"]["hf_ratio_db"]); lv = np.array(res["curves"]["level_db"])
    act = lv > np.median(lv) - 25
    return int(np.sum(((r - R0) < -9)[f0:f1] & act[f0:f1]))
rows = [("original", *window_stats(base, f0, f1, regs), float("nan"), below_ref(base))]
for p in sorted(d.glob("*_full.wav")):
    res = D.analyse(p)
    z, _ = sf.read(str(p), always_2d=True)
    added = np.concatenate([(z - y).mean(1)[g[0] * F:g[1] * F] for g in regs])
    rows.append((p.name.replace("_full.wav", ""), *window_stats(res, f0, f1, regs), hf_flat(added), below_ref(res)))
print(f"context HF flatness (2 s before window): {hf_flat(ctx):.3f}   white noise ≈ 0.56 for this estimator")
print(f"{'version':22s} {'hf_col':>6s} {'hiss':>5s} {'glitch':>6s} {'<ref-9':>6s}  worst per-frame HF dev in each region (dB)   added-HF flatness")
out = []
for name, fl, worst, flat, br in rows:
    print(f"{name:22s} {fl['hf_collapse']:6d} {fl['hiss_burst']:5d} {fl['glitch']:6d} {br:6d}  {' '.join(f'{w:6.1f}' for w in worst)}   {flat:.3f}")
    out.append(dict(version=name, flags=fl, frames_9db_under_original_median=br, worst_dev_db=[round(w, 2) for w in worst], added_hf_flatness=round(flat, 3)))
(d / "MEASURE.json").write_text(json.dumps(dict(window_s=[t0, t1], context_hf_flatness=round(hf_flat(ctx), 3), rows=out), indent=1))
