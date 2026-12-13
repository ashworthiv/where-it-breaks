#!/usr/bin/env python3
"""Is top-end brightness linearly readable from SAME-L latents? Ridge probe, leave-one-clip-out, CPU/numpy only.
Uses the SAME-L encodings saved by same_roundtrip.py in fixer/evidence/data/roundtrip (*_latents.npy + *_in.wav)."""
import glob, numpy as np, soundfile as sf
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data/roundtrip"
FR, SR = 4096, 44100
fr = np.fft.rfftfreq(FR, 1 / SR); win = np.hanning(FR)
def feats(wav):
    y, _ = sf.read(wav); m = y.mean(1); out = []
    for k in range(len(m) // FR):
        P = np.abs(np.fft.rfft(m[k*FR:(k+1)*FR] * win)) ** 2 + 1e-12
        out.append(10*np.log10(P[(fr>=10000)&(fr<16000)].sum()) - 10*np.log10(P[(fr>=1000)&(fr<5000)].sum()))
    return np.array(out)
names = [f[:-12] for f in sorted(glob.glob(str(D / "*_latents.npy"))) if "noise_" not in f]
X, Y, G = [], [], []
for i, nm in enumerate(names):
    z = np.load(nm + "_latents.npy").T; f = feats(nm + "_in.wav"); n = min(len(z), len(f))
    X.append(z[:n]); Y.append(f[:n]); G += [i] * n
X, Y, G = np.vstack(X), np.concatenate(Y), np.array(G)
def ridge(Xtr, ytr, lam=100):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xs = (Xtr - mu) / sd
    w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ (ytr - ytr.mean()))
    return lambda Z: ((Z - mu) / sd) @ w + ytr.mean()
pred = np.zeros(len(X))
for g in np.unique(G):
    pred[G == g] = ridge(X[G != g], Y[G != g])(X[G == g])
print(f"{len(names)} clips, {len(X)} frames; leave-one-clip-out r = {np.corrcoef(pred, Y)[0,1]:.3f}")
for g, nm in enumerate(names):
    print(f"  within-clip r {np.corrcoef(pred[G==g], Y[G==g])[0,1]:.2f}  {Path(nm).name[:50]}")
