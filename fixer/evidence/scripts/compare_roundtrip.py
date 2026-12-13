#!/usr/bin/env python3
"""Compare SAME round-trip outputs with their inputs: band levels, HF/mid ratio per latent frame, hf_collapse flags.

Usage: .venv/bin/python fixer/evidence/scripts/compare_roundtrip.py [fixer/evidence/data/roundtrip]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer/evidence/scripts"))
from collapse_census import frame_features, events_of  # noqa: E402

BANDS = [(1000, 5000), (5000, 8000), (8000, 10000), (10000, 12000), (12000, 14000), (14000, 16000), (16000, 20000)]


def band_db(x, lo, hi):
    m = x.mean(1)
    S = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2 + 1e-20
    f = np.fft.rfftfreq(len(m), 1 / 44100)
    return 10 * np.log10(S[(f >= lo) & (f < hi)].sum())


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "fixer/evidence/data/roundtrip")
    hdr = "| input | " + " | ".join(f"{lo//1000}–{hi//1000}k" for lo, hi in BANDS) + " | collapse frames in → rt | HF/mid frame corr | max frame HF/mid loss dB |"
    print(hdr); print("|" + "---|" * (len(BANDS) + 4))
    for fi in sorted(d.glob("*_in.wav")):
        name = fi.name[:-7]
        fo = d / f"{name}_rt.wav"
        if not fo.exists():
            continue
        x, _ = sf.read(str(fi), always_2d=True); y, _ = sf.read(str(fo), always_2d=True)
        n = min(len(x), len(y)); x, y = x[:n], y[:n]
        # skip first/last 0.5 s (edges)
        e = 22050; xs, ys = x[e:-e], y[e:-e]
        diffs = [band_db(ys, lo, hi) - band_db(xs, lo, hi) for lo, hi in BANDS]
        Fx, Fy = frame_features(x), frame_features(y)
        a = Fx["active"] & Fy["active"]
        rx, ry = Fx["ratio"][a], Fy["ratio"][a]
        corr = float(np.corrcoef(rx, ry)[0, 1]) if a.sum() > 3 else float("nan")
        loss = float(np.max(rx - ry)) if a.sum() else float("nan")
        print(f"| {name} | " + " | ".join(f"{v:+.1f}" for v in diffs) +
              f" | {int(Fx['flag'].sum())} → {int(Fy['flag'].sum())} | {corr:.3f} | {loss:.1f} |")


if __name__ == "__main__":
    main()
