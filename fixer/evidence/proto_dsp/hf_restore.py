#!/usr/bin/env python3
"""Prototype: restore the 10-16 kHz band inside detect.py's hf_collapse regions with DSP only (no model, no
training data). Four methods, all "deficit fill": they only ADD top end where the region falls short of a target
derived from the surrounding music, never touch anything outside the region (bit-identical), and never cut.

  eq      dynamic match-EQ: boost whatever 10-16 kHz is already there, frame by frame, up to the target
  sbr     spectral band replication: copy the 2.6-5.6 kHz band up (two patches, integer-bin shifts so the STFT
          phase stays coherent), then shape it to the target per sub-band. Follows the source's own envelope,
          so transients stay transients.
  noise   noise substitution: random-phase noise in 10-16 kHz, shaped to the target per sub-band per frame
  hybrid  sbr patch + 35 % shaped noise floor per sub-band (HE-AAC-style tonal/noise mix)
  exciter harmonic exciter: full-wave rectify + soft-clip the 2.5-6 kHz band, keep what lands at 10-16 kHz,
          shape to the target

Target per frame and sub-band = (this frame's 1-5 kHz power) x (context ratio of that sub-band to 1-5 kHz)
x 10^(offset/10). Context = ±20 latent frames around the region, flagged frames excluded, energy-weighted
(the same ±20-frame context regen.py uses for hf_mid_db). --offset -6 aims 6 dB under the context ratio.

Usage:
  .venv/bin/python fixer/evidence/proto_dsp/hf_restore.py ARTIFACTS.json --method sbr [--offset 0] [--t0 82 --t1 97]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer"))
from regen import hf_mid_db  # noqa: E402  the exact metric regen.py uses

SR, FRAME = 44100, 4096
N, H = 1024, 256
FREQS = np.fft.rfftfreq(N, 1 / SR)
SUB = [(10000, 11500), (11500, 13000), (13000, 14500), (14500, 16000)]
# --wide: fill 5-18 kHz following the context's own spectral tilt band by band, with gains interpolated
# smoothly across frequency (v1's hard 10 kHz floor left an empty 5-10 kHz hole under a bright slab)
SUB_WIDE = [(5000, 6500), (6500, 8000), (8000, 9500), (9500, 11000), (11000, 12500), (12500, 14000), (14000, 16000), (16000, 18000)]
PATCH = [(10000, 13000, 7400), (13000, 16000, 10400)]
PATCH_WIDE = [(5000, 8000, 2600), (8000, 11000, 5600), (11000, 14000, 8600), (14000, 18000, 11600)]
MID = (FREQS >= 1000) & (FREQS < 5000)
RAMP = int(0.020 * SR)
MAX_GAIN_DB = 40.0


CFG = dict(sub=SUB, patch=PATCH, span=(10000, 16000), wide=False)


def stft(x):
    return librosa.stft(x, n_fft=N, hop_length=H, window="hann", center=True)


def istft(X, n):
    return librosa.istft(X, hop_length=H, window="hann", center=True, length=n)


def band(lo, hi):
    return (FREQS >= lo) & (FREQS < hi)


def context_ratios(mono, A, B, flagged_spans):
    """Energy-weighted ratio of each 10-16 kHz sub-band to 1-5 kHz over ±20 latent frames, flagged frames out."""
    lo, hi = max(0, A - 20 * FRAME), min(len(mono), B + 20 * FRAME)
    keep = np.zeros(len(mono), bool); keep[lo:hi] = True; keep[A:B] = False
    for a, b in flagged_spans:
        keep[a:b] = False
    P = np.abs(stft(mono)) ** 2
    cols = keep[np.clip(np.arange(P.shape[1]) * H, 0, len(mono) - 1)]
    mid = P[MID][:, cols].sum()
    return np.array([P[band(*s)][:, cols].sum() / mid for s in CFG["sub"]])


def local_ratios(mono_seg, keep_seg):
    """Passage mode: per-frame target ratio = energy-weighted sub-band/1-5 kHz ratio over a rolling ±1.9 s
    (±20 latent frames, as detect.py) of the passage itself, flagged frames excluded. Shape (len(SUB), frames)."""
    P = np.abs(stft(mono_seg)) ** 2
    k = keep_seg[np.clip(np.arange(P.shape[1]) * H, 0, len(mono_seg) - 1)].astype(float)
    box = np.ones(2 * (20 * FRAME // H) + 1)
    mid = np.convolve(P[MID].sum(0) * k, box, mode="same") + 1e-20
    return np.stack([np.convolve(P[band(*b)].sum(0) * k, box, mode="same") / mid for b in CFG["sub"]])


def shape_fill(X, src, ratios, offset_db):
    """Scale `src` (complex STFT with content only in the fill span) per sub-band per frame so that
    existing + added power reaches the target; band gains are interpolated linearly across frequency between
    band centres (no steps at band edges). Returns the added STFT."""
    P = np.abs(X) ** 2
    mid = P[MID].sum(axis=0)
    sub = CFG["sub"]
    G = []
    for (lo, hi), r in zip(sub, ratios if np.ndim(ratios) == 1 else list(ratios)):
        m = band(lo, hi)
        have = P[m].sum(axis=0)
        want = mid * r * 10 ** (offset_db / 10)          # r: scalar (patch mode) or per-frame array (passage mode)
        deficit = np.maximum(want - have, 0.0)
        ps = (np.abs(src[m]) ** 2).sum(axis=0) + 1e-20
        g = np.sqrt(deficit / ps)
        G.append(np.convolve(g, [0.25, 0.5, 0.25], mode="same"))   # 3-hop smoothing, ~17 ms
    G = np.array(G)
    centres = np.array([(lo + hi) / 2 for lo, hi in sub])
    m = band(*CFG["span"]); idx = np.flatnonzero(m)
    out = np.zeros_like(X)
    for t in range(X.shape[1]):
        out[idx, t] = src[idx, t] * np.interp(FREQS[idx], centres, G[:, t])
    if CFG["wide"]:   # 1 kHz raised-cosine fade-in at the bottom of the span so the fill has no lower edge
        f = FREQS[idx]; lo = CFG["span"][0]
        out[idx] *= np.sin(np.pi / 2 * np.clip((f - lo) / 1000, 0, 1))[:, None] ** 2
    return out


def make_source(method, X, x):
    if method == "eq":
        S = np.zeros_like(X); m = band(*CFG["span"]); S[m] = X[m]; return S
    if method == "sbr":
        S = np.zeros_like(X)
        bin_hz = SR / N
        for dst_lo, dst_hi, shift_hz in CFG["patch"]:
            k0 = int(round(shift_hz / bin_hz / 4)) * 4          # multiple of 4 bins → phase advance k0*H/N is whole cycles
            m = band(dst_lo, dst_hi)
            idx = np.flatnonzero(m)
            S[idx] = X[idx - k0]
        return S
    if method == "noise":
        rng = np.random.default_rng(0)
        S = np.zeros_like(X); m = band(*CFG["span"])
        S[m] = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(m.sum(), X.shape[1])))
        return S
    if method == "exciter":
        sos = butter(4, [2500, 6000], btype="band", fs=SR, output="sos")
        b = sosfiltfilt(sos, x)
        b = b / (np.abs(b).max() + 1e-12)
        nl = np.abs(b) + np.tanh(3 * b) - b                      # even (rectifier) + odd (soft clip) harmonics
        E = stft(nl)
        S = np.zeros_like(X); m = band(*CFG["span"]); S[m] = E[m]
        return S
    if method == "hybrid":
        # HE-AAC-style: transposed patch + a noise floor, mixed per sub-band frame at equal power (beta = 0.35 noise)
        T = make_source("sbr", X, x); Z = make_source("noise", X, x)
        out = np.zeros_like(X)
        for lo, hi in CFG["sub"]:
            m = band(lo, hi)
            pt = np.sqrt((np.abs(T[m]) ** 2).mean(axis=0) + 1e-20); pz = np.sqrt((np.abs(Z[m]) ** 2).mean(axis=0))
            out[m] = np.sqrt(0.65) * T[m] / pt + np.sqrt(0.35) * Z[m] / pz
        return out
    raise ValueError(method)


def restore(y, regions_samples, method, offset_db, ctx_ratios_per_region, keep=None):
    out = y.copy()
    for (A, B), ratios in zip(regions_samples, ctx_ratios_per_region):
        M = int(0.25 * SR) if ratios is not None else 20 * FRAME
        lo, hi = max(0, A - M), min(len(y), B + M)
        w = np.zeros(hi - lo)
        a, b = A - lo, B - lo
        w[a:b] = 1.0
        r = min(RAMP, (b - a) // 2)
        w[a:a + r] = np.sin(np.linspace(0, np.pi / 2, r)) ** 2
        w[b - r:b] = np.cos(np.linspace(0, np.pi / 2, r)) ** 2
        if ratios is None:
            ratios = local_ratios(y[lo:hi].mean(axis=1), keep[lo:hi])
        for ch in range(y.shape[1]):
            x = y[lo:hi, ch]
            X = stft(x)
            add = istft(shape_fill(X, make_source(method, X, x), ratios, offset_db), len(x))
            out[lo:hi, ch] = x + add * w
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts")
    ap.add_argument("--method", default="sbr", choices=["eq", "sbr", "noise", "exciter", "hybrid"])
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--out", default=str(Path(__file__).parent))
    ap.add_argument("--passage", action="store_true", help="treat t0..t1 as ONE region: a continuous HF floor, not per-flag patches")
    ap.add_argument("--wide", action="store_true", help="fill 5-18 kHz with the context's tilt (see SUB_WIDE)")
    a = ap.parse_args()
    if a.wide:
        CFG.update(sub=SUB_WIDE, patch=PATCH_WIDE, span=(5000, 18000), wide=True)

    res = json.loads(Path(a.artifacts).read_text())
    src = Path(res["file"]) if Path(res["file"]).is_absolute() else ROOT / res["file"]
    y, sr = sf.read(str(src), always_2d=True, dtype="float64")
    assert sr == SR
    mono = y.mean(axis=1)
    regs = [r for r in res["regions"] if "hf_collapse" in r["types"] and a.t0 <= r["start_s"] < a.t1]
    spans = [(r["frames"][0] * FRAME, min(len(y), r["frames"][1] * FRAME)) for r in res["regions"] if "hf_collapse" in r["types"]]
    rs = [(r["frames"][0] * FRAME, min(len(y), r["frames"][1] * FRAME)) for r in regs]
    keep = None
    if a.passage:
        A, B = int(round(a.t0 * SR / FRAME)) * FRAME, min(len(y), int(round(a.t1 * SR / FRAME)) * FRAME)
        regs = [dict(start_s=round(A / SR, 4), end_s=round(B / SR, 4))]; rs = [(A, B)]
        keep = np.ones(len(y), bool)
        for s0, s1 in spans:
            keep[s0:s1] = False
        ratios = [None]
    else:
        ratios = [context_ratios(mono, A, B, spans) for A, B in rs]
    fixed = restore(y, rs, a.method, a.offset, ratios, keep)

    tag = ("passage_" if a.passage else "") + ("wide_" if a.wide else "") + f"{a.method}_{'p' if a.offset >= 0 else 'm'}{abs(a.offset):g}"
    stem = src.parent.name + "__" + src.stem
    od = Path(a.out) / stem; od.mkdir(parents=True, exist_ok=True)
    rows = []
    for (A, B), r in zip(rs, regs):
        ctx = np.concatenate([y[max(0, A - 20 * FRAME):A], y[B:B + 20 * FRAME]])
        if len(ctx) < FRAME:          # whole-file pass: no outside context, compare with the original file itself
            ctx = y
        target = hf_mid_db(ctx)
        rows.append(dict(start_s=r["start_s"], end_s=r["end_s"], target=round(target, 2),
                         gap_before=round(hf_mid_db(y[A:B]) - target, 2), gap_after=round(hf_mid_db(fixed[A:B]) - target, 2),
                         added_rms_db=round(20 * np.log10(np.sqrt(np.mean((fixed[A:B] - y[A:B]) ** 2)) + 1e-12), 1)))
    mask = np.ones(len(y), bool)
    for A, B in rs:
        mask[A:B] = False
    outside_maxdiff = float(np.abs(fixed[mask] - y[mask]).max()) if mask.any() else 0.0
    sf.write(od / f"{tag}_full.wav", fixed.astype(np.float32), SR, subtype="FLOAT")
    t0 = max(0, int(min(r["start_s"] for r in regs) * SR) - SR); t1 = min(len(y), int(max(r["end_s"] for r in regs) * SR) + SR)
    sf.write(od / f"{tag}_snip.wav", fixed[t0:t1].astype(np.float32), SR, subtype="FLOAT")
    if not (od / "orig_snip.wav").exists():
        sf.write(od / "orig_snip.wav", y[t0:t1].astype(np.float32), SR, subtype="FLOAT")
    rep = dict(method=a.method, offset_db=a.offset, regions=rows, outside_region_max_abs_diff=outside_maxdiff,
               snip_s=[round(t0 / SR, 3), round(t1 / SR, 3)])
    (od / f"{tag}.json").write_text(json.dumps(rep, indent=1))
    gb = np.mean([abs(r["gap_before"]) for r in rows]); ga = np.mean([abs(r["gap_after"]) for r in rows])
    print(f"{tag:12s} regions {len(rows)}  mean |gap| {gb:5.1f} -> {ga:5.1f} dB   outside max diff {outside_maxdiff:.1e}")


if __name__ == "__main__":
    main()
