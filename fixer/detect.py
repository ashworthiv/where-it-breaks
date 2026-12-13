#!/usr/bin/env python3
"""Artifact finder for Stable Audio 3 output. Flags regions that are likely to sound broken, and snaps
them to SA3's latent grid (4096 samples ≈ 92.9 ms at 44.1 kHz) so they can be regenerated with inpainting.

Nothing here judges how anything *sounds*. Every detector is a heuristic with its thresholds written into
the output, so a listener can argue with it. Detectors (all LOCAL: each frame is compared with the music
around it, a rolling median over ±CONTEXT frames, so a dark song is not "collapsed" everywhere):

  hf_collapse   the top end (10–16 kHz) drops far below its local level relative to the mids (1–5 kHz)
  hiss_burst    the 6–16 kHz band gets noisier (spectral flatness up) and louder than its local level
  glitch        a spectral-flux spike far above the local norm (sudden broadband change)
  smear         an onset whose attack (10→90 % of peak) is much slower than this file's typical attack
  clip          runs of samples at full scale

Usage:
  python fixer/detect.py FILE.wav [--out DIR] [--png]
  python fixer/detect.py audit/outputs --out fixer/runs/scan --png      # every *.wav below (skips *_fixed*)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

SR = 44100
FRAME = 4096                    # SA3 latent frame (samples)
HOP = 1024                      # 4 analysis hops per latent frame
NFFT = 4096
CONTEXT = 20                    # ±20 latent frames ≈ ±1.9 s rolling baseline
TH = dict(
    silence_rel_db=-25.0,       # frames quieter than file median −25 dB are ignored (fades, gaps)
    hf_drop_db=9.0,             # hf_collapse: HF-vs-mid ratio this far below local median …
    hf_drop_z=3.0,              # … and this many robust SDs below
    hiss_flat_z=3.0,            # hiss_burst: flatness robust z above …
    hiss_level_db=6.0,          # … and HF level this far above local median
    glitch_flux_z=7.0,          # glitch: flux robust z above
    smear_ratio=2.5,            # smear: attack slower than this × the file's median attack …
    smear_min_ms=25.0,          # … and longer than this
    clip_level=0.999, clip_run=3,
    merge_gap=1, pad=1, min_frames=3,
)


def robust_z(x: np.ndarray, med: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (x - med) / np.maximum(scale, 1e-6)


def rolling(x: np.ndarray, k: int, fn) -> np.ndarray:
    out = np.empty_like(x)
    for i in range(len(x)):
        lo, hi = max(0, i - k), min(len(x), i + k + 1)
        out[i] = fn(x[lo:hi])
    return out


def band_mask(freqs, lo, hi):
    return (freqs >= lo) & (freqs < hi)


def analyse(path: Path) -> dict:
    y, sr = sf.read(str(path), always_2d=True)
    if sr != SR:
        y = librosa.resample(y.T, orig_sr=sr, target_sr=SR).T
    mono = y.mean(axis=1).astype(np.float32)
    n_lat = int(math.ceil(len(mono) / FRAME))

    S = np.abs(librosa.stft(mono, n_fft=NFFT, hop_length=HOP, center=True)) ** 2 + 1e-12
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    hops_per = FRAME // HOP

    def per_frame(v):  # hop-level → latent-frame mean
        v = v[: n_lat * hops_per] if len(v) >= n_lat * hops_per else np.pad(v, (0, n_lat * hops_per - len(v)), mode="edge")
        return v.reshape(n_lat, hops_per).mean(axis=1)

    db = lambda p: 10 * np.log10(p)
    e_tot = per_frame(db(S.sum(axis=0)))
    e_hf = per_frame(db(S[band_mask(freqs, 10000, 16000)].sum(axis=0)))
    e_mid = per_frame(db(S[band_mask(freqs, 1000, 5000)].sum(axis=0)))
    hb = S[band_mask(freqs, 6000, 16000)]
    flat = per_frame(np.exp(np.mean(np.log(hb), axis=0)) / np.mean(hb, axis=0))
    flux_hop = np.r_[0, np.maximum(np.diff(np.log(S + 1e-12), axis=1), 0).mean(axis=0)]
    flux = per_frame(flux_hop)

    active = e_tot > (np.median(e_tot) + TH["silence_rel_db"])
    mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-6

    ratio = e_hf - e_mid
    r_med, r_sd = rolling(ratio, CONTEXT, np.median), rolling(ratio, CONTEXT, mad)
    hf_med = rolling(e_hf, CONTEXT, np.median)
    f_med, f_sd = rolling(flat, CONTEXT, np.median), rolling(flat, CONTEXT, mad)
    x_med, x_sd = rolling(flux, CONTEXT, np.median), rolling(flux, CONTEXT, mad)

    flags: dict[str, np.ndarray] = {}
    flags["hf_collapse"] = active & (ratio < r_med - TH["hf_drop_db"]) & (robust_z(ratio, r_med, r_sd) < -TH["hf_drop_z"])
    flags["hiss_burst"] = active & (robust_z(flat, f_med, f_sd) > TH["hiss_flat_z"]) & (e_hf > hf_med + TH["hiss_level_db"])
    flags["glitch"] = active & (robust_z(flux, x_med, x_sd) > TH["glitch_flux_z"])

    # smear: attack time per onset on a 1 ms RMS envelope
    env = np.sqrt(np.convolve(mono ** 2, np.ones(44) / 44, mode="same"))
    onsets = librosa.onset.onset_detect(y=mono, sr=SR, hop_length=256, units="samples", backtrack=True)
    attacks = []
    for o in onsets:
        seg = env[o: o + int(0.08 * SR)]
        if len(seg) < 10 or seg.max() < 1e-3:
            continue
        pk = int(np.argmax(seg)); p = seg[pk]
        a10 = np.argmax(seg[: pk + 1] >= 0.1 * p); a90 = np.argmax(seg[: pk + 1] >= 0.9 * p)
        attacks.append((o, (a90 - a10) / SR * 1000))
    smear = np.zeros(n_lat, bool)
    med_attack = float(np.median([a for _, a in attacks])) if attacks else float("nan")
    for o, a in attacks:
        if a > max(TH["smear_min_ms"], TH["smear_ratio"] * med_attack):
            smear[min(n_lat - 1, o // FRAME)] = True
    flags["smear"] = smear & active

    clip = np.zeros(n_lat, bool)
    hot = (np.abs(y) >= TH["clip_level"]).any(axis=1)
    run = 0
    for i, h in enumerate(hot):
        run = run + 1 if h else 0
        if run >= TH["clip_run"]:
            clip[min(n_lat - 1, i // FRAME)] = True
    flags["clip"] = clip

    # merge flagged frames into regions, pad for context, snap to latent boundaries
    # clipping is a gain problem (the decoder's raw output exceeds full scale), not a regeneration target:
    # report it separately and fix it by gain-staging before export.
    regen_types = [k for k in flags if k != "clip"]
    any_flag = np.zeros(n_lat, bool)
    for k in regen_types:
        any_flag |= flags[k]
    idx = np.flatnonzero(any_flag)
    groups: list[list[int]] = []
    for i in idx:
        if groups and i - groups[-1][-1] <= TH["merge_gap"] + 1:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    regions = []
    for g in groups:
        a = max(0, g[0] - TH["pad"]); b = min(n_lat, g[-1] + 1 + TH["pad"])
        while b - a < TH["min_frames"]:
            a = max(0, a - 1); b = min(n_lat, b + 1)
            if a == 0 and b == n_lat:
                break
        types = sorted({k for k in regen_types if flags[k][g[0]: g[-1] + 1].any()})
        regions.append(dict(
            frames=[a, b], start_s=round(a * FRAME / SR, 4), end_s=round(b * FRAME / SR, 4),
            flagged_frames=len(g), types=types,
            hf_ratio_dev_db=round(float(np.min(ratio[g] - r_med[g])), 2),
            flat_z=round(float(np.max(robust_z(flat[g], f_med[g], f_sd[g]))), 2),
            flux_z=round(float(np.max(robust_z(flux[g], x_med[g], x_sd[g]))), 2),
        ))

    return dict(
        file=str(path), sr=SR, latent_frame_samples=FRAME, latent_frames=n_lat,
        duration_s=round(len(mono) / SR, 3), thresholds=TH, context_frames=CONTEXT,
        median_attack_ms=round(med_attack, 2) if not math.isnan(med_attack) else None,
        frames_flagged={k: int(v.sum()) for k, v in flags.items()},
        clipping=dict(frames=int(flags["clip"].sum()), clipped_samples=int(hot.sum()), sample_peak=round(float(np.abs(y).max()), 4),
                      fix="gain-stage before export (render to float and normalise); regeneration does not fix clipping"),
        regions=regions,
        curves=dict(hf_ratio_db=ratio.round(2).tolist(), hf_ratio_local_med=r_med.round(2).tolist(),
                    flatness=flat.round(4).tolist(), flux=flux.round(4).tolist(), level_db=e_tot.round(2).tolist()),
        note="Heuristic flags. A region is a candidate for listening and regeneration, not proof of an artifact.",
    )


COLORS = dict(hf_collapse="#e8a0c8", hiss_burst="#f0b45a", glitch="#f08c7a", smear="#86c9e8", clip="#ffffff")


def plot(res: dict, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y, _ = sf.read(res["file"], always_2d=True)
    mono = y.mean(axis=1)
    fig, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    Sdb = librosa.amplitude_to_db(np.abs(librosa.stft(mono, n_fft=2048, hop_length=512)), ref=np.max)
    librosa.display.specshow(Sdb, sr=SR, hop_length=512, x_axis="time", y_axis="linear", ax=ax[0], cmap="magma")
    t = np.arange(res["latent_frames"]) * FRAME / SR
    ax[1].plot(t, res["curves"]["hf_ratio_db"], lw=1, label="HF/mid ratio (dB)")
    ax[1].plot(t, res["curves"]["hf_ratio_local_med"], lw=1, ls="--", label="local median")
    for r in res["regions"]:
        for a in ax:
            a.axvspan(r["start_s"], r["end_s"], color=COLORS.get(r["types"][0], "w"), alpha=.25)
        ax[0].text(r["start_s"], SR / 2 * .95, ",".join(r["types"]), color="w", fontsize=7, va="top")
    ax[1].legend(loc="lower left", fontsize=7)
    ax[0].set_title(f"{Path(res['file']).name}: {len(res['regions'])} flagged regions (heuristic)")
    fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="fixer/runs/scan")
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = []
    for i in a.inputs:
        p = Path(i)
        files += sorted(q for q in p.rglob("*.wav") if "_fixed" not in q.name) if p.is_dir() else [p]
    summary = []
    for f in files:
        res = analyse(f)
        stem = f.parent.name + "__" + f.stem
        (out / f"{stem}.artifacts.json").write_text(json.dumps(res, indent=1))
        if a.png:
            import librosa.display  # noqa: F401
            plot(res, out / f"{stem}.png")
        summary.append(dict(file=str(f), duration_s=res["duration_s"], regions=len(res["regions"]),
                            flagged_s=round(sum(r["end_s"] - r["start_s"] for r in res["regions"]), 2), **res["frames_flagged"]))
        print(f"{stem:60s} regions {len(res['regions']):3d}  {res['frames_flagged']}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
