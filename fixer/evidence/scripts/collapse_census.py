#!/usr/bin/env python3
"""Census of hf_collapse events across the SA3 field audit: what they look like and what they correlate with.

Replicates fixer/detect.py's hf_collapse flag exactly (same STFT, bands, ±20-frame rolling median/MAD, thresholds)
and adds, per event (a run of flagged latent frames, gap ≤1 merged):
  - length (frames), position (absolute s, fraction of file), depth (ratio − local median)
  - how much the mids (1–5 kHz), the total level and the HF band (10–16 kHz) moved vs the event's context
  - fine-band spectrum of the event vs its context (−> average "collapse transfer function")
  - beat phase of the event onset (librosa beat track, prompt BPM as start_bpm)
  - sub-frame onset phase within the 4096-sample latent grid (HF/mid envelope at hop 256)
  - distance to SAME-L chunked-decode seams (chunk 128, overlap 8 -> seams at frames 136+128k)
  - whether the source file clips (16-bit stock writer) near the event
Also per file: prompt, brief, seed, mode, duration, flagged frames, rates.

Usage: .venv/bin/python fixer/evidence/scripts/collapse_census.py  [--out fixer/evidence/data]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer"))
import detect  # noqa: E402

SR, FRAME, HOP, NFFT, K = detect.SR, detect.FRAME, detect.HOP, detect.NFFT, detect.CONTEXT
EDGES = np.array([0, 250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000,
                  13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 22050])


def frame_features(y: np.ndarray):
    mono = y.mean(axis=1).astype(np.float32)
    n_lat = int(math.ceil(len(mono) / FRAME))
    S = np.abs(librosa.stft(mono, n_fft=NFFT, hop_length=HOP, center=True)) ** 2 + 1e-12
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    hp = FRAME // HOP

    def per_frame(v):
        v = v[: n_lat * hp] if len(v) >= n_lat * hp else np.pad(v, (0, n_lat * hp - len(v)), mode="edge")
        return v.reshape(n_lat, hp).mean(axis=1)

    db = lambda p: 10 * np.log10(p)
    bm = detect.band_mask
    e_tot = per_frame(db(S.sum(0)))
    e_hf = per_frame(db(S[bm(freqs, 10000, 16000)].sum(0)))
    e_mid = per_frame(db(S[bm(freqs, 1000, 5000)].sum(0)))
    bands = np.stack([per_frame(db(S[bm(freqs, EDGES[i], EDGES[i + 1])].sum(0))) for i in range(len(EDGES) - 1)], 1)
    active = e_tot > (np.median(e_tot) + detect.TH["silence_rel_db"])
    mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-6
    ratio = e_hf - e_mid
    r_med, r_sd = detect.rolling(ratio, K, np.median), detect.rolling(ratio, K, mad)
    flag = active & (ratio < r_med - detect.TH["hf_drop_db"]) & (detect.robust_z(ratio, r_med, r_sd) < -detect.TH["hf_drop_z"])
    return dict(mono=mono, n_lat=n_lat, e_tot=e_tot, e_hf=e_hf, e_mid=e_mid, bands=bands, ratio=ratio,
                r_med=r_med, flag=flag, active=active)


def fine_ratio(mono: np.ndarray):
    """HF/mid ratio at hop 256 (n_fft 1024) for sub-frame onset timing."""
    S = np.abs(librosa.stft(mono, n_fft=1024, hop_length=256, center=True)) ** 2 + 1e-12
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    hf = S[(f >= 10000) & (f < 16000)].sum(0); mid = S[(f >= 1000) & (f < 5000)].sum(0)
    return 10 * np.log10(hf / mid)


def events_of(flag: np.ndarray):
    idx = np.flatnonzero(flag)
    ev = []
    for i in idx:
        if ev and i - ev[-1][1] <= 2:
            ev[-1][1] = int(i)
        else:
            ev.append([int(i), int(i)])
    return [(a, b + 1) for a, b in ev]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "fixer/evidence/data"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in (ROOT / "audit/outputs").rglob("*.wav") if "_fixed" not in p.name)
    per_file, events = [], []
    spec_ev, spec_ctx = [], []
    for p in files:
        side_p = p.with_suffix(".json")
        side = json.loads(side_p.read_text()) if side_p.exists() else {}
        y, sr = sf.read(str(p), always_2d=True, dtype="float32")
        assert sr == SR
        F = frame_features(y)
        n = F["n_lat"]
        ev = events_of(F["flag"])
        dur = len(F["mono"]) / SR
        bpm = (side.get("spec") or {}).get("bpm")
        beats = None
        if ev and bpm:
            _, bt = librosa.beat.beat_track(y=F["mono"], sr=SR, hop_length=512, start_bpm=float(bpm), units="samples")
            beats = bt if len(bt) > 4 else None
        fr = fine_ratio(F["mono"]) if ev else None
        hot = (np.abs(y) >= 0.999).any(axis=1)
        clip_frames = np.zeros(n, bool)
        if hot.any():
            clip_frames[np.minimum(np.flatnonzero(hot) // FRAME, n - 1)] = True
        T_lat_total = math.ceil((dur + 6.0) * SR / FRAME)  # MLX allocates duration + 6 s of latent
        seams = np.arange(136, T_lat_total, 128) if T_lat_total > 144 else np.array([])
        for (s, e) in ev:
            ctx = np.r_[np.arange(max(0, s - K), s), np.arange(e, min(n, e + K))]
            ctx = ctx[~F["flag"][ctx] & F["active"][ctx]]
            if len(ctx) < 5:
                continue
            d = lambda v: float(np.mean(v[s:e]) - np.median(v[ctx]))
            rec = dict(file=str(p.relative_to(ROOT)), brief=p.parent.name, mode=side.get("mode"), seed=side.get("seed"),
                       duration=round(dur, 2), start_s=round(s * FRAME / SR, 3), frames=e - s,
                       rel_pos=round(s * FRAME / SR / dur, 4),
                       depth_db=round(float(np.min(F["ratio"][s:e] - F["r_med"][s:e])), 2),
                       d_hf=round(d(F["e_hf"]), 2), d_mid=round(d(F["e_mid"]), 2), d_tot=round(d(F["e_tot"]), 2),
                       clip_near=bool(clip_frames[max(0, s - K):min(n, e + K)].any()),
                       seam_dist=int(np.min(np.abs(seams - s))) if len(seams) else None)
            # sub-frame onset: first hop-256 index inside [s-1, s+1] frames where fine ratio drops below midpoint
            if fr is not None:
                lo, hi = max(0, (s - 1) * 16), min(len(fr), (s + 2) * 16)
                ctx_lvl = np.median(F["ratio"][ctx]); ev_lvl = float(np.min(F["ratio"][s:e]))
                mid = (ctx_lvl + ev_lvl) / 2
                seg = fr[lo:hi]
                below = np.flatnonzero(seg < mid)
                if len(below):
                    onset_sample = (lo + below[0]) * 256
                    rec["onset_phase_in_latent"] = round((onset_sample % FRAME) / FRAME, 3)
                    if beats is not None:
                        k = np.searchsorted(beats, onset_sample)
                        if 0 < k < len(beats):
                            per = beats[k] - beats[k - 1]
                            rec["beat_phase"] = round(float((onset_sample - beats[k - 1]) / per), 3)
            events.append(rec)
            spec_ev.append(F["bands"][s:e].mean(0)); spec_ctx.append(np.median(F["bands"][ctx], 0))
        per_file.append(dict(file=str(p.relative_to(ROOT)), brief=p.parent.name, mode=side.get("mode"),
                             prompt=side.get("prompt"), seed=side.get("seed"), duration=round(dur, 2),
                             frames=n, active_frames=int(F["active"].sum()), collapse_frames=int(F["flag"].sum()),
                             events=len(ev), clipped_samples=int(hot.sum()),
                             hf_mid_median_db=round(float(np.median(F["ratio"][F["active"]])), 2),
                             hf_mid_p10_db=round(float(np.percentile(F["ratio"][F["active"]], 10)), 2),
                             ratio_curve=F["ratio"].round(2).tolist(), tot_curve=F["e_tot"].round(2).tolist()))
        print(f"{p.parent.name}/{p.name:32s} dur {dur:6.1f}  events {len(ev):3d}  frames {int(F['flag'].sum()):4d}", flush=True)
    np.save(out / "spec_ev.npy", np.array(spec_ev)); np.save(out / "spec_ctx.npy", np.array(spec_ctx))
    (out / "events.json").write_text(json.dumps(events, indent=0))
    (out / "per_file.json").write_text(json.dumps(per_file))
    print("events", len(events), "files", len(per_file))


if __name__ == "__main__":
    main()
