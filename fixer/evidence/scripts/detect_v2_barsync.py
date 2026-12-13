#!/usr/bin/env python3
"""Groove-aware hf_collapse. A frame is flagged only if it is dark against BOTH
  (1) the v1 rule: HF/mid ratio ≥9 dB and 3 robust SD below the ±20-frame rolling median, AND
  (2) a bar-synchronous baseline: ≥9 dB below the median HF/mid ratio at the SAME position in the 4 bars before
      and 4 bars after (bar = 4 × median beat period from librosa's beat tracker, prompt BPM as the start tempo).
Rule (2) removes the gaps between hits that recur every beat/bar (groove), which v1 flags in human masters too.

Usage:
  .venv/bin/python fixer/evidence/scripts/detect_v2_barsync.py --sa3        # SA3 originals in audit/outputs
  .venv/bin/python fixer/evidence/scripts/detect_v2_barsync.py FILE [FILE...] # any audio (librosa load)
Writes fixer/evidence/data/v2_<set>.json (events with file, time, depths) for the ear-test list.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer/evidence/scripts"))
from collapse_census import frame_features, events_of, SR, FRAME  # noqa: E402

ORIG_MODES = {"t2a", "t2a-intro", "t2a-outro", "t2a-variable-length", "audio-to-audio"}
H = 256                       # fine hop
SUB = FRAME // H              # 16 fine hops per latent frame


def fine_ratio_4096(mono):
    S = np.abs(librosa.stft(mono, n_fft=4096, hop_length=H, center=True)) ** 2 + 1e-12
    f = librosa.fft_frequencies(sr=SR, n_fft=4096)
    hf = S[(f >= 10000) & (f < 16000)].sum(0); mid = S[(f >= 1000) & (f < 5000)].sum(0)
    return hf, mid


def analyse(y: np.ndarray, bpm: float | None, bars: int = 4, th: float = 9.0):
    F = frame_features(y); n = F["n_lat"]
    hf, mid = fine_ratio_4096(F["mono"])
    _, bt = librosa.beat.beat_track(y=F["mono"], sr=SR, hop_length=512, start_bpm=float(bpm or 120), units="samples")
    beat = float(np.median(np.diff(bt))) if len(bt) > 8 else SR * 60 / float(bpm or 120)
    bar_h = 4 * beat / H                     # bar period in fine hops (float)

    def win_db(c0):                          # HF/mid ratio over one latent-frame window starting at fine hop c0
        c0 = int(round(c0))
        if c0 < 0 or c0 + SUB > len(hf):
            return np.nan
        return 10 * np.log10(hf[c0:c0 + SUB].mean() / mid[c0:c0 + SUB].mean())

    v2 = np.zeros(n, bool); base = np.full(n, np.nan)
    for i in np.flatnonzero(F["flag"]):
        v = win_db(i * SUB)
        ref = [win_db(i * SUB + k * bar_h) for k in list(range(-bars, 0)) + list(range(1, bars + 1))]
        ref = [r for r in ref if np.isfinite(r)]
        if len(ref) >= 3:
            base[i] = np.median(ref)
            v2[i] = v < base[i] - th
    ev1 = events_of(F["flag"]); ev2 = events_of(v2)
    return F, ev1, ev2, base, beat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--sa3", action="store_true")
    a = ap.parse_args()
    items = []
    if a.sa3:
        for p in sorted((ROOT / "audit/outputs").rglob("*.wav")):
            side = p.with_suffix(".json")
            if "_fixed" in p.name or "_source_stem" in p.name or not side.exists():
                continue
            s = json.loads(side.read_text())
            if s.get("mode") in ORIG_MODES:
                items.append((p, (s.get("spec") or {}).get("bpm"), "sf"))
        tag = "sa3"
    else:
        items = [(Path(f), None, "lr") for f in a.files]; tag = "human"
    rows, mins, n1, n2, files1, files2 = [], 0.0, 0, 0, 0, 0
    for p, bpm, how in items:
        y = sf.read(str(p), always_2d=True, dtype="float32")[0] if how == "sf" else np.atleast_2d(librosa.load(str(p), sr=SR, mono=False)[0]).T
        F, ev1, ev2, base, beat = analyse(y, bpm)
        mins += len(y) / SR / 60; n1 += len(ev1); n2 += len(ev2); files1 += bool(ev1); files2 += bool(ev2)
        for s, e in ev2:
            rows.append(dict(file=str(p), start_s=round(s * FRAME / SR, 3), frames=e - s,
                             v1_depth_db=round(float(np.min(F["ratio"][s:e] - F["r_med"][s:e])), 1),
                             barsync_depth_db=round(float(np.nanmin(F["ratio"][s:e] - base[s:e])), 1)))
        print(f"{p.parent.name[:14]}/{p.name[:40]:40s} {len(y)/SR:6.1f}s  beat {60*SR/beat:5.1f} BPM  v1 {len(ev1):3d}  v2 {len(ev2):3d}", file=sys.stderr)
    out = ROOT / f"fixer/evidence/data/v2_{tag}.json"
    out.write_text(json.dumps(rows, indent=0))
    print(f"{tag}: {len(items)} files, {mins:.1f} min | v1 events {n1} ({n1/mins:.2f}/min, {files1} files) | "
          f"v2 bar-sync events {n2} ({n2/mins:.2f}/min, {files2} files) | multi-frame v2 events {sum(r['frames']>1 for r in rows)}")


if __name__ == "__main__":
    main()
