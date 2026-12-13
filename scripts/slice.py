#!/usr/bin/env python3
"""Slice long recordings into training clips: silence-aware, loudness-normalized, 44.1 kHz stereo WAV.

How it works (plain English):
  1. Load the file, resample to 44.1 kHz, make it stereo (mono gets copied to both sides).
  2. Find where the playing is: anything quieter than --top-db below the loudest part counts as silence.
  3. Group phrases into clips between --min-len and --max-len seconds, cutting only in silences
     whenever possible. A phrase longer than --max-len is cut at its quietest moment.
  4. Add a little pre/post-roll, fade the edges (10 ms) so there are no clicks.
  5. Normalize each clip to --lufs (integrated loudness), but never let the true peak pass --peak-dbtp.
  6. Write <source>_<NNN>.wav plus a manifest CSV (source, start, end, gain) so every clip can be
     traced back to its source file (provenance).

Usage:
  python scripts/slice.py data/raw/bsn_20261212_B2_t01.wav --out data/clips
  python scripts/slice.py data/raw --out data/clips --caption-stubs
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100


def load(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), always_2d=True, dtype="float32")
    if sr != SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g, axis=0).astype(np.float32)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    elif y.shape[1] > 2:
        y = y[:, :2]
    return y


def find_phrases(y: np.ndarray, top_db: float, min_gap: float) -> list[tuple[int, int]]:
    import librosa
    mono = y.mean(axis=1)
    iv = librosa.effects.split(mono, top_db=top_db, frame_length=2048, hop_length=512)
    merged: list[list[int]] = []
    for s, e in iv:
        if merged and s - merged[-1][1] < min_gap * SR:
            merged[-1][1] = e
        else:
            merged.append([int(s), int(e)])
    return [(s, e) for s, e in merged]


def quietest_cut(y: np.ndarray, start: int, end: int) -> int:
    """Index of the quietest 50 ms window in [start, end)."""
    w = int(0.05 * SR)
    mono = np.abs(y[start:end].mean(axis=1))
    if len(mono) <= w:
        return (start + end) // 2
    energy = np.convolve(mono, np.ones(w) / w, mode="valid")
    return start + int(np.argmin(energy)) + w // 2


def plan_clips(y, phrases, min_len, max_len):
    mn, mx = int(min_len * SR), int(max_len * SR)
    # split any over-long phrase at its quietest points (search the middle 50% of each window)
    # each piece: (start, end, start_is_forced_cut, end_is_forced_cut)
    pieces = []
    for s, e in phrases:
        forced_start = False
        while e - s > mx:
            cut = quietest_cut(y, s + mx // 4, s + mx)
            pieces.append((s, cut, forced_start, True))
            s, forced_start = cut, True
        pieces.append((s, e, forced_start, False))
    clips, cur = [], None
    for s, e, fs, fe in pieces:
        if cur is None:
            cur = [s, e, fs, fe]
        elif e - cur[0] <= mx and not cur[3]:
            cur[1], cur[3] = e, fe  # extend across a real silence (never across a forced cut)
        else:
            clips.append(tuple(cur))
            cur = [s, e, fs, fe]
    if cur:
        clips.append(tuple(cur))
    return [c for c in clips if c[1] - c[0] >= mn]


def normalize(clip: np.ndarray, lufs: float, peak_dbtp: float):
    import pyloudnorm as pyln
    from scipy.signal import resample_poly
    meter = pyln.Meter(SR)
    try:
        cur = meter.integrated_loudness(clip)
    except Exception:
        cur = float("nan")
    gain_db = (lufs - cur) if np.isfinite(cur) else 0.0
    out = clip * 10 ** (gain_db / 20)
    tp = float(np.max(np.abs(resample_poly(out, 4, 1, axis=0))))
    ceiling = 10 ** (peak_dbtp / 20)
    if tp > ceiling:
        red = ceiling / tp
        out *= red
        gain_db += 20 * np.log10(red)
    return out, cur, gain_db


def fade(clip: np.ndarray, ms: float = 10) -> np.ndarray:
    n = min(int(ms / 1000 * SR), len(clip) // 2)
    ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    clip[:n] *= ramp
    clip[-n:] *= ramp[::-1]
    return clip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="audio files or folders")
    ap.add_argument("--out", default="data/clips")
    ap.add_argument("--min-len", type=float, default=5.0, help="shortest clip, seconds")
    ap.add_argument("--max-len", type=float, default=30.0, help="longest clip, seconds")
    ap.add_argument("--top-db", type=float, default=40.0, help="below loudest by this much = silence")
    ap.add_argument("--min-gap", type=float, default=0.35, help="gaps shorter than this don't split phrases")
    ap.add_argument("--pad", type=float, default=0.15, help="pre/post-roll seconds")
    ap.add_argument("--lufs", type=float, default=-20.0, help="target integrated loudness per clip")
    ap.add_argument("--peak-dbtp", type=float, default=-1.0, help="true-peak ceiling")
    ap.add_argument("--subtype", default="PCM_24", help="PCM_16 or PCM_24")
    ap.add_argument("--caption-stubs", action="store_true",
                    help="also write <clip>.txt containing TODO (build_zip refuses TODO captions)")
    args = ap.parse_args()

    files = []
    for p in map(Path, args.inputs):
        files += sorted(q for q in p.rglob("*") if q.suffix.lower() in (".wav", ".aif", ".aiff", ".flac")) if p.is_dir() else [p]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    new = not manifest.exists()
    total = 0
    with open(manifest, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["clip", "source", "start_s", "end_s", "dur_s", "lufs_before", "gain_db"])
        for f in files:
            y = load(f)
            phrases = find_phrases(y, args.top_db, args.min_gap)
            clips = plan_clips(y, phrases, args.min_len, args.max_len)
            pad = int(args.pad * SR)
            for i, (s, e, fs, fe) in enumerate(clips, 1):
                # pad only at natural silences; at forced mid-phrase cuts, pad would overlap the neighbour
                s2 = s if fs else max(0, s - pad)
                e2 = e if fe else min(len(y), e + pad)
                clip = fade(y[s2:e2].copy())
                clip, before, gain = normalize(clip, args.lufs, args.peak_dbtp)
                name = f"{f.stem}_{i:03d}.wav"
                sf.write(str(out / name), clip, SR, subtype=args.subtype)
                if args.caption_stubs and not (out / name).with_suffix(".txt").exists():
                    (out / name).with_suffix(".txt").write_text("TODO\n")
                w.writerow([name, str(f), round(s2 / SR, 3), round(e2 / SR, 3), round((e2 - s2) / SR, 3),
                            round(before, 2) if np.isfinite(before) else "", round(gain, 2)])
                total += 1
            print(f"{f.name}: {len(phrases)} phrases -> {len(clips)} clips")
    print(f"wrote {total} clips to {out} (manifest: {manifest})")


if __name__ == "__main__":
    main()
