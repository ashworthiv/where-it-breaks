#!/usr/bin/env python3
"""Objective metrics for generated audio. Nothing here judges how anything *sounds*.

For each WAV (with an optional same-basename .json sidecar) it measures:
  - duration vs requested duration
  - estimated BPM vs prompted BPM (half/double-time counted as a separate "octave match")
  - estimated key vs prompted key (Krumhansl-Schmuckler on chroma; also flags relative/parallel)
  - integrated loudness (ITU-R BS.1770 via pyloudnorm), true peak (4x oversampled), approx. LRA
  - tail: energy in the last 500 ms vs the body -> "ends" / "fades" / "cut off" (heuristic)
  - loop seam: level jump, spectral similarity and sample jump between end and start
  - hit check: onset strength near requested hit times (sidecar spec.hits)

Usage:
  python scripts/analyze.py audit/outputs            # every .wav below, writes analysis.json next to each
  python scripts/analyze.py file.wav --spec '{"bpm":120,"key":"A major"}'
  python scripts/analyze.py audit/outputs --csv audit/metrics.csv

Sidecar fields read: duration (requested seconds), spec.bpm, spec.key, spec.hits [seconds],
spec.loop (bool), spec.lufs_target, spec.true_peak_max.

Every threshold below is a heuristic and is written into the output so it can be argued with.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

THRESHOLDS = {
    "bpm_tolerance_pct": 3.0,          # within 3% of prompted tempo = match
    "duration_tolerance_s": 0.05,      # 50 ms
    "tail_window_s": 0.5,
    "tail_silent_db": -50.0,           # last 500 ms below -50 dBFS RMS -> it has ended / silent
    "tail_cutoff_rel_db": -6.0,        # last 500 ms within 6 dB of body RMS -> still playing (cut off)
    "tail_final_50ms_db": -35.0,       # final 50 ms louder than this -> not decayed at the very end
    "loop_level_jump_db": 3.0,         # RMS difference across the seam
    "loop_spectral_sim_min": 0.90,     # cosine similarity of mel spectra either side of the seam
    "hit_window_s": 0.25,              # look for an onset within +/-250 ms of a requested hit
    "hit_strength_ratio": 3.0,         # onset peak >= 3x the median onset strength = a clear hit
    "true_peak_broadcast_dbtp": -2.0,  # EBU R128 max true peak (-1 dBTP for streaming/podcast)
}

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
ENHARMONIC = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}
# Krumhansl-Kessler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def db(x: float, floor: float = -120.0) -> float:
    return float(20 * math.log10(x)) if x > 0 else floor


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def parse_key(k: str | None):
    if not k:
        return None
    parts = k.replace("♯", "#").replace("♭", "b").split()
    tonic = parts[0][0].upper() + parts[0][1:]
    tonic = ENHARMONIC.get(tonic, tonic)
    mode = "minor" if len(parts) > 1 and parts[1].lower().startswith("min") else "major"
    if tonic not in PITCHES:
        return None
    return PITCHES.index(tonic), mode


def key_name(idx: int, mode: str) -> str:
    return f"{PITCHES[idx]} {mode}"


def estimate_key(mono: np.ndarray, sr: int):
    import librosa
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
    prof = chroma.mean(axis=1)
    scores = []
    for i in range(12):
        for mode, p in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            r = np.corrcoef(prof, np.roll(p, i))[0, 1]
            scores.append((float(r), i, mode))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    return {
        "key_est": key_name(best[1], best[2]),
        "key_corr": round(best[0], 3),
        "key_margin": round(best[0] - second[0], 3),  # small margin = ambiguous estimate
        "key_runner_up": key_name(second[1], second[2]),
    }


def key_relation(est: str, want) -> str:
    e = parse_key(est)
    if not e or not want:
        return "n/a"
    (ei, em), (wi, wm) = e, want
    if ei == wi and em == wm:
        return "match"
    if em != wm:
        rel = (wi + 9) % 12 if wm == "major" else (wi + 3) % 12  # relative minor/major
        if ei == rel:
            return "relative"
        if ei == wi:
            return "parallel"
    if em == wm and (ei - wi) % 12 in (5, 7):
        return "fifth-related"
    return "mismatch"


def estimate_bpm(mono: np.ndarray, sr: int):
    import librosa
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    # tempo stability: spread of inter-beat intervals
    bt = librosa.frames_to_time(beats, sr=sr)
    ibi = np.diff(bt)
    stab = float(np.std(ibi) / np.mean(ibi)) if ibi.size > 2 else float("nan")
    return tempo, stab, onset_env


def bpm_relation(est: float, want: float | None) -> str:
    if not want or not est:
        return "n/a"
    tol = THRESHOLDS["bpm_tolerance_pct"] / 100
    if abs(est - want) / want <= tol:
        return "match"
    for f in (0.5, 2.0, 2 / 3, 1.5):
        if abs(est - want * f) / (want * f) <= tol:
            return f"octave-match(x{f:g})"
    return "mismatch"


def loudness(audio: np.ndarray, sr: int):
    import pyloudnorm as pyln
    from scipy.signal import resample_poly
    meter = pyln.Meter(sr)
    out = {}
    try:
        out["lufs_integrated"] = round(float(meter.integrated_loudness(audio)), 2)
    except Exception as e:  # too short (< 400 ms)
        out["lufs_integrated"] = None
        out["lufs_error"] = str(e)
    up = resample_poly(audio, 4, 1, axis=0)
    out["true_peak_dbtp"] = round(db(float(np.max(np.abs(up)))), 2)
    out["sample_peak_dbfs"] = round(db(float(np.max(np.abs(audio)))), 2)
    # hard-clipping: SA3 runtimes clip decoder output to [-1, 1] before writing 16-bit PCM
    clipped = np.abs(audio) >= 32766 / 32767
    out["clipped_samples"] = int(clipped.sum())
    out["clipped_pct"] = round(100 * float(clipped.mean()), 4)
    # approximate LRA: short-term (3 s window, 1 s hop) loudness, 10th..95th percentile, gated at -70 LUFS
    # and relative -20 LU (simplified EBU Tech 3342; label as approximate)
    win, hop = 3 * sr, sr
    st = []
    for s in range(0, max(1, len(audio) - win + 1), hop):
        seg = audio[s:s + win]
        if len(seg) < win:
            break
        try:
            v = meter.integrated_loudness(seg)
        except Exception:
            continue
        if v > -70:
            st.append(v)
    if len(st) >= 3:
        st = np.array(st)
        gate = 10 * np.log10(np.mean(10 ** (st / 10))) - 20
        st = st[st > gate]
        out["lra_approx_lu"] = round(float(np.percentile(st, 95) - np.percentile(st, 10)), 2)
    else:
        out["lra_approx_lu"] = None
    return out


def tail_analysis(mono: np.ndarray, sr: int):
    t = THRESHOLDS
    n = int(t["tail_window_s"] * sr)
    last = mono[-n:]
    body = mono[: max(n, len(mono) - n)]
    # body level = 90th percentile of 500 ms window RMS (ignores quiet intros)
    wins = [rms(body[i:i + n]) for i in range(0, max(1, len(body) - n), n)]
    body_db = db(float(np.percentile(wins, 90))) if wins else db(rms(body))
    last_db = db(rms(last))
    final50_db = db(rms(mono[-int(0.05 * sr):]))
    # slope over the last 3 s (dB per second) from 250 ms windows
    w = int(0.25 * sr)
    seg = mono[-min(len(mono), 3 * sr):]
    lv = [db(rms(seg[i:i + w])) for i in range(0, len(seg) - w + 1, w)]
    slope = float(np.polyfit(np.arange(len(lv)) * 0.25, lv, 1)[0]) if len(lv) >= 3 else float("nan")
    rel = last_db - body_db
    if last_db <= t["tail_silent_db"]:
        verdict = "ends (silent by end)"
    elif rel >= t["tail_cutoff_rel_db"] and final50_db > t["tail_final_50ms_db"]:
        verdict = "cut off (still at full level)"
    elif slope < -6 and final50_db <= t["tail_final_50ms_db"]:
        verdict = "fades/decays out"
    elif final50_db > t["tail_final_50ms_db"]:
        verdict = "cut off (audible at last sample)"
    else:
        verdict = "decays (low but not silent)"
    return {
        "tail_last500ms_db": round(last_db, 1),
        "tail_rel_to_body_db": round(rel, 1),
        "tail_final50ms_db": round(final50_db, 1),
        "tail_slope_db_per_s_last3s": round(slope, 2),
        "tail_verdict": verdict,
    }


def loop_seam(audio: np.ndarray, sr: int):
    import librosa
    n = int(0.5 * sr)
    mono = audio.mean(axis=1)
    end, start = mono[-n:], mono[:n]
    jump_db = db(rms(start)) - db(rms(end))
    def mel(x):
        m = librosa.feature.melspectrogram(y=x, sr=sr, n_mels=64)
        return np.log1p(m).mean(axis=1)
    a, b = mel(end), mel(start)
    sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    sample_jump = float(np.max(np.abs(audio[-1] - audio[0])))
    t = THRESHOLDS
    ok = abs(jump_db) <= t["loop_level_jump_db"] and sim >= t["loop_spectral_sim_min"] and sample_jump < 0.05
    return {
        "loop_level_jump_db": round(jump_db, 2),
        "loop_spectral_sim": round(sim, 3),
        "loop_sample_jump": round(sample_jump, 4),
        "loop_seam_ok_metric": bool(ok),
    }


def hit_check(onset_env: np.ndarray, sr: int, hits: list[float]):
    import librosa
    times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr)
    med = float(np.median(onset_env)) + 1e-9
    res = []
    for h in hits:
        win = np.abs(times - h) <= THRESHOLDS["hit_window_s"]
        if not win.any():
            res.append({"target_s": h, "found": False, "note": "outside file"})
            continue
        idx = np.argmax(np.where(win, onset_env, -1))
        ratio = float(onset_env[idx] / med)
        # strongest onset anywhere in the file, for context
        res.append({
            "target_s": h,
            "nearest_strong_onset_s": round(float(times[idx]), 3),
            "offset_ms": round((float(times[idx]) - h) * 1000, 0),
            "strength_vs_median": round(ratio, 2),
            "clear_hit_metric": ratio >= THRESHOLDS["hit_strength_ratio"],
        })
    return res


def analyze(path: Path, spec_override: dict | None = None) -> dict:
    audio, sr = sf.read(str(path), always_2d=True)
    side = path.with_suffix(".json")
    meta = json.loads(side.read_text()) if side.exists() else {}
    spec = dict(meta.get("spec", {}))
    if spec_override:
        spec.update(spec_override)
    mono = audio.mean(axis=1).astype(np.float32)
    out: dict = {"file": str(path), "sr": sr, "channels": audio.shape[1]}
    dur = len(audio) / sr
    out["duration_s"] = round(dur, 3)
    req = meta.get("duration") or spec.get("duration")
    if req:
        out["duration_requested_s"] = req
        out["duration_error_s"] = round(dur - float(req), 3)
        out["duration_ok"] = abs(dur - float(req)) <= THRESHOLDS["duration_tolerance_s"]
    out.update(loudness(audio, sr))
    if spec.get("lufs_target") is not None and out.get("lufs_integrated") is not None:
        out["lufs_off_target_lu"] = round(out["lufs_integrated"] - spec["lufs_target"], 2)
    if dur >= 4:
        tempo, stab, onset_env = estimate_bpm(mono, sr)
        out["bpm_est"] = round(tempo, 1)
        out["beat_interval_cv"] = round(stab, 3) if not math.isnan(stab) else None
        out["bpm_requested"] = spec.get("bpm")
        out["bpm_relation"] = bpm_relation(tempo, spec.get("bpm"))
        out.update(estimate_key(mono, sr))
        out["key_requested"] = spec.get("key")
        out["key_relation"] = key_relation(out["key_est"], parse_key(spec.get("key")))
    else:
        import librosa
        onset_env = librosa.onset.onset_strength(y=mono, sr=sr)
        out["bpm_est"] = None
        out["bpm_note"] = "too short for tempo/key estimate"
        out.update(estimate_key(mono, sr))
        out["key_requested"] = spec.get("key")
        out["key_relation"] = key_relation(out["key_est"], parse_key(spec.get("key")))
    out.update(tail_analysis(mono, sr))
    if spec.get("loop"):
        out.update(loop_seam(audio, sr))
    if spec.get("hits"):
        out["hits"] = hit_check(onset_env, sr, spec["hits"])
    # leading silence (matters for logos / buttons)
    thr = 10 ** (-50 / 20)
    nz = np.flatnonzero(np.abs(mono) > thr)
    out["lead_silence_ms"] = round(1000 * nz[0] / sr, 1) if nz.size else None
    # where the music actually stops: last 50 ms window above -50 dBFS RMS
    w = int(0.05 * sr)
    lv = np.array([rms(mono[i:i + w]) for i in range(0, len(mono) - w + 1, w)])
    loud = np.flatnonzero(lv > thr)
    out["last_sound_s"] = round((loud[-1] + 1) * w / sr, 2) if loud.size else 0.0
    out["trailing_silence_s"] = round(dur - out["last_sound_s"], 2)
    out["thresholds"] = THRESHOLDS
    out["meta"] = meta
    return out


FLAT_FIELDS = [
    "file", "duration_s", "duration_requested_s", "duration_error_s", "bpm_requested", "bpm_est",
    "bpm_relation", "beat_interval_cv", "key_requested", "key_est", "key_corr", "key_margin",
    "key_relation", "lufs_integrated", "true_peak_dbtp", "clipped_samples", "clipped_pct", "lra_approx_lu", "tail_last500ms_db",
    "tail_rel_to_body_db", "tail_final50ms_db", "tail_verdict", "loop_level_jump_db",
    "loop_spectral_sim", "loop_sample_jump", "loop_seam_ok_metric", "lead_silence_ms", "last_sound_s", "trailing_silence_s",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--spec", help="JSON spec override, e.g. '{\"bpm\":120,\"key\":\"A major\"}'")
    ap.add_argument("--csv", help="write a flat CSV of all results here")
    ap.add_argument("--no-write", action="store_true", help="don't write per-file .analysis.json")
    args = ap.parse_args()
    override = json.loads(args.spec) if args.spec else None
    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(p.rglob("*.wav")) if p.is_dir() else [p]
    rows = []
    for f in files:
        try:
            r = analyze(f, override)
        except Exception as e:
            print(f"!! {f}: {e}", file=sys.stderr)
            continue
        rows.append(r)
        if not args.no_write:
            f.with_suffix(".analysis.json").write_text(json.dumps(r, indent=2, default=str))
        print(f"{f.name}: dur {r['duration_s']}s | bpm {r.get('bpm_est')} ({r.get('bpm_relation')}) | "
              f"key {r.get('key_est')} ({r.get('key_relation')}) | {r.get('lufs_integrated')} LUFS "
              f"{r['true_peak_dbtp']} dBTP clip {r['clipped_pct']}% | tail: {r['tail_verdict']} (last sound {r['last_sound_s']}s) | hits {[(h.get('offset_ms'), h.get('strength_vs_median')) for h in r.get('hits', [])]}")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FLAT_FIELDS + ["hits"], extrasaction="ignore")
            w.writeheader()
            for r in rows:
                r2 = dict(r)
                r2["hits"] = json.dumps(r.get("hits")) if r.get("hits") else ""
                w.writerow(r2)
        print(f"wrote {args.csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
