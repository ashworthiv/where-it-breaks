#!/usr/bin/env python3
"""Run the exact hf_collapse detector on human-made full mixes (analysis only, never training data) and compare
their events with the SA3 census (fixer/evidence/data/events.json from collapse_census.py).

Usage: .venv/bin/python fixer/evidence/scripts/human_control.py FILE [FILE ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer/evidence/scripts"))
from collapse_census import frame_features, events_of, fine_ratio, K, FRAME, SR  # noqa: E402


def event_stats(y: np.ndarray, label: str):
    F = frame_features(y); n = F["n_lat"]
    _, bt = librosa.beat.beat_track(y=F["mono"], sr=SR, hop_length=512, units="samples")
    out = []
    fr = fine_ratio(F["mono"])
    for s, e in events_of(F["flag"]):
        ctx = np.r_[np.arange(max(0, s - K), s), np.arange(e, min(n, e + K))]
        ctx = ctx[~F["flag"][ctx] & F["active"][ctx]]
        if len(ctx) < 5:
            continue
        d = lambda v: float(np.mean(v[s:e]) - np.median(v[ctx]))
        r = dict(file=label, start_s=round(s * FRAME / SR, 2), frames=e - s,
                 depth_db=round(float(np.min(F["ratio"][s:e] - F["r_med"][s:e])), 2),
                 d_hf=round(d(F["e_hf"]), 2), d_mid=round(d(F["e_mid"]), 2), d_tot=round(d(F["e_tot"]), 2))
        # same sub-frame onset rule as collapse_census.py
        lo, hi = max(0, (s - 1) * 16), min(len(fr), (s + 2) * 16)
        mid = (np.median(F["ratio"][ctx]) + float(np.min(F["ratio"][s:e]))) / 2
        below = np.flatnonzero(fr[lo:hi] < mid)
        onset = (lo + below[0]) * 256 if len(below) else s * FRAME
        k = np.searchsorted(bt, onset)
        if 0 < k < len(bt):
            r["beat_phase"] = round(float((onset - bt[k - 1]) / (bt[k] - bt[k - 1])), 3)
        out.append(r)
    return out, F


def summarise(ev, minutes, files_with, nfiles, name):
    L = np.array([e["frames"] for e in ev]); dp = np.array([e["depth_db"] for e in ev])
    hf = np.array([e["d_hf"] for e in ev]); md = np.array([e["d_mid"] for e in ev])
    bp = np.array([e["beat_phase"] for e in ev if "beat_phase" in e])
    B = (hf <= -6) & (md < 3); A = md >= 6
    return (f"| {name} | {nfiles} | {minutes:.1f} | {files_with}/{nfiles} | {len(ev)/minutes:.2f} | {np.median(L):.0f} / {np.percentile(L,90):.0f} | "
            f"{np.median(dp):.1f} / {np.percentile(dp,10):.1f} | {B.mean()*100:.0f}% / {A.mean()*100:.0f}% | "
            f"{np.histogram(bp, bins=4, range=(0, 1))[0].tolist()} |")


def main():
    files = sys.argv[1:]
    hum, mins, with_ = [], 0.0, 0
    for f in files:
        y, _ = librosa.load(f, sr=SR, mono=False); y = np.atleast_2d(y).T
        ev, F = event_stats(y, Path(f).name)
        hum += ev; mins += len(y) / SR / 60; with_ += bool(ev)
        print(f"{Path(f).name[:60]:60s} {len(y)/SR:6.1f}s events {len(ev):3d}", file=sys.stderr)
    (ROOT / "fixer/evidence/data/human_events.json").write_text(json.dumps(hum, indent=0))
    sa = [e for e in json.loads((ROOT / "fixer/evidence/data/events.json").read_text()) if "_source_stem" not in e["file"]]
    pf = [p for p in json.loads((ROOT / "fixer/evidence/data/per_file.json").read_text()) if "_source_stem" not in p["file"]]
    sa_min = sum(p["duration"] for p in pf) / 60
    print("| set | files | minutes | files flagged | events/min | length frames med/p90 | depth dB med/p10 | HF-down type / mids-up type | beat-phase quartiles (onset) |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(summarise(sa, sa_min, sum(p["collapse_frames"] > 0 for p in pf), len(pf), "SA3 Medium field audit"))
    print(summarise(hum, mins, with_, len(files), "Human-made masters (control)"))


if __name__ == "__main__":
    main()
