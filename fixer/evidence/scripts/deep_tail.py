#!/usr/bin/env python3
"""Is there an SA3-only population hiding in the deep tail? Rates of hf_collapse events by depth, SA3 vs human
masters, plus the average spectral shape of an event (event band level − context band level, 0–22 kHz) per set.

Usage: .venv/bin/python fixer/evidence/scripts/deep_tail.py HUMAN_FILE [HUMAN_FILE ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer/evidence/scripts"))
from collapse_census import frame_features, events_of, K, SR, EDGES  # noqa: E402


def collect(paths, loader):
    rows, mins = [], 0.0
    for p in paths:
        y = loader(p)
        F = frame_features(y); n = F["n_lat"]; mins += len(y) / SR / 60
        for s, e in events_of(F["flag"]):
            ctx = np.r_[np.arange(max(0, s - K), s), np.arange(e, min(n, e + K))]
            ctx = ctx[~F["flag"][ctx] & F["active"][ctx]]
            if len(ctx) < 5:
                continue
            prof = F["bands"][s:e].mean(0) - np.median(F["bands"][ctx], 0)
            rows.append(dict(file=str(p), s=s, depth=float(np.min(F["ratio"][s:e] - F["r_med"][s:e])),
                             d_mid=float(np.mean(F["e_mid"][s:e]) - np.median(F["e_mid"][ctx])), prof=prof))
    return rows, mins


def main():
    human = sys.argv[1:]
    sa = sorted(p for p in (ROOT / "audit/outputs").rglob("*.wav") if "_fixed" not in p.name and "_source_stem" not in p.name)
    load_sf = lambda p: sf.read(str(p), always_2d=True, dtype="float32")[0]
    load_lr = lambda p: np.atleast_2d(librosa.load(p, sr=SR, mono=False)[0]).T
    S, smin = collect(sa, load_sf)
    H, hmin = collect(human, load_lr)
    print(f"SA3 {smin:.1f} min, {len(S)} events | human {hmin:.1f} min, {len(H)} events\n")
    print("| depth below local median | SA3 events/min | human events/min | ratio SA3/human |")
    print("|---|---|---|---|")
    for th in [-9, -15, -20, -25, -30]:
        a = sum(r["depth"] < th for r in S) / smin; b = sum(r["depth"] < th for r in H) / hmin
        print(f"| < {th} dB | {a:.2f} | {b:.2f} | {a / b if b else float('inf'):.1f} |")
    centers = [(EDGES[i] + EDGES[i + 1]) / 2 for i in range(len(EDGES) - 1)]
    print("\nMean event−context band level (dB), HF-down events (d_mid < 3 dB):")
    print("| band (kHz) | " + " | ".join(f"{c/1000:.1f}" for c in centers) + " |")
    print("|---|" + "---|" * len(centers))
    for nm, R in [("SA3 all", S), ("SA3 depth<-25", [r for r in S if r["depth"] < -25]), ("human all", H)]:
        R = [r for r in R if r["d_mid"] < 3]
        if R:
            m = np.mean([r["prof"] for r in R], 0)
            print(f"| {nm} (n={len(R)}) | " + " | ".join(f"{v:+.0f}" for v in m) + " |")
    deep = sorted([r for r in S if r["depth"] < -25], key=lambda r: r["depth"])
    from collections import Counter
    print("\nSA3 events deeper than −25 dB by brief:", Counter(Path(r["file"]).parent.name for r in deep).most_common())
    json.dump([dict(file=r["file"], s=r["s"], depth=round(r["depth"], 1)) for r in deep],
              open(ROOT / "fixer/evidence/data/sa3_deep_events.json", "w"), indent=0)


if __name__ == "__main__":
    main()
