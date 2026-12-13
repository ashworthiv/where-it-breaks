#!/usr/bin/env python3
"""a detector-independent check on borrow_hf.py. Does the "repair" insert a new HF transient (a hit
that wasn't there) into the span? Counts onsets of the 8-16 kHz band (librosa onset detector on the HF-filtered
signal) inside each patched span, before vs after, in fixer/evidence/proto_borrow/*. Read-only.
Usage: .venv/bin/python fixer/evidence/scripts/measure_borrow_onsets.py   (~20 s)
"""
import json, glob, collections
from pathlib import Path
import numpy as np, soundfile as sf, librosa
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[3]; SR = 44100
sos = butter(6, 8000, btype="high", fs=SR, output="sos")


def hf_onsets(x):
    h = sosfiltfilt(sos, x)
    o = librosa.onset.onset_detect(y=h.astype(np.float32), sr=SR, hop_length=128, units="samples", backtrack=False)
    return np.asarray(o)


rows = []
for bj in sorted(glob.glob(str(ROOT / "fixer/evidence/proto_borrow/*/borrow.json"))):
    s = json.load(open(bj)); d = Path(bj).parent
    y = sf.read(str(ROOT / s["file"]), always_2d=True)[0].mean(1)
    fx = sf.read(str(next(d.glob("*_borrow.wav"))), always_2d=True)[0].mean(1)
    ob, oa = hf_onsets(y), hf_onsets(fx)
    for e in s["log"]:
        if e["status"] != "patched":
            continue
        A = int(e["t"] * SR); B = A + int(e["span_ms"] / 1000 * SR)
        nb = int(((ob >= A) & (ob < B)).sum()); na = int(((oa >= A) & (oa < B)).sum())
        rows.append(dict(file=d.name, t=e["t"], lag=e["lag_beats"], env_corr=e["env_corr"], before=nb, after=na,
                         cleared=e.get("still_flagged") is False))
n = len(rows)
added = [r for r in rows if r["after"] > r["before"]]
print(f"patched spans {n} | spans where borrow ADDED >=1 HF onset: {len(added)} ({len(added)/n:.0%}) "
      f"| of those 'cleared' by detector: {sum(r['cleared'] for r in added)}")
print("added-onset rate by lag (beats):", sorted(collections.Counter(r["lag"] for r in added).items()))
print(f"env_corr (donor alignment) median {np.median([r['env_corr'] for r in rows]):.2f}, "
      f"<0.3 in {np.mean([r['env_corr'] < 0.3 for r in rows]):.0%} of spans")
json.dump(rows, open(ROOT / "fixer/evidence/data/measure_borrow_onsets.json", "w"), indent=0)
