#!/usr/bin/env python3
"""Draft captions for sliced clips from measurements, in data/VOCAB.md field order. Drafts only: I review every one.

Measured (deterministic): register (median pitch), dynamics (loudness before normalising, relative to the take),
key (Krumhansl-Schmuckler on chroma, with a confidence margin), articulation (onset rate + how much of the clip is
sustained pitch). Fixed per take: instrument, tempo ("rubato": no click), room/mic. Mood is left as "?" for me to fill in.
Writes <clip>.txt (the caption) and captions_draft.csv (caption + the numbers behind each field).

Usage: .venv/bin/python scripts/draft_captions.py data/clips/bassoon --instrument "solo bassoon" \
          --room "stereo pair, concert hall" --tempo rubato
"""
import argparse, csv
from pathlib import Path
import numpy as np, librosa, soundfile as sf

NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_of(y, sr):
    c = librosa.feature.chroma_cqt(y=y, sr=sr).mean(1)
    sc = [(np.corrcoef(np.roll(MAJ, k), c)[0, 1], f"{NOTES[k]} major") for k in range(12)]
    sc += [(np.corrcoef(np.roll(MIN, k), c)[0, 1], f"{NOTES[k]} minor") for k in range(12)]
    sc.sort(reverse=True)
    return sc[0][1], sc[0][0] - sc[1][0]


def register(hz):  # bassoon bands from VOCAB.md (concert pitch)
    m = librosa.hz_to_midi(hz)
    return "low register" if m <= 41 else "mid register" if m <= 53 else "high register" if m <= 62 else "extreme high register"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clips")
    ap.add_argument("--instrument", default="solo bassoon"); ap.add_argument("--room", default="stereo pair, concert hall")
    ap.add_argument("--tempo", default="rubato"); a = ap.parse_args()
    d = Path(a.clips); man = {r["clip"]: r for r in csv.DictReader(open(d / "manifest.csv"))}
    lufs = np.array([float(r["lufs_before"]) for r in man.values()]); q = np.percentile(lufs, [20, 45, 70, 90])
    rows = []
    for name, r in sorted(man.items()):
        y, sr = librosa.load(d / name, sr=22050, mono=True)
        f0, voiced, _ = librosa.pyin(y, fmin=55, fmax=700, sr=sr, frame_length=2048)
        f = f0[~np.isnan(f0)]; med = float(np.median(f)) if len(f) else 0.0
        span = (librosa.hz_to_midi(np.percentile(f, 90)) - librosa.hz_to_midi(np.percentile(f, 10))) if len(f) else 0
        reg = "full range" if span >= 24 else register(med) if med else "mid register"
        L = float(r["lufs_before"])
        dyn = "piano" if L < q[0] else "mezzo-piano" if L < q[1] else "mezzo-forte" if L < q[2] else "forte" if L < q[3] else "fortissimo"
        k, margin = key_of(y, sr)
        key = k if margin >= 0.05 else "modal"
        on = librosa.onset.onset_detect(y=y, sr=sr, units="time"); rate = len(on) / (len(y) / sr)
        art = "slurred runs" if rate > 4.5 else "staccato" if rate > 3.0 else "legato phrase" if rate > 0.8 else "long tones"
        cap = ", ".join([a.instrument, art, reg, dyn, key, a.tempo, "?", a.room])
        (d / name.replace(".wav", ".txt")).write_text(cap + "\n")
        rows.append(dict(clip=name, caption=cap, median_hz=round(med, 1), pitch_span_semitones=round(float(span), 1),
                         lufs_before=L, key_margin=round(float(margin), 3), onsets_per_s=round(rate, 2)))
    with open(d / "captions_draft.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"drafted {len(rows)} captions -> {d}/captions_draft.csv")


if __name__ == "__main__":
    main()
