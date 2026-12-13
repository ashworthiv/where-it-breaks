#!/usr/bin/env python3
"""Ear test v3: ABX on SA3 audio only (no human masters, nothing the listener knows).

Fixes v2's problems: the listener did not know what to listen for, knew (and heard processed versions of) his own
songs, and the positive-control hole often landed where the top end was already dark.

Each trial = 4 s of an SA3 render, event at 2.0 s (a marker shows where).
  A = untouched, B = edited, X = one of them at random. Listener says whether X is A or B, then which sounds
  more like a finished record. Both versions get the same loudness gain, so level is never a cue.
Sets:
  TRAIN  2 trials, answers shown: 186 ms, -30 dB hole above 5 kHz (what a top-end dropout sounds like)
  EASY   3 trials: same big hole (checks the listener + setup)
  SIZE   5 trials: 93 ms, -18 dB hole above 5 kHz, placed where the top end is at/above its context level
  FLAG  16 trials: a v2-flagged SA3 dip, B = that dip filled back up to the context level above 5 kHz
Question FLAG answers: can an ear even tell the flagged dip from a version without it?

Usage: .venv/bin/python fixer/evidence/scripts/make_ear_test_v3.py   -> fixer/evidence/ear_test_v3/
"""
import json, random
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "fixer/evidence/ear_test_v3"
SR, FRAME, CLIP = 44100, 4096, 4.0
HP = butter(4, 5000, btype="highpass", fs=SR, output="sos")
TARGET_RMS, PEAK_CAP = -20.0, -1.0
rnd = random.Random(11)


def read(path, t0, dur=CLIP):
    i0 = int(round(t0 * SR)); n = int(round(dur * SR))
    y = sf.read(path, start=i0, frames=n, always_2d=True, dtype="float64")[0]
    return y if len(y) == n and i0 >= 0 else None


def hf_db(hp, a, b):
    return 20 * np.log10(np.sqrt(np.mean(hp[a:b] ** 2)) + 1e-12)


def env(n_total, a, L, depth_db, ramp_s=0.005):
    """gain curve: 1 outside, 10^(depth/20) inside [a, a+L), raised-cosine ramps inside the span."""
    r = int(ramp_s * SR); e = np.zeros(n_total)
    w = np.ones(L); c = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r)); w[:r] = c; w[-r:] = c[::-1]
    e[a:a + L] = w
    return 1 + e * (10 ** (depth_db / 20) - 1)


def apply_hf(y, g):
    hp = sosfiltfilt(HP, y, axis=0)
    return y + (g[:, None] - 1) * hp


def context_db(hp, a, L):
    """median HF level of 93 ms windows within +-1.5 s, skipping the event span."""
    vals = []
    for s in range(max(0, a - int(1.5 * SR)), min(len(hp) - FRAME, a + L + int(1.5 * SR)), 1024):
        if s + FRAME > a - 2048 and s < a + L + 2048:
            continue
        vals.append(hf_db(hp, s, s + FRAME))
    return float(np.median(vals))


def level_pair(A, B):
    """one gain for both, from A; cap peak over both."""
    g = TARGET_RMS - 20 * np.log10(np.sqrt(np.mean(A ** 2)) + 1e-12)
    pk = 20 * np.log10(max(np.abs(A).max(), np.abs(B).max()) + 1e-12) + g
    if pk > PEAK_CAP:
        g += PEAK_CAP - pk
    k = 10 ** (g / 20); n = int(0.010 * SR); w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    out = []
    for y in (A * k, B * k):
        y = y.copy(); y[:n] *= w[:, None]; y[-n:] *= w[::-1][:, None]; out.append(y.astype(np.float32))
    return out, round(g, 2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.wav"):
        f.unlink()
    ev = json.loads((ROOT / "fixer/evidence/data/v2_sa3.json").read_text())
    files = sorted({e["file"] for e in ev})
    trials = []

    # FLAG: one event per file first, then fill to 16; require a real dip above 5 kHz (>= 4 dB under context)
    rnd.shuffle(ev); by_file = {}
    for e in ev:
        by_file.setdefault(e["file"], []).append(e)
    order = [lst[0] for lst in by_file.values()] + [x for lst in by_file.values() for x in lst[1:]]
    for e in order:
        if sum(t["set"] == "FLAG" for t in trials) >= 16:
            break
        t0 = e["start_s"] - CLIP / 2; y = read(e["file"], t0)
        if y is None:
            continue
        a = int(round(CLIP / 2 * SR)); L = e["frames"] * FRAME
        hp = sosfiltfilt(HP, y, axis=0)
        gap = context_db(hp, a, L) - hf_db(hp, a, a + L)
        if gap < 4:
            continue
        B = apply_hf(y, env(len(y), a, L, min(gap, 24.0)))
        trials.append(dict(set="FLAG", file=e["file"], t=round(e["start_s"], 3), edit=f"dip filled +{min(gap, 24):.1f} dB >5kHz over {L / SR * 1000:.0f} ms", A=y, B=B, mark=0.5))

    # controls: random SA3 spots where the top end is at/above context (so a cut is a real cut)
    def control(depth, ms, sett):
        for _ in range(500):
            f = rnd.choice(files); d = sf.info(f).duration
            tc = rnd.uniform(3, d - 3); y = read(f, tc - CLIP / 2)
            if y is None:
                continue
            L = int(ms / 1000 * SR); a = int(CLIP / 2 * SR) - L // 2
            hp = sosfiltfilt(HP, y, axis=0)
            if hf_db(hp, a, a + L) < context_db(hp, a, L) or hf_db(hp, a, a + L) < -60:
                continue
            return dict(set=sett, file=f, t=round(tc, 3), edit=f"hole {ms} ms {depth} dB >5kHz", A=y, B=apply_hf(y, env(len(y), a, L, depth)), mark=0.5)
    trials += [control(-30, 186, "TRAIN") for _ in range(2)]
    trials += [control(-30, 186, "EASY") for _ in range(3)]
    trials += [control(-18, 93, "SIZE") for _ in range(5)]

    train = [t for t in trials if t["set"] == "TRAIN"]; test = [t for t in trials if t["set"] != "TRAIN"]
    rnd.shuffle(test)
    # put one EASY early so the listener locks onto the sound, rest shuffled
    easy = next(i for i, t in enumerate(test) if t["set"] == "EASY"); test.insert(0, test.pop(easy))
    key = []
    for i, t in enumerate(train + test):
        (A, B), g = level_pair(t["A"], t["B"])
        x = rnd.choice("AB")
        for nm, y in (("A", A), ("B", B), ("X", A if x == "A" else B)):
            sf.write(OUT / f"t{i:02d}_{nm}.wav", y, SR, subtype="PCM_24")
        key.append(dict(i=i, set=t["set"], file=t["file"], t=t["t"], edit=t["edit"], x_is=x, gain_db=g, mark=t["mark"]))
    (OUT / "KEY_do_not_open.json").write_text(json.dumps(key, indent=1))
    print("trials:", {s: sum(k["set"] == s for k in key) for s in ("TRAIN", "EASY", "SIZE", "FLAG")}, "->", OUT)


if __name__ == "__main__":
    main()
