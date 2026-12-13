#!/usr/bin/env python3
"""Blind ear test for hf_collapse: N SA3 v2 events, N human-master v2 events, N random SA3 frames (no flag).
Each clip = 3 s centred on the frame, peak-normalised to -3 dBFS, random names. The key goes to a separate file.
Listener marks each clip: "top end drops out / sounds broken" yes/no. Precision = yes-rate on SA3 events vs random.

Usage: .venv/bin/python fixer/evidence/scripts/make_ear_test.py [--n 20] [--out fixer/evidence/ear_test]
Needs fixer/evidence/data/v2_sa3.json and v2_human.json (from detect_v2_barsync.py).
"""
import argparse, csv, json, random
from pathlib import Path
import numpy as np, librosa, soundfile as sf

ROOT = Path(__file__).resolve().parents[3]; SR = 44100


def clip(path, t, w=1.5):
    y, _ = librosa.load(path, sr=SR, mono=False, offset=max(0.0, t - w), duration=2 * w)
    y = np.atleast_2d(y).T
    return y / (np.abs(y).max() + 1e-9) * 10 ** (-3 / 20)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "fixer/evidence/ear_test")); a = ap.parse_args()
    rnd = random.Random(7); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = ROOT / "fixer/evidence/data"
    sa = json.loads((D / "v2_sa3.json").read_text()); hu = json.loads((D / "v2_human.json").read_text())
    items = [("sa3_flag", r["file"], r["start_s"]) for r in rnd.sample(sa, min(a.n, len(sa)))]
    items += [("human_flag", r["file"], r["start_s"]) for r in rnd.sample(hu, min(a.n, len(hu)))]
    files = sorted({r["file"] for r in sa})
    for _ in range(a.n):
        f = rnd.choice(files); d = sf.info(f).duration
        items.append(("sa3_random", f, round(rnd.uniform(2, d - 2), 2)))
    rnd.shuffle(items)
    with open(out / "KEY_do_not_open.csv", "w", newline="") as k, open(out / "answers.csv", "w", newline="") as q:
        kw, qw = csv.writer(k), csv.writer(q)
        kw.writerow(["clip", "set", "file", "t_s"]); qw.writerow(["clip", "top_end_drops_out_or_broken (y/n)", "note"])
        for i, (s, f, t) in enumerate(items):
            name = f"clip_{i:02d}.wav"; sf.write(out / name, clip(f, t), SR, subtype="PCM_24")
            kw.writerow([name, s, f, t]); qw.writerow([name, "", ""])
    print(f"wrote {len(items)} clips to {out}")


if __name__ == "__main__":
    main()
