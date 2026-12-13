#!/usr/bin/env python3
"""Does the LoRA copy the training recordings? Compare every render against every training clip.

Method (plain terms)
  - Each audio file becomes two pictures over time (hop 1024 @ 22.05 kHz = 46 ms):
      chroma  = which of the 12 pitch classes are sounding (melody / harmony), librosa chroma_cqt
      log-mel = the 64-band spectrum up to 8 kHz (timbre + dynamics contour), floored 50 dB below the file's
                loudest bin so the noise floor in empty bands can't add random wiggle
  - Slide a 4-second window through each render (every 0.5 s) and through each training clip (every frame).
    For each pair of windows compute a normalized cross-correlation: subtract each band's average over the
    window (so a constant room or tone colour counts for nothing), then cosine similarity. 1.0 = the same
    notes moving the same way; ~0 = unrelated.
  - joint score = at the best alignment, the LOWER of the chroma and mel scores. A copy matches on both at the
    same time; sharing the hall sound or a common bassoon timbre alone does not.
  - Silent windows (more than 30 dB below the file's loudest frame) are skipped.

Calibration printed with every report (so the numbers can be read):
  - positive:    6 s excerpts of 9 training clips, shifted off the frame grid and degraded 4 ways (white noise
                 20 dB SNR, pink noise 30 dB SNR, 3 kHz low-pass "darker re-synthesis", 3% slower). This is what
                 a real copy scores. If these don't land near the top and find the right clip, the detector is broken.
  - train_loo:   each training clip vs the OTHER 33 clips. Same player, same session, same hall, different
                 passage. The top values are neighbouring clips where the piece repeats a phrase (~0.86).
  - base:        base-model renders (never saw the data). The LoRA should be compared to THIS.

Calibration on 2026-12-11 (34 clips, before any LoRA render existed):
  positive median ~0.94-0.97, min 0.80 (3% time-stretch) / 0.84 (noisy long tones); train_loo median 0.71,
  max 0.87 (a repeated phrase); base renders max 0.57.
Pre-registered tiers (fixed before seeing LoRA output):
  joint >= 0.83  FLAG    as close to a training clip as a noisy literal copy, or as my own repeat of a phrase
  joint >= 0.75  LISTEN  above anything the base model does by a wide margin; check by ear against the named clip

Usage (project venv, needs librosa):
  .venv/bin/python scripts/lora_memorization.py                       # uses experiments/evals/bassoon_lora/manifest.json
  .venv/bin/python scripts/lora_memorization.py --root <eval root> --train-dir data/clips/bassoon_v1
Writes <root>/memorization.json and prints a per-checkpoint table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SR, HOP, N_MELS = 22050, 1024, 64
WIN_S, QHOP_S, GATE_DB = 4.0, 0.5, 30.0
WIN = int(round(WIN_S * SR / HOP))   # 86 frames
QHOP = int(round(QHOP_S * SR / HOP))  # 11 frames


def features(y: np.ndarray):
    import librosa
    ch = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=HOP, n_mels=N_MELS,
                                                             fmax=8000), ref=np.max, top_db=50)
    rms = librosa.amplitude_to_db(librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0], ref=1.0)
    n = min(ch.shape[1], mel.shape[1], rms.shape[0])
    return ch[:, :n].astype(np.float32), mel[:, :n].astype(np.float32), rms[:n]


def load(path: Path) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y


def windows(feat: np.ndarray, rms: np.ndarray, hop: int):
    """(n_windows, d*WIN) centered + unit-norm window vectors, start frames, and an 'active' mask."""
    T = feat.shape[1]
    if T < WIN:  # pad short files with their own mean so they still get one window
        feat = np.concatenate([feat, np.repeat(feat.mean(1, keepdims=True), WIN - T, 1)], 1)
        rms = np.concatenate([rms, np.full(WIN - T, rms.min())])
        T = WIN
    starts = np.arange(0, T - WIN + 1, hop)
    W = np.lib.stride_tricks.sliding_window_view(feat, WIN, axis=1)[:, starts]  # d, n, WIN
    W = W.transpose(1, 0, 2) - W.transpose(1, 0, 2).mean(2, keepdims=True)
    V = W.reshape(len(starts), -1)
    norm = np.linalg.norm(V, axis=1, keepdims=True)
    V = V / np.maximum(norm, 1e-8)
    rw = np.lib.stride_tricks.sliding_window_view(rms, WIN)[starts].mean(1)
    active = (rw > rms.max() - GATE_DB) & (norm[:, 0] > 1e-6)
    V[~active] = 0.0
    return V.astype(np.float32), starts, active


class Bank:
    """Training clips as window matrices."""

    def __init__(self, clips: list[Path]):
        self.names, self.C, self.M, self.starts = [], [], [], []
        for c in clips:
            ch, mel, rms = features(load(c))
            Vc, st, _ = windows(ch, rms, 1)
            Vm, _, _ = windows(mel, rms, 1)
            self.names.append(c.stem); self.C.append(Vc); self.M.append(Vm); self.starts.append(st)

    def score(self, ch, mel, rms, exclude: str | None = None):
        """Best joint/chroma/mel score of one query file against the bank."""
        Qc, qst, act = windows(ch, rms, QHOP)
        Qm, _, _ = windows(mel, rms, QHOP)
        best = dict(joint=-1.0, chroma=-1.0, mel=-1.0, clip=None, t_query=None, t_clip=None,
                    active_windows=int(act.sum()))
        if not act.any():
            return best
        for name, C, M, st in zip(self.names, self.C, self.M, self.starts):
            if name == exclude:
                continue
            Sc = Qc @ C.T
            Sm = Qm @ M.T
            J = np.minimum(Sc, Sm)
            i, j = np.unravel_index(int(np.argmax(J)), J.shape)
            best["chroma"] = max(best["chroma"], float(Sc.max()))
            best["mel"] = max(best["mel"], float(Sm.max()))
            if J[i, j] > best["joint"]:
                best.update(joint=float(J[i, j]), clip=name, t_query=round(qst[i] * HOP / SR, 2),
                            t_clip=round(st[j] * HOP / SR, 2))
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()}


def degrade(x: np.ndarray, rng) -> dict:
    """Positive controls: the same audio, made harder to match in four realistic ways."""
    import librosa
    from scipy.signal import lfilter

    def pink(n):
        f = np.fft.rfft(rng.normal(size=n))
        f /= np.maximum(1, np.sqrt(np.arange(len(f))))
        p = np.fft.irfft(f, n)
        return p / np.sqrt(np.mean(p ** 2))
    pw = np.mean(x ** 2)
    a = np.exp(-2 * np.pi * 3000 / SR)
    dark = lfilter([1 - a], [1, -a], x)
    return {"white20": x + rng.normal(0, np.sqrt(pw / 100), len(x)),
            "pink30": x + pink(len(x)) * np.sqrt(pw / 1000),
            "dark3k": dark + pink(len(x)) * np.sqrt(np.mean(dark ** 2) / 1000),
            "slower3%": librosa.effects.time_stretch(x, rate=1 / 1.03)}


def summarize(vals):
    v = np.array(vals, dtype=float)
    return dict(n=len(v), median=round(float(np.median(v)), 3), p90=round(float(np.percentile(v, 90)), 3),
                max=round(float(v.max()), 3)) if len(v) else dict(n=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "experiments/evals/bassoon_lora"), help="eval root with manifest.json")
    ap.add_argument("--train-dir", default=str(ROOT / "data/clips/bassoon_v1"),
                    help="training clips: every .wav that has a same-name .txt caption")
    ap.add_argument("--threshold", type=float, default=0.83, help="pre-registered FLAG tier (joint score)")
    ap.add_argument("--listen", type=float, default=0.75, help="pre-registered LISTEN tier (joint score)")
    ap.add_argument("--positive-n", type=int, default=9, help="training clips used for positive controls")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    man = json.loads((root / "manifest.json").read_text())
    clips = sorted(w for w in Path(args.train_dir).glob("*.wav") if w.with_suffix(".txt").exists())
    if not clips:
        sys.exit(f"no captioned training clips in {args.train_dir}")
    t0 = time.time()
    print(f"training bank: {len(clips)} clips from {args.train_dir}")
    bank = Bank(clips)

    # calibration: train leave-one-out, positive control
    loo = []
    rng = np.random.default_rng(0)
    cache = {}
    for c in clips:
        y = load(c); cache[c.stem] = y
        loo.append(dict(query_clip=c.stem, **bank.score(*features(y), exclude=c.stem)))
    pos = []
    for c in clips[:: max(1, len(clips) // args.positive_n)][: args.positive_n]:
        y = cache[c.stem]
        a = min(len(y) // 4 + 517, max(0, len(y) - 6 * SR))  # off the 1024-sample frame grid
        ex = y[a: a + 6 * SR] * 0.5
        for kind, x in degrade(ex, rng).items():
            r = bank.score(*features(x.astype(np.float32)))
            pos.append(dict(source=c.stem, degradation=kind, matched_correct_clip=r["clip"] == c.stem, **r))

    # renders
    rows = []
    for r in man["renders"]:
        y = load(root / r["raw"])
        s = bank.score(*features(y))
        rows.append(dict(tag=r["tag"], pid=r["pid"], seed=r["seed"], group=r["group"], practice=r["practice"],
                         file=r["raw"], **s))
    tags = man["tags"]
    per_tag = {}
    for t in tags:
        rr = [x for x in rows if x["tag"] == t]
        per_tag[t] = dict(all=summarize([x["joint"] for x in rr]),
                          in_distribution=summarize([x["joint"] for x in rr if x["group"] == "in_distribution"]),
                          held_out=summarize([x["joint"] for x in rr if x["group"] == "held_out"]),
                          chroma_max=round(max(x["chroma"] for x in rr), 3), mel_max=round(max(x["mel"] for x in rr), 3),
                          flagged=[x for x in rr if x["joint"] >= args.threshold],
                          listen=[x for x in rr if args.listen <= x["joint"] < args.threshold])
    base_max = per_tag.get("base", {}).get("all", {}).get("max")
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), stand_in=man.get("stand_in", False),
               method=dict(sr=SR, hop=HOP, n_mels=N_MELS, window_s=WIN_S, query_hop_s=QHOP_S, gate_db=GATE_DB,
                           score="max over alignments of min(chroma NCC, mel NCC), per-band mean removed per window"),
               threshold=args.threshold, listen=args.listen, train_clips=[c.stem for c in clips],
               calibration=dict(train_loo=summarize([x["joint"] for x in loo]), train_loo_rows=loo,
                                positive=summarize([x["joint"] for x in pos]), positive_rows=pos),
               per_tag=per_tag, renders=rows)
    (root / "memorization.json").write_text(json.dumps(out, indent=1))

    # report
    L = []
    if man.get("stand_in"):
        L.append("!! STAND-IN DATA: these are not real LoRA renders (pipeline test only)")
    cal = out["calibration"]
    caught = sum(x["joint"] >= args.threshold and x["matched_correct_clip"] for x in pos)
    L += [f"Memorization check: {len(clips)} training clips, 4 s windows, joint = min(chroma, mel) NCC at best alignment",
          f"calibration  positive controls (degraded literal copies)  median {cal['positive']['median']}  min "
          f"{min(x['joint'] for x in pos):.3f}  right clip found {sum(x['matched_correct_clip'] for x in pos)}/{len(pos)}  "
          f"caught at FLAG tier {caught}/{len(pos)}"]
    for kind in dict.fromkeys(x["degradation"] for x in pos):
        v = [x["joint"] for x in pos if x["degradation"] == kind]
        L.append(f"               {kind:10} median {np.median(v):.3f}  min {min(v):.3f}")
    L += [f"calibration  training clip vs the other clips (same session)  median {cal['train_loo']['median']}  "
          f"p90 {cal['train_loo']['p90']}  max {cal['train_loo']['max']}",
          f"tiers (pre-registered): FLAG joint >= {args.threshold}   LISTEN joint >= {args.listen}", "",
          f"{'tag':14} {'n':>3} {'median':>7} {'p90':>6} {'max':>6} {'in-dist max':>12} {'held-out max':>13} "
          f"{'> base max':>11} {'LISTEN':>7} {'FLAG':>5}"]
    for t in tags:
        p = per_tag[t]
        above = sum(x["joint"] > base_max for x in rows if x["tag"] == t) if base_max is not None and t != "base" else "-"
        L.append(f"{t:14} {p['all']['n']:>3} {p['all']['median']:>7} {p['all']['p90']:>6} {p['all']['max']:>6} "
                 f"{p['in_distribution'].get('max', '-'):>12} {p['held_out'].get('max', '-'):>13} {above:>11} "
                 f"{len(p['listen']):>7} {len(p['flagged']):>5}")
    top = sorted((x for x in rows if x["tag"] != "base"), key=lambda x: -x["joint"])[:8]
    if top:
        L += ["", "Highest-scoring LoRA renders (listen to these against the named clip):"]
        L += [f"  {x['joint']:.3f}  {x['file']}  @ {x['t_query']} s  ~  {x['clip']} @ {x['t_clip']} s "
              f"(chroma {x['chroma']:.2f}, mel {x['mel']:.2f})" for x in top]
    L += ["", f"wrote {root / 'memorization.json'}  ({time.time() - t0:.0f} s)"]
    print("\n".join(L))
    (root / "memorization.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
