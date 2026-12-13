#!/usr/bin/env python3
"""Regenerate flagged regions of a Stable Audio 3 file with SA3 inpainting and splice them back.

For each region in FILE.artifacts.json (from detect.py), ranked by severity:
  1. run SA3 Medium (MLX, float output, fixer/sa3_float.py) with the file's own prompt, an inpaint range on
     exact latent-frame boundaries (C-DOC-169), and a new seed;
  2. take ONLY the regenerated region from that render and splice it into the ORIGINAL audio with short
     equal-power crossfades, after matching level on the surrounding context. Audio outside the regions is
     never re-encoded, so it doesn't pay the autoencoder round-trip cost.
Writes, per file: <stem>_fixed.wav (float), <stem>_fixed_listen.wav (peak-normalised to −1 dBFS for A/B),
the original as <stem>_orig_listen.wav at the same gain, a per-region folder of before/after snippets, and
regen.json with every command, seed and metric.

Usage:
  .venv/bin/python fixer/regen.py fixer/runs/scan/<stem>.artifacts.json --top 3 [--seed-offset 1000] [--out fixer/runs/regen]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
MLX = ROOT / "vendor/stable-audio-3/optimized/mlx"
MLX_PY = MLX / ".venv/bin/python"
SR, FRAME = 44100, 4096
XFADE = int(0.020 * SR)          # 20 ms equal-power crossfade at each boundary
CTX = int(1.0 * SR)              # 1 s of context each side for level matching


def severity(r: dict) -> float:
    s = 0.0
    if "hf_collapse" in r["types"]: s = max(s, -r["hf_ratio_dev_db"])
    if "hiss_burst" in r["types"]: s = max(s, 2 * r["flat_z"])
    if "glitch" in r["types"]: s = max(s, r["flux_z"])
    if "smear" in r["types"]: s = max(s, 6.0)
    return s * r["flagged_frames"] ** 0.5


def hf_mid_db(x: np.ndarray) -> float:
    m = x.mean(axis=1) if x.ndim == 2 else x
    S = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2 + 1e-12
    f = np.fft.rfftfreq(len(m), 1 / SR)
    return float(10 * np.log10(S[(f >= 10000) & (f < 16000)].sum() / S[(f >= 1000) & (f < 5000)].sum()))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def splice(orig: np.ndarray, new: np.ndarray, a: int, b: int) -> tuple[np.ndarray, float]:
    """Insert new[a:b] into orig with equal-power crossfades; returns (audio, gain applied to the new render)."""
    ctx = np.r_[np.arange(max(0, a - CTX), a), np.arange(b, min(len(orig), b + CTX))]
    g = rms(orig[ctx]) / rms(new[ctx]) if len(ctx) else 1.0
    out = orig.copy()
    seg = new[a:b] * g
    out[a:b] = seg
    t = np.linspace(0, np.pi / 2, XFADE)[:, None]
    fi, fo = np.sin(t), np.cos(t)
    if a - XFADE // 2 >= 0:
        s = a - XFADE // 2
        out[s:s + XFADE] = orig[s:s + XFADE] * fo + new[s:s + XFADE] * g * fi
    if b + XFADE // 2 <= len(orig):
        s = b - XFADE // 2
        out[s:s + XFADE] = new[s:s + XFADE] * g * fo + orig[s:s + XFADE] * fi
    return out, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "fixer/runs/regen"))
    ap.add_argument("--candidates", type=int, default=1, help="seeds rendered per region; keep the one whose top end best matches its context")
    ap.add_argument("--types", default="hf_collapse", help="comma list of detector types to regenerate (default: the calibrated one)")
    a = ap.parse_args()

    res = json.loads(Path(a.artifacts).read_text())
    src = Path(res["file"]) if Path(res["file"]).is_absolute() else ROOT / res["file"]
    side = json.loads(src.with_suffix(".json").read_text())
    prompt, seed0, dur = side["prompt"], int(side["seed"]), float(side["duration"])
    stem = src.parent.name + "__" + src.stem
    out = Path(a.out).resolve() / stem; (out / "regions").mkdir(parents=True, exist_ok=True)

    orig, sr = sf.read(str(src), always_2d=True, dtype="float32")
    assert sr == SR, sr
    want = set(a.types.split(","))
    regions = [r for r in res["regions"] if want & set(r["types"])]
    regions = sorted(regions, key=severity, reverse=True)[: a.top]
    if not regions:
        raise SystemExit(f"no regions of types {sorted(want)}")
    regions = sorted(regions, key=lambda r: r["frames"][0])

    fixed = orig.copy()
    log = dict(source=str(src), prompt=prompt, source_seed=seed0, duration=dur, model="SA3 medium, MLX, float out",
               crossfade_ms=XFADE / SR * 1000, regions=[])
    env = dict(os.environ, HF_HOME=str(ROOT / "hf_home"))
    for i, r in enumerate(regions):
        f0, f1 = r["frames"]
        s_sec, e_sec = f0 * FRAME / SR, f1 * FRAME / SR
        A, B = f0 * FRAME, min(len(orig), f1 * FRAME)
        ctx = np.concatenate([orig[max(0, A - 20 * FRAME):A], orig[B:B + 20 * FRAME]])
        target = hf_mid_db(ctx)                      # what the surrounding music's top end looks like
        cands = []
        for c in range(a.candidates):
            seed = seed0 + a.seed_offset + 100 * i + c
            render = out / "regions" / f"r{i}_cand{c}.wav"
            cmd = [str(MLX_PY), str(ROOT / "fixer/sa3_float.py"), "--dit", "medium", "--decoder", "same-l",
                   "--prompt", prompt, "--init-audio", str(src), "--inpaint-range", f"{s_sec:.6f},{e_sec:.6f}",
                   "--seconds", f"{dur:g}", "--seed", str(seed), "--out", str(render)]
            p = subprocess.run(cmd, cwd=str(MLX), env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if p.returncode != 0:
                print(p.stdout[-2000:], p.stderr[-2000:], file=sys.stderr)
                raise SystemExit(f"MLX inpaint failed for region {i}")
            cand, _ = sf.read(str(render), always_2d=True, dtype="float32")
            if len(cand) < len(orig):
                cand = np.pad(cand, ((0, len(orig) - len(cand)), (0, 0)))
            cand = cand[: len(orig)]
            cands.append((abs(hf_mid_db(cand[A:B]) - target), seed, cmd, cand))
        cands.sort(key=lambda t: t[0])
        gap, seed, cmd, new = cands[0]
        before_gap = abs(hf_mid_db(orig[A:B]) - target)
        fixed, g = splice(fixed, new, A, B)
        pad = int(0.75 * SR)
        lo, hi = max(0, A - pad), min(len(orig), B + pad)
        sf.write(out / "regions" / f"r{i}_before.wav", orig[lo:hi], SR, subtype="FLOAT")
        sf.write(out / "regions" / f"r{i}_after.wav", fixed[lo:hi], SR, subtype="FLOAT")
        log["regions"].append(dict(index=i, types=r["types"], frames=[f0, f1], start_s=round(s_sec, 4),
                                   end_s=round(e_sec, 4), seed=seed, level_match_gain=round(g, 4),
                                   render_peak=round(float(np.abs(new).max()), 4), cmd=" ".join(cmd[1:]),
                                   candidates=len(cands), hf_gap_to_context_db=dict(before=round(before_gap, 2), chosen=round(gap, 2), all=[round(c[0], 2) for c in cands])))
        print(f"r{i} {r['types']} {s_sec:.2f}–{e_sec:.2f}s seed {seed} gain {g:.3f}")

    sf.write(out / f"{src.stem}_fixed.wav", fixed, SR, subtype="FLOAT")
    peak = max(float(np.abs(fixed).max()), float(np.abs(orig).max()))
    gain = 10 ** (-1 / 20) / peak
    sf.write(out / f"{src.stem}_fixed_listen.wav", fixed * gain, SR, subtype="PCM_24")
    sf.write(out / f"{src.stem}_orig_listen.wav", orig * gain, SR, subtype="PCM_24")
    log.update(listen_gain_db=round(20 * np.log10(gain), 2), fixed_peak=round(float(np.abs(fixed).max()), 4))
    (out / "regen.json").write_text(json.dumps(log, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
