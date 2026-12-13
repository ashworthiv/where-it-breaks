#!/usr/bin/env python3
"""Bar-copy repair (no model, CPU, $0): for each v2 (bar-synchronous) hf_collapse event, replace the flagged
latent frame(s) with the same span from the nearest bar (±1..±4 bars) whose HF/mid ratio is closest to the
bar-synchronous baseline, level-matched on the span, with 20 ms equal-power crossfades. This is what an editor
does with a dropout in a repeating groove: copy the same beat from the previous bar.

Usage: .venv/bin/python fixer/evidence/scripts/fix_barcopy.py FILE.wav [--bpm 115] [--out fixer/evidence/runs/barcopy]
Writes <stem>_barcopy.wav (float), per-event before/after snippets, and barcopy.json (v1/v2 counts before/after).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer/evidence/scripts"))
from detect_v2_barsync import analyse, fine_ratio_4096, H, SUB  # noqa: E402
from collapse_census import SR, FRAME  # noqa: E402

XF = int(0.020 * SR)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--bpm", type=float)
    ap.add_argument("--out", default=str(ROOT / "fixer/evidence/runs/barcopy")); a = ap.parse_args()
    src = Path(a.file); side = src.with_suffix(".json")
    bpm = a.bpm or ((json.loads(side.read_text()).get("spec") or {}).get("bpm") if side.exists() else None)
    y, sr = sf.read(str(src), always_2d=True, dtype="float32"); assert sr == SR
    F, ev1, ev2, base, beat = analyse(y, bpm)
    hf, mid = fine_ratio_4096(F["mono"]); bar = 4 * beat
    out = Path(a.out) / (src.parent.name + "__" + src.stem); (out / "events").mkdir(parents=True, exist_ok=True)
    fixed = y.copy(); log = []
    t = np.linspace(0, np.pi / 2, XF)[:, None]
    for j, (s, e) in enumerate(ev2):
        A, B = s * FRAME, e * FRAME
        best = None
        for k in [-1, 1, -2, 2, -3, 3, -4, 4]:
            off = int(round(k * bar)); a0, b0 = A + off, B + off
            if a0 - XF < 0 or b0 + XF > len(y):
                continue
            c0 = a0 // H
            r = 10 * np.log10(hf[c0:c0 + SUB * (e - s)].mean() / mid[c0:c0 + SUB * (e - s)].mean())
            gap = abs(r - np.nanmedian(base[s:e]))
            if best is None or gap < best[0]:
                best = (gap, k, off)
        if best is None:
            continue
        _, k, off = best
        donor = y[A + off - XF // 2: B + off + XF // 2].copy()
        g = np.sqrt(np.mean(y[A:B] ** 2) / (np.mean(donor[XF // 2:-XF // 2] ** 2) + 1e-12))
        donor *= g
        seg = fixed[A - XF // 2: B + XF // 2].copy()
        seg[XF // 2:-XF // 2] = donor[XF // 2:-XF // 2]
        seg[:XF] = fixed[A - XF // 2:A + XF // 2] * np.cos(t) + donor[:XF] * np.sin(t)
        seg[-XF:] = donor[-XF:] * np.cos(t) + fixed[B - XF // 2:B + XF // 2] * np.sin(t)
        fixed[A - XF // 2: B + XF // 2] = seg
        lo, hi = max(0, A - int(1.5 * SR)), min(len(y), B + int(1.5 * SR))
        sf.write(out / "events" / f"e{j}_before.wav", y[lo:hi], SR, subtype="FLOAT")
        sf.write(out / "events" / f"e{j}_after.wav", fixed[lo:hi], SR, subtype="FLOAT")
        log.append(dict(event=j, start_s=round(A / SR, 3), frames=e - s, donor_bars=k, gain=round(float(g), 3)))
    sf.write(out / f"{src.stem}_barcopy.wav", fixed, SR, subtype="FLOAT")
    _, e1b, e2b, _, _ = analyse(fixed, bpm)
    summary = dict(source=str(src), bpm_used=bpm, beat_bpm_tracked=round(60 * SR / beat, 1), events=log,
                   v1_before=len(ev1), v1_after=len(e1b), v2_before=len(ev2), v2_after=len(e2b))
    (out / "barcopy.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "events"}), f"repaired {len(log)} events ->", out)


if __name__ == "__main__":
    main()
