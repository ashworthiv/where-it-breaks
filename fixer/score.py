#!/usr/bin/env python3
"""Score a regen run: re-run the detectors on the fixed file and compare each regenerated region before vs
after, and check the splice seams for new discontinuities. Numbers only; listening decides.

Usage: .venv/bin/python fixer/score.py fixer/runs/regen/<stem>
Writes SCORE.md and score.json in that folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect  # noqa: E402

SR, FRAME = detect.SR, detect.FRAME


def region_metrics(res: dict, f0: int, f1: int) -> dict:
    c = res["curves"]
    ratio = np.array(c["hf_ratio_db"]); med = np.array(c["hf_ratio_local_med"])
    flagged = [r for r in res["regions"] if r["frames"][0] < f1 and r["frames"][1] > f0]
    return dict(hf_ratio_dev_db=round(float(np.min(ratio[f0:f1] - med[f0:f1])), 2),
                still_flagged=sorted({t for r in flagged for t in r["types"]}))


def seam_jump(x: np.ndarray, at: int, w: int = 64) -> float:
    """Sample-level step at a boundary relative to the local sample-to-sample motion (≫ 1 = a click risk)."""
    m = x.mean(axis=1)
    lo, hi = max(1, at - 2048), min(len(m) - 1, at + 2048)
    d = np.abs(np.diff(m[lo:hi]))
    local = np.median(d) + 1e-9
    k = at - lo
    return round(float(d[max(0, k - w): k + w].max() / local), 1)


def main():
    run = Path(sys.argv[1])
    log = json.loads((run / "regen.json").read_text())
    src = Path(log["source"]); stem = src.stem
    before = detect.analyse(src)
    fixed_path = run / f"{stem}_fixed.wav"
    after = detect.analyse(fixed_path)
    x_b, _ = sf.read(str(src), always_2d=True); x_a, _ = sf.read(str(fixed_path), always_2d=True)
    rows = []
    for r in log["regions"]:
        f0, f1 = r["frames"]
        b, a = region_metrics(before, f0, f1), region_metrics(after, f0, f1)
        A, B = f0 * FRAME, f1 * FRAME
        rows.append(dict(index=r["index"], types=r["types"], start_s=r["start_s"], end_s=r["end_s"],
                         before=b, after=a, seam_in=seam_jump(x_a, A), seam_out=seam_jump(x_a, B),
                         seam_in_orig=seam_jump(x_b, A), seam_out_orig=seam_jump(x_b, B)))
    kept = np.ones(len(x_b), bool)
    for r in log["regions"]:
        kept[max(0, r["frames"][0] * FRAME - 1024): r["frames"][1] * FRAME + 1024] = False
    diff = x_a[kept] - x_b[kept]
    untouched_db = 20 * np.log10(np.sqrt(np.mean(diff ** 2)) + 1e-12)
    summary = dict(source=str(src), regions=rows, untouched_residual_dbfs=round(float(untouched_db), 1),
                   regions_total_before=len(before["regions"]), regions_total_after=len(after["regions"]))
    (run / "score.json").write_text(json.dumps(summary, indent=1))

    L = [f"# Score: {src.parent.name}/{src.name}", "",
         f"Prompt: \"{log['prompt']}\" · source seed {log['source_seed']} · {log['model']}", "",
         f"Audio outside the regenerated regions: residual vs original = {summary['untouched_residual_dbfs']} dBFS (−∞ would be bit-identical; the splice leaves it untouched apart from float conversion).",
         f"Flagged regions in the whole file: {summary['regions_total_before']} before → {summary['regions_total_after']} after (the detector re-runs on everything).", "",
         "| # | time | flagged as | HF dev before → after (dB) | still flagged after | seam jump in/out (orig) |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['index']} | {r['start_s']:.2f}–{r['end_s']:.2f}s | {', '.join(r['types'])} | "
                 f"{r['before']['hf_ratio_dev_db']} → {r['after']['hf_ratio_dev_db']} | {', '.join(r['after']['still_flagged']) or 'none'} | "
                 f"{r['seam_in']}/{r['seam_out']} ({r['seam_in_orig']}/{r['seam_out_orig']}) |")
    L += ["", "Seam jump = largest sample-to-sample step near the boundary ÷ the local median step; compare with the original's value at the same point. Much higher than the original = possible click.",
          "", "## Listen (the only real test)",
          f"- Whole file A/B at equal gain: `{stem}_orig_listen.wav` vs `{stem}_fixed_listen.wav`",
          "- Per region: `regions/rN_before.wav` vs `regions/rN_after.wav` (0.75 s of context each side)",
          "- Questions for the ear: is the flagged thing gone? Did the fix change the music (a different note, a missing hit)? Can you hear the seam?",
          "", "Heuristic detectors flag candidates, not verdicts: an intentional riser or noise sweep can be flagged as a 'hiss burst'."]
    (run / "SCORE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:14 + len(rows)]))


if __name__ == "__main__":
    main()
