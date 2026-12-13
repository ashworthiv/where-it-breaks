#!/usr/bin/env python3
"""audit the regen / regen_bo4 success numbers (3/16, 7/18 = 39%) and the best-of-N selection proxy.

Read-only. Uses runs/*/score.json + regen.json, and re-runs detect.analyse on two files to explain
"cleared" regions whose depth is still < -20 dB.
Usage: .venv/bin/python fixer/evidence/scripts/measure_regen_metric.py   (~30 s)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer"))
import detect  # noqa: E402


def load(run):
    rows = []
    for d in sorted((ROOT / "fixer/runs" / run).iterdir()):
        if not (d / "score.json").exists():
            continue
        s = json.loads((d / "score.json").read_text()); g = json.loads((d / "regen.json").read_text())
        for r, gr in zip(s["regions"], g["regions"]):
            if "hf_collapse" not in r["types"]:
                continue
            rows.append(dict(stem=d.name, t=round(r["start_s"], 2), before=r["before"]["hf_ratio_dev_db"],
                             after=r["after"]["hf_ratio_dev_db"], cleared="hf_collapse" not in r["after"]["still_flagged"],
                             gap=gr.get("hf_gap_to_context_db")))
    return rows


def main():
    R, B = load("regen"), load("regen_bo4")
    for name, rows in (("regen (1 seed)", R), ("regen_bo4 (best of 4)", B)):
        n = len(rows); c = sum(r["cleared"] for r in rows)
        d9 = sum(r["after"] > -9 for r in rows); d20 = sum(r["cleared"] and r["after"] < -20 for r in rows)
        print(f"{name}: hf regions {n} | 'cleared' (not still flagged) {c}/{n} = {c/n:.0%} | depth after > -9 dB {d9}/{n} | 'cleared' but still < -20 dB {d20}")
    key = lambda r: (r["stem"], r["t"])
    shared = sorted(set(map(key, R)) & set(map(key, B)))
    Rm = {key(r): r for r in R}; Bm = {key(r): r for r in B}
    print(f"shared regions: {len(shared)} (regen has {len(R)}, bo4 has {len(B)})")
    for nm, M in (("regen", Rm), ("bo4", Bm)):
        print(f"  on shared set, {nm}: cleared {sum(M[k]['cleared'] for k in shared)}, depth>-9 {sum(M[k]['after']>-9 for k in shared)}, "
              f"median change {np.median([M[k]['after']-M[k]['before'] for k in shared]):+.1f} dB")
    # proxy validity: regen.py's hf_mid_db gap (selection metric) vs detector per-frame depth (scoring metric)
    gb = [r["gap"]["before"] for r in B]; db = [r["before"] for r in B]
    rho, p = spearmanr(gb, db)
    print(f"bo4 selection proxy |hf_mid_db gap| before vs detector depth before: spearman {rho:.2f} (p={p:.2g}); "
          f"proxy gap median {np.median(gb):.1f} dB vs detector depth median {np.median(db):.1f} dB")
    impr_proxy = [r["gap"]["before"] - r["gap"]["chosen"] for r in B]; impr_det = [r["after"] - r["before"] for r in B]
    rho2, p2 = spearmanr(impr_proxy, impr_det)
    print(f"proxy improvement of chosen cand vs detector improvement: spearman {rho2:.2f} (p={p2:.2g})")
    chosen_worse = sum(r["gap"]["chosen"] > r["gap"]["before"] for r in B)
    print(f"bo4: chosen candidate is WORSE than the original on its own selection proxy in {chosen_worse}/{len(B)} regions (it splices anyway)")
    # why does a -25 dB frame count as cleared? inspect one
    for stem, t in (("09_retail_instore_broadcast_safe__p1_s11_t2a_180s", 102.35), ("04_library_alt_mixes__p1_s33_t2a_120s", 84.24)):
        f = ROOT / "fixer/runs/regen" / stem / (stem.split("__")[1] + "_fixed.wav")
        res = detect.analyse(f); c = res["curves"]
        ratio, med = np.array(c["hf_ratio_db"]), np.array(c["hf_ratio_local_med"])
        i0 = int(round(t * 44100 / 4096))
        sd = detect.rolling(ratio, detect.CONTEXT, lambda a: 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-6)
        lv = np.array(c["level_db"]); act = lv > np.median(lv) + detect.TH["silence_rel_db"]
        for i in range(i0, i0 + 3):
            print(f"  {stem[:24]} frame {i}: dev {ratio[i]-med[i]:+.1f} dB, robust z {(ratio[i]-med[i])/sd[i]:+.2f}, active {bool(act[i])}, MAD {sd[i]:.1f}")


if __name__ == "__main__":
    main()
