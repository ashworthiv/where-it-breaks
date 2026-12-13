#!/usr/bin/env python3
"""Whole-file 'HF floor' pass (passage mode over the entire file) + before/after detector counts.
Usage: wholefile.py METHOD OFFSET [--wide] ARTIFACTS.json [ARTIFACTS.json ...]"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer")); import detect as D
method, off = sys.argv[1], sys.argv[2]
wide = "--wide" in sys.argv
arts = [a for a in sys.argv[3:] if a != "--wide"]
outdir = ROOT / "fixer/evidence/proto_dsp/wholefile"; rows = []
for art in arts:
    j = json.loads(Path(art).read_text())
    subprocess.run([sys.executable, str(Path(__file__).parent / "hf_restore.py"), art, "--method", method, "--offset", off,
                    "--t0", "0", "--t1", str(j["duration_s"] + 1), "--passage", "--out", str(outdir)] + (["--wide"] if wide else []), check=True, capture_output=True)
    src = Path(j["file"]); stem = src.parent.name + "__" + src.stem
    tag = "passage_" + ("wide_" if wide else "") + f"{method}_{'m' if float(off) < 0 else 'p'}{abs(float(off)):g}"
    p = outdir / stem / f"{tag}_full.wav"
    a = D.analyse(p)
    y, _ = sf.read(str(src), always_2d=True); z, _ = sf.read(str(p), always_2d=True)
    add = z - y
    rel = 20 * np.log10(np.sqrt(np.mean(add ** 2)) / np.sqrt(np.mean(y ** 2)))
    touched = np.mean(np.abs(add).max(1) > 10 ** (-80 / 20))
    r = dict(file=stem, before={k: j["frames_flagged"][k] for k in ("hf_collapse", "hiss_burst", "glitch")},
             after={k: a["frames_flagged"][k] for k in ("hf_collapse", "hiss_burst", "glitch")},
             added_vs_program_db=round(float(rel), 1), samples_changed_over_minus80dBFS=round(float(touched), 3))
    rows.append(r); print(r)
(outdir / f"WHOLEFILE_{'wide_' if wide else ''}{method}_{off}.json").write_text(json.dumps(rows, indent=1))
