#!/usr/bin/env python3
"""recompute human-vs-SA3 hf_collapse rates with FILE-LEVEL uncertainty, and widen the human control.

Read-only. Reuses detect_v2_barsync.analyse (v1 + v2) unchanged. SA3 side: the 96 de-duplicated originals
(same ORIG_MODES filter as 01). Human side: 01's 4 files with events + 5 more of my own WAV productions
(BPM parsed from the filename and used as start_bpm, the same seeding SA3 gets from its prompt).
Also logs loudness confounds (RMS dBFS, crest dB, median HF/mid) per file.

Usage: .venv/bin/python fixer/evidence/scripts/measure_rates.py  [--sa3-cache]   (~2 min on M1 Max CPU)
Writes fixer/evidence/data/measure_rates.json
"""
import json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer/evidence/scripts"))
from detect_v2_barsync import analyse, ORIG_MODES  # noqa: E402
SR = 44100
LIB = Path("HUMAN_REFS_DIR")  # private, not in repo
HUMAN = [  # (path, set) — "01" = 01's control, "new" = added here (all my own productions, analysis only)
    (Path("human_ref_A.wav"), "01"),
    (LIB / "human_ref_B.wav", "01"),
    (LIB / "human_ref_C.wav", "01"),
    (LIB / "human_ref_D.mp3", "01"),
    (LIB / "human_ref_E 110bpm.wav", "new"),
    (LIB / "human_ref_F 80bpm.wav", "new"),
    (LIB / "human_ref_G 102bpm.wav", "new"),
    (LIB / "human_ref_H 105bpm.wav", "new"),
    (LIB / "human_ref_I 121bpm.wav", "new"),
]


def conf(y):
    m = y.mean(1)
    rms = 20 * np.log10(np.sqrt(np.mean(m ** 2)) + 1e-12)
    return round(float(rms), 1), round(float(20 * np.log10(np.abs(m).max() + 1e-12) - rms), 1)


def row(p, y, bpm, tag):
    F, ev1, ev2, base, beat = analyse(y, bpm)
    rms, crest = conf(y)
    act = F["active"]
    return dict(file=str(p), set=tag, minutes=len(y) / SR / 60, v1=len(ev1), v2=len(ev2), bpm_seed=bpm,
                bpm_tracked=round(60 * SR / beat, 1), rms_db=rms, crest_db=crest,
                hfmid_med=round(float(np.median(F["ratio"][act])), 1))


def boot_ratio(a, b, key, n=4000, seed=0):
    """Pooled-rate ratio a/b with files resampled (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    ea, ma = np.array([r[key] for r in a]), np.array([r["minutes"] for r in a])
    eb, mb = np.array([r[key] for r in b]), np.array([r["minutes"] for r in b])
    out = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); j = rng.integers(0, len(b), len(b))
        rb = eb[j].sum() / mb[j].sum()
        if rb > 0:
            out.append((ea[i].sum() / ma[i].sum()) / rb)
    return round(float(ea.sum() / ma.sum() / (eb.sum() / mb.sum())), 2), [round(float(x), 2) for x in np.percentile(out, [2.5, 97.5])]


def main():
    sa3 = []
    for p in sorted((ROOT / "audit/outputs").rglob("*.wav")):
        side = p.with_suffix(".json")
        if "_fixed" in p.name or "_source_stem" in p.name or not side.exists():
            continue
        s = json.loads(side.read_text())
        if s.get("mode") not in ORIG_MODES:
            continue
        y = sf.read(str(p), always_2d=True, dtype="float32")[0]
        sa3.append(row(p.relative_to(ROOT), y, (s.get("spec") or {}).get("bpm"), "sa3:" + p.parent.name[:2]))
    hum = []
    for p, tag in HUMAN:
        if not p.exists():
            print("missing", p, file=sys.stderr); continue
        m = re.search(r"(\d{2,3}) ?bpm", p.name, re.I)
        y = np.atleast_2d(librosa.load(str(p), sr=SR, mono=False)[0]).T.astype(np.float32)
        if len(y) < SR * 20:
            print("skip (unreadable/short)", p.name, file=sys.stderr); continue
        hum.append(row(p.name, y, float(m.group(1)) if m else None, "human-" + tag))
        r = hum[-1]; print(f"{p.name[:55]:55s} {r['minutes']:.2f}m v1 {r['v1']:3d} v2 {r['v2']:3d} seed {r['bpm_seed']} trk {r['bpm_tracked']} rms {r['rms_db']} crest {r['crest_db']}", file=sys.stderr)
    res = dict(sa3=sa3, human=hum)
    S = lambda rs, k: f"{sum(r[k] for r in rs)/sum(r['minutes'] for r in rs):.2f}/min"
    h01 = [r for r in hum if r["set"] == "human-01"]
    for name, H in (("human (01's 4 files w/ events)", h01), ("human (all 9)", hum)):
        for k in ("v1", "v2"):
            rr, ci = boot_ratio(sa3, H, k)
            print(f"{k}: SA3 {S(sa3,k)} ({len(sa3)} files) vs {name} {S(H,k)} | SA3/human = {rr}, 95% file-bootstrap CI {ci}")
            res[f"ratio_{k}_{len(H)}"] = dict(ratio=rr, ci=ci)
    for k in ("rms_db", "crest_db", "hfmid_med"):
        print(f"{k}: SA3 median {np.median([r[k] for r in sa3]):.1f} | human median {np.median([r[k] for r in hum]):.1f}")
    # within-SA3 confound: crest vs v1 rate
    from scipy.stats import spearmanr
    rate = [r["v1"] / r["minutes"] for r in sa3]
    for k in ("crest_db", "rms_db", "hfmid_med"):
        rho, p = spearmanr([r[k] for r in sa3], rate); print(f"SA3 spearman({k}, v1/min) = {rho:.2f} p={p:.2g}")
    oct_err = [r for r in sa3 + hum if r["bpm_seed"] and abs(np.log2(r["bpm_tracked"] / r["bpm_seed"])) > 0.25]
    print(f"beat tracker off the seed BPM by >~19% (octave/ratio errors) in {len(oct_err)} files:",
          [(Path(r['file']).name[:30], r['bpm_seed'], r['bpm_tracked']) for r in oct_err][:12])
    (ROOT / "fixer/evidence/data/measure_rates.json").write_text(json.dumps(res, indent=0, default=str))


if __name__ == "__main__":
    main()
