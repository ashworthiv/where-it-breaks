#!/usr/bin/env python3
"""is 04's "73 % periodic" an SA3 trait or what any groove does? Same classifier, human masters.

Re-implements 04_barlag.py's check() (HF/mid of the 4096-sample window at ±1/2/4 bars vs the median of the
±20-frame context, flagged frames excluded; periodic = at least half of the copies < -9 dB; isolated = ≤1 dark)
and applies it to (a) the SA3 t2a originals in fixer/runs/scan and (b) human masters run through detect.analyse.
Bar = 4 beats; BPM from prompt (SA3) or filename, else librosa tempo (human).
Usage: .venv/bin/python fixer/evidence/scripts/measure_barlag_human.py   (~1-2 min)
"""
import glob, json, re, sys, collections, tempfile
from pathlib import Path
import numpy as np, soundfile as sf, librosa

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer")); sys.path.insert(0, str(ROOT / "fixer/evidence/scripts"))
import detect  # noqa: E402
from measure_rates import HUMAN  # noqa: E402
SR, FR = 44100, 4096
win = np.hanning(FR); fr = np.fft.rfftfreq(FR, 1 / SR)
HFm = (fr >= 10000) & (fr < 16000); MIDm = (fr >= 1000) & (fr < 5000)


def rat(m, s):
    if s < 0 or s + FR > len(m):
        return None
    P = np.abs(np.fft.rfft(m[s:s + FR] * win)) ** 2 + 1e-12
    return 10 * np.log10(P[HFm].sum() / P[MIDm].sum())


def classify(m, res, bpm, lags=(-4, -2, -1, 1, 2, 4)):
    bar = int(round(4 * 60 / bpm * SR)); n = res["latent_frames"]
    ratio = np.array(res["curves"]["hf_ratio_db"]); med = np.array(res["curves"]["hf_ratio_local_med"])
    hc = [x for x in res["regions"] if "hf_collapse" in x["types"]]
    flagged = set(j for x in hc for j in range(*x["frames"]))
    out = []
    for x in hc:
        a, b = x["frames"]; i = a + int(np.argmin(ratio[a:b] - med[a:b])); s = min(i * FR, len(m) - FR)
        ctx = [rat(m, j * FR) for j in range(max(0, i - 20), min(n - 1, i + 21)) if j not in flagged and abs(j - i) > 1]
        cr = np.median([c for c in ctx if c is not None])
        devs = [rat(m, s + k * bar) for k in lags]
        devs = [d - cr for d in devs if d is not None]
        dk = sum(d < -9 for d in devs)
        out.append("periodic" if devs and dk >= len(devs) / 2 else ("isolated" if dk <= 1 else "mid"))
    return out


def summary(name, per_file):
    allc = [c for v in per_file.values() for c in v]
    C = collections.Counter(allc); n = len(allc)
    fw = np.mean([np.mean([c == "periodic" for c in v]) for v in per_file.values() if v])
    print(f"{name}: events {n}, files {sum(bool(v) for v in per_file.values())} | periodic {C['periodic']}/{n} = {C['periodic']/max(n,1):.0%} "
          f"| isolated {C['isolated']} ({C['isolated']/max(n,1):.0%}) | file-weighted periodic {fw:.0%}")
    return dict(counts=dict(C), n=n, file_weighted=float(fw))


def main():
    sa3 = {}
    for f in sorted(glob.glob(str(ROOT / "fixer/runs/scan/*t2a_*.artifacts.json"))):
        res = json.load(open(f))
        side = ROOT / res["file"].replace(".wav", ".json")
        bpm = (json.load(open(side)).get("spec") or {}).get("bpm") if side.exists() else None
        if not bpm or not any("hf_collapse" in r["types"] for r in res["regions"]):
            continue
        m = sf.read(str(ROOT / res["file"]), always_2d=True)[0].mean(1)
        sa3[Path(f).name] = classify(m, res, float(bpm))
    hum = {}
    for p, _ in HUMAN:
        if not p.exists():
            continue
        y = np.atleast_2d(librosa.load(str(p), sr=SR, mono=False)[0]).T
        if len(y) < SR * 20:
            continue
        tmp = Path(tempfile.gettempdir()) / "measure_h.wav"; tmp.parent.mkdir(parents=True, exist_ok=True)
        sf.write(tmp, y, SR, subtype="FLOAT")
        res = detect.analyse(tmp)
        mm = re.search(r"(\d{2,3}) ?bpm", p.name, re.I)
        bpm = float(mm.group(1)) if mm else float(np.atleast_1d(librosa.beat.beat_track(y=y.mean(1), sr=SR)[0])[0])
        hum[p.name] = classify(y.mean(1), res, bpm)
        print(f"  {p.name[:50]:50s} bpm {bpm:6.1f} {collections.Counter(hum[p.name])}", file=sys.stderr)
    out = dict(sa3_t2a=summary("SA3 t2a originals (scan)", sa3), human=summary("Human masters (9)", hum))
    (ROOT / "fixer/evidence/data/measure_barlag_human.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
