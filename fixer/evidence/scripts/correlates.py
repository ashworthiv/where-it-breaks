#!/usr/bin/env python3
"""What do hf_collapse events correlate with? Exposure-normalised rates by position, brief, seed, duration;
permutation tests for SAME-L decode-seam alignment and beat locking. Reads fixer/evidence/data/{events,per_file}.json."""
import json, math, collections
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; D = ROOT / "fixer/evidence/data"
ev = [e for e in json.loads((D / "events.json").read_text()) if "_source_stem" not in e["file"]]
pf = [p for p in json.loads((D / "per_file.json").read_text()) if "_source_stem" not in p["file"]]
FR = 4096 / 44100
rng = np.random.default_rng(0)
# 1. position: events per active minute by absolute 30 s bin and by relative decile
bins = np.arange(0, 181, 30); ex = np.zeros(len(bins) - 1); cnt = np.zeros(len(bins) - 1)
rex = np.zeros(5); rcnt = np.zeros(5)
for p in pf:
    n = p["frames"]; t = np.arange(n) * FR
    act = np.array(p["tot_curve"]) > np.median(p["tot_curve"]) - 25
    ex += np.histogram(t[act], bins=bins)[0] * FR / 60
    rex += np.histogram((t / p["duration"])[act], bins=5, range=(0, 1))[0] * FR / 60
for e in ev:
    cnt += np.histogram([e["start_s"]], bins=bins)[0]; rcnt += np.histogram([e["rel_pos"]], bins=5, range=(0, 1))[0]
print("events per active minute by absolute time:", {f"{bins[i]}-{bins[i+1]}s": round(cnt[i] / ex[i], 2) for i in range(len(ex)) if ex[i]})
print("  exposure minutes:", ex.round(1).tolist())
print("events per active minute by fraction of file (quintiles):", (rcnt / rex).round(2).tolist())
# 2. brief, seed, duration, prompt
def rate(key):
    m = collections.defaultdict(lambda: [0.0, 0, 0, 0])
    for p in pf:
        k = key(p); m[k][0] += p["duration"] / 60; m[k][1] += p["events"]; m[k][2] += 1; m[k][3] += p["events"] > 0
    return {k: f"{v[1]/v[0]:.2f}/min ({v[3]}/{v[2]} files)" for k, v in sorted(m.items(), key=lambda t: str(t[0]))}
print("\nby brief:"); [print("  ", k, v) for k, v in rate(lambda p: p["brief"]).items()]
print("by seed:", rate(lambda p: p["seed"]))
print("by duration bucket:", rate(lambda p: "<=15s" if p["duration"] <= 15 else "16-60s" if p["duration"] <= 60 else ">60s"))
# deep events (< -20 dB) by brief
deep = collections.Counter(e["brief"] for e in ev if e["depth_db"] < -20)
print("events deeper than -20 dB by brief:", deep.most_common())
# file brightness vs events (Spearman)
from scipy.stats import spearmanr, binomtest
x = [p["hf_mid_median_db"] for p in pf]; y = [p["events"] / (p["duration"] / 60) for p in pf]
print("Spearman(file median HF/mid ratio, events/min):", spearmanr(x, y))
# 3. seam test: SAME-L chunk seams at frames 136+128k (MLX decode_chunked, chunk 128, overlap 8)
obs = 0; exp = 0.0; nev = 0
byfile = {p["file"]: p for p in pf}
for e in ev:
    p = byfile[e["file"]]; n = p["frames"]; T = math.ceil((p["duration"] + 6) * 44100 / 4096)
    if T <= 144: continue
    seams = np.arange(136, T, 128); s = int(round(e["start_s"] / FR)); nev += 1
    obs += np.min(np.abs(seams - s)) <= 1
    exp += np.mean([np.min(np.abs(seams - j)) <= 1 for j in range(n)])
print(f"\nseam test: events within ±1 frame of a SAME-L chunk seam: {obs} of {nev}, expected {exp:.1f} if uniform;"
      f" binomial p = {binomtest(int(obs), nev, exp / nev, alternative='greater').pvalue:.3g}")
# 4. beat locking (onset beat phase in quarters) and latent-grid phase
bp = np.array([e["beat_phase"] for e in ev if "beat_phase" in e])
q = np.histogram(bp, bins=4, range=(0, 1))[0]
from scipy.stats import chisquare
print("beat-phase quartiles", q.tolist(), "chi2 p =", f"{chisquare(q).pvalue:.2g}")
ph = np.array([e["onset_phase_in_latent"] for e in ev if "onset_phase_in_latent" in e])
q2 = np.histogram(ph, bins=4, range=(0, 1))[0]
print("latent-grid phase quartiles", q2.tolist(), "chi2 p =", f"{chisquare(q2).pvalue:.2g}")
# 5. clipping
print("events with clipping within ±1.9 s:", f"{np.mean([e['clip_near'] for e in ev]):.2f}",
      "| files that clip:", f"{np.mean([p['clipped_samples']>0 for p in pf]):.2f}")
