#!/usr/bin/env python3
"""Prototype: "borrow from yourself" band-split repair for hf_collapse (CPU only, no SA3).

For each hf_collapse region: keep the region's own audio below FC (notes, bass, chords untouched), and replace
the band above FC with the same band from the best HEALTHY rhythmic copy elsewhere in the file (lags of
±0.5/1/2 beats and ±1/2 bars at the prompt BPM), aligned to the sample by cross-correlating the 2–FC kHz
envelope, level-matched to the HF of the surrounding music, with 20 ms ramps. Then re-runs detect.analyse.

Usage: .venv/bin/python fixer/evidence/scripts/borrow_hf.py fixer/runs/scan/<stem>.artifacts.json [...] --out DIR
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer"))
import detect  # noqa: E402

SR, FR = 44100, 4096
FC = 7000.0
RAMP = int(0.020 * SR)
HFm = lambda f: (f >= 10000) & (f < 16000)
MIDm = lambda f: (f >= 1000) & (f < 5000)


def split(x):
    sos = butter(6, FC, btype="low", fs=SR, output="sos")
    lo = sosfiltfilt(sos, x, axis=0)
    return lo, x - lo                       # complementary: lo + hi == x exactly


def hf_mid(m):
    P = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2 + 1e-12
    f = np.fft.rfftfreq(len(m), 1 / SR)
    return 10 * np.log10(P[HFm(f)].sum() / P[MIDm(f)].sum())


def env(x, lo_hz, hi_hz, hop=32):
    sos = butter(4, [lo_hz, hi_hz], btype="band", fs=SR, output="sos")
    e = np.abs(sosfiltfilt(sos, x))
    n = len(e) // hop
    return np.log(e[: n * hop].reshape(n, hop).mean(1) + 1e-6)


def repair_file(art_path: Path, out: Path):
    res = json.loads(art_path.read_text())
    src = ROOT / res["file"]
    try:
        bpm = float((json.loads(src.with_suffix(".json").read_text()).get("spec") or {}).get("bpm") or 0)
    except FileNotFoundError:
        bpm = 0
    if not bpm:
        return None
    y, _ = sf.read(str(src), always_2d=True, dtype="float64")
    m = y.mean(1)
    lo, hi = split(y)
    beat = 60 / bpm * SR
    ratio = np.array(res["curves"]["hf_ratio_db"]); med = np.array(res["curves"]["hf_ratio_local_med"])
    regs = [r for r in res["regions"] if "hf_collapse" in r["types"]]
    flagged = np.zeros(res["latent_frames"], bool)
    for r in regs:
        flagged[r["frames"][0]:r["frames"][1]] = True
    fixed = y.copy(); log = []
    for r in regs:
        a, b = r["frames"]
        i = a + int(np.argmin(ratio[a:b] - med[a:b]))
        # repair span: the flagged frames of this region (not the padding), ±10 ms
        fl = [j for j in range(a, b) if ratio[j] - med[j] < -6] or [i]
        A = max(0, fl[0] * FR - 441); B = min(len(y), (fl[-1] + 1) * FR + 441)
        ctx = [j for j in range(max(0, i - 20), min(len(ratio), i + 21)) if not flagged[j]]
        ctx_ratio = float(np.median(ratio[ctx])) if ctx else float(med[i])
        # reference envelope (2 kHz..FC) around the span: ±1 beat, the part of the groove that survived
        W = int(beat)
        q0, q1 = max(0, A - W), min(len(m), B + W)
        eq = env(m[q0:q1], 2000, FC - 500)
        best = None
        for k in (-0.5, 0.5, -1, 1, -2, 2, -4, 4, -8, 8):
            nominal = int(round(k * beat))
            for _ in [0]:
                # search ±60 ms around the nominal lag at 32-sample (0.7 ms) resolution
                cands = []
                for d in range(-int(0.06 * SR) // 32, int(0.06 * SR) // 32 + 1):
                    lag = nominal + d * 32
                    if q0 + lag < 0 or q1 + lag > len(m):
                        continue
                    ed = env(m[q0 + lag:q1 + lag], 2000, FC - 500) if False else None
                    cands.append(lag)
                if not cands:
                    continue
                # coarse: compute donor envelope once over the widest window, then slide
                lo_l, hi_l = cands[0], cands[-1]
                big = env(m[q0 + lo_l:q1 + hi_l], 2000, FC - 500)
                n = len(eq); zq = (eq - eq.mean()) / (eq.std() + 1e-9)
                scores = []
                for s in range(0, len(big) - n + 1):
                    seg = big[s:s + n]; scores.append(float((zq * (seg - seg.mean()) / (seg.std() + 1e-9)).mean()))
                s = int(np.argmax(scores)); lag = lo_l + s * 32
                fA, fB = (A + lag) // FR, (B + lag) // FR + 1
                if fA < 0 or fB > len(ratio) or flagged[max(0, fA):fB].any():
                    continue
                donor_dev = hf_mid(m[A + lag:B + lag]) - ctx_ratio
                if donor_dev < -3:
                    continue
                cand = (scores[s], k, lag, donor_dev)
                if best is None or cand[0] > best[0]:
                    best = cand
        if best is None:
            log.append(dict(t=round(A / SR, 3), status="no healthy donor")); continue
        score, k, lag, donor_dev = best
        # level-match the borrowed HF to the HF of the surrounding context (±1 s, excluding the span)
        cidx = np.r_[np.arange(max(0, A - SR), A), np.arange(B, min(len(y), B + SR))]
        g_ctx = np.sqrt(np.mean(hi[cidx] ** 2)); g_don = np.sqrt(np.mean(hi[max(0, A + lag - SR):A + lag] ** 2) + 1e-12)
        # gain: bring the span's HF/mid ratio back to the context median (never brighter than the context)
        def bandp(x, lo_hz, hi_hz):
            P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2; f = np.fft.rfftfreq(len(x), 1 / SR)
            return P[(f >= lo_hz) & (f < hi_hz)].sum() + 1e-12
        hd = hi[A + lag:B + lag].mean(1); md = lo[A:B].mean(1)
        g_ratio = np.sqrt(10 ** (ctx_ratio / 10) * bandp(md, 1000, 5000) / bandp(hd, 10000, 16000))
        g = float(np.clip(min(g_ratio, 2 * g_ctx / (g_don + 1e-12)), 0.25, 4.0))
        w = np.ones(B - A); w[:RAMP] = np.sin(np.linspace(0, np.pi / 2, RAMP)) ** 2; w[-RAMP:] = w[:RAMP][::-1]
        fixed[A:B] = lo[A:B] + (1 - w)[:, None] * hi[A:B] + w[:, None] * g * hi[A + lag:B + lag]
        pad = int(0.75 * SR)
        stem = art_path.name.replace(".artifacts.json", "")
        d = out / stem; d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"t{A / SR:07.2f}_before.wav", y[max(0, A - pad):B + pad], SR, subtype="FLOAT")
        log.append(dict(t=round(A / SR, 3), span_ms=round((B - A) / SR * 1000), lag_beats=k, lag_samples=int(lag),
                        env_corr=round(score, 3), donor_dev_db=round(donor_dev, 1), hf_gain=round(g, 2),
                        dev_before=round(hf_mid(m[A:B]) - ctx_ratio, 1),
                        dev_after=round(hf_mid(fixed[A:B].mean(1)) - ctx_ratio, 1), status="patched"))
    stem = art_path.name.replace(".artifacts.json", "")
    d = out / stem; d.mkdir(parents=True, exist_ok=True)
    for e in log:
        if e["status"] == "patched":
            A = int(e["t"] * SR); pad = int(0.75 * SR)
            sf.write(d / f"t{A / SR:07.2f}_after.wav", fixed[max(0, A - pad):A + int(0.3 * SR) + pad], SR, subtype="FLOAT")
    fpath = d / (src.stem + "_borrow.wav"); sf.write(fpath, fixed, SR, subtype="FLOAT")
    after = detect.analyse(fpath)
    still = [rr for rr in after["regions"] if "hf_collapse" in rr["types"]]
    for e in log:
        e["still_flagged"] = any(rr["start_s"] - 0.1 <= e["t"] <= rr["end_s"] + 0.1 for rr in still) if e["status"] == "patched" else None
    resid = fixed.copy()
    summary = dict(file=res["file"], bpm=bpm, regions=len(regs), patched=sum(e["status"] == "patched" for e in log),
                   cleared=sum(e.get("still_flagged") is False for e in log), new_hf_flags_total=len(still), log=log)
    (d / "borrow.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("arts", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    allr = []
    for p in a.arts:
        s = repair_file(Path(p), out)
        if s:
            allr.append(s); print(f"{Path(p).name[:60]:60s} hf regions {s['regions']:3d} patched {s['patched']:3d} cleared {s['cleared']:3d}")
    (out / "summary.json").write_text(json.dumps(allr, indent=1))
    R = sum(s["regions"] for s in allr); P = sum(s["patched"] for s in allr); C = sum(s["cleared"] for s in allr)
    print(f"TOTAL regions {R} patched {P} ({P / max(R,1):.0%}) cleared by detector {C} ({C / max(R,1):.0%})")
