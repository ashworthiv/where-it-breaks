#!/usr/bin/env python3
"""Blind ear test v2 .

Sets   : SA3-F  (SA3 flagged worst frame)            target 24
         SA3-C  (same bar position, unflagged bar, same file as an F)   24
         HUM-F  (human master flagged frame, passed through SA3 SAME-L encode->decode)   12
         HUM-C  (human, same bar position, unflagged, also round-tripped)   12
         P      (positive control: SA3 unflagged clip + synthetic 93 ms, -18 dB cut above 5 kHz, 5 ms fades)  12
         repeat (exact duplicates of earlier clips under new names)   8
Clips  : 2 bars centred on the target, 10 ms fades, RMS-matched to -20 dBFS (peak cap -1 dBFS), 24-bit/44.1k stereo.
Output : fixer/evidence/ear_test_v2/{NN_xxxxxx.wav, KEY_do_not_open.csv, answers.csv}   (gitignored; human audio = local only)

Human spans are round-tripped on the MLX CPU device by same_roundtrip.py (cached in data/roundtrip_v2/). No generation.

Usage: .venv/bin/python fixer/evidence/scripts/make_ear_test_v2.py [--seed 11] [--out DIR]
"""
from __future__ import annotations

import argparse, csv, json, random, subprocess, sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "fixer/evidence/scripts"))
from collapse_census import SR, FRAME  # noqa: E402
from detect_v2_barsync import analyse, fine_ratio_4096, H, SUB  # noqa: E402

D = ROOT / "fixer/evidence/data"
RT_DIR = D / "roundtrip_v2"
MLX_PY = ROOT / "vendor/stable-audio-3/optimized/mlx/.venv/bin/python"
TARGET_RMS, PEAK_CAP = -20.0, -1.0
WIN_S = 20.0                 # human round-trip window length
HUMAN_MIN_START = 20.0       # never use the first 20 s of a human track
K_ORDER = [2, -2, 3, -3, 1, -1, 4, -4]
N_TARGET = dict(sa3_F=24, sa3_C=24, hum_F=12, hum_C=12, P=12, repeat=8)


# ---------------------------------------------------------------- per-file analysis
class Src:
    def __init__(self, path: str, human: bool):
        self.path, self.human = path, human
        p = Path(path)
        if human:
            y = np.atleast_2d(librosa.load(path, sr=SR, mono=False)[0]).T
            bpm = None
        else:
            y = sf.read(path, always_2d=True, dtype="float32")[0]
            side = p.with_suffix(".json")
            bpm = (json.loads(side.read_text()).get("spec") or {}).get("bpm") if side.exists() else None
        self.dur = len(y) / SR
        F, ev1, ev2, base, beat = analyse(y, bpm)
        self.F, self.ev2, self.base = F, ev2, base
        self.beat_s = beat / SR; self.bar_s = 4 * self.beat_s; self.bpm = 60 / self.beat_s
        self.hf, self.mid = fine_ratio_4096(F["mono"])
        self.bar_h = 4 * beat / H
        self.ev_times = [self.worst_t(s, e) for s, e in ev2]

    def worst_t(self, s, e):
        d = self.F["ratio"][s:e] - self.base[s:e]
        i = s + int(np.nanargmin(d))
        return (i + 0.5) * FRAME / SR

    def _win_db(self, c0):
        c0 = int(round(c0))
        if c0 < 0 or c0 + SUB > len(self.hf):
            return np.nan
        return 10 * np.log10(self.hf[c0:c0 + SUB].mean() / self.mid[c0:c0 + SUB].mean())

    def dev_db(self, t):
        """HF/mid ratio at the latent frame holding t, minus the median of the same bar position +-1..4 bars."""
        c = (int(t * SR) // FRAME) * SUB
        v = self._win_db(c)
        ref = [self._win_db(c + k * self.bar_h) for k in list(range(-4, 0)) + list(range(1, 5))]
        ref = [r for r in ref if np.isfinite(r)]
        return np.nan if (len(ref) < 3 or not np.isfinite(v)) else v - float(np.median(ref))

    def flagged_near(self, t, frames=1):
        i = int(t * SR) // FRAME
        fl = self.F["flag"]
        return bool(fl[max(0, i - frames):i + frames + 1].any())

    def event_in(self, a, b):
        return [t for t in self.ev_times if a <= t <= b]

    def half(self):
        return self.bar_s  # 2 bars centred -> +-1 bar


def pick_C(src: Src, tF, used, ks=K_ORDER, bounds=None, min_start=0.0):
    """Unflagged clip centre at tF + k bars, dev > -3 dB, no v2 event inside its 2-bar span, >=2 bars from used centres."""
    h = src.half()
    for k in ks:
        t = tF + k * src.bar_s
        a, b = t - h, t + h
        lo, hi = (bounds if bounds else (0.0, src.dur))
        if a < max(lo, min_start) + 0.05 or b > hi - 0.05:
            continue
        if src.flagged_near(t, 2) or src.event_in(a, b):
            continue
        d = src.dev_db(t)
        if not np.isfinite(d) or d <= -3.0:
            continue
        if any(abs(t - u) < 2 * src.bar_s for u in used):
            continue
        return t, k, d
    return None


def dedupe(times, gap):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] >= gap:
            out.append(t)
    return out


# ---------------------------------------------------------------- audio
def rt_name(path, start):
    p = Path(path)
    return p.parent.name[:12] + "__" + p.stem[:40].replace(" ", "_") + f"@{float(start):g}"


def ensure_roundtrips(specs):
    todo = [(p, s) for p, s in specs if not (RT_DIR / f"{rt_name(p, s)}_rt.wav").exists()]
    if not todo:
        return
    print(f"round-tripping {len(todo)} human windows ({WIN_S:g} s each) on MLX CPU ...", flush=True)
    cmd = [str(MLX_PY), str(ROOT / "fixer/evidence/scripts/same_roundtrip.py"), "--decoder", "same-l", "--device", "cpu",
           "--seconds", str(WIN_S), "--out", str(RT_DIR), "--cwd", str(ROOT)] + [f"{p}@{s:g}" for p, s in todo]
    subprocess.run(cmd, check=True, timeout=25 * 60)


def lag_of(x, y):
    """samples by which y lags x (mono xcorr, +-4096)."""
    n = min(len(x), len(y), SR * 8); a, b = x[:n].mean(1), y[:n].mean(1)
    f = np.fft.irfft(np.fft.rfft(b, 2 * n) * np.conj(np.fft.rfft(a, 2 * n)))
    f = np.concatenate([f[-4096:], f[:4097]])
    return int(np.argmax(f)) - 4096


_hp = butter(4, 5000, btype="highpass", fs=SR, output="sos")


def add_hole(y, c):
    """93 ms, -18 dB cut above 5 kHz, 5 ms raised-cosine ramps inside the 93 ms, centred on sample c."""
    L, r = int(round(0.093 * SR)), int(round(0.005 * SR))
    env = np.ones(L); ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    env[:r] = ramp; env[-r:] = ramp[::-1]
    g = np.zeros(len(y)); a = c - L // 2; g[a:a + L] = env
    gain = 1 - g * (1 - 10 ** (-18 / 20))
    hp = sosfiltfilt(_hp, y, axis=0)
    return y + (gain[:, None] - 1) * hp


def finish(y):
    """10 ms fades, RMS-match to TARGET_RMS, cap peak at PEAK_CAP. Returns (clip, info)."""
    y = y.copy(); n = int(0.010 * SR); w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    y[:n] *= w[:, None]; y[-n:] *= w[::-1][:, None]
    rms = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)
    g = TARGET_RMS - rms; y = y * 10 ** (g / 20)
    pk = 20 * np.log10(np.abs(y).max() + 1e-12); note = ""
    if pk > PEAK_CAP:
        g2 = PEAK_CAP - pk; y *= 10 ** (g2 / 20); g += g2
        note = f"LOWERED {g2:.1f} dB to hold peak {PEAK_CAP} dBFS (rms now {TARGET_RMS + g2:.1f})"; pk = PEAK_CAP
    return y.astype(np.float32), dict(gain_db=round(g, 2), peak_dbfs=round(pk, 2), note=note)


def read_span(path, t0, dur):
    i0 = int(round(t0 * SR)); n = int(round(dur * SR))
    y = sf.read(path, start=max(i0, 0), frames=n, always_2d=True, dtype="float32")[0]
    assert i0 >= 0 and len(y) == n, (path, t0, len(y), n)
    return y


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=str(ROOT / "fixer/evidence/ear_test_v2"))
    a = ap.parse_args()
    rnd = random.Random(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.wav"):
        old.unlink()
    sa_rows = json.loads((D / "v2_sa3.json").read_text()); hu_rows = json.loads((D / "v2_human.json").read_text())

    # ---- analyse sources
    sa_files = sorted({r["file"] for r in sa_rows}); hu_files = sorted({r["file"] for r in hu_rows})
    S = {}
    for f in sa_files + hu_files:
        S[f] = Src(f, f in hu_files)
        print(f"  {Path(f).name[:50]:50s} {S[f].bpm:6.1f} BPM  bar {S[f].bar_s:.2f}s  events {len(S[f].ev_times)}", flush=True)

    used = {f: [] for f in S}   # clip centres already taken per file

    # ---- SA3 F/C pairs
    cand = {}
    for f in sa_files:
        s = S[f]
        for t in dedupe([t for t in s.ev_times if s.half() + 0.05 <= t <= s.dur - s.half() - 0.05], s.bar_s):
            c = pick_C(s, t, used[f] + [t])
            if c:
                cand.setdefault(f, []).append((t, c))
    order = sorted(cand); rnd.shuffle(order)
    for lst in cand.values():
        rnd.shuffle(lst)
    pairs = []
    for rnd_i in range(10):
        for f in order:
            if rnd_i < len(cand[f]) and len(pairs) < N_TARGET["sa3_F"]:
                pairs.append((f, cand[f][rnd_i]))
    sa3_F, sa3_C = [], []
    for f, (t, c) in pairs:
        s = S[f]
        # re-pick C against the centres now claimed in this file (may differ from the first candidate)
        used[f].append(t)
        c2 = pick_C(s, t, used[f])
        if not c2:
            used[f].pop(); continue
        used[f].append(c2[0]); sa3_F.append((f, t)); sa3_C.append((f, t, *c2))

    # ---- Positive control: other unflagged SA3 positions
    P = []
    pf = list(sa_files); rnd.shuffle(pf)
    ks = [k for m in range(1, 9) for k in (m, -m)]
    for _ in range(12):
        if len(P) >= N_TARGET["P"]:
            break
        for f in pf:
            if len(P) >= N_TARGET["P"]:
                break
            s = S[f]; evs = dedupe(s.ev_times, s.bar_s); rnd.shuffle(evs)
            n_here = sum(1 for p in P if p[0] == f)
            if n_here > _:
                continue
            for t in evs:
                c = pick_C(s, t, used[f], ks=ks)
                if c:
                    used[f].append(c[0]); P.append((f, t, *c)); break

    # ---- Human F/C (round-tripped windows)
    hum_F, hum_C, wins = [], [], {}
    for f in hu_files:
        s = S[f]
        for t in dedupe([t for t in s.ev_times if t - s.bar_s >= HUMAN_MIN_START], s.bar_s):
            ws = max(0.0, round(t - WIN_S / 2, 1)); bounds = (ws + 1.0, ws + WIN_S - 1.0)
            c = pick_C(s, t, used[f] + [t], bounds=bounds, min_start=HUMAN_MIN_START)
            if not c:
                print(f"  human event {Path(f).name[:30]} @ {t:.2f}s: no unflagged C partner in window, skipped")
                continue
            used[f] += [t, c[0]]; hum_F.append((f, t, ws)); hum_C.append((f, t, ws, *c))
    hum_F, hum_C = hum_F[:N_TARGET["hum_F"]], hum_C[:N_TARGET["hum_C"]]
    ensure_roundtrips(sorted({(f, ws) for f, _, ws in hum_F}))

    # ---- render clips
    items = []   # dict(set,file,t,k,note,audio,ref_t)
    def sa3_clip(f, t, s):
        return read_span(f, t - s.half(), 2 * s.half())

    for f, t in sa3_F:
        items.append(dict(set="SA3_F", file=f, t=t, k=0, ref=t, y=sa3_clip(f, t, S[f]), extra=""))
    for f, tF, t, k, d in sa3_C:
        items.append(dict(set="SA3_C", file=f, t=t, k=k, ref=tF, y=sa3_clip(f, t, S[f]), extra=f"dev={d:.1f}dB paired_F={tF:.2f}s"))
    for f, tF, t, k, d in P:
        s = S[f]; y = sa3_clip(f, t, s)
        y = add_hole(y, len(y) // 2)
        items.append(dict(set="P", file=f, t=t, k=k, ref=tF, y=y, extra=f"hole 93ms -18dB >5kHz @centre; dev_before={d:.1f}dB"))

    def hum_clip(f, t, ws):
        s = S[f]; nm = rt_name(f, ws)
        rt = sf.read(RT_DIR / f"{nm}_rt.wav", always_2d=True, dtype="float32")[0]
        x = sf.read(RT_DIR / f"{nm}_in.wav", always_2d=True, dtype="float32")[0]
        lag = lag_of(x, rt)
        i0 = int(round((t - ws - s.half()) * SR)) + lag; n = int(round(2 * s.half() * SR))
        assert i0 >= 0 and i0 + n <= len(rt), (f, t, ws)
        return rt[i0:i0 + n], lag

    vocal = lambda f: "instrumental per filename" if "Instrumental" in f else "VOCALS NOT VERIFIED (full mix; check by ear)"
    for f, t, ws in hum_F:
        y, lag = hum_clip(f, t, ws)
        items.append(dict(set="HUM_F", file=f, t=t, k=0, ref=t, y=y, extra=f"roundtrip window@{ws:g}s lag={lag}smp; {vocal(f)}"))
    for f, tF, ws, t, k, d in hum_C:
        y, lag = hum_clip(f, t, ws)
        items.append(dict(set="HUM_C", file=f, t=t, k=k, ref=tF, y=y, extra=f"dev={d:.1f}dB paired_F={tF:.2f}s roundtrip window@{ws:g}s lag={lag}smp; {vocal(f)}"))

    # ---- finish (fades, RMS, peak), then repeats
    for it in items:
        it["y"], info = finish(it["y"]); it["info"] = info
    base_items = list(items)
    rep_plan = [("SA3_F", 2), ("SA3_C", 2), ("P", 2), ("HUM_F", 1), ("HUM_C", 1)]
    for st, n in rep_plan:
        pool = [i for i in base_items if i["set"] == st]; rnd.shuffle(pool)
        for src in pool[:n]:
            items.append(dict(src, set="repeat", repeat_of=src, extra=f"duplicate of {src['set']}"))
    items = items[: len(items)]

    # ---- shuffle (repeats >=10 trials away from their original), name, write
    for _ in range(10000):
        rnd.shuffle(items)
        pos = {id(i): n for n, i in enumerate(items)}
        if all(abs(pos[id(i)] - pos[id(i["repeat_of"])]) >= 10 for i in items if "repeat_of" in i):
            break
    names = {}
    used_hex = set()
    for n, it in enumerate(items):
        while True:
            h = "%06x" % rnd.randrange(16 ** 6)
            if h not in used_hex:
                used_hex.add(h); break
        names[id(it)] = f"{n + 1:02d}_{h}.wav"
    rows, total = [], 0.0
    with open(out / "KEY_do_not_open.csv", "w", newline="") as k, open(out / "answers.csv", "w", newline="") as q:
        kw, qw = csv.writer(k), csv.writer(q)
        kw.writerow(["clip", "set", "file", "t_s", "bar_position", "notes"])
        qw.writerow(["clip", "heard_dropout_or_gated_hats", "confidence", "note"])
        for it in items:
            nm = names[id(it)]
            sf.write(out / nm, it["y"], SR, subtype="PCM_24"); total += len(it["y"]) / SR
            notes = [it["extra"], f"gain={it['info']['gain_db']}dB peak={it['info']['peak_dbfs']}dBFS"]
            if it["info"]["note"]:
                notes.append(it["info"]["note"])
            if "repeat_of" in it:
                notes.append(f"repeat_of={names[id(it['repeat_of'])]}")
                nb = it["repeat_of"]; it_file, it_t, it_k = nb["file"], nb["t"], nb["k"]
            else:
                it_file, it_t, it_k = it["file"], it["t"], it["k"]
            pos = "event frame (k=0)" if it_k == 0 and it["set"] in ("SA3_F", "HUM_F") else f"k={it_k:+d} bars from event at {it['ref']:.2f}s"
            kw.writerow([nm, it["set"], it_file, f"{it_t:.3f}", pos, "; ".join(x for x in notes if x)])
            qw.writerow([nm, "", "", ""])
    cnt = {s: sum(1 for i in items if i["set"] == s) for s in ["SA3_F", "SA3_C", "HUM_F", "HUM_C", "P", "repeat"]}
    peaks = [i["info"]["note"] for i in items if i["info"]["note"]]
    print(f"wrote {len(items)} clips to {out}: {cnt}; listening {total:.0f}s ({total/60:.1f} min); peak-lowered clips: {len(peaks)}")


if __name__ == "__main__":
    main()
