#!/usr/bin/env python3
"""Cutdown Machine, end to end (local, $0, SA3 Medium on MLX).

  analyze -> plan -> assemble on bar lines -> SA3 inpaint the ending (best of K) -> loudness + true-peak limit -> QC

For every target length it writes:
  <out>/<L>s/machine.wav    the cut with an SA3-inpainted ending (best candidate by ending score), 24-bit
  <out>/<L>s/naive.wav      same body, source continued under a 1-bar fade (the editor's baseline), 24-bit
  <out>/<L>s/candidates/    every ending candidate, delivered at the same loudness, for listening
  <out>/<L>s/raw/           float renders straight from SA3 (fixer/sa3_float.py: no clipping)
  <out>/qc.json             every number: plan, splices, inpaint frames, candidate scores, LUFS, dBTP, timings

Usage:
  .venv/bin/python cutdown/cutdown.py src.wav --lengths 30 15 6 --prompt "..." [--hits 28.0] \
      [--seed N] [--candidates K] [--lufs -24] [--tp -1] --out DIR

Hits: each hit time (seconds, in the cut's own timeline) is the "button": the downbeat the ending starts on.
A hit applies to the shortest length L with 0.5 s <= L - hit <= 6 s, or write it as L:hit (e.g. 30:28.0).

v2 ending selection (2026-12-11, after my blind A/B; see cutdown/RESULTS.md "v2 ending selection"):
  --select v2 (default)     pick machine.wav by ending_score_v2: where the LAST HIT sits in the bar (downbeat >
                            beat 3 > beats 2/4 > the "&"), clean decay after it, not cut off, rings. v1 is still logged.
  --downbeats madmom        madmom's RNN+DBN downbeat tracker (prompt BPM as tempo hint) instead of librosa, for
                            planning AND scoring; falls back to librosa if madmom isn't installed. Default: librosa.
  --ending-plan downbeat    for cuts <= --ending-plan-max (8 s): put the last hit on a downbeat at/just before
                            L - --ring (1.0 s) via the --hits path, so the regenerated region starts on that downbeat.
  --candidates-short 8      cuts <= --short-max (8 s) get 8 candidates instead of --candidates (0 = off).
  --dry-run                 analyze + plan only, print the plans; no SA3, no files.

Design notes (plain terms):
  * Everything before the ending window is the source audio, untouched, spliced on detected downbeats with
    15 ms equal-power crossfades that END on the downbeat (the incoming downbeat transient plays at full level).
  * The ending window starts on a latent-frame boundary (4096 samples, ~92.9 ms) at or just before the
    body's last downbeat, so the MLX and PyTorch runtimes would mask exactly the same frames.
  * Only the regenerated window is taken from the SA3 render; it's level-matched on the 1 s before it and
    spliced in with a 20 ms equal-power crossfade that ends on the window's first frame. Everything before that crossfade is bit-identical to the
    assembled body (checked in QC), which is bit-identical to the source outside the splice crossfades.
  * Candidates alternate two ending modes: "open" (the window runs to the last sample) and "anchor" (the
    last ~0.37 s is kept as encoded silence, so the model must resolve into silence before the end).
  * Loudness: gain to the target (default = source integrated LUFS), then a look-ahead true-peak limiter on
    4x-oversampled peaks, iterated until LUFS is within 0.1 LU and true peak is under the ceiling.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cutdown"))
sys.path.insert(0, str(ROOT / "scripts"))
from cutdown_plan import analyze, find_hook  # noqa: E402  (prototype analysis, unchanged)
from analyze import tail_analysis  # noqa: E402  (same tail verdict as the audit)

MLX = ROOT / "vendor/stable-audio-3/optimized/mlx"
MLX_PY = MLX / ".venv/bin/python"
SA3_FLOAT = ROOT / "fixer/sa3_float.py"
SR, FRAME = 44100, 4096
XF_SPLICE = int(0.015 * SR)   # body splices
XF_END = int(0.020 * SR)      # ending splice
ANCHOR_FRAMES = 4             # ~0.37 s of kept silence at the end in "anchor" mode


# ----------------------------------------------------------------------------------------------- downbeats
def madmom_available() -> bool:
    try:
        import madmom  # noqa: F401
        return True
    except Exception:
        return False


def madmom_activations(y: np.ndarray, sr: int) -> np.ndarray:
    """madmom's downbeat RNN (Boeck, Krebs & Widmer 2016), CPU only: (frames @100 fps, [beat, downbeat]) activations.
    ~30 s of CPU for a 60 s cue on the M1 Max. The slow part; the tracker below is cheap."""
    from madmom.audio.signal import Signal
    from madmom.features.downbeats import RNNDownBeatProcessor
    return RNNDownBeatProcessor()(Signal(y.mean(axis=1).astype(np.float32), sample_rate=sr))


def madmom_beats(y: np.ndarray | None, sr: int, bpm_hint: float | None = None, act: np.ndarray | None = None) -> dict:
    """madmom's bar-pointer DBN on the RNN activations: beat times, their position in the bar (1 = downbeat),
    the 4/4 phase scores (downbeat activation summed per beat-of-4 phase) and a 3-or-4 meter check.
    bpm_hint (e.g. the prompt's '96 BPM') limits tempo to hint/1.3 .. hint*1.3. Without it madmom's default range
    (55-205) applies, and it tracked one of our 96 BPM cues at 193.6 (double time)."""
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor
    if act is None:
        act = madmom_activations(y, sr)
    rng = {"min_bpm": bpm_hint / 1.3, "max_bpm": bpm_hint * 1.3} if bpm_hint else {}
    bt = DBNDownBeatTrackingProcessor(beats_per_bar=[4], fps=100, **rng)(act)  # 4/4, as the planner assumes
    beats, pos = bt[:, 0], bt[:, 1].astype(int)
    fr = np.clip(np.round(beats * 100).astype(int), 0, len(act) - 1)
    score = [float(act[fr[p::4], 1].sum()) for p in range(4)]
    m34 = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100, **rng)(act)
    return {"beats": beats.round(3).tolist(), "positions": pos.tolist(),
            "phase_scores": [round(s, 2) for s in score], "bpm_hint": bpm_hint,
            "meter_check_beats_per_bar": int(m34[:, 1].max()) if len(m34) else None}


def analyze_cue(y: np.ndarray, sr: int, method: str = "librosa", bpm_hint: float | None = None) -> dict:
    """Beat/downbeat analysis for planning. 'librosa' = the prototype (cutdown_plan.analyze, unchanged).
    'madmom' = madmom's beats and downbeats; sections still come from librosa (re-snapped), per-bar energy is
    recomputed on the madmom bars. Falls back to librosa if madmom isn't installed."""
    an = analyze(y, sr)
    an["downbeat_method"] = "librosa"
    if method == "librosa":
        return an
    if not madmom_available():
        print("madmom not installed: falling back to the librosa downbeat method")
        an["downbeat_fallback"] = "madmom not installed"
        return an
    mm = madmom_beats(y, sr, bpm_hint)
    beats = np.array(mm["beats"])
    pos = np.array(mm["positions"])
    dbs = beats[pos == 1]
    if len(dbs) < 3:
        an["downbeat_fallback"] = "madmom found < 3 downbeats"
        return an
    mono = y.mean(axis=1)
    bars = list(zip(dbs[:-1], dbs[1:]))
    phase = int(np.argmax(pos == 1)) % 4
    an.update({
        "tempo": round(float(60 / np.median(np.diff(beats))), 2), "beats": beats.round(3).tolist(),
        "downbeat_phase": phase, "downbeat_phase_scores": mm["phase_scores"],
        "downbeat_phase_scores_argmax_matches_dbn": int(np.argmax(mm["phase_scores"])) == phase,
        "downbeats": dbs.round(3).tolist(), "beat_positions": pos.tolist(),
        "sections": sorted(set(float(dbs[np.argmin(np.abs(dbs - b))]) for b in an["sections"])),
        "bar_rms": [round(float(np.sqrt(np.mean(mono[int(a * sr):int(b * sr)] ** 2))), 4) for a, b in bars],
        "meter_check_beats_per_bar": mm["meter_check_beats_per_bar"], "downbeat_method": "madmom"})
    return an


def beat_positions(an: dict) -> np.ndarray:
    """Position in the bar (1..4) of every beat in an analysis dict (librosa: from the phase; madmom: as tracked)."""
    if "beat_positions" in an:
        return np.array(an["beat_positions"], dtype=int)
    n = len(an["beats"])
    return (np.arange(n) - an["downbeat_phase"]) % 4 + 1


def cut_grid(beats, positions, segments: list, T: float, bpb: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """The beat grid in the CUT's own timeline: source beats inside each span, moved to where the span sits in
    the cut, then continued past the body's end at the last span's local beat period (median of its last 8
    intervals) with positions counting on. The ending is generated as a continuation of the body, so this is
    where the ending's beats 'should' be."""
    beats, positions = np.asarray(beats, float), np.asarray(positions, int)
    ts, ps = [], []
    for s in segments:
        a, b = s["src"][0] / SR, s["src"][1] / SR
        m = (beats >= a - 0.03) & (beats < b - 0.03)
        ts += list(s["out_start_s"] + beats[m] - a)
        ps += list(positions[m])
    b_last = segments[-1]["src"][1] / SR
    prev = beats[beats < b_last - 0.03][-9:]
    period = float(np.median(np.diff(prev))) if len(prev) >= 2 else float(np.median(np.diff(beats)))
    t, p = ts[-1], ps[-1]
    while t < T + 1.0:
        t += period
        p = p % bpb + 1
        ts.append(t)
        ps.append(p)
    return np.array(ts), np.array(ps)


def db(x, floor=-150.0):
    return float(max(floor, 20 * np.log10(max(float(x), 1e-12))))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-20))


# ----------------------------------------------------------------------------------------------- loudness
def true_peak_per_sample(x: np.ndarray) -> np.ndarray:
    """Max |x| over 4x-oversampled points around each base-rate sample, linked across channels."""
    from scipy.signal import resample_poly
    up = np.abs(resample_poly(x, 4, 1, axis=0)).max(axis=1)
    n = len(x)
    up = up[: 4 * n].reshape(n, 4).max(axis=1)
    return np.maximum(up, np.abs(x).max(axis=1))


def true_peak_dbtp(x: np.ndarray) -> float:
    from scipy.signal import resample_poly
    return db(np.max(np.abs(resample_poly(x, 4, 1, axis=0))))


def limiter_gain_db(x: np.ndarray, ceiling_db: float, lookahead_ms=5.0, release_db_per_s=20.0) -> np.ndarray:
    """Look-ahead true-peak limiter gain curve (dB, <= 0), offline.
    1. required gain per sample so the oversampled peak sits at the ceiling;
    2. min over +/- lookahead (the gain is already down when the peak arrives);
    3. linear-in-dB release, vectorised as a running minimum;
    4. moving average over half the window (smooth attack; still <= the requirement at every peak)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    tp = true_peak_per_sample(x)
    req = np.minimum(0.0, ceiling_db - 20 * np.log10(np.maximum(tp, 1e-12)))
    if req.min() >= 0:
        return np.zeros(len(x))
    W = max(1, int(lookahead_ms / 1000 * SR))
    a = minimum_filter1d(req, size=2 * W + 1, mode="nearest")
    r = release_db_per_s / SR
    n = np.arange(len(a)) * r
    b = n + np.minimum.accumulate(a - n)
    b = np.minimum(b, 0.0)
    return uniform_filter1d(b, size=W + 1, mode="nearest")


def deliver(x: np.ndarray, target_lufs: float, tp_ceiling: float) -> tuple[np.ndarray, dict]:
    """Gain to target LUFS, true-peak limit to the ceiling, iterate (limiting lowers loudness a little)."""
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    lufs_in = meter.integrated_loudness(x)
    gain = target_lufs - lufs_in
    margin = 0.15
    for _ in range(6):
        y = x * 10 ** (gain / 20)
        g = limiter_gain_db(y, tp_ceiling - margin)
        y = y * 10 ** (g[:, None] / 20)
        lufs, tp = meter.integrated_loudness(y), true_peak_dbtp(y)
        if tp > tp_ceiling:
            margin += 0.1
            continue
        if abs(lufs - target_lufs) <= 0.1:
            break
        gain += target_lufs - lufs
    return y, {"lufs_in": round(lufs_in, 2), "lufs": round(lufs, 2), "dbtp": round(tp, 2),
               "gain_db": round(gain, 2), "limiter_max_gr_db": round(float(-g.min()), 2),
               "limiter_pct_time_over_1db_gr": round(100 * float(np.mean(g < -1.0)), 2),
               "spec_met": bool(abs(lufs - target_lufs) <= 0.2 and tp <= tp_ceiling)}


# ----------------------------------------------------------------------------------------------- planning
def plan_cut(an: dict, n_src: int, T: float, hit: float | None, ending_min=2.0, ending_max=5.0) -> dict:
    """Pick source spans for a cut of length T. Times are converted to samples once (downbeats rounded).
    lead-in = the first span; it ENDS on a downbeat and starts at source 0 (keeps the pickup) unless a hit
    forces an exact body length, in which case its start moves (head trim < 1 bar, reported)."""
    dbs = np.round(np.array(an["downbeats"]) * SR).astype(int)
    if len(dbs) < 3:
        raise ValueError("not enough downbeats detected")
    bar = float(np.median(np.diff(dbs))) / SR
    T_s = int(round(T * SR))
    ending = float(np.clip(bar + 1.0, ending_min, ending_max))
    E_s = int(round(hit * SR)) if hit is not None else None
    budget = (E_s if E_s is not None else T_s - int(ending * SR))
    src_dur = n_src / SR
    notes = []
    nb = len(dbs) - 1   # whole bars available

    def span(a, b):
        return [int(a), int(b)]

    if T >= 0.6 * src_dur:
        kind = "long (head kept, contiguous)"
        if E_s is None:
            j = max(i for i in range(len(dbs)) if dbs[i] <= budget)
            spans = [span(0, dbs[j])]
        else:
            j = min(i for i in range(len(dbs)) if dbs[i] >= E_s)
            spans = [span(dbs[j] - E_s, dbs[j])]
    else:
        n_bars = max(1, int((budget / SR) // bar))
        if n_bars < 3:
            kind = "hook only"
            n_bars = min(n_bars, nb)
            h0 = find_hook(an, n_bars)
            hook = span(dbs[h0], dbs[h0 + n_bars])
            if E_s is None:
                spans = [hook]
            else:
                lead = E_s - (hook[1] - hook[0])
                while lead < 0 and n_bars > 1:
                    n_bars -= 1
                    hook = span(dbs[h0], dbs[h0 + n_bars]); lead = E_s - (hook[1] - hook[0])
                if lead < 0:
                    raise ValueError(f"hit at {hit}s is shorter than one bar")
                # lead-in = the end of the bar before the hook (a pickup into the hook)
                spans = [span(hook[0] - lead, hook[1])] if hook[0] - lead >= 0 else [span(0, hook[1])]
                if hook[0] - lead < 0:
                    notes.append("not enough audio before the hook for the full lead-in")
        else:
            kind = "intro + hook"
            intro = 1 if n_bars < 8 else 2
            # largest hook that fits after the intro (intro includes the source pickup when no hit)
            for H in range(n_bars, 0, -1):
                h0 = max(find_hook(an, H), intro)
                if h0 + H > nb:
                    continue
                hookdur = dbs[h0 + H] - dbs[h0]
                if E_s is None:
                    if dbs[intro] + hookdur <= budget:
                        break
                else:
                    lead = E_s - hookdur
                    if lead >= int(0.5 * bar * SR):
                        break
            if E_s is None:
                lead_span = span(0, dbs[intro])
            else:
                j = 0   # earliest downbeat that leaves room for the lead-in: smallest head trim
                while dbs[j] < lead and j < h0:
                    j += 1
                lead_span = span(max(0, dbs[j] - lead), dbs[j])
                if dbs[j] - lead < 0:
                    notes.append("lead-in shorter than requested (start of file)")
            if lead_span[1] == dbs[h0]:   # intro runs straight into the hook: one contiguous span
                spans = [span(lead_span[0], dbs[h0 + H])]
            else:
                spans = [lead_span, span(dbs[h0], dbs[h0 + H])]
    out, t, splices = [], 0, []
    for a, b in spans:
        out.append({"src_start_s": round(a / SR, 4), "src_end_s": round(b / SR, 4), "out_start_s": round(t / SR, 4),
                    "src": [a, b]})
        if t > 0:
            splices.append(round(t / SR, 4))
        t += b - a
    head_trim = spans[0][0] / SR
    if E_s is not None and t != E_s:
        notes.append(f"body is {t - E_s} samples off the hit")
    if t >= T_s:
        raise ValueError(f"body ({t / SR:.2f}s) leaves no room for an ending in {T}s")
    return {"target_s": T, "target_samples": T_s, "kind": kind, "bar_s": round(bar, 4),
            "body_samples": t, "body_end_s": round(t / SR, 4), "ending_window_s": [round(t / SR, 4), T],
            "segments": out, "splices_out_s": splices, "first_span_src_start_s": round(head_trim, 4),
            "hit_s": hit, "continue_from_src": spans[-1][1], "notes": notes}


def assemble(y: np.ndarray, pl: dict) -> np.ndarray:
    """Concatenate spans; each splice is a 15 ms equal-power crossfade that ends exactly on the downbeat."""
    parts = []
    for i, s in enumerate(pl["segments"]):
        a, b = s["src"]
        seg = y[a:b].copy()
        if i == 0 and a > 0:  # head trimmed mid-bar: 5 ms fade-in so it doesn't click
            n = min(int(0.005 * SR), len(seg))
            seg[:n] *= np.sin(np.linspace(0, np.pi / 2, n))[:, None]
        if i > 0:
            n = min(XF_SPLICE, a)
            t = np.linspace(0, np.pi / 2, n)[:, None]
            prev = parts[-1]
            prev[-n:] = prev[-n:] * np.cos(t) + y[a - n:a] * np.sin(t)
        parts.append(seg)
    body = np.concatenate(parts)
    assert len(body) == pl["body_samples"]
    return body


def naive_version(y: np.ndarray, body: np.ndarray, pl: dict) -> tuple[np.ndarray, float]:
    """Editor's baseline: let the source keep playing after the body and fade it over the last bar."""
    T_s = pl["target_samples"]
    need = T_s - len(body)
    s = pl["continue_from_src"]
    tail = y[s:s + need]
    if len(tail) < need:
        tail = np.concatenate([tail, np.zeros((need - len(tail), y.shape[1]))])
    n_fade = min(need, int(round(pl["bar_s"] * SR)))
    env = np.ones(need)
    env[need - n_fade:] = np.cos(np.linspace(0, np.pi / 2, n_fade))
    return np.concatenate([body, tail * env[:, None]]), n_fade / SR


# ----------------------------------------------------------------------------------------------- SA3 ending
def render_ending(body: np.ndarray, pl: dict, prompt: str, seed: int, mode: str, workdir: Path) -> dict:
    T_s = pl["target_samples"]
    T_lat = -(-T_s // FRAME)                      # frames covering T (render a hair longer, trim after)
    seconds = (T_lat * FRAME - 0.5) / SR          # ceil() in the runtime gives exactly T_lat frames
    k0 = len(body) // FRAME                       # frame at or just before the body's last downbeat
    k1 = T_lat - (ANCHOR_FRAMES if mode == "anchor" else 0)
    init = np.zeros((T_lat * FRAME, 2), dtype=np.float32)
    init[: len(body)] = body[:, :2]
    init_path = workdir / "init.wav"
    sf.write(str(init_path), np.clip(init, -1, 1), SR, subtype="PCM_16")
    raw = workdir / f"seed{seed}_{mode}.wav"
    a_s, b_s = k0 * FRAME / SR, (k1 * FRAME / SR if k1 < T_lat else seconds)
    cmd = [str(MLX_PY), str(SA3_FLOAT), "--dit", "medium", "--decoder", "same-l", "--prompt", prompt,
           "--init-audio", str(init_path), "--inpaint-range", f"{a_s!r},{b_s!r}", "--seconds", repr(seconds),
           "--seed", str(seed), "--out", str(raw)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(MLX), env=dict(os.environ, HF_HOME=str(ROOT / "hf_home")),
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    wall = time.time() - t0
    if p.returncode != 0 or not raw.exists():
        raise RuntimeError(f"MLX inpaint failed (seed {seed}):\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    lat = re.search(r"inpaint mask: (\d+)\.\.(\d+) of (\d+) latents", re.sub(r"\x1b\[[0-9;]*m", "", p.stdout))
    r, _ = sf.read(str(raw), always_2d=True, dtype="float32")
    if len(r) < T_s:
        r = np.pad(r, ((0, T_s - len(r)), (0, 0)))
    r = r[:T_s].astype(np.float64)
    # splice: body up to the frame boundary, render after it (level-matched on the 1 s before)
    A = k0 * FRAME
    ctx = slice(max(0, A - SR), A)
    g = rms(body[ctx]) / rms(r[ctx]) if A > 0 else 1.0
    out = np.zeros((T_s, body.shape[1]))
    out[:A] = body[:A]
    out[A:] = r[A:] * g
    # 20 ms equal-power crossfade that ends on the frame boundary (the body can end < 1 frame after A)
    h = min(XF_END, A)
    if h > 0:
        t = np.linspace(0, np.pi / 2, h)[:, None]
        out[A - h:A] = body[A - h:A] * np.cos(t) + r[A - h:A] * g * np.sin(t)
    identical = bool(np.array_equal(out[:A - h], body[:A - h]))
    return {"audio": out, "seed": seed, "mode": mode, "render_wall_s": round(wall, 2), "raw": str(raw),
            "inpaint_frames": [k0, k1], "inpaint_s": [round(k0 * FRAME / SR, 5), round(min(k1 * FRAME, T_s) / SR, 5)],
            "runtime_mask_latents": [int(lat.group(1)), int(lat.group(2)), int(lat.group(3))] if lat else None,
            "level_match_gain": round(g, 4), "render_raw_peak": round(float(np.abs(r).max()), 3),
            "body_bit_identical_before_ending": identical, "cmd": " ".join(cmd[1:])}


def ending_score(x: np.ndarray, A: int, bar_s: float, E_s: int, hit_s: float | None) -> dict:
    """0-100 heuristic for 'this sounds like an ending' (NOT a judgement of taste):
      decay     the last 200 ms is far below the loudest 0.5 s of the ending (-36 dB = full marks, -6 dB = 0)
      on_beat   the last clear onset lands on the beat grid continued from the body (<=30 ms full, >=150 ms 0)
      dead_air  trailing near-silence is short (<=1 s full, >=2.5 s 0)
      peaks     the ending isn't hotter than the body (peak <= +1 dB over the body's last 4 s, >= +6 dB = 0)
      hit       (only with --hits) a strong onset within 20 ms of the hit (>=100 ms = 0)
    Multiplied by 0 if the ending is basically silent (loudest 0.5 s more than 20 dB under the body)."""
    import librosa
    mono = x.mean(axis=1)
    T_s = len(mono)
    w = int(0.05 * SR)
    lv = np.array([db(rms(mono[i:i + w])) for i in range(A, T_s - w + 1, w)])
    lv_t = (A + np.arange(len(lv)) * w + w / 2) / SR
    loud_end = db(max(rms(mono[i:i + 10 * w]) for i in range(A, max(A + 1, T_s - 10 * w), w)))
    body_ref = db(rms(mono[max(0, A - 4 * SR):A]))
    last200 = db(rms(mono[-int(0.2 * SR):]))
    decay_rel = last200 - loud_end
    above = np.where(lv > loud_end - 50)[0]
    trailing = (T_s / SR - lv_t[above[-1]] - 0.025) if len(above) else T_s / SR - A / SR
    # onsets in the ending window (with 0.5 s of context so the first frame isn't an edge artefact)
    c0 = max(0, A - SR // 2)
    env = librosa.onset.onset_strength(y=mono[c0:].astype(np.float32), sr=SR, hop_length=256)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=256, units="frames")
    times = librosa.frames_to_time(on, sr=SR, hop_length=256) + c0 / SR
    inwin = [(t, env[f]) for t, f in zip(times, on) if t >= A / SR]
    top = max((v for _, v in inwin), default=0.0)
    strong = [(t, v) for t, v in inwin if v >= 0.3 * top]   # 'clear' = at least 30% of the window's biggest onset
    beat = bar_s / 4
    if strong:
        t_last = strong[-1][0]
        k = round((t_last - E_s / SR) / beat)
        off = (t_last - (E_s / SR + k * beat)) * 1000
    else:
        t_last, off = None, None
    pk_end = np.abs(x[A:]).max()
    pk_body = np.abs(x[max(0, A - 4 * SR):A]).max() if A > 0 else pk_end
    peak_over = db(pk_end) - db(pk_body)
    s = {"decay": float(np.clip((-decay_rel - 6) / 30, 0, 1)),
         "on_beat": float(np.clip(1 - (abs(off) - 30) / 120, 0, 1)) if off is not None else 0.0,
         "dead_air": float(np.clip(1 - (trailing - 1.0) / 1.5, 0, 1)),
         "peaks": float(np.clip(1 - (peak_over - 1) / 5, 0, 1))}
    wts = {"decay": 0.4, "on_beat": 0.25, "dead_air": 0.2, "peaks": 0.15}
    hit_info = None
    if hit_s is not None:
        ht = librosa.frames_to_time(np.arange(len(env)), sr=SR, hop_length=256) + c0 / SR
        m = np.abs(ht - hit_s) <= 0.15
        i = int(np.argmax(np.where(m, env, -1)))
        hoff = (ht[i] - hit_s) * 1000
        hit_info = {"hit_s": hit_s, "nearest_strong_onset_s": round(float(ht[i]), 3), "offset_ms": round(hoff, 1),
                    "strength_vs_median": round(float(env[i] / (np.median(env) + 1e-9)), 2)}
        s["hit"] = float(np.clip(1 - (abs(hoff) - 20) / 80, 0, 1))
        wts = {"decay": 0.3, "on_beat": 0.2, "dead_air": 0.15, "peaks": 0.1, "hit": 0.25}
    gate = 0.0 if loud_end < body_ref - 20 else 1.0
    score = 100 * gate * sum(wts[k] * s[k] for k in wts) / sum(wts.values())
    return {"score": round(score, 1), "parts": {k: round(v, 2) for k, v in s.items()}, "weights": wts,
            "ending_level_vs_body_db": round(loud_end - body_ref, 1), "last200ms_vs_ending_peak_db": round(decay_rel, 1),
            "trailing_near_silence_s": round(float(trailing), 2),
            "last_onset_s": round(float(t_last), 3) if t_last is not None else None,
            "last_onset_offset_from_beat_ms": round(off, 1) if off is not None else None,
            "ending_peak_over_body_db": round(peak_over, 2), "hit": hit_info, "silent_ending_gate": gate == 0}


POS_WEIGHT = {1: 1.0, 3: 0.5, 2: 0.25, 4: 0.25}   # last hit on the 1 > on beat 3 > on beat 2/4 > between beats


def ending_score_v2(x: np.ndarray, A: int, grid_t: np.ndarray, grid_pos: np.ndarray, hit_s: float | None = None,
                    target_s: float | None = None) -> dict:
    """0-100 heuristic for 'this ends like a real ending', v2 (still NOT a judgement of taste).
    Built after my blind A/B: both rejected endings were :06s ("a hit on an awkward beat", "very abrupt").

    The LAST HIT = the last onset in the ending window that is (i) at least 30% of the window's biggest onset and
    (ii) loud: the 150 ms after it is within 18 dB of the ending's loudest 0.5 s (so quiet tail ticks don't count).
      grid      where the last hit sits in the bar: fit(distance to a grid beat) x weight(position in the bar),
                weight 1 / 0.5 / 0.25 for beat 1 / beat 3 / beats 2 and 4; fit = 1 within 35 ms, 0 at >= 140 ms
                (an "&" at 96 BPM is ~310 ms off, so it scores 0). With a planned target (--ending-plan
                downbeat) the grid part is the fit to the target downbeat itself.
      decay     the last 200 ms is far below the ending's loudest 0.5 s (-36 dB full marks, -6 dB zero), as v1
      clean     after the last hit: no new onsets (each onset >= 12% of the biggest costs 1/3) and a smooth fall
                (total level RISE in 50 ms steps: <= 3 dB full marks, >= 15 dB zero)
      tail      not cut off: the last 300 ms is >= 30 dB under the ending's loudest 0.5 s (-10 dB = zero)
      ring      the last hit rings: time for its level to fall 30 dB (<= 0.25 s = zero, >= 0.75 s full marks)
      dead_air  trailing near-silence is short (<= 1 s full, >= 2.5 s zero), as v1
      peaks     the ending isn't hotter than the body, as v1
      hit       (only with a hit time) a strong onset within 20 ms of it, as v1
    Zero if the ending is basically silent (loudest 0.5 s more than 20 dB under the body)."""
    import librosa
    mono = x.mean(axis=1)
    T_s = len(mono)
    w = int(0.05 * SR)
    loud_end = db(max(rms(mono[i:i + 10 * w]) for i in range(A, max(A + 1, T_s - 10 * w), w)))
    body_ref = db(rms(mono[max(0, A - 4 * SR):A]))
    last200 = db(rms(mono[-int(0.2 * SR):]))
    last300 = db(rms(mono[-int(0.3 * SR):]))
    lv = np.array([db(rms(mono[i:i + w])) for i in range(A, T_s - w + 1, w)])
    lv_t = (A + np.arange(len(lv)) * w + w / 2) / SR
    above = np.where(lv > loud_end - 50)[0]
    trailing = (T_s / SR - lv_t[above[-1]] - 0.025) if len(above) else T_s / SR - A / SR
    c0 = max(0, A - SR // 2)
    hop = 256
    env = librosa.onset.onset_strength(y=mono[c0:].astype(np.float32), sr=SR, hop_length=hop)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=hop, units="frames")
    times = librosa.frames_to_time(on, sr=SR, hop_length=hop) + c0 / SR
    inwin = [(float(t), float(env[f])) for t, f in zip(times, on) if t >= A / SR]
    top = max((v for _, v in inwin), default=0.0)

    def level_after(t, dur=0.15):
        i = int(t * SR)
        return db(rms(mono[i:i + int(dur * SR)])) if i < T_s else -150.0

    strong = [(t, v) for t, v in inwin if v >= 0.3 * top and level_after(t) >= loud_end - 18]
    parts, info = {}, {}
    if strong:
        t_last, v_last = strong[-1]
        # grid: nearest grid beats on either side
        j = int(np.searchsorted(grid_t, t_last))
        near = [k for k in (j - 1, j) if 0 <= k < len(grid_t)]
        fit = lambda d_ms: float(np.clip(1 - (abs(d_ms) - 35) / 105, 0, 1))  # noqa: E731
        cands = [(fit((t_last - grid_t[k]) * 1000) * POS_WEIGHT.get(int(grid_pos[k]), 0.25), k) for k in near]
        g, kbest = max(cands)
        kn = min(near, key=lambda k: abs(t_last - grid_t[k]))
        dbs = grid_t[grid_pos == 1]
        d_db = float((t_last - dbs[np.argmin(np.abs(dbs - t_last))]) * 1000) if len(dbs) else None
        d_beat = float((t_last - grid_t[kn]) * 1000)
        if target_s is not None:
            g = fit((t_last - target_s) * 1000)
        parts["grid"] = g
        if abs(d_beat) <= 60:
            where = "downbeat" if int(grid_pos[kn]) == 1 else f"beat {int(grid_pos[kn])}"
        else:
            beat_len = float(np.median(np.diff(grid_t)))
            frac = ((t_last - grid_t[kn]) / beat_len) % 1.0
            where = "& (off-beat)" if 0.35 <= frac <= 0.65 else "off-grid (16th)"
        # clean decay after the last hit
        later = [(t, v) for t, v in inwin if t > t_last + 0.08 and v >= 0.12 * top]
        clutter = float(np.clip(1 - len(later) / 3, 0, 1))
        i0 = int((t_last + 0.1) * SR)
        steps = [db(rms(mono[i:i + 2 * int(0.025 * SR)])) for i in range(i0, T_s - int(0.05 * SR), int(0.025 * SR))]
        steps = np.array([s for s in steps if s > loud_end - 45]) if steps else np.array([])
        rise = float(np.sum(np.clip(np.diff(steps) - 1.0, 0, None))) if len(steps) > 1 else 0.0
        smooth = float(np.clip(1 - (rise - 3) / 12, 0, 1))
        parts["clean"] = 0.5 * clutter + 0.5 * smooth
        # ring: time for the last hit to fall 30 dB below its own 100 ms peak level
        ih = int(t_last * SR)
        hit_lvl = max(db(rms(mono[i:i + int(0.02 * SR)])) for i in range(ih, min(T_s - 1, ih + int(0.1 * SR)), int(0.005 * SR))) \
            if ih < T_s - int(0.02 * SR) else -150.0
        t30 = T_s / SR - t_last
        for i in range(ih, T_s - int(0.02 * SR), int(0.01 * SR)):
            if i > ih + int(0.05 * SR) and db(rms(mono[i:i + int(0.02 * SR)])) < hit_lvl - 30:
                t30 = (i - ih) / SR
                break
        parts["ring"] = float(np.clip((t30 - 0.25) / 0.5, 0, 1))
        info = {"last_hit_s": round(t_last, 3), "last_hit_strength_vs_top": round(v_last / (top + 1e-9), 2),
                "last_hit_where": where, "last_hit_offset_from_nearest_beat_ms": round(d_beat, 1),
                "last_hit_beat_position": int(grid_pos[kn]),
                "last_hit_offset_from_nearest_downbeat_ms": round(d_db, 1) if d_db is not None else None,
                "onsets_after_last_hit": len(later), "level_rise_after_hit_db": round(rise, 1),
                "ring_t30_s": round(t30, 3), "hit_to_end_s": round(T_s / SR - t_last, 3)}
        if target_s is not None:
            info["target_s"] = round(target_s, 3)
            info["last_hit_offset_from_target_ms"] = round((t_last - target_s) * 1000, 1)
    else:
        parts.update({"grid": 0.0, "clean": 0.0, "ring": 0.0})
        info = {"last_hit_s": None, "last_hit_where": "no clear hit"}
    parts["decay"] = float(np.clip((-(last200 - loud_end) - 6) / 30, 0, 1))
    parts["tail"] = float(np.clip((-(last300 - loud_end) - 10) / 20, 0, 1))
    parts["dead_air"] = float(np.clip(1 - (trailing - 1.0) / 1.5, 0, 1))
    pk_end = np.abs(x[A:]).max()
    pk_body = np.abs(x[max(0, A - 4 * SR):A]).max() if A > 0 else pk_end
    peak_over = db(pk_end) - db(pk_body)
    parts["peaks"] = float(np.clip(1 - (peak_over - 1) / 5, 0, 1))
    wts = {"grid": 0.35, "decay": 0.15, "clean": 0.15, "tail": 0.1, "ring": 0.1, "dead_air": 0.08, "peaks": 0.07}
    if hit_s is not None:
        ht = librosa.frames_to_time(np.arange(len(env)), sr=SR, hop_length=hop) + c0 / SR
        m = np.abs(ht - hit_s) <= 0.15
        i = int(np.argmax(np.where(m, env, -1)))
        hoff = (ht[i] - hit_s) * 1000
        info["hit"] = {"hit_s": hit_s, "nearest_strong_onset_s": round(float(ht[i]), 3), "offset_ms": round(hoff, 1)}
        parts["hit"] = float(np.clip(1 - (abs(hoff) - 20) / 80, 0, 1))
        wts = {k: 0.8 * v for k, v in wts.items()} | {"hit": 0.2}
    gate = 0.0 if loud_end < body_ref - 20 else 1.0
    score = 100 * gate * sum(wts[k] * parts[k] for k in wts) / sum(wts.values())
    return {"score": round(score, 2), "parts": {k: round(v, 3) for k, v in parts.items()},
            "weights": {k: round(v, 3) for k, v in wts.items()}, **info,
            "last300ms_vs_ending_peak_db": round(last300 - loud_end, 1),
            "last200ms_vs_ending_peak_db": round(last200 - loud_end, 1),
            "trailing_near_silence_s": round(float(trailing), 2), "ending_peak_over_body_db": round(peak_over, 2),
            "silent_ending_gate": gate == 0}


def pick_best(cands: list, key: str = "metrics_v2") -> dict:
    """Highest v2 score; ties (within 0.5) go to the better grid fit, then the smaller distance to the downbeat
    (or planned target), then the longer ring, then the lower seed."""
    def off(c):
        o = c[key].get("last_hit_offset_from_target_ms", c[key].get("last_hit_offset_from_nearest_downbeat_ms"))
        return -abs(o) if o is not None else -1e9
    return max(cands, key=lambda c: (round(c[key]["score"] * 2) / 2, c[key]["parts"].get("grid", 0), off(c),
                                     c[key]["parts"].get("ring", 0), -c["seed"]))


def plan_ending_target(an: dict, n_src: int, T: float, ring: float = 1.0, ring_max: float = 2.5) -> dict:
    """--ending-plan downbeat: choose where the LAST HIT should land, then reuse the --hits path to put it there.

    On the beat grid of v1's plan for this length (source downbeats in the cut's timeline, continued past the body
    at the local tempo), the target is the latest downbeat that is at least one bar in and leaves >= `ring` seconds
    for the last chord to ring (target <= T - ring). If that leaves more than `ring_max` of ring, the target becomes
    T - ring itself: the body is then shortened at its START (a pickup lead-in, as with --hits) so it still ENDS on a
    source downbeat. Either way plan_cut(hit=target) makes the body end exactly on the target downbeat, the
    regenerated region starts on that downbeat (frame at or <= 93 ms before it), the prompt asks for a final hit on
    the downbeat, and the v2 score rewards candidates whose last hit IS the target (and penalises any that keep
    playing after it). The --hits demo put a strong onset 3-9 ms from the hit in 4/4 candidates (timing only)."""
    pl0 = plan_cut(an, n_src, T, None)
    gt, gp = cut_grid(an["beats"], beat_positions(an), pl0["segments"], T)
    dbs = gt[gp == 1]
    bar = float(np.median(np.diff(dbs))) if len(dbs) > 1 else pl0["bar_s"]
    ok = dbs[(dbs >= bar * 0.9) & (dbs <= T - ring + 1e-6)]
    how = "latest grid downbeat with room to ring"
    if not len(ok) or T - ok.max() > ring_max:
        t = T - ring
        how = "T - ring (no grid downbeat within ring..ring_max of the end; body gets a pickup lead-in)"
    else:
        t = float(ok.max())
    return {"target_s": round(t, 4), "ring_s": round(T - t, 3), "how": how, "v1_body_end_s": pl0["body_end_s"],
            "bar_s": round(bar, 4)}


# ----------------------------------------------------------------------------------------------- main
def parse_hits(hits: list[str], lengths: list[float]) -> dict:
    out = {}
    for h in hits or []:
        if ":" in h:
            L, t = h.split(":")
            L = next(l for l in lengths if abs(l - float(L)) < 1e-6)
            out[L] = float(t)
            continue
        t = float(h)
        fits = [L for L in sorted(lengths) if 0.5 <= L - t <= 6.0]
        if not fits:
            sys.exit(f"hit {t}s doesn't fall in the last 6 s of any requested length; use L:hit")
        out[fits[0]] = t
    return out


def qc_file(x: np.ndarray, T_s: int) -> dict:
    import pyloudnorm as pyln
    tail = tail_analysis(x.mean(axis=1), SR)
    return {"samples": len(x), "length_exact": len(x) == T_s, "lufs": round(pyln.Meter(SR).integrated_loudness(x), 2),
            "dbtp": round(true_peak_dbtp(x), 2), "sample_peak_dbfs": round(db(np.abs(x).max()), 2),
            "tail_verdict": tail["tail_verdict"], "tail_last500ms_db": tail["tail_last500ms_db"],
            "tail_final50ms_db": tail["tail_final50ms_db"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("--lengths", nargs="+", type=float, default=[30, 15, 6])
    ap.add_argument("--prompt", required=True, help="the cue's own prompt / style line (used for the ending)")
    ap.add_argument("--hits", nargs="*", default=[], help="button times; '28.0' or '30:28.0'")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--candidates-short", type=int, default=8,
                    help="candidates for cuts <= --short-max seconds (the :06s failed the blind A/B); 0 = use --candidates")
    ap.add_argument("--short-max", type=float, default=8.0)
    ap.add_argument("--downbeats", choices=["librosa", "madmom"], default="librosa",
                    help="beat/downbeat analyzer for planning + scoring; madmom falls back to librosa if not installed")
    ap.add_argument("--select", choices=["v1", "v2"], default="v2", help="ending score used to pick machine.wav")
    ap.add_argument("--ending-plan", choices=["v1", "downbeat"], default="v1",
                    help="downbeat = plan the last hit on a downbeat at/just before L - --ring (via the --hits path)")
    ap.add_argument("--ending-plan-max", type=float, default=8.0,
                    help="--ending-plan downbeat applies to cuts up to this length (s); 60 = every cut")
    ap.add_argument("--ring", type=float, default=1.0, help="min seconds the last hit rings before the end")
    ap.add_argument("--ring-max", type=float, default=2.5, help="max ring before falling back to T - ring")
    ap.add_argument("--modes", default="open,anchor", help="ending modes cycled across candidates")
    ap.add_argument("--lufs", type=float, default=None, help="loudness target (default: match the source)")
    ap.add_argument("--tp", type=float, default=-1.0, help="true-peak ceiling, dBTP")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="analyze + plan only: print each cut's plan, no SA3, no files")
    args = ap.parse_args()

    t_start = time.time()
    y, sr = sf.read(args.src, always_2d=True, dtype="float64")
    if sr != SR:
        sys.exit("expects 44.1 kHz input")
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    out = Path(args.out).resolve()
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    import pyloudnorm as pyln
    src_lufs = pyln.Meter(SR).integrated_loudness(y)
    target = args.lufs if args.lufs is not None else src_lufs
    bpm = re.search(r"(\d+(?:\.\d+)?)\s*BPM", args.prompt, re.I)
    an = analyze_cue(y, SR, args.downbeats, bpm_hint=float(bpm.group(1)) if bpm else None)
    sc = sorted(an["downbeat_phase_scores"], reverse=True)
    report = {"src": args.src, "src_seconds": round(len(y) / SR, 4), "src_lufs": round(src_lufs, 2),
              "src_dbtp": round(true_peak_dbtp(y), 2), "target_lufs": round(target, 2), "tp_ceiling_dbtp": args.tp,
              "prompt": args.prompt, "seed_base": args.seed, "candidates": args.candidates,
              "candidates_short": args.candidates_short, "select": args.select, "ending_plan": args.ending_plan,
              "ring_s": args.ring,
              "analysis": {"downbeat_method": an["downbeat_method"], "downbeat_fallback": an.get("downbeat_fallback"),
                           "tempo": an["tempo"], "prompt_bpm": float(bpm.group(1)) if bpm else None,
                           "downbeat_phase": an["downbeat_phase"], "downbeat_phase_scores": an["downbeat_phase_scores"],
                           "downbeat_confidence": round((sc[0] - sc[1]) / sc[0], 3),
                           "first_downbeat_s": an["downbeats"][0], "n_downbeats": len(an["downbeats"]),
                           "assumptions": an["assumptions"]},
              "cuts": []}
    hits = parse_hits(args.hits, args.lengths)
    modes = args.modes.split(",")
    for T in args.lengths:
        if T >= len(y) / SR:
            print(f":{T:g} skipped (source is only {len(y) / SR:.1f}s)")
            continue
        d = out / f"{T:g}s"
        ending_plan = None
        hit = hits.get(T)
        if hit is None and args.ending_plan == "downbeat" and T <= args.ending_plan_max:
            ending_plan = plan_ending_target(an, len(y), T, args.ring, args.ring_max)
            hit = ending_plan["target_s"]
            print(f":{T:g} ending plan: last hit on the downbeat at {hit}s ({ending_plan['ring_s']}s to ring; "
                  f"v1 body ended at {ending_plan['v1_body_end_s']}s)")
        pl = plan_cut(an, len(y), T, hit)
        gt, gp = cut_grid(an["beats"], beat_positions(an), pl["segments"], T)
        if args.dry_run:
            E = pl["body_samples"] / SR
            i = int(np.argmin(np.abs(gt - E)))
            K = args.candidates_short if (args.candidates_short and T <= args.short_max) else args.candidates
            print(f":{T:g} DRY RUN {pl['kind']}: spans {[(s['src_start_s'], s['src_end_s']) for s in pl['segments']]} "
                  f"splices {pl['splices_out_s']} body ends {E:.3f}s = grid beat {int(gp[i])} ({(E - gt[i]) * 1000:+.0f} ms), "
                  f"inpaint from frame {pl['body_samples'] // FRAME} ({pl['body_samples'] // FRAME * FRAME / SR:.3f}s) "
                  f"to {T}s, {K} candidates, notes {pl['notes']}")
            continue
        for sub in ("raw", "candidates"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        body = assemble(y, pl)
        # body integrity: each span's interior equals the source (crossfades only touch the last 15 ms before a splice)
        ok = True
        o = 0
        for i, s in enumerate(pl["segments"]):
            a, b = s["src"]
            inner_end = (b - a) - (XF_SPLICE if i < len(pl["segments"]) - 1 else 0)
            inner_start = int(0.005 * SR) if (i == 0 and a > 0) else 0
            ok &= bool(np.array_equal(body[o + inner_start:o + inner_end], y[a + inner_start:a + inner_end]))
            o += b - a
        naive, fade_s = naive_version(y, body, pl)
        T_s = pl["target_samples"]
        E_s = pl["body_samples"]
        suffix = "big final hit on the downbeat, last chord rings out" if pl["hit_s"] is not None \
            else "final ending, last chord rings out"
        prompt = f"{args.prompt}, {suffix}"
        cands = []
        K = args.candidates_short if (args.candidates_short and T <= args.short_max) else args.candidates
        for k in range(K):
            seed, mode = args.seed + k, modes[k % len(modes)]
            r = render_ending(body, pl, prompt, seed, mode, d / "raw")
            A = r["inpaint_frames"][0] * FRAME
            r["metrics"] = ending_score(r["audio"], A, pl["bar_s"], E_s, pl["hit_s"])
            r["metrics_v2"] = ending_score_v2(r["audio"], A, gt, gp, hit_s=pl["hit_s"],
                                              target_s=ending_plan["target_s"] if ending_plan else None)
            cands.append(r)
            m2 = r["metrics_v2"]
            print(f":{T:g} seed {seed} {mode:6s} score v1 {r['metrics']['score']:5.1f} v2 {m2['score']:5.1f} "
                  f"last hit {m2.get('last_hit_s')} ({m2['last_hit_where']})  render {r['render_wall_s']:.1f}s")
        best = pick_best(cands) if args.select == "v2" else max(cands, key=lambda c: c["metrics"]["score"])
        mach, ln_m = deliver(best["audio"], target, args.tp)
        nai, ln_n = deliver(naive, target, args.tp)
        sf.write(str(d / "machine.wav"), mach, SR, subtype="PCM_24")
        sf.write(str(d / "naive.wav"), nai, SR, subtype="PCM_24")
        cand_rows = []
        for c in cands:
            cx, cln = deliver(c["audio"], target, args.tp)
            f = d / "candidates" / f"seed{c['seed']}_{c['mode']}.wav"
            sf.write(str(f), cx, SR, subtype="PCM_24")
            cand_rows.append({k: v for k, v in c.items() if k != "audio"} | {"file": str(f), "delivered": cln})
        pl.pop("continue_from_src")
        cut = {"length_s": T, **pl, "body_bit_identical_to_source_outside_crossfades": ok,
               "ending_prompt": prompt, "ending_plan": ending_plan, "n_candidates": K,
               "machine": {"file": str(d / "machine.wav"), "seed": best["seed"], "mode": best["mode"],
                           "ending_score": best["metrics"]["score"], "ending_score_v2": best["metrics_v2"]["score"],
                           "last_hit_v2": {k: best["metrics_v2"].get(k) for k in ("last_hit_s", "last_hit_where",
                                           "last_hit_offset_from_nearest_beat_ms", "last_hit_offset_from_nearest_downbeat_ms",
                                           "ring_t30_s", "last_hit_offset_from_target_ms")},
                           "last_onset_s": best["metrics"]["last_onset_s"],
                           "last_onset_offset_from_beat_ms": best["metrics"]["last_onset_offset_from_beat_ms"],
                           "inpaint_frames": best["inpaint_frames"], "inpaint_s": best["inpaint_s"],
                           "body_bit_identical_before_ending": best["body_bit_identical_before_ending"],
                           **qc_file(mach, T_s), "loudness": ln_m, "hit": best["metrics"]["hit"]},
               "naive": {"file": str(d / "naive.wav"), "fade_s": round(fade_s, 3), **qc_file(nai, T_s), "loudness": ln_n},
               "candidates": cand_rows}
        report["cuts"].append(cut)
        m = cut["machine"]
        print(f":{T:g} {pl['kind']}: body {pl['body_end_s']}s, splices {pl['splices_out_s']}, ending {m['inpaint_s']} "
              f"-> best seed {m['seed']} ({m['mode']}) score {m['ending_score']}, {m['lufs']} LUFS {m['dbtp']} dBTP, "
              f"{m['tail_verdict']}")
    if args.dry_run:
        print(f"dry run: {an['downbeat_method']} downbeats, tempo {an['tempo']}, phase {an['downbeat_phase']} "
              f"(confidence {report['analysis']['downbeat_confidence']}); nothing rendered or written")
        return
    report["total_wall_s"] = round(time.time() - t_start, 1)
    report["render_wall_s"] = round(sum(c["render_wall_s"] for cut in report["cuts"] for c in cut["candidates"]), 1)
    (out / "qc.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out / 'qc.json'}  ({report['total_wall_s']}s total, {report['render_wall_s']}s in SA3)")


if __name__ == "__main__":
    main()
