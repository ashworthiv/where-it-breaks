#!/usr/bin/env python3
"""Clipping ABX: is the hard clip that Stability's MLX writer applies audible at normal playback?

The question
------------
SA3's MLX CLI (`sa3_mlx.py` save_wav) does `np.clip(audio, -1, 1)` and writes 16-bit PCM. The decoder often
peaks above 1.0 (raw peak > 1.0 in 94 of 144 unique MLX renders in the field audit, max 1.777). FINDINGS #6
says I heard crunch in the worst 8 s, but with no unclipped reference. This builds that reference.

Design (and why)
----------------
1. Re-render each chosen file with the SAME prompt / seed / steps / cfg / duration / init audio / inpaint
   range / model, read from its sidecar `*.json` and passed exactly the way `scripts/run_audit.py` did, but
   through `fixer/sa3_float.py`, which only swaps the writer for a 32-bit float WAV (no clip).
2. Determinism check: the new float render, hard-clipped to ±1 and quantized with the stock formula
   `(np.clip(a, -1, 1) * 32767.0).astype(np.int16)`, is compared with the original 16-bit file. We report the
   max abs difference in LSB. If it is not 0, the old file is NOT used in the test at all.
3. Either way the test compares two versions of the SAME new render, which is the cleaner design:
       A = the new float render (unclipped)
       B = exactly what the stock writer makes from A: clip to ±1, then 16-bit (read back as int16 / 32767)
   So A and B differ only by the writer. Nothing else (seed jitter, model nondeterminism) can leak in.
4. Level matching. The question is whether the clip the stock writer applies is audible when you play the
   file at a normal level. So B is clipped at its ORIGINAL level (we do NOT turn A down first and then clip,
   which would remove the clipping and test nothing). Then A and B both get the SAME downward gain g, chosen
   so A's 4x-oversampled (true) peak lands at -1 dBFS. Neither file clips in the browser or the DAC, and the
   only difference left is the clipped peaks. B's RMS ends up a hair lower than A's (the clipped-off energy);
   that is part of the effect, not a level mismatch, and the manifest reports it per trial.
5. Segments: SEG_S seconds (default 5) centred on the densest run of samples with |A| > 1.0 (= the samples
   the stock writer clips). 15 ms raised-cosine fades, applied identically after clipping, to avoid clicks.
6. Trials: 2 practice trials first (answer shown) using an exaggerated clip, B = clip(A * 2, ±1) / 2
   (+6 dB of drive; B is then RMS-matched to A, because at +6 dB the clip costs ~1-2 dB of RMS and the
   practice should teach the crunch, not "B is quieter"), so the listener learns what clipping sounds like. 2 more exaggerated "control"
   trials are hidden among the real ones as a setup / attention check. Then TRIALS_PER_FILE real ABX trials
   per file, shuffled. In every trial A = unclipped, B = clipped (the page says so), X = A or B at random.
   Files are written as 24-bit PCM (identical treatment for A and B; no dither needed at 24-bit).
   The key stays in KEY_do_not_open.json; app.py never serves it.

Stages: select -> render -> verify -> build (default: all). `render` refuses while a LoRA training run is
using the GPU (`pgrep -f lora_train_mlx`) unless --force. `--standin` builds the same trial set from synthetic
stand-in audio (no SA3, no GPU) to test the page.

Usage (project venv; the render stage calls the MLX venv itself):
  .venv/bin/python audit/clip_abx/make_clip_abx.py                 # all stages
  .venv/bin/python audit/clip_abx/make_clip_abx.py --stage select  # just show the file choice
  .venv/bin/python audit/clip_abx/make_clip_abx.py --standin scratch/clip_abx_standin
  .venv/bin/python audit/clip_abx/app.py                           # then open http://localhost:8783
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "audit/clip_abx"
OUTPUTS = ROOT / "audit/outputs"
MLX = ROOT / "vendor/stable-audio-3/optimized/mlx"
MLX_PY = MLX / ".venv/bin/python"
FLOAT_RUNNER = ROOT / "fixer/sa3_float.py"
SR = 44100

# The two files I heard in audit/ear_session/session.json q20 (always included, first).
Q20 = ["audit/outputs/09_retail_instore_broadcast_safe/p2_s11_t2a_180s.wav",
       "audit/outputs/03_trailer_build/p2_s22_inpaint_hit38.wav"]
DITS = {"medium": ("medium", "same-l"), "sm-music": ("sm-music", "same-s")}  # same map as scripts/run_audit.py

TARGET_PEAK_DB = -1.0
DRIVE = 2.0        # practice / control: +6 dB into the clipper, then -6 dB back
FADE_S = 0.015


# ── selection ────────────────────────────────────────────────────────────────
def lineage(rel: str) -> str:
    """Files from the same brief/prompt/seed share audio (an inpaint re-decodes its source), so take one each."""
    p = Path(rel)
    m = re.match(r"(p\d+_s\d+)", p.stem)
    return f"{p.parent.name}/{m.group(1) if m else p.stem}"


def select(n_extra: int) -> list[dict]:
    rows = list(csv.DictReader(open(ROOT / "audit/metrics.csv")))
    rows = [r for r in rows if r.get("clipped_samples")]
    rows.sort(key=lambda r: -float(r["clipped_samples"]))
    by_file = {r["file"]: r for r in rows}
    chosen, seen = [], set()

    def add(rel):
        side = (ROOT / rel).with_suffix(".json")
        if not side.exists():
            return False
        meta = json.loads(side.read_text())
        if "rotated back" in meta.get("mode", "") or "_rotated" in rel:  # post-processed, not a direct render
            return False
        if lineage(rel) in seen:
            return False
        seen.add(lineage(rel))
        chosen.append(dict(id=f"f{len(chosen) + 1}", rel=rel, meta=meta,
                           clipped_samples=int(float(by_file.get(rel, {}).get("clipped_samples", 0) or 0))))
        return True

    for rel in Q20:
        if not add(rel):
            sys.exit(f"q20 file missing or unusable: {rel}")
    for r in rows:
        if len(chosen) >= 2 + n_extra:
            break
        add(r["file"])
    return chosen


def sa3_cmd(meta: dict, out: Path) -> list[str]:
    """Rebuild the exact CLI call scripts/run_audit.py made, but via fixer/sa3_float.py."""
    model = meta["model"].split()[1]  # "stable-audio-3 medium (MLX ...)" -> "medium"
    dit, dec = DITS[model]
    cmd = [str(MLX_PY), str(FLOAT_RUNNER),
           "--prompt", meta["prompt"], "--dit", dit, "--decoder", dec,
           "--seconds", f"{meta['duration']}", "--seed", str(meta["seed"]),
           "--steps", str(meta["steps"]), "--cfg", str(meta["cfg"]), "--out", str(out)]
    if meta.get("init_audio"):
        cmd += ["--init-audio", meta["init_audio"]]
        if meta.get("inpaint_range"):
            a, b = meta["inpaint_range"]
            cmd += ["--inpaint-range", f"{a},{b}"]
        else:
            cmd += ["--init-noise-level", str(meta["init_noise_level"])]
    return cmd


# ── render ───────────────────────────────────────────────────────────────────
def gpu_busy() -> bool:
    return subprocess.run(["pgrep", "-f", "lora_train_mlx"], capture_output=True).returncode == 0


def render(files: list[dict], force: bool):
    rdir = HERE / "renders"
    rdir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not (rdir / f"{f['id']}.float.wav").exists()]
    if not todo:
        print("render: all float renders already exist")
        return
    if gpu_busy() and not force:
        sys.exit("render: a LoRA training run (lora_train_mlx) is using the GPU. Refusing. "
                 "Wait for it to finish, or pass --force.")
    import os
    env = dict(os.environ, HF_HOME=str(ROOT / "hf_home"))
    for f in todo:
        out = rdir / f"{f['id']}.float.wav"
        if f["meta"].get("init_audio") and not Path(f["meta"]["init_audio"]).exists():
            sys.exit(f"render: init audio missing for {f['rel']}: {f['meta']['init_audio']}")
        cmd = sa3_cmd(f["meta"], out)
        print(f"render {f['id']}  {f['rel']}")
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(MLX))
        log = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr)
        (rdir / f"{f['id']}.log").write_text(" ".join(cmd[2:]) + "\n\n" + log)
        if p.returncode != 0 or not out.exists():
            sys.exit(f"render failed for {f['rel']}; see {rdir / (f['id'] + '.log')}")


# ── verify ───────────────────────────────────────────────────────────────────
def stock_writer(a: np.ndarray) -> np.ndarray:
    """Bit-exact copy of sa3_mlx.save_wav's conversion: (T, C) float32 -> int16."""
    a = np.clip(a.astype(np.float32), -1.0, 1.0)
    return (a * 32767.0).astype(np.int16)


def verify(files: list[dict]) -> list[dict]:
    out = []
    for f in files:
        fl = HERE / "renders" / f"{f['id']}.float.wav"
        A, sr = sf.read(fl, dtype="float32", always_2d=True)
        orig, sr0 = sf.read(ROOT / f["rel"], dtype="int16", always_2d=True)
        assert sr == sr0 == SR, (sr, sr0)
        new16 = stock_writer(A)
        res = dict(id=f["id"], rel=f["rel"], raw_peak_new=round(float(np.abs(A).max()), 4),
                   raw_peak_sidecar=f["meta"].get("decoder_raw_peak"),
                   samples_over_1=int((np.abs(A) > 1.0).sum()), clipped_samples_metrics=f["clipped_samples"])
        if new16.shape != orig.shape:
            res.update(identical=False, note=f"shape differs {new16.shape} vs {orig.shape}")
        else:
            d = np.abs(new16.astype(np.int32) - orig.astype(np.int32))
            res.update(identical=bool(d.max() == 0), max_abs_diff_lsb=int(d.max()),
                       n_samples_differ=int((d > 0).sum()))
        out.append(res)
        tag = "BIT-IDENTICAL" if res.get("identical") else "NOT identical"
        print(f"verify {f['id']} {tag:13}  max diff {res.get('max_abs_diff_lsb', '?')} LSB  "
              f"differ {res.get('n_samples_differ', '?')}  raw peak {res['raw_peak_new']} "
              f"(sidecar {res['raw_peak_sidecar']})  {f['rel']}")
    if not all(r.get("identical") for r in out):
        print("verify: NOT all renders reproduce the original files bit-for-bit. The test still compares A vs "
              "clip(A) of the SAME new render, so it stays valid; but say 'the re-render differs from the "
              "original by up to N LSB' wherever the originals are cited.")
    return out


# ── build ────────────────────────────────────────────────────────────────────
def true_peak(x: np.ndarray) -> float:
    return float(np.abs(resample_poly(x.astype(np.float64), 4, 1, axis=0)).max())


def densest_window(A: np.ndarray, seg_s: float) -> tuple[int, int, int]:
    L = int(seg_s * SR)
    over = (np.abs(A) > 1.0).any(axis=1).astype(np.int64)
    if len(A) <= L:
        return 0, len(A), int(over.sum())
    c = np.concatenate([[0], np.cumsum(over)])
    counts = c[L:] - c[:-L]
    s = int(np.argmax(counts))
    return s, s + L, int(counts[s])


def fade(x: np.ndarray) -> np.ndarray:
    n = int(FADE_S * SR)
    w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    x = x.copy()
    x[:n] *= w[:, None]
    x[-n:] *= w[::-1][:, None]
    return x


def clip_markers(seg: np.ndarray, k: int = 3) -> list[float]:
    """Where in the segment the clipping is (fractions 0..1), top k 50 ms bins. Same for A and B: reveals nothing."""
    over = (np.abs(seg) > 1.0).any(axis=1)
    b = int(0.05 * SR)
    nb = len(over) // b
    counts = over[: nb * b].reshape(nb, b).sum(axis=1)
    idx = [i for i in np.argsort(-counts)[:k] if counts[i] > 0]
    return sorted(round((i + 0.5) / nb, 3) for i in idx)


def make_pair(Aseg: np.ndarray, drive: float = 1.0):
    """Returns (A_out, B_out, info). B = stock writer at original level (x drive), then the same gain on both."""
    B16 = stock_writer(Aseg * drive)
    B = B16.astype(np.float32) / 32767.0 / drive
    g = min(1.0, 10 ** (TARGET_PEAK_DB / 20) / true_peak(Aseg))
    a, b = fade(Aseg * g), fade(B * g)
    rms = lambda x: 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    if drive != 1.0:  # exaggerated trials only: RMS-match B so practice teaches the crunch, not "B is quieter"
        b = b * 10 ** ((rms(a) - rms(b)) / 20)
    resid = Aseg.astype(np.float64) - B.astype(np.float64)
    info = dict(gain_db=round(20 * np.log10(g), 2), drive_db=round(20 * np.log10(drive), 1),
                a_true_peak_dbfs_after_gain=round(20 * np.log10(true_peak(a)), 2),
                b_rms_minus_a_rms_db=round(rms(b) - rms(a), 3),
                residual_rms_dbfs_at_original_level=round(rms(resid), 1),
                clipped_samples_in_seg=int((np.abs(Aseg * drive) > 1.0).sum()))
    return a, b, info


def build(entries: list[dict], out_dir: Path, seg_s: float, per_file: int, seed: int, verify_res=None):
    """entries: [{id, label, float_path}]. Writes trials/ + KEY + manifest under out_dir."""
    rnd = random.Random(seed)
    tdir = out_dir / "trials"
    tdir.mkdir(parents=True, exist_ok=True)
    for old in tdir.glob("t*_?.wav"):
        old.unlink()
    segs, manifest = {}, dict(seg_s=seg_s, target_peak_dbfs=TARGET_PEAK_DB, drive_db=round(20 * np.log10(DRIVE), 1),
                              seed=seed, files=[], determinism=verify_res)
    for e in entries:
        A, sr = sf.read(e["float_path"], dtype="float32", always_2d=True)
        assert sr == SR
        s, t, n = densest_window(A, seg_s)
        segs[e["id"]] = A[s:t]
        manifest["files"].append(dict(id=e["id"], label=e["label"], src=str(e["float_path"]),
                                      seg_start_s=round(s / SR, 3), seg_end_s=round(t / SR, 3),
                                      frames_over_1_in_seg=n, raw_peak=round(float(np.abs(A).max()), 4),
                                      seg_peak_dbfs=round(20 * np.log10(float(np.abs(A[s:t]).max())), 2)))
        print(f"build {e['id']}: segment {s / SR:.2f}-{t / SR:.2f} s, {n} frames over 1.0, {e['label']}")

    ids = [e["id"] for e in entries]
    plan = [("TRAIN", ids[i % len(ids)], DRIVE) for i in range(2)]
    ctrl = [("CTRL", ids[i % len(ids)], DRIVE) for i in range(2)]
    test = [("TEST", fid, 1.0) for fid in ids for _ in range(per_file)]
    rest = ctrl + test
    rnd.shuffle(rest)
    plan += rest

    key, trial_info = [], []
    for i, (kind, fid, drive) in enumerate(plan):
        a, b, info = make_pair(segs[fid], drive)
        x_is = rnd.choice("AB")
        for nm, y in (("A", a), ("B", b), ("X", a if x_is == "A" else b)):
            sf.write(tdir / f"t{i:02d}_{nm}.wav", y, SR, subtype="PCM_24")
        mk = clip_markers(segs[fid] * drive)
        key.append(dict(i=i, set=kind, file=fid, x_is=x_is, marks=mk))
        trial_info.append(dict(i=i, set=kind, file=fid, **info))
    (out_dir / "KEY_do_not_open.json").write_text(json.dumps(key, indent=1))
    manifest["trials"] = trial_info
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"build: {len(plan)} trials ({sum(k == 'TEST' for k, _, _ in plan)} real, 2 practice, 2 hidden controls) "
          f"-> {tdir}")


# ── stand-in audio (page test only) ──────────────────────────────────────────
def make_standin(d: Path) -> list[dict]:
    """Synthetic 'hot mix': kick + snare noise + square/sine chord, peaks 1.6 and 1.25. Not SA3. Page test only."""
    rng = np.random.default_rng(0)
    rd = d / "renders"
    rd.mkdir(parents=True, exist_ok=True)
    out = []
    for k, hot in enumerate((1.6, 1.25)):
        n = 12 * SR
        t = np.arange(n) / SR
        y = 0.18 * np.sign(np.sin(2 * np.pi * 110 * t)) * 0.5 + 0.12 * np.sin(2 * np.pi * 220 * t)
        for beat in np.arange(0, 12, 0.5):
            i = int(beat * SR)
            m = min(n - i, int(0.25 * SR))
            env = np.exp(-np.arange(m) / (0.04 * SR))
            if int(beat * 2) % 2 == 0:
                y[i:i + m] += hot * env * np.sin(2 * np.pi * 55 * np.arange(m) / SR * (1 + 2 * env))
            else:
                y[i:i + m] += 0.5 * hot * env * rng.standard_normal(m)
        Y = np.stack([y, 0.97 * y], axis=1)
        Y = (Y * hot / np.abs(Y).max()).astype(np.float32)  # peak = hot, like SA3's 1.28-1.78 overshoots
        p = rd / f"s{k + 1}.float.wav"
        sf.write(p, Y, SR, subtype="FLOAT")
        out.append(dict(id=f"s{k + 1}", label=f"STAND-IN synthetic, peak {np.abs(Y).max():.2f}", float_path=p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", default="all", choices=["all", "select", "render", "verify", "build"])
    ap.add_argument("--n-extra", type=int, default=4, help="most-clipped files to add after the two q20 files")
    ap.add_argument("--seg-s", type=float, default=5.0, help="segment length, 4-6 s")
    ap.add_argument("--trials-per-file", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--force", action="store_true", help="render even while lora_train_mlx is running")
    ap.add_argument("--standin", metavar="DIR", help="build trials from synthetic audio into DIR (no SA3)")
    a = ap.parse_args()
    if not 4.0 <= a.seg_s <= 6.0:
        ap.error("--seg-s must be 4-6 s")

    if a.standin:
        d = (ROOT / a.standin) if not Path(a.standin).is_absolute() else Path(a.standin)
        build(make_standin(d), d, a.seg_s, a.trials_per_file, a.seed, verify_res="stand-in: not applicable")
        return

    files = select(a.n_extra)
    print("selected:")
    for f in files:
        m = f["meta"]
        print(f"  {f['id']}  {f['clipped_samples']:5d} clipped  raw peak {m.get('decoder_raw_peak')}  "
              f"{m['mode']:10}  {f['rel']}")
    (HERE / "selection.json").write_text(json.dumps(
        [dict(id=f["id"], rel=f["rel"], cmd=sa3_cmd(f["meta"], HERE / "renders" / f"{f['id']}.float.wav")[1:])
         for f in files], indent=1))
    if a.stage == "select":
        return
    if a.stage in ("all", "render"):
        render(files, a.force)
        if a.stage == "render":
            return
    missing = [f["id"] for f in files if not (HERE / "renders" / f"{f['id']}.float.wav").exists()]
    if missing:
        sys.exit(f"no float renders yet for {missing}; run the render stage first")
    vres = verify(files)
    (HERE / "determinism.json").write_text(json.dumps(vres, indent=1))
    if a.stage == "verify":
        return
    entries = [dict(id=f["id"], label=f["rel"], float_path=HERE / "renders" / f"{f['id']}.float.wav") for f in files]
    build(entries, HERE, a.seg_s, a.trials_per_file, a.seed, verify_res=vres)


if __name__ == "__main__":
    main()
