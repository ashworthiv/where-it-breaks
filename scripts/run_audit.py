#!/usr/bin/env python3
"""Baseline audit runner: generate every brief's prompts with fixed seeds on local SA3 (MLX).

- Model: SA3 Medium via the official MLX runtime (vendor/stable-audio-3/optimized/mlx), $0, local.
- Every output gets a JSON sidecar: prompt, model, seed, steps, cfg, duration, mode, spec, timings.
- Resumable: skips outputs that already exist.
- Phase A = text-to-audio. Phase B = SA3 features on Phase A outputs (inpaint, continuation,
  audio-to-audio), as each brief calls for.

Usage:  python scripts/run_audit.py [--only 01,05] [--dry-run] [--model medium|sm-music]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
MLX = ROOT / "vendor/stable-audio-3/optimized/mlx"
OUT = ROOT / "audit/outputs"
SEEDS = [11, 22, 33]
STEPS = 8
CFG = 1.0
SR = 44100

DITS = {"medium": ("medium", "same-l"), "sm-music": ("sm-music", "same-s")}

# ── the plan ────────────────────────────────────────────────────────────────
BRIEFS = {
    "01_car_spot_30": dict(
        duration=30, spec=dict(bpm=120, key="A major", hits=[28.0]),
        prompts=[
            "Driving optimistic indie rock, electric guitars, live drums, bass, 120 BPM, A major, builds and lifts halfway, ends on one big final hit",
            "Upbeat cinematic indie rock for a car commercial, 120 BPM, A major, energetic drums, bright guitars, one big ending hit then ring out",
        ]),
    "02_sonic_logo_3s": dict(
        duration=3, spec=dict(key="A# major"),
        prompts=[
            "Short sonic logo, warm bright piano and soft mallets, four notes resolving to the tonic, Bb major, shimmer on the last note",
            "Three-second corporate mnemonic, piano and glockenspiel, Bb major, uplifting, clean ending",
            "Bank sonic logo, gentle piano motif, Bb major, final note rings out",
        ]),
    "03_trailer_build": dict(
        duration=45, spec=dict(bpm=100, hits=[38.0, 44.0]),
        prompts=[
            "Hybrid orchestral trailer, tense low string ostinato, synth pulse, 100 BPM, building riser into a massive braam hit, then silence, then a final stab",
            "Epic movie trailer teaser, dark tension, pulsing synths, 100 BPM, rising riser, huge impact hit, short button ending",
        ]),
    "04_library_alt_mixes": dict(
        duration=120, spec=dict(bpm=124, key="C major"),
        prompts=[
            "Upbeat corporate technology music, 124 BPM, C major, bright synths, piano, claps, clear intro, verse, chorus, and a real ending",
            "Positive modern tech corporate track, 124 BPM, C major, plucks and pads, punchy drums, structured with intro and outro",
        ]),
    "05_cutdowns_60_30_15_06": dict(
        duration=60, extra_durations=[30, 15, 6], spec=dict(bpm=96, key="G major", lufs_target=-24),
        prompts=[
            "Uplifting acoustic pop, strummed acoustic guitar, claps, glockenspiel, warm bass, 96 BPM, G major, hopeful",
            "Feel-good acoustic pop for a telecom ad, ukulele and acoustic guitar, hand claps, 96 BPM, G major, catchy hook",
        ]),
    "06_game_loop_bed": dict(
        duration=120, spec=dict(bpm=84, key="D major", loop=True),
        prompts=[
            "Cozy fantasy village exploration music, acoustic guitar, flute, light hand percussion, 84 BPM, D major, gentle, seamless loop",
            "Calm video game background loop, fingerpicked guitar, wooden flute, soft shaker, 84 BPM, D major",
        ]),
    "07_tv_promo_key_bpm": dict(
        duration=30, spec=dict(bpm=128, key="F# minor"),
        prompts=[
            "Dark pulsing electronic, F# minor, 128 BPM, tense synth bass, crime drama promo",
            "Dark crime drama TV promo music, driving electronic pulse, 128 BPM, F# minor, minimal, ominous",
            "Ominous techno pulse, 128 BPM, key of F sharp minor, analog synths, cinematic tension",
        ]),
    "08_podcast_intro_outro": dict(
        pair=True, spec=dict(bpm=90, key="F major", lufs_target=-16),
        prompts=[
            "Lo-fi indie, Rhodes electric piano, upright bass, brushed drums, 90 BPM, F major, warm and curious",
            "Warm jazzy lo-fi podcast theme, Rhodes, double bass, brush kit, 90 BPM, F major",
        ]),
    "09_retail_instore_broadcast_safe": dict(
        duration=180, spec=dict(bpm=115, key="A minor", lufs_target=-14),
        prompts=[
            "Feel-good nu-disco instrumental, 115 BPM, A minor, funky bass, disco strings, four-on-the-floor, no vocals",
            "Instrumental nu disco for a clothing store, groovy bassline, guitar licks, 115 BPM, A minor, upbeat, clean ending",
        ]),
    "10_remix_supplied_stem": dict(
        a2a=True, spec=dict(bpm=122, key="E minor"),
        prompts=[
            "Deep house, 122 BPM, E minor, four-on-the-floor kick, warm sub bass, chords",
            "Deep house remix, 122 BPM, E minor, shuffled hats, rolling bassline",
        ]),
}


def slug(i: int) -> str:
    return f"p{i + 1}"


def run_sa3(job: dict, model: str, dry: bool) -> dict | None:
    out = Path(job["out"])
    side = out.with_suffix(".json")
    if out.exists() and side.exists():
        return json.loads(side.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    dit, dec = DITS[model]
    cmd = [str(MLX / ".venv/bin/python"), str(MLX / "scripts/sa3_mlx.py"),
           "--prompt", job["prompt"], "--dit", dit, "--decoder", dec,
           "--seconds", f"{job['duration']}", "--seed", str(job["seed"]),
           "--steps", str(STEPS), "--cfg", str(CFG), "--out", str(out)]
    if job.get("init_audio"):
        cmd += ["--init-audio", str(job["init_audio"])]
        if job.get("inpaint_range"):
            a, b = job["inpaint_range"]
            cmd += ["--inpaint-range", f"{a},{b}"]
        else:
            cmd += ["--init-noise-level", str(job["init_noise_level"])]
    if dry:
        print("DRY", " ".join(cmd[2:]))
        return None
    env = dict(os.environ, HF_HOME=str(ROOT / "hf_home"))
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(MLX))
    wall = time.time() - t0
    txt = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr)
    if p.returncode != 0 or not out.exists():
        print(f"!! FAILED {out.name}\n{txt[-1500:]}", file=sys.stderr)
        (out.parent / (out.stem + ".error.txt")).write_text(txt)
        return None
    m_done = re.search(r"done\s+([\d.]+)s wall.*?peak RAM\s+([\d.]+ [GM]B)", txt)
    m_peak = re.search(r"audio \(\d+, \d+\)\s+peak ([\d.]+)\s+rms ([\d.]+)", txt)
    meta = {
        "brief": job["brief"], "mode": job["mode"], "prompt": job["prompt"],
        "model": f"stable-audio-3 {model} (MLX runtime, post-trained ARC weights, stabilityai/stable-audio-3-optimized)",
        "seed": job["seed"], "steps": STEPS, "cfg": CFG, "duration": job["duration"],
        "init_audio": str(job.get("init_audio") or ""), "init_noise_level": job.get("init_noise_level"),
        "inpaint_range": job.get("inpaint_range"), "spec": job.get("spec", {}), "note": job.get("note", ""),
        "gen_wall_s_reported": float(m_done.group(1)) if m_done else None,
        "peak_ram_reported": m_done.group(2) if m_done else None,
        "process_wall_s": round(wall, 2),
        "decoder_raw_peak": float(m_peak.group(1)) if m_peak else None,
        "decoder_raw_rms": float(m_peak.group(2)) if m_peak else None,
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    side.write_text(json.dumps(meta, indent=2))
    print(f"ok {out.relative_to(ROOT)}  {meta['gen_wall_s_reported']}s gen / {wall:.1f}s total  raw peak {meta['decoder_raw_peak']}")
    return meta


def write_wav(path: Path, audio: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1, 1), SR, subtype="PCM_16")


def make_synthetic_stem(path: Path, stretched: Path):
    """A lead line we fully own (pure numpy synthesis): E minor, 100 BPM, 16 bars, then stretched to 122 BPM."""
    if stretched.exists():
        return
    import librosa
    bpm, bars = 100, 16
    beat = 60 / bpm
    # E natural minor riff (MIDI), 8 eighth-notes per bar, 2-bar phrase repeated with variation
    riff = [64, 67, 71, 67, 74, 71, 67, 66, 64, 67, 71, 72, 71, 67, 66, 62]
    riff2 = [64, 67, 71, 67, 76, 74, 71, 67, 69, 67, 66, 64, 66, 67, 64, 59]
    notes = (riff + riff2) * (bars // 4)
    n_dur = beat / 2
    total = int(bars * 4 * beat * SR)
    y = np.zeros(total)
    for i, m in enumerate(notes):
        f = 440 * 2 ** ((m - 69) / 12)
        s = int(i * n_dur * SR)
        n = int(n_dur * SR * 0.9)
        t = np.arange(n) / SR
        tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 7))  # saw-ish
        env = np.minimum(1, t / 0.01) * np.exp(-t * 3)
        y[s:s + n] += 0.25 * tone * env
    y /= np.max(np.abs(y)) * 1.12
    write_wav(path, np.stack([y, y], axis=1))
    ys = librosa.effects.time_stretch(y.astype(np.float32), rate=122 / 100)
    write_wav(stretched, np.stack([ys, ys], axis=1))


def build_jobs(model: str) -> tuple[list[dict], list[dict]]:
    A, B = [], []
    for brief, cfg in BRIEFS.items():
        d = OUT / brief
        spec = cfg["spec"]
        for i, prompt in enumerate(cfg["prompts"]):
            for seed in SEEDS:
                tag = f"{slug(i)}_s{seed}"
                if cfg.get("pair"):
                    for kind, dur, suffix in (("intro", 15, ", short podcast intro with a clean ending"),
                                              ("outro", 30, ", podcast outro with a longer ending")):
                        A.append(dict(brief=brief, mode=f"t2a-{kind}", prompt=prompt + suffix, seed=seed,
                                      duration=dur, spec=spec, out=d / f"{tag}_{kind}_t2a.wav"))
                    intro = d / f"{tag}_intro_t2a.wav"
                    B.append(dict(brief=brief, mode="continuation", prompt=prompt + ", podcast outro with a longer ending",
                                  seed=seed, duration=45, init_audio=intro, inpaint_range=(15, 45), spec=spec,
                                  out=d / f"{tag}_intro+outro_continuation.wav",
                                  note="Outro made by continuing the intro (SA3 continuation) to test consistency."))
                    continue
                if cfg.get("a2a"):
                    stem = d / "_source_stem_122bpm.wav"
                    for nl in (0.5, 0.8):
                        B.append(dict(brief=brief, mode="audio-to-audio", prompt=prompt, seed=seed, duration=None,
                                      init_audio=stem, init_noise_level=nl, spec=spec,
                                      out=d / f"{tag}_a2a_n{int(nl * 10):02d}.wav",
                                      note="Synthetic E-minor lead stem (numpy, 100->122 BPM) as init audio."))
                    continue
                base = d / f"{tag}_t2a_{cfg['duration']}s.wav"
                A.append(dict(brief=brief, mode="t2a", prompt=prompt, seed=seed, duration=cfg["duration"],
                              spec=spec, out=base))
                for ed in cfg.get("extra_durations", []):
                    A.append(dict(brief=brief, mode="t2a-variable-length", prompt=prompt, seed=seed, duration=ed,
                                  spec=spec, out=d / f"{tag}_t2a_{ed}s.wav",
                                  note="Same prompt+seed, shorter duration (variable-length generation)."))
                if brief == "01_car_spot_30":
                    B.append(dict(brief=brief, mode="inpaint", prompt="one huge final orchestral rock hit on the downbeat, then ring out, " + prompt,
                                  seed=seed, duration=30, init_audio=base, inpaint_range=(27.9, 30.0), spec=spec,
                                  out=d / f"{tag}_inpaint_hit28.wav",
                                  note="Inpaint 27.9-30.0 s asking for a logo hit at 28.0 s."))
                if brief == "03_trailer_build":
                    s1 = d / f"{tag}_inpaint_hit38.wav"
                    B.append(dict(brief=brief, mode="inpaint", prompt="massive cinematic braam impact hit, then ringing silence",
                                  seed=seed, duration=45, init_audio=base, inpaint_range=(37.9, 40.0), spec=spec,
                                  out=s1, note="Pass 1: inpaint 37.9-40 s asking for the title hit at 38.0 s."))
                    B.append(dict(brief=brief, mode="inpaint", prompt="single short orchestral stab, button ending",
                                  seed=seed, duration=45, init_audio=s1, inpaint_range=(43.9, 45.0), spec=spec,
                                  out=d / f"{tag}_inpaint_hit38_button44.wav",
                                  note="Pass 2: inpaint 43.9-45 s asking for a button at 44.0 s."))
                if brief == "05_cutdowns_60_30_15_06":
                    for n, (a, b) in {30: (26, 30), 15: (11, 15), 6: (3.5, 6)}.items():
                        B.append(dict(brief=brief, mode="inpaint-ending", prompt=prompt + ", final ending, last chord rings out",
                                      seed=seed, duration=n, init_audio=base, inpaint_range=(a, b), spec=spec,
                                      out=d / f"{tag}_cut{n:02d}_inpaint_ending.wav",
                                      note=f"First {n}s of the :60 (runtime trims init audio to --seconds), "
                                           f"inpaint {a}-{b}s asking for an ending."))
                if brief == "06_game_loop_bed":
                    B.append(dict(brief=brief, mode="loop-seam-inpaint", prompt=prompt, seed=seed, duration=120,
                                  init_audio=d / f"{tag}_rotated.wav", inpaint_range=(58, 62), spec=spec,
                                  out=d / f"{tag}_rotated_inpaint.wav", rotate_from=base,
                                  note="Rotate the loop by 60 s so the seam sits at 60 s, inpaint 58-62 s, rotate back."))
    return A, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma list of brief prefixes, e.g. 01,05")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default="medium", choices=list(DITS))
    ap.add_argument("--phase", default="AB", help="A, B or AB")
    args = ap.parse_args()
    A, B = build_jobs(args.model)
    if args.only:
        keep = tuple(args.only.split(","))
        A = [j for j in A if j["brief"].startswith(keep)]
        B = [j for j in B if j["brief"].startswith(keep)]
    (ROOT / "audit/plan.json").write_text(json.dumps(
        {"model": args.model, "seeds": SEEDS, "steps": STEPS, "cfg": CFG,
         "briefs": BRIEFS}, indent=2))
    print(f"{len(A)} text-to-audio jobs, {len(B)} feature jobs")
    if "A" in args.phase:
        for j in A:
            run_sa3(j, args.model, args.dry_run)
    if "B" in args.phase:
        for j in B:
            if j["brief"].startswith("10"):
                make_synthetic_stem(OUT / j["brief"] / "_source_stem_100bpm.wav", Path(j["init_audio"]))
                if j["duration"] is None:
                    j["duration"] = round(sf.info(str(j["init_audio"])).duration, 2)
            if j.get("rotate_from"):
                src = Path(j["rotate_from"])
                if not src.exists():
                    print(f"!! missing {src}", file=sys.stderr)
                    continue
                if not Path(j["init_audio"]).exists():
                    y, _ = sf.read(str(src), always_2d=True)
                    write_wav(Path(j["init_audio"]), np.roll(y, -len(y) // 2, axis=0))
            if not Path(j["init_audio"]).exists():
                print(f"!! missing init audio {j['init_audio']}", file=sys.stderr)
                continue
            meta = run_sa3(j, args.model, args.dry_run)
            if meta and j.get("rotate_from"):
                y, _ = sf.read(j["out"], always_2d=True)
                final = Path(str(j["out"]).replace("_rotated_inpaint", "_loopfixed"))
                write_wav(final, np.roll(y, len(y) // 2, axis=0))
                m2 = dict(meta, mode="loop-seam-inpaint (rotated back)",
                          note=meta["note"] + " This file is the rotated-back result.")
                final.with_suffix(".json").write_text(json.dumps(m2, indent=2))


if __name__ == "__main__":
    main()
