#!/usr/bin/env python3
"""Render base vs LoRA for the fixed bassoon eval set, then loudness-match every clip for blind listening.

What it does
  1. Renders every prompt x seed (+ 2 practice pairs) from eval/bassoon_prompts.json with the shipped
     Medium ARC model, 8 steps, CFG 1 (the defaults), 20 s, through fixer/sa3_float.py (float WAV, no clipping).
     Base renders are made once and reused for every checkpoint (same prompt, seed, settings).
  2. Same thing with each LoRA checkpoint applied (`--lora CKPT strength=S`).
  3. Loudness match: for each prompt x seed, base and EVERY checkpoint's render go to one common
     target (-23 LUFS, BS.1770 via pyloudnorm). If any file in that group would peak above -1 dBFS
     (sample peak), the whole group's target is lowered together, so pairs stay level-matched.
     Listening copies are 24-bit PCM (peak <= -1 dBFS, so nothing clips); raw float renders are kept.
  4. Writes <root>/manifest.json (settings, prompts, every render with loudness/gain/cmd), which
     lora_ab_app.py and lora_memorization.py read.

Refuses to run while training is running (pgrep -f 'lora_train_mlx\\.py'), unless --force:
the GPU is shared and a render would slow training and could run out of memory.

Usage (project venv: it needs pyloudnorm; SA3 itself runs in the MLX venv as a subprocess):
  .venv/bin/python scripts/lora_eval_render.py --all-checkpoints experiments/runs/bsn_mlx_r16_1k/out
  .venv/bin/python scripts/lora_eval_render.py --checkpoint path/to/x-step=1000-epoch=29.safetensors
  .venv/bin/python scripts/lora_eval_render.py --base-only            # just the base side
  .venv/bin/python scripts/lora_eval_render.py --rematch              # redo step 3+4 only, no rendering
  ... --dry-run                                                       # print the plan, render nothing

Layout (<root> = experiments/evals/bassoon_lora unless --root):
  kinds: test = seeds 11/22/33 (the A/B), practice = seed 99, selection = 44/55 (picker, LoRA only),
         confirm = 66/77/88 (only with --confirm: a second, fresh A/B for a checkpoint the picker chose)
  raw/base/<pid>_s<seed>.wav (+.json sidecar)      raw/step0250/...      (float32, as rendered)
  matched/base/<pid>_s<seed>.wav                   matched/step0250/...  (24-bit, loudness matched)
  manifest.json

--stand-in DIR is for testing the pipeline without a GPU: instead of rendering, it copies WAVs from DIR
(cycled) into place. The manifest is marked stand_in=true and the listening page shows a banner.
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
MLX = ROOT / "vendor/stable-audio-3/optimized/mlx"
MLX_PY = MLX / ".venv/bin/python"
SA3_FLOAT = ROOT / "fixer/sa3_float.py"
PROMPTS = ROOT / "eval/bassoon_prompts.json"
DEFAULT_ROOT = ROOT / "experiments/evals/bassoon_lora"
DEFAULT_RUN = ROOT / "experiments/runs/bsn_mlx_r16_1k/out"
TARGET_LUFS = -23.0
PEAK_CAP_DBFS = -1.0
STEP_RE = re.compile(r"step=(\d+)")


def db(x: float) -> float:
    return 20 * np.log10(max(x, 1e-12))


def training_running() -> list[str]:
    p = subprocess.run(["pgrep", "-fl", r"lora_train_mlx\.py"], capture_output=True, text=True)
    me = str(os.getpid())
    # only the trainer itself (a python process); shell loops that merely wait on it don't count
    return [ln for ln in p.stdout.splitlines()
            if ln.strip() and ln.split()[0] != me and "python" in ln.split(None, 2)[1].lower()]


def ckpt_tag(path: Path, strength: float) -> str:
    m = STEP_RE.search(path.name)
    if not m:
        sys.exit(f"can't read step= from checkpoint name: {path.name}")
    tag = f"step{int(m.group(1)):04d}"
    return tag if strength == 1.0 else f"{tag}_str{strength:g}"


def find_checkpoints(d: Path) -> list[Path]:
    cks = [p for p in d.rglob("*.safetensors") if p.parent.name == "checkpoints" and STEP_RE.search(p.name)]
    return sorted(cks, key=lambda p: int(STEP_RE.search(p.name).group(1)))


def plan_items(cfg: dict, selection: bool = True, confirm: bool = True) -> list[dict]:
    """Every (prompt, seed) to render. kind: test (scored A/B), practice (A/B warm-up, not scored),
    selection (checkpoint picker only; LoRA side only), confirm (fresh A/B pairs for a second checkpoint)."""
    by_id = {p["id"]: p for p in cfg["prompts"]}

    def it(p, s, kind):
        return dict(pid=p["id"], seed=s, group=p["group"], prompt=p["prompt"], kind=kind, practice=kind == "practice")
    items = [it(p, s, "test") for p in cfg["prompts"] for s in cfg["seeds"]]
    items += [it(by_id[pr["id"]], pr["seed"], "practice") for pr in cfg.get("practice", [])]
    if selection:
        items += [it(p, s, "selection") for p in cfg["prompts"] for s in cfg.get("selection_seeds", [])]
    if confirm:
        items += [it(p, s, "confirm") for p in cfg["prompts"] for s in cfg.get("confirm_seeds", [])]
    seen = set()
    for x in items:
        k = (x["pid"], x["seed"])
        if k in seen:
            sys.exit(f"duplicate prompt x seed in plan: {k} (seeds, practice and selection seeds must not overlap)")
        seen.add(k)
    return items


def render(item: dict, out: Path, settings: dict, ckpt: Path | None, strength: float,
           stand_in: list[Path] | None, k: int) -> dict:
    cmd = [str(MLX_PY), str(SA3_FLOAT), "--prompt", item["prompt"], "--dit", settings["dit"],
           "--decoder", settings["decoder"], "--seconds", str(settings["seconds"]), "--seed", str(item["seed"]),
           "--steps", str(settings["steps"]), "--cfg", str(settings["cfg"]), "--out", str(out)]
    if ckpt:
        cmd += ["--lora", str(ckpt), f"strength={strength:g}"]
    t0 = time.time()
    if stand_in:
        shutil.copyfile(stand_in[k % len(stand_in)], out)
        log = f"STAND-IN: copied {stand_in[k % len(stand_in)]}"
    else:
        env = dict(os.environ, HF_HOME=str(ROOT / "hf_home"))
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(MLX))
        log = p.stdout + p.stderr
        if p.returncode != 0 or not out.exists():
            raise RuntimeError(f"render failed: {out.name}\n{log[-3000:]}")
        if ckpt:  # the DiT loader prints "lora: merged N layer(s) from M adapter(s)"; N=0 means a silent no-op
            m = re.search(r"lora: merged (\d+) layer", log)
            if not m or int(m.group(1)) == 0:
                raise RuntimeError(f"LoRA was not merged for {out.name}; refusing to trust it\n{log[-3000:]}")
            log = m.group(0) + "\n" + log
    meta = dict(item, ckpt=str(ckpt) if ckpt else None, lora_strength=strength if ckpt else None, cmd=cmd,
                settings=settings, wall_s=round(time.time() - t0, 2), date=time.strftime("%Y-%m-%d %H:%M:%S"),
                stand_in=bool(stand_in), log_tail=log[-1500:])
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def rematch(root: Path, cfg: dict, stand_in: bool) -> dict:
    """Loudness-match base + all checkpoints per prompt x seed to one common target, write manifest."""
    import pyloudnorm as pyln
    raw = root / "raw"
    tags = sorted(d.name for d in raw.iterdir() if d.is_dir()) if raw.exists() else []
    if "base" not in tags:
        sys.exit("no base renders yet (raw/base). Run without --rematch first.")
    items = plan_items(cfg)
    renders, groups = [], {}
    for it in items:
        key = f"{it['pid']}_s{it['seed']}"
        files = {t: raw / t / f"{key}.wav" for t in tags if (raw / t / f"{key}.wav").exists()}
        stats = {}
        for t, f in files.items():
            x, sr = sf.read(f, dtype="float32", always_2d=True)
            if not np.isfinite(x).all():
                sys.exit(f"non-finite samples in {f}")
            lufs = pyln.Meter(sr).integrated_loudness(x)
            stats[t] = dict(x=x, sr=sr, lufs=float(lufs), peak_db=db(float(np.abs(x).max())))
        if not stats:
            continue
        # common target: -23 LUFS, lowered for the whole group if any file would peak above the cap
        target = TARGET_LUFS
        for t, s in stats.items():
            if np.isfinite(s["lufs"]):
                target = min(target, PEAK_CAP_DBFS - s["peak_db"] + s["lufs"])
        target = float(target)
        groups[key] = dict(target_lufs=round(target, 2), lowered_for_peak=bool(target < TARGET_LUFS))
        for t, s in stats.items():
            mdir = root / "matched" / t
            mdir.mkdir(parents=True, exist_ok=True)
            mf = mdir / f"{key}.wav"
            silent = not np.isfinite(s["lufs"])
            gain = 0.0 if silent else target - s["lufs"]
            y = s["x"] * (10 ** (gain / 20))
            if np.abs(y).max() > 10 ** (PEAK_CAP_DBFS / 20) + 1e-6:
                sys.exit(f"bug: {mf} would exceed the peak cap")
            sf.write(mf, y, s["sr"], subtype="PCM_24")
            side = (raw / t / f"{key}.json")
            meta = json.loads(side.read_text()) if side.exists() else {}
            renders.append(dict(tag=t, pid=it["pid"], seed=it["seed"], group=it["group"], kind=it["kind"],
                                practice=it["practice"],
                                prompt=it["prompt"], raw=str(files[t].relative_to(root)),
                                matched=str(mf.relative_to(root)), lufs_raw=None if silent else round(s["lufs"], 2),
                                peak_raw_dbfs=round(s["peak_db"], 2), gain_db=round(gain, 2),
                                target_lufs=round(target, 2), silent=silent, ckpt=meta.get("ckpt"),
                                lora_strength=meta.get("lora_strength"), wall_s=meta.get("wall_s")))
    # sanity: a LoRA render bit-identical to base means the adapter did nothing
    identical = []
    if not stand_in:
        for r in renders:
            bf = root / "raw/base" / Path(r["raw"]).name
            if r["tag"] != "base" and bf.exists():
                a = sf.read(root / r["raw"], dtype="float32")[0]
                b = sf.read(bf, dtype="float32")[0]
                if a.shape == b.shape and np.array_equal(a, b):
                    identical.append(r["raw"])
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), stand_in=stand_in, prompts_file=str(PROMPTS.relative_to(ROOT)),
               prompts=cfg["prompts"], seeds=cfg["seeds"], practice=cfg.get("practice", []),
               selection_seeds=cfg.get("selection_seeds", []), confirm_seeds=cfg.get("confirm_seeds", []),
               settings=cfg["settings"],
               loudness=dict(target_lufs=TARGET_LUFS, peak_cap_dbfs=PEAK_CAP_DBFS, meter="pyloudnorm BS.1770",
                             rule="common target per prompt x seed across base + all checkpoints"),
               tags=tags, groups=groups, renders=renders, identical_to_base=identical)
    (root / "manifest.json").write_text(json.dumps(man, indent=1))
    low = sum(g["lowered_for_peak"] for g in groups.values())
    print(f"matched {len(renders)} files over {len(groups)} prompt x seed groups ({low} groups lowered for peak)")
    for k, g in groups.items():
        if g["target_lufs"] < TARGET_LUFS - 3:
            print(f"  note: {k} plays at {g['target_lufs']} LUFS (a render in this group has a big peak/click; "
                  f"check manifest peak_raw_dbfs, and listen for it)")
    if identical:
        print(f"!! {len(identical)} LoRA renders are bit-identical to base, the adapter was not applied:", *identical, sep="\n   ")
    print(f"manifest: {root / 'manifest.json'}")
    return man


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="append", default=[], help="LoRA .safetensors (repeatable)")
    ap.add_argument("--all-checkpoints", nargs="?", const=str(DEFAULT_RUN), metavar="DIR",
                    help=f"every */checkpoints/*-step=*.safetensors under DIR (default {DEFAULT_RUN.relative_to(ROOT)})")
    ap.add_argument("--base-only", action="store_true", help="render only the base side")
    ap.add_argument("--no-selection", action="store_true",
                    help="skip the checkpoint-picker seeds (selection_seeds); renders only what the A/B needs")
    ap.add_argument("--confirm", action="store_true",
                    help="ALSO render confirm_seeds (base + the given checkpoints) for a second, fresh A/B")
    ap.add_argument("--rematch", action="store_true", help="no rendering; redo loudness matching + manifest")
    ap.add_argument("--strength", type=float, default=None, help="LoRA strength (default: prompts file, 1.0)")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="output root")
    ap.add_argument("--prompts", default=str(PROMPTS))
    ap.add_argument("--force", action="store_true", help="render even if training is running")
    ap.add_argument("--overwrite", action="store_true", help="re-render files that already exist")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stand-in", metavar="DIR", help="TESTING ONLY: copy WAVs from DIR instead of rendering")
    args = ap.parse_args()

    cfg = json.loads(Path(args.prompts).read_text())
    settings = cfg["settings"]
    strength = args.strength if args.strength is not None else settings.get("lora_strength", 1.0)
    root = Path(args.root).resolve()  # absolute: SA3 runs with cwd=MLX and redirects relative --out paths
    stand_in = sorted(Path(args.stand_in).glob("p*_s*.wav")) if args.stand_in else None
    if args.stand_in and not stand_in:
        sys.exit(f"no stand-in WAVs in {args.stand_in}")

    if args.rematch:
        rematch(root, cfg, stand_in=bool(json.loads((root / "manifest.json").read_text()).get("stand_in"))
                if (root / "manifest.json").exists() else False)
        return

    ckpts = [Path(c).resolve() for c in args.checkpoint]
    if args.all_checkpoints:
        found = find_checkpoints(Path(args.all_checkpoints))
        if not found:
            sys.exit(f"no checkpoints under {args.all_checkpoints}")
        ckpts += found
    if not ckpts and not args.base_only:
        sys.exit("give --checkpoint, --all-checkpoints or --base-only")
    for c in ckpts:
        if not c.is_file() or c.suffix != ".safetensors":
            sys.exit(f"not a .safetensors file: {c}")

    items = plan_items(cfg, selection=not args.no_selection, confirm=args.confirm)
    sides = [("base", None)] + [(ckpt_tag(c, strength), c) for c in ckpts]
    todo = []
    for tag, c in sides:
        d = root / "raw" / tag
        for it in items:
            if tag == "base" and it["kind"] == "selection":
                continue  # the picker compares checkpoints with each other; base isn't needed there
            out = d / f"{it['pid']}_s{it['seed']}.wav"
            if args.overwrite or not out.exists():
                todo.append((tag, c, it, out))
    todo.sort(key=lambda x: x[2]["kind"] == "selection")  # A/B material first, picker seeds last (stable sort)
    kinds = {k: sum(i["kind"] == k for i in items) for k in ("test", "practice", "selection", "confirm")}
    print(f"settings: {settings} | LoRA strength {strength:g} | prompt x seed per side: {kinds}")
    for tag, c in sides:
        n = sum(t == tag for t, *_ in todo)
        print(f"  {tag:14} {n:3} to render  {c.relative_to(ROOT) if c and c.is_relative_to(ROOT) else (c or '(no LoRA)')}")
    print(f"total {len(todo)} renders; estimate ~{len(todo) * 5 / 60:.0f} min at ~5 s each + model load per render")
    if args.dry_run:
        return
    if todo and not stand_in:
        running = training_running()
        if running and not args.force:
            sys.exit("REFUSING: training is running (GPU busy):\n  " + "\n  ".join(running) +
                     "\nWait for it to finish, or pass --force.")
        if not MLX_PY.exists():
            sys.exit(f"missing MLX venv python: {MLX_PY}")

    t_start = time.time()
    for k, (tag, c, it, out) in enumerate(todo):
        out.parent.mkdir(parents=True, exist_ok=True)
        # stand-in: base and LoRA get different files for the same prompt x seed, so pairs aren't identical
        meta = render(it, out, settings, c, strength, stand_in, k + (0 if tag == "base" else 1))
        done = k + 1
        eta = (time.time() - t_start) / done * (len(todo) - done)
        print(f"[{done}/{len(todo)}] {tag}/{out.name}  {meta['wall_s']} s  (eta {eta / 60:.1f} min)", flush=True)
    rematch(root, cfg, stand_in=bool(stand_in))


if __name__ == "__main__":
    main()
