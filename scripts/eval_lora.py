#!/usr/bin/env python3
"""Run the fixed eval prompt set against a LoRA (or the base model) on local SA3 (MLX). $0.

Outputs: experiments/evals/<run>/<run>_<promptid>_s<seed>.wav  (+ .json sidecar)
Always generate the base reference once with --base, so ab_grid.py can compare.

Usage:
  python scripts/eval_lora.py --base --set bassoon                       # base model reference
  python scripts/eval_lora.py --lora path/to/x.safetensors --run bsn_r16 --set bassoon
  python scripts/eval_lora.py --lora x.safetensors --run bsn_r16_s05 --strength 0.5
  python scripts/eval_lora.py --base --set bassoon --limit 1 --seeds 11 --duration 5 --dit sm-music   # smoke test

Note: a LoRA trained on `medium-base` is applied to the shipped `medium` weights (MLX README:
"base must match --dit"). Use the same --dit the LoRA was trained for.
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

ROOT = Path(__file__).resolve().parent.parent
MLX = ROOT / "vendor/stable-audio-3/optimized/mlx"
DITS = {"medium": "same-l", "sm-music": "same-s", "sm-sfx": "same-s"}
SEEDS = [11, 22, 33]


def load_prompts(path: Path, section: str):
    out, cur = [], None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"\[(\w+)\]", line)
        if m:
            cur = m.group(1)
            continue
        if cur == section:
            pid, dur, prompt = [x.strip() for x in line.split("|", 2)]
            out.append((pid, float(dur), prompt))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lora", help="LoRA .safetensors")
    g.add_argument("--base", action="store_true", help="no LoRA (reference run)")
    ap.add_argument("--run", help="run name (default: lora file stem, or 'base')")
    ap.add_argument("--set", default="bassoon", help="section of eval/prompts.txt: bassoon | artist")
    ap.add_argument("--prompts", default=str(ROOT / "eval/prompts.txt"))
    ap.add_argument("--dit", default="medium", choices=list(DITS))
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--limit", type=int, default=0, help="only first N prompts (testing)")
    ap.add_argument("--duration", type=float, default=0, help="override every prompt's duration (testing)")
    ap.add_argument("--out", default=str(ROOT / "experiments/evals"))
    args = ap.parse_args()

    run = args.run or ("base" if args.base else Path(args.lora).stem)
    run = re.sub(r"[^A-Za-z0-9_.-]", "-", run)
    if args.base and args.dit != "medium":
        run = f"{run}-{args.dit}"
    prompts = load_prompts(Path(args.prompts), args.set)
    if args.limit:
        prompts = prompts[: args.limit]
    if not prompts:
        sys.exit(f"no prompts in section [{args.set}]")
    seeds = [int(s) for s in args.seeds.split(",")]
    odir = (Path(args.out) / args.set / run).resolve()  # absolute: sa3 runs with cwd=MLX
    odir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HOME=str(ROOT / "hf_home"))
    for pid, dur, prompt in prompts:
        dur = args.duration or dur
        for seed in seeds:
            out = odir / f"{run}_{pid}_s{seed}.wav"
            if out.exists():
                continue
            cmd = [str(MLX / ".venv/bin/python"), str(MLX / "scripts/sa3_mlx.py"), "--prompt", prompt,
                   "--dit", args.dit, "--decoder", DITS[args.dit], "--seconds", str(dur),
                   "--seed", str(seed), "--out", str(out)]
            if args.lora:
                cmd += ["--lora", str(Path(args.lora).resolve()), "--lora-strength", str(args.strength)]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(MLX))
            if p.returncode != 0 or not out.exists():
                print(f"!! failed {out.name}\n{(p.stdout + p.stderr)[-1200:]}", file=sys.stderr)
                continue
            meta = {"run": run, "prompt_id": pid, "prompt": prompt, "seed": seed, "duration": dur,
                    "dit": args.dit, "lora": args.lora, "lora_strength": args.strength if args.lora else None,
                    "steps": 8, "cfg": 1.0, "wall_s": round(time.time() - t0, 2),
                    "date": time.strftime("%Y-%m-%d %H:%M")}
            out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
            print(f"ok {out.relative_to(ROOT)}")
    print(f"done: {odir}")


if __name__ == "__main__":
    main()
