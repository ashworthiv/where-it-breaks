#!/usr/bin/env python3
"""Submit a LoRA training run to fal (fal-ai/stable-audio-3-trainer). DRY-RUN BY DEFAULT.

Without --submit this only prints the config and the estimated cost, and writes the config to
experiments/runs/<name>/config.json. Nothing is uploaded, nothing is billed.

To actually spend money you need ALL of:
  --submit  AND  --approve-usd <amount ≥ estimate>  AND  FAL_KEY in the environment.

!! Field names and pricing come from a third-party catalogue + search snippets (fal's own page returned
   404 to our research). Open https://fal.ai/models/fal-ai/stable-audio-3-trainer/api logged in and
   confirm them before the first --submit. See the SA3 training docs.

Usage:
  python scripts/train_fal.py --zip data/zips/bassoon_v1.zip --name bsn_r16_lr1e-4_1k
  python scripts/train_fal.py --zip ... --name ... --rank 8 --steps 2000
  python scripts/train_fal.py --zip ... --name ... --submit --approve-usd 3.00     # PAID
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENDPOINT = "fal-ai/stable-audio-3-trainer"
USD_PER_1000_STEPS = 3.00  # UNVERIFIED: from search snippet of fal playground page


def estimate(steps: int, batch_size: int) -> float:
    # Batch size > 1 reportedly costs more; exact multiplier UNVERIFIED -> assume linear (conservative).
    return round(steps / 1000 * USD_PER_1000_STEPS * max(1, batch_size), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--name", required=True, help="run name, e.g. bsn_r16_lr1e-4_1k")
    ap.add_argument("--model", default="medium-base", choices=["medium-base", "small-music-base", "small-sfx-base"])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--adapter-type", default="lora", help="lora | dora-rows | lora-xs ... (fal default reportedly dora-rows)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", nargs="*", default=None, help="e.g. seconds_total (docs: prevents conditioner hijacking on small datasets)")
    ap.add_argument("--submit", action="store_true", help="ACTUALLY submit (paid)")
    ap.add_argument("--approve-usd", type=float, default=None, help="must be >= estimate to submit")
    args = ap.parse_args()

    z = Path(args.zip)
    if not z.exists():
        sys.exit(f"zip not found: {z}")
    zjson = z.with_suffix(".json")
    dataset = json.loads(zjson.read_text()) if zjson.exists() else {}

    fal_args = {
        "audio_data_url": "<uploaded on submit>",
        "model": args.model,
        "number_of_steps": args.steps,
        "learning_rate": args.lr,
        "rank": args.rank,
        "adapter_type": args.adapter_type,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    if args.exclude:
        fal_args["exclude"] = args.exclude
    cost = estimate(args.steps, args.batch_size)
    run_dir = ROOT / "experiments/runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"endpoint": ENDPOINT, "zip": str(z), "dataset": dataset, "arguments": fal_args,
           "estimated_usd": cost, "created": time.strftime("%Y-%m-%d %H:%M"), "submitted": False}

    print("── fal training config ──────────────────────────")
    print(json.dumps(cfg, indent=2))
    print(f"── estimated cost: ${cost:.2f}  ({args.steps} steps × ${USD_PER_1000_STEPS}/1k × batch {args.batch_size})")

    if not args.submit:
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        print(f"DRY RUN: nothing uploaded or billed. Config saved to {run_dir/'config.json'}")
        print("To run for real: add --submit --approve-usd", f"{cost:.2f}")
        return

    if args.approve_usd is None or args.approve_usd < cost:
        sys.exit(f"refusing: --approve-usd must be >= ${cost:.2f}")
    if not os.environ.get("FAL_KEY"):
        sys.exit("refusing: FAL_KEY not set (export FAL_KEY=...)")
    try:
        import fal_client  # uv pip install fal-client
    except ImportError:
        sys.exit("pip package fal-client missing: uv pip install fal-client")

    url = fal_client.upload_file(str(z))
    fal_args["audio_data_url"] = url
    handle = fal_client.submit(ENDPOINT, arguments=fal_args)
    cfg.update(submitted=True, request_id=handle.request_id, arguments=fal_args)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"submitted: request_id={handle.request_id}. Waiting for result…")
    result = handle.get()
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))
    print(f"Now add a row to experiments/LOG.md for run '{args.name}' (config, cost, result URL).")


if __name__ == "__main__":
    main()
