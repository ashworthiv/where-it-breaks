#!/usr/bin/env python3
"""Clips + captions -> fal-ready training zip (flat: clip.wav + clip.txt pairs).

Refuses to build if anything is off:
  - a clip with no same-basename .txt (or a .txt with no clip)
  - an empty caption, or one still saying TODO
  - a clip that isn't 44.1 kHz stereo, is shorter than --min-len / longer than --max-len, or is clipped
  - (with --provenance) a clip whose source file isn't listed in data/PROVENANCE.md
Warnings (not errors): captions with fewer than 8 comma-separated fields (see data/VOCAB.md).

Usage:
  python scripts/build_zip.py data/clips --out data/zips/bassoon_v1.zip
  python scripts/build_zip.py data/clips --captions data/captions --out data/zips/x.zip --provenance data/PROVENANCE.md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips")
    ap.add_argument("--captions", help="folder with .txt captions (default: same as clips)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-len", type=float, default=2.0)
    ap.add_argument("--max-len", type=float, default=60.0)
    ap.add_argument("--provenance", help="PROVENANCE.md; every clip's source file must be listed")
    args = ap.parse_args()

    cdir = Path(args.clips)
    tdir = Path(args.captions) if args.captions else cdir
    wavs = {p.stem: p for p in sorted(cdir.glob("*.wav"))}
    txts = {p.stem: p for p in sorted(tdir.glob("*.txt"))}
    errors, warnings = [], []

    for s in sorted(set(wavs) - set(txts)):
        errors.append(f"no caption for {s}.wav")
    for s in sorted(set(txts) - set(wavs)):
        errors.append(f"caption with no clip: {s}.txt")

    prov_text = Path(args.provenance).read_text() if args.provenance else None
    sources = {}
    man = cdir / "manifest.csv"
    if man.exists():
        for row in csv.DictReader(open(man)):
            sources[Path(row["clip"]).stem] = Path(row["source"]).name

    total_s = 0.0
    for s, w in wavs.items():
        info = sf.info(str(w))
        if info.samplerate != 44100:
            errors.append(f"{w.name}: {info.samplerate} Hz (need 44100)")
        if info.channels != 2:
            errors.append(f"{w.name}: {info.channels} channels (need stereo)")
        if not (args.min_len <= info.duration <= args.max_len):
            errors.append(f"{w.name}: {info.duration:.1f}s outside {args.min_len}-{args.max_len}s")
        y, _ = sf.read(str(w))
        if np.mean(np.abs(y) >= 0.9999) > 1e-4:
            errors.append(f"{w.name}: clipped")
        total_s += info.duration
        if s in txts:
            cap = txts[s].read_text().strip()
            if not cap or "TODO" in cap.upper():
                errors.append(f"{s}.txt: empty or TODO")
            elif len([f for f in cap.split(",") if f.strip()]) < 8:
                warnings.append(f"{s}.txt: fewer than 8 fields: '{cap}'")
        if prov_text is not None:
            src = sources.get(s)
            if not src:
                errors.append(f"{w.name}: no source in manifest.csv, can't check provenance")
            elif src not in prov_text:
                errors.append(f"{w.name}: source {src} not listed in {args.provenance}")

    for m in warnings:
        print("warn:", m)
    if errors:
        for m in errors:
            print("ERROR:", m, file=sys.stderr)
        sys.exit(f"refusing to build zip: {len(errors)} error(s)")
    if not wavs:
        sys.exit("no clips found")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for s in sorted(wavs):
            z.write(wavs[s], arcname=wavs[s].name)
            z.writestr(f"{s}.txt", txts[s].read_text().strip() + "\n")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    summary = {"zip": str(out), "clips": len(wavs), "total_minutes": round(total_s / 60, 2),
               "sha256_16": sha, "warnings": len(warnings)}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
