#!/usr/bin/env python3
"""Decoder-side test: round-trip audio through SAME-L (or SAME-S) encode -> decode on the CPU (MLX cpu device,
no GPU, no DiT). If the decoder alone produces hf_collapse on bright, non-AI audio, the decoder is a cause.
If it reproduces the top end faithfully, the collapse must already be in the latents the DiT generates.

Run with the MLX venv's python (it has mlx); analysis of the outputs uses the project .venv:
  vendor/stable-audio-3/optimized/mlx/.venv/bin/python fixer/evidence/scripts/same_roundtrip.py \
      --decoder same-l --seconds 12 --out fixer/evidence/data/roundtrip  IN.wav[@start_s] ...
Also accepts the pseudo-inputs  noise:white  noise:pink  (generated, -14 dBFS rms).
Writes <out>/<name>_in.wav, <name>_rt.wav (float) and <name>_latents.npy.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
MLX_DIR = ROOT / "vendor/stable-audio-3/optimized/mlx"
sys.path.insert(0, str(MLX_DIR)); sys.path.insert(0, str(MLX_DIR / "scripts"))

import mlx.core as mx  # noqa: E402

SR, SPL = 44100, 4096


def gen_noise(kind: str, n: int, rng) -> np.ndarray:
    w = rng.standard_normal((2, n))
    if kind == "pink":
        X = np.fft.rfft(w, axis=1); f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
        w = np.fft.irfft(X / np.sqrt(f), n=n, axis=1)
    return w / np.sqrt(np.mean(w ** 2)) * 10 ** (-14 / 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--decoder", default="same-l", choices=["same-l", "same-s"])
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--out", default=str(ROOT / "fixer/evidence/data/roundtrip"))
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--cwd", default=str(Path.cwd()))
    a = ap.parse_args()
    mx.set_default_device(mx.cpu if a.device == "cpu" else mx.gpu)
    a.out = str(Path(a.cwd) / a.out) if not Path(a.out).is_absolute() else a.out  # resolve before chdir
    import os
    os.chdir(MLX_DIR)
    import sa3_mlx
    from models.defs.audio_encoding import patch_audio
    from models.defs.sa3_pipeline import patched_decode
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    enc, pad_mod = sa3_mlx.load_encoder(a.decoder, mx.float32)
    dec, chunk_fn, (chunk, ovl) = sa3_mlx.load_decoder(a.decoder, mx.float32)
    print(f"loaded {a.decoder} in {time.time()-t0:.1f}s on {a.device}", flush=True)
    rng = np.random.default_rng(0)
    T_lat = math.ceil(a.seconds * SR / SPL)
    if (T_lat * 16) % pad_mod:
        T_lat = math.ceil(T_lat * 16 / pad_mod) * pad_mod // 16
    n = T_lat * SPL
    for spec in a.inputs:
        if spec.startswith("noise:"):
            kind = spec.split(":")[1]; x = gen_noise(kind, n, rng); name = f"noise_{kind}"
        else:
            path, _, st = spec.rpartition("@") if "@" in spec else (spec, "", "0")
            path = str(Path(path).resolve()) if Path(path).is_absolute() else str((Path(a.cwd) / path).resolve())
            y, sr = sf.read(path, always_2d=True, dtype="float32")
            assert sr == SR, (path, sr)
            s0 = int(float(st or 0) * SR)
            x = y[s0:s0 + n].T
            if x.shape[0] == 1:
                x = np.repeat(x, 2, 0)
            x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
            name = Path(path).parent.name[:12] + "__" + Path(path).stem[:40].replace(" ", "_") + f"@{float(st or 0):g}"
        t0 = time.time()
        patches = patch_audio(x[None].astype(np.float32), patch_size=256)
        z = enc(mx.array(patches)); mx.eval(z)
        T = z.shape[-1]
        if T > chunk + 2 * ovl:
            p = chunk_fn(dec, z, chunk, ovl)
        elif T % 2 == 0 or a.decoder == "same-l":
            p = dec(z)
        else:
            p = chunk_fn(dec, z, 2, 2)
        audio = np.array(patched_decode(p, patch_size=256, channels=2).astype(mx.float32))[0]
        sf.write(out / f"{name}_in.wav", x.T, SR, subtype="FLOAT")
        sf.write(out / f"{name}_rt.wav", audio[:, :n].T, SR, subtype="FLOAT")
        np.save(out / f"{name}_latents.npy", np.array(z)[0])
        print(f"{name}: latents {tuple(z.shape)}  {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
