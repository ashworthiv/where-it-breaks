#!/usr/bin/env python3
"""Run Stability's MLX SA3 CLI unchanged, except that the output is written as 32-bit float WAV with no
clipping. The stock writer clips to ±1.0 and saves 16-bit PCM (sa3_mlx.py save_wav), and the decoder often
exceeds full scale, so the stock path bakes clipping into every hot render.

Run with the MLX venv's python:
  vendor/stable-audio-3/optimized/mlx/.venv/bin/python fixer/sa3_float.py <same args as ./sa3>
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

MLX_SCRIPTS = Path(__file__).resolve().parents[1] / "vendor/stable-audio-3/optimized/mlx/scripts"
sys.path.insert(0, str(MLX_SCRIPTS))
import sa3_mlx  # noqa: E402


def save_float(path, audio, sample_rate=sa3_mlx.SAMPLE_RATE):
    if not np.isfinite(audio).all():
        raise RuntimeError("non-finite samples in decoder output")
    sf.write(path, np.asarray(audio, dtype=np.float32).T, sample_rate, subtype="FLOAT")
    print(f"  float WAV written (no clipping), peak {float(np.abs(audio).max()):.3f}")


sa3_mlx.save_wav = save_float
if __name__ == "__main__":
    sys.argv = ["sa3_mlx.py"] + sys.argv[1:]
    sa3_mlx.main()
