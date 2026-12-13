# Local inference environment (task 2)

**Machine:** MacBook Pro 16" M1 Max, 64 GB unified memory, macOS (Darwin 25.2). Measured 2026-12-09.
**Result:** ✅ **SA3 Small and SA3 Medium both run locally, $0, via Stability's official MLX runtime.** No Hugging Face login needed.

## What I set up
| Thing | Where | Notes |
|---|---|---|
| SA3 repo (shallow clone, `main`) | `vendor/stable-audio-3` | git-ignored |
| SA3 PyTorch venv | `vendor/stable-audio-3/.venv` | torch 2.7.1 (MPS available), transformers 5.8, 0.5 GB |
| stable-audio-tools (reference) | `vendor/stable-audio-tools` | git-ignored, not installed |
| MLX runtime venv | `vendor/stable-audio-3/optimized/mlx/.venv` | Python 3.10 (system), `mlx`, `numpy`, `sentencepiece`, `huggingface_hub`, `soundfile`, `pillow` |
| Weights | `hf_home/` (HF_HOME, inside the project) | from `stabilityai/stable-audio-3-optimized` (**not gated**): T5Gemma 541 MB, Small DiT 877 MB, SAME-S ~420 MB, Medium DiT 2.77 GB, SAME-L ~3.4 GB. ~6.1 GB total |
| Analysis venv | `.venv` | numpy, scipy, soundfile, librosa, pyloudnorm |
| uv cache | `.cache/uv` | inside the project |

Reproduce:
```bash
export HF_HOME=$PWD/hf_home UV_CACHE_DIR=$PWD/.cache/uv
cd vendor/stable-audio-3/optimized/mlx && ./install.sh -y --python 3.10 --download sm-music
./sa3 --prompt "lofi house loop, 120 BPM" --dit medium --decoder same-l --seconds 30 --seed 1 --out test.wav
```

## Why MLX and not PyTorch-on-MPS (decision, logged)
- The PyTorch path's **post-trained weights are click-through gated** on HF (`stable-audio-3-small-music`, `stable-audio-3-medium`: `gated: auto`). There's no login on this machine, so the PyTorch route is blocked for those weights.
- The PyTorch path for **Medium requires CUDA + flash-attn** (SAME-L), according to the official docs. Without flash-attn it outputs "a static glitch sound" (README troubleshooting). So Medium can't run on a Mac through PyTorch at all.
- The repo ships an **official Apple-Silicon runtime (MLX, Metal GPU)** with the same three modes (text-to-audio, audio-to-audio, inpainting) plus LoRA loading and LoRA *training*. It's the supported Mac route.
- So "Small, then Medium, on the M1's GPU" was done first through MLX (Metal).
- **Update, same night:** I accepted the `stable-audio-3-small-music` license on Hugging Face and ran the **PyTorch path on MPS** too.

### PyTorch on MPS (Small): ✅ works
```bash
cd vendor/stable-audio-3 && UV_CACHE_DIR=../../.cache/uv uv sync --python /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
HF_HOME=$PWD/../../hf_home HF_TOKEN_PATH=~/.cache/huggingface/token \
  .venv/bin/stable-audio --model small-music --device mps -p "upbeat funk groove, slap bass, 110 BPM, E minor" --duration 30 --seed 1 -o out.wav
```
| Run | Total process time | Sampling (8 steps) | Peak memory | Notes |
|---|---|---|---|---|
| 1st (incl. 3.5 GB download) | 167.5 s | ~3 s | 4.7 GB | prints "No module named 'flash_attn'" (expected on Mac; Small doesn't need it) |
| warm, ×2 | **16.6–16.7 s** | ~2–3 s | 4.1 GB | most of the time is Python/torch import + model load; the audit job was running on the GPU at the same time |

- Output check (`scripts/analyze.py`): 30.0 s, tempo estimate 112.3 BPM (prompted 110, within tolerance), key E minor (match), -15.1 LUFS.
- **MLX vs torch-MPS for Small, 30 s:** MLX 4.0 s end to end, peak 1.94 GB; torch-MPS 16.7 s end to end, peak 4.1 GB. **Use MLX for batch work.** The torch path matters for code parity with the CUDA trainer and the official Python API.
- **Medium on torch-MPS: not tried.** The docs say it needs CUDA + flash-attn and outputs static without it, it would cost another ~6 GB of disk (13 GB free), and MLX already runs Medium. Logged as a deliberate skip.

## Measured speed and memory (Medium = `--dit medium --decoder same-l`, 8 steps, CFG 1)
"gen" = the runtime's reported wall time (load + encode + sample + decode). Peak RAM is as reported by the runtime.

| Model | Audio length | Gen wall time | × realtime | Peak RAM | Notes |
|---|---|---|---|---|---|
| Small | 30 s | **4.0 s** | 7.5× | 1.94 GB | first run |
| Medium | 3 s | 3.3–3.6 s | ~0.9× | ~3.8 GB | load-dominated |
| Medium | 6 s | 4.1 s | 1.5× | 3.84 GB | |
| Medium | 15 s | 4.4 s | 3.4× | 3.96 GB | |
| Medium | 30 s | **5.2–6.7 s** | ~5× | 3.89 GB | first-ever run: 13.4 s (cold disk cache) |
| Medium | 60 s | 10.6 s | 5.7× | 4.13 GB | |
| Medium | 120 s | 17–26 s | 4.6–7× | 5.04 GB | |
| Medium | 180 s | see `audit/METRICS.md` | | | |
| Medium inpaint | 30 s file, 2.1 s window | ~7 s | | | includes SAME-L encoder |

Generation time **per 30 s of audio (Medium)**: about **5–7 s**. For comparison the README's M1 8 GB figure is ~5 s per 10 s clip (≈15 s per 30 s), so the M1 Max is roughly 2–3× faster.

## MPS / Metal errors and fixes
- **None hit.** No crashes or out-of-memory errors (count of runs and failures: see `audit/run_log.txt`).
- **Observation, not an error:** the decoder's float output regularly peaks **above full scale** (raw peak up to ~1.5). Both official runtimes **hard-clip to [-1, 1]** before writing 16-bit PCM:
  - MLX: `np.clip`, `optimized/mlx/scripts/sa3_mlx.py:236`
  - PyTorch: `.clamp(-1, 1)`, `stable_audio_3/model.py:351`

  See `audit/FINDINGS_DRAFT.md` for how often this happens.

## Disk
About 15 GB was free at the start. Weights + venvs + outputs use about 8 GB. **Training Medium locally** (underfit) needs ~17 GB per Medium pack, so free up space before trying local Medium training.
