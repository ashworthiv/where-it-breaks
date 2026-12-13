# fixer: flag candidate artifacts in SA3 renders, then regenerate just those spots

**Status: retracted and parked.** The main detector turned out to be measuring the groove, not a defect. See `VERDICT.md`. Built on SA3 Medium inpainting, local on a MacBook (M1 Max, MLX runtime).

## The loop
1. **Detect** (`detect.py`; retracted, see `VERDICT.md`): scan a render and flag candidate artifact regions. Each region is snapped to SA3's latent grid (4096 samples ≈ 92.9 ms).
   - `hf_collapse`: the top end (10–16 kHz) drops far below its local level relative to the mids.
   - `hiss_burst`: the 6–16 kHz band gets noisier and louder than its surroundings.
   - `glitch`: a sudden broadband spectral jump.
   - `smear`: an attack much slower than the file's typical attack.
   - `clip`: reported separately. It's a gain problem, not a regeneration target.
   - Every detector is *local*: a frame is compared with the ~±2 s of music around it, so a dark song isn't flagged everywhere.
2. **Regenerate** (`regen.py`):
   - Re-render each region with SA3 Medium inpainting, using the file's own prompt, a new seed, and an inpaint range on exact frame boundaries. (The MLX runtime rounds to the nearest frame, the PyTorch path uses each frame's first sample; boundaries make them agree.)
   - Output is **32-bit float** through `sa3_float.py`, a wrapper that leaves Stability's code untouched, because the stock MLX writer clips (a known upstream issue, Stability-AI/stable-audio-3 #78).
3. **Splice**:
   - Only the regenerated region goes back into the *original* audio, level-matched on 1 s of context, with 20 ms equal-power crossfades.
   - Everything else stays bit-identical: it never takes the autoencoder round trip again.
4. **Score** (`score.py`): re-run the detectors before and after, check the seams for clicks, then **listen**. `SCORE.md` lists the A/B files.

```
.venv/bin/python fixer/detect.py audit/outputs/03_trailer_build/p2_s11_t2a_45s.wav --out fixer/runs/scan --png
.venv/bin/python fixer/regen.py fixer/runs/scan/03_trailer_build__p2_s11_t2a_45s.artifacts.json --top 3
.venv/bin/python fixer/score.py fixer/runs/regen/03_trailer_build__p2_s11_t2a_45s
```

## What it showed
- **MLX save-clipping (known upstream issue #78):** in 144 unique field-audit renders the raw decoder peak was above full scale in 94 (65%), max 1.777, and the stock writer hard-clips to 16-bit. In a blind ABX at matched gain I couldn't hear it (14/30, chance); it costs headroom, not audible quality.
- **First regen test** (trailer build, `p2_s11_t2a_45s`, top 3 regions): flagged regions were no longer flagged after regeneration, and audio outside the regions stayed bit-identical. One "hiss burst" came back; it was probably an intentional riser.
- **Retracted:** "hf_collapse in about half of SA3 files." Human-made records flag at the same rate, the flags lock to the beat, and in a blind ABX I never preferred the "fixed" version. Details in `VERDICT.md`.

## Honest limits
- **Heuristic detectors flag candidates, not verdicts.** An intentional riser, noise sweep or soft attack can be flagged. The ear decides.
- **The repair is a regeneration.** The fixed region is new audio from the model and can change the music (a different note or fill). Check every region by ear.
- **The edit grain is about 93 ms** (one latent frame). A fix can't be finer than that.
- **Clipping already baked into a 16-bit file can't be undone here.** Re-render to float.
- Tested on SA3 Medium (MLX) field-audit renders only.
