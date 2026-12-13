# Experiment log

One row per training run. Fixed eval set: `eval/prompts.txt`, seeds 11/22/33. Sweep **one axis at a time** against the baseline (rank 16, LR 1e-4, 100% data, 1,000 steps).

| Run | Date | Data (clips / min, zip sha) | Base model | Adapter | Rank / α | LR | Steps (ckpt) | Where | Cost | What improved | What overfit / broke | My ear notes (blind A/B) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | — | — | medium | — | — | — | — | local MLX | $0 | reference | — | — | — |
| bsn_r16_lr1e-4_1k | — | — | medium-base | lora | 16/16 | 1e-4 | 1000 | fal | $3.00 (est.) | **not run**: replaced by the local run below ($0, recordings stay on the Mac) | | | |
| **bsn_mlx_r16_1k** | 2026-12-11 | 34 clips / 8.6 min, `bassoon_v1.zip` sha 2b63c62268dc3090 | medium-base (`dit_medium-base_f16.npz`); LoRA applied to shipped Medium (ARC) at inference | dora-rows (official default) | 16/16 | 1e-4 | 1000 (ckpt + demos every 250) | local MLX, M1 Max | $0 | blind A/B vs base: real bassoon 20–1, fits prompt 18–1 (incl. held-out prompts) | no memorization (copy max 0.69 vs base 0.71) | see run notes | **PASS** |

## Sweep plan
| Axis | Values | Hold fixed |
|---|---|---|
| Rank | 8 · 16 · 64 | LR 1e-4, 100% data, 1,000 steps |
| LR | 5e-5 · 1e-4 · 2e-4 | rank 16, 100% data, 1,000 steps |
| Dataset | 25% · 50% · 100% | rank 16, LR 1e-4, 1,000 steps |
| Checkpoints | 500 · 1,000 · 2,000 | rank 16, LR 1e-4, 100% data (one 2,000-step run, save every 500) |

Estimated fal cost for the full sweep: baseline 1,000 + rank ×2 (2,000) + LR ×2 (2,000) + data ×2 (2,000) + one 2,000-step run = **9,000 steps ≈ $27** (at the unverified $3/1k). A $0 alternative is local MLX training (`vendor/stable-audio-3/optimized/mlx`, see `experiments/INFERENCE_ENV.md`).

## Run notes: bsn_mlx_r16_1k (2026-12-11)
**Data**
- Source: `data/raw/bassoon/bassoon4Lora.wav`, 10.6 min. Solo bassoon in a concert hall, stereo, reverberant. Public-domain repertoire, recorded by me for myself. Provenance row 1 in `data/PROVENANCE.md` (sha256 logged).
- Sliced by `scripts/slice.py` (8–20 s, cut at phrase gaps, −20 LUFS, −1 dBTP) into 39 clips. I excluded 5 (bad takes), leaving 34.
- Captions: drafted from measurements by `scripts/draft_captions.py`, then reviewed by me clip by clip in `scripts/caption_review_app.py`.
  - The room term `stereo pair, concert hall` was added to `data/VOCAB.md` first, so the hall reverb is named rather than hidden.
  - Spread: tempo all `rubato` (no click); mood mostly `mysterious` (27/34); key `modal` in 19/34 (no clear key); register `full range` in 16/34.
- Pre-encoded to SAME-L latents with `pre_encode_mlx.py --codec same-l`: 34/34, 35 s.

**Decisions (and why)**
- **Bassoon, not guitar or voice.** It's a rare instrument, so the base model is likely weaker and the before/after is bigger. Voice is out because SA3's docs say it isn't designed for voice. VST piano renders are out because the samples belong to the library vendor, which is a provenance problem.
- **Kept the hall reverb, no de-reverb.** De-reverb artifacts would be learned too. The reverb is captioned, so the LoRA is honestly "bassoon in a hall".
- **Local MLX instead of fal.** $0, and the recordings never leave the Mac. The fal price and field names were unverified.
- **Official defaults** (dora-rows, rank 16, alpha 16, LR 1e-4, 1,000 steps), so the first run is the documented baseline and not a guess. The sweep changes one axis at a time from here.
- **Seconds conditioner NOT adapted** (`--no-conditioner-lora`). Stability's LoRA doc says excluding `seconds_total` "prevents conditioner hijacking on small datasets". A first launch had adapted it; I stopped it at about step 0 and relaunched.
- **Captions used verbatim** (`--prompt-config configs/mlx_prompt_verbatim.json`). Without it the MLX trainer ignores the .txt captions.
- **Checkpoints + demos every 250 steps.** With 34 clips, 1,000 steps is about 29 passes over the data, so overfitting is possible. Listening to 250/500/750/1,000 shows where it starts copying the recording.
- Demo prompts: `experiments/runs/bsn_mlx_r16_1k/demos.json` (cfg 7, 50 steps, on the base model as the trainer does).

**Before (base model)**
- `experiments/runs/bassoon_base/`: 3 prompts × seeds 11/22, Medium, 20 s, float WAV, loudness-matched to −23 LUFS, plus a reference clip of my recording.

**Run log**
- Command and full config: `experiments/runs/bsn_mlx_r16_1k/config.md`. Output: `train.log`, `out/`, `demos/`.
- Speed: the first attempt used the default crop (4096 latents) and ran about 23 s/step. It was stopped at step 37 and relaunched with `--latent-crop-length 256`.
  - After the relaunch: about 1.4 s/step. **1,000 steps in 1,954 s (32.6 min)**, peak memory 13.26 GB.
  - Train loss is noisy per step (0.36 at step 1000).
  - Checkpoints at 250/500/750/1000 in `out/bsn_mlx_r16_1k/f6f26e9e/checkpoints/`; demos in `demos/`.
**Result (2026-12-11), PASS on all pre-registered criteria** (`eval/BASSOON_EVAL.md`)
- Blind A/B, base vs step 1000, me as listener, 24 test trials + 2 practice, sides shuffled, loudness-matched. Two-sided exact sign test, ties excluded.

| Set | More like a real bassoon (LoRA–base–tie) | Fits the prompt (LoRA–base–tie) | Sounds copied |
|---|---|---|---|
| In-distribution (12) | 11–0–1, p = 0.001 | 9–0–3, p = 0.004 | 0 / 12 |
| Held-out prompts (12) | 9–1–2, p = 0.021 | 9–1–2, p = 0.021 | 0 / 12 |
| All (24) | **20–1–3, p = 2.1e-05** | **18–1–5, p = 7.6e-05** | 0 / 24 |

- Copy check (`scripts/lora_memorization.py`, 4 s windows, min(chroma, mel) NCC vs all 34 training clips):
  - calibration catches 35/36 degraded literal copies (median 0.94); training clips vs each other max 0.87;
  - **LoRA step 1000 max 0.688 vs base max 0.712**, 0 renders at LISTEN (≥ 0.75) or FLAG (≥ 0.83). No memorization detected.
  - Limit: it misses transposed copies, or ones more than ~3% faster or slower.
- Caveats: one listener, who is also the performer and may recognise the hall; 12 trials per set detect only large effects.
- **My post-test note:** "every single playback sounded like a concert hall", base and LoRA, including h1 ("close-miked, dry room"). So:
  - (a) The "real bassoon" result stands: both sides were hall, so the room didn't give the LoRA away.
  - (b) Held-out "fits the prompt" wins mean "not worse than base / more bassoon-like". They do NOT show the LoRA obeys new room terms. Neither model produced a dry room by ear.
  - (c) The room is entangled with the instrument: all 34 clips share one hall and one caption term, so there's no contrast to learn from. **Next data fix:** add clips from a different room (even 5 minutes dry) with its own caption.
  - (d) Trial notes mention overlapping or simultaneous notes (i2 s33, i3 s22, h2 s22, h3 s33) and one clip turning into piano (h1 s22). This may be hall tails, or polyphony on a monophonic instrument; check by ear.
  - Quick proxies (L/R correlation) were inconclusive for measuring reverb, so this rests on my ear.
- Not done yet: checkpoint picker (250/500/750 vs 1000, separate seeds 44/55).
- Unblinded per-trial file: `experiments/evals/bassoon_lora/ab/pref_step1000_result.txt`. Renders: `experiments/evals/bassoon_lora/`.


**Room-control probe (2026-12-11, exploratory, not blind).** Prompt h1 ("…close-miked, dry room"), seeds 11/22, step-1000 LoRA. Files: `experiments/evals/bassoon_lora/room_control/`.
- Variants: base; LoRA full; strength 0.6; LoRA only on sampling steps 4–8; LoRA only on steps 1–3.
- By ear, only **s11 base** came out dry ("good without room"). Every LoRA variant kept the hall, even steps 1–3 only, which stays close to base (waveform corr about 0.75).
- So base SA3 *can* honour "dry room" (1 of 2 seeds). The LoRA overrides it at every strength and step range tried.
- Fix needs **data, not knobs**: add clips from a second, dry room with their own room caption, so the model has a contrast to learn.
