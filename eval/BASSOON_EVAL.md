# Bassoon LoRA evaluation (bsn_mlx_r16_1k)

Written 2026-12-11, **before any LoRA render existed**. The pass criteria below are fixed now and don't change after listening. Whatever the result, it gets reported as-is in `experiments/LOG.md` and the application.

## What gets compared
- **Base**: shipped SA3 Medium (ARC), no LoRA.
- **LoRA**: same model + `bsn_mlx_r16_1k` checkpoint (dora-rows, rank 16, strength 1.0).
- Identical everything else: 20 s, 8 steps, CFG 1 (the shipped defaults), same seed, same prompt. Float WAV via `fixer/sa3_float.py` (no clipping).
- Prompts: `eval/bassoon_prompts.json`, 8 prompts.
  - **In-distribution** (i1–i4): caption-style, solo bassoon, concert hall. i2 is a verbatim training caption (memorization probe).
  - **Held-out** (h1–h4): things the data never had. h1 is a dry close-miked room (only the room changes), h2 is 120 BPM + comic, h3 is bassoon over soft strings, h4 is a lo-fi beat with a bassoon lead.
- Seeds and what they're for:

| Seeds | Kind | Used by |
|---|---|---|
| 11, 22, 33 | test | the pre-registered blind A/B (24 pairs) |
| 99 | practice | 2 warm-up pairs, never scored or revealed |
| 44, 55 | selection | checkpoint picker only (LoRA only). Choosing a checkpoint never touches the test seeds |
| 66, 77, 88 | confirm | a second, fresh A/B only if the picker picks a different checkpoint |

- Loudness: every clip of the same prompt × seed (base and all checkpoints) is set to one common level, −23 LUFS (BS.1770). If any of them would peak above −1 dBFS, the whole group goes down together, so pairs stay matched. Listening copies are 24-bit; the raw float renders are kept.

## Files
| File | Does |
|---|---|
| `eval/bassoon_prompts.json` | Fixed prompts, groups, seeds, settings |
| `scripts/lora_eval_render.py` | Renders base + LoRA, loudness-matches, writes `manifest.json`. Refuses while `lora_train_mlx.py` is running (`--force` overrides) |
| `scripts/lora_memorization.py` | Copy check vs all 34 training clips, with calibration |
| `scripts/lora_ab_app.py` | Blind page on 127.0.0.1:8782: preference A/B, `--compare-steps` picker, `--confirm` |
| `experiments/evals/bassoon_lora/` | Output: `raw/`, `matched/`, `manifest.json`, `memorization.{json,txt}`, `ab/` |

All commands run from the repo root with the project venv (`.venv/bin/python`). SA3 itself runs in the MLX venv as a subprocess.

## After training: the exact sequence
```bash
cd ~/Developer/where-it-breaks
CK=experiments/runs/bsn_mlx_r16_1k/out/bsn_mlx_r16_1k

# 0. Training is really done (this must print nothing) and the 4 checkpoints exist
pgrep -fl 'lora_train_mlx\.py'
ls $CK/*/checkpoints/

# 1. A/B material only: base + step 1000 on test + practice seeds (52 renders)
.venv/bin/python scripts/lora_eval_render.py --checkpoint $CK/*/checkpoints/*-step=1000-*.safetensors --no-selection

# 2. THE BLIND A/B, first, with fresh ears (24 trials + 2 practice, ~30-40 min). Headphones, one volume.
#    Don't render anything while this page is open: a rematch can re-level files mid-test.
.venv/bin/python scripts/lora_ab_app.py --lora step1000        # open http://127.0.0.1:8782 , Ctrl-C when done

# 3. Copy check (CPU only, ~2-6 min depending on how many renders exist)
.venv/bin/python scripts/lora_memorization.py

# 4. Checkpoint picker: render 250/500/750 + every checkpoint's selection seeds (142 renders), then listen
.venv/bin/python scripts/lora_eval_render.py --all-checkpoints
.venv/bin/python scripts/lora_memorization.py                   # re-run so it covers every checkpoint
.venv/bin/python scripts/lora_ab_app.py --compare-steps

# 5. ONLY if the picker rule below picks a checkpoint other than 1000 (say step0500):
.venv/bin/python scripts/lora_eval_render.py --checkpoint $CK/*/checkpoints/*-step=500-*.safetensors --confirm --no-selection
.venv/bin/python scripts/lora_memorization.py
.venv/bin/python scripts/lora_ab_app.py --lora step0500 --confirm
```
Results land in `experiments/evals/bassoon_lora/ab/*_result.txt` (totals + per-trial, unblinded) and `memorization.txt`. The end screen shows totals only, so later sessions aren't primed by knowing which exact clip was which.

`--dry-run` on the render script prints the plan and render count without touching the GPU.

### Render time (estimate)
About 5 s of sampling per 20 s render on this Mac, plus loading the model once per render (each render is its own process; not measured yet). The script prints the real time per render and an ETA after the first one.

| Step | Renders | At ~5 s each | If load adds ~10 s each (estimate) |
|---|---|---|---|
| 1. base + step 1000 for the A/B | 52 | ~4.5 min | ~13 min |
| 4. three more checkpoints + selection seeds | 142 | ~12 min | ~36 min |
| 5. confirm (only if needed) | 48 | ~4 min | ~12 min |

## Pre-registered pass criteria
**Primary checkpoint: step 1000** (the official default, chosen before training). Listener: me, blind. p = two-sided exact sign test on non-ties ("can't tell" is left out and reported).

| # | Claim | Pass if | Fail if |
|---|---|---|---|
| 1 (primary) | The LoRA bassoon sounds more real, **in-distribution** | LoRA preferred on "more like a real bassoon" in i1–i4, p < 0.05. With 12 trials that means 10 of 12 (or 8 of 9, 7 of 7, 6 of 6 after ties) | anything less. "Not significant" is reported as that, not as "better" |
| 2 | It didn't stop following prompts, **held-out** | On "fits the prompt better" in h1–h4, base is **not** preferred with p < 0.05 **and** base wins by no more than 2 | base significantly preferred, or base wins by 3+ (reported as "worse at following prompts") |
| 3 | It doesn't copy the recordings | `lora_memorization.py`: **zero** renders of the checkpoint at FLAG (joint ≥ 0.83). Every LISTEN render (0.75–0.83) is checked by ear against the named clip and the result is written down. **And** my "sounds copied" answer picks the LoRA in ≤ 2 of 24 trials | any FLAG, or a LISTEN render I confirm is a copy, or > 2 LoRA copy picks |

Overall pass = 1 and 2 and 3. Each criterion gets reported separately even if another fails.

**Checkpoint picker rule (fixed now):** a checkpoint other than 1000 becomes a candidate only if it is picked best in at least 8 of 16 selection trials **and** more often than step 1000. It then has to pass criteria 1–3 again on the **confirm** seeds (fresh clips). With two confirmatory tests, each needs p < 0.025 (Bonferroni): with 12 trials, 11 of 12 (or 9 of 10, 9 of 9, 8 of 8, 7 of 7 after ties). The step-1000 result is reported either way.

**Reported but not pass/fail:** in-distribution prompt fit, held-out realism, the per-prompt notes (does h1 come out dry? does h2 keep a 120 BPM pulse? are the strings in h3 still there?), loudness drops from the manifest, every ear note.

## How the copy check works (plain terms)
- Each clip becomes two pictures over time: **chroma** (which notes sound) and a **log-mel spectrum** (tone and loudness shape), every 46 ms.
- A 4 s window slides through each render and is compared with every 4 s stretch of every training clip. Each band's average over the window is removed first, so sharing the same hall or bassoon tone scores nothing. Only the same notes moving the same way score high.
- **joint** = the lower of the two scores at the best alignment. A copy has to match on notes and on shape at the same moment.
- **Calibration on the real training clips (2026-12-11, base renders as the only renders):**

| What | joint score |
|---|---|
| Degraded literal copies of 9 training clips (noise 20/30 dB, 3 kHz low-pass, 3% slower) | median 0.94, min 0.80 (the 3%-slower one); right clip found 36/36; 35/36 at or above FLAG |
| A training clip vs the other 33 (same session; the top ones are a phrase the piece repeats) | median 0.71, p90 0.86, max 0.87 |
| Base renders vs the training clips | max 0.57 |

- Tiers: **FLAG ≥ 0.83** (as close as a noisy literal copy or my own repeat of a phrase) and **LISTEN ≥ 0.75** (well above anything the base model does).
- Note: my own repeated phrases (0.87) are above FLAG. That's on purpose: a LoRA that reproduces a 4 s phrase from the recordings that closely is copying, even if the piece itself repeats it.
- First calibration try (raw log-mel, no floor) failed: noisy copies scored as low as 0.69, below unrelated phrases from the session (0.86). Flooring the spectrum 50 dB below the peak and capping it at 8 kHz fixed it. Both versions were tested before any LoRA output existed.
- Known blind spots: a copy that's more than ~3% slower or faster, or transposed, can score below FLAG; phrases shorter than ~4 s aren't caught. That's why the ear question exists too.

## Honest limits (say these out loud)
- **One listener, and I made the recording.** I know the hall sound, so I may recognise the LoRA side by its room. Blinding hides labels, not sounds. "More real" may partly mean "more like my hall". h1 (dry room) is the check on that.
- **12 trials per group, from 4 prompts × 3 seeds.** Seeds of the same prompt aren't independent, so the p-values are optimistic. Only big effects can pass, and a "no difference" result doesn't prove there's no difference.
- **Practice pairs** use base and LoRA at seed 99. They are never scored or revealed.
- **The sign test ignores how much better.** A clear "can't tell" is a real result, not a missing answer.
- The memorization numbers come from a heuristic detector, calibrated on this data. They're evidence, not proof.
