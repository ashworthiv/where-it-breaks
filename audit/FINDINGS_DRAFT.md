# Stable Audio 3 Medium field audit: findings DRAFT (metrics only)

**Status:** overnight draft, 2026-12-09. **Nothing here has been listened to.**
- Every claim is an objective measurement from `scripts/analyze.py` (thresholds in that file) or a direct check of the audio data.
- Everything about how it *sounds* is marked **NEEDS GABRIEL'S EARS**.
- A metric "failure" is a lead to check by ear, not a conclusion.
- Full per-file tables: `audit/METRICS.md`. Raw: `audit/metrics.csv`, `audit/outputs/<brief>/*.analysis.json`.

## Setup
- **Model:** SA3 **Medium**, open weights, post-trained (ARC). Run locally on the M1 Max via the official MLX runtime, 8 steps, CFG 1 (the defaults). Weights from `stabilityai/stable-audio-3-optimized`.
- **Seeds:** 11, 22, 33 for every prompt; 2–3 prompts per brief.
- **Volume:** 150 generations: 84 text-to-audio, plus 66 runs testing SA3's own features (inpainting, continuation, audio-to-audio, variable length).
- **Not tested:**
  - SA3 Large (API only) and Small.
  - CFG > 1 and negative prompts.
  - Prompts in other styles.

  So the claims are about **Medium at default settings only**.
- **Metric limits:**
  - BPM/key estimators make octave and relative-key errors. Key estimates with a margin < 0.05 are ambiguous.
  - The tail/loop/hit verdicts are heuristics.
  - The "same song" test compares pitch content frame by frame. It can't judge melody or feel.

## The short version
| # | Lead (metric) | Strength of evidence | Brief(s) |
|---|---|---|---|
| 1 | **Changing only the length gives you a different piece.** A :30/:15/:06 made with the same prompt *and seed* as the approved :60 is no more similar to the :60's opening than a different seed is | strong (18 pairs vs 36 baseline pairs) | 05 |
| 2 | **No hit on the logo frame.** 0/12 files have a clear transient within ±250 ms of 0:28.0. That includes 6 where the 27.9–30 s window was inpainted with "one huge final hit" | strong (metric); NEEDS EARS | 01 |
| 3 | **The decoder output goes over full scale and the runtime hard-clips it.** In 59/84 text-to-audio files the raw decoder peak was > 1.0 (max 1.78 across all runs). Both official runtimes clip to ±1 before writing 16-bit | strong (measured + seen in code) | all |
| 4 | **"Seamless loop" isn't seamless.** 0/6 two-minute loops pass the seam check. A 4 s inpaint across the seam fixed 1/6; in the rest it largely redrew the same fade-and-restart | strong (metric); NEEDS EARS | 06 |
| 5 | **A supplied stem either survives or the remix happens, not both.** Audio-to-audio at noise 0.5 keeps the stem (frame-wise chroma corr 0.97–0.98); at 0.8 the stem is gone (0.07–0.23) and the key drifts in 4/6. The documented modes mask time, not tracks, so there's no "keep this stem, write around it" | strong (metric) for the trade-off; NEEDS EARS for what 0.5 adds | 10 |
| 6 | **Inpainting doesn't leave the rest of the file untouched.** Outside the window, the output differs from the input by a residual 13–34 dB below the signal (the whole file is re-decoded) | strong (measured) | 01, 03, 05, 06, 08 |
| 7 | **Short forms come out shorter than asked.** 3 s sonic logos stop sounding at 1.5–2.25 s (median 1.7 s); 3:00 tracks end with 1.75–3.5 s of silence | strong (metric); NEEDS EARS on whether it's a problem | 02, 09 |
| 8 | **Broadcast/retail loudness needs a limiter on every file.** All 6 retail tracks sit at -12.0 to -13.7 LUFS with true peak +0.35 to +0.96 dBTP. Turned down to the -14 LUFS spec, 5/6 would still break the -1 dBTP ceiling | strong (metric) | 09 (and all) |

**What worked (say this too, it builds trust):**
- **Tempo:** within 3% of the prompted BPM in 57/75 text-to-audio files, 68/75 if half/double-time counts.
- **Key:** matched exactly in 61/78, and a related key in 11 more.
- **The hardest brief on paper, 07 (F# minor, 128 BPM, "non-negotiable"):** tempo 9/9 and key 7/9.
- **Length:** exact in 84/84 files.
- **Speed:** a median of 6.6 s per 30 s of audio on a laptop.

---

## Per brief

### 01: :30 car spot, logo hit at 0:28.0 (A major, 120 BPM)
- Tempo 6/6 (120.2 est.). Key 5/6 A major, 1/6 E major (fifth-related).
- **Hit at 28.0 s:**
  - The strongest onset within ±250 ms of 28.0 is weaker than the file's median onset in **12/12** files, text-to-audio and inpainted alike (0.29–0.93× median).
  - Inpainting the 27.9–30.0 s window with "one huge final orchestral rock hit on the downbeat, then ring out" changed the window (difference -2 to -8 dB relative to the source there) but produced **no clear transient at 28.0 in 0/6**.
- Endings: text-to-audio files mostly decay to silence by 29.4–29.7 s (good sign for "ring-out"). NEEDS GABRIEL'S EARS on whether it's an ending or just stops.
- **NEEDS GABRIEL'S EARS:** does any version have something you'd call a logo hit? Where?

### 02: Sonic logo, 3 s (Bb major)
- Key: Bb major in 8/9 (1 F major).
- **Length:** sound stops at **1.5–2.25 s** in 9/9 (median 1.7 s). The last 0.75–1.5 s is silence.
  - The SA3 paper notes short clips score worse because short training data is mostly loops (SA3 paper and docs).
- Starts: 7/9 start within 1 ms (clean start); 2 have 12–18 ms of lead silence.
- **NEEDS GABRIEL'S EARS:** 4–5 notes? Resolves to the tonic? Hummable? Phone-speaker test.

### 03: Trailer riser → hit at 0:38 → button at 0:44 (100 BPM)
- Tempo: 2/6 at ~99 BPM; 4/6 read as 132.5. That isn't a half/double reading, so it's a 4:3 disagreement. Tracker reliability on trailer pulses is low, NEEDS GABRIEL'S EARS.
- **Hit at 38.0:**
  - Plain text-to-audio already has a strong onset (3.5–9.5× median) within 127–175 ms of 38.0 in 6/6. That's off by about 4–5 video frames at 29.97 fps.
  - The inpaint passes over 37.9–40 s didn't move those onsets. In several files the strongest one (37.825 s) sits *before* the inpaint window. So **I can't credit any hit to inpainting.**
- **Button at 44.0:** no clear transient in 0/12 (text-to-audio and inpainted).
- **NEEDS GABRIEL'S EARS:** riser → hit → silence → stab shape; is the 0:38 hit usable after a 4-frame nudge?

### 04: Library cue, 2:00 (C major, 124 BPM)
- Tempo 6/6 (123.0).
- **Key: C major in 0/6.** Estimates: G major ×4 (2 of them ambiguous, margin < 0.05) and D major ×2 (1 ambiguous). That leaves 3/6 *confidently* not C major (G major margin 0.305 and 0.19; D major 0.289).
  - Could be the estimator: a C major tune that sits on G chords reads as G.
  - **NEEDS GABRIEL'S EARS before claiming anything.**
- Endings: all 6 go silent before 2:00 (last sound 117.2–119.0 s).
- Not measurable by metric: intro/A/B/outro structure, and whether alt mixes (no melody / bed / stems) are possible at all. SA3 has no stem output, and audio-to-audio can't remove a part. NEEDS GABRIEL'S EARS + a decision on how to test alts.

### 05: :60/:30/:15/:06 cutdowns (G major, 96 BPM)
- Tempo 20/24 exact + 3 half/double. Key 21/24.
- **Same song?** Frame-by-frame chroma correlation of each shorter version against the same-length opening of the :60:
  - Same prompt + same seed: 0.20–0.44 for :30 and :15 (0.21–0.71 for :06).
  - Different-seed baseline: mean 0.29–0.35 for :30 and :15 (0.30–0.54 for :06).
  - **So the same seed doesn't keep the music when only the duration changes.** (`audit/same_song_framewise.json`)
  - Average-profile similarity is high everywhere (0.86–0.99), but that only says "same key and instruments".
- **Inpainted endings** (first N s of the :60, inpaint the last 2.5–4 s with "final ending, last chord rings out"):
  - Tail verdicts over 18 files: silent by the end 10, still at full level / audible at the last sample 6, fading 2.
  - **6/18 don't end by the last sample.** That's a lead for the Cutdown Machine design: N seeds plus QC.
- **NEEDS GABRIEL'S EARS:** do the inpainted endings sound like endings? Is the hook kept? Is any direct short version usable as a cutdown?

### 06: 2-minute loopable game bed (D major, 84 BPM)
- Key 6/6.
- Tempo: 1/6 exact, 3/6 double-time (166.7), 2/6 read as 112.3 (4:3). Treat the tempo results here as unreliable.
- **Loop seam** (last 0.5 s → first 0.5 s): passes the check in **0/6**.
  - Level jumps across the seam of -1 to +78 dB.
  - Several fade toward the end. Example: last 0.5 s at -37 dB vs the first at -18 dB.
- **Seam inpaint** (rotate so the seam sits at 60 s, inpaint 58–62 s with the same prompt and seed, rotate back): passes in **1/6** (p1_s33).
  - In the others the regenerated window reproduces nearly the same fade → restart energy contour. I checked the rotation code: it's correct.
  - Worth retrying with a longer window, a different seed, or "continuous, no ending" in the prompt.
- **NEEDS GABRIEL'S EARS:** loop p1_s33_loopfixed 10× in a row. Any clicks or energy jumps?

### 07: TV promo, F# minor, 128 BPM ("non-negotiable")
- **Tempo 9/9** (129.2 est.), beat-interval variation 1–4% (steady).
- **Key 7/9 F# minor.** 1 F# major (margin 0.004, i.e. ambiguous), 1 F minor (a semitone off).
- Best brief in the audit on metrics. NEEDS GABRIEL'S EARS for "space for VO" and the hard out at 0:30.

### 08: Podcast intro (0:15) / outro (0:30) pair (F major, 90 BPM)
- Tempo 7/12 exact + 5 half/double. Key 10/12.
- **Pair consistency** (separate generations, same prompt base and seed):
  - Same key in 4/6 pairs (C# major vs F, D minor vs F in the other two).
  - Loudness differs by 0 to 3.3 LU.
  - Chroma-profile similarity 0.87–0.98.
  - Metrics say "probably same style, not guaranteed same key". NEEDS GABRIEL'S EARS on whether they sound like one piece.
- Continuation (the outro made by continuing the intro, 15 → 45 s): 6 files made. NEEDS GABRIEL'S EARS. Metrics show the intro part is kept to within -25 to -34 dB residual.
- Podcast spec -16 LUFS / -1 dBTP: see `audit/METRICS.md`. As with every brief, the raw outputs are louder and peakier than spec.

### 09: Retail in-store track, 3:00 (A minor, 115 BPM, -14 LUFS, ≤ -1 dBTP, LRA ≤ 6)
- Tempo 6/6. Key 4/6 A minor, 1 C major (relative), 1 G major.
- **Loudness:** -11.96 to -13.65 LUFS (0.3–2.0 LU hot). True peak **+0.35 to +0.96 dBTP in 6/6**.
  - Turned down to -14 LUFS, true peak would be -1.08 to +0.12 dBTP, so **5/6 still fail -1 dBTP**. They need a limiter (computed from the measured values).
- LRA (approximate): 0.5–7.6 LU; 1/6 over 6 LU.
- **Ending:** all 6 go silent 1.75–3.5 s before 3:00. With hard cuts between store tracks, that's dead air. NEEDS GABRIEL'S EARS on whether the ending itself is real.
- "No vocals": NEEDS GABRIEL'S EARS.

### 10: Remix around a supplied stem (E minor, 122 BPM)
- The stem is a synthetic E-minor lead I made with numpy (100 BPM, 16 bars, time-stretched to 122). It's not real music; it only tests the mechanics.
- Audio-to-audio at two noise levels, 2 prompts × 3 seeds:
  - **0.5:** frame-wise chroma correlation with the stem 0.967–0.983, so the stem is kept. Key read as E minor in 4/6 and G major (relative) in 2/6.
  - **0.8:** 0.067–0.231, so the stem is effectively gone. Key drifts in 4/6 (G, D, B major); E minor in 2/6.
  - Tempo reads 123.0 in 12/12, close to the 122 prompted.
- **NEEDS GABRIEL'S EARS:** at 0.5, is there any deep-house arrangement, or just a coloured copy of the stem?
- From the docs (SA3 paper and docs): inpainting masks **time ranges**, not tracks. None of the documented modes generates new parts *alongside* an untouched stem.

---

## Global measurements
| Measurement | Result | Source |
|---|---|---|
| Length exact (±50 ms) | 84/84 text-to-audio | runtime trims to `--seconds` |
| Raw decoder peak > 1.0 (before hard clip) | 59/84 text-to-audio; 94/144 unique renders (95/150 counted 6 loop files twice); max 1.777 | sidecar `decoder_raw_peak` |
| Files with hard-clipped samples | 60/84 text-to-audio; median 16.5 clipped samples per file, max 0.047% of samples | `clipped_samples` |
| True peak > 0 dBTP | 61/84 text-to-audio | `true_peak_dbtp` |
| Loudness (text-to-audio) | median -14.4 LUFS, range -21.1 to -7.1 | `lufs_integrated` |
| Inpaint: change outside the window | residual 13–34 dB below the signal (not bit-identical) | direct waveform comparison (this file, overnight) |
| Speed, Medium, M1 Max | median 6.6 s per 30 s of audio | sidecars |

Code references for the hard clip: `vendor/stable-audio-3/optimized/mlx/scripts/sa3_mlx.py:236` (`np.clip`) and `vendor/stable-audio-3/stable_audio_3/model.py:351` (`.clamp(-1, 1)`).
- **Whether the clipping is audible: NEEDS GABRIEL'S EARS.** The number of clipped samples per file is small.
- The engineering point stands either way: there's no headroom, and the float output is thrown away.

## What I did NOT test (next)
- CFG > 1 / negative prompts.
- Prompts that say "ends on a hit at 28 seconds" in words.
- Longer inpaint windows.
- The Small model and SA3 Large (API, paid: not tested).
- A real supplied stem.
- Alt mixes.
- A human listening pass on all of the above.

## How to turn this into `audit/FINDINGS.md`
1. Listen to the files listed under each NEEDS GABRIEL'S EARS item (`audit/outputs/<brief>/`).
2. Keep a lead only if your ears agree with the metric. Pull one 5–8 s clip per finding as evidence.
3. Rewrite in your words; keep the numbers and the file names.
