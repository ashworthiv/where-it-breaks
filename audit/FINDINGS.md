# Stable Audio 3 Medium field audit: findings (metric + ear)

**Status:** 2026-12-12. **Four confirmed failures** (#1, #2, #3, #5). #4, the sonic logo, was dropped 2026-12-12 and moved to the table below; IDs are kept stable. Each finding below has an objective measurement (`audit/FINDINGS_DRAFT.md`, `audit/METRICS.md`) **and** my ear check (`audit/EAR_NOTES.md`, listening session of 20 questions).
- Scope: SA3 **Medium**, open weights, local MLX, 8 steps, CFG 1 (defaults), seeds 11/22/33. Not Large, not Small, not CFG > 1.
- Ear checks covered a sample of files per brief (usually 2–3), not every file. "n heard" says how many.
- A finding is listed as **CONFIRMED** only when the metric and the ear agree.

## Confirmed failures
| # | Finding | Metric | Ear (mine) | Brief |
|---|---|---|---|---|
| 1 | **No hit on the logo frame.** Asked for a logo hit at 0:28 in a :30 spot; inpainting the last 2 s with "one huge final hit" didn't fix it | 0/12 files have a clear transient within ±250 ms of 28.0 (0/6 inpainted) | No: all land well before 0:28 (n heard 3, incl. 2 inpainted) | 01 |
| 2 | **Trailer button missing.** Asked for a hit at 0:38 and a button at 0:44 | 0:44: no clear transient in 0/12. 0:38: strong onset within 127–175 ms in 6/6, so the hit is ON TIME | Button: no, the ending comes well before 0:44. Hit at 0:38: unsure by ear; the meter shows it on time, so only the button is confirmed (corrected 2026-12-12) | 03 |
| 3 | **Asked-for key not delivered on a library cue.** Prompt said C major | C major in 0/6 by estimator (G ×4, D ×2) | No: both in D major (n heard 2) | 04 |
| 5 | **Remix: keep the stem *or* get an arrangement, not both.** | noise 0.5 keeps the stem (chroma corr 0.97–0.98); 0.8 loses it (0.07–0.23) | 0.5 does not add an arrangement; 0.8 does | 10 |

## Not confirmed, or contradicted by ear
| Lead | Metric said | Ear said | Status |
|---|---|---|---|
| Hard clipping in saved files is audible | 94/144 unique renders peak > 1.0 (max 1.78); the writer clamps to ±1 and saves 16-bit | Non-blind: heard some distortion. **Blind ABX (2026-12-11): 14/30 = 47%, p = 0.71**, chance level. Controls (+6 dB drive) 2/2 | **Not audible at normal level.** An engineering point (headroom is thrown away), not a sound-quality claim; already reported upstream (Stability-AI/stable-audio-3 #78). The earlier distortion was likely in the music itself |
| "Seamless loops" aren't seamless | 0/6 pass the seam check | No click, jump or energy drop on 2 originals + 2 seam-inpainted (seeds 11, 33) | **Dropped.** The metric over-flags; by ear the tested loops are fine |
| 3 s sonic logo "stops at 1.7 s" (was confirmed #4, dropped 2026-12-12) | below −40 dB at 1.6–2.3 s; below −50 dB at 1.9–2.4 s (9/9); the notes are over by ~0.6 s, then a natural ring-down | Re-listen with the waveform: an audible tail to about 2 s. The brief asked for a natural decay by 3.0 s, and that's what it did | Dropped: a −40 dB threshold artifact |
| Same seed, different length = different song | same-seed similarity no higher than different-seed (18 vs 36 pairs) | Very hard to tell apart: same key and instrumentation, some percussion differs | Metric-only: measurably different, not a different song |
| Retail 3:00 ends in dead air | all 6 silent 1.75–3.5 s before 3:00 | Unsure | Metric-only |
| Inpainted :15 endings just cut off | 6/18 not ended by last sample | 1 of 3 ends properly | Mixed |
| TV promo hard out at 0:30 | tempo 9/9, key 7/9 | Mostly works, a little loose | Mixed |

## What worked
- Tempo within 3% in 57/75 text-to-audio files (68/75 counting half/double time). Key exact in 61/78.
- Podcast intro/outro made separately sound like one piece; outro by **continuation** joins smoothly at 0:15; both confirmed by ear.
- The prototype Cutdown Machine's inpainted :30 ending held up by ear and beat the fade; the bar-aligned splice was inaudible; :15/:06 endings end properly (ear). One file had artifacts *before* the inpainted ending (prototype version that re-decodes the whole file; the v1 tool splices only the new region).
- Directly generated short versions would be usable as cutdowns on their own, even if they don't match the :60.
