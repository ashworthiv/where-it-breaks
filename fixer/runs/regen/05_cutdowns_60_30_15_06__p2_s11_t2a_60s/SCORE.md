# Score: 05_cutdowns_60_30_15_06/p2_s11_t2a_60s.wav

Prompt: "Feel-good acoustic pop for a telecom ad, ukulele and acoustic guitar, hand claps, 96 BPM, G major, catchy hook" · source seed 11 · SA3 medium, MLX, float out

Audio outside the regenerated regions: residual vs original = -240.0 dBFS (−∞ would be bit-identical; the splice leaves it untouched apart from float conversion).
Flagged regions in the whole file: 16 before → 17 after (the detector re-runs on everything).

| # | time | flagged as | HF dev before → after (dB) | still flagged after | seam jump in/out (orig) |
|---|---|---|---|---|---|
| 0 | 23.13–23.50s | hf_collapse | -22.28 → -27.5 | hf_collapse | 9.4/5.6 (5.0/5.6) |
| 1 | 25.26–25.63s | hf_collapse | -18.56 → -17.2 | hf_collapse | 2.2/6.2 (1.4/4.6) |
| 2 | 36.50–36.87s | hf_collapse | -20.3 → -16.14 | hf_collapse | 5.4/4.6 (5.0/3.3) |

Seam jump = largest sample-to-sample step near the boundary ÷ the local median step; compare with the original's value at the same point. Much higher than the original = possible click.

## Listen (the only real test)
- Whole file A/B at equal gain: `p2_s11_t2a_60s_orig_listen.wav` vs `p2_s11_t2a_60s_fixed_listen.wav`
- Per region: `regions/rN_before.wav` vs `regions/rN_after.wav` (0.75 s of context each side)
- Questions for the ear: is the flagged thing gone? Did the fix change the music (a different note, a missing hit)? Can you hear the seam?

Heuristic detectors flag candidates, not verdicts: an intentional riser or noise sweep can be flagged as a 'hiss burst'.
