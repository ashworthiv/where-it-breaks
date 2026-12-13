# Score: 09_retail_instore_broadcast_safe/p1_s22_t2a_180s.wav

Prompt: "Feel-good nu-disco instrumental, 115 BPM, A minor, funky bass, disco strings, four-on-the-floor, no vocals" · source seed 22 · SA3 medium, MLX, float out

Audio outside the regenerated regions: residual vs original = -240.0 dBFS (−∞ would be bit-identical; the splice leaves it untouched apart from float conversion).
Flagged regions in the whole file: 106 before → 106 after (the detector re-runs on everything).

| # | time | flagged as | HF dev before → after (dB) | still flagged after | seam jump in/out (orig) |
|---|---|---|---|---|---|
| 0 | 83.78–84.15s | glitch, hf_collapse | -31.29 → -30.04 | glitch, hf_collapse | 9.0/4.4 (11.5/3.5) |
| 1 | 92.14–92.51s | glitch, hf_collapse | -31.79 → -27.71 | hf_collapse | 9.6/4.1 (7.6/3.6) |
| 2 | 95.29–95.67s | hf_collapse, smear | -34.0 → -36.58 | hf_collapse, smear | 3.3/5.9 (3.0/4.1) |

Seam jump = largest sample-to-sample step near the boundary ÷ the local median step; compare with the original's value at the same point. Much higher than the original = possible click.

## Listen (the only real test)
- Whole file A/B at equal gain: `p1_s22_t2a_180s_orig_listen.wav` vs `p1_s22_t2a_180s_fixed_listen.wav`
- Per region: `regions/rN_before.wav` vs `regions/rN_after.wav` (0.75 s of context each side)
- Questions for the ear: is the flagged thing gone? Did the fix change the music (a different note, a missing hit)? Can you hear the seam?

Heuristic detectors flag candidates, not verdicts: an intentional riser or noise sweep can be flagged as a 'hiss burst'.
