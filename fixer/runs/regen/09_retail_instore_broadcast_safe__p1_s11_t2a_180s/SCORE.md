# Score: 09_retail_instore_broadcast_safe/p1_s11_t2a_180s.wav

Prompt: "Feel-good nu-disco instrumental, 115 BPM, A minor, funky bass, disco strings, four-on-the-floor, no vocals" · source seed 11 · SA3 medium, MLX, float out

Audio outside the regenerated regions: residual vs original = -240.0 dBFS (−∞ would be bit-identical; the splice leaves it untouched apart from float conversion).
Flagged regions in the whole file: 72 before → 71 after (the detector re-runs on everything).

| # | time | flagged as | HF dev before → after (dB) | still flagged after | seam jump in/out (orig) |
|---|---|---|---|---|---|
| 0 | 81.64–82.01s | hf_collapse | -25.98 → -25.22 | hf_collapse | 1.9/8.0 (1.4/6.1) |
| 1 | 99.29–99.66s | hf_collapse, smear | -24.38 → -24.42 | hf_collapse, smear | 4.4/8.5 (3.4/6.2) |
| 2 | 102.35–102.82s | hf_collapse, smear | -27.69 → -23.55 | none | 5.6/5.0 (5.4/5.1) |

Seam jump = largest sample-to-sample step near the boundary ÷ the local median step; compare with the original's value at the same point. Much higher than the original = possible click.

## Listen (the only real test)
- Whole file A/B at equal gain: `p1_s11_t2a_180s_orig_listen.wav` vs `p1_s11_t2a_180s_fixed_listen.wav`
- Per region: `regions/rN_before.wav` vs `regions/rN_after.wav` (0.75 s of context each side)
- Questions for the ear: is the flagged thing gone? Did the fix change the music (a different note, a missing hit)? Can you hear the seam?

Heuristic detectors flag candidates, not verdicts: an intentional riser or noise sweep can be flagged as a 'hiss burst'.
