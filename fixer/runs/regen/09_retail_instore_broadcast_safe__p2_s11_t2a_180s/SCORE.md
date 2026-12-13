# Score: 09_retail_instore_broadcast_safe/p2_s11_t2a_180s.wav

Prompt: "Instrumental nu disco for a clothing store, groovy bassline, guitar licks, 115 BPM, A minor, upbeat, clean ending" · source seed 11 · SA3 medium, MLX, float out

Audio outside the regenerated regions: residual vs original = -240.0 dBFS (−∞ would be bit-identical; the splice leaves it untouched apart from float conversion).
Flagged regions in the whole file: 169 before → 167 after (the detector re-runs on everything).

| # | time | flagged as | HF dev before → after (dB) | still flagged after | seam jump in/out (orig) |
|---|---|---|---|---|---|
| 0 | 79.60–79.88s | hf_collapse | -27.22 → -24.74 | hf_collapse, smear | 11.0/7.6 (7.4/5.2) |
| 1 | 87.96–88.33s | hf_collapse, smear | -24.93 → -27.0 | hf_collapse, smear | 6.6/10.6 (5.6/6.5) |
| 2 | 97.06–97.43s | hf_collapse, smear | -22.27 → -21.33 | hf_collapse | 12.5/2.7 (9.1/2.4) |

Seam jump = largest sample-to-sample step near the boundary ÷ the local median step; compare with the original's value at the same point. Much higher than the original = possible click.

## Listen (the only real test)
- Whole file A/B at equal gain: `p2_s11_t2a_180s_orig_listen.wav` vs `p2_s11_t2a_180s_fixed_listen.wav`
- Per region: `regions/rN_before.wav` vs `regions/rN_after.wav` (0.75 s of context each side)
- Questions for the ear: is the flagged thing gone? Did the fix change the music (a different note, a missing hit)? Can you hear the seam?

Heuristic detectors flag candidates, not verdicts: an intentional riser or noise sweep can be flagged as a 'hiss burst'.
