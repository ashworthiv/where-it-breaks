# Score: 03_trailer_build/p2_s11_t2a_45s.wav

Prompt: "Epic movie trailer teaser, dark tension, pulsing synths, 100 BPM, rising riser, huge impact hit, short button ending" · source seed 11 · SA3 medium, MLX, float out

Audio outside the regenerated regions: residual vs original = -240.0 dBFS (−∞ would be bit-identical; the splice leaves it untouched apart from float conversion).
Flagged regions in the whole file: 9 before → 8 after (the detector re-runs on everything).

| # | time | flagged as | HF dev before → after (dB) | still flagged after | seam jump in/out (orig) |
|---|---|---|---|---|---|
| 0 | 3.34–3.62s | hf_collapse | -10.24 → -8.51 | none | 4.3/6.6 (3.9/3.7) |
| 1 | 5.76–6.04s | hf_collapse | -11.09 → -11.05 | hf_collapse | 3.4/5.5 (2.1/4.4) |
| 2 | 32.14–32.42s | hf_collapse | -12.06 → -3.63 | none | 5.7/9.8 (6.0/10.1) |

Seam jump = largest sample-to-sample step near the boundary ÷ the local median step; compare with the original's value at the same point. Much higher than the original = possible click.

## Listen (the only real test)
- Whole file A/B at equal gain: `p2_s11_t2a_45s_orig_listen.wav` vs `p2_s11_t2a_45s_fixed_listen.wav`
- Per region: `regions/rN_before.wav` vs `regions/rN_after.wav` (0.75 s of context each side)
- Questions for the ear: is the flagged thing gone? Did the fix change the music (a different note, a missing hit)? Can you hear the seam?

Heuristic detectors flag candidates, not verdicts: an intentional riser or noise sweep can be flagged as a 'hiss burst'.
