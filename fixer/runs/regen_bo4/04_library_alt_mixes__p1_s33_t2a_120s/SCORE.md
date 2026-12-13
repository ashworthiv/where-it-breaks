# Score: 04_library_alt_mixes/p1_s33_t2a_120s.wav

Prompt: "Upbeat corporate technology music, 124 BPM, C major, bright synths, piano, claps, clear intro, verse, chorus, and a real ending" · source seed 33 · SA3 medium, MLX, float out

Audio outside the regenerated regions: residual vs original = -240.0 dBFS (−∞ would be bit-identical; the splice leaves it untouched apart from float conversion).
Flagged regions in the whole file: 87 before → 87 after (the detector re-runs on everything).

| # | time | flagged as | HF dev before → after (dB) | still flagged after | seam jump in/out (orig) |
|---|---|---|---|---|---|
| 0 | 40.68–40.96s | hf_collapse | -17.46 → -15.13 | smear | 4.0/4.8 (3.8/4.0) |
| 1 | 83.78–84.24s | hf_collapse, smear | -24.16 → -25.75 | hf_collapse, smear | 3.5/4.4 (2.2/3.1) |
| 2 | 84.24–84.52s | hf_collapse | -23.12 → -22.39 | hf_collapse | 4.4/5.9 (3.1/5.8) |

Seam jump = largest sample-to-sample step near the boundary ÷ the local median step; compare with the original's value at the same point. Much higher than the original = possible click.

## Listen (the only real test)
- Whole file A/B at equal gain: `p1_s33_t2a_120s_orig_listen.wav` vs `p1_s33_t2a_120s_fixed_listen.wav`
- Per region: `regions/rN_before.wav` vs `regions/rN_after.wav` (0.75 s of context each side)
- Questions for the ear: is the flagged thing gone? Did the fix change the music (a different note, a missing hit)? Can you hear the seam?

Heuristic detectors flag candidates, not verdicts: an intentional riser or noise sweep can be flagged as a 'hiss burst'.
