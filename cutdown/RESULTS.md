# Cutdown Machine v1: end-to-end results (2026-12-11)

**Status:** runs end to end on the M1 Max, local, $0. It goes from one command to :30/:15/:06 files with SA3-inpainted endings, delivered to a loudness spec, with a QC JSON. **How any of it sounds is NOT judged yet. NEEDS GABRIEL'S EARS.**

## The command
```bash
.venv/bin/python cutdown/cutdown.py audit/outputs/05_cutdowns_60_30_15_06/p1_s11_t2a_60s.wav \
  --lengths 30 15 6 --prompt "<the cue's own prompt>" --seed 1000 --candidates 4 --out cutdown/out/v1/p1_s11
# optional: --hits 28.0 (or 30:28.0)   --lufs -24 --tp -2   --modes open,anchor
.venv/bin/python cutdown/build_ab.py cutdown/out/v1/*      # -> cutdown/ab/ + INDEX.md
```

## What it does (and what changed since the prototype)
| Step | v1 | Prototype gap it closes |
|---|---|---|
| Analyze | librosa beats + downbeats, 4/4 assumed. Same code as `cutdown_plan.py` | none (still the weak link, see failures) |
| Plan | Whole bars on detected downbeats. The first span **starts at 0:00 and keeps the pickup** (long cuts and intro+hook cuts). With `--hits`, the body is made exactly hit-length by moving the lead-in's start (< 1 bar from the top) | Pickup dropped (p1_s11 used to start at 2.5 s, now starts at 0.0) |
| Assemble | 15 ms equal-power crossfades that **end on** the downbeat, so the incoming downbeat plays at full level. Body is checked bit-identical to the source outside the crossfades | |
| Ending | SA3 Medium (MLX, float output via `fixer/sa3_float.py`) inpaints from the frame boundary at/just before the last downbeat to the end. Snapping is exact: the runtime's mask matched our frames in all 40 renders. Only the regenerated window is spliced back (level-matched on the previous 1 s, 20 ms crossfade). Everything before it is checked bit-identical to the body | One seed, whole-file render |
| Best of K | K candidates alternating **open** (window runs to the last sample) and **anchor** (last 4 frames ≈ 0.37 s kept as encoded silence, so the model has to resolve before the end). Each one gets an ending score (below) | |
| Loudness | Gain to the source's integrated LUFS (or `--lufs`), then a look-ahead true-peak limiter on 4×-oversampled peaks (5 ms look-ahead, 20 dB/s release), iterated until within 0.1 LU and under the ceiling | Gain only, so cuts landed ~5 LU under the source |
| QC | `qc.json`: length to the sample, LUFS, dBTP, limiter gain reduction, splice times, inpaint frames, every candidate's score breakdown, last-onset time and offset from the beat grid, the audit's tail verdict, render times | |

**Ending score (0–100, a heuristic, not taste)** is a weighted mean of:
- decay: last 200 ms vs the loudest 0.5 s of the ending. −36 dB gets full marks, −6 dB gets zero.
- on-beat: the last clear onset sits on the beat grid continued from the body. ≤ 30 ms gets full marks, ≥ 150 ms gets zero.
- dead air: trailing near-silence. ≤ 1 s gets full marks, ≥ 2.5 s gets zero.
- peaks: the ending isn't hotter than the body's last 4 s.
- hit: only with `--hits`. A strong onset within 20 ms of the hit.

The score is zeroed if the ending is more than 20 dB under the body. Ties go to the lowest seed.

## Run: 3 SA3 cues, 4 candidates each (+1 hit demo)
**Cues.** SA3 Medium t2a outputs from brief 05, all AI-generated. Nothing from `data/` and no human masters.
- p1_s11 (chosen for continuity with the prototype), p1_s22, p2_s11. They were picked before seeing any v1 results.
- Prompts: the cues' own, read from the `.json` sidecars.

**Loudness target.** The source's integrated LUFS: −15.03 / −14.95 / −16.06. Sources have true peaks of +0.68 / +1.46 / +0.32 dBTP, because the stock runtime clipped them.

| Cue | Cut | Kind | Splice at (s) | Inpainted (s) | Chosen | Score (4 candidates) | Last onset vs beat | Machine LUFS / dBTP | Max limiter GR | Tail verdict (naive → machine) |
|---|---|---|---|---|---|---|---|---|---|---|
| p1_s11 | :30 | intro+hook | 7.512 | 24.98–29.63 | 1001 anchor | 96.6 / **96.9** / 65.8 / 96.6 | +1 ms | −15.04 / −1.15 | 2.9 dB | ends → ends |
| p1_s11 | :15 | intro+hook | 5.016 | 9.94–14.68 | 1001 anchor | 97.0 / **100** / 84.7 / 95.0 | −13 ms | −15.12 / −1.15 | 1.9 dB | fades → ends |
| p1_s11 | :06 | hook only | – | 2.51–5.67 | 1003 anchor | 83.5 / 75.0 / 75.0 / **87.8** | +89 ms | −15.12 / −1.15 | 1.6 dB | fades → ends |
| p1_s22 | :30 | intro+hook | 5.375 | 25.26–30.0 | 1000 open | **75.0** / 75.0 / 75.0 / 71.2 | −233 ms (off-beat) | −14.98 / −1.15 | 2.3 dB | fades → fades |
| p1_s22 | :15 | intro+hook | 2.868 | 10.31–15.0 | 1000 open | **75.0** / 69.1 / 75.0 / 71.0 | +304 ms (off-beat) | −14.98 / −1.15 | 1.4 dB | fades → ends |
| p1_s22 | :06 | hook only | – | 2.41–6.0 | 1000 open | **100** / 99.6 / 100 / 100 | −12 ms | −14.96 / −1.15 | 0.4 dB | decays → ends |
| p2_s11 | :30 | intro+hook | 6.861 | 24.33–30.0 | 1000 open | **75.0** / 75.0 / 74.4 / 71.7 | +273 ms (off-beat) | −16.07 / −1.15 | 0.8 dB | fades → fades |
| p2_s11 | :15 | intro+hook | 4.365 | 9.29–15.0 | 1000 open | **75.0** / 75.0 / 75.0 / 70.3 | +267 ms (off-beat) | −16.07 / −1.15 | 0.4 dB | fades → ends |
| p2_s11 | :06 | hook only | – | 2.41–6.0 | 1000 open | **100** / 97.0 / 75.0 / 69.4 | −18 ms | −16.09 / −1.15 | 0.6 dB | fades → ends |
| p1_s11 + `--hits 28.0` | :30 | intro+hook | 2.992 | 27.96–30.0 | 2000 open | **100** / 100 / 100 / 98.1 | hit at 27.997 s (**−3 ms**) | −15.08 / −1.15 | 1.7 dB | ends → fades |

### QC that held on every file (20 delivered files + 40 candidates)
- **Exact length.** Every file is exactly T × 44,100 samples, e.g. :30 = 1,323,000.
- **Bit-identical audio.**
  - The body equals the source outside the splice crossfades (10/10 cuts).
  - The machine output equals the body up to the ending crossfade (40/40 candidates).
- **Frame snap matches the runtime.** The MLX runtime's printed inpaint mask equalled our frame numbers in 40/40 renders, e.g. `[269, 323] of 323` for the :30.
- **Loudness.** Within 0.1 LU of target (worst: −15.12 vs −15.03).
- **True peak.**
  - Our 4× meter reads −1.15 dBTP on every file.
  - An independent 8×-oversampled re-read of the 24-bit files gives −1.02 to −1.15 dBTP, so all are under −1.0.
- **Naive and machine** in each pair are within 0.1 LU of each other.
- **Spec targets** (on the p1_s11 source):
  - −24 LKFS and −23 LUFS: hit exactly, 0 dB of limiting.
  - −16: hit, with 0.9 dB peak gain reduction.
- **Hit demo.** All 4 candidates put a strong onset (19–37× the median onset strength) within 3–9 ms of 28.000 s. 1 frame at 29.97 fps is 33 ms.

### Render time (M1 Max, SA3 Medium MLX, 8 steps)
- 40 inpaint renders: **383 s of SA3 time, 5.3–17.0 s each** (median ≈ 9 s). The model reloads every call.
- Whole batch, including analysis, limiter and QC: **435 s (7.3 min) wall clock**.
- Per cue (3 lengths × 4 candidates): 101–151 s.

## Failures and limits (honest list)
1. **The score saturates and doesn't separate candidates well.** 6 of 10 cuts had ties at the top, and ties go to the lowest seed, so "open" wins those by default. The only strict wins were p1_s11, where anchor won all 3. **Don't read "anchor vs open" off this run.** It does catch the obvious failure: p1_s11 :30 seed 1002 is still at full level in the last 200 ms (−10.6 dB decay) and scored 65.8. Real selection still needs a human. That's why every candidate is saved at matched loudness.
2. **Off-beat last onsets.** In 4 of 10 cuts (p1_s22 :30/:15, p2_s11 :30/:15), **no candidate's** last clear onset landed on the beat. They sit 230–310 ms off, i.e. on the "&".
   - The body's own onsets do line up with the tracker grid (median offset −0.02 beat on all 3 cues), so the grid itself looks right.
   - So either the model ends on a syncopated push, which is common in pop, or the endings are rhythmically loose. **NEEDS GABRIEL'S EARS.**
3. **Downbeat confidence is low on 2 of 3 cues.** The phase-score margin was 0.37 for p1_s11 but **0.22 for p1_s22 and 0.04 for p2_s11**, which is close to a coin flip. If the phase is wrong, splices land on beat 2/3/4 instead of the 1. Every splice is listed in `ab/INDEX.md` so I can check. A real downbeat model (Beat This / madmom) is still the main upgrade. 4/4 and a steady tempo are still assumed.
4. **"Hook = loudest bars"** is unchanged. Whether the right bars survive is unverified.
5. **The hit demo only proves timing.** In all 4 candidates the "hit" is the next downbeat that the model continued from the groove. Whether it sounds like a button or just more song is **NEEDS GABRIEL'S EARS**.
   - With a hit, the lead-in can't also start at 0:00 (the bar grid plus an exact hit time over-constrain it). p1_s11's lead-in starts 2.02 s in, with a 5 ms fade-in.
6. **Limiting on hot sources.** The SA3 sources are clipped at 0 dBFS, so matching their LUFS at −1 dBTP needs up to 2.9 dB of peak gain reduction. That's mild on paper. At broadcast specs (−24/−23) no limiting happens at all.
7. **Tail verdicts.** "Ends (silent by end)" in anchor mode is partly by construction (the last 0.37 s is forced silence).
   - Some open-mode picks are "fades/decays out" with a −49 to −52 dB final 200 ms. That's a ring-out still going at the last sample: fine on paper, but worth an ear check.
8. **Not built:**
   - Hits in the middle of a cut. Only the final "button" is supported.
   - Frame-rate lengths (29.97/25 fps) are untested, though fractional `--lengths` are accepted.
   - The web front end: skipped on purpose until I'd heard the CLI's output.

## NEEDS GABRIEL'S EARS (in priority order)
1. `cutdown/ab/*/*/machine.wav` vs `naive.wav`: real ending, or more song that stops?
2. Splice points (times in `ab/INDEX.md`): on the 1, musical?
3. The 4 off-beat endings (p1_s22 :30/:15, p2_s11 :30/:15): push or sloppy?
4. The hit demo (`ab/p1_s11_hit28/30s/machine.wav`): does 28.0 s feel like the button?
5. Spot-check the other candidates in `cutdown/out/v1/<cue>/<L>s/candidates/` against the pick. Does the score agree with the ear at all?

## Files
- `cutdown/cutdown.py`: the CLI.
- `cutdown/build_ab.py`: the listening pack builder.
- `cutdown/out/v1/<cue>/qc.json`: all numbers.
- `cutdown/ab/INDEX.md`: listening pack.
- WAVs are git-ignored.
- The prototype (`cutdown_plan.py`, `out/p1_s11/`) is untouched.

## My blind A/B (2026-12-11, `cutdown/ab/blind_app.py`, sides shuffled, 10 pairs)
| Question | Machine (SA3 ending) | Fade | Same / both | Neither |
|---|---|---|---|---|
| Which ends like a real ending? | **6** | 0 | 4 | – |
| Would you deliver it as-is? | 4 machine only | 0 fade only | 4 both | 2 |

- Machine ending preferred 6–0 (4 ties). Sign test on the non-ties, one-sided: p = 0.016. One listener, 10 pairs.
- Deliverable as-is: machine 8/10, fade 4/10.
- Both "neither" cases are **:06** cuts: "a hit on an awkward beat of the measure", "very abrupt". This matches the QC flag that 4/10 endings put the last hit on the "and".
- **Next fix:** score and choose endings by where the last hit lands relative to the downbeat (and get a real downbeat model), especially for :06.

## v2 ending selection (2026-12-11, code only: no new renders)
Everything below is measured on the **existing** v1 candidates. Full tables: `cutdown/out/v1/RESCORE_V2.md` (+ `rescore_v2.json`), made by `cutdown/rescore_v2.py`. **How any ending sounds = NEEDS GABRIEL'S EARS.**

**Downbeat model: madmom installed cleanly** (git master 0.17.dev0 + mido, 32 MB incl. bundled models, CPU only, numpy/scipy pinned and unchanged). Beat This was not tried: it needs PyTorch plus a checkpoint download. madmom is about 30 s of CPU per 60 s cue. It's wired in as `--downbeats madmom`, which falls back to librosa when madmom isn't installed. Without a tempo hint it tracked p1_s22 at 193.6 BPM (double time), so the prompt's BPM is now passed in as a ±30% tempo range.

| Cue | Tempo librosa / madmom | Beats agree (±70 ms) | Downbeats agree |
|---|---|---|---|
| p1_s11 | 95.7 / 96.8 | 100% | 100% (same phase) |
| p1_s22 | 95.7 / 96.8 | 1% | 4% |
| p2_s11 | 95.7 / 95.2 | 0% | 0% |

On p1_s22 and p2_s11 the two trackers agree on tempo but sit **half a beat apart** (~280–310 ms). One of them is following the "&". My blind verdicts side with madmom on every cut where they can:
- The 4 endings v1 flagged as "last hit on the &" (p1_s22 :30/:15, p2_s11 :30/:15) were all accepted ("same/both" or machine preferred). On the madmom grid, 3 of the 4 land on the **downbeat** (±27 ms) and p1_s22 :30 is +73 ms off.
- The 2 rejected :06s ("hit on an awkward beat of the measure", "very abrupt") land on the **"&" (+300/+306 ms)** on the madmom grid, and on "the downbeat" on librosa's.
- If madmom is right, **v1 spliced and ended the body on the "&" on 2 of 3 cues**: the body end sits 280–310 ms from any madmom beat in all 6 of those cuts.
- Ear check, 20 s each: `cutdown/out/v1/<cue>/grid_check_{librosa,madmom}.wav` (high click = beat 1). Which one clicks on the 1? **NEEDS GABRIEL'S EARS.**

**v2 score** (`ending_score_v2` in `cutdown.py`): the *last hit* is the last onset that is ≥30% of the window's biggest *and* loud. It's scored on:
- where it sits in the bar: downbeat 1.0, beat 3 0.5, beats 2/4 0.25, "&" 0
- clean decay after it: no new onsets, no level rises
- the last 300 ms ≥30 dB under the ending's peak (not cut off)
- ring time to −30 dB
- the v1 decay, dead-air and peak terms

**Re-rank (madmom grid):**
- v2 picks a different candidate than v1 in **5 of 10** cuts: p1_s11 :30, p1_s22 :30/:15, p2_s11 :15/:06.
- 8 of 10 cuts still tie at the top (within 0.5 points). Ties now break on grid fit, then distance to the downbeat, then ring, then seed.
- **3 of 10 cuts have no candidate whose last hit is on a downbeat (±60 ms): all three :06s.** None of those has one on any beat either. The p1_s11 :06 hits are +98…134 ms late; two of its four candidates have no clear last hit.
- On the librosa grid, 5 of 10 cuts have no on-downbeat candidate.
- Re-ranking alone can't fix the :06s. That's what the generation-side change below is for.

**Generation side (coded, behind flags, not rendered):**
- `--ending-plan downbeat` (cuts ≤ 8 s by default):
  - picks the latest grid downbeat at or before L − `--ring` (1.0 s), at least one bar in;
  - if that leaves more than 2.5 s of ring, uses L − ring instead, with a pickup lead-in;
  - sends that time through the existing `--hits` path, so the body ends exactly on that downbeat, the regenerated region starts on it, and the prompt asks for "big final hit on the downbeat";
  - v2 then rewards candidates whose last hit *is* that downbeat and penalises any that play on past it.
  - The time is not written into the prompt as text: there's no evidence SA3's text conditioning understands timestamps.
- `--candidates-short 8`: cuts ≤ 8 s get 8 candidates.
- `--select v2` is now the default. v1 is still logged in qc.json.
- `--dry-run` prints the plans without SA3.

**Dry-run plans** (`--dry-run --downbeats madmom --ending-plan downbeat`, no SA3):
- Every body ends on a madmom beat 1 (−30…+20 ms).
- v1's plans for p1_s22 and p2_s11 end 280–310 ms off every madmom beat, i.e. between beats.
- :06 on all 3 cues: the body is 2 hook bars ending on a downbeat at 4.96–5.00 s. The regenerated region starts at frame 53 (4.923 s), 37–77 ms before that downbeat, with ~1.0 s left to ring. v1 instead ended the body at 2.5 s and left 3.5 s to fill.
- With default flags, the dry-run spans equal the v1 qc.json spans, so v1 behaviour is unchanged.
- **Untested until rendered:**
  - whether SA3 actually stops after the planned hit;
  - whether 1.0 s of ring sounds right for a :06;
  - anchor mode (0.37 s of forced silence) may choke a 1.0 s ring. Watch the `ring` part.

**Render after training finishes** (≈ 16 renders per cue: 4 + 4 + 8):
```bash
P1="Uplifting acoustic pop, strummed acoustic guitar, claps, glockenspiel, warm bass, 96 BPM, G major, hopeful"
P2="Feel-good acoustic pop for a telecom ad, ukulele and acoustic guitar, hand claps, 96 BPM, G major, catchy hook"
S=audit/outputs/05_cutdowns_60_30_15_06
for c in p1_s11 p1_s22; do .venv/bin/python cutdown/cutdown.py $S/${c}_t2a_60s.wav --lengths 30 15 6 --prompt "$P1" \
  --downbeats madmom --ending-plan downbeat --seed 1000 --out cutdown/out/v2/$c; done
.venv/bin/python cutdown/cutdown.py $S/p2_s11_t2a_60s.wav --lengths 30 15 6 --prompt "$P2" \
  --downbeats madmom --ending-plan downbeat --seed 1000 --out cutdown/out/v2/p2_s11
.venv/bin/python cutdown/rescore_v2.py cutdown/out/v2 && .venv/bin/python cutdown/build_ab.py cutdown/out/v2/* --ab cutdown/ab_v2
```

**NEEDS GABRIEL'S EARS (v2):**
1. `grid_check_librosa.wav` vs `grid_check_madmom.wav` for p1_s22 and p2_s11: which one clicks on the 1?
2. After the render: do the :06 endings land the last hit on the 1 and ring, rather than stop abruptly?

## v2 rendered (2026-12-12)
- Command: the block above, with absolute paths. Log: `cutdown/out/v2_render.log`. Rescore: `cutdown/out/v2/RESCORE_V2.md`. Pairs (v2 vs fade): `cutdown/ab_v2/INDEX.md`. That's 9 cuts; the hit28 test cue isn't included.
- QC: every cut is within 0.03 LU of the source and ≤ −1.15 dBTP.
- **The :06 endings on the madmom grid:** the last hit lands +2 ms (p1_s11), +8 ms (p1_s22) and +15 ms (p2_s11) from the planned downbeat.
- Every cut has at least one candidate whose last hit is on a downbeat (madmom grid): 0/9 cuts are without one. In v1, the 3 :06 cuts had no such candidate.
- That's measured only. **Blind v1-vs-v2 test:** `cutdown/ab_v1v2/blind_app.py` (port 8784, seed 7, 9 pairs, both sides SA3 endings, same loudness).

### v1 vs v2 blind result (2026-12-12, 9 pairs)
- **Better ending: v2 2, v1 2, same 5.** That's a draw (sign test p = 1.0).
- **Would deliver: v2 only 1, v1 only 2, both 6, neither 0.** Deliverable: v1 8/9, v2 7/9.
- **The two v1 rejects are fixed.**
  - p1_s22 :06: v2 better; both deliverable. Note: "1 is more awkward but they both are an ending".
  - p2_s11 :06: v2 better, and only v2 deliverable. Note: "1 ending is awkward".
- **Two cuts got worse.**
  - p1_s11 :06: v1 better, and only v1 deliverable.
  - p2_s11 :15: v1 better. Note: "2nd ending is okay but a little awkward".
- **Inconsistency to admit.** Against a fade (v1 test), p1_s22 :06 v1 was "neither"; against v2 it's "deliverable". Judgements shift with what's next to them. One listener.
- **Conclusion:** the downbeat plan fixes the cuts where v1's beat grid was half a beat off (p1_s22, p2_s11). Where v1's grid was already right (p1_s11), the forced 1.0 s ring made the :06 worse.
- **Next step (not built):** give the editor the best ending from each plan and let them pick. Or use the downbeat plan only when the two trackers disagree.
