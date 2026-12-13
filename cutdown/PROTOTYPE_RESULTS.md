# Cutdown prototype: overnight results (2026-12-09)

Source: `audit/outputs/05_cutdowns_60_30_15_06/p1_s11_t2a_60s.wav` (SA3 Medium, prompt p1, seed 11). Output: `cutdown/out/p1_s11/` (WAVs git-ignored; `plan.json` has every number).

**Analysis.**
- Tempo: 95.7 BPM detected (96 prompted).
- Downbeat phase: beat 4 of the tracker's grid. Scores were [186, 214, 183, **337**], a clear winner.
- Section boundaries at 2.5 / 10.0 / 20.0 / 30.0 s. All of them fall in the first 30 s, so the clustering found nothing after 30 s; treat it as a weak signal.

| Cut | Body (bars, from source) | Splice at | Ending window | Naive version (fade) | Inpainted version (SA3 Medium, seed 11) |
|---|---|---|---|---|---|
| :30 | 2 bars intro (2.5–7.5 s) + 8 bars "hook" (37.5–57.5 s) | 5.00 s | 25.0–30.0 s | last sound at 26.5 s | last sound at 29.8 s; tail metric "fades/decays out" |
| :15 | 1 bar intro + 3 bars hook (37.5–45.0 s) | 2.51 s | 10.0–15.0 s | last sound at 14.1 s | last sound at 14.25 s |
| :06 | 1 hook bar (37.5–40.0 s) | — | 2.5–6.0 s | last sound at 5.35 s | last sound at 4.95 s; BPM estimate 185 (a 6 s file is too short for a reliable tempo) |

**What the metrics can and can't say**
- Every file is the exact target length, and both versions hit the -2 dBTP ceiling.
- The loudness match isn't really a match yet. With no limiter, the true-peak ceiling pulled every cut to about -17 LUFS while the source sits near -12. **A true-peak limiter is a Day-1 item.**
- **NEEDS GABRIEL'S EARS:**
  - Does the inpainted ending sound like a real ending (a final chord or button) or like more song that stops?
  - Is the splice at 5.0 s musical? (It's on a detected downbeat.)
  - Is "hook = loudest 8 bars" the right part?
- Known prototype limits:
  - 4/4 is assumed.
  - The pickup before the first downbeat is dropped. The cue starts at 2.5 s, so the first 2.5 s of the source never appear.
  - "Hook" is just the loudest bars.
  - Only one seed was tried per ending.
