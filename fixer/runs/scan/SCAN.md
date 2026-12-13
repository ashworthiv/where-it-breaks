> **RETRACTED (2026-12-10):** the hf_collapse rate below is not an artifact rate. Human masters trip the same detector at the same rate (it flags gaps between drum hits). See `fixer/VERDICT.md`.

# Full scan: 156 SA3 renders + 2 non-AI control files (2026-12-10)

SA3 Medium (MLX, 8 steps, CFG 1) field-audit renders: 156 files, 133.9 min. Detector settings: `detect.py` defaults.

| detector | SA3 files flagged | flags per minute (SA3) | control: numpy-synth stem (100 BPM) | control: same stem stretched (122 BPM) |
|---|---|---|---|---|
| hf_collapse | 79/156 (51%) | 2.7 | 0 frames | 0 frames |
| hiss_burst | 49/156 (31%) | 1.0 | 55 frames | 0 frames |
| glitch | 104/156 (67%) | 6.8 | 23 frames | 0 frames |
| smear | 113/156 (72%) | 25.7 | 0 frames | 0 frames |
| clip | 76/156 (49%) | 8.8 | 0 frames | 1 frames |

Regeneration candidates (all types except clip): 4179 regions, 1242 s = 15.5% of SA3 audio.

## Calibration warning (important)
The two control files are **not AI**: a pure numpy-synthesised lead line (`scripts/run_audit.py make_synthetic_stem`) and its time-stretched copy.
- **hf_collapse: 0 flags on both controls.** The most trustworthy detector so far.
- **hiss_burst (55 frames) and glitch (23) fired on the 100 BPM control.** They over-flag on sparse, clean sounds where there's almost no top end to measure. Their SA3 rates are upper bounds.
- **smear: 0 on the controls, but the controls only have hard synthetic attacks**, so this says nothing about real soft or legato playing. At 25.7 flags/min on SA3 it's the least trusted until it's tested on human recordings.
- **clip** is a direct measurement, not a heuristic.

Until calibration, use `hf_collapse` (and `clip` → gain fix) for automatic regeneration; send `hiss_burst`, `glitch` and `smear` to the ear-test queue only.

## Calibration plan
1. Run `detect.py` on human-made audio I own (my own stems and recordings) and on commercial references used for analysis only. The flags-per-minute there is the false-positive floor.
2. Raise thresholds until the floor is near zero, then re-scan SA3.
3. Blind ear-test 20 flagged SA3 regions + 20 unflagged ones: do I hear a problem? Precision/recall by ear.
