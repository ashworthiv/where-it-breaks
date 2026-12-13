# Retraction: the "top-end dropout" detector (2026-12-11)

My detector (`detect.py`, `hf_collapse`) flagged about half of SA3 Medium's renders for brief drops in the top end. Before calling that a model defect, I checked it two ways: against human-made records, and by ear in blind tests. It didn't hold up, so I retracted it.

## What the measurements showed
- Human-made records flag at a similar rate. SA3/human rate ratio 0.88 (95% CI 0.53–1.47) on v1 and 0.64 (0.35–1.34) on a beat-aware v2. Read as "no evidence SA3 flags more", not "equal".
- Most flags are the gaps between hi-hat hits, locked to the beat: the detector was largely measuring the groove.
- A stricter "within 9 dB of context" check also showed the regeneration fixes rarely cleared the flag (1/16; best-of-4 2/18).

## Blind ear test v2 (86 trials)
| Set | Heard "top end drops / gated hats" |
|---|---|
| SA3 flagged | 6/24 (25%) |
| SA3 same bar slot, unflagged | 5/24 (21%) |
| Human flagged | 2/9 (22%) |
| Human unflagged | 0/9 (0%) |
| Positive control (synthetic 93 ms, −18 dB cut above 5 kHz) | 5/12 (42%) |
| Repeat agreement | 8/8 (100%) |

I judged this test flawed, so inconclusive: one question merged "dropout" and "gated hats", there were no practice clips, the human tracks were recognisable and audibly altered by the encode/decode round trip, and several positive-control cuts landed where the top end was already dark. So I redesigned it.

## Blind ABX v3 (SA3 audio only, practice trials, same gain on A and B)
| Set | Correct | p (one-sided vs 50%) |
|---|---|---|
| EASY: 186 ms, −30 dB hole | 3/3 | 0.125 |
| SIZE: 93 ms, −18 dB hole where top end is present | 5/5 | 0.031 |
| FLAG: SA3 flagged dip vs the same dip filled to context | 12/16 (75%) | 0.038 |

Preference on FLAG ("more like a finished record"): original dip 6, filled-in 0, can't tell 10.

- A real dropout of the detector's size **is** audible (5/5), so the setup works.
- The flagged dips are audible features: removing them is detectable (12/16) but never preferred (0/16). They're part of the groove.
- **Decision: `hf_collapse` is not an SA3 defect. Auto-repair is dropped.**
- Limits: one listener (me), small n; the fill was a simple top-end boost, so a cleverer repair wasn't tested.

## What carried forward
- Region-only splicing (audio outside the edit stays bit-identical) went into the Cutdown Machine.
- Known bug in the parked code: `regen.py` can splice a candidate that is worse than the original (5/18 regions).

## Provenance
- The human control tracks are productions I worked on, not all owned outright: local analysis only, never published, never trained on, not in this repo.
