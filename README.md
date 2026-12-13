# Where it breaks: Stable Audio 3 through a working composer’s ears

**Write-up with audio:** https://gabrielkirshoff.com/where-it-breaks/

By Gabriel Kirshoff, composer and producer (1,200 BMI-registered works in 2,700+ TV programs). I wrote the code with AI coding agents (Claude Code) as pair programmers. I designed the tools and experiments, ran and listened to every test, and made every musical, data and training call.

## What's here
- **A field audit** of Stable Audio 3 Medium (open weights, local MLX on an M1 Max). I ran 10 real-style briefs, made 144 renders with fixed seeds, measured every render, and checked each lead by ear. **4 failures held up under both:** logo hit timing, the trailer’s missing button, the requested key, and remix (stem vs arrangement). Two metric-only "failures" were dropped after listening, and I retracted my own dropout detector after a blind ABX.
- **Fix 1: a bassoon LoRA** trained on my own recording (34 clips, 8.6 min). Training was local MLX: dora-rows, rank 16, LR 1e-4, 1,000 steps, 32.6 min, $0. In a blind A/B against base SA3 I picked it as the more real bassoon **20–1**, and it shows no memorization. **Limit:** the concert-hall sound of my recording is baked in.
- **Fix 2: the Cutdown Machine.** It turns a :60 into :30/:15/:06, cutting on bar lines and using SA3 inpainting for real endings, then matches loudness to spec. Blind against a one-bar fade-out it won **6–0** (4 ties). A downbeat-aware v2 was a draw against v1.
- **A retracted finding.** My "top-end dropout" detector flagged about half of SA3's renders. A human-record control and a blind ABX showed it was the groove, so I retracted it. `fixer/VERDICT.md` has the details.

Every ear result is **one listener** (me), with small n. Blind tests were scored from answer files that are included.

## Where things are
| Folder | What's in it |
|---|---|
| `site/` | The write-up page and its audio clips |
| `audit/` | Briefs, metrics (`METRICS.md`, `metrics.csv`), confirmed and not-confirmed findings (`FINDINGS.md`), ear notes, render sidecars (prompt, seed, steps, CFG), listening-session and clipping-ABX apps |
| `cutdown/` | The Cutdown Machine (`cutdown.py`), the scoring, the blind A/B apps and answers, and `RESULTS.md` |
| `experiments/` | `LOG.md` (every LoRA run, decision and result), run configs, eval manifest, memorization check |
| `eval/` | LoRA eval criteria (written before any render) and fixed prompts and seeds |
| `data/` | `VOCAB.md` (caption vocabulary) and `PROVENANCE.md` (ownership of every training file). The raw audio is not included |
| `scripts/` | Audit runner, analysis, slicing, caption drafting and review, LoRA eval render, memorization check, A/B apps |
| `fixer/` | The retracted detector, the ear-test apps and answers, and `VERDICT.md` |

## Notes
- **Human reference tracks** are anonymized as `human_ref_A`–`I`. They're commercial or client productions used only as a local measurement control. They were never trained on and are not included.
- **Audio:** WAV renders and the bassoon recording are not in the repo. The page has the clips that matter.
- **Running it:** the scripts expect SA3's official MLX runtime (`stabilityai/stable-audio-3`), set up as in `experiments/INFERENCE_ENV.md`, and a Python env with librosa, soundfile and pyloudnorm. madmom is optional, for downbeats.
