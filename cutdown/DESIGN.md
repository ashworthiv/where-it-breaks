# Cutdown Machine: design

**Status (2026-12-11):** v1 runs end to end locally (`cutdown/cutdown.py`): plan, assembly, best-of-K SA3 endings, true-peak limiter and QC. Results and open problems are in `cutdown/RESULTS.md`. Nothing has been ear-checked yet.
**Scope rule (project plan):** one front end only (simple web page **or** ComfyUI). No DoRA, timeline LoRA-weight scheduling, DAW integration or native app until this works end to end.

## The job, in a music supervisor's words
"The :60 is approved. I need the :30, :15 and :06 by tomorrow. Same song, real endings, no fades, and the button has to land on the last frame."

Today a composer does this by hand in the DAW: find the downbeats, pick which bars survive, splice on the bar, then write or re-record a real ending so it doesn't fade out. A generative model can produce a :60, but a fresh :30 from the same prompt and seed is a different song (brief 05 tests this; see `audit/FINDINGS_DRAFT.md`). The Cutdown Machine keeps the approved music and only generates what an editor can't: the ending.

## Inputs
| Input | Required | Notes |
|---|---|---|
| Source cue (WAV, 44.1 kHz) | yes | usually the approved :60 (generated or human-made) |
| Target lengths | yes | default 60 / 30 / 15 / 6 s; optional frame-accurate lengths (29.97 / 25 fps) |
| Cue description | for the ending | the prompt that made it, or a short style line |
| Picture cut (video) or hit list | optional | times where hits must land (logo at 0:28, button on last frame) |
| Must-keep region | optional | "keep the hook", as a time range; otherwise found automatically |
| Loudness spec | optional | -24 LKFS (US/ATSC A/85), -23 LUFS (EBU R128), -16 (podcast), true-peak ceiling |

## Pipeline
```
cue.wav ─▶ 1 ANALYZE ─▶ 2 PLAN ─▶ 3 ASSEMBLE ─▶ 4 ENDING (SA3 inpaint) ─▶ 5 HITS (SA3 inpaint, optional) ─▶ 6 LOUDNESS ─▶ 7 QC ─▶ :30 :15 :06
```

1. **Analyze** (local, no model): tempo, beats, **downbeats**, section boundaries, per-bar energy, a "hook" estimate.
   - Prototype: librosa beat tracker. Downbeat = the beat-of-4 phase with the most low-end onset energy, with 4/4 assumed. Sections come from agglomerative clustering on beat-synchronous chroma + MFCC, snapped to downbeats.
   - Upgrade path: a dedicated downbeat model (e.g. madmom / Beat This, both open). Better still, SA3-generated cues come with the prompt's BPM, so tempo can be checked against it.
2. **Plan** (local): for target T, reserve an **ending window** (1 bar + ~1 s of ring, clamped to 2–5 s). Fill the rest with whole bars.
   - Long versions keep the head contiguously.
   - Short versions take a 1–2 bar intro plus the highest-energy bar run (the hook).
   - :06 = hook bar(s) + ending only.
   - Every splice lands on a downbeat.
3. **Assemble** (local): cut whole bars, splice with 15 ms equal-power crossfades.
4. **Ending** (SA3, $0 locally on MLX): inpaint `[body_end, T]` with the assembled body as context and the prompt "<cue description>, final ending, last chord rings out".
   - SA3 supports this directly: `inpaint_mask_start_seconds/end` (Python), `--inpaint-range` (MLX), `mask_start/mask_end` (API).
   - Generate N seeds and pick the best by QC metrics; the human picks the final one.
5. **Hits to picture** (optional): inpaint a short window starting at each hit time (e.g. 27.9–30.0 s for a logo at 28.0) with a "single big hit" prompt.
   - Fallback if inpainting can't place a transient within ±1 frame: a sample-accurate, bar-aligned edit so a downbeat lands on the hit. That means shifting the splice, not the picture.
6. **Loudness**: match the source loudness, or the delivery spec, with a **true-peak limiter**.
   - The prototype only uses gain, so it lands about 5 LU under the source once the true-peak ceiling bites. A limiter is required for real deliveries.
7. **QC** (local, `scripts/analyze.py`): exact length, tail verdict (ends vs cut off), trailing silence, true peak and LUFS vs spec, hit offset in ms, clicks at splices.

## SA3 features it uses
| Feature | Where | Why |
|---|---|---|
| Inpainting at a timestamp | ending window, hit windows | keeps everything the client approved; regenerates only the ending/hit |
| Variable-length generation | the `--seconds` of the inpaint call = target length | the model knows how long the piece is (duration conditioning) |
| Fixed seeds | ending candidates | reproducible picks, A/B between candidates |
| LoRA (fixed weights) | optional | keep the ending in the same "voice" as a LoRA-made cue |
| Audio-to-audio | not in v1 | low `init_noise_level` could smooth a splice; test later |

## Risks (and how we'd know)
| Risk | Evidence so far | Mitigation |
|---|---|---|
| Inpainted ending doesn't sound like the same song or mix | `audit/FINDINGS_DRAFT.md` brief 05 metrics; NEEDS GABRIEL'S EARS | longer context, the cue's own prompt, N seeds + metric ranking, LoRA |
| Ending window quantized to latent frames (~93 ms) | SAME latent rate ~10.76 Hz (SA3 docs) | start windows on a downbeat; trim/fade after decode |
| Hit doesn't land on the frame | brief 01/03 hit-offset metrics | bar-aligned edit fallback (step 5) |
| Downbeat detection wrong (pickups, 6/8, rubato) | prototype assumes 4/4 and a steady tempo | downbeat model; user can nudge the bar grid in the UI |
| Hook detection = "loudest bars" is wrong | heuristic | user marks the must-keep region |
| Decoder output clips (raw peaks > 1.0 are hard-clipped by the runtime) | audit: raw decoder peaks up to ~1.5 | re-normalize before limiting; ask whether the runtime should return float |
| Loudness spec missed | prototype has no limiter | true-peak limiter (e.g. pyloudnorm + a simple look-ahead limiter, or ffmpeg `loudnorm` 2-pass) |
| Medium on MLX speed | ~6–7 s per 30 s inpaint on M1 Max (`experiments/INFERENCE_ENV.md`) | fine for N=4 candidates per length |

## Prototype
`cutdown/cutdown_plan.py`: analyze → plan → naive render (+ `--inpaint` for local SA3 endings) → loudness match → `plan.json`.

```bash
.venv/bin/python cutdown/cutdown_plan.py audit/outputs/05_cutdowns_60_30_15_06/p1_s11_t2a_60s.wav \
  --targets 30,15,6 --out cutdown/out/p1_s11 --inpaint \
  --prompt "Uplifting acoustic pop, strummed acoustic guitar, claps, glockenspiel, warm bass, 96 BPM, G major, hopeful"
```
Results from the overnight run are in `cutdown/PROTOTYPE_RESULTS.md`.
