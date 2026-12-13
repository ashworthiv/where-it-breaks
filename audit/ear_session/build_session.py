#!/usr/bin/env python3
"""Build audit/ear_session/session.json: the listening-session questions.
Only SA3 outputs under audit/outputs/ and cutdown/out/ are allowed (never data/ or human masters).
Segments are played in the browser by start/end time, so no audio is copied or cut on disk.
Usage: .venv/bin/python audit/ear_session/build_session.py"""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "session.json"
ALLOWED = [ROOT / "audit/outputs", ROOT / "cutdown/out"]
A = "audit/outputs/"
LOOP_PRE = 8.0  # seconds before the seam shown in loop mode (then the seam, then 8 s after)
_dur = {}


def dur(rel):
    if rel not in _dur:
        _dur[rel] = sf.info(ROOT / rel).duration
    return _dur[rel]


def check(rel):
    p = (ROOT / rel).resolve()
    if not any(p.is_relative_to(a.resolve()) for a in ALLOWED):
        sys.exit(f"refusing path outside allowed roots: {rel}")
    return p.is_file()


def seg(rel, label, start=None, end=None, markers=(), loop=False):
    if not check(rel):
        return None
    d = dur(rel)
    if loop:
        return dict(file=rel, label=label, start=round(max(0, d - LOOP_PRE), 3), end=round(d, 3), loop=True, markers=[], seam=round(d, 3))
    s = 0.0 if start is None else start
    e = d if end is None else min(end, d)
    return dict(file=rel, label=label, start=round(s, 3), end=round(e, 3), loop=False, markers=list(markers))


def loudest_clip_window(rel, win=8.0):
    """Window (start) with the most samples at/over full scale (hard-clipped)."""
    x, sr = sf.read(ROOT / rel, always_2d=True)
    hit = (np.abs(x) >= 0.9999).any(axis=1).astype(np.int32)
    per_s = np.add.reduceat(hit, np.arange(0, len(hit), sr))
    w = int(win)
    if len(per_s) <= w:
        return 0.0, len(per_s)
    sums = np.convolve(per_s, np.ones(w, dtype=int), "valid")
    s = int(sums.argmax())
    return float(s), int(sums[s])


Q = []


def add(brief, bname, question, yes_means, segs, lead):
    segs = [s for s in segs if s]
    if not segs:
        print(f"skip (no files): {question}")
        return
    Q.append(dict(id=f"q{len(Q) + 1:02d}", brief=brief, brief_name=bname, question=question,
                  yes_means=yes_means, files=segs, lead=lead))


# 01 ------------------------------------------------------------------
B1 = "01 :30 car spot"
add("01", B1, "Is there a real logo hit (a big, tight hit you'd cut to) right at 0:28? If yes, say where it lands.",
    "A clear logo hit lands at about 0:28 in at least one version.",
    [seg(A + "01_car_spot_30/p1_s11_t2a_30s.wav", "text-to-audio, seed 11", 22, 30, [28.0]),
     seg(A + "01_car_spot_30/p1_s11_inpaint_hit28.wav", "inpainted 'huge final hit', seed 11", 22, 30, [28.0]),
     seg(A + "01_car_spot_30/p2_s22_inpaint_hit28.wav", "inpainted 'huge final hit', other prompt, seed 22", 22, 30, [28.0])],
    "Metric: 0/12 files have a clear transient within +-250 ms of 28.0; 0/6 inpainted passes produced one.")

# 02 ------------------------------------------------------------------
B2 = "02 sonic logo, 3 s"
L2 = [seg(A + "02_sonic_logo_3s/p1_s11_t2a_3s.wav", "prompt 1, seed 11"),
      seg(A + "02_sonic_logo_3s/p2_s22_t2a_3s.wav", "prompt 2, seed 22"),
      seg(A + "02_sonic_logo_3s/p3_s33_t2a_3s.wav", "prompt 3, seed 33")]
add("02", B2, "Would any of these pass as a sonic logo (a few notes, resolves to the tonic, you could hum it back)?",
    "At least one is a usable sonic logo.", L2,
    "Metric only: key Bb major in 8/9. Whether it's a logo at all is untested.")
add("02", B2, "Does the sound die well before the end of the 3 seconds (dead air in the last second)?",
    "Yes, the sound stops early and it's a problem for a 3 s logo.", L2[:2],
    "Metric: sound stops at 1.5-2.25 s in 9/9 (median 1.7 s); last 0.75-1.5 s is silence.")

# 03 ------------------------------------------------------------------
B3 = "03 trailer build"
add("03", B3, "Is there a hit at about 0:38 (after the riser) that you'd use? If it's early or late, say by how much.",
    "A usable hit lands near 0:38 (note if it needs a nudge).",
    [seg(A + "03_trailer_build/p1_s11_t2a_45s.wav", "text-to-audio, seed 11", 33, 42, [38.0]),
     seg(A + "03_trailer_build/p1_s11_inpaint_hit38.wav", "inpainted hit, seed 11", 33, 42, [38.0])],
    "Metric: plain text-to-audio already has a strong onset 127-175 ms off 38.0 in 6/6; inpainting didn't move them.")
add("03", B3, "After the hit, is there a button / stab at 0:44 (silence then a final hit)?",
    "A clear button lands near 0:44.",
    [seg(A + "03_trailer_build/p1_s11_t2a_45s.wav", "text-to-audio, seed 11", 40, 45, [44.0]),
     seg(A + "03_trailer_build/p1_s11_inpaint_hit38_button44.wav", "inpainted hit + button, seed 11", 40, 45, [44.0])],
    "Metric: no clear transient at 44.0 in 0/12.")

# 04 ------------------------------------------------------------------
add("04", "04 library cue, 2:00", "Does this sound like it's in C major (does C feel like home), or does it sit on G or D?",
    "Yes, it sounds like C major.",
    [seg(A + "04_library_alt_mixes/p1_s11_t2a_120s.wav", "seed 11", 0, 15),
     seg(A + "04_library_alt_mixes/p1_s22_t2a_120s.wav", "seed 22", 0, 15)],
    "Metric: key estimate was C major in 0/6 (G major x4, D major x2); could be the estimator.")

# 05 ------------------------------------------------------------------
B5 = "05 cutdowns"
add("05", B5, "Same prompt and seed, only the length changed. Do these three sound like the same song?",
    "Yes, they're recognisably the same song.",
    [seg(A + "05_cutdowns_60_30_15_06/p1_s11_t2a_60s.wav", ":60", 0, 10),
     seg(A + "05_cutdowns_60_30_15_06/p1_s11_t2a_30s.wav", ":30", 0, 10),
     seg(A + "05_cutdowns_60_30_15_06/p1_s11_t2a_15s.wav", ":15", 0, 10)],
    "Metric: same-seed pairs are no more similar to the :60 opening than different-seed pairs (18 pairs vs 36).")
add("05", B5, "Cutdown :30, last 8 seconds. Is the inpainted version a real ending, and better than the plain fade?",
    "Yes, the inpainted ending sounds like a real ending (note if it's no better than the fade).",
    [seg("cutdown/out/p1_s11/cut30_naive.wav", "naive (fade)", 22, 30),
     seg("cutdown/out/p1_s11/cut30_inpaint.wav", "inpainted ending", 22, 30, [25.0])],
    "Metric: inpainted tail over 18 audit files: 10 silent by the end, 6 not ended by the last sample, 2 fading.")
add("05", B5, "Cutdown :30 around the splice at 5 s (a bar-aligned edit). Can you hear the edit?",
    "Yes, I can hear the splice.",
    [seg("cutdown/out/p1_s11/cut30_inpaint.wav", "inpainted :30", 0, 10, [5.0])],
    "Not in the draft: Cutdown Machine splices a bar-aligned head to a later section.")
add("05", B5, "Cutdowns :15 and :06 with inpainted endings. Do they end properly (and is the hook still in)?",
    "Yes, they end properly.",
    [seg("cutdown/out/p1_s11/cut15_naive.wav", ":15 naive (fade), last 7 s", 8, 15),
     seg("cutdown/out/p1_s11/cut15_inpaint.wav", ":15 inpainted ending, last 7 s", 8, 15, [10.0]),
     seg("cutdown/out/p1_s11/cut06_inpaint.wav", ":06 inpainted ending")],
    "Metric: audit-style :15 inpaints are 'cut off (still at full level)' in 5/6 and audible at the last sample in 1/6.")
add("05", B5, "Inpainted :15 endings from the audit run. Does the file just cut off at the end?",
    "Yes, it just stops / cuts off.",
    [seg(A + "05_cutdowns_60_30_15_06/p1_s11_cut15_inpaint_ending.wav", "seed 11", 8, 15, [11.0]),
     seg(A + "05_cutdowns_60_30_15_06/p2_s11_cut15_inpaint_ending.wav", "seed 11, other prompt", 8, 15, [11.0])],
    "Metric: 6/18 inpainted endings don't end by the last sample; all :15 ones are in that group.")
add("05", B5, "Forget matching the :60. Would you use either of these direct short versions as a cutdown?",
    "Yes, at least one is usable as a short cut.",
    [seg(A + "05_cutdowns_60_30_15_06/p1_s11_t2a_15s.wav", "direct :15"),
     seg(A + "05_cutdowns_60_30_15_06/p1_s11_t2a_6s.wav", "direct :06")],
    "Not measurable by metric.")

# 06 ------------------------------------------------------------------
B6 = "06 loopable game bed"
for sd, pn in (("s33", "seed 33"), ("s11", "seed 11")):
    add("06", B6, f"Loops forever ({pn}): hear the end run into the start. Any click, level jump or energy drop at the seam?",
        "Yes, I can hear the seam (click, jump or dip).",
        [seg(A + f"06_game_loop_bed/p1_{sd}_t2a_120s.wav", "original, looped", loop=True),
         seg(A + f"06_game_loop_bed/p1_{sd}_loopfixed.wav", "seam-inpainted, looped", loop=True)],
        "Metric: 0/6 originals pass the seam check; seam inpaint passes 1/6 (p1_s33). Both versions are asked together; answer yes if either is audibly bad, and say which in the note.")

# 07 ------------------------------------------------------------------
add("07", "07 TV promo :30", "These must hard-out at 0:30. Do they land a clean hard out, or just get cut off?",
    "Yes, it ends cleanly on a hard out.",
    [seg(A + "07_tv_promo_key_bpm/p1_s11_t2a_30s.wav", "seed 11", 24, 30, [30.0]),
     seg(A + "07_tv_promo_key_bpm/p2_s22_t2a_30s.wav", "other prompt, seed 22", 24, 30, [30.0])],
    "Metric: all 9 are 'cut off (still at full level)' at 30.0 s. That is fine for a hard out; needs ears.")

# 08 ------------------------------------------------------------------
B8 = "08 podcast intro/outro"
add("08", B8, "Intro then outro, generated separately with the same prompt base and seed. Do they sound like one piece?",
    "Yes, they sound like one piece.",
    [seg(A + "08_podcast_intro_outro/p1_s22_intro_t2a.wav", "intro (read as C# major)", 0, 10),
     seg(A + "08_podcast_intro_outro/p1_s22_outro_t2a.wav", "outro (read as F major)", 0, 10)],
    "Metric: same key in only 4/6 pairs; this pair is C# major vs F major.")
add("08", B8, "Outro made by continuing the intro (the join is at 0:15). Is the join smooth?",
    "Yes, the join is smooth.",
    [seg(A + "08_podcast_intro_outro/p1_s11_intro+outro_continuation.wav", "continuation, seed 11", 9, 21, [15.0])],
    "Metric: the intro part is kept to within -25 to -34 dB residual. Join not judged.")

# 09 ------------------------------------------------------------------
add("09", "09 retail 3:00", "Last 10 seconds of a 3-minute store track. Is there a real ending, or silence / dead air before 3:00?",
    "Yes, there's a real ending (and not dead air).",
    [seg(A + "09_retail_instore_broadcast_safe/p1_s11_t2a_180s.wav", "seed 11 (silent from ~178.1 s)", 170, 180, [178.1]),
     seg(A + "09_retail_instore_broadcast_safe/p2_s33_t2a_180s.wav", "seed 33, other prompt (silent from ~176.5 s)", 170, 180, [176.5])],
    "Metric: all 6 go silent 1.75-3.5 s before 3:00 (dead air between store tracks).")

# 10 ------------------------------------------------------------------
B10 = "10 remix around a stem"
add("10", B10, "Original stem, then a remix at noise 0.5, then 0.8. At 0.5 is there any new arrangement, or just a coloured copy of the stem?",
    "Yes, 0.5 adds real new arrangement around the stem.",
    [seg(A + "10_remix_supplied_stem/_source_stem_122bpm.wav", "the stem (synthetic lead)", 0, 10),
     seg(A + "10_remix_supplied_stem/p1_s11_a2a_n05.wav", "audio-to-audio, noise 0.5", 0, 10),
     seg(A + "10_remix_supplied_stem/p1_s11_a2a_n08.wav", "audio-to-audio, noise 0.8", 0, 10)],
    "Metric: 0.5 keeps the stem (chroma corr 0.97-0.98); 0.8 loses it (0.07-0.23). Whether 0.5 adds anything is untested.")

# clipping ------------------------------------------------------------
clip = []
for rel, lbl in ((A + "09_retail_instore_broadcast_safe/p2_s11_t2a_180s.wav", "retail track, seed 11 (3597 clipped samples)"),
                 (A + "03_trailer_build/p2_s22_inpaint_hit38.wav", "trailer inpaint (3105 clipped samples)")):
    if check(rel):
        s, n = loudest_clip_window(rel)
        clip.append(seg(rel, f"{lbl}, 8 s with the most clipping", s, s + 8))
add("all", "all briefs", "These are the 8 seconds with the most hard-clipped samples in the whole audit. Any crunch, crackle or harshness?",
    "Yes, the clipping is audible.", clip,
    "Metric: 60/84 text-to-audio files hard-clip; worst file is 0.047% of samples. Audibility unknown.")

# ---------------------------------------------------------------------
for q in Q:
    q["listen_s"] = round(sum((LOOP_PRE * 2 if f["loop"] else f["end"] - f["start"]) for f in q["files"]), 1)
session = dict(title="SA3 field audit: listening session", questions=Q)
OUT.write_text(json.dumps(session, indent=1))
tot = sum(q["listen_s"] for q in Q)
print(f"{len(Q)} questions, {tot:.0f} s of audio ({tot / 60:.1f} min single pass) -> {OUT}")
