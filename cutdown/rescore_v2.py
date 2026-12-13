#!/usr/bin/env python3
"""Re-rank existing Cutdown Machine ending candidates with the v2 ending score. No new renders, CPU only.

For every run dir (has a qc.json) it:
  1. re-runs the beat analysis on the source cue: librosa (the method v1 planned with) and, if installed,
     madmom's downbeat tracker with the prompt's BPM as a tempo hint (RNN activations cached as madmom_act.npy),
     compares the two, and writes grid_check_{librosa,madmom}.wav (first 20 s + clicks, beat 1 = high click);
  2. builds each cut's beat grid in the cut's own timeline (source beats moved to where their span sits,
     continued past the body's end at the local tempo) for both analyzers;
  3. scores every delivered candidate in <cut>/candidates/ with cutdown.ending_score_v2 on both grids;
  4. picks the v2 winner (madmom grid when available, else librosa) and compares it with v1's pick.
Writes <out>/RESCORE_V2.md and <out>/rescore_v2.json.

Usage: .venv/bin/python cutdown/rescore_v2.py [cutdown/out/v1]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cutdown"))
from cutdown import (FRAME, SR, beat_positions, cut_grid, ending_score_v2,  # noqa: E402
                     madmom_activations, madmom_available, madmom_beats, pick_best)
from cutdown_plan import analyze  # noqa: E402

ON_MS = 60   # "on" a beat/downbeat = last hit within 60 ms (about a 32nd note at 96 BPM)


def compare(lb: dict, mm: dict) -> dict:
    """How well the librosa grid (v1) agrees with madmom's."""
    lbt, mbt = np.array(lb["beats"]), np.array(mm["beats"])
    lpos, mpos = beat_positions(lb), np.array(mm["beat_positions"])
    near = lambda t, ref: float(np.min(np.abs(ref - t))) if len(ref) else 9.0  # noqa: E731
    beat_agree = float(np.mean([near(t, mbt) <= 0.07 for t in lbt]))
    ldb, mdb = lbt[lpos == 1], mbt[mpos == 1]
    db_agree = float(np.mean([near(t, mdb) <= 0.07 for t in ldb]))
    # which madmom bar position librosa's downbeats fall on
    labels = []
    for t in ldb:
        k = int(np.argmin(np.abs(mbt - t)))
        if abs(mbt[k] - t) <= 0.07:
            labels.append(int(mpos[k]))
    counts = {p: labels.count(p) for p in (1, 2, 3, 4)}
    sc = sorted(mm["downbeat_phase_scores"], reverse=True)
    sl = sorted(lb["downbeat_phase_scores"], reverse=True)
    return {"tempo_librosa": lb["tempo"], "tempo_madmom": mm["tempo"],
            "beats_within_70ms": round(beat_agree, 3), "downbeats_within_70ms": round(db_agree, 3),
            "librosa_downbeats_fall_on_madmom_beat": counts,
            "confidence_librosa": round((sl[0] - sl[1]) / sl[0], 3),
            "confidence_madmom": round((sc[0] - sc[1]) / sc[0], 3),
            "madmom_meter_check_beats_per_bar": mm.get("meter_check_beats_per_bar"),
            "first_downbeat_librosa": lb["downbeats"][0], "first_downbeat_madmom": mm["downbeats"][0]}


def madmom_analysis(src: Path, y: np.ndarray, run: Path, bpm_hint: float | None) -> tuple[dict | None, dict | None]:
    """madmom grid with the prompt's BPM as a tempo hint (+ the unhinted run, for the record).
    The RNN activations are cached next to the qc.json (madmom_act.npy), so re-tracking is cheap."""
    cache = run / "madmom_act.npy"
    if cache.exists():
        act = np.load(cache)
    elif madmom_available():
        print(f"madmom: RNN on {src.name} (CPU, ~30 s)")
        act = madmom_activations(y, SR)
        np.save(cache, act)
    else:
        return None, None
    res = []
    for hint in (bpm_hint, None):
        mm = madmom_beats(None, SR, bpm_hint=hint, act=act)
        beats, pos = np.array(mm["beats"]), np.array(mm["positions"])
        res.append({"tempo": round(float(60 / np.median(np.diff(beats))), 2), "beats": mm["beats"],
                    "beat_positions": mm["positions"], "downbeats": beats[pos == 1].round(3).tolist(),
                    "downbeat_phase_scores": mm["phase_scores"], "bpm_hint": hint,
                    "meter_check_beats_per_bar": mm.get("meter_check_beats_per_bar")})
    (run / "madmom_beats.json").write_text(json.dumps(res[0]))
    return res[0], res[1]


def grid_check(y: np.ndarray, an: dict, path: Path, seconds: float = 20.0):
    """First `seconds` of the source with a click on every tracked beat (beat 1 = high click), for an ear check."""
    n = int(seconds * SR)
    x = y[:n].mean(axis=1) * 0.5
    t = np.arange(int(0.03 * SR)) / SR
    for b, p in zip(an["beats"], beat_positions(an)):
        i = int(b * SR)
        if i >= n:
            break
        f = 2000.0 if p == 1 else 1000.0
        c = 0.35 * np.sin(2 * np.pi * f * t) * np.exp(-t / 0.008)
        x[i:i + len(c)] += c[: n - i]
    sf.write(str(path), np.clip(x, -1, 1), SR, subtype="PCM_16")


def gabe_verdicts() -> dict:
    """Unblind cutdown/ab/blind_answers.json with the trial order cutdown/ab/blind_app.py used (seeded shuffle)."""
    import importlib.util
    app = ROOT / "cutdown/ab/blind_app.py"
    if not (ROOT / "cutdown/ab/blind_answers.json").exists():
        return {}
    spec = importlib.util.spec_from_file_location("blind_app", app)
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    ans = json.loads(b.ANS.read_text())
    out = {}
    for t in b.TRIALS:
        r = ans.get(str(t["i"]))
        if r:
            end = "same" if r["end"] == "same" else t[r["end"]]
            ship = r["ship"] if r["ship"] in ("both", "neither") else t[r["ship"]]
            out[t["dir"]] = {"end": end.replace("naive", "fade"), "ship": ship.replace("naive", "fade"),
                             "note": r.get("note", "")}
    return out


def fmt_where(m: dict) -> str:
    if m.get("last_hit_s") is None:
        return "no clear hit"
    return f"{m['last_hit_where']} ({m['last_hit_offset_from_nearest_beat_ms']:+.0f})"


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "cutdown/out/v1").resolve()
    runs = sorted(p.parent for p in out.glob("*/qc.json"))
    analyses, report, rows, cmp_rows = {}, {"runs": []}, [], []
    changed = total = 0
    no_db = {"librosa": [], "madmom": []}
    no_beat = {"librosa": [], "madmom": []}
    changed_lb = 0
    verdicts = gabe_verdicts()
    check_rows = []
    for run in runs:
        qc = json.loads((run / "qc.json").read_text())
        src = (ROOT / qc["src"]).resolve()
        if str(src) not in analyses:
            y, sr = sf.read(str(src), always_2d=True, dtype="float64")
            assert sr == SR
            if y.shape[1] == 1:
                y = np.repeat(y, 2, axis=1)
            lb = analyze(y, SR)
            if qc["analysis"].get("downbeat_method", "librosa") == "librosa":
                assert abs(lb["downbeats"][0] - qc["analysis"]["first_downbeat_s"]) < 1e-3, "librosa analysis drifted"
            mm, mm_free = madmom_analysis(src, y, run, qc["analysis"].get("prompt_bpm"))
            cmpd = compare(lb, mm) if mm else None
            if mm:
                cmpd["madmom_tempo_without_bpm_hint"] = mm_free["tempo"]
                grid_check(y, lb, run / "grid_check_librosa.wav")
                grid_check(y, mm, run / "grid_check_madmom.wav")
            analyses[str(src)] = (lb, mm, cmpd)
        lb, mm, cmpd = analyses[str(src)]
        if cmpd and not any(r[0] == src.name for r in cmp_rows):
            cmp_rows.append((src.name, cmpd))
        grids_src = {"librosa": (lb["beats"], beat_positions(lb))}
        if mm:
            grids_src["madmom"] = (mm["beats"], np.array(mm["beat_positions"]))
        primary = "madmom" if mm else "librosa"
        run_rep = {"run": run.name, "src": qc["src"], "primary_grid": primary, "comparison": cmpd, "cuts": []}
        for cut in qc["cuts"]:
            T = cut["length_s"]
            grids = {k: cut_grid(b, p, cut["segments"], T) for k, (b, p) in grids_src.items()}
            # where the body's end (v1's planned 'downbeat' before the ending) falls on each grid
            E = cut["body_samples"] / SR
            body_end_pos = {}
            for k, (t, p) in grids.items():
                i = int(np.argmin(np.abs(t - E)))
                off = (E - t[i]) * 1000
                body_end_pos[k] = (f"beat {int(p[i])}" if abs(off) <= ON_MS else "between beats") + f" ({off:+.0f} ms)"
            cands = []
            for c in cut["candidates"]:
                x, _ = sf.read(c["file"], always_2d=True, dtype="float64")
                A = c["inpaint_frames"][0] * FRAME
                row = {"seed": c["seed"], "mode": c["mode"], "file": c["file"], "v1": c["metrics"]["score"],
                       "v1_last_onset_s": c["metrics"]["last_onset_s"],
                       "v1_offset_ms": c["metrics"]["last_onset_offset_from_beat_ms"]}
                for k, (gt, gp) in grids.items():
                    row[f"v2_{k}"] = ending_score_v2(x, A, gt, gp, hit_s=cut["hit_s"])
                row["metrics_v2"] = row[f"v2_{primary}"]
                cands.append(row)
            v1_pick = next(r for r in cands if r["seed"] == cut["machine"]["seed"])
            v2_pick = pick_best(cands)
            v2_lb_pick = pick_best(cands, "v2_librosa")
            top = sorted(r["metrics_v2"]["score"] for r in cands)[::-1]
            tie = len(top) > 1 and top[0] - top[1] < 0.5
            ch = v2_pick["seed"] != v1_pick["seed"]
            changed += ch
            changed_lb += v2_lb_pick["seed"] != v1_pick["seed"]
            vd = verdicts.get(f"{run.name}/{T:g}s")
            if vd:
                where = {k: fmt_where(v1_pick[f"v2_{k}"]) for k in grids}
                check_rows.append(f"| {run.name} :{T:g} | {v1_pick['seed']} {v1_pick['mode']} | {where.get('librosa')} "
                                  f"| {where.get('madmom', '–')} | {vd['end']} | {vd['ship']} | {vd['note'] or ''} |")
            total += 1
            name = f"{run.name} :{T:g}"
            for k in grids:
                if not any(r[f"v2_{k}"].get("last_hit_offset_from_nearest_downbeat_ms") is not None
                           and abs(r[f"v2_{k}"]["last_hit_offset_from_nearest_downbeat_ms"]) <= ON_MS for r in cands):
                    no_db[k].append(name)
                if not any(r[f"v2_{k}"].get("last_hit_s") is not None
                           and abs(r[f"v2_{k}"]["last_hit_offset_from_nearest_beat_ms"]) <= ON_MS for r in cands):
                    no_beat[k].append(name)
            run_rep["cuts"].append({"length_s": T, "body_end_s": round(E, 3), "body_end_beat_position": body_end_pos,
                                    "v1_pick": v1_pick["seed"], "v2_pick": v2_pick["seed"],
                                    "v2_pick_librosa_grid": v2_lb_pick["seed"], "changed": ch, "v2_top_tie": tie,
                                    "candidates": [{k: v for k, v in r.items() if k != "metrics_v2"} for r in cands]})
            for r in cands:
                m = r["metrics_v2"]
                mark = ("**v2**" if r is v2_pick else "") + (" v1" if r is v1_pick else "")
                lbw = fmt_where(r["v2_librosa"])
                rows.append(f"| {run.name} | :{T:g} | {r['seed']} {r['mode']} | {mark.strip() or ''} | {r['v1']} | {m['score']:.1f} "
                            f"| {m.get('last_hit_s', '–')} | {fmt_where(m)} | {lbw} "
                            f"| {m['parts']['grid']:.2f} / {m['parts']['clean']:.2f} / {m['parts']['tail']:.2f} / {m['parts']['ring']:.2f} "
                            f"| {m.get('ring_t30_s', '–')} | {m['last300ms_vs_ending_peak_db']} |")
        report["runs"].append(run_rep)

    # ------------------------------------------------------------------ markdown
    prim = "madmom" if any(r["primary_grid"] == "madmom" for r in report["runs"]) else "librosa"
    L = ["# Rescore v2: ending selection re-ranked on existing candidates (no new renders)", "",
         "Generated by `cutdown/rescore_v2.py` (numbers also in `rescore_v2.json`). CPU only. "
         "The score is a heuristic; **how any ending sounds = NEEDS GABRIEL'S EARS.**", "",
         "## Downbeats: librosa (v1) vs madmom", "",
         "| Cue | Tempo librosa / madmom (no BPM hint) | Beats agree (±70 ms) | Downbeats agree (±70 ms) | librosa's downbeats land on madmom beat 1/2/3/4 | Confidence librosa / madmom | madmom meter (3 or 4) |",
         "|---|---|---|---|---|---|---|"]
    for name, c in cmp_rows:
        f = c["librosa_downbeats_fall_on_madmom_beat"]
        L.append(f"| {name} | {c['tempo_librosa']} / {c['tempo_madmom']} ({c['madmom_tempo_without_bpm_hint']}) | {100 * c['beats_within_70ms']:.0f}% "
                 f"| {100 * c['downbeats_within_70ms']:.0f}% | {f[1]} / {f[2]} / {f[3]} / {f[4]} "
                 f"| {c['confidence_librosa']} / {c['confidence_madmom']} | {c['madmom_meter_check_beats_per_bar']} |")
    L += ["", "Confidence = (best phase score − runner-up) / best. For madmom the phase score is its RNN's summed "
          "downbeat activation per beat-of-4 phase; both are 0–1 but not on the same scale.", "",
          "## Re-rank outcome", "",
          f"- Primary grid for v2: **{prim}**. v2 picks a different candidate than v1 in **{changed} of {total}** cuts "
          f"(on the librosa grid instead: {changed_lb} of {total}).",
          f"- Cuts with **no** candidate whose last hit is on a downbeat (±{ON_MS} ms), {prim} grid: "
          f"{len(no_db[prim])}/{total} ({', '.join(no_db[prim]) or 'none'}).",
          f"- Same on the librosa grid: {len(no_db['librosa'])}/{total} ({', '.join(no_db['librosa']) or 'none'}).",
          f"- Cuts with no candidate on **any** beat (±{ON_MS} ms), {prim} grid: {len(no_beat[prim])}/{total} "
          f"({', '.join(no_beat[prim]) or 'none'}); librosa grid: {len(no_beat['librosa'])}/{total} "
          f"({', '.join(no_beat['librosa']) or 'none'}).", ""]
    L += ["| Cue | Cut | body end on beat (librosa / madmom) | v1 pick | v2 pick | changed | v2 top tie |", "|---|---|---|---|---|---|---|"]
    for rr in report["runs"]:
        for c in rr["cuts"]:
            be = c["body_end_beat_position"]
            L.append(f"| {rr['run']} | :{c['length_s']:g} | {be.get('librosa')} / {be.get('madmom', '–')} | {c['v1_pick']} "
                     f"| {c['v2_pick']} | {'yes' if c['changed'] else 'no'} | {'yes' if c['v2_top_tie'] else 'no'} |")
    if check_rows:
        L += ["", "## Check against my blind A/B (the v1 picks I heard)", "",
              "Where the last hit of each delivered v1 machine ending falls on each grid, next to his verdict. "
              "Verdicts are from `cutdown/ab/blind_answers.json`, unblinded with the app's own seeded order.", "",
              "| Cut | v1 pick | Last hit, librosa grid | Last hit, madmom grid | Better ending | Would deliver | Note |",
              "|---|---|---|---|---|---|---|"] + check_rows
    L += ["", "## Every candidate", "",
          f"Where = the last hit's place in the bar on the {prim} grid / librosa grid (ms from the nearest beat). "
          "Parts = grid / clean / tail / ring (0–1). T30 = seconds for the last hit to fall 30 dB.", "",
          "| Cue | Cut | Seed / mode | Pick | v1 score | v2 score | Last hit (s) | Where (" + prim + ") | Where (librosa) | Parts | T30 (s) | Last 300 ms vs peak (dB) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows
    (out / "RESCORE_V2.md").write_text("\n".join(L) + "\n")
    (out / "rescore_v2.json").write_text(json.dumps(report, indent=1, default=float))
    print("\n".join(L[:40]))
    print(f"wrote {out / 'RESCORE_V2.md'}")


if __name__ == "__main__":
    main()
