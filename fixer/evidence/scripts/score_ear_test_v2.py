#!/usr/bin/env python3
"""Score ear test v2. Usage: .venv/bin/python fixer/evidence/scripts/score_ear_test_v2.py [DIR=fixer/evidence/ear_test_v2]
Reads answers.csv (clip, heard_dropout_or_gated_hats y/n, confidence 1-3, note) + KEY_do_not_open.csv.
Prints hit rates, one-sided Fisher exact p-values (R1, R2), positive-control hit rate, repeat agreement, and R0/R1/R2 verdicts.
Pass criteria are the pre-registered ones from 06_measure_measurement.md section 4 (see ANALYZE.md); rate thresholds are
scaled when actual n differs from 24/24/12/12/8.
"""
import csv, math, re, sys
from pathlib import Path
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[3]
d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "fixer/evidence/ear_test_v2"
key = {r["clip"]: r for r in csv.DictReader(open(d / "KEY_do_not_open.csv"))}
ans = {}
for r in csv.DictReader(open(d / "answers.csv")):
    v = (r.get("heard_dropout_or_gated_hats") or "").strip().lower()[:1]
    if v in ("y", "n"):
        ans[r["clip"]] = (v == "y", (r.get("confidence") or "").strip())
miss = [c for c in key if c not in ans]
if miss:
    print(f"WARNING: {len(miss)} of {len(key)} clips unanswered (need y/n): {', '.join(miss[:5])}{' ...' if len(miss) > 5 else ''}")

def tally(s):
    xs = [ans[c][0] for c, r in key.items() if r["set"] == s and c in ans]
    return sum(xs), len(xs)

def rate(h, n): return f"{h}/{n} = {h / n:.0%}" if n else "n/a"

def fisher(a, b):
    (h1, n1), (h2, n2) = a, b
    if not n1 or not n2: return float("nan")
    return fisher_exact([[h1, n1 - h1], [h2, n2 - h2]], alternative="greater")[1]

T = {s: tally(s) for s in ["SA3_F", "SA3_C", "HUM_F", "HUM_C", "P"]}
print("\nHit rates (y = 'top end drops out / gated hats')")
for s, (h, n) in T.items(): print(f"  {s:6s} {rate(h, n)}")
hi = {s: tally_hi for s, tally_hi in ((s, (sum(1 for c, r in key.items() if r['set'] == s and c in ans and ans[c][0] and ans[c][1] in ('2', '3')), T[s][1])) for s in T)}
print("  high-confidence (conf>=2) hits:", ", ".join(f"{s} {h}/{n}" for s, (h, n) in hi.items()))

# repeats
agree = tot = 0
for c, r in key.items():
    m = re.search(r"repeat_of=(\S+?)(?:;|$)", r["notes"])
    if r["set"] == "repeat" and m and c in ans and m.group(1) in ans:
        tot += 1; agree += ans[c][0] == ans[m.group(1)][0]
print(f"\nRepeat agreement: {agree}/{tot}" + (f" = {agree / tot:.0%}" if tot else ""))

hP, nP = T["P"]
r0_p = nP > 0 and hP >= math.ceil(0.75 * nP); r0_r = tot > 0 and agree >= math.ceil(0.75 * tot)
print(f"\nR0 validity: positive control {hP}/{nP} (need >= {math.ceil(0.75*nP) if nP else '?'}; spec 9/12) {'PASS' if r0_p else 'FAIL'}; "
      f"repeats {agree}/{tot} (need >= {math.ceil(0.75*tot) if tot else '?'}; spec 6/8) {'PASS' if r0_r else 'FAIL'}")
if not (r0_p and r0_r):
    print("  -> R0 failed: a hole of the claimed size is inaudible in context (or listener unreliable). Retire hf_collapse as an AUDIBLE artifact; R1/R2 are not interpretable.")

(hF, nF), (hC, nC), (hH, nH) = T["SA3_F"], T["SA3_C"], T["HUM_F"]
p1, p2 = fisher(T["SA3_F"], T["SA3_C"]), fisher(T["SA3_F"], T["HUM_F"])
r1 = nF and nC and hF / nF >= 10 / 24 and hC / nC <= 3 / 24 and p1 < 0.05
r2 = nF and nH and hF / nF >= 10 / 24 and hH / nH <= 1 / 12 and p2 < 0.05
print(f"R1 detector finds audible events: SA3-F {rate(hF, nF)} vs SA3-C {rate(hC, nC)}  one-sided Fisher p = {p1:.4f}  (spec: >=10/24 vs <=3/24, p=0.024)  {'PASS' if r1 else 'FAIL'}")
print(f"R2 SA3-specific:                  SA3-F {rate(hF, nF)} vs HUM-F {rate(hH, nH)}  one-sided Fisher p = {p2:.4f}  (spec: >=10/24 vs <=1/12, p=0.043)  {'PASS' if r2 else 'FAIL'}")
print(f"(extra) HUM-F vs HUM-C: {rate(*T['HUM_F'])} vs {rate(*T['HUM_C'])}  p = {fisher(T['HUM_F'], T['HUM_C']):.4f}")
if nH < 12: print(f"NOTE: only {nH} human-F trials (spec 12): R2 has even less power than the spec's 'large effect only' caveat.")

print("\nDecision (06 section 4.6):")
if not (r0_p and r0_r): print("  R0 failed -> see above.")
elif not r1: print("  R1 fails: no audible artifact. Publish the 'my detector was measuring the groove' story and stop building fixers.")
elif not r2: print("  R1 passes, R2 fails: dips are real but production-generic; any fix is an opt-in mix tool (03), not a repair.")
else: print("  R1 and R2 pass: real SA3 finding. Only then evaluate fixes with before/after 2AFC at n >= 16 regions.")
