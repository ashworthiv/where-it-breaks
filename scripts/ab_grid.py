#!/usr/bin/env python3
"""Build an HTML A/B page: base vs one or more LoRA runs, side by side, per prompt × seed.

- Reads eval outputs named <run>_<promptid>_s<seed>.wav (from eval_lora.py).
- One row per prompt × seed; one column per run. Players use relative paths, so open the HTML from disk.
- --blind shuffles the column order per row and hides run names until you press "Reveal".
- Ratings (1–5) + notes save in the browser (localStorage); "Export" downloads them as JSON
  for experiments/LOG.md.

Usage:
  python scripts/ab_grid.py experiments/evals/bassoon/base experiments/evals/bassoon/bsn_r16 --out experiments/ab_bsn_r16.html
  python scripts/ab_grid.py <dirs...> --out x.html --blind
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
from pathlib import Path

PAT = re.compile(r"^(?P<run>.+)_(?P<pid>[a-z]\d+)_s(?P<seed>\d+)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="eval run folders; the first is the reference (base)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--title", default="Base vs LoRA")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    runs, cells, prompts = [], {}, {}
    for d in map(Path, args.dirs):
        for w in sorted(d.glob("*.wav")):
            m = PAT.match(w.stem)
            if not m:
                continue
            run = m["run"]
            if run not in runs:
                runs.append(run)
            key = (m["pid"], int(m["seed"]))
            cells.setdefault(key, {})[run] = os.path.relpath(w.resolve(), out.parent)
            side = w.with_suffix(".json")
            if side.exists() and m["pid"] not in prompts:
                prompts[m["pid"]] = json.loads(side.read_text()).get("prompt", "")
    rng = random.Random(1234)
    rows = []
    for (pid, seed) in sorted(cells):
        order = list(runs)
        if args.blind:
            rng.shuffle(order)
        tds = []
        for i, run in enumerate(order):
            src = cells[(pid, seed)].get(run)
            label = chr(65 + i)
            rid = f"{pid}_s{seed}_{run}"
            player = f'<audio controls preload="none" src="{html.escape(src)}"></audio>' if src else "<em>missing</em>"
            tds.append(
                f'<td><div class="lab"><b>{label}</b> <span class="run" data-run="{html.escape(run)}">'
                f'{"" if args.blind else html.escape(run)}</span></div>{player}'
                f'<div><select data-id="{rid}" class="rate"><option value="">rate</option>'
                + "".join(f"<option>{k}</option>" for k in range(1, 6)) +
                f'</select> <input data-id="{rid}" class="note" placeholder="ear notes"></div></td>')
        rows.append(f'<tr><th><code>{pid}</code> seed {seed}<div class="p">{html.escape(prompts.get(pid, ""))}</div></th>{"".join(tds)}</tr>')
    head = "".join(f"<th>{'?' if args.blind else html.escape(r)}</th>" for r in runs)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(args.title)}</title>
<style>
body{{font:14px -apple-system,system-ui,sans-serif;margin:24px;color:#111}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ddd;padding:8px;vertical-align:top;text-align:left}}
th .p{{font-weight:normal;color:#555;max-width:340px;font-size:12px;margin-top:4px}}
audio{{width:260px}} .note{{width:200px}} .lab{{margin-bottom:4px}} .run{{color:#06c}}
button{{margin-right:8px}}
</style></head><body>
<h1>{html.escape(args.title)}</h1>
<p>Runs: {', '.join(html.escape(r) for r in runs) if not args.blind else len(runs)} · {'BLIND (column order shuffled per row)' if args.blind else 'labelled'} ·
Ratings save in this browser. <button onclick="reveal()">Reveal</button><button onclick="exp()">Export ratings JSON</button></p>
<table><tr><th>prompt / seed</th>{head if not args.blind else ''.join(f'<th>{chr(65+i)}</th>' for i in range(len(runs)))}</tr>
{''.join(rows)}</table>
<script>
const K='abgrid:'+document.title;
const st=JSON.parse(localStorage.getItem(K)||'{{}}');
document.querySelectorAll('.rate,.note').forEach(el=>{{
  const k=el.dataset.id+(el.classList.contains('rate')?':r':':n'); if(st[k]) el.value=st[k];
  el.addEventListener('change',()=>{{st[k]=el.value;localStorage.setItem(K,JSON.stringify(st));}});
}});
function reveal(){{document.querySelectorAll('.run').forEach(s=>s.textContent=s.dataset.run);}}
function exp(){{const b=new Blob([JSON.stringify(st,null,2)],{{type:'application/json'}});
const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='ratings.json';a.click();}}
</script></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(f"wrote {out}: {len(rows)} rows × {len(runs)} runs")


if __name__ == "__main__":
    main()
