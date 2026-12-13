#!/usr/bin/env python3
"""Blind listening page for the bassoon LoRA: base vs LoRA preference test, or a checkpoint picker.

Preference mode (default): every test prompt x seed from the manifest is one trial: the base render and the
LoRA render, loudness-matched, sides shuffled per trial, trial order shuffled. Two practice trials first
(practice seed, not scored, never revealed). Three questions per trial + an optional note. At the end:
tally with two-sided exact sign tests on non-ties, split in-distribution vs held-out.

Checkpoint picker (--compare-steps): for each SELECTION seed (never the test seeds) all checkpoints side by
side, order shuffled; pick the best one and flag any that sound copied. Exploratory: it chooses a checkpoint,
it doesn't prove anything. Confirm the choice with the preference test.

Safety / blinding: binds 127.0.0.1 only; serves only the audio files listed in the trial key, by trial number
and slot; the key file is never served; answers are saved after every trial; the tally only opens once every
scored trial is answered. The random seed comes from the OS, and the key is saved so a restart resumes.

Usage (project venv):
  .venv/bin/python scripts/lora_ab_app.py                       # base vs the latest checkpoint
  .venv/bin/python scripts/lora_ab_app.py --lora step0500       # base vs a specific checkpoint
  .venv/bin/python scripts/lora_ab_app.py --compare-steps       # picker across all checkpoints
  .venv/bin/python scripts/lora_ab_app.py --compare-steps step0250,step0500,step0750,step1000
  .venv/bin/python scripts/lora_ab_app.py --lora step0500 --confirm  # second A/B on fresh confirm seeds
Then open http://127.0.0.1:8782 . The end screen shows totals only; per-trial (unblinded) rows go to the result file.
Files: <root>/ab/<session>_key_do_not_open.json, <session>_answers.json, <session>_result.{txt,json}
"""
from __future__ import annotations

import argparse
import json
import random
import re
import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = (("in_distribution", "In-distribution (close to the training captions)"),
          ("held_out", "Held-out (things NOT in the training data)"),
          (None, "All test trials"))


def sign_p(k: int, n: int):
    """Two-sided exact binomial sign test vs 50/50 (ties already removed)."""
    if n == 0:
        return None
    tail = sum(comb(n, j) for j in range(max(k, n - k), n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fmt_p(p):
    return "  n/a" if p is None else f"{p:.3f}"


class Session:
    def __init__(self, root: Path, mode: str, tags: list[str], confirm: bool = False):
        self.root, self.mode, self.tags, self.confirm = root, mode, tags, confirm
        self.test_kind = "confirm" if confirm else "test"
        man = json.loads((root / "manifest.json").read_text())
        self.stand_in = bool(man.get("stand_in"))
        name = (f"pref_{tags[0]}" + ("_confirm" if confirm else "")) if mode == "pref" else "steps_" + "-".join(tags)
        d = root / "ab"
        d.mkdir(exist_ok=True)
        self.key_f, self.ans_f = d / f"{name}_key_do_not_open.json", d / f"{name}_answers.json"
        self.res_txt, self.res_json = d / f"{name}_result.txt", d / f"{name}_result.json"
        if self.key_f.exists():
            self.key = json.loads(self.key_f.read_text())
        else:
            seed = secrets.randbits(64)
            self.key = dict(mode=mode, tags=tags, seed=seed, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                            stand_in=self.stand_in, trials=self.build(man, random.Random(seed)))
            self.key_f.write_text(json.dumps(self.key, indent=1))
        self.trials = self.key["trials"]
        for t in self.trials:  # every served file must sit inside the eval root
            for f in t["files"]:
                p = (root / f).resolve()
                if not p.is_relative_to(root) or not p.is_file():
                    sys.exit(f"missing or out-of-root audio in key: {f}")

    def build(self, man, rnd):
        R = {(r["tag"], r["pid"], r["seed"]): r for r in man["renders"]}
        trials, missing = [], []
        if self.mode == "pref":
            lora = self.tags[0]
            base = [r for r in man["renders"] if r["tag"] == "base" and r["kind"] in ("practice", self.test_kind)]
            practice = [r for r in base if r["kind"] == "practice"]
            test = [r for r in base if r["kind"] == self.test_kind]
            rnd.shuffle(test)
            for b in practice + test:
                l = R.get((lora, b["pid"], b["seed"]))
                if not l:
                    missing.append(f"{lora}/{b['pid']}_s{b['seed']}")
                    continue
                sides = ["base", "lora"]
                rnd.shuffle(sides)
                files = {"base": b["matched"], "lora": l["matched"]}
                trials.append(dict(practice=b["kind"] == "practice", pid=b["pid"], seed=b["seed"], group=b["group"],
                                   prompt=b["prompt"], sides=sides, files=[files[s] for s in sides]))
        else:
            sel = sorted({(r["pid"], r["seed"]) for r in man["renders"] if r["kind"] == "selection"})
            rnd.shuffle(sel)
            for pid, seed in sel:
                rows = [R.get((t, pid, seed)) for t in self.tags]
                if not all(rows):
                    missing += [f"{t}/{pid}_s{seed}" for t, r in zip(self.tags, rows) if not r]
                    continue
                order = list(range(len(self.tags)))
                rnd.shuffle(order)
                trials.append(dict(practice=False, pid=pid, seed=seed, group=rows[0]["group"], prompt=rows[0]["prompt"],
                                   sides=[self.tags[k] for k in order], files=[rows[k]["matched"] for k in order]))
        if missing:
            sys.exit("missing renders (run lora_eval_render.py first):\n  " + "\n  ".join(missing))
        if not [t for t in trials if not t["practice"]]:
            sys.exit("no scored trials")
        for i, t in enumerate(trials):
            t["i"] = i
        return trials

    def answers(self):
        return json.loads(self.ans_f.read_text()) if self.ans_f.exists() else {}

    def save_answer(self, d):
        i = int(d["i"])
        if not 0 <= i < len(self.trials):
            raise ValueError("bad trial")
        n = len(self.trials[i]["files"])
        if self.mode == "pref":
            ok = {"1", "2", "tie"}
            a = dict(real=d["real"], prompt=d["prompt"], copy=d["copy"], note=str(d.get("note", ""))[:2000])
            if a["real"] not in ok or a["prompt"] not in ok or a["copy"] not in {"1", "2", "neither"}:
                raise ValueError("bad answer")
        else:
            best = int(d["best"])
            copy = sorted({int(x) for x in d.get("copy", [])})
            if not 1 <= best <= n or any(not 1 <= c <= n for c in copy):
                raise ValueError("bad answer")
            a = dict(best=best, copy=copy, note=str(d.get("note", ""))[:2000])
        a["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
        all_a = self.answers()
        all_a[str(i)] = a
        tmp = self.ans_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_a, indent=1))
        tmp.replace(self.ans_f)

    def scored(self):
        return [t for t in self.trials if not t["practice"]]

    def tally(self):
        a = self.answers()
        sc = self.scored()
        done = [t for t in sc if str(t["i"]) in a]
        if len(done) < len(sc):
            return None, f"Finish every trial first ({len(done)}/{len(sc)} answered)."
        L = []
        if self.stand_in:
            L.append("!! STAND-IN TEST DATA: not real renders. These numbers mean nothing.\n")
        res = dict(mode=self.mode, tags=self.tags, stand_in=self.stand_in, n_trials=len(sc), created=time.strftime("%Y-%m-%d %H:%M:%S"))
        if self.mode == "pref":
            L += [f"Blind A/B: base vs LoRA {self.tags[0]}   ({len(sc)} trials on {self.test_kind} seeds; sides shuffled per trial)",
                  "p = two-sided exact sign test on non-ties (ties = 'can't tell', left out). Chance = 50/50.", ""]
            res["groups"] = {}
            for g, label in GROUPS:
                ts = [t for t in sc if g is None or t["group"] == g]
                if not ts:
                    continue
                L.append(f"{label}: {len(ts)} trials")
                gr = {}
                for q, qlabel in (("real", "More like a real bassoon"), ("prompt", "Fits the prompt better")):
                    w = {"lora": 0, "base": 0, "tie": 0}
                    for t in ts:
                        v = a[str(t["i"])][q]
                        w["tie" if v == "tie" else t["sides"][int(v) - 1]] += 1
                    n = w["lora"] + w["base"]
                    p = sign_p(w["lora"], n)
                    gr[q] = dict(w, n_non_tie=n, p_two_sided=p)
                    L.append(f"  {qlabel:26} LoRA {w['lora']:2}  base {w['base']:2}  can't tell {w['tie']:2}   p = {fmt_p(p)}")
                c = {"lora": 0, "base": 0, "neither": 0}
                for t in ts:
                    v = a[str(t["i"])]["copy"]
                    c["neither" if v == "neither" else t["sides"][int(v) - 1]] += 1
                gr["copy"] = c
                L.append(f"  {'Sounds copied':26} LoRA {c['lora']:2}  base {c['base']:2}  neither {c['neither']:2}")
                L.append("")
                res["groups"][g or "all"] = gr
            L.append("Per trial (unblinded):")
            rows = []
            for t in sorted(sc, key=lambda t: (t["pid"], t["seed"])):
                r = a[str(t["i"])]
                m = lambda v: v if v in ("tie", "neither") else t["sides"][int(v) - 1]
                rows.append(dict(pid=t["pid"], seed=t["seed"], group=t["group"], real=m(r["real"]), prompt=m(r["prompt"]),
                                 copy=m(r["copy"]), note=r.get("note", "")))
                L.append(f"  {t['pid']} s{t['seed']:<3} {t['group']:16} real: {m(r['real']):5} prompt: {m(r['prompt']):5} "
                         f"copied: {m(r['copy']):7} {r.get('note', '')}")
            res["trials"] = rows
        else:
            L += [f"Checkpoint picker: {', '.join(self.tags)}   ({len(sc)} trials on selection seeds, order shuffled)",
                  "Exploratory. Use it to choose a checkpoint, then confirm with the preference test.", ""]
            res["groups"] = {}
            for g, label in GROUPS:
                ts = [t for t in sc if g is None or t["group"] == g]
                if not ts:
                    continue
                best = {k: 0 for k in self.tags}
                cp = {k: 0 for k in self.tags}
                for t in ts:
                    r = a[str(t["i"])]
                    best[t["sides"][r["best"] - 1]] += 1
                    for c in r["copy"]:
                        cp[t["sides"][c - 1]] += 1
                res["groups"][g or "all"] = dict(best=best, copied=cp)
                L.append(f"{label}: {len(ts)} trials")
                L += [f"  {k:14} picked best {best[k]:2}   flagged as copied {cp[k]:2}" for k in self.tags]
                L.append("")
            L.append("Per trial (unblinded):")
            rows = []
            for t in sorted(sc, key=lambda t: (t["pid"], t["seed"])):
                r = a[str(t["i"])]
                rows.append(dict(pid=t["pid"], seed=t["seed"], best=t["sides"][r["best"] - 1],
                                 copied=[t["sides"][c - 1] for c in r["copy"]], note=r.get("note", "")))
                L.append(f"  {t['pid']} s{t['seed']:<3} best: {rows[-1]['best']:12} copied: {','.join(rows[-1]['copied']) or '-':24} {r.get('note', '')}")
            res["trials"] = rows
        txt = "\n".join(L)
        self.res_txt.write_text(txt + "\n")
        self.res_json.write_text(json.dumps(res, indent=1))
        # the screen shows only the totals: per-trial identities stay in the file, so a later session
        # (picker, confirm A/B) isn't primed by knowing which exact clip was which
        cut = txt.index("Per trial (unblinded):")
        return res, txt[:cut] + f"Per-trial details (unblinded) saved to {self.res_txt}"


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Bassoon LoRA blind test</title><style>
body{font:18px/1.45 -apple-system,system-ui,sans-serif;background:#111;color:#eee;max-width:800px;margin:32px auto;padding:0 20px}
h1{font-size:22px;margin:0 0 8px} .sub{color:#aaa} .q{margin:18px 0 6px}
button{font:inherit;padding:11px 18px;margin:4px;border-radius:8px;border:1px solid #444;background:#222;color:#eee;cursor:pointer}
button.on{background:#3b82f6;border-color:#3b82f6} button.play.on{background:#16a34a;border-color:#16a34a}
.prompt{background:#1a1a1a;border-left:3px solid #3b82f6;padding:10px 14px;border-radius:6px;font-family:ui-monospace,Menlo,monospace;font-size:15px}
input{font:inherit;width:100%;padding:10px;background:#222;color:#eee;border:1px solid #444;border-radius:8px;box-sizing:border-box}
.bar{height:6px;background:#333;border-radius:3px;margin:8px 0 14px}.bar i{display:block;height:100%;background:#3b82f6;border-radius:3px}
.box{background:#1a1a1a;padding:14px 18px;border-radius:8px;color:#ccc} .warn{background:#7f1d1d;color:#fff;padding:10px 14px;border-radius:8px;margin-bottom:14px}
pre{white-space:pre-wrap;background:#1a1a1a;padding:16px;border-radius:8px;font-size:14px} #time{color:#aaa;font-variant-numeric:tabular-nums;margin-left:8px}
</style></head><body><div id="warn"></div><div id="app"></div><script>
let S={},T=[],ans={},i=0,cur={},au=new Audio(),playing=0;const $=s=>document.querySelector(s);
async function init(){S=await(await fetch('/state')).json();T=S.trials;ans=S.answers;
 if(S.stand_in)$('#warn').innerHTML='<div class="warn">STAND-IN TEST DATA: these are not real LoRA renders. Pipeline test only.</div>';
 i=T.findIndex(t=>!ans[t.i]);if(i<0)i=T.length;i===0?intro():render()}
function intro(){const pref=S.mode=='pref';$('#app').innerHTML=pref?`<h1>Bassoon LoRA: blind A/B</h1><div class="box">
<p>Each trial is two 20-second clips made from the same prompt and seed: one from the base model, one with the LoRA. Which is which is hidden, and the sides are shuffled every trial.</p>
<p>Both clips are set to the same loudness, so louder is never a clue. Headphones, one fixed volume for the whole test.</p>
<p>Three questions per trial. <b>Can't tell</b> is a real answer, use it whenever it's true. The note is optional.</p>
<p>The first 2 trials are practice and don't count. You can go back, and answers save as you go, so you can stop and come back.</p>
<p>Keys: <b>1</b>/<b>2</b> play, <b>s</b> switch to the other clip at the same moment, <b>space</b> stop, <b>Enter</b> next.</p></div><button onclick="render()">Start →</button>`
:`<h1>Checkpoint picker</h1><div class="box"><p>Each trial: the same prompt and seed from ${S.n_slots} different training checkpoints, order shuffled. Pick the one you'd keep, and flag any that sound like they're copying a recording note-for-note.</p>
<p>These seeds are not used in the A/B test. Same loudness for all. Keys: number keys play, <b>space</b> stop, <b>Enter</b> next.</p></div><button onclick="render()">Start →</button>`}
function render(){if(i>=T.length)return finish();const t=T[i],n=t.n,pref=S.mode=='pref';
 const nprac=T.filter(x=>x.practice).length,nsc=T.length-nprac;
 cur=Object.assign(pref?{real:'',prompt:'',copy:'',note:''}:{best:0,copy:null,note:''},ans[t.i]||{});
 if(!pref&&ans[t.i])cur.copy=ans[t.i].copy;
 const plays=[...Array(n)].map((_,k)=>`<button class="play" data-p="${k+1}">▶ ${k+1}</button>`).join('');
 $('#app').innerHTML=`<h1>${t.practice?`Practice ${i+1} of ${nprac} <span class="sub">(not counted)</span>`:`Trial ${i+1-nprac} of ${nsc}`}</h1>
 <div class="bar"><i style="width:${100*i/T.length}%"></i></div>
 <div class="q">Prompt</div><div class="prompt">${esc(t.prompt)}</div>
 <div class="q">${plays}<button id="sw">⇄ switch</button><button id="stop">■ stop</button><span id="time"></span></div>`+
 (pref?`<div class="q">Which sounds more like a real bassoon?</div>${btns('real',['1','2','tie'],['1','2',"Can't tell"])}
 <div class="q">Which fits the prompt better?</div>${btns('prompt',['1','2','tie'],['1','2',"Can't tell"])}
 <div class="q">Does either sound like it's copying a recording note-for-note?</div>${btns('copy',['1','2','neither'],['1','2','Neither'])}`
 :`<div class="q">Which would you keep?</div>${btns('best',[...Array(n)].map((_,k)=>String(k+1)),[...Array(n)].map((_,k)=>String(k+1)))}
 <div class="q">Any copying a recording note-for-note? (pick all that apply)</div>${[...Array(n)].map((_,k)=>`<button data-c="${k+1}">${k+1}</button>`).join('')}<button data-c="none">None</button>`)+
 `<div class="q">Note (optional)</div><input id="note"><div id="fb" class="sub"></div>
 <div style="margin-top:14px"><button id="back">← Back</button><button id="next">Next →</button></div>`;
 $('#note').value=cur.note||'';
 document.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>play(+b.dataset.p,false));
 $('#sw').onclick=()=>play(playing?(playing%n)+1:1,true);$('#stop').onclick=stop;
 document.querySelectorAll('[data-q]').forEach(b=>b.onclick=()=>{cur[b.dataset.q]=pref?b.dataset.v:+b.dataset.v;mark()});
 document.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>{const v=b.dataset.c;if(v=='none')cur.copy=[];else{const s=new Set(cur.copy||[]);s.has(+v)?s.delete(+v):s.add(+v);cur.copy=[...s].sort()}mark()});
 $('#next').onclick=next;$('#back').onclick=()=>{if(i>0){stop();i--;render()}};mark()}
function btns(q,vals,labels){return vals.map((v,k)=>`<button data-q="${q}" data-v="${v}">${labels[k]}</button>`).join('')}
function esc(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function play(k,keep){const pos=keep&&playing?au.currentTime:0;au.pause();playing=k;au.src=`/a/${T[i].i}/${k}`;
 au.onloadedmetadata=()=>{au.currentTime=Math.min(pos,Math.max(0,au.duration-0.05));au.play().catch(()=>{})};au.load();mark()}
function stop(){au.pause();playing=0;mark()}
au.ontimeupdate=()=>{const e=$('#time');if(e)e.textContent=playing?`clip ${playing}  ${au.currentTime.toFixed(1)} s`:''};
au.onended=()=>{playing=0;mark()};
function mark(){document.querySelectorAll('[data-p]').forEach(b=>b.classList.toggle('on',+b.dataset.p==playing));
 document.querySelectorAll('[data-q]').forEach(b=>b.classList.toggle('on',String(cur[b.dataset.q])==b.dataset.v));
 document.querySelectorAll('[data-c]').forEach(b=>b.classList.toggle('on',cur.copy!=null&&(b.dataset.c=='none'?cur.copy.length==0:cur.copy.includes(+b.dataset.c))))}
async function next(){const pref=S.mode=='pref';
 if(pref&&(!cur.real||!cur.prompt||!cur.copy)){$('#fb').textContent='Answer all three questions first.';return}
 if(!pref&&(!cur.best||cur.copy==null)){$('#fb').textContent='Pick one to keep, and flag copies (or None).';return}
 cur.note=$('#note').value;const r=await fetch('/answer',{method:'POST',body:JSON.stringify({i:T[i].i,...cur})});
 if(!r.ok){$('#fb').textContent='Save failed: '+await r.text();return}
 ans[T[i].i]=Object.assign({},cur);stop();i++;render()}
async function finish(){stop();const r=await fetch('/score');$('#app').innerHTML='<h1>Done</h1><pre>'+esc(await r.text())+'</pre>'+(r.ok?'':'<button onclick="i=0;render()">Back to the first trial</button>')}
document.addEventListener('keydown',e=>{if(e.target.tagName=='INPUT'||!T[i])return;const k=e.key.toLowerCase();
 if(/^[1-9]$/.test(k)&&+k<=T[i].n)play(+k,false);else if(k=='s')$('#sw').click();else if(k==' '){e.preventDefault();stop()}else if(k=='enter')next()});
init();
</script></body></html>"""


def make_handler(S: Session):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="text/plain; charset=utf-8", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/state":
                tr = [dict(i=t["i"], practice=t["practice"], prompt=t["prompt"], n=len(t["files"])) for t in S.trials]
                return self.send(200, json.dumps(dict(mode=S.mode, stand_in=S.stand_in, n_slots=len(S.trials[0]["files"]),
                                                      trials=tr, answers=S.answers())).encode(), "application/json")
            m = re.fullmatch(r"/a/(\d+)/(\d+)", self.path)
            if m:
                i, k = int(m.group(1)), int(m.group(2))
                if i < len(S.trials) and 1 <= k <= len(S.trials[i]["files"]):
                    data = (S.root / S.trials[i]["files"][k - 1]).read_bytes()
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):  # Safari needs byte ranges for <audio>
                        a, _, b = rng[6:].partition("-")
                        a = int(a or 0)
                        b = min(int(b) if b else len(data) - 1, len(data) - 1)
                        return self.send(206, data[a:b + 1], "audio/wav",
                                         {"Content-Range": f"bytes {a}-{b}/{len(data)}", "Accept-Ranges": "bytes"})
                    return self.send(200, data, "audio/wav", {"Accept-Ranges": "bytes"})
            if self.path == "/score":
                res, txt = S.tally()
                return self.send(200 if res else 409, txt.encode())
            self.send(404, b"not found")

        def do_POST(self):
            if self.path != "/answer":
                return self.send(404, b"")
            try:
                S.save_answer(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            except (ValueError, KeyError, TypeError) as e:
                return self.send(400, f"bad answer: {e}".encode())
            self.send(200, b"ok")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "experiments/evals/bassoon_lora"), help="eval root with manifest.json")
    ap.add_argument("--lora", help="checkpoint tag for the preference test (default: highest step)")
    ap.add_argument("--compare-steps", nargs="?", const="all", metavar="TAGS",
                    help="checkpoint picker; comma-separated tags (default: every checkpoint in the manifest)")
    ap.add_argument("--confirm", action="store_true",
                    help="preference test on the fresh confirm_seeds (for a checkpoint chosen with the picker)")
    ap.add_argument("--port", type=int, default=8782)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    man = json.loads((root / "manifest.json").read_text())
    loras = [t for t in man["tags"] if t != "base"]
    if not loras:
        sys.exit("no LoRA renders in the manifest")
    if a.compare_steps:
        tags = loras if a.compare_steps == "all" else a.compare_steps.split(",")
        if len(tags) < 2 or any(t not in man["tags"] for t in tags):
            sys.exit(f"need 2+ tags from {man['tags']}")
        S = Session(root, "steps", tags)
    else:
        tag = a.lora or sorted(loras)[-1]
        if tag not in loras:
            sys.exit(f"unknown tag {tag}; have {loras}")
        S = Session(root, "pref", [tag], confirm=a.confirm)
    sc = len(S.scored())
    print(f"{'checkpoint picker ' + ','.join(S.tags) if S.mode == 'steps' else 'blind A/B: base vs ' + S.tags[0]}: "
          f"{sc} scored + {len(S.trials) - sc} practice trials; answers -> {S.ans_f}")
    if S.stand_in:
        print("!! STAND-IN TEST DATA")
    print(f"open http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(S)).serve_forever()


if __name__ == "__main__":
    main()
