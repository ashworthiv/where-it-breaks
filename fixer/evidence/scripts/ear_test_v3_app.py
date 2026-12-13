#!/usr/bin/env python3
"""Local ABX player for ear_test_v3. Serves only t??_{A,B,X}.wav, never the key; saves answers.json as you go;
scores at the end. Usage: .venv/bin/python fixer/evidence/scripts/ear_test_v3_app.py [--port 8778]"""
import argparse, json, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT / "fixer/evidence/ear_test_v3"
ANS = DIR / "answers.json"
KEY = {k["i"]: k for k in json.loads((DIR / "KEY_do_not_open.json").read_text())}


def p_at_least(k, n):  # one-sided binomial vs chance 0.5
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def score():
    a = json.loads(ANS.read_text()) if ANS.exists() else {}
    out = ["ABX results (chance = 50%)", ""]
    for s, what in (("EASY", "big obvious dropout (setup check)"), ("SIZE", "dropout the size the detector flags"),
                    ("FLAG", "SA3 flagged dip vs same dip filled in")):
        ids = [i for i, k in KEY.items() if k["set"] == s and str(i) in a]
        ok = sum(a[str(i)]["x"] == KEY[i]["x_is"] for i in ids); n = len(ids)
        if n:
            out.append(f"{s:5} {ok}/{n} correct = {100 * ok / n:.0f}%   p = {p_at_least(ok, n):.3f}   ({what})")
    ids = [i for i, k in KEY.items() if k["set"] == "FLAG" and str(i) in a]
    pref = {"orig": 0, "edit": 0, "same": 0}
    for i in ids:
        p = a[str(i)]["pref"]
        pref["same" if p == "same" else ("orig" if p == "A" else "edit")] += 1
    out += ["", f"FLAG preference 'more like a finished record': original dip {pref['orig']}, filled-in {pref['edit']}, no difference {pref['same']}",
            "", "How to read it:",
            "- EASY should be near 100%. If not, something is wrong with the setup, not your ears.",
            "- FLAG near 50% = you can't tell the flagged dip from a version without it -> it is not an audible defect.",
            "- FLAG well above 50% AND you prefer the filled-in version = a real, audible SA3 problem worth fixing.",
            "- FLAG above 50% but you prefer the original = the dip is part of the groove; filling it makes it worse."]
    return "\n".join(out)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Ear test v3</title><style>
body{font:18px/1.45 -apple-system,system-ui,sans-serif;background:#111;color:#eee;max-width:760px;margin:36px auto;padding:0 20px}
h1{font-size:22px;margin:0 0 6px} .sub{color:#aaa;margin:6px 0 18px}
button{font:inherit;padding:12px 20px;margin:4px;border-radius:8px;border:1px solid #444;background:#222;color:#eee;cursor:pointer}
button.on{background:#3b82f6;border-color:#3b82f6} button.play{min-width:110px}
.track{position:relative;height:34px;background:#222;border-radius:6px;margin:14px 0}
.mark{position:absolute;top:0;bottom:0;width:14px;margin-left:-7px;background:#f59e0b66;border-left:2px solid #f59e0b;border-right:2px solid #f59e0b}
.head{position:absolute;top:0;bottom:0;width:2px;background:#fff}
.q{margin:18px 0 6px} .ok{color:#4ade80} .bad{color:#f87171} .bar{height:6px;background:#333;border-radius:3px}
.bar i{display:block;height:100%;background:#3b82f6;border-radius:3px} pre{white-space:pre-wrap;background:#1a1a1a;padding:16px;border-radius:8px;font-size:15px}
.box{background:#1a1a1a;padding:14px 16px;border-radius:8px;color:#ccc}
</style></head><body><div id="app"></div><script>
let T=[],ans={},i=0,cur={},au=new Audio(),raf;
const $=s=>document.querySelector(s);
async function init(){const r=await(await fetch('/state')).json();T=r.trials;ans=r.answers;
 i=T.findIndex(t=>!ans[t.i]);if(i<0)i=T.length; i===0?intro():render()}
function intro(){$('#app').innerHTML=`<h1>Ear test v3: A / B / X</h1><div class="box">
<p>Every trial is 4 seconds of Stable Audio. <b>A</b> is one version, <b>B</b> is a slightly edited version, <b>X</b> is secretly one of them.</p>
<p>Your job: <b>is X the same as A or the same as B?</b> Play them as many times as you like. The orange marker shows where the edit is, so listen there (it's always the middle).</p>
<p>The edit is always about the <b>very top end</b> (cymbals, hats, air, sizzle) going down or coming back for a split second.</p>
<p>The first 2 trials are practice and show you the answer. A few later ones are easy on purpose. Guessing is fine, but you have to pick.</p>
<p>Same volume the whole time. Headphones are best.</p></div><button onclick="render()">Start →</button>`}
function render(){
 if(i>=T.length)return finish();
 const t=T[i];cur=Object.assign({x:'',pref:''},ans[t.i]||{});
 $('#app').innerHTML=`<h1>${t.train?'Practice '+(i+1)+' of 2':'Trial '+(i+1-T.filter(x=>x.train).length)+' of '+T.filter(x=>!x.train).length}</h1>
 <div class="bar"><i style="width:${100*i/T.length}%"></i></div>
 <div class="track"><div class="mark" style="left:${t.mark*100}%"></div><div class="head" id="head" style="left:0"></div></div>
 <button class="play" data-p="A">▶ A</button><button class="play" data-p="B">▶ B</button><button class="play" data-p="X">▶ X</button>
 ${t.train?'<div class="sub">Practice: <b>B has the top end drop out</b> at the marker. Listen to A then B, then X.</div>':''}
 <div class="q">X is the same as…</div><button data-x="A">A</button><button data-x="B">B</button>
 <div class="q">Which of A / B sounds more like a finished record?</div>
 <button data-r="A">A</button><button data-r="B">B</button><button data-r="same">Can't tell</button>
 <div id="fb" class="sub"></div>
 <div style="margin-top:16px"><button id="back">← Back</button><button id="next">Next →</button></div>
 <div class="sub" style="font-size:14px">Keys: <b>a</b> <b>b</b> <b>x</b> play · <b>1</b>/<b>2</b> X is A/B · <b>Enter</b> next</div>`;
 document.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>play(b.dataset.p));
 document.querySelectorAll('[data-x]').forEach(b=>b.onclick=()=>{cur.x=b.dataset.x;mark()});
 document.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{cur.pref=b.dataset.r;mark()});
 $('#next').onclick=next;$('#back').onclick=()=>{if(i>0){i--;render()}};mark();}
function play(w){au.pause();au.src=`/a/${T[i].i}/${w}`;au.play();cancelAnimationFrame(raf);
 const step=()=>{const h=$('#head');if(h&&au.duration)h.style.left=(100*au.currentTime/au.duration)+'%';raf=requestAnimationFrame(step)};step();
 document.querySelectorAll('[data-p]').forEach(b=>b.classList.toggle('on',b.dataset.p==w))}
function mark(){document.querySelectorAll('[data-x]').forEach(b=>b.classList.toggle('on',b.dataset.x==cur.x));
 document.querySelectorAll('[data-r]').forEach(b=>b.classList.toggle('on',b.dataset.r==cur.pref))}
async function next(){const t=T[i];if(!cur.x||!cur.pref){$('#fb').textContent='Pick X = A or B, and a preference, first.';return}
 const r=await(await fetch('/answer',{method:'POST',body:JSON.stringify({i:t.i,...cur})})).json();ans[t.i]=cur;
 if(t.train&&!cur.shown){cur.shown=1;$('#fb').innerHTML=r.correct?'<span class="ok">Right — X was '+r.x+'.</span> Press Next.':'<span class="bad">X was '+r.x+'.</span> Replay A and B to hear it, then Next.';return}
 i++;render()}
async function finish(){au.pause();$('#app').innerHTML='<h1>Done</h1><pre>'+(await(await fetch('/score')).text())+'</pre>'}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(!T[i])return;
 if('abx'.includes(k)&&k.length==1)play(k.toUpperCase());else if(k=='1'){cur.x='A';mark()}else if(k=='2'){cur.x='B';mark()}else if(k=='enter')next()});
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="text/plain; charset=utf-8"):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/state":
            a = json.loads(ANS.read_text()) if ANS.exists() else {}
            tr = [dict(i=i, train=k["set"] == "TRAIN", mark=k["mark"]) for i, k in sorted(KEY.items())]
            return self.send(200, json.dumps(dict(trials=tr, answers=a)).encode(), "application/json")
        m = re.fullmatch(r"/a/(\d+)/([ABX])", self.path)
        if m:
            f = DIR / f"t{int(m.group(1)):02d}_{m.group(2)}.wav"
            if f.is_file():
                return self.send(200, f.read_bytes(), "audio/wav")
        if self.path == "/score":
            return self.send(200, score().encode())
        self.send(404, b"not found")

    def do_POST(self):
        if self.path != "/answer":
            return self.send(404, b"")
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        a = json.loads(ANS.read_text()) if ANS.exists() else {}
        i = int(d["i"]); a[str(i)] = dict(x=d["x"], pref=d["pref"]); ANS.write_text(json.dumps(a, indent=1))
        k = KEY[i]
        r = dict(correct=d["x"] == k["x_is"], x=k["x_is"]) if k["set"] == "TRAIN" else {}
        self.send(200, json.dumps(r).encode(), "application/json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8778); a = ap.parse_args()
    print(f"ear test v3 on http://localhost:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
